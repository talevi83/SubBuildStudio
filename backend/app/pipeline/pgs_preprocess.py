"""
Image preprocessing and fade-in / fade-out deduplication for Blu-ray PGS bitmaps.

Prepares decoded RGBA subtitle bitmaps for OCR by compositing onto a solid black canvas with
uniform padding, collapsing fade-in/fade-out animation sequences into the single sharpest frame,
and merging consecutive identical/near-identical OCR results across tiny timing gaps.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from app.pipeline.pgs_parser import PgsCue

DEFAULT_PADDING_PX = 18
DEFAULT_FADE_GAP_MS = 200
_MIN_OCR_HEIGHT_PX = 28
_MAX_OCR_WIDTH_PX = 1280


@dataclass
class DeduplicatedPgsCue:
    """PGS cue after pre-OCR fade-in / fade-out deduplication."""

    start_ms: int
    end_ms: int
    is_forced: bool
    image: Image.Image
    position: Literal["top", "bottom"] = "bottom"
    merged_count: int = 1

    @property
    def start_time(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end_time(self) -> float:
        return self.end_ms / 1000.0


@dataclass
class PgsOcrTextCue:
    """Timed OCR result for a PGS subtitle cue."""

    start_ms: int
    end_ms: int
    text: str
    is_forced: bool = False
    position: Literal["top", "bottom"] = "bottom"

    @property
    def start_time(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end_time(self) -> float:
        return self.end_ms / 1000.0


def preprocess_pgs_bitmap(
    image: Image.Image,
    padding: int = DEFAULT_PADDING_PX,
    background: Tuple[int, int, int] = (0, 0, 0),
) -> Optional[Image.Image]:
    """
    Composite a transparent RGBA PGS bitmap onto a solid dark background with uniform padding.

    Returns None when the bitmap has no visible non-transparent pixels.
    """
    rgba = image.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    ys, xs = np.nonzero(alpha > 8)
    if len(xs) == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped = Image.fromarray(arr[y0:y1, x0:x1], mode="RGBA")

    # Upscale tiny glyphs and cap overly wide bitmaps so Vision OCR reads text crisply
    w, h = cropped.size
    if h < _MIN_OCR_HEIGHT_PX:
        scale = 2
        cropped = cropped.resize((max(1, w * scale), max(1, h * scale)), Image.Resampling.BICUBIC)
    elif w > _MAX_OCR_WIDTH_PX:
        ratio = _MAX_OCR_WIDTH_PX / float(w)
        cropped = cropped.resize((_MAX_OCR_WIDTH_PX, max(1, int(round(h * ratio)))), Image.Resampling.LANCZOS)

    pad = max(16, int(padding))
    canvas_w = cropped.width + 2 * pad
    canvas_h = cropped.height + 2 * pad
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (*background, 255))
    canvas.alpha_composite(cropped, dest=(pad, pad))
    return canvas.convert("RGB")


@dataclass
class _CueSignature:
    width: int
    height: int
    opacity_score: float
    mask_32x16: np.ndarray
    dhash: int
    luma_32x16: np.ndarray


def _compute_dhash_from_gray(gray_9x8: np.ndarray) -> int:
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (1 if int(gray_9x8[r, c]) > int(gray_9x8[r, c + 1]) else 0)
    return bits


def _cue_signature(image: Image.Image) -> Optional[_CueSignature]:
    """Compute tight glyph silhouette, opacity score, and normalized luminance signature."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[:, :, 3]
    # Use a low relative threshold so faint fade-in/out steps preserve the full glyph bounds
    max_alpha = int(alpha.max()) if alpha.size else 0
    if max_alpha <= 4:
        return None
    vis_thresh = max(4, int(max_alpha * 0.12))
    ys, xs = np.nonzero(alpha > vis_thresh)
    if len(xs) == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop_rgba = rgba[y0:y1, x0:x1]
    crop_alpha = crop_rgba[:, :, 3]
    visible = crop_alpha > vis_thresh
    vis_count = int(visible.sum())
    if vis_count == 0:
        return None

    # Opacity/contrast energy favors fully faded-in frames over semi-transparent transition frames
    mean_alpha = float(crop_alpha[visible].mean())
    rgb = crop_rgba[:, :, :3].astype(np.float32)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    composited_luma = (luma * (crop_alpha.astype(np.float32) / 255.0)).clip(0.0, 255.0).astype(np.uint8)
    opacity_score = mean_alpha * float(np.sqrt(vis_count))

    # Normalize alpha relative to peak alpha so fade-in and full-opacity frames share the same silhouette
    norm_alpha = np.clip((crop_alpha.astype(np.float32) / float(max(1, max_alpha))) * 255.0, 0.0, 255.0).astype(
        np.uint8
    )
    mask_img = Image.fromarray(norm_alpha, mode="L").resize((32, 16), Image.Resampling.BILINEAR)
    mask_arr = np.asarray(mask_img, dtype=np.uint8)
    mask_bin = mask_arr >= 64

    luma_img = Image.fromarray(composited_luma, mode="L")
    luma_32x16 = np.asarray(luma_img.resize((32, 16), Image.Resampling.BILINEAR), dtype=np.float32)
    max_val = float(luma_32x16.max())
    if max_val > 1e-3:
        luma_32x16 = luma_32x16 / max_val

    small_9x8 = np.asarray(luma_img.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.uint8)
    dhash = _compute_dhash_from_gray(small_9x8)

    return _CueSignature(
        width=x1 - x0,
        height=y1 - y0,
        opacity_score=opacity_score,
        mask_32x16=mask_bin,
        dhash=dhash,
        luma_32x16=luma_32x16,
    )


def _similar_signatures(a: _CueSignature, b: _CueSignature) -> bool:
    """Return True when two subtitle bitmaps represent the same text at different opacity/fade stages."""
    max_w = max(a.width, b.width, 1)
    max_h = max(a.height, b.height, 1)
    if abs(a.width - b.width) > max(8, int(max_w * 0.15)):
        return False
    if abs(a.height - b.height) > max(6, int(max_h * 0.18)):
        return False

    inter = int(np.logical_and(a.mask_32x16, b.mask_32x16).sum())
    union = int(np.logical_or(a.mask_32x16, b.mask_32x16).sum())
    iou = inter / float(max(1, union))
    dhash_dist = (a.dhash ^ b.dhash).bit_count()

    # Cosine similarity of normalized luminance handles color/opacity ramps cleanly
    norm_a = float(np.linalg.norm(a.luma_32x16))
    norm_b = float(np.linalg.norm(b.luma_32x16))
    cosine = (
        float(np.sum(a.luma_32x16 * b.luma_32x16)) / (norm_a * norm_b)
        if norm_a > 1e-6 and norm_b > 1e-6
        else 0.0
    )

    if iou >= 0.72 and cosine >= 0.88:
        return True
    if dhash_dist <= 6 and iou >= 0.62 and cosine >= 0.85:
        return True
    return False


def deduplicate_pgs_cues(
    cues: Sequence[PgsCue],
    max_gap_ms: int = DEFAULT_FADE_GAP_MS,
) -> List[DeduplicatedPgsCue]:
    """
    Collapse consecutive fade-in / fade-out PGS bitmaps into single timed cues.

    Retains the crispest peak-opacity bitmap from each merged run and spans `[first.start_ms, last.end_ms]`.
    """
    if not cues:
        return []

    ordered = sorted(cues, key=lambda c: (c.start_ms, c.end_ms))
    groups: List[Tuple[DeduplicatedPgsCue, _CueSignature, float]] = []

    for cue in ordered:
        sig = _cue_signature(cue.image)
        if sig is None:
            continue

        if groups:
            prev_cue, prev_sig, best_score = groups[-1]
            gap_ms = cue.start_ms - prev_cue.end_ms
            if gap_ms <= max_gap_ms and prev_cue.position == cue.position and _similar_signatures(prev_sig, sig):
                prev_cue.end_ms = max(prev_cue.end_ms, cue.end_ms)
                prev_cue.is_forced = prev_cue.is_forced or cue.is_forced
                prev_cue.merged_count += 1
                if sig.opacity_score > best_score:
                    prev_cue.image = cue.image
                    groups[-1] = (prev_cue, sig, sig.opacity_score)
                continue

        groups.append((
            DeduplicatedPgsCue(
                start_ms=cue.start_ms,
                end_ms=max(cue.end_ms, cue.start_ms),
                is_forced=cue.is_forced,
                image=cue.image,
                position=cue.position,
                merged_count=1,
            ),
            sig,
            sig.opacity_score,
        ))

    return [g[0] for g in groups]


def _normalize_ocr_text(text: str) -> str:
    stripped = re.sub(r"</?i>", "", text or "", flags=re.IGNORECASE)
    return re.sub(r"[\W_]+", "", stripped.casefold())


def _ocr_texts_match(a: str, b: str) -> bool:
    if a.strip() == b.strip():
        return True
    na = _normalize_ocr_text(a)
    nb = _normalize_ocr_text(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    return difflib.SequenceMatcher(None, na, nb).ratio() >= 0.94


def merge_consecutive_ocr_cues(
    cues: Sequence[PgsOcrTextCue],
    max_gap_ms: int = DEFAULT_FADE_GAP_MS,
) -> List[PgsOcrTextCue]:
    """
    Post-OCR deduplication: merge consecutive identical or near-identical OCR entries
    separated by tiny timing gaps (`<= max_gap_ms`).
    """
    merged: List[PgsOcrTextCue] = []
    for cue in sorted(cues, key=lambda c: (c.start_ms, c.end_ms)):
        text = (cue.text or "").strip()
        if not text:
            continue
        if merged:
            prev = merged[-1]
            gap_ms = cue.start_ms - prev.end_ms
            if gap_ms <= max_gap_ms and prev.position == cue.position and _ocr_texts_match(prev.text, text):
                prev.end_ms = max(prev.end_ms, cue.end_ms)
                prev.is_forced = prev.is_forced or cue.is_forced
                if len(text) > len(prev.text):
                    prev.text = text
                continue
        merged.append(
            PgsOcrTextCue(
                start_ms=cue.start_ms,
                end_ms=max(cue.end_ms, cue.start_ms),
                text=text,
                is_forced=cue.is_forced,
                position=cue.position,
            )
        )
    return merged
