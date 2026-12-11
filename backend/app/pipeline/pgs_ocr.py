"""
PGS subtitle OCR execution engine: contact-sheet generation, multi-provider AI Vision batching
with split-in-half alignment retries, and a pluggable local fast OCR interface.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from app.core.config import settings
from app.core.model_catalog import is_unavailable_error
from app.pipeline.context import PipelineCancelled, PipelineContext
from app.pipeline.pgs_preprocess import DeduplicatedPgsCue, PgsOcrTextCue, preprocess_pgs_bitmap

logger = logging.getLogger(__name__)

DEFAULT_CONTACT_SHEET_BATCH_SIZE = 22

_BG_COLOR = (8, 8, 12)
_GUTTER_BG = (18, 20, 28)
_GUTTER_WIDTH = 96
_DIVIDER_COLOR = (63, 63, 70)
_SEP_COLOR = (75, 85, 99)
_SEP_HEIGHT = 2
_ROW_PAD_Y = 8
_ROW_PAD_RIGHT = 12
_LABEL_COLOR = (255, 235, 120)

PGS_CONTACT_SHEET_SYSTEM_PROMPT = """You are performing high-accuracy OCR on a contact sheet of Blu-ray PGS subtitle bitmaps.
The image contains vertically stacked rows. Each row has a high-contrast index label on the left ([001], [002], ...) and a white/colored subtitle bitmap on a dark background to the right, separated by horizontal divider lines.

Rules:
1. Transcribe the exact subtitle text shown in every row, preserving line breaks (\\n), punctuation, dialogue dashes (- ), and musical note symbols (♪, ♫) when visible.
2. Wrap clearly italicized words or lines in <i>...</i> tags; do NOT invent formatting if the text is upright.
3. Never translate, paraphrase, or merge adjacent rows.
4. Return ONLY a single flat JSON object mapping the 1-based row numbers (as strings "1", "2", ...) to the exact text of each row, e.g.:
   {"1": "First subtitle line", "2": "<i>Second line</i> ♪"}
5. If a row bitmap is genuinely blank or unreadable noise, return "" for that index.
6. Every index from "1" to the final row number MUST be present in the JSON object."""


class PgsBatchAlignmentError(ValueError):
    """Raised when a Vision LLM returns invalid JSON or mismatched/missing contact-sheet indices."""


@dataclass
class PreparedPgsItem:
    """Preprocessed RGB bitmap paired with its deduplicated timing metadata."""

    cue: DeduplicatedPgsCue
    image: Image.Image


VisionCaller = Callable[[bytes, int], Awaitable[str]]
LocalOcrBackend = Callable[[Image.Image], str]

_custom_local_ocr_backend: Optional[LocalOcrBackend] = None


def register_local_ocr_backend(backend: Optional[LocalOcrBackend]) -> None:
    """Register (or clear) a custom synchronous local OCR backend `(PIL.Image) -> str`."""
    global _custom_local_ocr_backend
    _custom_local_ocr_backend = backend


def _has_rapidocr() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _tesseract_bin() -> Optional[str]:
    return shutil.which("tesseract")


def is_local_pgs_ocr_available() -> bool:
    """Return True when a pluggable local OCR backend, RapidOCR, or Tesseract CLI is available."""
    return _custom_local_ocr_backend is not None or _has_rapidocr() or (_tesseract_bin() is not None)


def _load_label_font(size: int = 22) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    font_candidates = [
        settings.storage_dir / "fonts" / "Rubik.ttf",
        Path(__file__).resolve().parents[2] / "storage" / "fonts" / "Rubik.ttf",
    ]
    for path in font_candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_contact_sheet(images: Sequence[Image.Image]) -> Tuple[Image.Image, bytes]:
    """
    Stitch preprocessed RGB subtitle bitmaps vertically onto a dark contact-sheet canvas
    with high-contrast `[001]`, `[002]`, ... labels in a left gutter and horizontal separators.
    """
    if not images:
        raise ValueError("build_contact_sheet requires at least one image")

    rgb_items = [img.convert("RGB") for img in images]
    max_img_w = max(img.width for img in rgb_items)
    canvas_w = _GUTTER_WIDTH + max_img_w + _ROW_PAD_RIGHT

    row_heights = [max(36, img.height + 2 * _ROW_PAD_Y) for img in rgb_items]
    total_h = sum(row_heights) + _SEP_HEIGHT * max(0, len(rgb_items) - 1)

    canvas = Image.new("RGB", (canvas_w, total_h), _BG_COLOR)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, _GUTTER_WIDTH - 1, total_h], fill=_GUTTER_BG)
    draw.line([(_GUTTER_WIDTH - 1, 0), (_GUTTER_WIDTH - 1, total_h)], fill=_DIVIDER_COLOR, width=1)

    font = _load_label_font(size=20)
    cur_y = 0
    for idx, (img, row_h) in enumerate(zip(rgb_items, row_heights), start=1):
        label = f"[{idx:03d}]"
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        label_x = max(6, (_GUTTER_WIDTH - text_w) // 2)
        label_y = cur_y + max(2, (row_h - text_h) // 2 - bbox[1])
        draw.text((label_x, label_y), label, fill=_LABEL_COLOR, font=font)

        paste_y = cur_y + max(0, (row_h - img.height) // 2)
        canvas.paste(img, (_GUTTER_WIDTH + 4, paste_y))

        cur_y += row_h
        if idx < len(rgb_items):
            draw.rectangle([0, cur_y, canvas_w, cur_y + _SEP_HEIGHT - 1], fill=_SEP_COLOR)
            cur_y += _SEP_HEIGHT

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return canvas, buf.getvalue()


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if text and not text.startswith("{"):
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last > first:
            text = text[first : last + 1].strip()
    return text


_INDEX_KEY_RE = re.compile(r"^\s*[\[\(#]*0*(\d+)[\]\)]*\s*$")


def parse_contact_sheet_json(raw_text: str, expected_count: int) -> Dict[int, str]:
    """
    Parse and strictly validate a Vision model's `{ "1": "text", ... }` JSON mapping.
    Raises `PgsBatchAlignmentError` if JSON is invalid or any index `1..expected_count` is missing/extra.
    """
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        raise PgsBatchAlignmentError("Vision model returned an empty response")
    try:
        parsed = json.loads(cleaned)
    except ValueError as exc:
        raise PgsBatchAlignmentError(f"Vision model returned invalid JSON: {exc}") from exc

    if isinstance(parsed, dict) and len(parsed) == 1:
        sole_val = next(iter(parsed.values()))
        if isinstance(sole_val, dict):
            parsed = sole_val

    if not isinstance(parsed, dict):
        raise PgsBatchAlignmentError(f"Expected JSON object mapping row indices, got {type(parsed).__name__}")

    mapped: Dict[int, str] = {}
    for raw_key, raw_val in parsed.items():
        m = _INDEX_KEY_RE.match(str(raw_key))
        if not m:
            raise PgsBatchAlignmentError(f"Unexpected non-numeric contact-sheet key: {raw_key!r}")
        idx = int(m.group(1))
        if idx < 1 or idx > expected_count:
            raise PgsBatchAlignmentError(
                f"Out-of-range contact-sheet index {idx} (expected 1..{expected_count})"
            )
        if idx in mapped:
            raise PgsBatchAlignmentError(f"Duplicate contact-sheet index {idx}")
        if raw_val is None:
            mapped[idx] = ""
        elif isinstance(raw_val, str):
            mapped[idx] = raw_val.strip()
        else:
            raise PgsBatchAlignmentError(
                f"Expected string value for index {idx}, got {type(raw_val).__name__}"
            )

    missing = [i for i in range(1, expected_count + 1) if i not in mapped]
    if missing:
        raise PgsBatchAlignmentError(
            f"Missing contact-sheet indices {missing} (received {len(mapped)}/{expected_count})"
        )
    return mapped


async def _default_vision_call(
    png_bytes: bytes,
    item_count: int,
    *,
    ctx: PipelineContext,
    client: Any,
    provider: str,
    model: str,
    thinking: str,
    resolution: str,
    flex: bool,
    key_id: Optional[str],
) -> str:
    """Send one PNG contact sheet through the app's configured Vision provider."""
    user_prompt = (
        f"Transcribe all {item_count} subtitle bitmap row(s) labeled [001] through [{item_count:03d}]. "
        f'Return ONLY JSON with keys "1" through "{item_count}".'
    )

    if provider == "google" and key_id is None and client is not None and not isinstance(client, str):
        from google.genai import types
        from app.core.model_catalog import default_temperature, media_resolution, thinking_config
        from app.providers import gemini_calls

        contents: List[Any] = [
            user_prompt,
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        ]
        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": PGS_CONTACT_SHEET_SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            "thinking_config": thinking_config(model, thinking),
        }
        temp = default_temperature(model, 0.0)
        if temp is not None:
            cfg_kwargs["temperature"] = temp
        m_res = media_resolution(model, resolution)
        if m_res is not None:
            cfg_kwargs["media_resolution"] = m_res

        response = await gemini_calls.generate_content(
            client,
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(**cfg_kwargs),
            flex=flex,
            usage=ctx.usage,
            stage="onscreen",
            flex_state=ctx.flex_state,
        )
        return getattr(response, "text", "") or ""

    from app.providers.llm import call_vision_json, resolve_provider_spec

    spec = resolve_provider_spec(
        provider,  # type: ignore[arg-type]
        model,
        key_id=key_id,
        api_key_override=ctx.gemini_api_key_override if provider == "google" else None,
        thinking=thinking,
        flex=flex,
    )
    llm_resp = await call_vision_json(
        spec,
        system_instruction=PGS_CONTACT_SHEET_SYSTEM_PROMPT,
        pieces=[user_prompt, (png_bytes, "image/png")],
        schema_cls=None,
        temperature=0.0,
        media_resolution=resolution,
        usage=ctx.usage,
        stage="onscreen",
        flex_state=ctx.flex_state,
    )
    return llm_resp.text


async def ocr_contact_sheet_batch(
    items: Sequence[PreparedPgsItem],
    vision_call: VisionCaller,
    ctx: Optional[PipelineContext] = None,
) -> List[str]:
    """
    Run Vision OCR on a batch of `PreparedPgsItem`s using a vertical contact sheet.

    If a batch returns invalid JSON or missing/mismatched indices, recursively splits the batch
    in half and retries each sub-batch so no subtitle timestamps are ever dropped or misaligned.
    """
    if not items:
        return []
    if ctx is not None:
        ctx.raise_if_cancelled()

    _, png_bytes = build_contact_sheet([item.image for item in items])
    max_direct_attempts = 2 if len(items) == 1 else 1
    last_error: Optional[Exception] = None

    for attempt in range(max_direct_attempts):
        try:
            raw_text = await vision_call(png_bytes, len(items))
            mapping = parse_contact_sheet_json(raw_text, len(items))
            return [mapping[i] for i in range(1, len(items) + 1)]
        except (PipelineCancelled, asyncio.CancelledError):
            raise
        except Exception as exc:
            if is_unavailable_error(exc):
                raise
            last_error = exc
            logger.warning(
                f"PGS contact-sheet OCR failed for batch of {len(items)} "
                f"(attempt {attempt + 1}/{max_direct_attempts}): {exc}"
            )
            if attempt + 1 < max_direct_attempts:
                await asyncio.sleep(1.0)

    if len(items) > 1:
        mid = len(items) // 2
        logger.info(
            f"Splitting PGS OCR batch of {len(items)} into sub-batches ({mid} + {len(items) - mid}) after error: "
            f"{last_error}"
        )
        left_texts = await ocr_contact_sheet_batch(items[:mid], vision_call, ctx=ctx)
        right_texts = await ocr_contact_sheet_batch(items[mid:], vision_call, ctx=ctx)
        return left_texts + right_texts

    logger.warning(f"PGS single-cue OCR fallback to empty string after retries: {last_error}")
    return [""]


def _run_local_ocr_on_image(image: Image.Image) -> str:
    """Synchronously run the active local OCR backend on a single preprocessed RGB image."""
    if _custom_local_ocr_backend is not None:
        return (_custom_local_ocr_backend(image) or "").strip()

    if _has_rapidocr():
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR()
        result, _ = engine(np.asarray(image.convert("RGB"), dtype=np.uint8))
        if not result:
            return ""
        return "\n".join(str(row[1]).strip() for row in result if len(row) >= 2 and str(row[1]).strip())

    tess = _tesseract_bin()
    if tess:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        proc = subprocess.run(
            [tess, "stdin", "stdout", "--psm", "6"],
            input=buf.getvalue(),
            capture_output=True,
            timeout=30,
        )
        if proc.returncode == 0:
            return proc.stdout.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore")[:300])

    raise RuntimeError("No local OCR engine is installed (RapidOCR or Tesseract).")


async def run_pgs_ocr(
    cues: Sequence[DeduplicatedPgsCue],
    ctx: PipelineContext,
    *,
    mode: str = "vision_batch",
    client: Any = None,
    vision_caller: Optional[VisionCaller] = None,
    batch_size: int = DEFAULT_CONTACT_SHEET_BATCH_SIZE,
    on_batch_progress: Optional[Callable[[int, int], Awaitable[None]]] = None,
) -> List[PgsOcrTextCue]:
    """
    Preprocess deduplicated PGS cues and execute OCR via Vision contact sheets or local OCR.
    """
    prepared: List[PreparedPgsItem] = []
    for cue in cues:
        rgb = preprocess_pgs_bitmap(cue.image)
        if rgb is not None:
            prepared.append(PreparedPgsItem(cue=cue, image=rgb))

    if not prepared:
        return []

    effective_mode = (mode or "vision_batch").strip().lower()
    if effective_mode == "local" and not is_local_pgs_ocr_available():
        if vision_caller is not None or client is not None:
            msg = "Local OCR engine is not installed; falling back to AI Vision contact-sheet OCR."
            logger.warning(msg)
            ctx.warnings.append(msg)
            effective_mode = "vision_batch"
        else:
            raise RuntimeError(
                "Local PGS OCR requested, but neither RapidOCR nor Tesseract is installed."
            )

    if effective_mode == "local":
        results: List[PgsOcrTextCue] = []
        total = len(prepared)
        for idx, item in enumerate(prepared, start=1):
            ctx.raise_if_cancelled()
            text = await asyncio.to_thread(_run_local_ocr_on_image, item.image)
            if text:
                results.append(
                    PgsOcrTextCue(
                        start_ms=item.cue.start_ms,
                        end_ms=item.cue.end_ms,
                        text=text,
                        is_forced=item.cue.is_forced,
                        position=item.cue.position,
                    )
                )
            if on_batch_progress and (idx % 5 == 0 or idx == total):
                await on_batch_progress(idx, total)
        return results

    # AI Vision contact-sheet batching
    from app.core.user_settings import load_settings

    app_settings = load_settings()
    vision_cfg = app_settings.vision
    provider = "google" if (client is not None and not isinstance(client, str)) else vision_cfg.provider
    model = vision_cfg.model
    thinking = vision_cfg.thinking
    resolution = app_settings.vision_media_resolution
    flex = bool(getattr(vision_cfg, "flex", False))
    key_id = None if (client is not None and not isinstance(client, str)) else vision_cfg.key_id

    if vision_caller is None:
        async def _caller(png_bytes: bytes, count: int) -> str:
            return await _default_vision_call(
                png_bytes,
                count,
                ctx=ctx,
                client=client,
                provider=provider,
                model=model,
                thinking=thinking,
                resolution=resolution,
                flex=flex,
                key_id=key_id,
            )

        caller: VisionCaller = _caller
    else:
        caller = vision_caller

    eff_batch_size = max(1, min(30, int(batch_size)))
    batches = [prepared[i : i + eff_batch_size] for i in range(0, len(prepared), eff_batch_size)]
    sem = asyncio.Semaphore(2 if provider == "openai" else 3)
    batch_outputs: List[List[str]] = [[] for _ in batches]
    completed_batches = 0

    async def _run_one(b_idx: int, batch: List[PreparedPgsItem]) -> None:
        nonlocal completed_batches
        async with sem:
            ctx.raise_if_cancelled()
            texts = await ocr_contact_sheet_batch(batch, caller, ctx=ctx)
            batch_outputs[b_idx] = texts
            completed_batches += 1
            if on_batch_progress:
                await on_batch_progress(completed_batches, len(batches))

    await asyncio.gather(*(_run_one(i, b) for i, b in enumerate(batches)))

    out: List[PgsOcrTextCue] = []
    for batch, texts in zip(batches, batch_outputs):
        for item, text in zip(batch, texts):
            cleaned = (text or "").strip()
            if not cleaned:
                continue
            out.append(
                PgsOcrTextCue(
                    start_ms=item.cue.start_ms,
                    end_ms=item.cue.end_ms,
                    text=cleaned,
                    is_forced=item.cue.is_forced,
                    position=item.cue.position,
                )
            )
    return out
