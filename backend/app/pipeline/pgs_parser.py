"""
Blu-ray PGS (`hdmv_pgs_subtitle` / `.sup`) track selection, extraction, and pure-Python binary parser.

Extracts an embedded PGS stream with ffmpeg (`-c:s copy -f sup`) and decodes its binary Presentation
Graphics Stream segments (PDS, ODS, PCS, WDS, END) into timed RGBA bitmaps with forced flags.
"""
from __future__ import annotations

import asyncio
import logging
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from app.core.ffmpeg_safety import safe_input
from app.models.schemas import SubtitleStreamInfo
from app.pipeline.context import PipelineCancelled, PipelineContext
from app.pipeline.stages.audio_stage import get_ffmpeg_bin

logger = logging.getLogger(__name__)

# PGS segment type codes
_SEG_PDS = 0x14  # Palette Definition Segment
_SEG_ODS = 0x15  # Object Definition Segment
_SEG_PCS = 0x16  # Presentation Composition Segment
_SEG_WDS = 0x17  # Window Definition Segment
_SEG_END = 0x80  # End of Display Set

_PGS_MAGIC = b"PG"
_HEADER_STRUCT = struct.Struct(">2sIIBH")
_PCS_HEADER_STRUCT = struct.Struct(">HHBHBBHB")
_COMP_OBJ_STRUCT = struct.Struct(">HBBHH")
_CROP_STRUCT = struct.Struct(">HHHH")

_DEFAULT_TRAILING_CUE_MS = 4000
_MAX_MULTI_OBJ_GAP_PX = 28


@dataclass
class PgsCue:
    """Single decoded PGS subtitle display event."""

    start_ms: int
    end_ms: int
    is_forced: bool
    image: Image.Image
    position: Literal["top", "bottom"] = "bottom"
    screen_width: int = 1920
    screen_height: int = 1080

    @property
    def start_time(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end_time(self) -> float:
        return self.end_ms / 1000.0


@dataclass
class _CompositionObject:
    object_id: int
    window_id: int
    is_forced: bool
    x: int
    y: int
    cropped: bool = False
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 0
    crop_h: int = 0


@dataclass
class _ObjectBuffer:
    object_id: int
    version: int
    width: int = 0
    height: int = 0
    expected_len: int = 0
    chunks: List[bytes] = field(default_factory=list)
    complete: bool = False
    bitmap_indices: Optional[np.ndarray] = None


def is_pgs_stream(stream: SubtitleStreamInfo) -> bool:
    """Return True when a subtitle stream uses the Blu-ray PGS bitmap codec."""
    return bool(getattr(stream, "is_pgs", False) or (stream.codec_name or "").strip().lower() == "hdmv_pgs_subtitle")


def list_pgs_tracks(streams: Sequence[SubtitleStreamInfo]) -> List[SubtitleStreamInfo]:
    """Return all embedded Blu-ray PGS (`hdmv_pgs_subtitle`) tracks in stream order."""
    return [s for s in streams if is_pgs_stream(s)]


def pick_pgs_track(
    streams: Sequence[SubtitleStreamInfo],
    selected_pgs_stream: Optional[int] = None,
    prefer_forced: bool = False,
    source_language: Optional[str] = "auto",
) -> Optional[SubtitleStreamInfo]:
    """
    Pick the best embedded PGS track from `streams`.
    If `selected_pgs_stream` is specified, match by `subtitle_index`/`index` first (then `stream_index`).
    """
    pgs_tracks = list_pgs_tracks(streams)
    if not pgs_tracks:
        return None

    if selected_pgs_stream is not None:
        explicit = next(
            (
                s for s in pgs_tracks
                if getattr(s, "subtitle_index", s.index) == selected_pgs_stream or s.index == selected_pgs_stream
            ),
            None,
        )
        if explicit is None:
            explicit = next((s for s in pgs_tracks if s.stream_index == selected_pgs_stream), None)
        if explicit is not None:
            return explicit

    from app.utils.languages import language_code, language_name

    desired_code: Optional[str] = None
    if source_language and source_language.lower() not in ("auto", "none"):
        desired_code = language_code(source_language) or source_language.lower()

    def _lang_score(s: SubtitleStreamInfo) -> int:
        s_code = language_code(s.language) or (s.language or "").lower()
        s_title = (s.title or "").lower()
        if desired_code:
            desired_name = language_name(desired_code, "").lower()
            if s_code == desired_code or (desired_name and desired_name in s_title) or desired_code in s_title:
                return 0
            if s_code in ("und", ""):
                return 1
            return 2
        if s_code == "en" or "english" in s_title:
            return 0
        if s_code in ("und", ""):
            return 1
        return 2

    def _sort_key(s: SubtitleStreamInfo) -> Tuple[int, int, int, int]:
        title = (s.title or "").lower()
        is_commentary = 1 if any(b in title for b in ("commentary", "director")) else 0
        forced_mismatch = 0 if (s.looks_forced == prefer_forced) else 1
        return (
            is_commentary,
            forced_mismatch,
            _lang_score(s),
            0 if (s.is_default or s.default) else 1,
        )

    ranked = sorted(pgs_tracks, key=lambda s: (*_sort_key(s), s.index))
    return ranked[0]


async def extract_pgs_sup(
    video_path: str,
    stream: SubtitleStreamInfo,
    output_sup_path: Path,
    ctx: Optional[PipelineContext] = None,
) -> Path:
    """Extract the selected PGS stream from a video container into a `.sup` file using ffmpeg."""
    if stream.stream_index is not None:
        map_arg = f"0:{stream.stream_index}"
    else:
        sub_idx = stream.subtitle_index if stream.subtitle_index is not None else stream.index
        map_arg = f"0:s:{sub_idx}"

    output_sup_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        get_ffmpeg_bin(),
        "-y",
        "-v", "error",
        *safe_input(str(Path(video_path).resolve())),
        "-map", map_arg,
        "-c:s", "copy",
        "-f", "sup",
        str(output_sup_path.resolve()),
    ]

    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        comm_task = asyncio.ensure_future(process.communicate())
        if ctx is not None:
            stdout, stderr = await ctx.run_cancellable(comm_task)
        else:
            stdout, stderr = await comm_task
    except (PipelineCancelled, asyncio.CancelledError):
        if process.returncode is None:
            process.kill()
            await process.wait()
        raise
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()

    if process.returncode != 0:
        err = (stderr or stdout or b"").decode(errors="ignore")[-1500:]
        raise RuntimeError(f"FFmpeg PGS extraction failed for stream {map_arg}: {err}")

    if not output_sup_path.is_file():
        raise RuntimeError(f"FFmpeg did not write PGS .sup file: {output_sup_path}")
    return output_sup_path


def _ycbcr_to_rgba(y: int, cr: int, cb: int, alpha: int) -> Tuple[int, int, int, int]:
    """Convert Blu-ray BT.709 YCbCr+Alpha palette entry to 8-bit RGBA."""
    if alpha == 0:
        return (0, 0, 0, 0)
    yf = float(y) - 16.0
    crf = float(cr) - 128.0
    cbf = float(cb) - 128.0
    # ITU-R BT.709 limited-range conversion used by Blu-ray PGS
    r = 1.16438356 * yf + 1.79274107 * crf
    g = 1.16438356 * yf - 0.21324861 * cbf - 0.53290933 * crf
    b = 1.16438356 * yf + 2.11240179 * cbf
    return (
        max(0, min(255, int(round(r)))),
        max(0, min(255, int(round(g)))),
        max(0, min(255, int(round(b)))),
        max(0, min(255, int(alpha))),
    )


def _decode_rle(rle_data: bytes, width: int, height: int) -> np.ndarray:
    """Decode Blu-ray PGS run-length encoded palette indices into a (height, width) uint8 array."""
    if width <= 0 or height <= 0:
        return np.zeros((0, 0), dtype=np.uint8)

    out = np.zeros((height, width), dtype=np.uint8)
    n = len(rle_data)
    pos = 0
    x = 0
    y = 0

    while pos < n and y < height:
        byte = rle_data[pos]
        pos += 1
        if byte != 0:
            if x < width:
                out[y, x] = byte
            x += 1
            continue

        if pos >= n:
            break
        flag = rle_data[pos]
        pos += 1

        if flag == 0:
            # 00 00: End of line
            y += 1
            x = 0
            continue

        mode = flag & 0xC0
        length_low = flag & 0x3F
        if mode == 0x00:
            # 00 00LLLLLL: 1..63 pixels of color 0
            run_len = length_low
            color = 0
        elif mode == 0x40:
            # 00 01LLLLLL LLLLLLLL: 64..16383 pixels of color 0
            if pos >= n:
                break
            run_len = (length_low << 8) | rle_data[pos]
            pos += 1
            color = 0
        elif mode == 0x80:
            # 00 10LLLLLL CCCCCCCC: 3..63 pixels of color C
            if pos >= n:
                break
            run_len = length_low
            color = rle_data[pos]
            pos += 1
        else:
            # 00 11LLLLLL LLLLLLLL CCCCCCCC: 64..16383 pixels of color C
            if pos + 1 >= n:
                break
            run_len = (length_low << 8) | rle_data[pos]
            color = rle_data[pos + 1]
            pos += 2

        if run_len > 0 and x < width:
            end_x = min(width, x + run_len)
            if color != 0:
                out[y, x:end_x] = color
        x += run_len

    return out


def _render_object_rgba(
    obj_buf: _ObjectBuffer,
    palette: np.ndarray,
    comp_obj: _CompositionObject,
) -> Optional[Tuple[int, int, Image.Image]]:
    """Apply palette lookup and optional crop to a decoded object, returning (x, y, RGBA Image) or None."""
    if obj_buf.bitmap_indices is None:
        return None
    indices = obj_buf.bitmap_indices
    if indices.size == 0:
        return None

    if comp_obj.cropped and comp_obj.crop_w > 0 and comp_obj.crop_h > 0:
        cx = max(0, comp_obj.crop_x)
        cy = max(0, comp_obj.crop_y)
        cx2 = min(indices.shape[1], cx + comp_obj.crop_w)
        cy2 = min(indices.shape[0], cy + comp_obj.crop_h)
        if cx2 <= cx or cy2 <= cy:
            return None
        indices = indices[cy:cy2, cx:cx2]

    rgba = palette[indices]
    alpha = rgba[:, :, 3]
    ys, xs = np.nonzero(alpha > 0)
    if len(xs) == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped_rgba = rgba[y0:y1, x0:x1]
    img = Image.fromarray(cropped_rgba, mode="RGBA")
    return (comp_obj.x + x0, comp_obj.y + y0, img)


def _composite_display_objects(
    rendered: Sequence[Tuple[int, int, Image.Image]],
    screen_w: int,
    screen_h: int,
) -> Tuple[Image.Image, Literal["top", "bottom"]]:
    """
    Composite one or more visible RGBA subtitle objects into a single tight RGBA canvas.

    Preserves horizontal alignment and reading order while capping large vertical empty gaps
    between simultaneous top and bottom subtitles so contact sheets stay compact and legible.
    """
    ordered = sorted(rendered, key=lambda item: (item[1], item[0]))
    all_top = all(y + img.height * 0.5 < screen_h * 0.45 for _x, y, img in ordered)
    position: Literal["top", "bottom"] = "top" if all_top else "bottom"

    if len(ordered) == 1:
        return ordered[0][2], position

    min_x = min(x for x, _y, _img in ordered)
    max_x = max(x + img.width for x, _y, img in ordered)
    canvas_w = max(1, max_x - min_x)

    # Stack objects vertically; preserve small line spacing and clamp huge top-vs-bottom voids
    placed: List[Tuple[int, int, Image.Image]] = []
    cur_y = 0
    prev_orig_bottom: Optional[int] = None
    for x, y, img in ordered:
        if prev_orig_bottom is None:
            draw_y = 0
        else:
            raw_gap = y - prev_orig_bottom
            if raw_gap <= _MAX_MULTI_OBJ_GAP_PX:
                draw_y = max(0, cur_y + raw_gap)
            else:
                draw_y = cur_y + _MAX_MULTI_OBJ_GAP_PX
        placed.append((x - min_x, draw_y, img))
        cur_y = draw_y + img.height
        prev_orig_bottom = max(prev_orig_bottom or 0, y + img.height)

    canvas_h = max(1, cur_y)
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    for px, py, img in placed:
        canvas.alpha_composite(img, dest=(px, py))
    return canvas, position


def parse_pgs_bytes(
    data: bytes,
    *,
    forced_only: bool = False,
    stream_is_forced: bool = False,
    video_duration_ms: Optional[int] = None,
) -> List[PgsCue]:
    """
    Parse raw Blu-ray PGS `.sup` bytes into a list of `PgsCue` events.

    Handles epoch resets, multi-packet ODS fragments, BT.709 palette lookups, RLE decoding,
    multi-object frames, clearing display sets (`num_comp_objects == 0`), and `forced_only`.
    """
    if not data:
        return []

    palettes: Dict[int, np.ndarray] = {}
    objects: Dict[int, _ObjectBuffer] = {}
    pending_pcs: Optional[Tuple[int, int, int, int, int, int, List[_CompositionObject]]] = None
    last_comp_objects: List[_CompositionObject] = []
    last_palette_id: int = 0
    last_screen_size: Tuple[int, int] = (1920, 1080)

    cues: List[PgsCue] = []
    active_cue: Optional[PgsCue] = None

    pos = 0
    total_len = len(data)
    pts_wrap_offset = 0
    prev_raw_pts: Optional[int] = None

    def _pts_to_ms(raw_pts: int) -> int:
        nonlocal pts_wrap_offset, prev_raw_pts
        if prev_raw_pts is not None and raw_pts + 0x80000000 < prev_raw_pts:
            pts_wrap_offset += 1 << 32
        prev_raw_pts = raw_pts
        return int(round((raw_pts + pts_wrap_offset) / 90.0))

    def _close_active(end_ms: int) -> None:
        nonlocal active_cue
        if active_cue is not None:
            active_cue.end_ms = max(active_cue.start_ms, end_ms)
            cues.append(active_cue)
            active_cue = None

    while pos + _HEADER_STRUCT.size <= total_len:
        magic, raw_pts, _raw_dts, seg_type, seg_size = _HEADER_STRUCT.unpack_from(data, pos)
        if magic != _PGS_MAGIC:
            # Attempt to resynchronize if trailing padding or non-PG bytes appear
            nxt = data.find(_PGS_MAGIC, pos + 1)
            if nxt == -1:
                break
            pos = nxt
            continue

        pos += _HEADER_STRUCT.size
        seg_end = pos + seg_size
        if seg_end > total_len:
            break
        payload = data[pos:seg_end]
        pos = seg_end
        pts_ms = _pts_to_ms(raw_pts)

        if seg_type == _SEG_PCS:
            if len(payload) < _PCS_HEADER_STRUCT.size:
                continue
            screen_w, screen_h, _fps, _comp_num, comp_state, pal_update, pal_id, num_objs = (
                _PCS_HEADER_STRUCT.unpack_from(payload, 0)
            )
            # Any new Presentation Composition ends the currently displayed cue
            _close_active(pts_ms)

            # Epoch Start (0x80) or Acquisition Point (0x40) with full state reset on Epoch Start
            if comp_state & 0x80:
                palettes.clear()
                objects.clear()
                last_comp_objects = []

            comp_objs: List[_CompositionObject] = []
            off = _PCS_HEADER_STRUCT.size
            for _ in range(num_objs):
                if off + _COMP_OBJ_STRUCT.size > len(payload):
                    break
                obj_id, win_id, flags, ox, oy = _COMP_OBJ_STRUCT.unpack_from(payload, off)
                off += _COMP_OBJ_STRUCT.size
                cropped = bool(flags & 0x80)
                is_forced = bool(flags & 0x40)
                cx = cy = cw = ch = 0
                if cropped:
                    if off + _CROP_STRUCT.size > len(payload):
                        break
                    cx, cy, cw, ch = _CROP_STRUCT.unpack_from(payload, off)
                    off += _CROP_STRUCT.size
                comp_objs.append(
                    _CompositionObject(
                        object_id=obj_id,
                        window_id=win_id,
                        is_forced=is_forced,
                        x=ox,
                        y=oy,
                        cropped=cropped,
                        crop_x=cx,
                        crop_y=cy,
                        crop_w=cw,
                        crop_h=ch,
                    )
                )
            pending_pcs = (pts_ms, screen_w or 1920, screen_h or 1080, comp_state, pal_update, pal_id, comp_objs)

        elif seg_type == _SEG_PDS:
            if len(payload) < 2:
                continue
            pal_id = payload[0]
            # payload[1] is palette version
            pal = palettes.get(pal_id)
            if pal is None:
                pal = np.zeros((256, 4), dtype=np.uint8)
                palettes[pal_id] = pal
            off = 2
            while off + 5 <= len(payload):
                entry_id, y_val, cr_val, cb_val, alpha = payload[off : off + 5]
                pal[entry_id] = _ycbcr_to_rgba(y_val, cr_val, cb_val, alpha)
                off += 5

        elif seg_type == _SEG_ODS:
            if len(payload) < 4:
                continue
            obj_id, obj_ver, seq_flag = struct.unpack_from(">HBB", payload, 0)
            is_first = bool(seq_flag & 0x80)
            is_last = bool(seq_flag & 0x40)
            if is_first:
                if len(payload) < 11:
                    continue
                # 3-byte object data length (includes 4 bytes for width & height)
                data_len = int.from_bytes(payload[4:7], "big")
                width, height = struct.unpack_from(">HH", payload, 7)
                rle_chunk = payload[11:]
                buf = _ObjectBuffer(
                    object_id=obj_id,
                    version=obj_ver,
                    width=width,
                    height=height,
                    expected_len=max(0, data_len - 4),
                    chunks=[rle_chunk],
                )
                objects[obj_id] = buf
            else:
                buf = objects.get(obj_id)
                if buf is None or buf.version != obj_ver:
                    continue
                buf.chunks.append(payload[4:])

            if is_last:
                raw_rle = b"".join(buf.chunks)
                buf.bitmap_indices = _decode_rle(raw_rle, buf.width, buf.height)
                buf.complete = True

        elif seg_type == _SEG_WDS:
            # Window geometry is parsed implicitly via composition coordinates; ignore safely
            continue

        elif seg_type == _SEG_END:
            if pending_pcs is None:
                continue
            pcs_pts_ms, screen_w, screen_h, _comp_state, pal_update, pal_id, comp_objs = pending_pcs
            pending_pcs = None
            last_screen_size = (screen_w, screen_h)

            if comp_objs:
                last_comp_objects = comp_objs
                last_palette_id = pal_id
            elif pal_update == 0x80 and last_comp_objects:
                comp_objs = last_comp_objects
                last_palette_id = pal_id
            else:
                # Empty composition display set clears screen
                last_comp_objects = []
                continue

            palette = palettes.get(last_palette_id)
            if palette is None:
                continue

            rendered: List[Tuple[int, int, Image.Image]] = []
            for c_obj in comp_objs:
                obj_buf = objects.get(c_obj.object_id)
                if obj_buf is None:
                    continue
                item = _render_object_rgba(obj_buf, palette, c_obj)
                if item is not None:
                    rendered.append(item)

            if not rendered:
                continue

            composite_img, position = _composite_display_objects(rendered, screen_w, screen_h)
            cue_forced = any(c_obj.is_forced for c_obj in comp_objs)
            active_cue = PgsCue(
                start_ms=pcs_pts_ms,
                end_ms=pcs_pts_ms,
                is_forced=cue_forced,
                image=composite_img,
                position=position,
                screen_width=last_screen_size[0],
                screen_height=last_screen_size[1],
            )

    if active_cue is not None:
        fallback_end = active_cue.start_ms + _DEFAULT_TRAILING_CUE_MS
        if video_duration_ms is not None and video_duration_ms > active_cue.start_ms:
            fallback_end = min(fallback_end, video_duration_ms)
        _close_active(fallback_end)

    if forced_only:
        forced_cues = [c for c in cues if c.is_forced]
        if forced_cues or not stream_is_forced:
            return forced_cues
        # Some muxers mark the track itself as forced in MKV disposition without setting 0x40 per object
        return cues

    return cues


def parse_pgs_sup(
    sup_path: str | Path,
    *,
    forced_only: bool = False,
    stream_is_forced: bool = False,
    video_duration_ms: Optional[int] = None,
) -> List[PgsCue]:
    """Read a `.sup` file from disk and parse its PGS display sets into `PgsCue` objects."""
    path = Path(sup_path)
    if not path.is_file():
        raise FileNotFoundError(f"PGS .sup file not found: {path}")
    return parse_pgs_bytes(
        path.read_bytes(),
        forced_only=forced_only,
        stream_is_forced=stream_is_forced,
        video_duration_ms=video_duration_ms,
    )
