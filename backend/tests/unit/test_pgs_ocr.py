import json
import struct
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.models.schemas import ProbeResponse, SubtitleStreamInfo
from app.pipeline.context import PipelineContext
from app.pipeline.pgs_ocr import (
    PgsBatchAlignmentError,
    PreparedPgsItem,
    build_contact_sheet,
    ocr_contact_sheet_batch,
    parse_contact_sheet_json,
    register_local_ocr_backend,
)
from app.pipeline.pgs_parser import PgsCue, parse_pgs_bytes
from app.pipeline.pgs_preprocess import (
    DeduplicatedPgsCue,
    PgsOcrTextCue,
    deduplicate_pgs_cues,
    merge_consecutive_ocr_cues,
    preprocess_pgs_bitmap,
)
from app.pipeline.stages.ocr_stage import OnScreenTextStage, should_use_pgs_ocr
from app.pipeline.stages.probe_stage import probe_media_file


# ---------------------------------------------------------------------------
# Synthetic Blu-ray PGS (.sup) binary packet builder for deterministic tests
# ---------------------------------------------------------------------------

def _pgs_segment(seg_type: int, payload: bytes, pts_ms: int) -> bytes:
    pts_ticks = int(round(pts_ms * 90)) & 0xFFFFFFFF
    return struct.pack(">2sIIBH", b"PG", pts_ticks, 0, seg_type, len(payload)) + payload


def _encode_rle(indices: np.ndarray) -> bytes:
    """Encode a 2D uint8 palette-index image into Blu-ray PGS RLE bytes."""
    h, w = indices.shape
    out = bytearray()
    for y in range(h):
        x = 0
        row = indices[y]
        while x < w:
            val = int(row[x])
            run = 1
            while x + run < w and int(row[x + run]) == val and run < 16383:
                run += 1
            if val == 0:
                if run <= 63:
                    out.extend((0x00, run))
                else:
                    out.extend((0x00, 0x40 | ((run >> 8) & 0x3F), run & 0xFF))
            elif run == 1:
                out.append(val)
            elif run <= 63:
                out.extend((0x00, 0x80 | run, val))
            else:
                out.extend((0x00, 0xC0 | ((run >> 8) & 0x3F), run & 0xFF, val))
            x += run
        out.extend((0x00, 0x00))  # EOL
    return bytes(out)


def _pds_payload(palette_id: int, entries: list[tuple[int, int, int, int, int]]) -> bytes:
    buf = bytearray([palette_id, 0])
    for eid, y, cr, cb, alpha in entries:
        buf.extend((eid, y, cr, cb, alpha))
    return bytes(buf)


def _ods_packets(object_id: int, indices: np.ndarray, pts_ms: int, split_at: int | None = None) -> bytes:
    h, w = indices.shape
    rle = _encode_rle(indices)
    data_len = len(rle) + 4
    first_hdr = struct.pack(">HBB", object_id, 0, 0x80 if split_at else 0xC0)
    size_hdr = data_len.to_bytes(3, "big") + struct.pack(">HH", w, h)
    if split_at is None or split_at >= len(rle):
        return _pgs_segment(0x15, first_hdr + size_hdr + rle, pts_ms)
    part1 = _pgs_segment(0x15, first_hdr + size_hdr + rle[:split_at], pts_ms)
    last_hdr = struct.pack(">HBB", object_id, 0, 0x40)
    part2 = _pgs_segment(0x15, last_hdr + rle[split_at:], pts_ms)
    return part1 + part2


def _pcs_payload(
    comp_num: int,
    comp_state: int,
    palette_id: int,
    objects: list[tuple[int, int, int, bool]],  # (object_id, x, y, forced)
    screen_w: int = 1920,
    screen_h: int = 1080,
    palette_update: bool = False,
) -> bytes:
    buf = bytearray(
        struct.pack(
            ">HHBHBBH",
            screen_w,
            screen_h,
            0x10,
            comp_num,
            comp_state,
            0x80 if palette_update else 0x00,
            palette_id,
        )
    )
    buf.append(len(objects))
    for idx, (obj_id, x, y, is_forced) in enumerate(objects):
        flags = 0x40 if is_forced else 0x00
        buf.extend(struct.pack(">HBBHH", obj_id, idx, flags, x, y))
    return bytes(buf)


def _make_text_rgba(text: str, alpha: int = 255, width: int = 260, height: int = 44) -> Image.Image:
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text((12, 10), text, fill=(255, 255, 255, alpha))
    return img


# ---------------------------------------------------------------------------
# 1. PGS .sup binary packet parsing tests
# ---------------------------------------------------------------------------

def test_parse_pgs_bytes_timestamps_forced_flag_and_multi_object():
    # Palette 0: index 0 = transparent, index 1 = opaque bright white (Y=235, Cr=128, Cb=128, A=255)
    pds = _pds_payload(0, [(0, 16, 128, 128, 0), (1, 235, 128, 128, 255)])

    obj1 = np.zeros((10, 40), dtype=np.uint8)
    obj1[2:8, 4:36] = 1

    obj2 = np.zeros((12, 60), dtype=np.uint8)
    obj2[3:9, 6:54] = 1

    sup = bytearray()
    # Cue 1 (1000ms -> 3500ms): non-forced single object, multi-fragment ODS
    sup += _pgs_segment(0x16, _pcs_payload(1, 0x80, 0, [(0, 400, 920, False)]), 1000)
    sup += _pgs_segment(0x14, pds, 1000)
    sup += _ods_packets(0, obj1, 1000, split_at=10)
    sup += _pgs_segment(0x80, b"", 1000)
    # Empty clearing PCS at 3500ms
    sup += _pgs_segment(0x16, _pcs_payload(2, 0x00, 0, []), 3500)
    sup += _pgs_segment(0x80, b"", 3500)

    # Cue 2 (5000ms -> 7200ms): forced multi-object frame (top sign + bottom dialogue)
    sup += _pgs_segment(0x16, _pcs_payload(3, 0x80, 0, [(0, 420, 80, True), (1, 410, 940, False)]), 5000)
    sup += _pgs_segment(0x14, pds, 5000)
    sup += _ods_packets(0, obj1, 5000)
    sup += _ods_packets(1, obj2, 5000)
    sup += _pgs_segment(0x80, b"", 5000)
    sup += _pgs_segment(0x16, _pcs_payload(4, 0x00, 0, []), 7200)
    sup += _pgs_segment(0x80, b"", 7200)

    all_cues = parse_pgs_bytes(bytes(sup), forced_only=False)
    assert len(all_cues) == 2

    c1, c2 = all_cues
    assert (c1.start_ms, c1.end_ms) == (1000, 3500)
    assert c1.is_forced is False
    assert c1.position == "bottom"
    assert c1.image.mode == "RGBA"
    assert c1.image.size == (32, 6)  # tight crop around nonzero pixels
    arr1 = np.asarray(c1.image)
    assert arr1[0, 0, 3] == 255
    assert arr1[0, 0, 0] >= 250

    assert (c2.start_ms, c2.end_ms) == (5000, 7200)
    assert c2.is_forced is True
    # Multi-object frame stacks top + bottom with capped vertical gap (not 800+ px tall)
    assert c2.image.height < 80
    assert c2.image.width >= 48

    # forced_only=True filters out Cue 1 and returns only Cue 2
    forced_cues = parse_pgs_bytes(bytes(sup), forced_only=True)
    assert len(forced_cues) == 1
    assert forced_cues[0].start_ms == 5000
    assert forced_cues[0].end_ms == 7200
    assert forced_cues[0].is_forced is True


# ---------------------------------------------------------------------------
# 2. Preprocessing & fade-in / fade-out deduplication tests
# ---------------------------------------------------------------------------

def test_preprocess_and_fade_deduplication():
    fade_alphas = [35, 110, 255, 255, 95, 25]
    cues: list[PgsCue] = []
    t = 1000
    for idx, alpha in enumerate(fade_alphas):
        cues.append(
            PgsCue(
                start_ms=t,
                end_ms=t + 150,
                is_forced=(idx == 2),
                image=_make_text_rgba("HELLO WORLD", alpha=alpha),
                position="bottom",
            )
        )
        t += 160  # 10ms gap between fade steps

    # Distinct subtitle after a clear 600ms pause
    cues.append(
        PgsCue(
            start_ms=t + 600,
            end_ms=t + 2600,
            is_forced=False,
            image=_make_text_rgba("DIFFERENT LINE HERE", alpha=255, width=320),
            position="bottom",
        )
    )

    deduped = deduplicate_pgs_cues(cues, max_gap_ms=200)
    assert len(deduped) == 2

    first = deduped[0]
    assert first.merged_count == 6
    assert first.start_ms == 1000
    assert first.end_ms == cues[5].end_ms
    assert first.is_forced is True
    # Should keep the peak-opacity bitmap rather than the dim fade-in/out edge frames
    peak_alpha = int(np.asarray(first.image)[:, :, 3].max())
    expected_peak = int(np.asarray(cues[2].image)[:, :, 3].max())
    assert peak_alpha == expected_peak
    assert peak_alpha > 200

    preprocessed = preprocess_pgs_bitmap(first.image, padding=18)
    assert preprocessed is not None
    assert preprocessed.mode == "RGB"
    # Solid dark border padding >= 18px on all sides
    arr = np.asarray(preprocessed)
    assert np.all(arr[0, :, :] == 0)
    assert np.all(arr[:, 0, :] == 0)

    # Post-OCR merge for near-identical consecutive lines with <200ms gap
    merged_text = merge_consecutive_ocr_cues(
        [
            PgsOcrTextCue(start_ms=1000, end_ms=1500, text="Hello world", is_forced=True),
            PgsOcrTextCue(start_ms=1600, end_ms=2200, text="Hello world!", is_forced=False),
            PgsOcrTextCue(start_ms=3000, end_ms=4000, text="Next cue", is_forced=False),
        ],
        max_gap_ms=200,
    )
    assert len(merged_text) == 2
    assert (merged_text[0].start_ms, merged_text[0].end_ms) == (1000, 2200)
    assert merged_text[0].text == "Hello world!"
    assert merged_text[0].is_forced is True


# ---------------------------------------------------------------------------
# 3. Contact-sheet generation & JSON alignment / split-retry tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_contact_sheet_generation_and_split_retry():
    bitmaps = [
        preprocess_pgs_bitmap(_make_text_rgba(f"Subtitle #{i}", alpha=255))
        for i in range(1, 5)
    ]
    assert all(b is not None for b in bitmaps)
    items = [
        PreparedPgsItem(
            cue=DeduplicatedPgsCue(start_ms=i * 1000, end_ms=i * 1000 + 800, is_forced=False, image=b),
            image=b,  # type: ignore[arg-type]
        )
        for i, b in enumerate(bitmaps, start=1)
    ]

    sheet_img, png_bytes = build_contact_sheet([it.image for it in items])
    assert sheet_img.mode == "RGB"
    assert sheet_img.height > sum(it.image.height for it in items)
    assert png_bytes.startswith(b"\x89PNG")

    # Strict JSON validation checks
    assert parse_contact_sheet_json('```json\n{"001": "<i>Hi</i> ♪", "2": "Bye"}\n```', 2) == {
        1: "<i>Hi</i> ♪",
        2: "Bye",
    }
    with pytest.raises(PgsBatchAlignmentError):
        parse_contact_sheet_json('{"1": "Only one"}', 2)

    # Simulate misaligned/incomplete response for 4-item batch -> auto-splits into 2 + 2 sub-batches
    calls: list[int] = []

    async def flaky_vision(_png: bytes, count: int) -> str:
        calls.append(count)
        if count == 4:
            # Missing index "4" triggers split-in-half retry
            return json.dumps({"1": "Line 1", "2": "Line 2", "3": "Line 3"})
        if count == 2 and len(calls) == 2:
            return json.dumps({"1": "<i>Line 1</i>", "2": "Line 2 ♪"})
        return json.dumps({"1": "Line 3", "2": "Line 4"})

    results = await ocr_contact_sheet_batch(items, flaky_vision)
    assert calls == [4, 2, 2]
    assert results == ["<i>Line 1</i>", "Line 2 ♪", "Line 3", "Line 4"]


# ---------------------------------------------------------------------------
# 4. Stream detection, routing, fallback & cleanup tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_probe_media_file_detects_pgs_stream_metadata(monkeypatch, tmp_path):
    media = tmp_path / "movie.mkv"
    media.write_bytes(b"stub")

    ffprobe_json = {
        "format": {"duration": "120.0", "size": "4096", "format_name": "matroska,webm"},
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080},
            {"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 2, "tags": {"language": "eng"}},
            {
                "index": 2,
                "codec_type": "subtitle",
                "codec_name": "hdmv_pgs_subtitle",
                "tags": {"language": "eng", "title": "English Forced"},
                "disposition": {"default": 0, "forced": 1},
            },
        ],
        "chapters": [],
    }

    class _FakeProc:
        returncode = 0

        async def communicate(self):
            return json.dumps(ffprobe_json).encode("utf-8"), b""

        def kill(self):
            pass

        async def wait(self):
            pass

    async def fake_exec(*_args, **_kwargs):
        return _FakeProc()

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    res = await probe_media_file(str(media))
    assert isinstance(res, ProbeResponse)
    assert res.has_pgs_subtitles is True
    assert len(res.subtitle_streams) == 1
    sub = res.subtitle_streams[0]
    assert sub.stream_index == 2
    assert sub.subtitle_index == 0
    assert sub.codec_name == "hdmv_pgs_subtitle"
    assert sub.is_forced is True
    assert sub.is_default is False
    assert sub.is_pgs is True
    assert sub.text_based is False


@pytest.mark.asyncio
async def test_ocr_stage_routing_pgs_vs_video_fallback_and_cleanup(monkeypatch, tmp_path):
    import app.pipeline.stages.ocr_stage as ocr_mod

    pgs_stream = SubtitleStreamInfo(
        index=0,
        stream_index=2,
        subtitle_index=0,
        codec_name="hdmv_pgs_subtitle",
        language="eng",
        title="English PGS",
        forced=True,
    )
    text_stream = SubtitleStreamInfo(index=0, codec_name="subrip", language="eng", title="English")

    # Routing helper checks
    ctx_pgs = PipelineContext(
        job_id="j_pgs",
        video_path=str(tmp_path / "m.mkv"),
        file_name="m.mkv",
        subtitle_streams=[pgs_stream],
        detect_onscreen_text=True,
        ocr_source_mode="auto",
    )
    assert should_use_pgs_ocr(ctx_pgs) is not None

    ctx_manual_fallback = PipelineContext(
        job_id="j_fb",
        video_path=str(tmp_path / "m.mkv"),
        file_name="m.mkv",
        subtitle_streams=[pgs_stream],
        detect_onscreen_text=True,
        ocr_source_mode="video_frames",
    )
    assert should_use_pgs_ocr(ctx_manual_fallback) is None

    ctx_no_pgs = PipelineContext(
        job_id="j_nopgs",
        video_path=str(tmp_path / "m.mkv"),
        file_name="m.mkv",
        subtitle_streams=[text_stream],
        detect_onscreen_text=True,
        ocr_source_mode="auto",
    )
    assert should_use_pgs_ocr(ctx_no_pgs) is None

    # End-to-end stage execution with PGS present: skips video frame scan & cleans up temp dir
    pds = _pds_payload(0, [(0, 16, 128, 128, 0), (1, 235, 128, 128, 255)])
    obj = np.zeros((10, 40), dtype=np.uint8)
    obj[2:8, 4:36] = 1
    sup_bytes = (
        _pgs_segment(0x16, _pcs_payload(1, 0x80, 0, [(0, 400, 920, True)]), 1500)
        + _pgs_segment(0x14, pds, 1500)
        + _ods_packets(0, obj, 1500)
        + _pgs_segment(0x80, b"", 1500)
        + _pgs_segment(0x16, _pcs_payload(2, 0x00, 0, []), 3500)
        + _pgs_segment(0x80, b"", 3500)
    )

    created_temp_dirs: list[Path] = []

    async def fake_extract_sup(_video_path, _stream, out_path: Path, ctx=None):
        created_temp_dirs.append(out_path.parent)
        out_path.write_bytes(sup_bytes)
        return out_path

    class _FakePgsVision:
        def __init__(self):
            self.models = self

        def generate_content(self, model, contents, config):
            return types.SimpleNamespace(text=json.dumps({"1": "<i>One week later...</i>"}))

    monkeypatch.setattr(ocr_mod, "extract_pgs_sup", fake_extract_sup)
    stage = OnScreenTextStage(client_factory=lambda: _FakePgsVision())
    await stage.execute(ctx_pgs)

    assert len(created_temp_dirs) == 1
    assert not created_temp_dirs[0].exists()  # temp directory deleted in finally
    # Forced PGS track populates onscreen_segments
    assert len(ctx_pgs.onscreen_segments) == 1
    assert ctx_pgs.onscreen_segments[0]["original_text"] == "<i>One week later...</i>"
    assert ctx_pgs.onscreen_segments[0]["start_time"] == 1.5
    assert ctx_pgs.onscreen_segments[0]["end_time"] == 3.5

    # Full non-forced PGS track without spoken segments feeds embedded_dialogue_segments via local OCR mode
    full_pgs_stream = SubtitleStreamInfo(
        index=1,
        stream_index=3,
        subtitle_index=1,
        codec_name="hdmv_pgs_subtitle",
        language="eng",
        title="English Full",
        forced=False,
    )
    ctx_full_pgs = PipelineContext(
        job_id="j_pgs_full",
        video_path=str(tmp_path / "m.mkv"),
        file_name="m.mkv",
        subtitle_streams=[full_pgs_stream],
        detect_onscreen_text=True,
        ocr_source_mode="pgs",
        pgs_ocr_mode="local",
    )
    register_local_ocr_backend(lambda _img: "Full PGS dialogue line")
    try:
        await stage.execute(ctx_full_pgs)
    finally:
        register_local_ocr_backend(None)
    assert len(ctx_full_pgs.embedded_dialogue_segments) == 1
    assert ctx_full_pgs.embedded_dialogue_segments[0]["original_text"] == "Full PGS dialogue line"

    # When NO PGS exists (or user forced video_frames), executes existing video-frame OCR pipeline
    fallback_calls: list[str] = []

    async def fake_narrative(self, ctx, client, progress):
        fallback_calls.append("narrative")
        return False

    async def fake_foreign(self, ctx, client, progress, used_forced):
        fallback_calls.append("foreign")

    monkeypatch.setattr(OnScreenTextStage, "_narrative_text", fake_narrative)
    monkeypatch.setattr(OnScreenTextStage, "_foreign_subtitles", fake_foreign)

    await stage.execute(ctx_manual_fallback)
    await stage.execute(ctx_no_pgs)
    assert fallback_calls == ["narrative", "foreign", "narrative", "foreign"]
