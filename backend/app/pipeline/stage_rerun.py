"""
Helpers for proactively re-running individual pipeline stages from the Studio editor,
either across the full video or restricted to a [range_start, range_end] time slice.
"""
import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings
from app.models.db_models import Job, SegmentType
from app.pipeline.context import PipelineCancelled, PipelineContext
from app.pipeline.onscreen_merge import _same_text
from app.pipeline.stages.base import PipelineStage, ProgressCallback
from app.pipeline.timeline_merge import _overlap, classify_comms, merge_timeline
from app.utils.srt_formatter import calculate_cps

logger = logging.getLogger(__name__)


def is_in_range(seg: Dict[str, Any], range_start: Optional[float], range_end: Optional[float]) -> bool:
    """Return True when a segment's midpoint falls inside [range_start, range_end] (or always when unscoped)."""
    if range_start is None and range_end is None:
        return True
    lo = float(range_start or 0.0)
    hi = float(range_end) if range_end is not None else float("inf")
    mid = (float(seg["start_time"]) + float(seg["end_time"])) / 2.0
    return lo <= mid <= hi


def shift_context_after_slice(ctx: PipelineContext, offset_sec: float) -> None:
    """Offset relative timestamps produced on a sliced audio WAV back into absolute video time."""
    if not offset_sec or offset_sec <= 0.0:
        return
    off = float(offset_sec)
    for raw in ctx.raw_segments or []:
        raw.start_time = round(raw.start_time + off, 3)
        raw.end_time = round(raw.end_time + off, 3)
        for w in raw.words or []:
            w.start = round(w.start + off, 3)
            w.end = round(w.end + off, 3)

    for raw in ctx.foreign_audio_segments or []:
        raw.start_time = round(raw.start_time + off, 3)
        raw.end_time = round(raw.end_time + off, 3)
        for w in raw.words or []:
            w.start = round(w.start + off, 3)
            w.end = round(w.end + off, 3)

    for sp in ctx.foreign_spans or []:
        sp["start"] = round(float(sp["start"]) + off, 3)
        sp["end"] = round(float(sp["end"]) + off, 3)
        if "read_start" in sp:
            sp["read_start"] = round(float(sp["read_start"]) + off, 3)
        if "read_end" in sp:
            sp["read_end"] = round(float(sp["read_end"]) + off, 3)
        if sp.get("cores"):
            sp["cores"] = [(round(float(a) + off, 3), round(float(b) + off, 3)) for a, b in sp["cores"]]

    for entry in ctx.diarization_timeline or []:
        if "start" in entry:
            entry["start"] = round(float(entry["start"]) + off, 3)
        if "end" in entry:
            entry["end"] = round(float(entry["end"]) + off, 3)


def merge_ocr_rerun(
    existing_segments: List[Dict[str, Any]],
    onscreen_segments: List[Dict[str, Any]],
    foreign_ocr_segments: List[Dict[str, Any]],
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
    allow_overlap: bool = True,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """
    Merge freshly scanned ON_SCREEN (and optional burned-in FOREIGN) segments into an existing project:
    - Existing subtitles outside [range_start, range_end] are 100% preserved (ids, edits, translations).
    - Existing ON_SCREEN subtitles inside [range_start, range_end] are replaced with `onscreen_segments`.
    - When `foreign_ocr_segments` are found, existing FOREIGN subtitles in range (or spoken guesses
      that overlap a burned-in subtitle by >=40%) are replaced by the burned-in readings.
    Returns `(merged_segments, new_segment_indices)`.
    """
    kept_onscreen: List[Dict[str, Any]] = []
    kept_spoken: List[Dict[str, Any]] = []

    new_onscreen = [
        dict(s, id=None, translated_text=None, translation_failed=False, segment_type=SegmentType.ON_SCREEN.value)
        for s in (onscreen_segments or [])
        if is_in_range(s, range_start, range_end)
    ]
    new_foreign = [
        dict(s, id=None, translated_text=None, translation_failed=False, segment_type=SegmentType.FOREIGN.value)
        for s in (foreign_ocr_segments or [])
        if is_in_range(s, range_start, range_end)
    ]

    for seg in existing_segments:
        copy_seg = dict(seg)
        kind = copy_seg.get("segment_type") or SegmentType.DIALOGUE.value
        in_win = is_in_range(copy_seg, range_start, range_end)
        if kind == SegmentType.ON_SCREEN.value:
            if not in_win:
                kept_onscreen.append(copy_seg)
            continue
        if in_win and new_foreign:
            if kind == SegmentType.FOREIGN.value:
                continue
            dur = max(0.01, float(copy_seg["end_time"]) - float(copy_seg["start_time"]))
            if any(_overlap(copy_seg, nf) >= 0.4 * dur for nf in new_foreign):
                continue
        kept_spoken.append(copy_seg)

    if new_foreign:
        min_gap = settings.min_gap_seconds
        combined_spoken = sorted(kept_spoken + new_foreign, key=lambda s: (float(s["start_time"]), float(s["end_time"])))
        for prev, cur in zip(combined_spoken, combined_spoken[1:]):
            if float(cur["start_time"]) < float(prev["end_time"]) + min_gap:
                # Trim the newly inserted side first if one is existing and one is new
                trimmed = float(cur["start_time"]) - min_gap
                if trimmed - float(prev["start_time"]) >= 0.4:
                    prev["end_time"] = round(trimmed, 3)
                else:
                    cur["start_time"] = round(float(prev["end_time"]) + min_gap, 3)
                    cur["end_time"] = max(float(cur["end_time"]), round(float(cur["start_time"]) + 0.4, 3))
        kept_spoken = combined_spoken

    deduped_new_onscreen: List[Dict[str, Any]] = []
    for cand in new_onscreen:
        is_spoken_dup = any(
            _same_text(cand["original_text"], sp["original_text"]) and _overlap(cand, sp) > 0.0
            for sp in kept_spoken
        )
        if is_spoken_dup:
            continue
        is_onscreen_dup = any(
            _same_text(cand["original_text"], ko["original_text"]) and _overlap(cand, ko) > 0.0
            for ko in kept_onscreen
        )
        if is_onscreen_dup:
            continue
        deduped_new_onscreen.append(cand)

    all_onscreen = sorted(kept_onscreen + deduped_new_onscreen, key=lambda s: float(s["start_time"]))
    merged = merge_timeline(
        kept_spoken,
        all_onscreen,
        max_chars_per_line=settings.max_chars_per_line,
        allow_overlap=allow_overlap,
    )
    new_indices = [int(s["index"]) for s in merged if s.get("id") is None]
    return merged, new_indices


def merge_transcribe_rerun(
    existing_segments: List[Dict[str, Any]],
    refined_spoken_segments: List[Dict[str, Any]],
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
    allow_overlap: bool = True,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """
    Splice newly transcribed spoken segments into an existing project:
    - Existing ON_SCREEN segments are always preserved.
    - Outside [range_start, range_end], existing spoken segments keep their ids, edits, and translations.
    - Inside [range_start, range_end], existing spoken segments are replaced by `refined_spoken_segments`.
    Returns `(merged_segments, new_segment_indices)`.
    """
    kept_onscreen = [
        dict(s)
        for s in existing_segments
        if (s.get("segment_type") or SegmentType.DIALOGUE.value) == SegmentType.ON_SCREEN.value
    ]
    fresh_spoken = [
        dict(s, id=None, translated_text=None, translation_failed=False)
        for s in (refined_spoken_segments or [])
        if (s.get("segment_type") or SegmentType.DIALOGUE.value) != SegmentType.ON_SCREEN.value
        and is_in_range(s, range_start, range_end)
    ]

    if range_start is None and range_end is None:
        spoken_combined = fresh_spoken
    else:
        lo = float(range_start or 0.0)
        hi = float(range_end) if range_end is not None else float("inf")
        min_gap = settings.min_gap_seconds
        before: List[Dict[str, Any]] = []
        after: List[Dict[str, Any]] = []
        for s in existing_segments:
            if (s.get("segment_type") or SegmentType.DIALOGUE.value) == SegmentType.ON_SCREEN.value:
                continue
            mid = (float(s["start_time"]) + float(s["end_time"])) / 2.0
            if mid < lo:
                before.append(dict(s))
            elif mid > hi:
                after.append(dict(s))

        before.sort(key=lambda s: (float(s["start_time"]), float(s["end_time"])))
        after.sort(key=lambda s: (float(s["start_time"]), float(s["end_time"])))
        fresh_spoken.sort(key=lambda s: (float(s["start_time"]), float(s["end_time"])))

        if before and fresh_spoken:
            prev = before[-1]
            first_new = fresh_spoken[0]
            if float(first_new["start_time"]) < float(prev["end_time"]) + min_gap:
                new_prev_end = round(float(first_new["start_time"]) - min_gap, 3)
                if new_prev_end - float(prev["start_time"]) >= 0.35:
                    prev["end_time"] = new_prev_end
                else:
                    first_new["start_time"] = round(float(prev["end_time"]) + min_gap, 3)
                    first_new["end_time"] = max(float(first_new["end_time"]), round(float(first_new["start_time"]) + 0.4, 3))

        if fresh_spoken and after:
            last_new = fresh_spoken[-1]
            nxt = after[0]
            if float(nxt["start_time"]) < float(last_new["end_time"]) + min_gap:
                trimmed_end = round(float(nxt["start_time"]) - min_gap, 3)
                if trimmed_end - float(last_new["start_time"]) >= 0.35:
                    last_new["end_time"] = trimmed_end
                else:
                    # Drop tiny sliver that collides with kept post-range line
                    fresh_spoken.pop()

        spoken_combined = before + fresh_spoken + after

    merged = merge_timeline(
        spoken_combined,
        kept_onscreen,
        max_chars_per_line=settings.max_chars_per_line,
        allow_overlap=allow_overlap,
    )
    new_indices = [int(s["index"]) for s in merged if s.get("id") is None]
    return merged, new_indices


class RetroactiveDiarizeStage(PipelineStage):
    """Run local ONNX speaker diarization on existing segments (whole video or [range_start, range_end])."""

    @property
    def name(self) -> str:
        return "DIARIZING"

    async def execute(self, ctx: PipelineContext, on_progress: Optional[ProgressCallback] = None) -> None:
        from app.pipeline import diarization, speech_regions
        from app.pipeline.speaker_match import match_speakers_to_characters

        lo = ctx.range_start
        hi = ctx.range_end
        target_segs = [
            s for s in ctx.refined_segments
            if (s.get("segment_type") or "DIALOGUE") != SegmentType.ON_SCREEN.value
            and is_in_range(s, lo, hi)
        ]
        if not target_segs:
            if on_progress:
                await on_progress(100.0, None, None, "No dialogue segments in selected range", None)
            return

        base_t = max(0.0, float(lo or 0.0))
        slice_len: Optional[float] = None
        if hi is not None:
            slice_len = max(1.0, float(hi) - base_t + 1.0)

        channels = 2
        for st in ctx.audio_streams or []:
            if st.index == ctx.selected_audio_stream:
                channels = st.channels or 2
                break

        spans_rel = [
            (max(0.0, float(s["start_time"]) - base_t), max(0.05, float(s["end_time"]) - base_t))
            for s in target_segs
        ]

        loop = asyncio.get_running_loop()
        if on_progress:
            await on_progress(5.0, None, None, "Extracting clean audio for speaker voiceprints...", None)

        with tempfile.TemporaryDirectory(prefix="subbuild_diarize_rerun_") as tmp_dir:
            wav_path = Path(tmp_dir) / "clean.wav"
            await asyncio.to_thread(
                speech_regions._extract,
                ctx.video_path,
                str(wav_path),
                ctx.selected_audio_stream,
                channels,
                False,
                base_t,
                slice_len,
            )
            ctx.raise_if_cancelled()

            onnx_path = await asyncio.to_thread(diarization.ensure_diarization_model, ctx.cancel_flag)
            ctx.raise_if_cancelled()
            embedder = diarization.OnnxSpeakerEmbedder(onnx_path=onnx_path)

            def _emit(pct: float) -> None:
                if on_progress and not ctx.cancel_flag.is_set():
                    asyncio.run_coroutine_threadsafe(
                        on_progress(10.0 + pct * 0.8, None, None, "Identifying speaker voices...", None),
                        loop,
                    )

            timeline_rel, new_speakers = await asyncio.to_thread(
                diarization.diarize_audio_spans,
                wav_path,
                spans_rel,
                embedder=embedder,
                min_speakers=ctx.diarize_min_speakers,
                max_speakers=ctx.diarize_max_speakers,
                cancel_flag=ctx.cancel_flag,
                on_progress=_emit,
            )
            ctx.raise_if_cancelled()
            if timeline_rel and new_speakers:
                from app.pipeline.voice_gender import label_speakers_by_voice

                try:
                    await asyncio.to_thread(label_speakers_by_voice, wav_path, timeline_rel, new_speakers)
                except Exception as exc:
                    logger.info(f"Voice gender estimate skipped for {ctx.job_id}: {exc}")

        timeline = [
            {**t, "start": round(float(t["start"]) + base_t, 3), "end": round(float(t["end"]) + base_t, 3)}
            for t in (timeline_rel or [])
        ]

        # When running on a range of a job that already has speakers, namespace new cluster IDs if needed
        # unless whole-video diarization is replacing speaker assignments.
        is_sliced = lo is not None or hi is not None
        merged_speakers = dict(ctx.speakers or {}) if is_sliced else {}
        if is_sliced and merged_speakers and new_speakers:
            remap: Dict[str, str] = {}
            next_num = 1
            for old_sid, prof in new_speakers.items():
                while f"SPEAKER_{next_num:02d}" in merged_speakers:
                    next_num += 1
                fresh_sid = f"SPEAKER_{next_num:02d}"
                next_num += 1
                remap[old_sid] = fresh_sid
                merged_speakers[fresh_sid] = prof
            for item in timeline:
                if item.get("speaker") in remap:
                    item["speaker"] = remap[item["speaker"]]
        else:
            for sid, prof in (new_speakers or {}).items():
                prev_prof = (ctx.speakers or {}).get(sid)
                if isinstance(prev_prof, dict) and (prev_prof.get("manual") or prev_prof.get("locked")):
                    merged_speakers[sid] = prev_prof
                else:
                    merged_speakers[sid] = prof

        for s in target_segs:
            s["speaker"] = None
        diarization.assign_speakers_to_segments(target_segs, timeline)
        merged_speakers = diarization.prune_unused_speakers(merged_speakers, ctx.refined_segments)

        try:
            await match_speakers_to_characters(
                ctx.refined_segments,
                merged_speakers,
                ctx.glossary,
                target_language=ctx.target_language,
                use_ai=True,
                overwrite_manual=False,
                auto_merge=True,
                api_key_override=ctx.gemini_api_key_override,
                usage=ctx.usage,
                flex_state=ctx.flex_state,
            )
            merged_speakers = diarization.prune_unused_speakers(merged_speakers, ctx.refined_segments)
        except Exception as exc:
            logger.info(f"Speaker matching after retroactive diarization skipped: {exc}")

        ctx.speakers = merged_speakers
        if on_progress:
            await on_progress(100.0, None, None, f"Detected {len(merged_speakers)} speaker(s)", None)


class RetroactiveRefineStage(PipelineStage):
    """Re-run segment refinement (dual-speaker split, min duration, comms tag) and audio retiming on existing subtitles."""

    @property
    def name(self) -> str:
        return "REFINING"

    async def execute(self, ctx: PipelineContext, on_progress: Optional[ProgressCallback] = None) -> None:
        from types import SimpleNamespace
        from app.pipeline.retime import retime_cues
        from app.pipeline.segmentation import enforce_min_duration
        from app.pipeline.speech_regions import speech_regions
        from app.utils.speaker_split import split_dual_speaker_segments

        if on_progress:
            await on_progress(10.0, None, None, "Refining subtitle formatting and timing...", None)

        lo = ctx.range_start
        hi = ctx.range_end
        allow_overlap = getattr(ctx, "allow_onscreen_overlap", True)

        onscreen = [
            dict(s) for s in ctx.refined_segments
            if (s.get("segment_type") or "DIALOGUE") == SegmentType.ON_SCREEN.value
        ]
        before: List[Dict[str, Any]] = []
        target: List[Dict[str, Any]] = []
        after: List[Dict[str, Any]] = []

        for s in ctx.refined_segments:
            if (s.get("segment_type") or "DIALOGUE") == SegmentType.ON_SCREEN.value:
                continue
            if lo is None and hi is None:
                target.append(dict(s))
            else:
                mid = (float(s["start_time"]) + float(s["end_time"])) / 2.0
                if lo is not None and mid < float(lo):
                    before.append(dict(s))
                elif hi is not None and mid > float(hi):
                    after.append(dict(s))
                else:
                    target.append(dict(s))

        if not target:
            if on_progress:
                await on_progress(100.0, None, None, "No spoken segments in selected range", None)
            return

        if ctx.comms_boost:
            classify_comms(target)

        # Preserve translations when a dual-speaker line splits only if untranslated; otherwise keep user/AI translations intact
        untranslated_target = [t for t in target if not (t.get("translated_text") or "").strip()]
        if len(untranslated_target) == len(target):
            target = split_dual_speaker_segments(
                target,
                max_chars_per_line=settings.max_chars_per_line,
                min_gap=settings.min_gap_seconds,
            )

        target = enforce_min_duration(
            target,
            min_duration=settings.min_subtitle_duration,
            buffer_sec=0.05,
            max_chars_per_line=settings.max_chars_per_line,
        )

        combined_spoken = before + target + after
        combined_spoken.sort(key=lambda s: (float(s["start_time"]), float(s["end_time"])))

        # Audio speech-region retiming when source video is available
        if ctx.video_path and Path(ctx.video_path).is_file() and combined_spoken:
            if on_progress:
                await on_progress(55.0, None, None, "Aligning subtitle timing against audio speech regions...", None)
            channels = 2
            for st in ctx.audio_streams or []:
                if st.index == ctx.selected_audio_stream:
                    channels = st.channels or 2
                    break
            scope_indices = [
                i for i, s in enumerate(combined_spoken)
                if is_in_range(s, lo, hi)
            ]
            if scope_indices:
                try:
                    if len(scope_indices) == len(combined_spoken):
                        regions = await asyncio.to_thread(
                            speech_regions,
                            ctx.job_id,
                            ctx.video_path,
                            ctx.selected_audio_stream,
                            channels,
                            ctx.comms_boost,
                        )
                    else:
                        win_lo = max(0.0, float(combined_spoken[min(scope_indices)]["start_time"]) - 3.0)
                        win_hi = float(combined_spoken[max(scope_indices)]["end_time"]) + 3.0
                        regions = await asyncio.to_thread(
                            speech_regions,
                            ctx.job_id,
                            ctx.video_path,
                            ctx.selected_audio_stream,
                            channels,
                            ctx.comms_boost,
                            win_lo,
                            win_hi,
                        )
                    row_proxies = [
                        SimpleNamespace(
                            start_time=float(s["start_time"]),
                            end_time=float(s["end_time"]),
                            original_text=s["original_text"],
                            segment_type=s.get("segment_type") or "DIALOGUE",
                        )
                        for s in combined_spoken
                    ]
                    retime_cues(row_proxies, regions, scope=scope_indices, allow_silent_shift=False)
                    for s, proxy in zip(combined_spoken, row_proxies):
                        if s["start_time"] != proxy.start_time or s["end_time"] != proxy.end_time:
                            s["start_time"] = round(float(proxy.start_time), 3)
                            s["end_time"] = round(float(proxy.end_time), 3)
                            s["words"] = None
                except PipelineCancelled:
                    raise
                except Exception as exc:
                    logger.warning(f"Audio retiming skipped during refine rerun for {ctx.job_id}: {exc}")

        ctx.refined_segments = merge_timeline(
            combined_spoken,
            onscreen,
            max_chars_per_line=settings.max_chars_per_line,
            allow_overlap=allow_overlap,
        )
        for s in ctx.refined_segments:
            text_for_cps = s.get("translated_text") or s["original_text"]
            s["cps"] = calculate_cps(text_for_cps, max(0.1, float(s["end_time"]) - float(s["start_time"])))

        if on_progress:
            await on_progress(100.0, None, None, f"Refined {len(target)} subtitle segment(s)", None)
