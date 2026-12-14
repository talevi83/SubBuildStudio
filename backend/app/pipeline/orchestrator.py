import asyncio
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Coroutine, Dict, List, Optional, Set, Tuple

from sqlmodel import Session, select

from app.core.config import settings
from app.core.model_catalog import UsageTracker
from app.core.database import engine
from app.core.job_logging import job_context
from app.core.ws_manager import ws_manager
from app.models.db_models import Job, JobStatus, SubtitleSegmentRecord
from app.models.schemas import AudioStreamInfo, SubtitleStreamInfo
from app.pipeline.context import PipelineCancelled, PipelineContext, RawSegment
from app.pipeline.stages.audio_stage import AudioExtractionStage, ensure_audio_extracted
from app.pipeline.stages.diarize_stage import DiarizeStage
from app.pipeline.stages.embedded_dual_source_stage import DualSourceSyncStage
from app.pipeline.frame_sampling import remove_frames
from app.pipeline.job_report import log_job_start, log_job_summary
from app.pipeline.stages.ocr_stage import OnScreenTextStage
from app.pipeline.stages.probe_stage import ProbeStage
from app.pipeline.stages.refine_stage import RefineStage
from app.pipeline.stages.sync_stage import SyncStage, sync_summary
from app.pipeline.stages.transcribe_stage import TranscribeStage
from app.pipeline.stages.translate_stage import TranslateStage
from app.pipeline.stages.vocal_isolation_stage import VocalIsolationStage
from app.providers.gemini_calls import FlexState
from app.providers.translation.base import TranslatableSegment
from app.utils.rtl_fixer import strip_directional_marks

logger = logging.getLogger(__name__)

# Live pipelines by job id (used for cancellation)
active_pipelines: Dict[str, "PipelineOrchestrator"] = {}

# Strong references to running background tasks. The event loop only keeps weak
# references, so a task created with asyncio.create_task() and not stored anywhere
# may be garbage-collected before it finishes.
_background_tasks: Set[asyncio.Task] = set()

# Limits how many jobs transcribe at once (each one loads a model onto the GPU).
_gpu_semaphore: Optional[asyncio.Semaphore] = None
_gpu_semaphore_loop: Optional[asyncio.AbstractEventLoop] = None
_gpu_semaphore_limit: Optional[int] = None

# Limits how many full/sync jobs run concurrently (serializes batch episodes for CPU/RAM,
# rate limits, and cumulative living series glossaries).
_pipeline_semaphore: Optional[asyncio.Semaphore] = None
_pipeline_semaphore_loop: Optional[asyncio.AbstractEventLoop] = None
_pipeline_semaphore_limit: Optional[int] = None

ACTIVE_STATUSES = {
    JobStatus.IDLE,
    JobStatus.QUEUED,
    JobStatus.PROBING,
    JobStatus.EXTRACTING_AUDIO,
    JobStatus.DUAL_SOURCE_SYNC,
    JobStatus.VOCAL_ISOLATION,
    JobStatus.TRANSCRIBING,
    JobStatus.DIARIZING,
    JobStatus.SCANNING_ONSCREEN,
    JobStatus.REFINING,
    JobStatus.TRANSLATING,
    JobStatus.SYNCING,
}

# Relative share of the overall progress bar per stage (transcription dominates runtime)
STAGE_WEIGHTS = {
    JobStatus.PROBING: 2,
    JobStatus.EXTRACTING_AUDIO: 6,
    JobStatus.DUAL_SOURCE_SYNC: 8,
    JobStatus.VOCAL_ISOLATION: 14,
    JobStatus.TRANSCRIBING: 62,
    JobStatus.DIARIZING: 10,
    JobStatus.SCANNING_ONSCREEN: 12,
    JobStatus.REFINING: 2,
    JobStatus.TRANSLATING: 28,
    JobStatus.SYNCING: 10,
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _get_gpu_semaphore() -> asyncio.Semaphore:
    global _gpu_semaphore, _gpu_semaphore_loop, _gpu_semaphore_limit
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    limit = max(1, settings.max_concurrent_transcriptions)
    if (
        _gpu_semaphore is None
        or (loop is not None and _gpu_semaphore_loop is not loop)
        or _gpu_semaphore_limit != limit
    ):
        _gpu_semaphore = asyncio.Semaphore(limit)
        _gpu_semaphore_loop = loop
        _gpu_semaphore_limit = limit
    return _gpu_semaphore


def _get_pipeline_semaphore() -> asyncio.Semaphore:
    global _pipeline_semaphore, _pipeline_semaphore_loop, _pipeline_semaphore_limit
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    limit = max(1, settings.max_concurrent_transcriptions)
    if (
        _pipeline_semaphore is None
        or (loop is not None and _pipeline_semaphore_loop is not loop)
        or _pipeline_semaphore_limit != limit
    ):
        _pipeline_semaphore = asyncio.Semaphore(limit)
        _pipeline_semaphore_loop = loop
        _pipeline_semaphore_limit = limit
    return _pipeline_semaphore


def spawn_background(coro: Coroutine[Any, Any, Any]) -> asyncio.Task:
    """Schedule a coroutine as a background task while holding a strong reference to it."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


# Projects that were waiting their turn when the app stopped: started again by resume_queued_jobs()
_resumable: Dict[str, List[str]] = {"full": [], "sync": [], "copies": []}


def _queue_resume_enabled() -> bool:
    return os.environ.get("SUBBUILD_DISABLE_QUEUE_RESUME") != "1"


def _waiting_kind(job: Job) -> Optional[str]:
    """"full" / "sync" for a project that never got past the queue, "copies" for a language copy
    still waiting to be translated, None for a run that was really interrupted mid-way."""
    if job.status not in (JobStatus.QUEUED, JobStatus.IDLE):
        return None
    if not job.segments:
        return "sync" if job.job_kind == "sync" else "full"
    if (
        job.status == JobStatus.QUEUED
        and job.enable_translation
        and not job.progress_percent
        and all(not seg.translated_text for seg in job.segments)
    ):
        return "copies"  # made by language_copies.create_language_copies, translation not started
    return None


def recover_interrupted_jobs(resume: Optional[bool] = None) -> int:
    """
    Fix up jobs left in a non-terminal state by a crash or restart. Must be called on
    startup, before any new pipeline is launched. Projects that were still waiting in the queue
    stay QUEUED and are started again by resume_queued_jobs() (unless `resume` is False /
    SUBBUILD_DISABLE_QUEUE_RESUME=1). Jobs that already have subtitles (interrupted while
    translating) are kept usable; others are marked FAILED.
    Returns the number of recovered jobs.
    """
    if resume is None:
        resume = _queue_resume_enabled()
    for ids in _resumable.values():
        ids.clear()
    with Session(engine) as session:
        stale = session.exec(select(Job).where(Job.status.in_(ACTIVE_STATUSES))).all()
        stale = sorted(stale, key=lambda j: j.created_at.replace(tzinfo=None) if j.created_at else datetime.min)
        for job in stale:
            stage = job.status.value
            kind = _waiting_kind(job) if resume else None
            if kind is not None:
                job.status = JobStatus.QUEUED
                job.current_stage = "QUEUED"
                job.progress_percent = 0.0
                _resumable[kind].append(job.id)
            elif job.segments:
                untranslated = 0
                if job.enable_translation:
                    for seg in job.segments:
                        if not seg.translated_text:
                            seg.translation_failed = True
                            untranslated += 1
                            session.add(seg)
                job.status = JobStatus.COMPLETED
                job.progress_percent = 100.0
                job.warning_message = (
                    f"Interrupted during {stage} (server was restarted). "
                    + (f"{untranslated} segment(s) untranslated — use 'Retranslate failed'." if untranslated else "")
                ).strip()
            else:
                job.error_message = f"Interrupted during {stage} (server was restarted)"
                job.status = JobStatus.FAILED
            job.updated_at = _now()
            session.add(job)
        session.commit()
        return len(stale)


def resume_queued_jobs() -> List[str]:
    """Start the projects recover_interrupted_jobs() kept in the queue, oldest first (call from the
    running event loop, after recovery). Returns their ids."""
    from app.core.language_copies import translate_copies

    started: List[str] = []
    for kind in ("full", "sync"):
        for job_id in _resumable[kind]:
            spawn_background(PipelineOrchestrator(job_id=job_id, mode=kind).run())
            started.append(job_id)
    if _resumable["copies"]:
        spawn_background(translate_copies(list(_resumable["copies"])))
        started.extend(_resumable["copies"])
    for ids in _resumable.values():
        ids.clear()
    if started:
        logger.info(f"Resumed {len(started)} queued project(s) after a restart")
    return started


def _norm_text(value: Optional[str]) -> str:
    """Text as compared for "did the user change this line?" (no RTL marks, None == "")."""
    return strip_directional_marks(value) if value else ""


def _parse_words(raw: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else None
    except (ValueError, TypeError):
        return None


def _parse_addressee(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except (ValueError, TypeError):
        return None


def _dump_addressee(record: Any) -> Optional[str]:
    return json.dumps(record, ensure_ascii=False) if isinstance(record, dict) and record else None


def _segment_payload(job_id: str, seg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": seg.get("id"),
        "job_id": job_id,
        "index": seg["index"],
        "start_time": seg["start_time"],
        "end_time": seg["end_time"],
        "original_text": seg["original_text"],
        "translated_text": seg.get("translated_text"),
        "translation_failed": bool(seg.get("translation_failed")),
        "segment_type": seg.get("segment_type", "DIALOGUE"),
        "confidence": seg.get("confidence", 1.0),
        "cps": seg.get("cps", 0.0),
        "words": seg.get("words"),
        "speaker": seg.get("speaker"),
        "addressee": seg.get("addressee"),
    }


class PipelineOrchestrator:
    """
    Runs the pipeline stages for one job and coordinates DB state and WebSocket events.

    mode="full":      probe → extract audio → transcribe → refine → translate
    mode="translate": (re)translate the job's existing segments only
    mode="sync":      probe → extract audio → transcribe (→ on-screen text) → sync the user's subtitle file
    """

    def __init__(
        self,
        job_id: str,
        mode: str = "full",
        api_key: Optional[str] = None,
        only_failed: bool = False,
        rebuild_glossary: bool = False,
        only_indices: Optional[List[int]] = None,
        hint: Optional[str] = None,
        thinking: Optional[str] = None,
        rerun_req: Optional[Any] = None,
    ):
        self.job_id = job_id
        self.mode = mode
        self.api_key = api_key  # kept in memory only
        self.only_failed = only_failed
        self.rebuild_glossary = rebuild_glossary
        self.only_indices = only_indices
        self.hint = hint
        self.thinking = thinking
        self.rerun_req = rerun_req
        self._existing_segments: List[Dict[str, Any]] = []
        self.cancel_event = asyncio.Event()
        self.cancel_flag = threading.Event()
        # The loop the pipeline runs on: cancel_event (an asyncio.Event) may only be set there.
        # Cancel / delete requests arrive on worker threads (sync endpoints).
        try:
            self._loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._gpu_held = False
        self._pipeline_held = False
        self._segments_saved = False
        self._history_recorded = False
        self._prior_usage_dict: Optional[Dict[str, Any]] = None
        self._ctx: Optional[PipelineContext] = None
        self._stage_progress_percent: Optional[float] = None
        # segment id -> (original_text, translated_text) as this run last saw them in the database.
        # Text can be edited while a translation runs; a row whose text no longer matches was changed
        # by the user and must not be overwritten by a translation of the old text.
        self._known_text: Dict[int, Tuple[str, str]] = {}
        # Rows found edited by the user during this run: never written by it again (a retried batch
        # for the same line would otherwise overwrite the edit the second time around)
        self._user_owned: Set[int] = set()
        active_pipelines[job_id] = self

    # ------------------------------------------------------------------ control

    @classmethod
    def cancel_job(cls, job_id: str) -> bool:
        """Signal cancellation to an active job. Returns False if no live pipeline exists."""
        pipeline = active_pipelines.get(job_id)
        if pipeline is None:
            return False
        pipeline.cancel_flag.set()
        pipeline._signal_cancel_event()
        return True

    def _signal_cancel_event(self) -> None:
        """Set cancel_event from any thread. asyncio.Event is not thread-safe: set from a worker
        thread, its waiters are woken late (when something else wakes the loop) or never."""
        loop = self._loop
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if loop is not None and loop is not current and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self.cancel_event.set)
                return
            except RuntimeError:  # the loop closed in between: nobody is waiting any more
                return
        self.cancel_event.set()

    @classmethod
    def is_running(cls, job_id: str) -> bool:
        return job_id in active_pipelines

    @classmethod
    def get_stage_progress(cls, job_id: str) -> Optional[float]:
        """Return the active stage's own 0..100 progress for a running job, if any."""
        pipeline = active_pipelines.get(job_id)
        return pipeline._stage_progress_percent if pipeline is not None else None

    @classmethod
    def get_live_segments(cls, job_id: str) -> List[Dict[str, Any]]:
        """Return in-memory raw segments for a running job before refined segments are saved to DB."""
        from app.utils.srt_formatter import calculate_cps

        pipeline = active_pipelines.get(job_id)
        if pipeline is None or pipeline._segments_saved or pipeline.mode == "sync":
            return []
        ctx = pipeline._ctx
        if ctx is None or not ctx.raw_segments:
            return []
        return [
            {
                "id": None,
                "job_id": job_id,
                "index": raw.index,
                "start_time": raw.start_time,
                "end_time": raw.end_time,
                "original_text": raw.text,
                "translated_text": None,
                "translation_failed": False,
                "segment_type": "DIALOGUE",
                "confidence": raw.confidence,
                "cps": calculate_cps(raw.text, max(0.1, raw.end_time - raw.start_time)),
            }
            for raw in list(ctx.raw_segments)
        ]

    # ------------------------------------------------------------------ helpers

    def _build_context(self) -> Optional[PipelineContext]:
        with Session(engine) as session:
            job = session.get(Job, self.job_id)
            if not job:
                logger.error(f"Job {self.job_id} not found in database.")
                return None
            streams: List[AudioStreamInfo] = []
            if job.audio_streams_json:
                try:
                    streams = [AudioStreamInfo(**s) for s in json.loads(job.audio_streams_json)]
                except Exception:
                    pass
            subtitle_streams: List[SubtitleStreamInfo] = []
            if getattr(job, "subtitle_streams_json", None):
                try:
                    subtitle_streams = [SubtitleStreamInfo(**s) for s in json.loads(job.subtitle_streams_json)]
                except Exception:
                    pass
            glossary = None
            if job.glossary_json:
                try:
                    glossary = json.loads(job.glossary_json)
                except Exception:
                    pass
            speakers: Dict[str, Dict[str, Any]] = {}
            if getattr(job, "speakers_json", None):
                try:
                    parsed_sp = json.loads(job.speakers_json)
                    if isinstance(parsed_sp, dict):
                        speakers = parsed_sp
                except Exception:
                    pass
            if job.usage_json:
                try:
                    self._prior_usage_dict = json.loads(job.usage_json)
                except Exception:
                    self._prior_usage_dict = None
            from app.services.smart_audio_map import resolve_audio_modes

            v_mode, c_mode = resolve_audio_modes(
                vocal_isolation=bool(getattr(job, "vocal_isolation", False)),
                vocal_isolation_mode=getattr(job, "vocal_isolation_mode", None),
                comms_boost=bool(getattr(job, "comms_boost", False)),
                comms_boost_mode=getattr(job, "comms_boost_mode", None),
            )
            ctx = PipelineContext(
                job_id=job.id,
                video_path=job.video_path,
                file_name=job.file_name,
                duration=job.video_duration or 0.0,
                audio_streams=streams,
                subtitle_streams=subtitle_streams,
                selected_audio_stream=job.selected_audio_stream,
                transcription_provider=getattr(job, "transcription_provider", "faster_whisper") or "faster_whisper",
                effective_transcription_provider=getattr(job, "transcription_provider", "faster_whisper") or "faster_whisper",
                vocal_isolation=(v_mode == "on"),
                vocal_isolation_mode=v_mode,
                whisper_model=job.whisper_model,
                source_language=job.source_language,
                detected_language=job.detected_language,
                vad_filter=job.vad_filter,
                condition_on_previous_text=bool(getattr(job, "condition_on_previous_text", False)),
                initial_prompt=getattr(job, "initial_prompt", None),
                comms_boost=(c_mode == "on"),
                comms_boost_mode=c_mode,
                high_speech_sensitivity=getattr(job, "high_speech_sensitivity", False),
                use_embedded_subtitles=getattr(job, "use_embedded_subtitles", True),
                selected_subtitle_stream=getattr(job, "selected_subtitle_stream", None),
                supplement_with_whisper=getattr(job, "supplement_with_whisper", False),
                detect_onscreen_text=job.detect_onscreen_text,
                ocr_source_mode=getattr(job, "ocr_source_mode", "auto") or "auto",
                selected_pgs_stream=getattr(job, "selected_pgs_stream", None),
                pgs_forced_only=bool(getattr(job, "pgs_forced_only", False)),
                pgs_ocr_mode=getattr(job, "pgs_ocr_mode", "vision_batch") or "vision_batch",
                onscreen_sensitivity=getattr(job, "onscreen_sensitivity", 2),
                allow_onscreen_overlap=getattr(job, "allow_onscreen_overlap", True),
                convert_to_metric=getattr(job, "convert_to_metric", False),
                remove_sdh_speakers=getattr(job, "remove_sdh_speakers", False),
                skip_end_credits=getattr(job, "skip_end_credits", True),
                enable_diarization=bool(getattr(job, "enable_diarization", False)),
                speakers=speakers,
                enable_translation=job.enable_translation or self.mode == "translate",
                target_language=job.target_language,
                gemini_model=job.gemini_model,
                gemini_api_key_override=self.api_key,
                context_notes=job.context_notes,
                glossary=glossary,
                glossary_profile=job.glossary_profile,
                rebuild_glossary=self.rebuild_glossary,
                only_failed=self.only_failed,
                only_indices=self.only_indices,
                translation_hint=self.hint,
                gemini_thinking=self.thinking,
                enable_dual_source_pivot=bool(settings.enable_dual_source_pivot and getattr(job, "enable_dual_source_pivot", False)),
                dual_source_en_srt=getattr(job, "dual_source_en_srt", None) if settings.enable_dual_source_pivot else None,
                dual_source_ar_srt=getattr(job, "dual_source_ar_srt", None) if settings.enable_dual_source_pivot else None,
                dual_source_fallback_languages=(
                    json.loads(getattr(job, "dual_source_fallback_languages_json"))
                    if getattr(job, "dual_source_fallback_languages_json", None)
                    else None
                ),
                dual_source_smart_asr_fallback=bool(getattr(job, "dual_source_smart_asr_fallback", True)),
                cancel_flag=self.cancel_flag,
            )
            if self.mode == "sync" and job.sync_source_json:
                source = json.loads(job.sync_source_json)
                ctx.sync_cues = source.get("cues") or []
                ctx.sync_language = source.get("language")
                ctx.sync_use_gemini = bool(source.get("use_gemini", True))
                ctx.sync_file_name = job.sync_file_name
                ctx.enable_translation = False
            ctx.usage = UsageTracker()
            ctx.flex_state = FlexState()
            if self.mode in ("translate", "rerun_stage"):
                loaded_segments = [
                    {
                        "id": s.id,
                        "index": s.index,
                        "start_time": s.start_time,
                        "end_time": s.end_time,
                        "original_text": s.original_text,
                        "translated_text": strip_directional_marks(s.translated_text) if s.translated_text else None,
                        "translation_failed": s.translation_failed,
                        "segment_type": s.segment_type or "DIALOGUE",
                        "confidence": s.confidence,
                        "cps": s.cps,
                        "words": _parse_words(getattr(s, "words_json", None)),
                        "speaker": getattr(s, "speaker", None),
                        "addressee": _parse_addressee(getattr(s, "addressee_json", None)),
                    }
                    for s in job.segments
                ]
                ctx.refined_segments = [dict(s) for s in loaded_segments]
                self._existing_segments = [dict(s) for s in loaded_segments]
                self._remember_text(ctx.refined_segments)
                self._segments_saved = True

            if self.mode == "rerun_stage" and self.rerun_req is not None:
                from app.pipeline.stage_rerun import is_in_range

                req = self.rerun_req
                ctx.range_start = req.start_time
                ctx.range_end = req.end_time
                if req.gemini_model:
                    ctx.gemini_model = req.gemini_model
                if req.thinking:
                    ctx.gemini_thinking = req.thinking
                if req.rebuild_glossary:
                    ctx.rebuild_glossary = True

                has_translations = bool(
                    job.enable_translation
                    or any((s.get("translated_text") or "").strip() for s in self._existing_segments)
                )

                if req.stage == "SCANNING_ONSCREEN":
                    ctx.detect_onscreen_text = True
                    if getattr(req, "ocr_source_mode", None) is not None:
                        ctx.ocr_source_mode = req.ocr_source_mode
                        if req.ocr_source_mode == "pgs":
                            ctx.force_vision_ocr = False
                        elif req.ocr_source_mode == "video_frames":
                            ctx.force_vision_ocr = True
                        else:
                            ctx.force_vision_ocr = bool(req.force_vision)
                    else:
                        ctx.force_vision_ocr = bool(req.force_vision)
                    if getattr(req, "selected_pgs_stream", None) is not None:
                        ctx.selected_pgs_stream = req.selected_pgs_stream
                    if getattr(req, "pgs_forced_only", None) is not None:
                        ctx.pgs_forced_only = bool(req.pgs_forced_only)
                    if getattr(req, "pgs_ocr_mode", None) is not None:
                        ctx.pgs_ocr_mode = req.pgs_ocr_mode
                    ctx.scan_burned_subtitles = bool(req.scan_burned_subtitles)
                    if req.onscreen_sensitivity is not None:
                        ctx.onscreen_sensitivity = int(req.onscreen_sensitivity)
                    ctx.embedded_dialogue_segments = [
                        dict(s)
                        for s in self._existing_segments
                        if (s.get("segment_type") or "DIALOGUE") != "ON_SCREEN"
                    ]
                    ctx.enable_translation = bool(req.auto_translate and has_translations)
                    if ctx.enable_translation:
                        ctx.only_indices = []
                elif req.stage == "TRANSCRIBING":
                    ctx.use_embedded_subtitles = False
                    ctx.supplement_with_whisper = False
                    ctx.detect_onscreen_text = False
                    if req.whisper_model:
                        ctx.whisper_model = req.whisper_model
                    if req.transcription_provider:
                        ctx.transcription_provider = req.transcription_provider
                        ctx.effective_transcription_provider = req.transcription_provider
                    if req.vocal_isolation_mode is not None or req.comms_boost_mode is not None:
                        eff_v, eff_c = resolve_audio_modes(
                            vocal_isolation=ctx.vocal_isolation,
                            vocal_isolation_mode=req.vocal_isolation_mode if req.vocal_isolation_mode is not None else ctx.vocal_isolation_mode,
                            comms_boost=ctx.comms_boost,
                            comms_boost_mode=req.comms_boost_mode if req.comms_boost_mode is not None else ctx.comms_boost_mode,
                        )
                        ctx.vocal_isolation = (eff_v == "on")
                        ctx.vocal_isolation_mode = eff_v
                        ctx.comms_boost = (eff_c == "on")
                        ctx.comms_boost_mode = eff_c
                    if req.high_speech_sensitivity is not None:
                        ctx.high_speech_sensitivity = bool(req.high_speech_sensitivity)
                    if ctx.range_start is not None or ctx.range_end is not None:
                        if ctx.range_end is not None and ctx.duration and float(ctx.range_end) < float(ctx.duration) - 30.0:
                            ctx.skip_end_credits = False
                    ctx.enable_translation = bool(req.auto_translate and has_translations)
                    if ctx.enable_translation:
                        ctx.only_indices = []
                elif req.stage == "DIARIZING":
                    ctx.enable_diarization = True
                    ctx.diarize_min_speakers = req.min_speakers
                    ctx.diarize_max_speakers = req.max_speakers
                    ctx.enable_translation = False
                elif req.stage == "REFINING":
                    ctx.enable_translation = False
                elif req.stage == "TRANSLATING":
                    ctx.enable_translation = True
                    if ctx.range_start is not None or ctx.range_end is not None:
                        ctx.only_indices = [
                            int(s["index"])
                            for s in ctx.refined_segments
                            if is_in_range(s, ctx.range_start, ctx.range_end)
                        ]

            self._ctx = ctx
            return ctx

    def _stages(self, ctx: PipelineContext) -> List[tuple]:
        from app.services.smart_audio_map import resolve_audio_modes

        v_mode, c_mode = resolve_audio_modes(
            vocal_isolation=bool(getattr(ctx, "vocal_isolation", False)),
            vocal_isolation_mode=getattr(ctx, "vocal_isolation_mode", None),
            comms_boost=bool(getattr(ctx, "comms_boost", False)),
            comms_boost_mode=getattr(ctx, "comms_boost_mode", None),
        )
        run_audio_conditioning = (v_mode in ("auto", "on") or c_mode == "auto")

        translate = TranslateStage(on_batch_persist=self._persist_translations)
        if self.mode == "translate":
            return [(JobStatus.TRANSLATING, translate)]
        if self.mode == "rerun_stage" and self.rerun_req is not None:
            from app.pipeline.stage_rerun import RetroactiveDiarizeStage, RetroactiveRefineStage

            req = self.rerun_req
            if req.stage == "SCANNING_ONSCREEN":
                out_ocr: List[tuple] = [(JobStatus.SCANNING_ONSCREEN, OnScreenTextStage())]
                if ctx.enable_translation:
                    out_ocr.append((JobStatus.TRANSLATING, translate))
                return out_ocr
            if req.stage == "TRANSCRIBING":
                out_tr: List[tuple] = [(JobStatus.EXTRACTING_AUDIO, AudioExtractionStage())]
                if run_audio_conditioning:
                    out_tr.append((JobStatus.VOCAL_ISOLATION, VocalIsolationStage()))
                out_tr.append((JobStatus.TRANSCRIBING, TranscribeStage()))
                out_tr.append((JobStatus.REFINING, RefineStage()))
                if ctx.enable_translation:
                    out_tr.append((JobStatus.TRANSLATING, translate))
                return out_tr
            if req.stage == "DIARIZING":
                return [(JobStatus.DIARIZING, RetroactiveDiarizeStage())]
            if req.stage == "REFINING":
                return [(JobStatus.REFINING, RetroactiveRefineStage())]
            if req.stage == "TRANSLATING":
                return [(JobStatus.TRANSLATING, translate)]
        if self.mode == "sync":
            stages_sync: List[tuple] = [
                (JobStatus.PROBING, ProbeStage()),
                (JobStatus.EXTRACTING_AUDIO, AudioExtractionStage()),
            ]
            if run_audio_conditioning:
                stages_sync.append((JobStatus.VOCAL_ISOLATION, VocalIsolationStage()))
            stages_sync.append((JobStatus.TRANSCRIBING, TranscribeStage()))
            if ctx.detect_onscreen_text:
                stages_sync.append((JobStatus.SCANNING_ONSCREEN, OnScreenTextStage()))
            stages_sync.append((JobStatus.SYNCING, SyncStage()))
            return stages_sync
        stages: List[tuple] = [
            (JobStatus.PROBING, ProbeStage()),
            (JobStatus.EXTRACTING_AUDIO, AudioExtractionStage()),
        ]
        if settings.enable_dual_source_pivot and getattr(ctx, "enable_dual_source_pivot", False):
            stages.append((JobStatus.DUAL_SOURCE_SYNC, DualSourceSyncStage()))
        if run_audio_conditioning:
            stages.append((JobStatus.VOCAL_ISOLATION, VocalIsolationStage()))
        stages.append((JobStatus.TRANSCRIBING, TranscribeStage()))
        if ctx.enable_diarization:
            stages.append((JobStatus.DIARIZING, DiarizeStage()))
        if ctx.detect_onscreen_text:
            stages.append((JobStatus.SCANNING_ONSCREEN, OnScreenTextStage()))
        stages.append((JobStatus.REFINING, RefineStage()))
        if ctx.enable_translation:
            stages.append((JobStatus.TRANSLATING, translate))
        return stages

    def _update_job(self, **fields: Any) -> None:
        with Session(engine) as session:
            job = session.get(Job, self.job_id)
            if job:
                for key, value in fields.items():
                    setattr(job, key, value)
                job.updated_at = _now()
                session.add(job)
                session.commit()

    def _current_usage(self, ctx: Optional[PipelineContext] = None) -> Optional[Dict[str, Any]]:
        c = ctx if ctx is not None else self._ctx
        tracker = getattr(c, "usage", None) if c is not None else None
        total = UsageTracker()
        if self._prior_usage_dict:
            total.merge_dict(self._prior_usage_dict)
        if tracker is not None and hasattr(tracker, "to_dict"):
            total.merge_dict(tracker.to_dict())
        return total.to_dict() if total.has_activity() else None

    async def _broadcast(self, payload: Dict[str, Any]) -> None:
        try:
            payload.setdefault("job_id", self.job_id)
            if "usage" not in payload:
                u = self._current_usage()
                if u is not None:
                    payload["usage"] = u
            await ws_manager.broadcast(self.job_id, payload)
        except Exception as exc:
            logger.warning(f"Could not broadcast WebSocket event for job {self.job_id}: {exc}")

    async def _stop_frame_sampling(self, ctx: Optional[PipelineContext]) -> None:
        task = getattr(ctx, "frame_task", None) if ctx is not None else None
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        remove_frames(self.job_id)

    async def _stop_burned_detection(self, ctx: Optional[PipelineContext]) -> None:
        task = getattr(ctx, "burned_task", None) if ctx is not None else None
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _persist_usage(self, ctx: Optional[PipelineContext]) -> None:
        """Persist this run's accumulated Gemini + local AI usage to the job (idempotent)."""
        merged = self._current_usage(ctx)
        if not merged:
            return
        try:
            with Session(engine) as session:
                job = session.get(Job, self.job_id)
                if not job:
                    return
                job.usage_json = json.dumps(merged)
                session.add(job)
                session.commit()
        except Exception as e:  # never break the pipeline over bookkeeping
            logger.warning(f"Could not save Gemini usage: {e}")

    def _delete_audio(self) -> None:
        for candidate in (
            settings.storage_dir / "audio" / f"{self.job_id}.wav",
            settings.storage_dir / "audio" / f"{self.job_id}.slice.wav",
            settings.storage_dir / "vocals" / f"{self.job_id}.conditioned.wav",
            settings.storage_dir / "vocals" / f"{self.job_id}.slice.conditioned.wav",
            settings.storage_dir / "vocals" / f"{self.job_id}.slice.vocals.wav",
        ):
            try:
                if candidate.exists():
                    candidate.unlink()
            except OSError as e:  # pragma: no cover - file locked on Windows etc.
                logger.warning(f"Could not delete {candidate}: {e}")

    async def _acquire_sem_with_cancel(self, sem: asyncio.Semaphore) -> bool:
        acquire = asyncio.ensure_future(sem.acquire())
        cancelled = asyncio.ensure_future(self.cancel_event.wait())
        acquired = False
        try:
            await asyncio.wait({acquire, cancelled}, return_when=asyncio.FIRST_COMPLETED)
            if acquire.done() and not acquire.cancelled() and acquire.exception() is None:
                acquired = True
        finally:
            for t in (acquire, cancelled):
                if not t.done():
                    t.cancel()
            await asyncio.gather(acquire, cancelled, return_exceptions=True)
            if not acquired and acquire.done() and not acquire.cancelled() and acquire.exception() is None:
                # Acquired right as we were cancelled; return the permit immediately.
                sem.release()
        return acquired

    async def _acquire_gpu(self, overall_pct: float) -> None:
        sem = _get_gpu_semaphore()
        if sem.locked():
            self._stage_progress_percent = None
            self._update_job(status=JobStatus.QUEUED, current_stage="QUEUED", progress_percent=overall_pct)
            await self._broadcast({
                "event": "STAGE_PROGRESS",
                "stage": JobStatus.QUEUED.value,
                "progress_percent": overall_pct,
                "stage_progress_percent": None,
                "message": "Waiting for another job to finish transcribing...",
            })
        if await self._acquire_sem_with_cancel(sem):
            self._gpu_held = True
            self._gpu_sem = sem
        if self.cancel_flag.is_set():
            raise PipelineCancelled()

    def _release_gpu(self) -> None:
        if self._gpu_held:
            self._gpu_held = False
            sem = getattr(self, "_gpu_sem", None) or _get_gpu_semaphore()
            self._gpu_sem = None
            sem.release()

    async def _acquire_pipeline_slot(self) -> None:
        if self.mode not in ("full", "sync"):
            return
        from app.core import queue_control

        if queue_control.is_paused():
            self._stage_progress_percent = None
            self._update_job(status=JobStatus.QUEUED, current_stage="QUEUED", progress_percent=0.0)
            await self._broadcast({
                "event": "STAGE_PROGRESS",
                "stage": JobStatus.QUEUED.value,
                "progress_percent": 0.0,
                "stage_progress_percent": None,
                "message": "The queue is paused - it starts when you resume it.",
            })
            await queue_control.wait_until_resumed(self.cancel_event)
            if self.cancel_flag.is_set():
                raise PipelineCancelled()
        sem = _get_pipeline_semaphore()
        if sem.locked():
            self._stage_progress_percent = None
            self._update_job(status=JobStatus.QUEUED, current_stage="QUEUED", progress_percent=0.0)
            await self._broadcast({
                "event": "STAGE_PROGRESS",
                "stage": JobStatus.QUEUED.value,
                "progress_percent": 0.0,
                "stage_progress_percent": None,
                "message": "Waiting in queue for earlier episode to finish...",
            })
        if await self._acquire_sem_with_cancel(sem):
            self._pipeline_held = True
            self._pipeline_sem = sem
        if self.cancel_flag.is_set():
            raise PipelineCancelled()

    def _release_pipeline_slot(self) -> None:
        if self._pipeline_held:
            self._pipeline_held = False
            sem = getattr(self, "_pipeline_sem", None) or _get_pipeline_semaphore()
            self._pipeline_sem = None
            sem.release()

    async def _auto_save_if_enabled(self, ctx: PipelineContext) -> None:
        if self.mode != "full":
            return
        from app.api.routes_export import auto_save_job_srt

        try:
            saved_path = await asyncio.to_thread(auto_save_job_srt, self.job_id)
            if saved_path:
                logger.info(f"Auto-saved SRT next to video: {saved_path}")
        except Exception as exc:
            logger.warning(f"Auto-save SRT failed for job {self.job_id}: {exc}")
            ctx.warnings.append(f"Auto-save SRT failed: {exc}")

    def _save_segments(self, segments: List[Dict[str, Any]]) -> None:
        """Replace the job's segments and write the new DB ids back into the dicts."""
        with Session(engine) as session:
            if session.get(Job, self.job_id) is None:
                # Deleted while running (cancelling only raises a flag): writing now would leave
                # subtitle rows that belong to no project.
                self.cancel_flag.set()
                raise PipelineCancelled()
            for seg in session.exec(select(SubtitleSegmentRecord).where(SubtitleSegmentRecord.job_id == self.job_id)).all():
                session.delete(seg)
            records = []
            for s in segments:
                rec = SubtitleSegmentRecord(
                    job_id=self.job_id,
                    index=s["index"],
                    start_time=s["start_time"],
                    end_time=s["end_time"],
                    original_text=s["original_text"],
                    translated_text=s.get("translated_text"),
                    translation_failed=bool(s.get("translation_failed")),
                    segment_type=s.get("segment_type", "DIALOGUE"),
                    confidence=s.get("confidence", 1.0),
                    cps=s.get("cps", 0.0),
                    words_json=json.dumps(s["words"], ensure_ascii=False) if s.get("words") else None,
                    speaker=s.get("speaker"),
                    addressee_json=_dump_addressee(s.get("addressee")),
                )
                session.add(rec)
                records.append(rec)
            session.commit()
            for s, rec in zip(segments, records):
                s["id"] = rec.id
        self._known_text = {}
        self._remember_text(segments)
        self._segments_saved = True

    def _remember_text(self, segments: List[Dict[str, Any]]) -> None:
        for s in segments:
            if s.get("id") is not None:
                self._known_text[s["id"]] = (_norm_text(s.get("original_text")), _norm_text(s.get("translated_text")))

    def _edited_by_user(self, row: SubtitleSegmentRecord) -> bool:
        if row.id is None:
            return False
        if row.id in self._user_owned:
            return True
        known = self._known_text.get(row.id)
        if known is None or (_norm_text(row.original_text), _norm_text(row.translated_text)) == known:
            return False
        self._user_owned.add(row.id)
        return True

    def _adopt_user_edits(self, segments: List[Dict[str, Any]]) -> int:
        """Copy lines the user edited while this run was going into `segments` before they replace the
        stored rows (a translation run that split lines saves the whole list). Returns how many."""
        ids = [s["id"] for s in segments if s.get("id") is not None]
        if not ids:
            return 0
        adopted = 0
        by_id = {s["id"]: s for s in segments if s.get("id") is not None}
        with Session(engine) as session:
            for row in session.exec(
                select(SubtitleSegmentRecord).where(
                    SubtitleSegmentRecord.job_id == self.job_id, SubtitleSegmentRecord.id.in_(ids)
                )
            ).all():
                tagged = _parse_addressee(getattr(row, "addressee_json", None))
                if tagged and tagged.get("locked") and not (by_id[row.id].get("addressee") or {}).get("locked"):
                    by_id[row.id]["addressee"] = tagged  # a listener the user set by hand during the run
                if self._edited_by_user(row):
                    seg = by_id[row.id]
                    seg["original_text"] = row.original_text
                    seg["translated_text"] = row.translated_text
                    seg["translation_failed"] = bool(row.translation_failed)
                    seg["cps"] = row.cps
                    seg["words"] = _parse_words(getattr(row, "words_json", None))
                    seg["speaker"] = getattr(row, "speaker", None)
                    adopted += 1
        return adopted

    async def _persist_translations(self, batch: List[TranslatableSegment]) -> None:
        """Write translated batches as they arrive, so nothing is lost on a crash."""
        if not batch:
            return
        by_index = {b.index: b for b in batch}
        # Rows are found by their database id, not their number: the numbers change when lines are
        # retimed, inserted or deleted, and a batch must never land on a different line.
        known_ids = {
            s["index"]: s.get("id")
            for s in (self._ctx.refined_segments if self._ctx is not None else []) or []
            if s.get("index") in by_index
        }
        id_to_index = {seg_id: idx for idx, seg_id in known_ids.items() if seg_id is not None}
        without_id = [idx for idx in by_index if known_ids.get(idx) is None]
        with Session(engine) as session:
            from app.utils.srt_formatter import calculate_cps

            matched = []
            if id_to_index:
                for row in session.exec(
                    select(SubtitleSegmentRecord).where(
                        SubtitleSegmentRecord.job_id == self.job_id,
                        SubtitleSegmentRecord.id.in_(list(id_to_index.keys())),
                    )
                ).all():
                    matched.append((id_to_index[row.id], row))
            if without_id:
                for row in session.exec(
                    select(SubtitleSegmentRecord).where(
                        SubtitleSegmentRecord.job_id == self.job_id,
                        SubtitleSegmentRecord.index.in_(without_id),
                    )
                ).all():
                    matched.append((row.index, row))

            seg_by_id = {
                s["id"]: s for s in (self._ctx.refined_segments if self._ctx is not None else []) or []
                if s.get("id") is not None
            }
            stored: Dict[int, Dict[str, Any]] = {}
            for idx, row in matched:
                b = by_index[idx]
                if self._edited_by_user(row):
                    # Changed by the user while this batch was being translated: their text wins. A
                    # source line that changed and has no translation yet is left for "Retranslate failed".
                    if not _norm_text(row.translated_text):
                        row.translation_failed = True
                        session.add(row)
                    seg = seg_by_id.get(row.id)
                    if seg is not None:
                        seg["original_text"] = row.original_text
                        seg["translated_text"] = row.translated_text
                        seg["translation_failed"] = bool(row.translation_failed)
                        seg["cps"] = row.cps
                    logger.info(f"Kept the user's edit of line #{row.index} (not overwritten by the translation)")
                else:
                    row.translated_text = b.translated_text
                    row.translation_failed = b.translation_failed
                    row.cps = calculate_cps(b.translated_text or row.original_text, max(0.1, row.end_time - row.start_time))
                    tagged = _parse_addressee(getattr(row, "addressee_json", None))
                    incoming = getattr(b, "addressee", None)
                    if tagged and tagged.get("locked") and not (incoming or {}).get("locked"):
                        # Set by hand while this batch was out: the user's listener stands
                        seg = seg_by_id.get(row.id)
                        if seg is not None:
                            seg["addressee"] = tagged
                    else:
                        row.addressee_json = _dump_addressee(incoming)
                    session.add(row)
                stored[idx] = {
                    "id": row.id,
                    "original_text": row.original_text,
                    "translated_text": row.translated_text,
                    "translation_failed": bool(row.translation_failed),
                    "addressee": _parse_addressee(getattr(row, "addressee_json", None)),
                }
            session.commit()
            for value in stored.values():
                self._known_text[value["id"]] = (_norm_text(value["original_text"]), _norm_text(value["translated_text"]))
        await self._broadcast({
            "event": "BATCH_TRANSLATED",
            "segments_batch": [
                {
                    "id": stored.get(b.index, {}).get("id"),
                    "job_id": self.job_id,
                    "index": b.index,
                    "start_time": b.start_time,
                    "end_time": b.end_time,
                    "original_text": stored.get(b.index, {}).get("original_text", b.original_text),
                    "translated_text": stored.get(b.index, {}).get("translated_text", b.translated_text),
                    "translation_failed": stored.get(b.index, {}).get("translation_failed", b.translation_failed),
                    "segment_type": b.segment_type,
                    "speaker": b.speaker,
                    "addressee": stored.get(b.index, {}).get("addressee", getattr(b, "addressee", None)),
                }
                for b in batch
            ],
        })

    # ------------------------------------------------------------------ main

    async def run(self) -> None:
        """Run the pipeline lifecycle for the job (its log lines also go to the job's own log)."""
        self._loop = asyncio.get_running_loop()
        with job_context(self.job_id):
            await self._run()

    async def _run(self) -> None:
        ctx: Optional[PipelineContext] = None
        try:
            await self._acquire_pipeline_slot()
            ctx = self._build_context()
            if ctx is None:
                return
            log_job_start(ctx, self.mode, self.only_failed, self.rebuild_glossary, self.only_indices, self.hint)
            stages = self._stages(ctx)
            total_weight = sum(STAGE_WEIGHTS[s] for s, _ in stages) or 1
            done_weight = 0.0

            for stage_status, stage in stages:
                ctx.raise_if_cancelled()
                weight = STAGE_WEIGHTS[stage_status]
                base_pct = done_weight / total_weight * 100

                if (
                    getattr(ctx, "dual_source_active", False)
                    and (
                        stage_status == JobStatus.DIARIZING
                        or (
                            stage_status == JobStatus.SCANNING_ONSCREEN
                            and bool(getattr(ctx, "onscreen_segments", None))
                        )
                        or (
                            stage_status == JobStatus.VOCAL_ISOLATION
                            and (
                                not getattr(ctx, "supplement_with_whisper", False)
                                or getattr(ctx, "dual_source_gap_only_supplement", False)
                            )
                        )
                        or (
                            not getattr(ctx, "supplement_with_whisper", False)
                            and stage_status == JobStatus.TRANSCRIBING
                        )
                    )
                ):
                    logger.info(f"Stage {stage_status.value} skipped (Dual-Source Pivot active)")
                    done_weight += weight
                    continue

                if (
                    self.mode == "rerun_stage"
                    and stage_status == JobStatus.TRANSLATING
                    and ctx.only_indices is not None
                    and len(ctx.only_indices) == 0
                ):
                    logger.info("Skipping TRANSLATING after stage re-run: no target segments in range")
                    done_weight += weight
                    continue

                if (
                    getattr(ctx, "dual_source_audio_deferred", False)
                    and (not ctx.audio_wav_path or not Path(ctx.audio_wav_path).is_file())
                ):
                    stage_needs_wav = (
                        (stage_status == JobStatus.VOCAL_ISOLATION and (
                            not ctx.embedded_dialogue_segments or ctx.supplement_with_whisper or ctx.enable_diarization
                        ))
                        or (stage_status == JobStatus.TRANSCRIBING and (
                            not ctx.embedded_dialogue_segments or ctx.supplement_with_whisper
                        ))
                        or (stage_status == JobStatus.DIARIZING and bool(ctx.enable_diarization))
                    )
                    if stage_needs_wav:
                        logger.info(f"Extracting deferred audio WAV on demand for stage {stage_status.value}")
                        await ensure_audio_extracted(ctx)

                if stage_status == JobStatus.VOCAL_ISOLATION:
                    if not ctx.embedded_dialogue_segments or ctx.supplement_with_whisper or ctx.enable_diarization:
                        if not self._gpu_held:
                            await self._acquire_gpu(round(base_pct, 1))
                elif stage_status == JobStatus.TRANSCRIBING:
                    if not ctx.embedded_dialogue_segments or ctx.supplement_with_whisper:
                        if not self._gpu_held:
                            await self._acquire_gpu(round(base_pct, 1))

                self._stage_progress_percent = 0.0
                self._update_job(
                    status=stage_status,
                    current_stage=stage.name,
                    progress_percent=round(base_pct, 1),
                    error_message=None,
                    warning_message=None,
                )
                await self._broadcast({
                    "event": "STAGE_PROGRESS",
                    "stage": stage_status.value,
                    "progress_percent": round(base_pct, 1),
                    "stage_progress_percent": 0.0,
                })

                logger.info(f"Stage {stage_status.value} started")
                began = time.monotonic()
                await stage.execute(ctx, on_progress=self._progress_callback(stage_status, base_pct, weight / total_weight))
                logger.info(f"Stage {stage_status.value} finished in {time.monotonic() - began:.1f}s")
                done_weight += weight

                if stage_status == JobStatus.PROBING:
                    self._update_job(
                        video_duration=ctx.duration,
                        audio_streams_json=json.dumps([s.model_dump() for s in ctx.audio_streams]),
                        subtitle_streams_json=json.dumps([s.model_dump() for s in ctx.subtitle_streams]),
                    )
                elif stage_status == JobStatus.EXTRACTING_AUDIO:
                    # Defer frame sampling until DualSourceSyncStage decides whether Vision OCR is needed,
                    # and skip background sampling on targeted stage re-runs.
                    if self.mode != "rerun_stage" and not (
                        settings.enable_dual_source_pivot and getattr(ctx, "enable_dual_source_pivot", False)
                    ):
                        OnScreenTextStage.start_frame_sampling(ctx)
                    if self.mode == "sync" and settings.sync_detect_burned_in:
                        from app.pipeline.sync_burned import detect_burned_subtitles

                        ctx.burned_task = asyncio.ensure_future(
                            detect_burned_subtitles(ctx.video_path, ctx.cancel_flag, settings.sync_burned_in_fps))
                elif stage_status == JobStatus.DUAL_SOURCE_SYNC:
                    if getattr(ctx, "dual_source_report", None) is not None:
                        self._update_job(
                            dual_source_report_json=json.dumps(ctx.dual_source_report, ensure_ascii=False),
                            detected_language=ctx.detected_language,
                        )
                    if getattr(ctx, "dual_source_active", False):
                        if not getattr(ctx, "supplement_with_whisper", False):
                            self._delete_audio()
                    else:
                        OnScreenTextStage.start_frame_sampling(ctx)
                elif stage_status == JobStatus.TRANSCRIBING:
                    try:
                        from app.core.user_settings import load_settings

                        if load_settings().cost_saver_mode:
                            transcriber = getattr(stage, "_last_transcriber", None) or getattr(stage, "_transcriber", None)
                            unload = getattr(transcriber, "unload_model", None)
                            if callable(unload):
                                unload()
                    except Exception as e:
                        logger.debug(f"Could not unload Whisper model after transcription: {e}")
                    self._release_gpu()
                    if self.mode == "rerun_stage" and ctx.range_start:
                        from app.pipeline.stage_rerun import shift_context_after_slice

                        shift_context_after_slice(ctx, float(ctx.range_start))
                    if self.mode != "sync" and not ctx.enable_diarization:  # defer deletion if diarization needs the WAV
                        self._delete_audio()
                    self._update_job(detected_language=ctx.detected_language)
                elif stage_status == JobStatus.DIARIZING:
                    if self.mode == "rerun_stage":
                        assigned_by_id = {
                            s["id"]: s.get("speaker")
                            for s in ctx.refined_segments
                            if s.get("id") is not None
                        }
                        self._adopt_user_edits(ctx.refined_segments)
                        for s in ctx.refined_segments:
                            sid = s.get("id")
                            if sid is not None and sid in assigned_by_id:
                                s["speaker"] = assigned_by_id[sid]
                        diarize_fields: Dict[str, Any] = {
                            "enable_diarization": True,
                            "speakers_json": json.dumps(ctx.speakers or {}, ensure_ascii=False),
                        }
                        if ctx.glossary is not None:
                            diarize_fields["glossary_json"] = json.dumps(ctx.glossary, ensure_ascii=False)
                        self._update_job(**diarize_fields)
                        self._save_segments(ctx.refined_segments)
                        await self._broadcast({
                            "event": "SEGMENTS_REFINED",
                            "stage": JobStatus.DIARIZING.value,
                            "progress_percent": round(done_weight / total_weight * 100, 1),
                            "segments_batch": [_segment_payload(self.job_id, s) for s in ctx.refined_segments],
                        })
                    elif ctx.speakers:
                        self._update_job(speakers_json=json.dumps(ctx.speakers, ensure_ascii=False))
                    self._delete_audio()
                elif stage_status == JobStatus.SCANNING_ONSCREEN:
                    await self._stop_frame_sampling(ctx)
                    if self.mode == "rerun_stage":
                        from app.pipeline.stage_rerun import merge_ocr_rerun

                        self._adopt_user_edits(self._existing_segments)
                        merged, new_indices = merge_ocr_rerun(
                            self._existing_segments,
                            ctx.onscreen_segments,
                            ctx.foreign_ocr_segments,
                            range_start=ctx.range_start,
                            range_end=ctx.range_end,
                            allow_overlap=ctx.allow_onscreen_overlap,
                        )
                        ctx.refined_segments = merged
                        if ctx.enable_translation:
                            ctx.only_indices = new_indices
                        self._update_job(detect_onscreen_text=True)
                        self._save_segments(ctx.refined_segments)
                        await self._broadcast({
                            "event": "SEGMENTS_REFINED",
                            "stage": JobStatus.SCANNING_ONSCREEN.value,
                            "progress_percent": round(done_weight / total_weight * 100, 1),
                            "segments_batch": [_segment_payload(self.job_id, s) for s in ctx.refined_segments],
                        })
                elif stage_status == JobStatus.REFINING:
                    if self.mode == "rerun_stage" and self.rerun_req is not None:
                        if self.rerun_req.stage == "TRANSCRIBING":
                            from app.pipeline.stage_rerun import merge_transcribe_rerun

                            self._adopt_user_edits(self._existing_segments)
                            merged, new_indices = merge_transcribe_rerun(
                                self._existing_segments,
                                ctx.refined_segments,
                                range_start=ctx.range_start,
                                range_end=ctx.range_end,
                                allow_overlap=ctx.allow_onscreen_overlap,
                            )
                            ctx.refined_segments = merged
                            if ctx.enable_translation:
                                ctx.only_indices = new_indices
                        else:
                            self._adopt_user_edits(ctx.refined_segments)
                    if ctx.speakers or ctx.glossary is not None:
                        refine_fields: Dict[str, Any] = {}
                        if ctx.speakers:
                            refine_fields["speakers_json"] = json.dumps(ctx.speakers, ensure_ascii=False)
                        if ctx.glossary is not None:
                            refine_fields["glossary_json"] = json.dumps(ctx.glossary, ensure_ascii=False)
                        self._update_job(**refine_fields)
                    self._save_segments(ctx.refined_segments)
                    await self._broadcast({
                        "event": "SEGMENTS_REFINED",
                        "stage": JobStatus.REFINING.value,
                        "progress_percent": round(done_weight / total_weight * 100, 1),
                        "segments_batch": [_segment_payload(self.job_id, s) for s in ctx.refined_segments],
                    })
                elif stage_status == JobStatus.SYNCING:
                    self._save_segments(ctx.refined_segments)
                    self._update_job(
                        target_language=ctx.target_language,
                        sync_report_json=json.dumps(ctx.sync_report or {}, ensure_ascii=False),
                    )
                    self._delete_audio()
                    await self._broadcast({
                        "event": "SEGMENTS_REFINED",
                        "stage": JobStatus.SYNCING.value,
                        "progress_percent": round(done_weight / total_weight * 100, 1),
                        "segments_batch": [_segment_payload(self.job_id, s) for s in ctx.refined_segments],
                    })
                elif stage_status == JobStatus.TRANSLATING:
                    if ctx.glossary is not None or ctx.speakers:
                        fields: Dict[str, Any] = {}
                        if ctx.glossary is not None:
                            fields["glossary_json"] = json.dumps(ctx.glossary, ensure_ascii=False)
                        if ctx.speakers:
                            fields["speakers_json"] = json.dumps(ctx.speakers, ensure_ascii=False)
                        self._update_job(**fields)
                    if (
                        any(s.get("id") is None for s in ctx.refined_segments)
                        or len(ctx.refined_segments) != len(self._known_text)
                    ):
                        # Lines were split or merged: the whole list replaces the stored rows, so keep edits first
                        self._adopt_user_edits(ctx.refined_segments)
                        self._save_segments(ctx.refined_segments)
                        await self._broadcast({
                            "event": "SEGMENTS_REFINED",
                            "stage": JobStatus.TRANSLATING.value,
                            "progress_percent": round(done_weight / total_weight * 100, 1),
                            "segments_batch": [_segment_payload(self.job_id, s) for s in ctx.refined_segments],
                        })

            ctx.raise_if_cancelled()
            await self._auto_save_if_enabled(ctx)
            warnings = [w for w in [*ctx.warnings, ctx.translation_warning] if w]
            fallbacks = ctx.usage.flex_fallbacks() if hasattr(ctx.usage, "flex_fallbacks") else 0
            if fallbacks:
                switched = sorted(getattr(ctx.flex_state, "disabled", ()) or ())
                flex_ok = sum(s.flex_requests for s in ctx.usage.stages.values()) if hasattr(ctx.usage, "stages") else 0
                warnings.append(
                    f"Flex was busy on {fallbacks} Gemini request(s) (ran on Standard tier; {flex_ok} completed on Flex)."
                    + (f" Flex was in cooldown at job end for {', '.join(switched)}."
                       if switched else "")
                )
            warning = " ".join(warnings) or None
            self._persist_usage(ctx)
            # Before the final status: from that moment the job may be started again, and the
            # history step (a thread hop) must not leave a window where it still counts as running
            await self._record_history()
            if self.mode == "full":
                # Before COMPLETED: whoever sees this project finish already sees its language copies
                await self._start_language_copies()
            self._stage_progress_percent = None
            self._update_job(
                status=JobStatus.COMPLETED,
                current_stage="COMPLETED",
                progress_percent=100.0,
                speed_factor=None,
                eta_seconds=None,
                warning_message=warning,
            )
            await self._broadcast({
                "event": "JOB_COMPLETED",
                "stage": "COMPLETED",
                "progress_percent": 100.0,
                "message": warning or (sync_summary(ctx.sync_report) if ctx.sync_report
                                       else "All pipeline stages completed successfully"),
            })

        except PipelineCancelled:
            await self._record_history()  # a cancelled run still keeps what it translated
            await self._handle_cancellation()
        except Exception as exc:
            await self._record_history()  # so does a failed one
            if self.cancel_flag.is_set():
                await self._handle_cancellation()
            else:
                logger.exception(f"Pipeline failed for job {self.job_id}: {exc}")
                await self._handle_failure(str(exc))
        finally:
            try:
                self._release_gpu()
                self._release_pipeline_slot()
                self._delete_audio()
                await self._stop_frame_sampling(ctx)
                await self._stop_burned_detection(ctx)
                self._persist_usage(ctx)
                await self._record_history()  # no-op unless an unexpected exit skipped it above
                log_job_summary(self.job_id, ctx)
            finally:
                active_pipelines.pop(self.job_id, None)

    async def _start_language_copies(self) -> None:
        """The extra target languages asked for at creation: a translated copy per language."""
        try:
            from app.core.language_copies import start_pending_copies

            ids = await start_pending_copies(self.job_id)
            if ids:
                await self._broadcast({"event": "LANGUAGE_COPIES_CREATED", "job_ids": ids})
        except Exception as e:  # the project itself is done; a failed copy must not change that
            logger.warning(f"Could not start the extra languages of {self.job_id}: {e}")

    async def _record_history(self) -> None:
        """A (re)translation or proactive stage re-run of a finished project becomes one step of its edit history.

        record_job takes the job's threading.Lock, which a request (e.g. a long /retime) may hold:
        it runs in a worker thread so the event loop never waits on it.
        """
        if self.mode not in ("translate", "rerun_stage") or self._history_recorded:
            return
        self._history_recorded = True
        from app.core.edit_history import record_job

        if self.mode == "rerun_stage" and self.rerun_req is not None:
            is_ranged = self.rerun_req.start_time is not None or self.rerun_req.end_time is not None
            details: Dict[str, Any] = {
                "stage": self.rerun_req.stage,
                "scope": "range" if is_ranged else "full",
            }
            if self.rerun_req.start_time is not None:
                details["start_time"] = round(float(self.rerun_req.start_time), 2)
            if self.rerun_req.end_time is not None:
                details["end_time"] = round(float(self.rerun_req.end_time), 2)
            action = "rerun_stage"
        elif self.only_indices:
            details = {"scope": "rows", "count": len(self.only_indices)}
            action = "translate"
        else:
            details = {"scope": "failed" if self.only_failed else "all"}
            action = "translate"
        try:
            await asyncio.to_thread(record_job, self.job_id, engine, action, details)
        except Exception as e:  # history must never break the pipeline
            logger.warning(f"Could not record edit history for {self.job_id}: {e}")

    def _progress_callback(self, stage_status: JobStatus, base_pct: float, share: float):
        last_db_write = [0.0]

        async def _on_stage_progress(
            pct: float,
            speed: Optional[float],
            eta: Optional[float],
            msg: Optional[str],
            extra: Optional[Any],
        ) -> None:
            if self.cancel_flag.is_set():
                return
            stage_pct = round(max(0.0, min(100.0, float(pct))), 1)
            self._stage_progress_percent = stage_pct
            overall_pct = round(base_pct + stage_pct * share, 1)
            payload: Dict[str, Any] = {
                "event": "STAGE_PROGRESS",
                "stage": stage_status.value,
                "progress_percent": overall_pct,
                "stage_progress_percent": stage_pct,
                "speed_factor": speed,
                "eta_seconds": eta,
                "message": msg,
            }
            if isinstance(extra, RawSegment) and self.mode not in ("sync", "rerun_stage"):
                payload["event"] = "SEGMENT_CREATED"
                payload["segment"] = {
                    "job_id": self.job_id,
                    "index": extra.index,
                    "start_time": extra.start_time,
                    "end_time": extra.end_time,
                    "original_text": extra.text,
                    "translated_text": None,
                    "confidence": extra.confidence,
                }
            elif isinstance(extra, list):
                # Translated batches are broadcast by _persist_translations
                payload["event"] = "STAGE_PROGRESS"
            # Persist progress occasionally so a page reload shows a sensible state
            if overall_pct - last_db_write[0] >= 2:
                last_db_write[0] = overall_pct
                self._update_job(progress_percent=overall_pct, speed_factor=speed, eta_seconds=eta)
                self._persist_usage(self._ctx)
            await self._broadcast(payload)

        return _on_stage_progress

    async def _handle_cancellation(self) -> None:
        self._stage_progress_percent = None
        if self.mode in ("translate", "rerun_stage"):
            # Existing subtitles remain intact; only the post-run operation was stopped.
            warn_msg = (
                "Stage re-run cancelled — existing subtitles were kept."
                if self.mode == "rerun_stage"
                else "Translation cancelled — some segments may be untranslated."
            )
            short_msg = "Stage re-run cancelled" if self.mode == "rerun_stage" else "Translation cancelled"
            self._update_job(
                status=JobStatus.COMPLETED,
                current_stage="COMPLETED",
                progress_percent=100.0,
                speed_factor=None,
                eta_seconds=None,
                warning_message=warn_msg,
            )
            await self._broadcast({"event": "JOB_COMPLETED", "stage": "COMPLETED", "progress_percent": 100.0,
                                   "message": short_msg})
            return
        self._update_job(status=JobStatus.CANCELLED, current_stage="CANCELLED", speed_factor=None, eta_seconds=None)
        await self._broadcast({
            "event": "JOB_CANCELLED",
            "stage": "CANCELLED",
            "progress_percent": 0.0,
            "message": "Job cancelled by user",
        })

    async def _handle_failure(self, error_message: str) -> None:
        self._stage_progress_percent = None
        if self.mode == "rerun_stage":
            warn_msg = f"Stage re-run failed: {error_message}"
            self._update_job(
                status=JobStatus.COMPLETED,
                current_stage="COMPLETED",
                progress_percent=100.0,
                speed_factor=None,
                eta_seconds=None,
                warning_message=warn_msg,
            )
            await self._broadcast({
                "event": "JOB_COMPLETED",
                "stage": "COMPLETED",
                "progress_percent": 100.0,
                "message": warn_msg,
            })
            return
        self._update_job(status=JobStatus.FAILED, error_message=error_message, speed_factor=None, eta_seconds=None)
        await self._broadcast({
            "event": "JOB_FAILED",
            "stage": "FAILED",
            "progress_percent": 0.0,
            "message": error_message,
        })
