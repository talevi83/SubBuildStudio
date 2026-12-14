import asyncio
import threading
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from app.models.schemas import AudioStreamInfo, SubtitleStreamInfo


class PipelineCancelled(Exception):
    """Raised inside a stage when the user cancelled the job."""


@dataclass
class TranscribedWord:
    word: str
    start: float
    end: float
    probability: float = 1.0
    speaker: Optional[str] = None


@dataclass
class RawSegment:
    index: int
    start_time: float
    end_time: float
    text: str
    confidence: float = 1.0
    words: List[TranscribedWord] = field(default_factory=list)
    speaker: Optional[str] = None


@dataclass
class PipelineContext:
    job_id: str
    video_path: str
    file_name: str
    audio_wav_path: Optional[str] = None
    raw_audio_wav_path: Optional[str] = None
    selected_audio_stream: int = 0
    duration: float = 0.0
    video_metadata: Dict[str, Any] = field(default_factory=dict)
    audio_streams: List[AudioStreamInfo] = field(default_factory=list)
    subtitle_streams: List[SubtitleStreamInfo] = field(default_factory=list)
    transcription_provider: str = "faster_whisper"
    effective_transcription_provider: str = "faster_whisper"
    vocal_isolation: bool = False
    vocal_isolation_mode: Optional[str] = None
    isolated_vocals_path: Optional[str] = None
    smart_audio_summary: Optional[str] = None
    whisper_model: str = "medium"
    source_language: Optional[str] = "auto"
    detected_language: Optional[str] = None
    vad_filter: bool = True
    condition_on_previous_text: bool = False
    initial_prompt: Optional[str] = None
    comms_boost: bool = False
    comms_boost_mode: Optional[str] = None
    high_speech_sensitivity: bool = False
    use_embedded_subtitles: bool = True
    selected_subtitle_stream: Optional[int] = None
    supplement_with_whisper: bool = False
    detect_onscreen_text: bool = False
    ocr_source_mode: str = "auto"
    selected_pgs_stream: Optional[int] = None
    pgs_forced_only: bool = False
    pgs_ocr_mode: str = "vision_batch"
    onscreen_sensitivity: int = 2
    allow_onscreen_overlap: bool = True
    convert_to_metric: bool = False
    remove_sdh_speakers: bool = False
    skip_end_credits: bool = True
    enable_diarization: bool = False
    diarization_timeline: List[Dict[str, Any]] = field(default_factory=list)
    # assess_diarization() result: which speaker ids may drive gender/listener inference
    diarization_quality: Optional[Dict[str, Any]] = None
    speakers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    enable_translation: bool = False
    target_language: str = "Hebrew"
    gemini_model: str = "gemini-3.8-flash"
    gemini_api_key_override: Optional[str] = None
    context_notes: Optional[str] = None
    glossary: Optional[Dict[str, Any]] = None
    glossary_profile: Optional[str] = None  # shared series glossary (see core/glossary_profiles.py)
    rebuild_glossary: bool = False
    only_failed: bool = False  # translation-only runs: retry just the failed segments
    only_indices: Optional[List[int]] = None  # translation-only runs: translate just these segment indices
    gemini_thinking: Optional[str] = None  # per-run override of the translation thinking level
    translation_hint: Optional[str] = None  # note that applies only to the rows being re-translated
    raw_segments: List[RawSegment] = field(default_factory=list)
    # Embedded full dialogue subtitle track extracted from video container (skips Whisper transcription)
    embedded_dialogue_segments: List[Dict[str, Any]] = field(default_factory=list)
    embedded_subtitle_stream: Optional[SubtitleStreamInfo] = None
    # Embedded SDH speaker turns (e.g. "JOHN: ...") used to enrich speaker ID and character glossary
    sdh_speaker_turns: List[Any] = field(default_factory=list)
    sdh_speakers_track_desc: Optional[str] = None
    # ON_SCREEN segments from forced tracks / frame OCR, merged into the timeline by RefineStage
    onscreen_segments: List[Dict[str, Any]] = field(default_factory=list)
    # Passages spoken in another language (or speech Whisper produced nothing for):
    # [{"start", "end", "language", "probability", "reason"}]
    foreign_spans: List[Dict[str, Any]] = field(default_factory=list)
    # Fallback text for those passages: Whisper re-run in the passage's own language
    foreign_audio_segments: List[RawSegment] = field(default_factory=list)
    # Preferred text for those passages: the show's burned-in (or forced-track) subtitles
    foreign_ocr_segments: List[Dict[str, Any]] = field(default_factory=list)
    # Background ffmpeg frame sampling started early so it overlaps with transcription
    frame_task: Optional[Any] = None
    # Visual end-credits roll spans [(start, end), ...] detected from grayscale thumbnails
    visual_credit_spans: List[Any] = field(default_factory=list)
    # Exact Gemini token usage / cost of this run, per stage
    usage: Any = None
    # Flex tier bookkeeping shared by every Gemini call of this run (see providers/gemini_calls.py)
    flex_state: Any = None
    # Non-fatal notes shown to the user when the job completes
    warnings: List[str] = field(default_factory=list)
    refined_segments: List[Dict[str, Any]] = field(default_factory=list)
    translated_segments: List[Dict[str, Any]] = field(default_factory=list)
    translation_warning: Optional[str] = None
    # "Sync existing subtitles" jobs: the user's cues ([{start, end, text, position, kind}]),
    # their language, whether Gemini may match lines to the speech, and the result summary
    sync_cues: Optional[List[Dict[str, Any]]] = None
    sync_file_name: Optional[str] = None
    sync_language: Optional[str] = None
    sync_use_gemini: bool = True
    sync_report: Optional[Dict[str, Any]] = None
    # Embedded Dual-Source (EN + AR) pivot mode fields
    enable_dual_source_pivot: bool = False
    dual_source_en_srt: Optional[str] = None
    dual_source_ar_srt: Optional[str] = None
    dual_source_fallback_languages: Optional[List[str]] = None
    dual_source_smart_asr_fallback: bool = True
    dual_source_primary_lang: Optional[str] = None
    dual_source_anchor_lang: Optional[str] = None
    dual_source_secondary_anchor_lang: Optional[str] = None
    dual_source_pair_mode: Optional[str] = None
    dual_source_active: bool = False
    dual_source_audio_deferred: bool = False
    dual_source_gap_only_supplement: bool = False
    dual_source_report: Optional[Dict[str, Any]] = None
    # Background burned-in subtitle detection (started right after audio extraction)
    burned_task: Optional[Any] = None
    # Optional time-range bounds (seconds) when re-running a stage on a marked waveform section
    range_start: Optional[float] = None
    range_end: Optional[float] = None
    force_vision_ocr: bool = False
    scan_burned_subtitles: bool = False
    diarize_min_speakers: Optional[int] = None
    diarize_max_speakers: Optional[int] = None
    # Thread-safe flag so worker threads (Whisper) can observe cancellation
    cancel_flag: threading.Event = field(default_factory=threading.Event)

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_flag.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancel_flag.is_set():
            raise PipelineCancelled()

    async def run_cancellable(self, awaitable: Any, poll_seconds: float = 0.25) -> Any:
        """Await `awaitable`, but stop it within ~poll_seconds of a cancel request.

        An AI request can take minutes; without this, Cancel would only take effect when the
        request in flight returns. The work is cancelled and PipelineCancelled is raised.
        """
        task = asyncio.ensure_future(awaitable)
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=poll_seconds)
                if done:
                    return task.result()
                if self.cancel_flag.is_set():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise PipelineCancelled()
        except asyncio.CancelledError:
            task.cancel()
            raise

    @property
    def effective_source_language(self) -> Optional[str]:
        from app.utils.languages import language_code

        if self.embedded_subtitle_stream and getattr(self.embedded_subtitle_stream, "language", None):
            sub_lang = self.embedded_subtitle_stream.language.strip().lower()
            if sub_lang not in ("und", "unknown", "none", "auto", ""):
                return language_code(self.embedded_subtitle_stream.language) or self.embedded_subtitle_stream.language
        if self.source_language and self.source_language.lower() not in ("auto", "none"):
            return language_code(self.source_language) or self.source_language
        return language_code(self.detected_language) or self.detected_language
