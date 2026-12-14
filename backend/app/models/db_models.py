from datetime import datetime, timezone
from enum import Enum
from typing import Optional, List
from sqlalchemy import Column, LargeBinary
from sqlalchemy import UniqueConstraint
from sqlmodel import SQLModel, Field, Relationship


class JobStatus(str, Enum):
    IDLE = "IDLE"
    QUEUED = "QUEUED"
    PROBING = "PROBING"
    EXTRACTING_AUDIO = "EXTRACTING_AUDIO"
    DUAL_SOURCE_SYNC = "DUAL_SOURCE_SYNC"
    VOCAL_ISOLATION = "VOCAL_ISOLATION"
    TRANSCRIBING = "TRANSCRIBING"
    DIARIZING = "DIARIZING"
    SCANNING_ONSCREEN = "SCANNING_ONSCREEN"
    REFINING = "REFINING"
    TRANSLATING = "TRANSLATING"
    SYNCING = "SYNCING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class SegmentType(str, Enum):
    DIALOGUE = "DIALOGUE"    # regular speech
    COMMS = "COMMS"          # radio / walkie-talkie transmissions
    ON_SCREEN = "ON_SCREEN"  # burned-in titles, signs, forced narratives
    FOREIGN = "FOREIGN"      # speech in another language than the rest (e.g. Russian in an English show)


class SubtitleSegmentRecord(SQLModel, table=True):
    """Database entity representing an individual subtitle segment block."""
    __tablename__ = "subtitle_segments"

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str = Field(index=True, foreign_key="jobs.id")
    index: int = Field(index=True)
    start_time: float
    end_time: float
    original_text: str
    translated_text: Optional[str] = None
    translation_failed: bool = Field(default=False)
    segment_type: str = Field(default=SegmentType.DIALOGUE.value)
    confidence: Optional[float] = 1.0
    cps: Optional[float] = 0.0
    words_json: Optional[str] = None
    speaker: Optional[str] = Field(default=None, index=True)
    # Who the line is spoken to: JSON {"gender", "number", "target", "label", "confidence", "source",
    # "locked", "used"} (see app/pipeline/addressee.py); None when nothing is known or needed
    addressee_json: Optional[str] = None

    job: Optional["Job"] = Relationship(back_populates="segments")


class Job(SQLModel, table=True):
    """Database entity representing a video subtitling job."""
    __tablename__ = "jobs"

    id: str = Field(primary_key=True, index=True)
    video_path: str
    file_name: str
    file_size: Optional[int] = None
    # True when video_path points at a copy inside storage/uploads that this app owns
    # (and may delete together with the job).
    is_upload: bool = Field(default=False)
    status: JobStatus = Field(default=JobStatus.IDLE)
    current_stage: Optional[str] = None
    progress_percent: float = Field(default=0.0)
    speed_factor: Optional[float] = None
    eta_seconds: Optional[float] = None
    error_message: Optional[str] = None
    # Non-fatal problems on a finished job (e.g. some segments failed to translate)
    warning_message: Optional[str] = None
    video_duration: Optional[float] = None
    audio_streams_json: Optional[str] = None  # JSON encoded list of discovered audio streams
    subtitle_streams_json: Optional[str] = None  # JSON encoded list of discovered subtitle streams
    selected_audio_stream: int = Field(default=0)
    transcription_provider: str = Field(default="faster_whisper")
    whisper_model: str = Field(default="medium")
    vocal_isolation: bool = Field(default=False)
    vocal_isolation_mode: str = Field(default="off")  # "off", "auto", or "on"
    source_language: Optional[str] = Field(default="auto")
    detected_language: Optional[str] = None  # ISO code reported by Whisper
    vad_filter: bool = Field(default=True)
    condition_on_previous_text: bool = Field(default=False)
    initial_prompt: Optional[str] = None
    # Radio/walkie-talkie friendly audio filtering and Whisper decoding
    comms_boost: bool = Field(default=False)
    comms_boost_mode: str = Field(default="off")  # "off", "auto", or "on"
    # High speech sensitivity: relaxed VAD & decoding thresholds to catch whispers
    high_speech_sensitivity: bool = Field(default=False)
    # Extract embedded text-based full dialogue subtitles instead of running Whisper
    use_embedded_subtitles: bool = Field(default=True)
    selected_subtitle_stream: Optional[int] = Field(default=None)
    # Transcribe with Whisper alongside existing/embedded subtitles to detect and supplement missing speech
    supplement_with_whisper: bool = Field(default=False)
    # Forced subtitle tracks + Gemini Vision scan for burned-in narrative text
    detect_onscreen_text: bool = Field(default=False)
    ocr_source_mode: str = Field(default="auto")  # "auto", "pgs", or "video_frames"
    selected_pgs_stream: Optional[int] = Field(default=None)
    pgs_forced_only: bool = Field(default=False)
    pgs_ocr_mode: str = Field(default="vision_batch")  # "vision_batch" or "local"
    # On-screen text sensitivity: 1=Strict, 2=Balanced, 3=Broad
    onscreen_sensitivity: int = Field(default=2)
    # Allow on-screen OCR text to overlap dialogue subtitles (top & bottom of the screen simultaneously)
    allow_onscreen_overlap: bool = Field(default=True)
    # Screen position for on-screen OCR text ("top_center", "middle_right", "middle_left", "top_right", "top_left")
    onscreen_position: str = Field(default="top_center")
    # Convert non-metric units to metric system
    convert_to_metric: bool = Field(default=False)
    # Remove hearing-impaired SDH speaker tags/brackets in dialogue while preserving on-screen titles
    remove_sdh_speakers: bool = Field(default=False)
    # Skip end credits rolls/songs in the tail of the video while preserving mid/post-credits scenes
    skip_end_credits: bool = Field(default=True)
    # Acoustic speaker diarization via local ONNX speaker embeddings
    enable_diarization: bool = Field(default=False)
    speakers_json: Optional[str] = None  # JSON map {"SPEAKER_01": {"label", "gender", "color"}}
    # Automatically save the generated SRT next to the local video file upon completion
    auto_save_srt: bool = Field(default=False)
    enable_translation: bool = Field(default=False)
    target_language: str = Field(default="Hebrew")
    gemini_model: str = Field(default="gemini-3.8-flash")
    # Deprecated: API keys are no longer persisted. Column kept so old databases still load.
    gemini_api_key_override: Optional[str] = None
    context_notes: Optional[str] = None
    glossary_profile: Optional[str] = None  # Series glossary profile this job shares with other episodes
    glossary_json: Optional[str] = None  # Character/terminology glossary produced before translating
    # Extra target languages asked for at creation: translated copies are made when this run ends
    extra_languages_json: Optional[str] = None
    # The last creator pack (titles, description, chapters, Shorts moments) - see pipeline/creator_pack.py
    creator_pack_json: Optional[str] = None
    usage_json: Optional[str] = None  # Gemini tokens and cost per stage (accumulates across runs)
    # "transcribe" (subtitles made from the audio) or "sync" (the user's own subtitle file re-timed)
    job_kind: str = Field(default="transcribe")
    sync_file_name: Optional[str] = None
    sync_source_json: Optional[str] = None  # the uploaded cues (with their original times) and options
    sync_report_json: Optional[str] = None  # how the sync went (methods, offset, frame rate, cuts)
    # Embedded Dual-Source Pivot fields (opt-in per job when embedded tracks are present)
    enable_dual_source_pivot: bool = Field(default=False)
    dual_source_en_srt: Optional[str] = None
    dual_source_ar_srt: Optional[str] = None
    dual_source_fallback_languages_json: Optional[str] = None
    dual_source_smart_asr_fallback: bool = Field(default=True)
    dual_source_report_json: Optional[str] = None
    # Edit history: the JobHistoryEntry that matches the subtitles right now (see core/edit_history.py)
    history_cursor: Optional[int] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    segments: List[SubtitleSegmentRecord] = Relationship(
        back_populates="job",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "order_by": "SubtitleSegmentRecord.index"}
    )
    history: List["JobHistoryEntry"] = Relationship(
        back_populates="job",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "order_by": "JobHistoryEntry.id"}
    )

    @property
    def effective_source_language(self) -> Optional[str]:
        """The language actually spoken: explicit choice, else what Whisper detected."""
        from app.utils.languages import language_code

        if self.source_language and self.source_language.lower() not in ("auto", "none"):
            return language_code(self.source_language) or self.source_language
        return language_code(self.detected_language) or self.detected_language


class TranslationMemoryEntry(SQLModel, table=True):
    """One approved translation of a line, reused as a reference by later projects
    (see app/core/translation_memory.py)."""

    __tablename__ = "translation_memory"
    __table_args__ = (UniqueConstraint("source_lang", "target_lang", "source_key", name="uq_translation_memory_line"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    source_lang: str = Field(index=True)   # spoken language code ("en"), "" when unknown
    target_lang: str = Field(index=True)   # target language as the project names it, case-folded
    source_key: str = Field(index=True)    # the normalized original line
    source_text: str
    target_text: str
    origin_job_id: Optional[str] = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class JobHistoryEntry(SQLModel, table=True):
    """One step of a job's edit history: the subtitles as they were after an action (or before the first one)."""

    __tablename__ = "job_history"

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str = Field(index=True, foreign_key="jobs.id")
    # "original", "edit", "bulk_edit", "insert", "delete", "delete_many", "move", "retime", "translate", "external"
    action: str
    details_json: Optional[str] = None  # small JSON for the label: line number, count, ...
    # Consecutive edits with the same key (typing in one line) update one entry instead of adding more
    coalesce_key: Optional[str] = None
    segment_count: int = 0
    digest: str  # sha1 of the uncompressed snapshot, to notice "nothing changed" / outside changes
    snapshot: bytes = Field(sa_column=Column(LargeBinary, nullable=False))  # zlib-compressed JSON rows
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    job: Optional[Job] = Relationship(back_populates="history")

