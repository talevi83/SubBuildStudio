"""One video, subtitles in several languages: translated copies of a project.

Transcription, timing and the speaker / on-screen work - the slow and costly part - happen once.
Every extra language becomes a project of its own (its own edits, history and exports, so
Movie.ar.srt sits next to Movie.he.srt), whose lines are translated from the same original text.
Each copy builds its own glossary pass: the glossary holds target-language renderings of names and
terms, so it can't be shared between languages.

Copies are translated one after another, not all at once, so several languages don't run into the
AI provider's rate limit together. A copy cancelled or deleted while it waits is skipped.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Iterable, List, Optional

from sqlmodel import Session

from app.core import edit_history as history
from app.core.database import engine
from app.models.db_models import Job, JobStatus, SubtitleSegmentRecord

logger = logging.getLogger(__name__)

MAX_EXTRA_LANGUAGES = 8
_LANGUAGE_RE = re.compile(r"^[^\x00-\x1f<>{}\\]{1,40}$")

# Job columns that belong to one run or one language, never copied
_NOT_COPIED = {
    "id", "status", "current_stage", "progress_percent", "speed_factor", "eta_seconds",
    "error_message", "warning_message", "usage_json", "history_cursor", "created_at", "updated_at",
    "glossary_json", "target_language", "extra_languages_json", "glossary_profile", "creator_pack_json",
}


def language_profile_name(profile: Optional[str], language: str) -> Optional[str]:
    """A series glossary holds target-language spellings, so each language keeps its own profile:
    "My Show" (Hebrew) -> "My Show (Arabic)" for the Arabic copy."""
    from app.core.glossary_profiles import clean_name

    base = clean_name(profile)
    return clean_name(f"{base} ({language})") if base else None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_languages(languages: Optional[Iterable[str]], exclude: Optional[str] = None) -> List[str]:
    """Clean, de-duplicated (case-insensitive) language names, without the project's own target."""
    seen = {exclude.strip().lower()} if exclude else set()
    out: List[str] = []
    for raw in languages or ():
        name = (raw or "").strip()
        key = name.lower()
        if not name or key in seen or key == "auto":
            continue
        if not _LANGUAGE_RE.match(name):
            raise ValueError(f"Invalid language name: {raw!r}")
        seen.add(key)
        out.append(name)
    if len(out) > MAX_EXTRA_LANGUAGES:
        raise ValueError(f"At most {MAX_EXTRA_LANGUAGES} extra languages at a time")
    return out


def pending_languages(job: Job) -> List[str]:
    """The extra languages a new project asked for, waiting for its own run to finish."""
    try:
        value = json.loads(job.extra_languages_json or "[]")
    except (TypeError, ValueError):
        return []
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def create_language_copies(job_id: str, languages: List[str], source_finishing: bool = False) -> List[str]:
    """Copy a finished project once per language (lines and timing, no translations yet).

    The copies wait as QUEUED; translate_copies() runs them. Returns the new project ids.
    `source_finishing`: called by the source's own run just before it reports COMPLETED (so the
    project list that shows it finished already shows its copies).
    """
    if not languages:
        return []
    from app.pipeline.orchestrator import PipelineOrchestrator, ACTIVE_STATUSES

    with history.job_lock(job_id), Session(engine) as session:
        job = session.get(Job, job_id)
        if job is None:
            raise LookupError(f"Job {job_id} not found")
        if not source_finishing and (PipelineOrchestrator.is_running(job_id) or job.status in ACTIVE_STATUSES):
            raise RuntimeError("This project is still running")
        segments = list(job.segments)
        if not segments:
            raise ValueError("This project has no subtitles to translate")

        base = {name: getattr(job, name) for name in Job.model_fields if name not in _NOT_COPIED}
        created: List[Job] = []
        for language in languages:
            copy = Job(
                **base,
                id=f"job_{uuid.uuid4().hex[:10]}",
                target_language=language,
                glossary_profile=language_profile_name(job.glossary_profile, language),
                status=JobStatus.QUEUED,
                current_stage="QUEUED",
                progress_percent=0.0,
                warning_message=None,
                error_message=None,
                created_at=_now(),
                updated_at=_now(),
            )
            copy.enable_translation = True
            session.add(copy)
            for seg in segments:
                session.add(SubtitleSegmentRecord(
                    job_id=copy.id,
                    index=seg.index,
                    start_time=seg.start_time,
                    end_time=seg.end_time,
                    original_text=seg.original_text,
                    translated_text=None,
                    translation_failed=False,
                    segment_type=seg.segment_type,
                    confidence=seg.confidence,
                    cps=seg.cps,
                    words_json=seg.words_json,
                    speaker=seg.speaker,
                    addressee_json=seg.addressee_json,  # who a line is spoken to holds in every language
                ))
            created.append(copy)
        session.commit()
        for copy in created:
            session.refresh(copy)
            history.begin(session, copy)  # the untranslated copy is the first step of its history
            session.commit()
        ids = [c.id for c in created]
    logger.info(f"Created {len(ids)} language copies of {job_id}: {', '.join(languages)}")
    return ids


async def translate_copies(job_ids: List[str], model: Optional[str] = None, thinking: Optional[str] = None) -> None:
    """Translate the copies one after another (each is a normal "translate" run of its project)."""
    from app.api.routes_export import auto_save_job_srt
    from app.core.user_settings import load_settings
    from app.pipeline.orchestrator import PipelineOrchestrator

    for job_id in job_ids:
        with Session(engine) as session:
            job = session.get(Job, job_id)
            if job is None or job.status != JobStatus.QUEUED:
                continue  # deleted or cancelled while it waited
            job.gemini_model = model or job.gemini_model or load_settings().translation.model
            job.status = JobStatus.TRANSLATING
            job.current_stage = "TRANSLATING"
            job.updated_at = _now()
            session.add(job)
            session.commit()
            auto_save = bool(job.auto_save_srt and not job.is_upload)
        try:
            await PipelineOrchestrator(
                job_id=job_id, mode="translate", rebuild_glossary=True, thinking=thinking
            ).run()
        except Exception as exc:  # one language failing must not stop the others
            logger.warning(f"Translating language copy {job_id} failed: {exc}")
            continue
        if auto_save:
            try:
                await asyncio.to_thread(auto_save_job_srt, job_id)
            except Exception as exc:
                logger.warning(f"Auto-save of language copy {job_id} failed: {exc}")


async def start_pending_copies(job_id: str) -> List[str]:
    """After a new project's own run: make and start the extra languages it asked for (once)."""
    from app.pipeline.orchestrator import spawn_background

    def take() -> List[str]:
        with Session(engine) as session:
            job = session.get(Job, job_id)
            if job is None:
                return []
            languages = normalize_languages(pending_languages(job), exclude=job.target_language)
            job.extra_languages_json = None
            session.add(job)
            session.commit()
            return languages

    languages = await asyncio.to_thread(take)
    if not languages:
        return []
    ids = await asyncio.to_thread(create_language_copies, job_id, languages, True)
    spawn_background(translate_copies(ids))
    return ids
