"""Translation memory: approved translations, reused across projects.

A line the user corrected by hand - or every line of a project they approved - is remembered per
language pair. When a later project has the same line (a channel's intro and outro, a sponsor read,
a catchphrase, a recurring sign), the approved wording goes to the translator as a reference, so a
series or a channel stays consistent and the user doesn't fix the same line twice.

It is a reference, not a blind copy: the model still adapts gender and number to the scene
(Hebrew "are you ready?" depends on who is asked). Only human-approved text is stored - a raw AI
translation never is.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy import delete, func
from sqlmodel import Session, select

from app.core.config import settings
from app.core.database import engine
from app.core.private_files import write_text_atomic
from app.models.db_models import Job, TranslationMemoryEntry

logger = logging.getLogger(__name__)

MIN_CHARS = 6        # "OK." and "Yes!" say too little on their own to be worth a reference
MIN_WORDS = 2
MAX_CHARS = 300
MAX_MATCHES = 200    # references handed to one translation run

_BIDI_MARKS = re.compile(r"[‎‏‪-‮⁦-⁩]")
_SPACES = re.compile(r"\s+")
_LEADING_DASH = re.compile(r"^[-‐-―]\s*")
_lock = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def normalize(text: Optional[str]) -> str:
    """The form lines are matched in: case, spacing, direction marks and a dialogue dash don't count."""
    clean = _BIDI_MARKS.sub("", text or "")
    clean = " ".join(_LEADING_DASH.sub("", part.strip()) for part in clean.splitlines())
    return _SPACES.sub(" ", clean).strip().casefold()


def eligible(text: Optional[str]) -> bool:
    key = normalize(text)
    return MIN_CHARS <= len(key) <= MAX_CHARS and len(key.split()) >= MIN_WORDS


def source_lang_key(language: Optional[str]) -> str:
    value = (language or "").strip().casefold()
    return "" if value in ("", "auto", "none") else value


def target_lang_key(language: Optional[str]) -> str:
    return (language or "").strip().casefold()


# ----------------------------------------------------------------------------- on / off

def _settings_path():
    return settings.storage_dir / "translation_memory.json"


def is_enabled() -> bool:
    try:
        return bool(json.loads(_settings_path().read_text(encoding="utf-8")).get("enabled", True))
    except (OSError, ValueError, AttributeError):
        return True


def set_enabled(enabled: bool) -> None:
    write_text_atomic(_settings_path(), json.dumps({"enabled": bool(enabled)}))


# ----------------------------------------------------------------------------- remember

def remember_pairs(
    source_lang: Optional[str],
    target_lang: Optional[str],
    pairs: Iterable[Tuple[str, str]],
    origin_job_id: Optional[str] = None,
) -> int:
    """Store approved (original, translation) pairs; the newest approval of a line wins. Returns how many."""
    src, tgt = source_lang_key(source_lang), target_lang_key(target_lang)
    if not tgt:
        return 0
    wanted: Dict[str, Tuple[str, str]] = {}
    for original, translated in pairs:
        translated = _BIDI_MARKS.sub("", translated or "").strip()
        if not translated or not eligible(original):
            continue
        wanted[normalize(original)] = ((original or "").strip(), translated[:2 * MAX_CHARS])
    if not wanted:
        return 0
    with _lock, Session(engine) as session:
        existing = {
            row.source_key: row
            for row in session.exec(
                select(TranslationMemoryEntry).where(
                    TranslationMemoryEntry.source_lang == src,
                    TranslationMemoryEntry.target_lang == tgt,
                    TranslationMemoryEntry.source_key.in_(list(wanted)),
                )
            ).all()
        }
        for key, (original, translated) in wanted.items():
            row = existing.get(key)
            if row is None:
                row = TranslationMemoryEntry(source_lang=src, target_lang=tgt, source_key=key,
                                             source_text=original, target_text=translated)
            row.source_text, row.target_text = original, translated
            row.origin_job_id, row.updated_at = origin_job_id, _now()
            session.add(row)
        session.commit()
    return len(wanted)


def remember_edit(job: Job, original: Optional[str], translated: Optional[str]) -> bool:
    """A translation the user typed: remembered when the memory is on and the line is worth it."""
    if not job.enable_translation or not is_enabled():
        return False
    try:
        return remember_pairs(job.effective_source_language, job.target_language,
                              [(original or "", translated or "")], origin_job_id=job.id) > 0
    except Exception as e:  # the edit itself is saved; the memory is a bonus
        logger.warning(f"Could not add an edit to the translation memory: {e}")
        return False


def remember_project(job_id: str) -> int:
    """Approve a whole project: every translated line (not the failed ones) goes into the memory."""
    with Session(engine) as session:
        job = session.get(Job, job_id)
        if job is None:
            raise LookupError(f"Job {job_id} not found")
        if not job.enable_translation:
            raise ValueError("This project has no translation")
        pairs = [(s.original_text, s.translated_text) for s in job.segments
                 if s.translated_text and not s.translation_failed]
        src, tgt = job.effective_source_language, job.target_language
    return remember_pairs(src, tgt, pairs, origin_job_id=job_id)


# ----------------------------------------------------------------------------- use

def lookup(source_lang: Optional[str], target_lang: Optional[str], texts: Sequence[str],
           limit: int = MAX_MATCHES) -> List[Dict[str, str]]:
    """Approved translations of these lines, as {"source", "target"} references (in line order)."""
    keys: List[str] = []
    seen = set()
    for text in texts:
        key = normalize(text)
        if key not in seen and eligible(text):
            seen.add(key)
            keys.append(key)
    if not keys:
        return []
    src, tgt = source_lang_key(source_lang), target_lang_key(target_lang)
    found: Dict[str, TranslationMemoryEntry] = {}
    with Session(engine) as session:
        for start in range(0, len(keys), 500):  # SQLite's limit on query parameters
            chunk = keys[start:start + 500]
            query = select(TranslationMemoryEntry).where(
                TranslationMemoryEntry.target_lang == tgt,
                TranslationMemoryEntry.source_key.in_(chunk),
            )
            for row in session.exec(query).all():
                # The same spoken language wins; an entry of unknown source language still fits
                best = found.get(row.source_key)
                if best is None or (row.source_lang == src and best.source_lang != src):
                    if row.source_lang in (src, "") or not src:
                        found[row.source_key] = row
    return [{"source": found[k].source_text, "target": found[k].target_text} for k in keys if k in found][:limit]


def stats() -> Dict[str, object]:
    with Session(engine) as session:
        rows = session.exec(
            select(TranslationMemoryEntry.source_lang, TranslationMemoryEntry.target_lang, func.count())
            .group_by(TranslationMemoryEntry.source_lang, TranslationMemoryEntry.target_lang)
        ).all()
    pairs = [{"source_lang": s, "target_lang": t, "count": int(c)} for s, t, c in rows]
    pairs.sort(key=lambda p: -p["count"])
    return {"enabled": is_enabled(), "total": sum(p["count"] for p in pairs), "pairs": pairs}


def clear(target_lang: Optional[str] = None) -> int:
    with _lock, Session(engine) as session:
        statement = delete(TranslationMemoryEntry)
        if target_lang:
            statement = statement.where(TranslationMemoryEntry.target_lang == target_lang_key(target_lang))
        result = session.exec(statement)  # type: ignore[call-overload]
        session.commit()
        return int(result.rowcount or 0)
