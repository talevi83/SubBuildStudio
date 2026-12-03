"""A whole project in one file (.subbuild): to move it to another computer or hand it to a
translator for review, and back.

The file is a ZIP holding project.json: the project's settings, its subtitles, its glossary and
speakers, its edit history (so undo keeps working on the other side) and its creator pack. The
video itself is not inside (it is usually gigabytes): on import the project is linked to the video
at its original path when that exists, to a video the user points at, or left without one - the
subtitles can still be edited and exported, and the video can be linked later.

An imported file comes from someone else, so nothing in it is trusted: every field is checked
against its expected type, sizes are capped, and API keys are never exported nor imported.
"""
from __future__ import annotations

import base64
import io
import json
import math
import typing
import uuid
import zipfile
import zlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlmodel import Session, select

from app.core import edit_history as history
from app.core.database import engine
from app.core.updater import read_version_file
from app.models.db_models import Job, JobHistoryEntry, JobStatus, SubtitleSegmentRecord

FORMAT = "subbuild-project"
VERSION = 1
FILE_EXTENSION = ".subbuild"
MAX_FILE_BYTES = 200 * 1024 * 1024
MAX_JSON_BYTES = 400 * 1024 * 1024
MAX_SEGMENTS = 50_000
MAX_HISTORY = history.MAX_ENTRIES
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024
MAX_TOTAL_HISTORY_BYTES = 16 * 1024 * 1024
_SQLITE_IN_CHUNK = 500

# Never leave the computer, never come in: ids, run state, secrets, paths of this machine's storage
_JOB_NOT_EXPORTED = {
    "id", "history_cursor", "gemini_api_key_override", "extra_languages_json", "is_upload",
    "status", "current_stage", "progress_percent", "speed_factor", "eta_seconds", "created_at", "updated_at",
}
_SEGMENT_FIELDS = (
    "index", "start_time", "end_time", "original_text", "translated_text", "translation_failed",
    "segment_type", "confidence", "cps", "words_json", "speaker", "addressee_json",
)


class BundleError(ValueError):
    """The file is not a project this version can open (the message is shown to the user)."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ----------------------------------------------------------------------------- export

def export_project(job_id: str) -> Tuple[bytes, str]:
    """(.subbuild bytes, file name) for a project that is not running."""
    from app.pipeline.orchestrator import ACTIVE_STATUSES

    with history.job_lock(job_id), Session(engine) as session:
        job = session.get(Job, job_id)
        if job is None:
            raise LookupError(f"Job {job_id} not found")
        if job.status in ACTIVE_STATUSES:
            raise RuntimeError("This project is still running")
        job_fields = {
            name: getattr(job, name) for name in Job.model_fields if name not in _JOB_NOT_EXPORTED
        }
        segments = [
            {"id": s.id, **{f: getattr(s, f) for f in _SEGMENT_FIELDS}}
            for s in sorted(job.segments, key=lambda s: (s.index, s.id or 0))
        ]
        entries = session.exec(
            select(JobHistoryEntry).where(JobHistoryEntry.job_id == job_id).order_by(JobHistoryEntry.id)
        ).all()
        hist = [
            {
                "action": e.action,
                "details_json": e.details_json,
                "coalesce_key": e.coalesce_key,
                "created_at": e.created_at.isoformat() if e.created_at else None,
                "snapshot": base64.b64encode(e.snapshot).decode("ascii"),
                "current": e.id == job.history_cursor,
            }
            for e in entries
        ]
        status = job.status.value if hasattr(job.status, "value") else str(job.status)
        name = job.file_name

    doc = {
        "format": FORMAT,
        "version": VERSION,
        "app_version": read_version_file(),
        "exported_at": _now().isoformat(),
        "status": status,
        "job": job_fields,
        "segments": segments,
        "history": hist,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.json", json.dumps(doc, ensure_ascii=False, default=str))
    from pathlib import Path

    from app.utils.filenames import safe_basename

    return buf.getvalue(), f"{safe_basename(Path(name).stem, fallback='project')}{FILE_EXTENSION}"


# ----------------------------------------------------------------------------- import: checking

def _expected_type(annotation: Any) -> Tuple[type, ...]:
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    base = args[0] if args else annotation
    if isinstance(base, type) and issubclass(base, JobStatus):
        return (str,)
    if base is float:
        return (int, float)
    if base in (str, int, bool):
        return (base,)
    return ()


def _clean_job_fields(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise BundleError("The project file is damaged (no project settings)")
    out: Dict[str, Any] = {}
    for name, info in Job.model_fields.items():
        if name in _JOB_NOT_EXPORTED or name not in raw:
            continue
        value = raw[name]
        if value is None:
            if info.is_required():
                continue
            out[name] = None
            continue
        expected = _expected_type(info.annotation)
        if not expected or isinstance(value, bool) and bool not in expected:
            continue  # unknown kind of field, or a bool where a number belongs: keep the default
        if isinstance(value, expected):
            if isinstance(value, float) and not math.isfinite(value):
                continue
            out[name] = value[:200_000] if isinstance(value, str) else value
    if not isinstance(out.get("file_name"), str) or not out["file_name"].strip():
        raise BundleError("The project file is damaged (no video name)")
    from app.utils.filenames import safe_basename

    out["file_name"] = safe_basename(out["file_name"], fallback="project.mp4")
    return out


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return float(value)


def _opt_str(value: Any, limit: int = 20_000) -> Optional[str]:
    return value[:limit] if isinstance(value, str) else None


def _clean_segment(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise BundleError("The project file is damaged (a subtitle line)")
    start, end = _num(raw.get("start_time")), _num(raw.get("end_time"))
    if start < 0 or end < start:
        raise BundleError("The project file is damaged (a subtitle time)")
    index = raw.get("index")
    return {
        "index": index if isinstance(index, int) and not isinstance(index, bool) else 0,
        "start_time": start,
        "end_time": end,
        "original_text": _opt_str(raw.get("original_text")) or "",
        "translated_text": _opt_str(raw.get("translated_text")),
        "translation_failed": raw.get("translation_failed") is True,
        "segment_type": _opt_str(raw.get("segment_type"), 20) or "DIALOGUE",
        "confidence": _num(raw.get("confidence"), 1.0),
        "cps": _num(raw.get("cps"), 0.0),
        "words_json": _opt_str(raw.get("words_json"), 500_000),
        "speaker": _opt_str(raw.get("speaker"), 100),
        "addressee_json": _opt_str(raw.get("addressee_json"), 5_000),
    }


def read_bundle(data: bytes) -> Dict[str, Any]:
    """The checked contents of a .subbuild file (raises BundleError for anything else)."""
    if len(data) > MAX_FILE_BYTES:
        raise BundleError("The project file is too large")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            info = zf.getinfo("project.json")
            if info.file_size > MAX_JSON_BYTES:
                raise BundleError("The project file is too large")
            with zf.open(info) as fh:
                raw = fh.read(MAX_JSON_BYTES + 1)
    except BundleError:
        raise
    except (zipfile.BadZipFile, KeyError, OSError, RuntimeError):
        raise BundleError("This is not a SubBuild Studio project file (.subbuild)")
    if len(raw) > MAX_JSON_BYTES:
        raise BundleError("The project file is too large")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise BundleError("The project file is damaged")
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise BundleError("This is not a SubBuild Studio project file (.subbuild)")
    version = doc.get("version")
    if not isinstance(version, int) or version > VERSION:
        raise BundleError("This project was saved by a newer SubBuild Studio: update the app to open it")

    segments_raw = doc.get("segments") or []
    if not isinstance(segments_raw, list) or len(segments_raw) > MAX_SEGMENTS:
        raise BundleError("The project file is damaged (subtitle lines)")
    segments = []
    for raw_seg in segments_raw:
        seg = _clean_segment(raw_seg)
        old_id = raw_seg.get("id")
        seg["_old_id"] = (
            old_id
            if isinstance(old_id, int) and not isinstance(old_id, bool) and 1 <= old_id <= (1 << 63) - 1
            else None
        )
        segments.append(seg)

    entries = []
    total_history_bytes = 0
    max_b64_len = (MAX_SNAPSHOT_BYTES * 4) // 3 + 64
    for e in (doc.get("history") or [])[-MAX_HISTORY:]:
        if not isinstance(e, dict) or not isinstance(e.get("snapshot"), str) or not isinstance(e.get("action"), str):
            continue
        if len(e["snapshot"]) > max_b64_len:
            continue
        try:
            blob = base64.b64decode(e["snapshot"], validate=True)
            decomp = zlib.decompressobj()
            raw_snap = decomp.decompress(blob, MAX_SNAPSHOT_BYTES + 1)
            if len(raw_snap) > MAX_SNAPSHOT_BYTES or decomp.unconsumed_tail:
                continue
            raw_snap += decomp.flush(MAX_SNAPSHOT_BYTES + 1 - len(raw_snap))
            if len(raw_snap) > MAX_SNAPSHOT_BYTES or not decomp.eof:
                continue
            total_history_bytes += len(raw_snap)
            if total_history_bytes > MAX_TOTAL_HISTORY_BYTES:
                continue
            rows = json.loads(raw_snap)
        except Exception:
            continue  # a damaged or oversized step is dropped; the project still opens
        if not isinstance(rows, list) or len(rows) > MAX_SEGMENTS:
            continue
        try:
            cleaned = []
            for r in rows:
                row = _clean_segment(r)
                rid = r.get("id")
                row["id"] = rid if isinstance(rid, int) and not isinstance(rid, bool) else None
                cleaned.append(row)
        except BundleError:
            continue
        created = None
        if isinstance(e.get("created_at"), str):
            try:
                created = datetime.fromisoformat(e["created_at"])
            except ValueError:
                created = None
        entries.append({
            "action": e["action"][:40],
            "details_json": _opt_str(e.get("details_json"), 5_000),
            "coalesce_key": _opt_str(e.get("coalesce_key"), 200),
            "created_at": created,
            "rows": cleaned,
            "current": e.get("current") is True,
        })
    status = doc.get("status")
    return {
        "job": _clean_job_fields(doc.get("job")),
        "status": status if status in ("COMPLETED", "FAILED", "CANCELLED") else "COMPLETED",
        "segments": segments,
        "history": entries,
    }


# ----------------------------------------------------------------------------- import: writing

def _encode_rows(rows: List[Dict[str, Any]]) -> Tuple[bytes, str, int]:
    """The same encoding the edit history uses (same digest for the same lines)."""
    records = [SubtitleSegmentRecord(**{k: v for k, v in r.items() if k in history.SNAPSHOT_FIELDS}) for r in rows]
    return history._encode(records)


def import_project(data: bytes, video_path: Optional[str] = None) -> str:
    """Create a project from a .subbuild file; returns its new id.

    `video_path`: the video on this computer (checked like any local video). Without it, the
    original path is used when that file exists here; otherwise the project has no video yet.
    """
    from pathlib import Path

    bundle = read_bundle(data)
    fields = dict(bundle["job"])
    # Untrusted bundles must never auto-write files next to an arbitrary path on import
    fields["auto_save_srt"] = False
    path = (video_path or "").strip().strip('"').strip("'")
    if path:
        resolved: Optional[Any] = check_local_video(path)
    else:
        original = str(fields.get("video_path") or "")
        try:
            resolved = check_local_video(original) if original else None
        except ValueError:
            resolved = None

    resolved_str = str(resolved) if resolved is not None else ""
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    with Session(engine) as session:
        job = Job(
            **{**fields, "video_path": resolved_str},
            id=job_id,
            is_upload=False,
            status=JobStatus(bundle["status"]),
            current_stage=bundle["status"],
            progress_percent=100.0,
            created_at=_now(),
            updated_at=_now(),
        )
        if resolved is not None and Path(resolved_str).is_file():
            try:
                job.file_size = Path(resolved_str).stat().st_size
            except OSError:
                pass
        session.add(job)
        session.flush()

        # Keep each line's id when it is free here, so the history's steps still name the same lines
        wanted = [s["_old_id"] for s in bundle["segments"] if s["_old_id"] is not None]
        taken: set[int] = set()
        for i in range(0, len(wanted), _SQLITE_IN_CHUNK):
            chunk = wanted[i : i + _SQLITE_IN_CHUNK]
            taken.update(session.exec(select(SubtitleSegmentRecord.id).where(SubtitleSegmentRecord.id.in_(chunk))).all())
        assigned_ids: set[int] = set()
        id_map: Dict[int, int] = {}
        records = []
        for seg in bundle["segments"]:
            old_id = seg.pop("_old_id")
            record = SubtitleSegmentRecord(job_id=job_id, **seg)
            if old_id is not None and old_id not in taken and old_id not in assigned_ids:
                record.id = old_id
                assigned_ids.add(old_id)
            session.add(record)
            records.append((old_id, record))
        session.flush()
        for old_id, record in records:
            if old_id is not None:
                id_map[old_id] = record.id

        cursor_id = None
        for entry in bundle["history"]:
            for row in entry["rows"]:
                if row.get("id") in id_map:
                    row["id"] = id_map[row["id"]]
            blob, digest, count = _encode_rows(entry["rows"])
            item = JobHistoryEntry(
                job_id=job_id, action=entry["action"], details_json=entry["details_json"],
                coalesce_key=entry["coalesce_key"], segment_count=count, digest=digest, snapshot=blob,
                created_at=entry["created_at"] or _now(),
            )
            session.add(item)
            session.flush()
            if entry["current"]:
                cursor_id = item.id
        job.history_cursor = cursor_id
        session.add(job)
        session.commit()
    return job_id


def check_local_video(raw: str):
    """A video path on this computer, checked like the Setup screen does (ValueError if not usable)."""
    from pathlib import Path

    from fastapi import HTTPException

    from app.api.routes_media import reject_network_path, validate_media_path

    try:
        reject_network_path(raw)
        path = Path(raw)
        validate_media_path(path)
    except HTTPException as exc:
        raise ValueError(str(exc.detail))
    if not path.is_file():
        raise ValueError(f"Video not found: {raw}")
    return path.resolve()


def relink_video(job_id: str, raw_path: str) -> None:
    """Point a project at its video on this computer (after an import, or when the video moved)."""
    from app.pipeline.orchestrator import ACTIVE_STATUSES

    path = check_local_video((raw_path or "").strip().strip('"').strip("'"))
    with history.job_lock(job_id), Session(engine) as session:
        job = session.get(Job, job_id)
        if job is None:
            raise LookupError(f"Job {job_id} not found")
        if job.status in ACTIVE_STATUSES:
            raise RuntimeError("This project is still running")
        job.video_path = str(path)
        job.is_upload = False
        job.file_size = path.stat().st_size
        job.updated_at = _now()
        session.add(job)
        session.commit()
