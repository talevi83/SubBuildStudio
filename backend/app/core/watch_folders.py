"""Watch folders: a video saved into a chosen folder is subtitled automatically.

For people who publish a lot: export from the editor (or drop a download) into the folder, and the
studio starts a project with the settings captured when the folder was added - model, languages,
extra languages, "save next to the video". The subtitles land beside the video.

A file is taken only once it has stopped growing (same size and time on two scans, and a few seconds
old), so a video that is still being exported or copied is never read half-written. Each file is
handled once (a file replaced by a new version is handled again); the app's own output - Movie.he.subs.mkv,
Movie.he.burned.mp4, half-written temp files - is never picked up, or the folder would feed itself.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from app.core.config import settings
from app.core.private_files import write_text_atomic

logger = logging.getLogger(__name__)

POLL_SECONDS = float(os.environ.get("SUBBUILD_WATCH_POLL_SECONDS") or 10)
SETTLE_SECONDS = float(os.environ.get("SUBBUILD_WATCH_SETTLE_SECONDS") or 5)
MAX_FOLDERS = 10
MAX_RECENT = 20

# The app's own output (video_embed.output_name) and temp / partial files
_OWN_OUTPUT = re.compile(r"\.(subs|burned)\.[^.]+$|\.subbuild-tmp$", re.IGNORECASE)
# Settings never kept with a folder: secrets and what belongs to one specific file
_NOT_KEPT = {"gemini_api_key_override", "video_path", "file_name", "selected_audio_stream",
             "selected_subtitle_stream", "sync_cues", "sync_file_name", "sync_language", "sync_use_gemini"}

_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _folders_path() -> Path:
    return settings.storage_dir / "watch_folders.json"


def _seen_path() -> Path:
    return settings.storage_dir / "watch_folders_seen.json"


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path: Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=2))


def list_folders() -> List[Dict[str, Any]]:
    data = _read(_folders_path(), {})
    folders = data.get("folders") if isinstance(data, dict) else None
    return [f for f in folders or [] if isinstance(f, dict) and f.get("id") and f.get("path")]


def _save_folders(folders: List[Dict[str, Any]]) -> None:
    _write(_folders_path(), {"folders": folders})


def _seen() -> Dict[str, Dict[str, Dict[str, Any]]]:
    data = _read(_seen_path(), {})
    return data if isinstance(data, dict) else {}


def clean_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The project settings a folder keeps (validated like a new project's; no API key)."""
    from app.models.schemas import JobCreate

    raw = {k: v for k, v in (config or {}).items() if k not in _NOT_KEPT}
    validated = JobCreate(**raw, video_path="watch.mp4")  # raises ValueError on a bad setting
    kept = validated.model_dump(exclude_unset=True)
    return {k: v for k, v in kept.items() if k not in _NOT_KEPT}


def is_candidate(name: str) -> bool:
    """A media file the folder should handle (not hidden, not the app's own output)."""
    from app.api.routes_media import ALLOWED_MEDIA_EXTENSIONS

    if name.startswith(".") or name.startswith("~$"):
        return False
    if _OWN_OUTPUT.search(name):
        return False
    return Path(name).suffix.lower() in ALLOWED_MEDIA_EXTENSIONS


def _validate_folder_path(raw: str) -> Path:
    from fastapi import HTTPException

    from app.api.routes_media import reject_network_path
    from app.core.housekeeping import uploads_dir

    value = (raw or "").strip().strip('"').strip("'")
    if not value:
        raise ValueError("Choose a folder")
    try:
        reject_network_path(value)
    except HTTPException as exc:
        raise ValueError(str(exc.detail))
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("Use the folder's full path")
    if not path.is_dir():
        raise ValueError(f"Folder not found: {value}")
    resolved = path.resolve()
    storage = settings.storage_dir.resolve()
    if resolved == uploads_dir() or resolved == storage or storage in resolved.parents:
        raise ValueError("The app's own storage folder can't be watched")
    return resolved


def _files_now(folder: Path) -> Dict[str, Tuple[int, int]]:
    out: Dict[str, Tuple[int, int]] = {}
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if entry.is_file() and is_candidate(entry.name):
                        st = entry.stat()
                        out[entry.name] = (int(st.st_size), int(st.st_mtime_ns))
                except OSError:
                    continue
    except OSError:
        pass
    return out


def add_folder(path: str, config: Optional[Dict[str, Any]], process_existing: bool = False) -> Dict[str, Any]:
    folder = _validate_folder_path(path)
    kept = clean_config(config)
    with _lock:
        folders = list_folders()
        if len(folders) >= MAX_FOLDERS:
            raise ValueError(f"At most {MAX_FOLDERS} watch folders")
        if any(Path(f["path"]) == folder for f in folders):
            raise ValueError("This folder is already watched")
        entry = {"id": f"watch_{uuid.uuid4().hex[:8]}", "path": str(folder), "enabled": True,
                 "config": kept, "created_at": _now_iso()}
        folders.append(entry)
        _save_folders(folders)
        if not process_existing:
            # What is already there was made before: only new files are subtitled
            seen = _seen()
            seen[entry["id"]] = {name: {"size": size, "mtime": mtime, "job_id": None, "skipped": True}
                                 for name, (size, mtime) in _files_now(folder).items()}
            _write(_seen_path(), seen)
    return entry


def update_folder(folder_id: str, enabled: Optional[bool] = None,
                  config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    with _lock:
        folders = list_folders()
        entry = next((f for f in folders if f["id"] == folder_id), None)
        if entry is None:
            raise LookupError("Watch folder not found")
        if enabled is not None:
            entry["enabled"] = bool(enabled)
        if config is not None:
            entry["config"] = clean_config(config)
        _save_folders(folders)
        return entry


def remove_folder(folder_id: str) -> None:
    with _lock:
        folders = list_folders()
        if not any(f["id"] == folder_id for f in folders):
            raise LookupError("Watch folder not found")
        _save_folders([f for f in folders if f["id"] != folder_id])
        seen = _seen()
        seen.pop(folder_id, None)
        _write(_seen_path(), seen)


def folders_with_activity() -> List[Dict[str, Any]]:
    """The folders, each with its newest handled files (name, job, when)."""
    seen = _seen()
    out = []
    for folder in list_folders():
        handled = [
            {"file_name": name, "job_id": info.get("job_id"), "at": info.get("at"), "error": info.get("error")}
            for name, info in (seen.get(folder["id"]) or {}).items()
            if not info.get("skipped")
        ]
        handled.sort(key=lambda h: h.get("at") or "", reverse=True)
        out.append({**folder, "exists": Path(folder["path"]).is_dir(), "recent": handled[:MAX_RECENT]})
    return out


StartJob = Callable[[Path, Dict[str, Any]], Awaitable[str]]


async def _start_job(video: Path, config: Dict[str, Any]) -> str:
    """Create a project for the file the same way the Setup screen does."""
    from sqlmodel import Session

    from app.api.routes_jobs import create_job
    from app.core.database import engine
    from app.models.schemas import JobCreate

    req = JobCreate(**config, video_path=str(video), file_name=video.name)
    with Session(engine) as session:
        job = await create_job(req, session)
    return job.id


class WatchFolderService:
    """Scans the folders; a file is taken once it looked the same on two scans and has settled."""

    def __init__(self, start_job: StartJob = _start_job, clock: Callable[[], float] = time.time) -> None:
        self._start_job = start_job
        self._clock = clock
        self._candidates: Dict[Tuple[str, str], Tuple[int, int]] = {}
        self._task: Optional[asyncio.Task] = None

    async def scan_once(self) -> List[str]:
        """One pass over every enabled folder; returns the ids of the projects it started."""
        started: List[str] = []
        folders = [f for f in list_folders() if f.get("enabled", True)]
        if not folders:
            self._candidates.clear()
            return started
        seen = _seen()
        changed = False
        # Only the records this scan wrote are merged back, so a retry made meanwhile isn't undone
        updates: Dict[str, Dict[str, Dict[str, Any]]] = {}
        now = self._clock()
        for folder in folders:
            path = Path(folder["path"])
            current = await asyncio.to_thread(_files_now, path)
            done = seen.setdefault(folder["id"], {})
            for name, (size, mtime) in current.items():
                prior = done.get(name)
                if prior and prior.get("size") == size and prior.get("mtime") == mtime:
                    continue  # handled (or skipped) in this exact version
                key = (folder["id"], name)
                if self._candidates.get(key) != (size, mtime):
                    self._candidates[key] = (size, mtime)  # still changing: look again next scan
                    continue
                if now - mtime / 1e9 < SETTLE_SECONDS or size == 0:
                    continue
                self._candidates.pop(key, None)
                record: Dict[str, Any] = {"size": size, "mtime": mtime, "at": _now_iso(), "job_id": None}
                try:
                    record["job_id"] = await self._start_job(path / name, dict(folder.get("config") or {}))
                    started.append(record["job_id"])
                    logger.info(f"Watch folder {path}: started {record['job_id']} for {name}")
                except Exception as exc:  # noted once; the same version of the file isn't retried
                    detail = getattr(exc, "detail", None) or str(exc) or exc.__class__.__name__
                    record["error"] = str(detail)[:300]
                    logger.warning(f"Watch folder {path}: could not start a project for {name}: {detail}")
                done[name] = record
                updates.setdefault(folder["id"], {})[name] = record
                changed = True
            # Forget candidates that disappeared (moved away mid-copy)
            for key in [k for k in self._candidates if k[0] == folder["id"] and k[1] not in current]:
                self._candidates.pop(key, None)
        if changed:
            with _lock:
                latest = _seen()
                for folder_id, files in updates.items():
                    if any(f["id"] == folder_id for f in list_folders()):
                        latest.setdefault(folder_id, {}).update(files)
                _write(_seen_path(), latest)
        return started

    async def retry_file(self, folder_id: str, name: str) -> str:
        """Start a project now for a file whose first attempt failed (no API key yet, disk full...).
        Returns the new project id; the file's record gets it, or the new error."""
        folder = next((f for f in list_folders() if f["id"] == folder_id), None)
        if folder is None:
            raise LookupError("Watch folder not found")
        clean = Path(name or "").name
        if not clean or clean != name or not is_candidate(clean):
            raise ValueError("Not a video of this folder")
        video = Path(folder["path"]) / clean
        if not video.is_file():
            raise ValueError(f"The file is no longer in the folder: {clean}")
        st = video.stat()
        record: Dict[str, Any] = {"size": int(st.st_size), "mtime": int(st.st_mtime_ns), "at": _now_iso(), "job_id": None}
        try:
            record["job_id"] = await self._start_job(video, dict(folder.get("config") or {}))
        except Exception as exc:
            detail = getattr(exc, "detail", None) or str(exc) or exc.__class__.__name__
            record["error"] = str(detail)[:300]
        self._candidates.pop((folder_id, clean), None)
        with _lock:
            latest = _seen()
            latest.setdefault(folder_id, {})[clean] = record
            _write(_seen_path(), latest)
        if record.get("error"):
            raise RuntimeError(record["error"])
        logger.info(f"Watch folder {folder['path']}: retried {clean} as {record['job_id']}")
        return record["job_id"]

    async def run_forever(self) -> None:
        while True:
            try:
                await self.scan_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"Watch folder scan failed: {exc}")
            await asyncio.sleep(POLL_SECONDS)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self.run_forever())

    async def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None


watch_service = WatchFolderService()
