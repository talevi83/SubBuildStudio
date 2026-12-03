"""Automatic backups of the projects database (storage/backups/subbuild-YYYYMMDD-HHMMSS.db).

Every project, its subtitles and its edit history live in one SQLite file: a disk error, a crash in
the middle of a write or a bad update could lose all of them at once. A copy is taken on startup
when the newest one is older than BACKUP_INTERVAL_HOURS (and then every few hours while the app
runs); the newest KEEP copies are kept.

Copies are made with SQLite's online backup API, so they are consistent even while the app writes
(the database runs in WAL mode). Restoring replaces the live file, which can't be done while it is
open: the request is written down and carried out on the next start, before anything opens it.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

KEEP = int(os.environ.get("SUBBUILD_DB_BACKUPS_KEEP") or 7)
BACKUP_INTERVAL_HOURS = float(os.environ.get("SUBBUILD_DB_BACKUP_HOURS") or 24)
_CHECK_SECONDS = 6 * 3600
_NAME_RE = re.compile(r"^subbuild-(\d{8}-\d{6})\.db$")
_RESTORE_REQUEST = ".restore-request.json"


def backups_dir() -> Path:
    return settings.storage_dir / "backups"


def database_path() -> Optional[Path]:
    """The SQLite file of DATABASE_URL (None for anything that is not a local SQLite file)."""
    prefix = "sqlite:///"
    url = settings.database_url
    if not url.startswith(prefix) or ":memory:" in url:
        return None
    return Path(url[len(prefix):])


def list_backups() -> List[Dict[str, Any]]:
    """Newest first: name, size, when it was made."""
    folder = backups_dir()
    out = []
    if folder.is_dir():
        for p in folder.iterdir():
            m = _NAME_RE.match(p.name)
            if not m or not p.is_file():
                continue
            created = datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
            out.append({"name": p.name, "bytes": p.stat().st_size, "created_at": created.isoformat()})
    out.sort(key=lambda b: b["name"], reverse=True)
    return out


def _prune() -> None:
    for old in list_backups()[KEEP:]:
        try:
            (backups_dir() / old["name"]).unlink()
        except OSError as exc:
            logger.warning(f"Could not remove old database backup {old['name']}: {exc}")


def create_backup() -> Optional[Path]:
    """Copy the database now; returns the new file (None when there is no SQLite file)."""
    source = database_path()
    if source is None or not source.is_file():
        return None
    folder = backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().replace(microsecond=0)
    target = folder / f"subbuild-{stamp:%Y%m%d-%H%M%S}.db"
    while target.exists():  # two copies in the same second: never overwrite one
        stamp += timedelta(seconds=1)
        target = folder / f"subbuild-{stamp:%Y%m%d-%H%M%S}.db"
    tmp = target.with_name(target.name + ".part")
    src = sqlite3.connect(str(source))
    try:
        dst = sqlite3.connect(str(tmp))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    os.replace(tmp, target)
    _prune()
    logger.info(f"Database backed up to {target.name}")
    return target


def backup_if_due() -> Optional[Path]:
    newest = next(iter(list_backups()), None)
    if newest is not None:
        age_hours = (datetime.now() - datetime.fromisoformat(newest["created_at"])).total_seconds() / 3600
        if 0 <= age_hours < BACKUP_INTERVAL_HOURS:
            return None
    return create_backup()


async def run_periodic_backups() -> None:
    while True:
        try:
            await asyncio.to_thread(backup_if_due)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"Database backup failed: {exc}")
        await asyncio.sleep(_CHECK_SECONDS)


def request_restore(name: str) -> None:
    """Restore `name` on the next start (the live database can't be replaced while it is open)."""
    if not _NAME_RE.match(name or "") or not (backups_dir() / name).is_file():
        raise ValueError("Backup not found")
    (backups_dir() / _RESTORE_REQUEST).write_text(json.dumps({"name": name}), encoding="utf-8")


def pending_restore() -> Optional[str]:
    try:
        name = json.loads((backups_dir() / _RESTORE_REQUEST).read_text(encoding="utf-8")).get("name")
    except (OSError, ValueError, AttributeError):
        return None
    return name if isinstance(name, str) and _NAME_RE.match(name) else None


def cancel_restore() -> None:
    (backups_dir() / _RESTORE_REQUEST).unlink(missing_ok=True)


def apply_pending_restore() -> Optional[str]:
    """Startup, before the database is opened: carry out a requested restore. The database being
    replaced is kept as a backup first, so a restore can itself be undone."""
    name = pending_restore()
    cancel_restore()
    if name is None:
        return None
    source = backups_dir() / name
    target = database_path()
    if target is None or not source.is_file():
        logger.warning(f"Database restore skipped: {name} is not available")
        return None
    from app.core.database import engine

    engine.dispose()
    tmp = target.with_name(target.name + ".restoring")
    shutil.copyfile(source, tmp)  # first: keeping the current state may prune old copies
    if target.is_file():
        create_backup()  # the current state, in case the restore was a mistake
    for suffix in ("-wal", "-shm"):  # a WAL of the replaced database must never be applied to the copy
        Path(str(target) + suffix).unlink(missing_ok=True)
    os.replace(tmp, target)
    logger.warning(f"Database restored from {name}")
    return name
