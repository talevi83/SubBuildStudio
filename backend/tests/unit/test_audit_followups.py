"""Follow-ups of the December audit: keys out of logs, queue pause, DB backups."""
from __future__ import annotations

import asyncio
import logging
import sqlite3
from pathlib import Path

import pytest

from app.core import db_backup, queue_control
from app.core.config import settings
from app.core.job_logging import SecretRedactingFilter, scrub_existing_logs

pytestmark = pytest.mark.unit

KEY = "UrlKeyAbcdef123456"


# ----------------------------------------------------------------------------- logs

def test_a_key_in_a_logged_url_never_reaches_the_handler():
    record = logging.LogRecord(
        "httpx", logging.INFO, __file__, 1,
        'HTTP Request: GET %s "HTTP/1.1 200 OK"',
        (f"https://api.example.com/v1/search?api_key={KEY}&film_name=X",), None,
    )
    assert SecretRedactingFilter().filter(record) is True
    text = record.getMessage()
    assert KEY not in text
    assert "api_key=<redacted>" in text and "film_name=X" in text


def test_an_ordinary_record_is_left_as_it_is():
    record = logging.LogRecord("subbuild", logging.INFO, __file__, 1, "Job %s done in %d s", ("job_1", 5), None)
    SecretRedactingFilter().filter(record)
    assert record.args == ("job_1", 5) and record.getMessage() == "Job job_1 done in 5 s"


def test_old_log_files_are_scrubbed_once(tmp_path, monkeypatch):
    storage = tmp_path / "storage"
    (storage / "logs" / "jobs").mkdir(parents=True)
    monkeypatch.setattr(settings, "storage_dir", storage)
    line = f"GET https://api.example.com/x?api_key={KEY}&a=1\n"
    (storage / "logs" / "server.log").write_text("start\n" + line, encoding="utf-8")
    (storage / "logs" / "jobs" / "job_a.log").write_text(line, encoding="utf-8")
    (storage / "logs" / "jobs" / "job_b.log").write_text("nothing secret\n", encoding="utf-8")
    (tmp_path / "launcher.log").write_text(line, encoding="utf-8")

    assert scrub_existing_logs() == 3
    for path in (storage / "logs" / "server.log", storage / "logs" / "jobs" / "job_a.log", tmp_path / "launcher.log"):
        assert KEY not in path.read_text(encoding="utf-8")
    assert (storage / "logs" / "server.log").read_text(encoding="utf-8").startswith("start\n")
    assert scrub_existing_logs() == 0  # done once


# ----------------------------------------------------------------------------- queue pause

def test_a_paused_queue_holds_waiting_projects(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr(queue_control, "_paused", None)

    async def scenario():
        queue_control.set_paused(True)
        cancel = asyncio.Event()
        waiter = asyncio.create_task(queue_control.wait_until_resumed(cancel))
        await asyncio.sleep(0.05)
        assert not waiter.done()
        queue_control.set_paused(False)
        assert await asyncio.wait_for(waiter, 2) is True

        queue_control.set_paused(True)
        waiter = asyncio.create_task(queue_control.wait_until_resumed(cancel))
        await asyncio.sleep(0.05)
        cancel.set()
        assert await asyncio.wait_for(waiter, 2) is False
        queue_control.set_paused(False)

    asyncio.run(scenario())
    # The choice survives a restart
    queue_control.set_paused(True)
    monkeypatch.setattr(queue_control, "_paused", None)
    assert queue_control.is_paused() is True
    queue_control.set_paused(False)


# ----------------------------------------------------------------------------- database backups

@pytest.fixture
def db_file(tmp_path, monkeypatch):
    db = tmp_path / "subbuild.db"
    con = sqlite3.connect(db)
    con.execute("create table t (v text)")
    con.execute("insert into t values ('first')")
    con.commit()
    con.close()
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "storage")
    monkeypatch.setattr(settings, "database_url", f"sqlite:///{db.as_posix()}")
    return db


def _values(db: Path):
    con = sqlite3.connect(db)
    try:
        return [r[0] for r in con.execute("select v from t")]
    finally:
        con.close()


def test_backup_prune_and_restore(db_file, monkeypatch):
    monkeypatch.setattr(db_backup, "KEEP", 2)
    first = db_backup.create_backup()
    assert first is not None and _values(first) == ["first"]
    assert db_backup.backup_if_due() is None  # a fresh copy exists

    con = sqlite3.connect(db_file)
    con.execute("insert into t values ('second')")
    con.commit()
    con.close()
    names = []
    for i in range(3):
        target = db_backup.backups_dir() / f"subbuild-2026010{i + 1}-120000.db"
        target.write_bytes(first.read_bytes())
        names.append(target.name)
    db_backup._prune()
    assert len(db_backup.list_backups()) == 2  # only the newest KEEP

    with pytest.raises(ValueError):
        db_backup.request_restore("../subbuild.db")
    db_backup.request_restore(first.name)
    assert db_backup.pending_restore() == first.name
    Path(str(db_file) + "-wal").write_bytes(b"stale wal")

    assert db_backup.apply_pending_restore() == first.name
    assert _values(db_file) == ["first"]
    assert not Path(str(db_file) + "-wal").exists()
    assert db_backup.pending_restore() is None
    # The state before the restore was kept as a backup too
    assert any(_values(db_backup.backups_dir() / b["name"]) == ["first", "second"] for b in db_backup.list_backups())
