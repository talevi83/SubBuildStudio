"""Watch folders: a video saved into a watched folder becomes a project once it stops growing."""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest
from sqlmodel import Session

from app.core import watch_folders as wf
from app.core.config import settings
from app.core.database import engine
from app.models.db_models import Job

pytestmark = pytest.mark.api


@pytest.fixture(autouse=True)
def clean_state(client):
    for f in wf.list_folders():
        wf.remove_folder(f["id"])
    yield
    for f in wf.list_folders():
        wf.remove_folder(f["id"])


class Recorder:
    def __init__(self):
        self.calls = []

    async def __call__(self, video: Path, config: dict) -> str:
        self.calls.append((video.name, config))
        return f"job_{len(self.calls)}"


def _video(folder: Path, name: str, data: bytes = b"video", age: float = 60.0) -> Path:
    path = folder / name
    path.write_bytes(data)
    past = time.time() - age
    os.utime(path, (past, past))
    return path


def _scan(service) -> list:
    return asyncio.run(service.scan_once())


def test_a_settled_new_video_becomes_one_project(tmp_path):
    folder = tmp_path / "exports"
    folder.mkdir()
    _video(folder, "old.mp4")  # there before the folder was added: left alone
    wf.add_folder(str(folder), {"enable_translation": True, "target_language": "Arabic",
                                "gemini_api_key_override": "secret", "auto_save_srt": True})
    rec = Recorder()
    service = wf.WatchFolderService(start_job=rec)
    _video(folder, "episode1.mkv")

    assert _scan(service) == []                 # first sight: might still be copying
    assert _scan(service) == ["job_1"]          # unchanged on the next scan: taken
    assert _scan(service) == []                 # and only once
    name, config = rec.calls[0]
    assert name == "episode1.mkv"
    assert config["target_language"] == "Arabic" and config["auto_save_srt"] is True
    assert "gemini_api_key_override" not in config  # an API key is never kept with a folder

    activity = wf.folders_with_activity()[0]["recent"]
    assert [a["file_name"] for a in activity] == ["episode1.mkv"] and activity[0]["job_id"] == "job_1"


def test_a_growing_or_fresh_file_waits(tmp_path, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    wf.add_folder(str(folder), {})
    rec = Recorder()
    service = wf.WatchFolderService(start_job=rec)
    video = _video(folder, "big.mp4", b"a")
    _scan(service)
    _video(folder, "big.mp4", b"ab")            # still being written
    assert _scan(service) == []
    assert _scan(service) == ["job_1"]          # stable now

    monkeypatch.setattr(wf, "SETTLE_SECONDS", 3600.0)
    _video(folder, "just-saved.mp4", age=1)
    _scan(service)
    assert _scan(service) == []                 # too fresh to trust
    assert rec.calls == [("big.mp4", {})]
    assert video.exists()


def test_the_apps_own_output_and_other_files_are_ignored(tmp_path):
    folder = tmp_path / "out"
    folder.mkdir()
    wf.add_folder(str(folder), {})
    rec = Recorder()
    service = wf.WatchFolderService(start_job=rec)
    for name in ["Movie.he.subs.mkv", "Movie.he.burned.mp4", "Movie.burned.mp4", ".hidden.mp4",
                 "notes.txt", "Movie.he.srt", ".Movie.mkv.subbuild-tmp"]:
        _video(folder, name)
    _scan(service)
    assert _scan(service) == [] and rec.calls == []
    assert wf.is_candidate("Movie.mkv") and not wf.is_candidate("Movie.he.subs.mkv")


def test_existing_files_can_be_included_and_a_replaced_file_is_handled_again(tmp_path):
    folder = tmp_path / "backlog"
    folder.mkdir()
    _video(folder, "a.mp4")
    wf.add_folder(str(folder), {}, process_existing=True)
    rec = Recorder()
    service = wf.WatchFolderService(start_job=rec)
    _scan(service)
    assert _scan(service) == ["job_1"]
    _video(folder, "a.mp4", b"a new cut of the video", age=30)
    _scan(service)
    assert _scan(service) == ["job_2"]


def test_a_failed_start_is_noted_once(tmp_path):
    folder = tmp_path / "bad"
    folder.mkdir()
    wf.add_folder(str(folder), {})
    attempts = []

    async def broken(video, config):
        attempts.append(video.name)
        raise RuntimeError("disk full")

    service = wf.WatchFolderService(start_job=broken)
    _video(folder, "x.mp4")
    _scan(service)
    _scan(service)
    _scan(service)
    assert attempts == ["x.mp4"]
    assert wf.folders_with_activity()[0]["recent"][0]["error"] == "disk full"


def test_disabled_folder_is_not_scanned(tmp_path):
    folder = tmp_path / "paused"
    folder.mkdir()
    entry = wf.add_folder(str(folder), {})
    wf.update_folder(entry["id"], enabled=False)
    rec = Recorder()
    service = wf.WatchFolderService(start_job=rec)
    _video(folder, "x.mp4")
    _scan(service)
    assert _scan(service) == []


def test_real_project_is_created_for_a_watched_file(client, tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.routes_jobs.spawn_background", lambda coro: (coro.close(), None)[1])
    folder = tmp_path / "real"
    folder.mkdir()
    wf.add_folder(str(folder), {"enable_translation": True, "target_language": "Hebrew"})
    service = wf.WatchFolderService()
    _video(folder, "Talk.mp4")
    _scan(service)
    (job_id,) = _scan(service)
    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job.file_name == "Talk.mp4" and Path(job.video_path) == (folder / "Talk.mp4").resolve()
        assert job.is_upload is False and job.target_language == "Hebrew"


def test_api_add_update_remove_and_validation(client, tmp_path):
    folder = tmp_path / "api"
    folder.mkdir()
    res = client.post("/api/watch-folders", json={"path": str(folder), "config": {"target_language": "Arabic"}})
    assert res.status_code == 200, res.text
    (entry,) = res.json()
    assert entry["enabled"] and entry["exists"] and entry["config"] == {"target_language": "Arabic"}

    assert client.post("/api/watch-folders", json={"path": str(folder)}).status_code == 400  # already watched
    assert client.post("/api/watch-folders", json={"path": str(tmp_path / "missing")}).status_code == 400
    assert client.post("/api/watch-folders", json={"path": "relative/dir"}).status_code == 400
    assert client.post("/api/watch-folders", json={"path": "\\\\server\\share"}).status_code == 400
    assert client.post("/api/watch-folders", json={"path": str(settings.storage_dir / "uploads")}).status_code == 400
    assert client.post("/api/watch-folders", json={"path": str(tmp_path), "config": {"whisper_model": 5}}).status_code == 400

    paused = client.patch(f"/api/watch-folders/{entry['id']}", json={"enabled": False}).json()
    assert paused[0]["enabled"] is False
    assert client.delete(f"/api/watch-folders/{entry['id']}").json() == []
    assert client.delete(f"/api/watch-folders/{entry['id']}").status_code == 404


def test_service_starts_and_stops():
    async def scenario():
        service = wf.WatchFolderService(start_job=Recorder())
        service.start()
        await asyncio.sleep(0.01)
        assert service._task is not None and not service._task.done()
        await service.stop()
        assert service._task is None

    asyncio.run(scenario())
