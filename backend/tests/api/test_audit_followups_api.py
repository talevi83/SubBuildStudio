"""Follow-ups of the December audit, through the API: bulk save never replaces silently, subtitles
are named after the video they sit next to, unique ZIP names, queued projects survive a restart,
watch-folder retry, undo in chunks, and the new settings endpoints."""
from __future__ import annotations

import asyncio
import io
import time
import os
import uuid
import zipfile
from pathlib import Path

import pytest
from sqlmodel import Session, select

from app.core import edit_history, watch_folders as wf
from app.core.config import settings
from app.core.database import engine
from app.models.db_models import Job, JobStatus, SubtitleSegmentRecord
from app.pipeline import orchestrator as orch

pytestmark = pytest.mark.api


def _seed(video_path: str = "", file_name: str = "Episode.mp4", status=JobStatus.COMPLETED,
          lines: int = 1, translated: bool = True, **fields) -> str:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    with Session(engine) as s:
        s.add(Job(id=job_id, video_path=video_path, file_name=file_name, status=status,
                  enable_translation=True, target_language="Hebrew", **fields))
        for i in range(lines):
            s.add(SubtitleSegmentRecord(job_id=job_id, index=i + 1, start_time=i * 3.0, end_time=i * 3.0 + 2,
                                        original_text=f"Hello {i}", translated_text=f"שלום {i}" if translated else None))
        s.commit()
    return job_id


# ----------------------------------------------------------------------------- bulk save / names

def test_bulk_save_asks_before_replacing_an_existing_file(client, tmp_path):
    video = tmp_path / "Movie.mkv"
    video.write_bytes(b"x")
    existing = tmp_path / "Movie.he.srt"
    existing.write_text("my own subtitles", encoding="utf-8")
    job = _seed(str(video), "Movie.mkv")

    res = client.post("/api/jobs/bulk-save-next-to-video", json={"job_ids": [job]})
    body = res.json()
    assert body["saved_count"] == 0 and body["items"][0]["exists"] is True
    assert existing.read_text(encoding="utf-8") == "my own subtitles"

    res = client.post("/api/jobs/bulk-save-next-to-video", json={"job_ids": [job], "overwrite": True})
    assert res.json()["saved_count"] == 1
    assert "שלום 0" in existing.read_text(encoding="utf-8")


def test_subtitles_follow_the_name_of_the_linked_video(client, tmp_path):
    video = tmp_path / "Renamed Episode.mkv"
    video.write_bytes(b"x")
    job = _seed(str(video), "Original Name.mkv")  # e.g. imported or relinked to a renamed file

    res = client.post(f"/api/jobs/{job}/export/save-next-to-video", json={"format": "srt"})
    assert res.status_code == 200, res.text
    assert Path(res.json()["path"]).name == "Renamed Episode.he.srt"
    bulk = client.post("/api/jobs/bulk-save-next-to-video", json={"job_ids": [job], "overwrite": True}).json()
    assert Path(bulk["items"][0]["path"]).name == "Renamed Episode.he.srt"
    # Downloads keep the project's own name
    dl = client.get(f"/api/jobs/{job}/export/srt")
    assert 'filename="Original Name.' in dl.headers["content-disposition"]


def test_zip_names_stay_unique_and_keep_the_language_last(client):
    ids = [_seed(file_name="My.Show.S01E01.mkv") for _ in range(3)] + [_seed(file_name="my.show.s01e01.mkv")]
    res = client.post("/api/jobs/bulk-export-zip", json={"job_ids": ids, "format": "srt"})
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
    assert names[:3] == ["My.Show.S01E01.he.srt", "My.Show.S01E01 (2).he.srt", "My.Show.S01E01 (3).he.srt"]
    assert names[3] == "my.show.s01e01 (4).he.srt"
    assert len({n.lower() for n in names}) == 4


# ----------------------------------------------------------------------------- restart

def test_waiting_projects_are_kept_in_the_queue_after_a_restart(client, monkeypatch):
    waiting = _seed(status=JobStatus.QUEUED, lines=0)
    idle = _seed(status=JobStatus.IDLE, lines=0)
    copy = _seed(status=JobStatus.QUEUED, lines=2, translated=False, progress_percent=0.0)
    mid_run = _seed(status=JobStatus.TRANSCRIBING, lines=0)
    translating = _seed(status=JobStatus.TRANSLATING, lines=2, translated=False)

    assert orch.recover_interrupted_jobs(resume=True) >= 5
    with Session(engine) as s:
        assert s.get(Job, waiting).status == JobStatus.QUEUED
        assert s.get(Job, idle).status == JobStatus.QUEUED
        assert s.get(Job, copy).status == JobStatus.QUEUED
        assert s.get(Job, mid_run).status == JobStatus.FAILED
        assert s.get(Job, translating).status == JobStatus.COMPLETED
    assert waiting in orch._resumable["full"] and idle in orch._resumable["full"]
    assert orch._resumable["copies"] == [copy]

    started = []

    class FakePipeline:
        def __init__(self, job_id, mode="full", **_):
            self.job_id, self.mode = job_id, mode

        async def run(self):
            started.append((self.job_id, self.mode))

    async def fake_copies(ids, *a, **k):
        started.append((tuple(ids), "copies"))

    monkeypatch.setattr(orch, "PipelineOrchestrator", FakePipeline)
    monkeypatch.setattr("app.core.language_copies.translate_copies", fake_copies)

    async def go():
        ids = orch.resume_queued_jobs()
        await asyncio.sleep(0.05)
        return ids

    ids = asyncio.run(go())
    assert set(ids) >= {waiting, idle, copy}
    assert (waiting, "full") in started and ((copy,), "copies") in started
    assert orch._resumable["full"] == []


def test_without_resume_the_old_behaviour_stays(client):
    waiting = _seed(status=JobStatus.QUEUED, lines=0)
    orch.recover_interrupted_jobs(resume=False)
    with Session(engine) as s:
        assert s.get(Job, waiting).status == JobStatus.FAILED


# ----------------------------------------------------------------------------- undo in chunks

def test_undo_restores_rows_when_ids_are_checked_in_chunks(client, monkeypatch):
    monkeypatch.setattr(edit_history, "_IN_CHUNK", 2)
    job = _seed(lines=7)
    segs = sorted(client.get(f"/api/jobs/{job}").json()["segments"], key=lambda s: s["index"])
    assert client.patch(f"/api/jobs/{job}/segments/{segs[0]['id']}", json={"translated_text": "שונה"}).status_code == 200
    assert client.post(f"/api/jobs/{job}/history/undo").status_code == 200
    after = sorted(client.get(f"/api/jobs/{job}").json()["segments"], key=lambda s: s["index"])
    assert [s["translated_text"] for s in after] == [f"שלום {i}" for i in range(7)]
    assert [s["id"] for s in after] == [s["id"] for s in segs]


# ----------------------------------------------------------------------------- watch folders

def test_a_failed_watch_file_can_be_retried(client, tmp_path):
    for f in wf.list_folders():
        wf.remove_folder(f["id"])
    folder = tmp_path / "drop"
    folder.mkdir()
    entry = wf.add_folder(str(folder), {})
    video = folder / "clip.mp4"
    video.write_bytes(b"v")
    past = time.time() - 60
    os.utime(video, (past, past))

    calls = []

    async def failing(video_path, config):
        calls.append(video_path.name)
        if len(calls) == 1:
            raise RuntimeError("No API key yet")
        return "job_retried"

    service = wf.WatchFolderService(start_job=failing)
    asyncio.run(service.scan_once())
    asyncio.run(service.scan_once())
    recent = wf.folders_with_activity()[0]["recent"]
    assert recent[0]["error"] == "No API key yet"

    assert asyncio.run(service.retry_file(entry["id"], "clip.mp4")) == "job_retried"
    recent = wf.folders_with_activity()[0]["recent"]
    assert recent[0]["job_id"] == "job_retried" and not recent[0].get("error")
    asyncio.run(service.scan_once())
    assert calls == ["clip.mp4", "clip.mp4"]  # the scanner doesn't take it a third time

    with pytest.raises(ValueError):
        asyncio.run(service.retry_file(entry["id"], "../secret.mp4"))
    assert client.post(f"/api/watch-folders/{entry['id']}/retry", json={"file_name": "gone.mp4"}).status_code == 400
    assert client.post("/api/watch-folders/nope/retry", json={"file_name": "clip.mp4"}).status_code == 404
    wf.remove_folder(entry["id"])


# ----------------------------------------------------------------------------- new endpoints

def test_queue_and_backup_endpoints(client, tmp_path, monkeypatch):
    from app.core import queue_control

    monkeypatch.setattr(queue_control, "_paused", None)
    assert client.put("/api/system/queue", json={"paused": True}).json() == {"paused": True}
    assert client.get("/api/system/queue").json() == {"paused": True}
    assert client.put("/api/system/queue", json={"paused": False}).json() == {"paused": False}

    made = client.post("/api/storage/backups").json()
    assert made["backups"], made
    name = made["backups"][0]["name"]
    assert client.post(f"/api/storage/backups/{name}/restore").json()["pending_restore"] == name
    assert client.delete("/api/storage/backups/restore").json()["pending_restore"] is None
    assert client.post("/api/storage/backups/nope.db/restore").status_code == 404
