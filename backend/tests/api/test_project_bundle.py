"""A whole project in one .subbuild file: export, import (with its edit history), relinking the video."""
from __future__ import annotations

import base64
import io
import json
import uuid
import zipfile
import zlib

import pytest
from sqlmodel import Session

from app.core import project_bundle as pb
from app.core.config import settings
from app.core.database import engine
from app.models.db_models import Job, JobStatus, SubtitleSegmentRecord

pytestmark = pytest.mark.api


def _video(name="Talk.mp4") -> str:
    path = settings.storage_dir / "bundle_videos" / f"{uuid.uuid4().hex[:6]}_{name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"video bytes")
    return str(path)


def _project(video_path=None, **kw) -> str:
    job_id = f"test_{uuid.uuid4().hex[:8]}"
    fields = dict(video_path=video_path or _video(), file_name="Talk.mp4", status=JobStatus.COMPLETED,
                  enable_translation=True, target_language="Hebrew", source_language="en",
                  glossary_json=json.dumps({"summary": "A talk", "characters": [], "terms": []}),
                  speakers_json=json.dumps({"SPEAKER_01": {"label": "Dana", "gender": "female"}}),
                  context_notes="Tech talk")
    fields.update(kw)
    with Session(engine) as session:
        session.add(Job(id=job_id, **fields))
        session.commit()
        for i, text in enumerate(["Hello everyone.", "Welcome to the talk.", "Let's begin."], start=1):
            session.add(SubtitleSegmentRecord(job_id=job_id, index=i, start_time=i * 2.0, end_time=i * 2.0 + 1.5,
                                              original_text=text, translated_text=f"he {i}", speaker="SPEAKER_01"))
        session.commit()
    return job_id


def _import(client, data: bytes, video_path=None):
    form = {"video_path": video_path} if video_path else {}
    return client.post("/api/projects/import", files={"file": ("Talk.subbuild", data, "application/octet-stream")}, data=form)


def test_round_trip_keeps_subtitles_settings_and_history(client):
    source = _project()
    seg = client.get(f"/api/jobs/{source}").json()["segments"][1]
    assert client.patch(f"/api/jobs/{source}/segments/{seg['id']}", json={"translated_text": "ברוכים הבאים להרצאה."}).status_code == 200

    res = client.get(f"/api/jobs/{source}/export/project")
    assert res.status_code == 200 and "Talk.subbuild" in res.headers["content-disposition"]
    imported = _import(client, res.content)
    assert imported.status_code == 200, imported.text
    job = imported.json()

    assert job["id"] != source and job["file_name"] == "Talk.mp4" and job["video_available"] is True
    assert [s["translated_text"] for s in job["segments"]] == ["he 1", "ברוכים הבאים להרצאה.", "he 3"]
    assert [s["start_time"] for s in job["segments"]] == [2.0, 4.0, 6.0]
    assert job["glossary"]["summary"] == "A talk" and job["speakers"]["SPEAKER_01"]["label"] == "Dana"
    assert job["context_notes"] == "Tech talk" and job["status"] == "COMPLETED"

    # The edit history came along: undo brings back the line as it was before the edit
    hist = client.get(f"/api/jobs/{job['id']}/history").json()
    assert hist["can_undo"] is True
    undone = client.post(f"/api/jobs/{job['id']}/history/undo").json()
    assert [s["translated_text"] for s in undone["segments"]] == ["he 1", "he 2", "he 3"]
    # ... without touching the project it was exported from (whose line ids it shared)
    assert client.get(f"/api/jobs/{source}").json()["segments"][1]["translated_text"] == "ברוכים הבאים להרצאה."


def test_video_is_linked_when_found_or_left_for_later(client):
    data = client.get(f"/api/jobs/{_project(video_path='C:/Nowhere/Talk.mp4', auto_save_srt=True)}/export/project").content
    job = _import(client, data).json()
    assert job["video_available"] is False and job["video_path"] == ""
    assert job["auto_save_srt"] is False

    other = _video("Other.mkv")
    linked = _import(client, data, video_path=other).json()
    assert linked["video_available"] is True and linked["video_path"].endswith("Other.mkv")
    assert _import(client, data, video_path=str(settings.storage_dir / "nope.mp4")).status_code == 400
    assert _import(client, data, video_path="\\\\server\\share\\a.mp4").status_code == 400


def test_relink_a_project_to_its_video(client):
    job_id = _project(video_path="C:/Moved/Talk.mp4")
    assert client.get(f"/api/jobs/{job_id}").json()["video_available"] is False
    new = _video()
    res = client.post(f"/api/jobs/{job_id}/relink", json={"video_path": new})
    assert res.status_code == 200 and res.json()["video_available"] is True
    notes = settings.storage_dir / "notes.txt"
    notes.write_text("x")
    assert client.post(f"/api/jobs/{job_id}/relink", json={"video_path": str(notes)}).status_code == 400
    running = _project(status=JobStatus.TRANSLATING)
    assert client.post(f"/api/jobs/{running}/relink", json={"video_path": new}).status_code == 409
    assert client.post("/api/jobs/nope/relink", json={"video_path": new}).status_code == 404


def test_running_project_is_not_exported(client):
    assert client.get(f"/api/jobs/{_project(status=JobStatus.TRANSCRIBING)}/export/project").status_code == 409
    assert client.get("/api/jobs/nope/export/project").status_code == 404


def _bundle(doc: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("project.json", json.dumps(doc))
    return buf.getvalue()


def _doc(**over):
    doc = {"format": pb.FORMAT, "version": 1, "status": "COMPLETED",
           "job": {"file_name": "x.mp4", "video_path": "C:/x.mp4", "target_language": "Hebrew"},
           "segments": [{"id": 1, "index": 1, "start_time": 0.0, "end_time": 1.0, "original_text": "Hi there"}],
           "history": []}
    doc.update(over)
    return doc


def test_files_from_elsewhere_are_checked(client):
    assert _import(client, b"not a zip").status_code == 400
    assert _import(client, _bundle({"format": "other"})).status_code == 400
    newer = _import(client, _bundle(_doc(version=99)))
    assert newer.status_code == 400 and "newer" in newer.json()["detail"]
    bad_time = _doc(segments=[{"index": 1, "start_time": 5.0, "end_time": 1.0, "original_text": "x"}])
    assert _import(client, _bundle(bad_time)).status_code == 400
    assert _import(client, _bundle(_doc(job={"target_language": "Hebrew"}))).status_code == 400  # no video name

    # Wrong types are dropped (defaults kept), secrets and run state never come in
    sneaky = _doc(job={"file_name": "x.mp4", "whisper_model": 5, "gemini_api_key_override": "stolen",
                       "is_upload": True, "status": "TRANSCRIBING", "vad_filter": "yes",
                       "progress_percent": 3})
    job = _import(client, _bundle(sneaky)).json()
    assert job["whisper_model"] == "medium" and job["status"] == "COMPLETED" and job["is_upload"] is False
    with Session(engine) as session:
        assert session.get(Job, job["id"]).gemini_api_key_override is None

    # A damaged history step is dropped; the project still opens
    damaged = _doc(history=[{"action": "edit", "snapshot": "!!!", "current": True}])
    assert _import(client, _bundle(damaged)).status_code == 200


def test_oversized_contents_are_refused(client, monkeypatch):
    monkeypatch.setattr(pb, "MAX_JSON_BYTES", 100)
    res = _import(client, _bundle(_doc()))
    assert res.status_code == 400 and "too large" in res.json()["detail"]


def test_history_snapshot_with_valid_rows_is_kept(client):
    rows = [{"id": 1, "index": 1, "start_time": 0.0, "end_time": 1.0, "original_text": "Hi there"}]
    snap = base64.b64encode(zlib.compress(json.dumps(rows).encode())).decode()
    job = _import(client, _bundle(_doc(history=[{"action": "original", "snapshot": snap, "current": True}]))).json()
    hist = client.get(f"/api/jobs/{job['id']}/history").json()
    assert [e["action"] for e in hist["entries"]] == ["original"]
