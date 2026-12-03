"""Tests for bulk ZIP export, bulk save-next-to-video, and inline addressee updates."""
from __future__ import annotations

import io
import uuid
import zipfile
from pathlib import Path

import pytest
from sqlmodel import Session

from app.core.config import settings
from app.core.database import engine
from app.models.db_models import Job, JobStatus, SubtitleSegmentRecord

pytestmark = pytest.mark.api


def _seed_job(
    video_path: str = "",
    file_name: str = "Episode.mp4",
    is_upload: bool = False,
    target_language: str = "Hebrew",
    with_segments: bool = True,
) -> str:
    job_id = f"bulk_{uuid.uuid4().hex[:8]}"
    with Session(engine) as session:
        session.add(
            Job(
                id=job_id,
                video_path=video_path,
                file_name=file_name,
                is_upload=is_upload,
                status=JobStatus.COMPLETED,
                enable_translation=True,
                target_language=target_language,
            )
        )
        session.commit()
        if with_segments:
            session.add(
                SubtitleSegmentRecord(
                    job_id=job_id,
                    index=1,
                    start_time=0.5,
                    end_time=2.5,
                    original_text="Hello there",
                    translated_text="שלום שם",
                )
            )
            session.commit()
    return job_id


def test_bulk_export_zip_bundles_multiple_jobs_and_dedupes_names(client):
    j1 = _seed_job(file_name="Episode01.mp4")
    j2 = _seed_job(file_name="Episode01.mp4")  # intentional duplicate filename
    empty = _seed_job(file_name="Empty.mp4", with_segments=False)

    res = client.post("/api/jobs/bulk-export-zip", json={"job_ids": [j1, j2, empty], "format": "srt"})
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(res.content)) as zf:
        names = zf.namelist()
        assert len(names) == 2
        assert len(set(names)) == 2
        for name in names:
            text = zf.read(name).decode("utf-8")
            assert "שלום שם" in text

    empty_only = client.post("/api/jobs/bulk-export-zip", json={"job_ids": [empty], "format": "srt"})
    assert empty_only.status_code == 400


def test_bulk_save_next_to_video_writes_local_and_skips_uploads_or_unc(client, tmp_path: Path, monkeypatch):
    v1 = tmp_path / "Show.S01E01.mp4"
    v1.write_bytes(b"mp4")
    local_job = _seed_job(video_path=str(v1), file_name=v1.name, is_upload=False)
    upload_job = _seed_job(video_path=str(v1), file_name="Uploaded.mp4", is_upload=True)
    unc_job = _seed_job(video_path=r"\\evil.invalid\share\Bad.mp4", file_name="Bad.mp4", is_upload=False)

    real_is_file = Path.is_file

    def guard_unc(self: Path) -> bool:
        if str(self).startswith("\\\\"):
            raise AssertionError("UNC path must not be touched")
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", guard_unc)

    res = client.post(
        "/api/jobs/bulk-save-next-to-video",
        json={"job_ids": [local_job, upload_job, unc_job, "missing_id"], "format": "srt"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["saved_count"] == 1
    assert body["skipped_count"] == 3
    saved_srt = tmp_path / "Show.S01E01.he.srt"
    assert saved_srt.is_file()
    assert "שלום שם" in saved_srt.read_text(encoding="utf-8")


def test_patch_segment_addressee_gender_updates_and_clears(client):
    job_id = _seed_job(file_name="Dialog.mp4")
    seg_id = client.get(f"/api/jobs/{job_id}").json()["segments"][0]["id"]

    res = client.patch(f"/api/jobs/{job_id}/segments/{seg_id}", json={"addressee_gender": "female"})
    assert res.status_code == 200
    assert res.json()["addressee"]["gender"] == "female"
    assert res.json()["addressee"]["locked"] is True

    cleared = client.patch(f"/api/jobs/{job_id}/segments/{seg_id}", json={"addressee_gender": ""})
    assert cleared.status_code == 200
    assert cleared.json()["addressee"] is None
