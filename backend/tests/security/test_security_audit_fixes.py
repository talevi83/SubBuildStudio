"""Regression tests for security and bug fixes from the codebase audit."""
from __future__ import annotations

import base64
import io
import json
import uuid
import zipfile
import zlib
from pathlib import Path

import pytest
from sqlmodel import Session

from app.core import project_bundle as pb
from app.core import provider_keys, updater
from app.core.auth import SESSION_TOKEN
from app.core.config import settings
from app.core.database import engine
from app.core.job_logging import job_log_path, server_log_path
from app.models.db_models import Job, JobStatus, SubtitleSegmentRecord
from app.pipeline import retime as rt
from app.pipeline import sync_align
from app.utils.ass_formatter import AssStyleConfig, _build_highlight_events
from app.utils.filenames import safe_basename
from app.utils.srt_formatter import serialize_to_srt, serialize_to_vtt
from app.utils.subtitle_parser import parse_subtitle_text

pytestmark = pytest.mark.security


def _bundle(doc: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("project.json", json.dumps(doc))
    return buf.getvalue()


def test_subbuild_import_blocks_unc_path_and_forces_auto_save_off(client, monkeypatch):
    real_is_file = Path.is_file

    def guarded_is_file(self: Path) -> bool:
        s = str(self)
        if s.startswith("\\\\") or s.startswith("//"):
            raise AssertionError(f"UNC path must never be probed on disk: {s}")
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", guarded_is_file)
    doc = {
        "format": pb.FORMAT,
        "version": 1,
        "status": "COMPLETED",
        "job": {
            "file_name": "Evil.mp4",
            "video_path": r"\\attacker.invalid\share\Evil.mp4",
            "auto_save_srt": True,
            "target_language": "Hebrew",
        },
        "segments": [{"id": 1, "index": 1, "start_time": 0.0, "end_time": 1.0, "original_text": "Hi"}],
        "history": [],
    }
    res = client.post(
        "/api/projects/import",
        files={"file": ("Evil.subbuild", _bundle(doc), "application/octet-stream")},
    )
    assert res.status_code == 200, res.text
    job = res.json()
    assert job["video_path"] == ""
    assert job["video_available"] is False
    assert job["auto_save_srt"] is False


def test_save_next_to_video_and_stream_refuse_unc_before_disk_touch(client, monkeypatch):
    job_id = f"unc_{uuid.uuid4().hex[:8]}"
    with Session(engine) as session:
        session.add(
            Job(
                id=job_id,
                video_path=r"\\attacker.invalid\share\movie.mp4",
                file_name="movie.mp4",
                status=JobStatus.COMPLETED,
                target_language="Hebrew",
            )
        )
        session.commit()
        session.add(
            SubtitleSegmentRecord(
                job_id=job_id,
                index=1,
                start_time=0.0,
                end_time=1.0,
                original_text="Hello",
                translated_text="שלום",
            )
        )
        session.commit()

    def boom_parent_is_dir(self: Path) -> bool:
        if str(self).startswith("\\\\"):
            raise AssertionError("UNC path touched via is_dir")
        return False

    monkeypatch.setattr(Path, "is_dir", boom_parent_is_dir)
    save_res = client.post(f"/api/jobs/{job_id}/export/save-next-to-video", json={"format": "srt"})
    assert save_res.status_code == 400
    stream_res = client.get(f"/api/media/stream/{job_id}")
    assert stream_res.status_code == 400


def test_subbuild_import_drops_zlib_bomb_history(client, monkeypatch):
    monkeypatch.setattr(pb, "MAX_SNAPSHOT_BYTES", 256)
    huge_rows = [{"id": 1, "index": 1, "start_time": 0.0, "end_time": 1.0, "original_text": "A" * 2000}]
    snap = base64.b64encode(zlib.compress(json.dumps(huge_rows).encode())).decode()
    doc = {
        "format": pb.FORMAT,
        "version": 1,
        "status": "COMPLETED",
        "job": {"file_name": "Safe.mp4", "target_language": "Hebrew"},
        "segments": [{"id": 1, "index": 1, "start_time": 0.0, "end_time": 1.0, "original_text": "Hi"}],
        "history": [{"action": "edit", "snapshot": snap, "current": True}],
    }
    res = client.post(
        "/api/projects/import",
        files={"file": ("Safe.subbuild", _bundle(doc), "application/octet-stream")},
    )
    assert res.status_code == 200
    hist = client.get(f"/api/jobs/{res.json()['id']}/history").json()
    assert hist["entries"] == []


def test_provider_base_url_blocks_metadata_and_origin_swap_without_key(tmp_path, monkeypatch):
    monkeypatch.setattr(provider_keys, "_vault_path", lambda: tmp_path / "vault.json")
    with pytest.raises(ValueError, match="link-local"):
        provider_keys.normalize_base_url("openai", "http://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError, match="credentials"):
        provider_keys.normalize_base_url("openai", "https://user:pass@api.openai.com/v1")
    # Local Ollama remains allowed
    assert provider_keys.normalize_base_url("ollama", "http://localhost:11434") == "http://localhost:11434"

    added = provider_keys.add_key("openai", "My Key", "sk-proj-TestKey1234567890", base_url="https://api.openai.com/v1")
    with pytest.raises(ValueError, match="re-entering the API key"):
        provider_keys.update_key(added["id"], base_url="https://evil.example.com/v1")
    # Same origin update (e.g. path change) or providing a new api_key succeeds
    updated = provider_keys.update_key(
        added["id"],
        api_key="sk-proj-NewKey1234567890",
        base_url="https://custom.example.com/v1",
    )
    assert updated["base_url"] == "https://custom.example.com/v1"


def test_log_downloads_redact_secrets_and_sanitize_headers(client):
    fake_secret = "sk-proj-VerySecretKey1234567890"
    srv = server_log_path()
    srv.parent.mkdir(parents=True, exist_ok=True)
    srv.write_text(f"ERROR failed with {fake_secret} and token={SESSION_TOKEN}\n", encoding="utf-8")

    srv_res = client.get("/api/system/log")
    assert srv_res.status_code == 200
    assert fake_secret not in srv_res.text and SESSION_TOKEN not in srv_res.text

    job_id = f"log_{uuid.uuid4().hex[:8]}"
    with Session(engine) as session:
        session.add(Job(id=job_id, video_path="", file_name="Bad\r\nName.mp4", status=JobStatus.COMPLETED))
        session.commit()
    jlog = job_log_path(job_id)
    jlog.parent.mkdir(parents=True, exist_ok=True)
    jlog.write_text(f"Bearer {fake_secret}\n", encoding="utf-8")

    job_res = client.get(f"/api/jobs/{job_id}/export/log")
    assert job_res.status_code == 200
    assert fake_secret not in job_res.text
    assert "\r" not in job_res.headers["content-disposition"]
    assert "\n" not in job_res.headers["content-disposition"]


def test_updater_protected_paths_case_insensitive_and_tag_3tuple(monkeypatch):
    assert updater._is_protected_rel_path("Backend/.env")
    assert updater._is_protected_rel_path("BACKEND/.SESSION-TOKEN")

    monkeypatch.setattr(
        updater,
        "_github_get_json",
        lambda url, timeout=15.0: {"object": {"type": "commit", "sha": "abc123"}},
    )
    ok, detail, commit = updater.verify_github_release_tag_commit(Path("."), "v1.0.0")
    assert ok is False and "annotated" in detail.lower() and commit is None


def test_subtitle_parser_ass_single_digit_fraction_and_oom_bounds():
    ass = (
        "[Script Info]\nScriptType: v4.00+\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.5,0:00:02.5,Default,,0,0,0,,Hello\n"
        "Dialogue: 0,99999:00:00.00,99999:00:02.00,Default,,0,0,0,,Ignored huge\n"
    )
    cues, fmt = parse_subtitle_text(ass, "test.ass")
    assert fmt == "ass" and len(cues) == 1
    assert cues[0].start == pytest.approx(1.5)
    assert cues[0].end == pytest.approx(2.5)

    # sync_align must cap outlier cue timestamps without OOM or infinite chunk loops
    res = sync_align.align(
        [sync_align.AlignCue(1.0, 2.0), sync_align.AlignCue(99999999.0, 99999999.5)],
        [(1.0, 2.0)],
        duration=10.0,
    )
    assert len(res.starts) == 2


def test_srt_vtt_blank_lines_and_arrow_escaping():
    segs = [
        {"index": 1, "start_time": 0.0, "end_time": 2.0, "original_text": "Line 1\n\nLine 2 --> 3"},
    ]
    srt = serialize_to_srt(segs, use_translated=False, apply_rtl=False).lstrip("\ufeff")
    assert "Line 1\nLine 2 --> 3" in srt
    assert "\n\nLine 2" not in srt

    vtt = serialize_to_vtt(segs, use_translated=False, apply_rtl=False)
    assert "Line 2 --&gt; 3" in vtt


def test_retime_silent_shift_never_overlaps_next_cue():
    class Cue:
        def __init__(self, s: float, e: float):
            self.start_time = s
            self.end_time = e
            self.segment_type = "DIALOGUE"

    cues = [Cue(0.0, 1.0), Cue(2.5, 4.0)]
    rt.retime_cues(cues, [(2.3, 4.0)], allow_silent_shift=True)
    assert cues[0].end_time <= cues[1].start_time - rt.CUE_GAP + 1e-6


def test_ass_fallback_color_and_filenames_truncation():
    lines = _build_highlight_events(
        "Hello world",
        0.0,
        1.0,
        "Default",
        "",
        AssStyleConfig(highlight_mode="word", highlight_color="not-hex"),
        "FFFFFF",
        False,
        42,
        stored_words=[{"w": "Hello", "s": 0.0, "e": 0.5}, {"w": "world", "s": 0.5, "e": 1.0}],
    )
    assert "&H15CCFA&" in lines[0]

    long_name = ("a" * 199) + ". trailing"
    cleaned = safe_basename(long_name, max_len=200)
    assert not cleaned.endswith(".") and not cleaned.endswith(" ")
