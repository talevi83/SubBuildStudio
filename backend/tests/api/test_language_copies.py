"""More target languages: a translated copy per language, sharing the transcription and timing."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import List

import pytest
from sqlmodel import Session

from app.core import language_copies as lc
from app.core.config import settings
from app.core.database import engine
from app.models.db_models import Job, JobStatus, SubtitleSegmentRecord
from app.pipeline.stages.translate_stage import TranslateStage
from app.providers.translation.base import BaseTranslator
from tests.fixtures.builders import wait_for_job

pytestmark = pytest.mark.api


class LanguageTranslator(BaseTranslator):
    """Writes "<language> <index>" and records when each language started and ended."""

    events: List[str] = []

    async def build_glossary(self, segments, source_lang, target_lang, context_notes="", known_glossary=None):
        return {"summary": "", "characters": [], "terms": []}

    async def translate_segments(self, segments, source_lang, target_lang, context_notes="", apply_rtl=False,
                                 on_batch_complete=None, glossary=None, context_segments=None):
        LanguageTranslator.events.append(f"start {target_lang}")
        await asyncio.sleep(0.05)
        for s in segments:
            s.translated_text, s.translation_failed = f"{target_lang} {s.index}", False
        if on_batch_complete:
            await on_batch_complete(segments, 100.0)
        LanguageTranslator.events.append(f"end {target_lang}")
        return segments


@pytest.fixture
def translator(monkeypatch):
    LanguageTranslator.events = []
    monkeypatch.setattr(TranslateStage, "_make_translator", lambda self, ctx: LanguageTranslator())


def _project(**kw) -> str:
    job_id = f"test_{uuid.uuid4().hex[:8]}"
    defaults = dict(
        video_path="x.mkv", file_name="Movie.mkv", status=JobStatus.COMPLETED,
        enable_translation=True, target_language="Hebrew", glossary_profile="My Show",
    )
    defaults.update(kw)
    with Session(engine) as session:
        session.add(Job(id=job_id, **defaults))
        session.commit()
        for i, text in enumerate(["Hello there.", "How are you?", "Fine."], start=1):
            session.add(SubtitleSegmentRecord(
                job_id=job_id, index=i, start_time=i * 2.0, end_time=i * 2.0 + 1.5, original_text=text,
                translated_text=f"עברית {i}", speaker="SPEAKER_01",
            ))
        session.commit()
    return job_id


def _wait_all(client, ids, timeout=15.0):
    return [wait_for_job(client, i, timeout=timeout) for i in ids]


def test_copies_are_translated_one_language_after_another(client, translator):
    source = _project()
    res = client.post(f"/api/jobs/{source}/translate-copies",
                      json={"target_languages": ["Arabic", "Russian", "arabic", "Hebrew"]})
    assert res.status_code == 200, res.text
    copies = res.json()
    assert [c["target_language"] for c in copies] == ["Arabic", "Russian"]  # duplicates and its own language dropped

    done = _wait_all(client, [c["id"] for c in copies])
    arabic, russian = done
    assert [s["translated_text"] for s in arabic["segments"]] == ["Arabic 1", "Arabic 2", "Arabic 3"]
    assert [s["translated_text"] for s in russian["segments"]] == ["Russian 1", "Russian 2", "Russian 3"]
    # Same lines, timing and speakers as the source
    assert [s["original_text"] for s in arabic["segments"]] == ["Hello there.", "How are you?", "Fine."]
    assert [s["start_time"] for s in arabic["segments"]] == [2.0, 4.0, 6.0]
    assert {s["speaker"] for s in arabic["segments"]} == {"SPEAKER_01"}
    # One after another, never both at once
    assert LanguageTranslator.events == ["start Arabic", "end Arabic", "start Russian", "end Russian"]
    # The source project is untouched
    src = client.get(f"/api/jobs/{source}").json()
    assert [s["translated_text"] for s in src["segments"]] == ["עברית 1", "עברית 2", "עברית 3"]
    with Session(engine) as session:
        assert session.get(Job, arabic["id"]).glossary_profile == "My Show (Arabic)"


def test_translate_copies_validation(client, translator):
    source = _project()
    assert client.post(f"/api/jobs/{source}/translate-copies", json={"target_languages": ["hebrew"]}).status_code == 400
    assert client.post(f"/api/jobs/{source}/translate-copies", json={"target_languages": ["<b>x</b>"]}).status_code == 400
    assert client.post(f"/api/jobs/{source}/translate-copies", json={"target_languages": []}).status_code == 422
    assert client.post("/api/jobs/nope/translate-copies", json={"target_languages": ["Arabic"]}).status_code == 404
    running = _project(status=JobStatus.TRANSLATING)
    assert client.post(f"/api/jobs/{running}/translate-copies", json={"target_languages": ["Arabic"]}).status_code == 409
    empty = f"test_{uuid.uuid4().hex[:8]}"
    with Session(engine) as session:
        session.add(Job(id=empty, video_path="x.mkv", file_name="x.mkv", status=JobStatus.COMPLETED))
        session.commit()
    assert client.post(f"/api/jobs/{empty}/translate-copies", json={"target_languages": ["Arabic"]}).status_code == 400


def test_a_copy_cancelled_while_waiting_is_skipped(client, translator):
    source = _project()
    first, second = lc.create_language_copies(source, ["Arabic", "Russian"])
    assert client.post(f"/api/jobs/{first}/cancel").status_code == 200  # still QUEUED: cancelled directly

    client.portal.call(lc.translate_copies, [first, second])  # on the app's own event loop
    assert client.get(f"/api/jobs/{first}").json()["status"] == "CANCELLED"
    assert wait_for_job(client, second)["segments"][0]["translated_text"] == "Russian 1"
    assert LanguageTranslator.events == ["start Russian", "end Russian"]


def test_new_project_keeps_its_extra_languages_until_its_run_ends(client, monkeypatch, tmp_path):
    video = settings.storage_dir / "uploads" / f"{uuid.uuid4().hex[:8]}_langs.mkv"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"fake video")
    monkeypatch.setattr("app.api.routes_jobs.spawn_background", lambda coro: (coro.close(), None)[1])

    res = client.post("/api/jobs", json={
        "video_path": str(video), "enable_translation": True, "target_language": "Hebrew",
        "extra_target_languages": ["Arabic", "Hebrew", "Russian"],
    })
    assert res.status_code == 200, res.text
    with Session(engine) as session:
        assert json.loads(session.get(Job, res.json()["id"]).extra_languages_json) == ["Arabic", "Russian"]

    plain = client.post("/api/jobs", json={
        "video_path": str(video), "enable_translation": False, "extra_target_languages": ["Arabic"],
    })
    with Session(engine) as session:
        assert session.get(Job, plain.json()["id"]).extra_languages_json is None  # nothing to translate

    bad = client.post("/api/jobs", json={"video_path": str(video), "extra_target_languages": ["a\nb"]})
    assert bad.status_code == 400


def test_pending_languages_start_once(client, monkeypatch):
    source = _project(extra_languages_json=json.dumps(["Arabic", "Russian"]))
    started = []
    monkeypatch.setattr(
        "app.pipeline.orchestrator.spawn_background", lambda coro: (started.append(coro), coro.close())
    )

    ids = asyncio.run(lc.start_pending_copies(source))
    assert len(ids) == 2 and len(started) == 1
    with Session(engine) as session:
        assert session.get(Job, source).extra_languages_json is None
        assert [session.get(Job, i).target_language for i in ids] == ["Arabic", "Russian"]
        assert all(session.get(Job, i).status == JobStatus.QUEUED for i in ids)
    assert asyncio.run(lc.start_pending_copies(source)) == []  # a later run doesn't copy again


def test_normalize_languages():
    assert lc.normalize_languages([" Arabic ", "arabic", "", "auto", "Russian"], exclude="hebrew") == ["Arabic", "Russian"]
    with pytest.raises(ValueError):
        lc.normalize_languages([f"L{i}" for i in range(lc.MAX_EXTRA_LANGUAGES + 1)])
    assert lc.language_profile_name("My Show", "Arabic") == "My Show (Arabic)"
    assert lc.language_profile_name(None, "Arabic") is None
