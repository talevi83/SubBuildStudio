"""Translation memory: human-approved lines reused as references by later projects."""
from __future__ import annotations

import json
import uuid
from typing import Any, List

import pytest
from sqlmodel import Session

from app.core import translation_memory as tm
from app.core.database import engine
from app.models.db_models import Job, JobStatus, SubtitleSegmentRecord
from app.pipeline.stages.translate_stage import TranslateStage
from app.providers.translation.base import BaseTranslator
from app.providers.translation.gemini_provider import format_glossary
from app.providers.translation.glossary_pruner import prune_glossary_for_batch
from tests.fixtures.builders import wait_for_job

pytestmark = pytest.mark.api


@pytest.fixture(autouse=True)
def fresh_memory(client):
    tm.clear()
    tm.set_enabled(True)
    yield
    tm.clear()
    tm.set_enabled(True)


def _project(lines, translated=None, **kw) -> str:
    job_id = f"test_{uuid.uuid4().hex[:8]}"
    fields = dict(video_path="x.mkv", file_name="Ep.mkv", status=JobStatus.COMPLETED, enable_translation=True,
                  target_language="Hebrew", source_language="en")
    fields.update(kw)
    with Session(engine) as session:
        session.add(Job(id=job_id, **fields))
        session.commit()
        for i, text in enumerate(lines, start=1):
            session.add(SubtitleSegmentRecord(
                job_id=job_id, index=i, start_time=i * 2.0, end_time=i * 2.0 + 1.5, original_text=text,
                translated_text=(translated[i - 1] if translated else None),
            ))
        session.commit()
    return job_id


# ----------------------------------------------------------------------------- the store

def test_normalize_and_eligible():
    assert tm.normalize("  - Welcome  back\nto the‏ channel! ") == "welcome back to the channel!"
    assert tm.eligible("Welcome back!") and not tm.eligible("OK.") and not tm.eligible("Yes")
    assert not tm.eligible("x" * 400 + " y")


def test_remember_and_lookup_round_trip():
    assert tm.remember_pairs("en", "Hebrew", [("Welcome back to the channel!", "ברוכים השבים לערוץ!"),
                                              ("OK.", "בסדר.")]) == 1  # too short to be a reference
    hits = tm.lookup("en", "hebrew", ["- welcome back to the  channel!", "Something new here."])
    assert hits == [{"source": "Welcome back to the channel!", "target": "ברוכים השבים לערוץ!"}]
    assert tm.lookup("en", "Arabic", ["Welcome back to the channel!"]) == []  # per target language
    tm.remember_pairs("en", "Hebrew", [("Welcome back to the channel!", "שוב ברוכים הבאים!")])
    assert tm.lookup("en", "Hebrew", ["Welcome back to the channel!"])[0]["target"] == "שוב ברוכים הבאים!"  # newest wins
    stats = tm.stats()
    assert stats["total"] == 1 and stats["pairs"] == [{"source_lang": "en", "target_lang": "hebrew", "count": 1}]


def test_lookup_prefers_the_same_spoken_language():
    tm.remember_pairs("es", "Hebrew", [("No problem at all", "spanish source")])
    assert tm.lookup("en", "Hebrew", ["No problem at all"]) == []
    tm.remember_pairs("", "Hebrew", [("No problem at all", "unknown source")])
    assert tm.lookup("en", "Hebrew", ["No problem at all"])[0]["target"] == "unknown source"


def test_clear_one_language_or_all():
    tm.remember_pairs("en", "Hebrew", [("Thanks for watching!", "תודה שצפיתם!")])
    tm.remember_pairs("en", "Arabic", [("Thanks for watching!", "شكرا للمشاهدة!")])
    assert tm.clear("arabic") == 1
    assert tm.stats()["total"] == 1
    assert tm.clear() == 1 and tm.stats()["total"] == 0


# ----------------------------------------------------------------------------- what goes in

def test_a_corrected_translation_is_remembered(client):
    job_id = _project(["Thanks for watching, see you next week!"], ["תודה"])
    seg = client.get(f"/api/jobs/{job_id}").json()["segments"][0]
    res = client.patch(f"/api/jobs/{job_id}/segments/{seg['id']}", json={"translated_text": "תודה שצפיתם, נתראה בשבוע הבא!"})
    assert res.status_code == 200
    assert tm.lookup("en", "Hebrew", ["Thanks for watching, see you next week!"])[0]["target"] == "תודה שצפיתם, נתראה בשבוע הבא!"


def test_original_text_fixes_and_disabled_memory_store_nothing(client):
    job_id = _project(["Thanks for watching, see you next week!"], ["תודה"])
    seg = client.get(f"/api/jobs/{job_id}").json()["segments"][0]
    client.patch(f"/api/jobs/{job_id}/segments/{seg['id']}", json={"original_text": "Thanks for watching, see you soon!"})
    assert tm.stats()["total"] == 0
    assert client.put("/api/translation-memory/settings", json={"enabled": False}).json()["enabled"] is False
    client.patch(f"/api/jobs/{job_id}/segments/{seg['id']}", json={"translated_text": "תודה רבה שצפיתם!"})
    assert tm.stats()["total"] == 0


def test_replace_all_edits_are_remembered(client):
    job_id = _project(["Smash that like button.", "Hit the bell icon now."], ["a", "b"])
    segs = client.get(f"/api/jobs/{job_id}").json()["segments"]
    res = client.patch(f"/api/jobs/{job_id}/segments", json=[
        {"id": segs[0]["id"], "translated_text": "תנו לייק."},
        {"id": segs[1]["id"], "translated_text": "לחצו על הפעמון."},
    ])
    assert res.status_code == 200
    assert tm.stats()["total"] == 2


def test_approving_a_project_saves_its_translated_lines(client):
    job_id = _project(["Welcome to the show tonight.", "We have a great guest.", "Hmm"], ["ברוכים הבאים לתוכנית.", None, "המ"])
    res = client.post(f"/api/jobs/{job_id}/translation-memory")
    assert res.status_code == 200 and res.json()["saved"] == 1  # untranslated and too-short lines skipped
    untranslated = _project(["Welcome to the show tonight."], enable_translation=False)
    assert client.post(f"/api/jobs/{untranslated}/translation-memory").status_code == 400
    assert client.post("/api/jobs/nope/translation-memory").status_code == 404
    assert client.delete("/api/translation-memory").json()["total"] == 0


# ----------------------------------------------------------------------------- what comes out

class GlossarySpy(BaseTranslator):
    glossaries: List[Any] = []

    async def build_glossary(self, segments, source_lang, target_lang, context_notes="", known_glossary=None):
        return {"summary": "show", "characters": [], "terms": []}

    async def translate_segments(self, segments, source_lang, target_lang, context_notes="", apply_rtl=False,
                                 on_batch_complete=None, glossary=None, context_segments=None):
        GlossarySpy.glossaries.append(glossary)
        for s in segments:
            s.translated_text, s.translation_failed = f"t{s.index}", False
        if on_batch_complete:
            await on_batch_complete(segments, 100.0)
        return segments


def test_translation_gets_the_approved_lines_as_references(client, monkeypatch):
    tm.remember_pairs("en", "Hebrew", [("Welcome back to the channel!", "ברוכים השבים לערוץ!")])
    GlossarySpy.glossaries = []
    monkeypatch.setattr(TranslateStage, "_make_translator", lambda self, ctx: GlossarySpy())
    job_id = _project(["Welcome back to the channel!", "Today we build a robot."])

    assert client.post(f"/api/jobs/{job_id}/translate", json={}).status_code == 200
    wait_for_job(client, job_id)
    sent = GlossarySpy.glossaries[-1]
    assert sent["memory"] == [{"source": "Welcome back to the channel!", "target": "ברוכים השבים לערוץ!"}]
    # The project's own glossary (shown and editable in the studio) is not polluted
    with Session(engine) as session:
        stored = json.loads(session.get(Job, job_id).glossary_json or "{}")
    assert "memory" not in stored


def test_memory_off_sends_no_references(client, monkeypatch):
    tm.remember_pairs("en", "Hebrew", [("Welcome back to the channel!", "ברוכים השבים לערוץ!")])
    tm.set_enabled(False)
    GlossarySpy.glossaries = []
    monkeypatch.setattr(TranslateStage, "_make_translator", lambda self, ctx: GlossarySpy())
    job_id = _project(["Welcome back to the channel!"])
    client.post(f"/api/jobs/{job_id}/translate", json={})
    wait_for_job(client, job_id)
    assert not (GlossarySpy.glossaries[-1] or {}).get("memory")


def test_each_batch_only_gets_its_own_lines_and_the_prompt_shows_them():
    glossary = {"summary": "", "characters": [], "terms": [], "memory": [
        {"source": "Welcome back to the channel!", "target": "ברוכים השבים לערוץ!"},
        {"source": "Thanks for watching!", "target": "תודה שצפיתם!"},
    ]}
    batch = [{"original_text": "- welcome back  to the channel!"}, {"original_text": "Something else"}]
    pruned = prune_glossary_for_batch(glossary, batch)
    assert pruned["memory"] == [{"source": "Welcome back to the channel!", "target": "ברוכים השבים לערוץ!"}]
    text = format_glossary(pruned)
    assert "translation memory" in text and '"Welcome back to the channel!" → "ברוכים השבים לערוץ!"' in text
    assert "Thanks for watching" not in text
