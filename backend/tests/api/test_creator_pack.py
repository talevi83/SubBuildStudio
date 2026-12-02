"""Creator pack: titles, description, hashtags, YouTube chapters and Shorts moments from the transcript."""
from __future__ import annotations

import json
import uuid

import pytest
from sqlmodel import Session

import app.providers.llm as llm
from app.core.database import engine
from app.models.db_models import Job, JobStatus, SubtitleSegmentRecord
from app.pipeline import creator_pack as cp
from app.providers.llm import LLMResponse, ProviderSpec

pytestmark = pytest.mark.api


def _lines(n=60, step=10.0):
    return [{"start": i * step, "end": i * step + step - 1, "text": f"line {i}"} for i in range(n)]


# ----------------------------------------------------------------------------- checks on the AI answer

def test_chapters_follow_youtubes_rules():
    raw = [cp._Chapter(start=s, title=t) for s, t in [(5, "Intro"), (130, "Setup"), (135, "Too close"),
                                                      (300, "Build"), (590, "Past the end")]]
    chapters = cp.clean_chapters(raw, duration=600)
    assert [c["time"] for c in chapters] == ["0:00", "2:10", "5:00"]  # first at 0:00, >= 10 s apart, inside the video
    assert [c["title"] for c in chapters] == ["Intro", "Setup", "Build"]
    assert cp.clean_chapters(raw[:2], duration=600) == []  # fewer than three: YouTube would ignore them


def test_shorts_snap_to_whole_lines_and_last_10_to_60_seconds():
    lines = _lines()
    raw = [
        cp._Short(start=103, end=148, title="Good one", hook="A surprising fact"),   # 100..149 on line edges
        cp._Short(start=105, end=120, title="Overlaps the first"),
        cp._Short(start=200, end=400, title="Too long"),                             # cut to <= 60 s
        cp._Short(start=500, end=503, title="Too short"),
        cp._Short(start=50, end=40, title="Backwards"),
    ]
    shorts = cp.clean_shorts(raw, lines, duration=600)
    assert [(s["start"], s["end"], s["title"]) for s in shorts] == [(100.0, 149.0, "Good one"), (200.0, 259.0, "Too long")]
    assert shorts[0]["time"] == "1:40-2:29" and shorts[0]["hook"] == "A surprising fact"


def test_hashtags_titles_and_text_exports():
    raw = cp.CreatorPackAI(
        titles=["  How I built  a robot ", "How I built a robot", "Second idea"],
        description="We build a robot.",
        hashtags=["robots", "#DIY", "diy", "home made!", ""],
        chapters=[cp._Chapter(start=0, title="Intro"), cp._Chapter(start=60, title="Parts"),
                  cp._Chapter(start=200, title="Wiring")],
        shorts=[],
    )
    pack = cp.finalize(raw, _lines(), duration=600, language="English")
    assert pack["titles"] == ["How I built a robot", "Second idea"]
    assert pack["hashtags"] == ["#robots", "#DIY", "#homemade"]
    text = cp.description_with_chapters(pack)
    assert text == "We build a robot.\n\n0:00 Intro\n1:00 Parts\n3:20 Wiring\n\n#robots #DIY #homemade"
    md = cp.to_markdown(pack, "Robot.mp4")
    assert md.startswith("# Creator pack - Robot.mp4") and "## Title ideas" in md


def test_long_transcripts_are_condensed_to_fit():
    long_lines = [{"start": i * 3.0, "end": i * 3.0 + 2.5, "text": "word " * 30} for i in range(3000)]
    text = cp.condensed_transcript(long_lines, budget=50_000)
    assert len(text) <= 50_000 and text.startswith("[0:00]")
    assert cp.fmt_time(3723) == "1:02:03" and cp.fmt_time(65) == "1:05"


# ----------------------------------------------------------------------------- the API

def _project(**kw) -> str:
    job_id = f"test_{uuid.uuid4().hex[:8]}"
    fields = dict(video_path="x.mkv", file_name="Robot.mp4", status=JobStatus.COMPLETED, enable_translation=True,
                  target_language="Hebrew", source_language="en", video_duration=600.0)
    fields.update(kw)
    with Session(engine) as session:
        session.add(Job(id=job_id, **fields))
        session.commit()
        for i, ln in enumerate(_lines(), start=1):
            session.add(SubtitleSegmentRecord(job_id=job_id, index=i, start_time=ln["start"], end_time=ln["end"],
                                              original_text=f"english {i}", translated_text=f"עברית {i}"))
        session.commit()
    return job_id


@pytest.fixture
def fake_model(monkeypatch):
    seen = {}

    def spec(provider, model, **kw):
        return ProviderSpec(provider=provider, model=model, api_key="k")

    async def call(spec, *, system_instruction, prompt, schema_cls=None, usage=None, stage="", **kw):
        seen.update(system=system_instruction, prompt=prompt, stage=stage)
        if usage is not None:
            usage.record_counts(stage=stage, provider="google", model=spec.model, input_tokens=1000, output_tokens=200)
        return LLMResponse(text=json.dumps({
            "titles": ["Building a robot"], "description": "We build a robot.", "hashtags": ["robots"],
            "chapters": [{"start": 0, "title": "Intro"}, {"start": 120, "title": "Parts"}, {"start": 300, "title": "Wiring"}],
            "shorts": [{"start": 100, "end": 150, "title": "The spark", "hook": "Sparks fly"}],
        }), provider="google", model=spec.model)

    monkeypatch.setattr(llm, "resolve_provider_spec", spec)
    monkeypatch.setattr(llm, "call_text_json", call)
    return seen


def test_make_keep_and_download_a_creator_pack(client, fake_model):
    job_id = _project()
    assert client.get(f"/api/jobs/{job_id}/creator-pack").json() is None
    res = client.post(f"/api/jobs/{job_id}/creator-pack", json={"use_translated": True, "notes": "Channel: Robo Tal"})
    assert res.status_code == 200, res.text
    pack = res.json()
    assert pack["language"] == "Hebrew" and pack["from_translation"] is True
    assert [c["time"] for c in pack["chapters"]] == ["0:00", "2:00", "5:00"]
    assert pack["shorts"][0]["time"] == "1:40-2:29"
    assert "Hebrew" in fake_model["system"] and "עברית 1" in fake_model["prompt"] and "Robo Tal" in fake_model["prompt"]

    assert client.get(f"/api/jobs/{job_id}/creator-pack").json()["titles"] == ["Building a robot"]  # kept
    md = client.get(f"/api/jobs/{job_id}/export/creator-pack")
    assert md.status_code == 200 and "Robot.creator-pack.md" in md.headers["content-disposition"]
    assert "0:00 Intro" in md.text
    with Session(engine) as session:
        usage = json.loads(session.get(Job, job_id).usage_json)
    assert "creator" in usage["stages"]  # its cost shows with the project's


def test_original_language_and_refusals(client, fake_model):
    job_id = _project()
    pack = client.post(f"/api/jobs/{job_id}/creator-pack", json={"use_translated": False}).json()
    assert pack["language"] == "English" and pack["from_translation"] is False
    assert "english 1" in fake_model["prompt"]

    running = _project(status=JobStatus.TRANSLATING)
    assert client.post(f"/api/jobs/{running}/creator-pack", json={}).status_code == 409
    assert client.post("/api/jobs/nope/creator-pack", json={}).status_code == 404
    assert client.get(f"/api/jobs/{_project()}/export/creator-pack").status_code == 404


def test_model_failure_is_reported(client, monkeypatch, fake_model):
    async def broken(*a, **k):
        raise RuntimeError("quota exceeded")

    monkeypatch.setattr(llm, "call_text_json", broken)
    res = client.post(f"/api/jobs/{_project()}/creator-pack", json={})
    assert res.status_code == 502 and "quota exceeded" in res.json()["detail"]
