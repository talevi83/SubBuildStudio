"""Unit tests for the feature-flagged Embedded Dual-Source (EN + AR) subtitle pivot pipeline."""
import json
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.core.config import settings
from app.core.database import engine
from app.main import app
from app.models.db_models import Job, JobStatus
from app.models.schemas import AudioStreamInfo, SubtitleStreamInfo
from app.pipeline.context import PipelineContext
from app.pipeline.embedded_tracks import pick_track_by_language
from app.pipeline.frame_sampling import frame_scale_filter
from app.pipeline.orchestrator import PipelineOrchestrator
from app.pipeline.stages.audio_stage import AudioExtractionStage
from app.pipeline.stages.embedded_dual_source_stage import DualSourceSyncStage
from app.providers.translation.base import TranslatableSegment
from app.providers.translation.gemini_provider import (
    GeminiTranslator,
    build_subtitle_system_prompt,
)
from app.services.dual_source_aligner import (
    AlignedCue,
    TimedCue,
    align_dual_cues,
    align_en_ar_cues,
    attach_secondary_anchor,
    evaluate_alignment_quality,
    parse_srt_cues,
    select_subtitle_pair,
)


# ---------------------------------------------------------------------------
# 1. Feature-flag gating on /api/config, /api/system/info & /api/jobs
# ---------------------------------------------------------------------------

def test_feature_flag_gating_on_config_and_job_creation(tmp_path, monkeypatch):
    video = tmp_path / "Movie.2026.1080p.WEB-DL.mkv"
    video.write_bytes(b"\x00" * 160_000)

    monkeypatch.setattr(PipelineOrchestrator, "run", lambda self: None)
    monkeypatch.setattr("app.api.routes_jobs.spawn_background", lambda coro: None)

    with TestClient(app) as client:
        monkeypatch.setattr(settings, "enable_dual_source_pivot", False)
        cfg_off = client.get("/api/config")
        assert cfg_off.status_code == 200
        assert cfg_off.json()["dual_source_pivot_enabled"] is False
        sys_off = client.get("/api/system/info")
        assert sys_off.status_code == 200
        assert sys_off.json()["dual_source_pivot_enabled"] is False

        # Job creation ignores enable_dual_source_pivot=True when server flag is off
        r_off = client.post(
            "/api/jobs",
            json={
                "video_path": str(video),
                "enable_dual_source_pivot": True,
                "dual_source_en_srt": "1\n00:00:01,000 --> 00:00:02,000\nHi\n",
                "dual_source_ar_srt": "1\n00:00:01,000 --> 00:00:02,000\nمرحبا\n",
            },
        )
        assert r_off.status_code == 200, r_off.text
        assert r_off.json()["enable_dual_source_pivot"] is False

        monkeypatch.setattr(settings, "enable_dual_source_pivot", True)
        cfg_on = client.get("/api/config")
        assert cfg_on.status_code == 200
        assert cfg_on.json()["dual_source_pivot_enabled"] is True
        sys_on = client.get("/api/system/info")
        assert sys_on.status_code == 200
        assert sys_on.json()["dual_source_pivot_enabled"] is True

        r_on = client.post(
            "/api/jobs",
            json={
                "video_path": str(video),
                "enable_dual_source_pivot": True,
            },
        )
        assert r_on.status_code == 200, r_on.text
        assert r_on.json()["enable_dual_source_pivot"] is True


# ---------------------------------------------------------------------------
# 2. Orchestrator routing & stage skipping / graceful fallback
# ---------------------------------------------------------------------------

def test_orchestrator_stages_gated_by_dual_source_flag(monkeypatch):
    orch = PipelineOrchestrator("job_ds_gate")
    try:
        ctx = PipelineContext(
            job_id="job_ds_gate",
            video_path="film.mkv",
            file_name="film.mkv",
            enable_dual_source_pivot=True,
            enable_diarization=True,
            detect_onscreen_text=True,
            enable_translation=True,
        )
        monkeypatch.setattr(settings, "enable_dual_source_pivot", False)
        stages_off = [st for st, _ in orch._stages(ctx)]
        assert JobStatus.DUAL_SOURCE_SYNC not in stages_off

        monkeypatch.setattr(settings, "enable_dual_source_pivot", True)
        stages_on = [st for st, _ in orch._stages(ctx)]
        assert JobStatus.DUAL_SOURCE_SYNC in stages_on
        assert stages_on.index(JobStatus.EXTRACTING_AUDIO) + 1 == stages_on.index(JobStatus.DUAL_SOURCE_SYNC)
    finally:
        from app.pipeline.orchestrator import active_pipelines

        active_pipelines.pop("job_ds_gate", None)


@pytest.mark.asyncio
async def test_orchestrator_skips_whisper_diarize_vision_when_dual_source_active(tmp_path, monkeypatch):
    video = tmp_path / "The.Uprising.2026.WEB-DL.mkv"
    video.write_bytes(b"\x11" * 160_000)
    monkeypatch.setattr(settings, "enable_dual_source_pivot", True)

    en_srt = "1\n00:00:01,000 --> 00:00:03,000\nWhere are you going?\n"
    ar_srt = (
        "1\n00:00:01,000 --> 00:00:03,000\nإلى أين تذهبين؟\n\n"
        "2\n00:00:05,000 --> 00:00:07,000\nبعد عام واحد\n"
    )
    job_id = "job_ds_skip_01"
    with Session(engine) as session:
        session.add(
            Job(
                id=job_id,
                video_path=str(video),
                file_name=video.name,
                status=JobStatus.IDLE,
                enable_dual_source_pivot=True,
                dual_source_en_srt=en_srt,
                dual_source_ar_srt=ar_srt,
                vocal_isolation=True,
                vocal_isolation_mode="on",
                enable_diarization=True,
                detect_onscreen_text=True,
                enable_translation=True,
                target_language="Hebrew",
            )
        )
        session.commit()

    called = []

    async def _ok_probe(self, ctx, on_progress=None):
        called.append("PROBE")
        ctx.duration = 10.0

    async def _ok_audio(self, ctx, on_progress=None):
        called.append("AUDIO")
        wav = tmp_path / "extracted.wav"
        wav.write_bytes(b"RIFF")
        ctx.audio_wav_path = str(wav)

    async def _fail_if_called(name):
        raise AssertionError(f"{name} should have been skipped when Dual-Source is active!")

    async def _ok_translate(self, ctx, on_progress=None):
        called.append("TRANSLATE")
        for seg in ctx.refined_segments:
            seg["translated_text"] = "טקסט מתורגם"

    with (
        patch("app.pipeline.stages.probe_stage.ProbeStage.execute", _ok_probe),
        patch("app.pipeline.stages.audio_stage.AudioExtractionStage.execute", _ok_audio),
        patch("app.services.dual_source_sync.sync_srt_to_audio", lambda ref, src, out, **kw: (out.write_text(src.read_text(encoding="utf-8"), encoding="utf-8"), {"synced": True, "engine": "ffsubsync", "offset_seconds": -0.25, "scale_factor": None, "warning": None})[1]),
        patch("app.pipeline.stages.vocal_isolation_stage.VocalIsolationStage.execute", lambda self, ctx, on_progress=None: _fail_if_called("VOCAL_ISOLATION")),
        patch("app.pipeline.stages.transcribe_stage.TranscribeStage.execute", lambda self, ctx, on_progress=None: _fail_if_called("TRANSCRIBING")),
        patch("app.pipeline.stages.diarize_stage.DiarizeStage.execute", lambda self, ctx, on_progress=None: _fail_if_called("DIARIZING")),
        patch("app.pipeline.stages.ocr_stage.OnScreenTextStage.execute", lambda self, ctx, on_progress=None: _fail_if_called("SCANNING_ONSCREEN")),
        patch("app.pipeline.stages.translate_stage.TranslateStage.execute", _ok_translate),
    ):
        orch = PipelineOrchestrator(job_id)
        await orch.run()

    assert called == ["PROBE", "AUDIO", "TRANSLATE"]
    assert orch._ctx is not None
    assert orch._ctx.dual_source_active is True
    assert orch._ctx.dual_source_report["alignment"]["ar_only_count"] == 1
    kinds = {s.get("dual_source_kind") for s in orch._ctx.refined_segments}
    assert kinds == {"EN_AR", "AR_ONLY"}


@pytest.mark.asyncio
async def test_orchestrator_falls_back_to_whisper_when_dual_source_unavailable(tmp_path, monkeypatch):
    video = tmp_path / "NoSubs.2026.mkv"
    video.write_bytes(b"\x22" * 160_000)
    monkeypatch.setattr(settings, "enable_dual_source_pivot", True)

    job_id = "job_ds_fallback_01"
    with Session(engine) as session:
        session.add(
            Job(
                id=job_id,
                video_path=str(video),
                file_name=video.name,
                status=JobStatus.IDLE,
                enable_dual_source_pivot=True,
                enable_diarization=False,
                detect_onscreen_text=True,
                enable_translation=False,
            )
        )
        session.commit()

    called = []

    async def _ok_probe(self, ctx, on_progress=None):
        called.append("PROBE")
        ctx.duration = 10.0

    async def _ok_audio(self, ctx, on_progress=None):
        called.append("AUDIO")

    async def _ok_transcribe(self, ctx, on_progress=None):
        called.append("TRANSCRIBE")

    async def _ok_ocr(self, ctx, on_progress=None):
        called.append("OCR")

    with (
        patch("app.pipeline.stages.probe_stage.ProbeStage.execute", _ok_probe),
        patch("app.pipeline.stages.audio_stage.AudioExtractionStage.execute", _ok_audio),
        patch("app.pipeline.stages.transcribe_stage.TranscribeStage.execute", _ok_transcribe),
        patch("app.pipeline.stages.ocr_stage.OnScreenTextStage.execute", _ok_ocr),
    ):
        orch = PipelineOrchestrator(job_id)
        await orch.run()

    assert called == ["PROBE", "AUDIO", "TRANSCRIBE", "OCR"]
    assert orch._ctx is not None and orch._ctx.dual_source_active is False


@pytest.mark.asyncio
async def test_dual_source_no_embedded_subs_and_no_manual_falls_back_cleanly(tmp_path, monkeypatch):
    video = tmp_path / "NoEmbedded.2026.mkv"
    video.write_bytes(b"\x00" * 160_000)
    monkeypatch.setattr(settings, "enable_dual_source_pivot", True)
    monkeypatch.setattr(settings, "storage_dir", tmp_path)

    ctx = PipelineContext(
        job_id="job_ds_none",
        video_path=str(video),
        file_name=video.name,
        duration=120.0,
        enable_dual_source_pivot=True,
        subtitle_streams=[],
    )
    await DualSourceSyncStage().execute(ctx)
    assert ctx.dual_source_active is False
    assert ctx.dual_source_report["pair_mode"] == "none"
    assert ctx.dual_source_report["source"] == "embedded"


# ---------------------------------------------------------------------------
# 3. Cross-language alignment (1:1, 1:many, +-1.5s window, EN-only, AR-only)
# ---------------------------------------------------------------------------

def test_align_en_ar_cues_covers_1_to_1_1_to_many_window_and_onscreen():
    en_cues = [
        TimedCue(1, 1.0, 3.0, "Hello, friend."),                      # 1:1 overlap
        TimedCue(2, 5.0, 9.0, "Wait right here until I return."),     # 1:many overlap (2 AR cues)
        TimedCue(3, 12.0, 14.0, "Who are you?"),                      # +-1.5s shifted midpoint match
        TimedCue(4, 20.0, 22.0, "Watch out!"),                        # EN_ONLY
    ]
    ar_cues = [
        TimedCue(1, 1.2, 2.9, "مرحباً يا صديقي."),
        TimedCue(2, 5.1, 6.9, "انتظر هنا"),
        TimedCue(3, 7.1, 8.8, "حتى أعود."),
        TimedCue(4, 14.1, 14.8, "من أنتِ؟"),                          # en mid=13.0, ar mid=14.45 -> 1.45s, edge=0.1s
        TimedCue(5, 30.0, 33.0, "إنجلترا، ١٣٨١"),                      # AR_ONLY on-screen
    ]

    aligned, stats = align_en_ar_cues(en_cues, ar_cues, window_sec=1.5)
    assert stats == {
        "en_total": 4,
        "ar_total": 5,
        "paired_count": 3,
        "en_only_count": 1,
        "ar_only_count": 1,
    }
    assert aligned[0].alignment_kind == "EN_AR"
    assert aligned[0].reference_text == "مرحباً يا صديقي."

    assert aligned[1].alignment_kind == "EN_AR"
    assert "انتظر هنا" in (aligned[1].reference_text or "")
    assert "حتى أعود." in (aligned[1].reference_text or "")

    assert aligned[2].alignment_kind == "EN_AR"
    assert aligned[2].reference_text == "من أنتِ؟"

    assert aligned[3].alignment_kind == "EN_ONLY"
    assert aligned[3].reference_text is None

    assert aligned[4].alignment_kind == "AR_ONLY"
    assert aligned[4].segment_type == "ON_SCREEN"
    assert aligned[4].reference_text == "إنجلترا، ١٣٨١"

    parsed = parse_srt_cues("1\n00:00:01,000 --> 00:00:02,500\n{\\an8}London, 1381\n")
    assert len(parsed) == 1 and parsed[0].top_positioned is True


# ---------------------------------------------------------------------------
# 4. Dual-source prompt & structured JSON batch translation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_dual_source_prompt_and_batch_json_roundtrip(monkeypatch):
    prompt = build_subtitle_system_prompt(
        "English",
        "Hebrew",
        static_glossary=True,
        dual_source_mode=True,
    )
    assert "DUAL-SOURCE GENDER ANCHOR MODE" in prompt
    assert "ar_reference" in prompt
    assert "AR_ONLY" in prompt

    seen_payloads = []
    seen_sys = []

    class _FakeModels:
        def generate_content(self, model, contents, config):
            seen_sys.append(config.system_instruction)
            payload = json.loads(contents)
            seen_payloads.append(payload)
            return types.SimpleNamespace(
                text=json.dumps({
                    "translations": [
                        {
                            "id": item["id"],
                            "text": "[אנגליה, 1381]" if item.get("dual_source_kind") == "AR_ONLY" else "מתי חזרת?",
                            "addressee_form": "" if item.get("dual_source_kind") == "AR_ONLY" else "f",
                        }
                        for item in payload["target_batch"]
                    ]
                })
            )

    translator = GeminiTranslator(api_key="fake-key", batch_size=10, dual_source_mode=True, prune_glossary=False)
    translator.client = types.SimpleNamespace(models=_FakeModels())

    segs = [
        TranslatableSegment(
            index=1,
            start_time=1.0,
            end_time=3.0,
            original_text="When did you come back?",
            reference_text="متى عدتِ؟",
            dual_source_kind="EN_AR",
            segment_type="DIALOGUE",
        ),
        TranslatableSegment(
            index=2,
            start_time=5.0,
            end_time=8.0,
            original_text="إنجلترا، ١٣٨١",
            reference_text="إنجلترا، ١٣٨١",
            dual_source_kind="AR_ONLY",
            segment_type="ON_SCREEN",
        ),
    ]
    out = await translator.translate_segments(segs, "English", "Hebrew")
    assert len(seen_payloads) == 1
    tb = seen_payloads[0]["target_batch"]
    assert tb[0]["ar_reference"] == "متى عدتِ؟"
    assert tb[0]["dual_source_kind"] == "EN_AR"
    assert tb[1]["dual_source_kind"] == "AR_ONLY"
    assert out[0].translated_text == "מתי חזרת?"
    assert out[0].addressee_form == "f"
    assert out[1].translated_text == "[אנגליה, 1381]"


# ---------------------------------------------------------------------------
# 5. Embedded-first track detection & local override pairing
# ---------------------------------------------------------------------------

def test_pick_track_by_language_finds_embedded_en_and_ar_and_skips_forced_commentary():
    streams = [
        SubtitleStreamInfo(index=0, codec_name="hdmv_pgs_subtitle", language="eng", title="PGS", text_based=False),
        SubtitleStreamInfo(index=1, codec_name="subrip", language="eng", title="Forced Signs", forced=True, text_based=True),
        SubtitleStreamInfo(index=2, codec_name="subrip", language="eng", title="Director Commentary", text_based=True),
        SubtitleStreamInfo(index=3, codec_name="subrip", language="eng", title="English SDH", text_based=True),
        SubtitleStreamInfo(index=4, codec_name="subrip", language="eng", title="English", default=True, text_based=True),
        SubtitleStreamInfo(index=5, codec_name="subrip", language="ara", title="Arabic", text_based=True),
    ]
    en_best = pick_track_by_language(streams, "en")
    ar_best = pick_track_by_language(streams, "ar")
    assert en_best is not None and en_best.index == 4
    assert ar_best is not None and ar_best.index == 5
    assert pick_track_by_language(streams, "fr") is None


@pytest.mark.asyncio
async def test_dual_source_uses_embedded_en_and_ar_without_audio_sync(tmp_path, monkeypatch):
    video = tmp_path / "Embedded.2026.mkv"
    video.write_bytes(b"\x00" * 160_000)
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFF")
    monkeypatch.setattr(settings, "enable_dual_source_pivot", True)
    monkeypatch.setattr(settings, "storage_dir", tmp_path)

    en_srt = "1\n00:00:01,000 --> 00:00:03,000\nDid you see him?\n"
    ar_srt = (
        "1\n00:00:01,000 --> 00:00:03,000\nهل رأيتِهِ؟\n\n"
        "2\n00:00:06,000 --> 00:00:08,000\nبعد عام\n"
    )

    ctx = PipelineContext(
        job_id="job_ds_emb_both",
        video_path=str(video),
        file_name=video.name,
        audio_wav_path=str(wav),
        enable_dual_source_pivot=True,
        subtitle_streams=[
            SubtitleStreamInfo(index=0, codec_name="subrip", language="eng", title="English", text_based=True),
            SubtitleStreamInfo(index=1, codec_name="subrip", language="ara", title="Arabic", text_based=True),
        ],
    )

    async def _fake_extract(vpath, stream):
        return en_srt if stream.index == 0 else ar_srt

    def _forbid_sync(*args, **kwargs):
        raise AssertionError("sync_srt_to_audio should not run on embedded container tracks!")

    with (
        patch("app.pipeline.stages.embedded_dual_source_stage.extract_track_as_srt", _fake_extract),
        patch("app.pipeline.stages.embedded_dual_source_stage.sync_srt_to_audio", _forbid_sync),
    ):
        await DualSourceSyncStage().execute(ctx)

    assert ctx.dual_source_active is True
    assert ctx.dual_source_report["source"] == "embedded"
    assert ctx.dual_source_report["en_sync"]["engine"] == "embedded"
    assert ctx.dual_source_report["ar_sync"]["engine"] == "embedded"
    assert len(ctx.embedded_dialogue_segments) == 1
    assert ctx.embedded_dialogue_segments[0]["dual_source_kind"] == "EN_AR"
    assert len(ctx.onscreen_segments) == 1
    assert ctx.onscreen_segments[0]["dual_source_kind"] == "AR_ONLY"


@pytest.mark.asyncio
async def test_dual_source_pairs_embedded_en_with_manual_ar_and_embedded_fallback(tmp_path, monkeypatch):
    video = tmp_path / "PartialEmbedded.2026.mkv"
    video.write_bytes(b"\x00" * 160_000)
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFF")
    monkeypatch.setattr(settings, "enable_dual_source_pivot", True)
    monkeypatch.setattr(settings, "storage_dir", tmp_path)

    en_srt = "1\n00:00:01,000 --> 00:00:03,000\nHold on.\n"
    ar_srt = "1\n00:00:01,000 --> 00:00:03,000\nانتظري.\n"
    ru_srt = "1\n00:00:01,000 --> 00:00:03,000\nПодожди.\n"

    # Case 1: Embedded EN + manual local .ar.srt override
    ctx_mixed = PipelineContext(
        job_id="job_ds_emb_manual_ar",
        video_path=str(video),
        file_name=video.name,
        audio_wav_path=str(wav),
        enable_dual_source_pivot=True,
        dual_source_ar_srt=ar_srt,
        subtitle_streams=[
            SubtitleStreamInfo(index=0, codec_name="subrip", language="eng", title="English", text_based=True),
        ],
    )
    synced_files = []

    async def _fake_extract_en(vpath, stream):
        return en_srt

    def _fake_sync(ref, src, out, **kwargs):
        synced_files.append(src.name)
        out.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        return {"synced": True, "engine": "ffsubsync", "offset_seconds": 0.4, "scale_factor": None, "warning": None}

    with (
        patch("app.pipeline.stages.embedded_dual_source_stage.extract_track_as_srt", _fake_extract_en),
        patch("app.pipeline.stages.embedded_dual_source_stage.sync_srt_to_audio", _fake_sync),
    ):
        await DualSourceSyncStage().execute(ctx_mixed)

    assert synced_files == ["ar.raw.srt"]
    assert ctx_mixed.dual_source_active is True
    assert ctx_mixed.dual_source_report["source"] == "mixed"
    assert ctx_mixed.dual_source_report["en_sync"]["engine"] == "embedded"
    assert ctx_mixed.dual_source_report["ar_sync"]["engine"] == "ffsubsync"

    # Case 2: Embedded EN + embedded RU fallback (no AR present)
    ctx_fb = PipelineContext(
        job_id="job_ds_emb_ru_fb",
        video_path=str(video),
        file_name=video.name,
        audio_wav_path=str(wav),
        enable_dual_source_pivot=True,
        subtitle_streams=[
            SubtitleStreamInfo(index=0, codec_name="subrip", language="eng", title="English", text_based=True),
            SubtitleStreamInfo(index=1, codec_name="subrip", language="rus", title="Russian", text_based=True),
        ],
    )

    async def _fake_extract_en_ru(vpath, stream):
        return en_srt if stream.index == 0 else ru_srt

    with patch("app.pipeline.stages.embedded_dual_source_stage.extract_track_as_srt", _fake_extract_en_ru):
        await DualSourceSyncStage().execute(ctx_fb)

    assert ctx_fb.dual_source_active is True
    assert ctx_fb.dual_source_pair_mode == "en_gender_fallback"
    assert ctx_fb.dual_source_anchor_lang == "ru"
    assert ctx_fb.dual_source_report["source"] == "embedded"


# ---------------------------------------------------------------------------
# 6. Multi-language fallback chain, Smart ASR Fallback, and 4K OCR downscaling
# ---------------------------------------------------------------------------

def test_select_subtitle_pair_fallback_chain():
    assert select_subtitle_pair({"en": "a", "ar": "b"}) == {
        "pair_mode": "en_ar", "primary_lang": "en", "anchor_lang": "ar",
    }
    assert select_subtitle_pair({"ar": "a", "fr": "f", "ru": "r"}) == {
        "pair_mode": "ar_secondary", "primary_lang": "ar", "anchor_lang": "fr",
    }
    assert select_subtitle_pair({"ar": "a", "es": "e", "fr": "f"}) == {
        "pair_mode": "ar_secondary", "primary_lang": "ar", "anchor_lang": "es",
    }
    assert select_subtitle_pair({"en": "e", "es": "s", "ru": "r"}) == {
        "pair_mode": "en_gender_fallback", "primary_lang": "en", "anchor_lang": "ru",
    }
    assert select_subtitle_pair({"en": "e", "es": "s", "pl": "p"}) == {
        "pair_mode": "en_gender_fallback", "primary_lang": "en", "anchor_lang": "pl",
    }
    assert select_subtitle_pair({"en": "e", "es": "s", "ru": "r"}, fallback_priority=["es", "ru"]) == {
        "pair_mode": "en_gender_fallback", "primary_lang": "en", "anchor_lang": "es",
    }
    assert select_subtitle_pair({"en": "e"}) == {
        "pair_mode": "single_source", "primary_lang": "en", "anchor_lang": None,
    }
    assert select_subtitle_pair({}) == {
        "pair_mode": "none", "primary_lang": None, "anchor_lang": None,
    }


@pytest.mark.asyncio
async def test_smart_asr_fallback_triggers_on_low_coverage_or_large_gaps(tmp_path, monkeypatch):
    video = tmp_path / "ShortSubs.2026.mkv"
    video.write_bytes(b"\x00" * 160_000)
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFF")
    monkeypatch.setattr(settings, "enable_dual_source_pivot", True)
    monkeypatch.setattr(settings, "storage_dir", tmp_path)

    short_en = "1\n00:00:01,000 --> 00:00:05,000\nLine one.\n\n2\n00:00:10,000 --> 00:00:20,000\nLine two.\n"
    short_ar = "1\n00:00:01,000 --> 00:00:05,000\nسطر ١.\n\n2\n00:00:10,000 --> 00:00:20,000\nسطر ٢.\n"
    ctx_short = PipelineContext(
        job_id="job_ds_lowcov",
        video_path=str(video),
        file_name=video.name,
        audio_wav_path=str(wav),
        duration=1200.0,
        enable_dual_source_pivot=True,
        dual_source_en_srt=short_en,
        dual_source_ar_srt=short_ar,
        dual_source_smart_asr_fallback=True,
    )
    with patch(
        "app.pipeline.stages.embedded_dual_source_stage.sync_srt_to_audio",
        lambda ref, src, out, **kw: (out.write_text(src.read_text(encoding="utf-8"), encoding="utf-8"), {"synced": True, "engine": "ffsubsync", "offset_seconds": 0.0, "scale_factor": None, "warning": None})[1],
    ):
        await DualSourceSyncStage().execute(ctx_short)

    assert ctx_short.dual_source_active is False
    assert "Smart ASR Fallback" in (ctx_short.dual_source_report or {}).get("fallback_reason", "")

    gap_en = (
        "1\n00:00:05,000 --> 00:00:08,000\nStart.\n\n"
        "2\n00:05:00,000 --> 00:05:05,000\nMiddle.\n\n"
        "3\n00:16:30,000 --> 00:16:40,000\nEnd.\n"
    )
    gap_ar = (
        "1\n00:00:05,000 --> 00:00:08,000\nالبداية.\n\n"
        "2\n00:05:00,000 --> 00:05:05,000\nالوسط.\n\n"
        "3\n00:16:30,000 --> 00:16:40,000\nالنهاية.\n"
    )
    ctx_gap = PipelineContext(
        job_id="job_ds_gap",
        video_path=str(video),
        file_name=video.name,
        audio_wav_path=str(wav),
        duration=1100.0,
        enable_dual_source_pivot=True,
        dual_source_en_srt=gap_en,
        dual_source_ar_srt=gap_ar,
        dual_source_smart_asr_fallback=True,
    )
    with patch(
        "app.pipeline.stages.embedded_dual_source_stage.sync_srt_to_audio",
        lambda ref, src, out, **kw: (out.write_text(src.read_text(encoding="utf-8"), encoding="utf-8"), {"synced": True, "engine": "ffsubsync", "offset_seconds": 0.0, "scale_factor": None, "warning": None})[1],
    ):
        await DualSourceSyncStage().execute(ctx_gap)

    assert ctx_gap.dual_source_active is True
    assert ctx_gap.supplement_with_whisper is True
    assert ctx_gap.dual_source_report["gap_asr_supplement"] is True
    assert "DIARIZING" in ctx_gap.dual_source_report["skipped_stages"]
    assert "SCANNING_ONSCREEN" in ctx_gap.dual_source_report["skipped_stages"]
    assert "TRANSCRIBING" not in ctx_gap.dual_source_report["skipped_stages"]


def test_poor_pairing_ratio_degrades_to_single_source_and_generalized_prompts():
    en_cues = [TimedCue(i, float(i * 10), float(i * 10 + 2), f"Line {i}") for i in range(1, 9)]
    ar_cues = [TimedCue(1, 500.0, 502.0, "بعيد")]
    aligned, stats = align_dual_cues(en_cues, ar_cues, pair_mode="en_ar")
    q = evaluate_alignment_quality(aligned, 120.0, stats, pair_mode="en_ar", primary_synced=True)
    assert q["anchor_unreliable"] is True

    prompt_ru = build_subtitle_system_prompt(
        "English",
        "Hebrew",
        dual_source_mode=True,
        dual_source_primary_lang="English",
        dual_source_anchor_lang="Russian",
        dual_source_pair_mode="en_gender_fallback",
    )
    assert "Russian translation (`ar_reference`)" in prompt_ru

    prompt_ar_es = build_subtitle_system_prompt(
        "Arabic",
        "Hebrew",
        dual_source_mode=True,
        dual_source_primary_lang="Arabic",
        dual_source_anchor_lang="Spanish",
        dual_source_pair_mode="ar_secondary",
    )
    assert "primary Arabic text" in prompt_ar_es
    assert "Spanish reference" in prompt_ar_es

    assert frame_scale_filter(640) == "scale='min(640,iw)':-2:flags=fast_bilinear"
    assert frame_scale_filter(480) == "scale='min(480,iw)':-2:flags=fast_bilinear"


@pytest.mark.asyncio
async def test_audio_stage_defers_wav_extraction_in_dual_source_and_extracts_lazily_only_when_needed(tmp_path, monkeypatch):
    video = tmp_path / "DualEmbeddedFirst.2026.mkv"
    video.write_bytes(b"\x00" * 160_000)
    monkeypatch.setattr(settings, "enable_dual_source_pivot", True)
    monkeypatch.setattr(settings, "storage_dir", tmp_path)

    def _srt_ts(sec: float) -> str:
        ms = int(round(sec * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    en_srt = "\n\n".join(
        f"{i + 1}\n{_srt_ts(i * 40 + 10)} --> {_srt_ts(i * 40 + 12)}\nDialogue {i + 1}."
        for i in range(15)
    ) + "\n"
    ar_srt = "\n\n".join(
        f"{i + 1}\n{_srt_ts(i * 40 + 10)} --> {_srt_ts(i * 40 + 12)}\nحوار {i + 1}."
        for i in range(15)
    ) + "\n"

    # 1. Embedded EN + manual AR synced by cue_cadence: AudioExtractionStage defers WAV & DualSourceSync never extracts it
    ctx = PipelineContext(
        job_id="job_audio_ds_wav",
        video_path=str(video),
        file_name=video.name,
        duration=600.0,
        enable_dual_source_pivot=True,
        use_embedded_subtitles=True,
        dual_source_ar_srt=ar_srt,
        audio_streams=[AudioStreamInfo(index=0, codec_name="aac", channels=2, language="eng")],
        selected_audio_stream=0,
        subtitle_streams=[
            SubtitleStreamInfo(index=0, codec_name="subrip", language="eng", title="English", text_based=True),
        ],
    )

    extract_called = []

    async def _fake_extract_audio_track(video_path, output_wav_path, **kwargs):
        extract_called.append(output_wav_path)
        Path(output_wav_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_wav_path).write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    async def _fake_extract_srt(vpath, stream):
        return en_srt

    with (
        patch("app.pipeline.stages.audio_stage.extract_audio_track", _fake_extract_audio_track),
        patch("app.pipeline.stages.embedded_dual_source_stage.extract_track_as_srt", _fake_extract_srt),
        patch("app.services.dual_source_sync._ffsubsync_command", return_value=None),
        patch("app.services.dual_source_sync._alass_command", return_value=None),
    ):
        await AudioExtractionStage().execute(ctx)
        assert extract_called == []
        assert ctx.audio_wav_path is None
        assert ctx.dual_source_audio_deferred is True

        await DualSourceSyncStage().execute(ctx)
        assert extract_called == []
        assert ctx.audio_wav_path is None
        assert "EXTRACTING_AUDIO" in ctx.dual_source_report["skipped_stages"]

    # 2. Manual-only EN + AR (no embedded primary track): DualSourceSyncStage lazily extracts WAV once for audio sync
    ctx_manual = PipelineContext(
        job_id="job_audio_ds_manual_wav",
        video_path=str(video),
        file_name=video.name,
        duration=600.0,
        enable_dual_source_pivot=True,
        use_embedded_subtitles=True,
        dual_source_en_srt=en_srt,
        dual_source_ar_srt=ar_srt,
        audio_streams=[AudioStreamInfo(index=0, codec_name="aac", channels=2, language="eng")],
        selected_audio_stream=0,
        subtitle_streams=[],
    )

    with (
        patch("app.pipeline.stages.audio_stage.extract_audio_track", _fake_extract_audio_track),
        patch("app.pipeline.stages.embedded_dual_source_stage.sync_srt_to_audio", lambda ref, src, out, **kw: (out.write_text(src.read_text(encoding="utf-8"), encoding="utf-8"), {"synced": True, "engine": "ffsubsync", "offset_seconds": 0.1, "scale_factor": None, "warning": None})[1]),
    ):
        await AudioExtractionStage().execute(ctx_manual)
        assert extract_called == []
        assert ctx_manual.dual_source_audio_deferred is True

        await DualSourceSyncStage().execute(ctx_manual)
        assert len(extract_called) == 1
        assert ctx_manual.audio_wav_path == extract_called[0]
        assert ctx_manual.dual_source_audio_deferred is False


# ---------------------------------------------------------------------------
# 7. Built-in cue_cadence/audio_envelope sync, SDH cleaning, Whisper skip & OCR trigger
# ---------------------------------------------------------------------------

def test_builtin_cue_cadence_and_audio_envelope_sync_fallback(tmp_path):
    import math
    import wave
    import numpy as np
    from app.services.dual_source_sync import sync_srt_to_audio

    def _srt_ts(sec: float) -> str:
        ms = int(round(sec * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    ref_starts = [5.0, 9.2, 16.0, 21.5, 29.0, 34.4, 41.0, 48.5, 55.2, 62.0, 70.0, 76.5, 84.0, 91.2, 99.0]
    ref_blocks = []
    shifted_blocks = []
    for i, s in enumerate(ref_starts, start=1):
        ref_blocks.append(f"{i}\n{_srt_ts(s)} --> {_srt_ts(s + 2.2)}\nLine {i}")
        shifted_blocks.append(f"{i}\n{_srt_ts(s + 7.65)} --> {_srt_ts(s + 9.85)}\nWiersz {i}")

    ref_srt = tmp_path / "en.synced.srt"
    pl_raw = tmp_path / "pl.raw.srt"
    pl_out = tmp_path / "pl.synced.srt"
    ref_srt.write_text("\n\n".join(ref_blocks) + "\n", encoding="utf-8")
    pl_raw.write_text("\n\n".join(shifted_blocks) + "\n", encoding="utf-8")

    with (
        patch("app.services.dual_source_sync._ffsubsync_command", return_value=None),
        patch("app.services.dual_source_sync._alass_command", return_value=None),
    ):
        res_cadence = sync_srt_to_audio(tmp_path / "missing.wav", pl_raw, pl_out, reference_srt_path=ref_srt)

    assert res_cadence["synced"] is True
    assert res_cadence["engine"] == "cue_cadence"
    assert abs(res_cadence["offset_seconds"] + 7.65) <= 0.15
    synced_cues = parse_srt_cues(pl_out.read_text(encoding="utf-8"))
    assert abs(synced_cues[0].start - 5.0) <= 0.15

    sr = 8000
    dur_s = 110
    samples = np.zeros(sr * dur_s, dtype=np.float32)
    t_grid = np.arange(len(samples), dtype=np.float32) / sr
    for s in ref_starts:
        mask = (t_grid >= s) & (t_grid <= s + 2.2)
        samples[mask] = 12000.0 * np.sin(2.0 * math.pi * 440.0 * t_grid[mask])
    wav_path = tmp_path / "speech.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.astype(np.int16).tobytes())

    env_out = tmp_path / "pl.env.srt"
    with (
        patch("app.services.dual_source_sync._ffsubsync_command", return_value=None),
        patch("app.services.dual_source_sync._alass_command", return_value=None),
    ):
        res_env = sync_srt_to_audio(wav_path, pl_raw, env_out)

    assert res_env["synced"] is True
    assert res_env["engine"] == "audio_envelope"
    assert abs(res_env["offset_seconds"] + 7.65) <= 0.25

    vad_out = tmp_path / "pl.vad.srt"
    speech_intervals = [(s, s + 2.2) for s in ref_starts]
    with (
        patch("app.services.dual_source_sync._ffsubsync_command", return_value=None),
        patch("app.services.dual_source_sync._alass_command", return_value=None),
        patch("app.services.dual_source_sync._sync_srt_to_wav_envelope", return_value=None),
        patch("app.pipeline.speech_regions.detect_regions", return_value=speech_intervals),
    ):
        res_vad = sync_srt_to_audio(wav_path, pl_raw, vad_out)

    assert res_vad["synced"] is True
    assert res_vad["engine"] == "vad_align"
    assert abs(res_vad["offset_seconds"] + 7.65) <= 0.25
    vad_cues = parse_srt_cues(vad_out.read_text(encoding="utf-8"))
    assert abs(vad_cues[0].start - 5.0) <= 0.25


def test_parse_srt_cues_cleans_sdh_sfx_and_speaker_prefixes():
    raw_sdh = (
        "1\n00:00:05,020 --> 00:00:07,580\n(THUNDER RUMBLING)\n\n"
        "2\n00:00:17,820 --> 00:00:19,820\n-(DISHES CLATTER)\n-MAN: Bollocks!\n\n"
        "3\n00:00:34,099 --> 00:00:36,099\n(SCOFFS)\nI ain't doing that again.\n\n"
        "4\n00:01:05,420 --> 00:01:06,899\nWOMAN ON RADIO:\nExciting day today\n\n"
        "5\n00:01:20,260 --> 00:01:21,420\nBANK MANAGER: You need start-up money\n"
    )
    cleaned = parse_srt_cues(raw_sdh, clean_sdh=True, strip_speaker_labels=True)
    assert [c.text for c in cleaned] == [
        "Bollocks!",
        "I ain't doing that again.",
        "Exciting day today",
        "You need start-up money",
    ]


@pytest.mark.asyncio
async def test_dual_source_clears_stale_supplement_flag_and_runs_ocr_when_no_ar_only(tmp_path, monkeypatch):
    video = tmp_path / "Lazarus.S01E01.mkv"
    video.write_bytes(b"\x00" * 160_000)
    monkeypatch.setattr(settings, "enable_dual_source_pivot", True)
    monkeypatch.setattr(settings, "storage_dir", tmp_path)

    en_srt = "1\n00:00:02,000 --> 00:00:04,500\nBig day today.\n"
    pl_srt = "1\n00:00:02,000 --> 00:00:04,500\nDzisiaj wielki dzień.\n"

    job_id = "job_ds_stale_supp_ocr"
    with Session(engine) as session:
        session.add(
            Job(
                id=job_id,
                video_path=str(video),
                file_name=video.name,
                status=JobStatus.IDLE,
                enable_dual_source_pivot=True,
                supplement_with_whisper=True,
                detect_onscreen_text=True,
                enable_translation=False,
                dual_source_en_srt=en_srt,
                dual_source_ar_srt=None,
            )
        )
        session.commit()

    called = []

    async def _ok_probe(self, ctx, on_progress=None):
        ctx.duration = 10.0
        ctx.subtitle_streams = [
            SubtitleStreamInfo(index=0, codec_name="subrip", language="pol", title="Polish", text_based=True),
        ]

    async def _ok_audio(self, ctx, on_progress=None):
        wav = tmp_path / "extracted.wav"
        wav.write_bytes(b"RIFF")
        ctx.audio_wav_path = str(wav)

    async def _fail_if_called(name):
        raise AssertionError(f"{name} should have been skipped when gap_supplement=False!")

    async def _ok_ocr(self, ctx, on_progress=None):
        called.append("OCR")
        ctx.onscreen_segments.append(
            {
                "start_time": 1.0,
                "end_time": 3.0,
                "original_text": "[Three months later]",
                "segment_type": "ON_SCREEN",
                "confidence": 1.0,
            }
        )

    async def _fake_extract_pl(vpath, stream):
        return pl_srt

    with (
        patch("app.pipeline.stages.probe_stage.ProbeStage.execute", _ok_probe),
        patch("app.pipeline.stages.audio_stage.AudioExtractionStage.execute", _ok_audio),
        patch("app.pipeline.stages.embedded_dual_source_stage.extract_track_as_srt", _fake_extract_pl),
        patch("app.pipeline.stages.vocal_isolation_stage.VocalIsolationStage.execute", lambda self, ctx, on_progress=None: _fail_if_called("VOCAL_ISOLATION")),
        patch("app.pipeline.stages.transcribe_stage.TranscribeStage.execute", lambda self, ctx, on_progress=None: _fail_if_called("TRANSCRIBING")),
        patch("app.pipeline.stages.ocr_stage.OnScreenTextStage.execute", _ok_ocr),
    ):
        orch = PipelineOrchestrator(job_id)
        await orch.run()

    assert called == ["OCR"]
    assert orch._ctx is not None
    assert orch._ctx.supplement_with_whisper is False
    assert "SCANNING_ONSCREEN" not in orch._ctx.dual_source_report["skipped_stages"]


@pytest.mark.asyncio
async def test_embedded_en_ar_with_normal_movie_silence_skips_audio_extraction_and_whisper(tmp_path, monkeypatch):
    video = tmp_path / "The.Fix.2026.2160p.WEB-DL.mp4"
    video.write_bytes(b"\x00" * 160_000)
    monkeypatch.setattr(settings, "enable_dual_source_pivot", True)
    monkeypatch.setattr(settings, "storage_dir", tmp_path)

    def _ts(sec: float) -> str:
        ms = int(round(sec * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    en_blocks = []
    ar_blocks = []
    times = [float(i * 120 + 10) for i in range(60)]
    times[30] = times[29] + 145.0
    for idx in range(31, 60):
        times[idx] = times[idx - 1] + 120.0

    for i, st in enumerate(times, start=1):
        en_blocks.append(f"{i}\n{_ts(st)} --> {_ts(st + 2.5)}\nDialogue line {i}.")
        ar_blocks.append(f"{i}\n{_ts(st)} --> {_ts(st + 2.5)}\nسطر الحوار {i}.")
    en_srt = "\n\n".join(en_blocks) + "\n"
    ar_srt = "\n\n".join(ar_blocks) + "\n"

    ctx = PipelineContext(
        job_id="job_the_fix_emb",
        video_path=str(video),
        file_name=video.name,
        duration=8517.4,
        enable_dual_source_pivot=True,
        use_embedded_subtitles=True,
        audio_streams=[AudioStreamInfo(index=0, codec_name="eac3", channels=6, language="eng")],
        selected_audio_stream=0,
        subtitle_streams=[
            SubtitleStreamInfo(index=0, codec_name="mov_text", language="eng", title="English", text_based=True),
            SubtitleStreamInfo(index=5, codec_name="mov_text", language="ara", title="Arabic", text_based=True),
        ],
    )

    def _forbid_audio_extract(*args, **kwargs):
        raise AssertionError("extract_audio_track must be skipped when both EN and AR are embedded!")

    async def _fake_extract_srt(vpath, stream):
        return en_srt if stream.index == 0 else ar_srt

    with (
        patch("app.pipeline.stages.audio_stage.extract_audio_track", _forbid_audio_extract),
        patch("app.pipeline.stages.embedded_dual_source_stage.extract_track_as_srt", _fake_extract_srt),
    ):
        await AudioExtractionStage().execute(ctx)
        assert ctx.audio_wav_path is None
        await DualSourceSyncStage().execute(ctx)

    assert ctx.dual_source_active is True
    assert ctx.supplement_with_whisper is False
    assert ctx.dual_source_report["gap_asr_supplement"] is False
    assert "VOCAL_ISOLATION" in ctx.dual_source_report["skipped_stages"]
    assert "TRANSCRIBING" in ctx.dual_source_report["skipped_stages"]


# ---------------------------------------------------------------------------
# 8. Complementary Slavic secondary gender anchor (AR + RU/PL)
# ---------------------------------------------------------------------------

def test_attach_secondary_anchor_targets_first_person_and_en_only_and_rejects_misaligned():
    aligned = [
        AlignedCue(1, 1.0, 3.0, "I told him everything.", "أخبرته بكل شيء", "EN_AR", "DIALOGUE"),
        AlignedCue(2, 5.0, 7.0, "You are late again.", "أنتِ متأخرة مجدداً", "EN_AR", "DIALOGUE"),
        AlignedCue(3, 9.0, 11.0, "We need to leave now.", None, "EN_ONLY", "DIALOGUE"),
        AlignedCue(4, 13.0, 15.0, "TEXAS, USA", "تكساس، أمريكا", "AR_ONLY", "ON_SCREEN"),
    ]
    ru_cues = [
        TimedCue(1, 1.0, 3.0, "Я сказала ему всё."),
        TimedCue(2, 5.0, 7.0, "Ты снова опоздала."),
        TimedCue(3, 9.0, 11.0, "Нам пора уходить."),
    ]
    stats = attach_secondary_anchor(aligned, ru_cues, window_sec=1.5)
    assert stats["accepted"] is True
    assert stats["paired_count"] == 3
    assert stats["attached_count"] == 2
    assert aligned[0].secondary_reference_text == "Я сказала ему всё."
    assert aligned[1].secondary_reference_text is None
    assert aligned[2].secondary_reference_text == "Нам пора уходить."
    assert aligned[3].secondary_reference_text is None

    many_aligned = [
        AlignedCue(i, float(i * 5), float(i * 5 + 2), "I left early.", "غادرت", "EN_AR", "DIALOGUE")
        for i in range(1, 7)
    ]
    bad_ru = [TimedCue(1, 500.0, 502.0, "Я ушла рано.")]
    bad_stats = attach_secondary_anchor(many_aligned, bad_ru, window_sec=1.5)
    assert bad_stats["accepted"] is False
    assert bad_stats["attached_count"] == 0
    assert all(c.secondary_reference_text is None for c in many_aligned)


@pytest.mark.asyncio
async def test_dual_source_stage_attaches_embedded_ru_secondary_and_skips_when_absent(tmp_path, monkeypatch):
    video = tmp_path / "DualWithRu.2026.mkv"
    video.write_bytes(b"\x00" * 160_000)
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFF")

    en_srt = "1\n00:00:01,000 --> 00:00:03,000\nI told him the truth.\n\n2\n00:00:04,000 --> 00:00:06,000\nYou know it.\n"
    ar_srt = "1\n00:00:01,000 --> 00:00:03,000\nأخبرته بالحقيقة\n\n2\n00:00:04,000 --> 00:00:06,000\nأنتِ تعرفين ذلك\n"
    ru_srt = "1\n00:00:01,000 --> 00:00:03,000\nЯ сказала ему правду.\n\n2\n00:00:04,000 --> 00:00:06,000\nТы знаешь это.\n"

    # Case A: Embedded EN + AR + RU -> attaches embedded RU secondary anchor
    ctx = PipelineContext(
        job_id="job_sec_emb_ru",
        video_path=str(video),
        file_name=video.name,
        audio_wav_path=str(wav),
        duration=20.0,
        enable_dual_source_pivot=True,
        use_embedded_subtitles=True,
        target_language="Hebrew",
        subtitle_streams=[
            SubtitleStreamInfo(index=0, codec_name="subrip", language="eng", title="English", text_based=True),
            SubtitleStreamInfo(index=1, codec_name="subrip", language="ara", title="Arabic", text_based=True),
            SubtitleStreamInfo(index=2, codec_name="subrip", language="rus", title="Russian", text_based=True),
        ],
    )

    async def _fake_extract_all(vpath, stream):
        return {0: en_srt, 1: ar_srt, 2: ru_srt}[stream.index]

    with patch("app.pipeline.stages.embedded_dual_source_stage.extract_track_as_srt", _fake_extract_all):
        await DualSourceSyncStage().execute(ctx)

    assert ctx.dual_source_secondary_anchor_lang == "ru"
    assert ctx.dual_source_report["secondary_anchor_lang"] == "ru"
    assert ctx.dual_source_report["secondary_alignment"]["attached_count"] == 1
    assert ctx.embedded_dialogue_segments[0]["secondary_reference_text"] == "Я сказала ему правду."
    assert "secondary_reference_text" not in ctx.embedded_dialogue_segments[1]

    # Case B: Embedded EN + AR only -> secondary anchor remains None
    ctx_emb = PipelineContext(
        job_id="job_sec_emb",
        video_path=str(video),
        file_name=video.name,
        audio_wav_path=str(wav),
        duration=20.0,
        enable_dual_source_pivot=True,
        use_embedded_subtitles=True,
        target_language="Hebrew",
        subtitle_streams=[
            SubtitleStreamInfo(index=0, codec_name="subrip", language="eng", title="English", text_based=True),
            SubtitleStreamInfo(index=1, codec_name="subrip", language="ara", title="Arabic", text_based=True),
        ],
    )

    async def _fake_extract_both(vpath, stream):
        return en_srt if stream.index == 0 else ar_srt

    with patch("app.pipeline.stages.embedded_dual_source_stage.extract_track_as_srt", _fake_extract_both):
        await DualSourceSyncStage().execute(ctx_emb)

    assert ctx_emb.dual_source_active is True
    assert ctx_emb.dual_source_secondary_anchor_lang is None


@pytest.mark.asyncio
async def test_secondary_reference_serialized_in_prompt_and_batch_payload():
    prompt = build_subtitle_system_prompt(
        "English",
        "Hebrew",
        static_glossary=True,
        dual_source_mode=True,
        dual_source_secondary_anchor_lang="Russian",
    )
    assert "secondary_reference" in prompt
    assert "Russian" in prompt

    seen_payloads = []

    class _FakeModels:
        def generate_content(self, model, contents, config):
            payload = json.loads(contents)
            seen_payloads.append(payload)
            return types.SimpleNamespace(
                text=json.dumps({
                    "translations": [
                        {"id": item["id"], "text": "סיפרתי לו את האמת.", "addressee_form": ""}
                        for item in payload["target_batch"]
                    ]
                })
            )

    translator = GeminiTranslator(
        api_key="fake-key",
        batch_size=10,
        dual_source_mode=True,
        dual_source_secondary_anchor_lang="Russian",
        prune_glossary=False,
    )
    translator.client = types.SimpleNamespace(models=_FakeModels())

    segs = [
        TranslatableSegment(
            index=1,
            start_time=1.0,
            end_time=3.0,
            original_text="I told him the truth.",
            reference_text="أخبرته بالحقيقة",
            dual_source_kind="EN_AR",
            secondary_reference_text="Я сказала ему правду.",
            segment_type="DIALOGUE",
        ),
    ]
    out = await translator.translate_segments(segs, "English", "Hebrew")
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["target_batch"][0]["secondary_reference"] == "Я сказала ему правду."
    assert out[0].translated_text == "סיפרתי לו את האמת."
