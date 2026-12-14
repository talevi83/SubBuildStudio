"""Unit and stage integration tests for embedded SDH speaker extraction and glossary mapping."""
import pytest

from app.models.schemas import AudioStreamInfo, SubtitleStreamInfo
from app.pipeline.context import PipelineContext, RawSegment
from app.pipeline.diarization import assess_diarization
from app.pipeline.sdh_speakers import (
    SdhSpeakerTurn,
    build_sdh_speaker_registry,
    enrich_acoustic_speakers_with_sdh,
    extract_sdh_speaker_turns_from_block,
    extract_sdh_speakers_from_segments,
    infer_gender_from_sdh_name,
    is_glossary_worthy_speaker,
    map_sdh_speakers_to_segments,
    merge_sdh_speakers_into_glossary,
    normalize_sdh_speaker_name,
    parse_sdh_srt_speakers,
    pick_sdh_track,
)
from app.pipeline.stages.audio_stage import AudioExtractionStage
from app.pipeline.stages.refine_stage import RefineStage
from app.pipeline.stages.translate_stage import TranslateStage
from app.providers.translation.base import BaseTranslator


def test_pick_sdh_track_prefers_hearing_impaired_and_matching_language():
    audio = [AudioStreamInfo(index=0, codec_name="aac", language="eng", title="English")]
    streams = [
        SubtitleStreamInfo(index=0, codec_name="subrip", language="spa", title="Spanish (SDH)", text_based=True),
        SubtitleStreamInfo(index=1, codec_name="subrip", language="eng", title="English", text_based=True),
        SubtitleStreamInfo(index=2, codec_name="subrip", language="eng", title="English SDH", hearing_impaired=True, text_based=True),
        SubtitleStreamInfo(index=3, codec_name="hdmv_pgs_subtitle", language="eng", title="English SDH", hearing_impaired=True, is_pgs=True),
    ]
    picked = pick_sdh_track(streams, source_language="auto", audio_streams=audio, selected_audio_stream=0)
    assert picked is not None
    assert picked.index == 2
    assert picked.looks_sdh is True


def test_normalize_and_filter_sdh_speaker_names():
    assert normalize_sdh_speaker_name("JOHN") == "John"
    assert normalize_sdh_speaker_name("DR. SMITH (O.S.)") == "Dr. Smith"
    assert normalize_sdh_speaker_name("MARY O'CONNOR, whispering") == "Mary O'Connor"
    assert normalize_sdh_speaker_name("SARAH MCDONALD (ON RADIO)") == "Sarah McDonald"
    assert normalize_sdh_speaker_name("Man 1") == "Man 1"

    # Reject non-speech sound effects, metadata headings, and acronyms
    assert normalize_sdh_speaker_name("DOOR SLAMS") is None
    assert normalize_sdh_speaker_name("DRAMATIC MUSIC") is None
    assert normalize_sdh_speaker_name("SIGHS") is None
    assert normalize_sdh_speaker_name("NOTE") is None
    assert normalize_sdh_speaker_name("FBI") is None
    assert normalize_sdh_speaker_name("Door closing") is None

    assert infer_gender_from_sdh_name("Mr. Darcy") == "male"
    assert infer_gender_from_sdh_name("Mrs. Hudson") == "female"
    assert infer_gender_from_sdh_name("Old Woman 1") == "female"
    assert infer_gender_from_sdh_name("Alex") == "unknown"

    assert is_glossary_worthy_speaker("John") is True
    assert is_glossary_worthy_speaker("Dr. Smith") is True
    assert is_glossary_worthy_speaker("Guard #2") is False
    assert is_glossary_worthy_speaker("Voice") is False
    assert is_glossary_worthy_speaker("Man 1") is False


def test_extract_and_parse_multi_turn_sdh_srt():
    # Rejects prose colons and pure sound cues, splits multi-speaker lines proportionally
    prose_turns = extract_sdh_speaker_turns_from_block("Here is the truth: we failed.", 1.0, 4.0)
    assert prose_turns == []

    multi = extract_sdh_speaker_turns_from_block(
        "- [MAX (O.S.)] Wait for me!\n- [CHLOE] Why are you whispering?",
        10.0,
        14.0,
    )
    assert len(multi) == 2
    assert multi[0].speaker_name == "Max"
    assert multi[0].clean_text == "Wait for me!"
    assert multi[1].speaker_name == "Chloe"
    assert multi[1].clean_text == "Why are you whispering?"
    assert multi[0].end_time < multi[1].start_time

    srt = (
        "1\n00:00:01,000 --> 00:00:03,000\n♪ THEME MUSIC ♪\n\n"
        "2\n00:00:04,000 --> 00:00:06,500\nJOHN (V.O.): Welcome back.\n\n"
        "3\n00:00:07,000 --> 00:00:09,500\nMRS. HUDSON: Tea is ready, dear.\n\n"
        "4\n00:00:10,000 --> 00:00:12,000\n[SIGHS] DR. WATSON: Thank you.\n"
    )
    parsed = parse_sdh_srt_speakers(srt)
    assert len(parsed) == 3
    assert [t.speaker_name for t in parsed] == ["John", "Mrs. Hudson", "Dr. Watson"]


def test_map_sdh_speakers_and_continuation_skips_onscreen():
    turns = [
        SdhSpeakerTurn(1.0, 3.0, "John", "JOHN", "Are you coming tonight?"),
        SdhSpeakerTurn(3.2, 5.2, "Sarah", "SARAH", "Yes, right after work."),
        SdhSpeakerTurn(8.0, 10.0, "Sarah", "SARAH", "Wait by the north gate"),
    ]
    speakers, timeline = build_sdh_speaker_registry(turns)
    assert speakers["SPEAKER_00"]["character_name"] == "Sarah"
    assert speakers["SPEAKER_01"]["character_name"] == "John"

    segments = [
        {"index": 1, "start_time": 0.5, "end_time": 2.0, "original_text": "[ACT ONE]", "segment_type": "ON_SCREEN"},
        {"index": 2, "start_time": 1.0, "end_time": 3.0, "original_text": "Are you coming tonight?", "segment_type": "DIALOGUE"},
        {"index": 3, "start_time": 3.2, "end_time": 5.2, "original_text": "Yes, right after work.", "segment_type": "DIALOGUE"},
        {"index": 4, "start_time": 8.0, "end_time": 10.0, "original_text": "Wait by the north gate", "segment_type": "DIALOGUE"},
        # Adjacent continuation without terminal punctuation on cue #4 -> inherits Sarah
        {"index": 5, "start_time": 10.3, "end_time": 12.0, "original_text": "and bring your badge.", "segment_type": "DIALOGUE"},
    ]
    mapped = map_sdh_speakers_to_segments(segments, timeline)
    assert mapped == 4
    assert segments[0].get("speaker") is None
    assert segments[1]["speaker"] == "SPEAKER_01"
    assert segments[2]["speaker"] == "SPEAKER_00"
    assert segments[3]["speaker"] == "SPEAKER_00"
    assert segments[4]["speaker"] == "SPEAKER_00"

    assert assess_diarization(speakers, timeline)["reliable"] is True


def test_enrich_acoustic_speakers_and_inline_pgs_segments():
    acoustic = {
        "SPEAKER_00": {"label": "Speaker 1", "gender": "unknown", "color": "#38BDF8"},
        "SPEAKER_01": {"label": "Speaker 2", "gender": "male", "gender_source": "voice", "color": "#F472B6"},
    }
    segs = [
        {"index": 1, "start_time": 1.0, "end_time": 3.0, "original_text": "Hello Sarah.", "speaker": "SPEAKER_00"},
        {"index": 2, "start_time": 4.0, "end_time": 6.0, "original_text": "Where is it?", "speaker": "SPEAKER_00"},
        {"index": 3, "start_time": 7.0, "end_time": 9.0, "original_text": "Inside the vault.", "speaker": "SPEAKER_01"},
        {"index": 4, "start_time": 10.0, "end_time": 12.0, "original_text": "Hurry up!", "speaker": None},
    ]
    sdh_turns = [
        SdhSpeakerTurn(1.0, 3.0, "Alex", "ALEX", "Hello Sarah."),
        SdhSpeakerTurn(4.0, 6.0, "Alex", "ALEX", "Where is it?"),
        SdhSpeakerTurn(7.0, 9.0, "Mrs. Vance", "MRS. VANCE", "Inside the vault."),
        SdhSpeakerTurn(10.0, 12.0, "Alex", "ALEX", "Hurry up!"),
    ]
    bound = enrich_acoustic_speakers_with_sdh(segs, acoustic, sdh_turns)
    assert bound == 2
    assert acoustic["SPEAKER_00"]["character_name"] == "Alex"
    assert acoustic["SPEAKER_00"]["source"] == "sdh+acoustic"
    # SDH unambiguous female title overrides uncertain male voice pitch estimate
    assert acoustic["SPEAKER_01"]["character_name"] == "Mrs. Vance"
    assert acoustic["SPEAKER_01"]["gender"] == "female"
    assert segs[3]["speaker"] == "SPEAKER_00"

    # Inline PGS OCR cues with SDH speaker labels
    pgs_segs = [
        {"index": 1, "start_time": 1.0, "end_time": 2.5, "original_text": "DAVID: Did you hear that?", "segment_type": "DIALOGUE"},
        {"index": 2, "start_time": 3.0, "end_time": 4.5, "original_text": "[LEAH] Only the wind.", "segment_type": "DIALOGUE"},
        {"index": 3, "start_time": 5.0, "end_time": 6.5, "original_text": "DAVID: Check the radar.", "segment_type": "DIALOGUE"},
    ]
    sp_map, _tl = extract_sdh_speakers_from_segments(pgs_segs, strip_labels=True)
    assert len(sp_map) == 2
    assert pgs_segs[0]["original_text"] == "Did you hear that?"
    assert pgs_segs[1]["original_text"] == "Only the wind."
    assert pgs_segs[0]["speaker"] == pgs_segs[2]["speaker"]
    assert pgs_segs[0]["speaker"] != pgs_segs[1]["speaker"]

    merged_gl = merge_sdh_speakers_into_glossary(None, sp_map)
    assert merged_gl is not None
    assert {c["name"] for c in merged_gl["characters"]} == {"David", "Leah"}


@pytest.mark.asyncio
async def test_audio_refine_translate_pipeline_sdh_glossary_and_context(monkeypatch, tmp_path):
    import app.pipeline.embedded_tracks as tracks_mod
    import app.pipeline.stages.audio_stage as audio_mod

    # Clean English dialogue track (preferred for subtitles) + separate English SDH track with speaker names
    clean_stream = SubtitleStreamInfo(
        index=0, codec_name="subrip", language="eng", title="English", text_based=True
    )
    sdh_stream = SubtitleStreamInfo(
        index=1,
        codec_name="subrip",
        language="eng",
        title="English (SDH)",
        hearing_impaired=True,
        text_based=True,
    )

    async def fake_extract_dialogue_track(video_path, stream, duration=0.0):
        return (
            [
                {"index": 1, "start_time": 1.0, "end_time": 3.0, "original_text": "Sarah, wait for me.", "segment_type": "DIALOGUE"},
                {"index": 2, "start_time": 3.2, "end_time": 5.2, "original_text": "You are late again.", "segment_type": "DIALOGUE"},
                {"index": 3, "start_time": 5.5, "end_time": 7.5, "original_text": "Sorry, traffic was awful.", "segment_type": "DIALOGUE"},
            ],
            [],
        )

    async def fake_extract_sdh_speaker_turns(video_path, stream):
        assert stream.index == 1
        return [
            SdhSpeakerTurn(1.0, 3.0, "John", "JOHN", "Sarah, wait for me."),
            SdhSpeakerTurn(3.2, 5.2, "Sarah", "SARAH", "You are late again."),
            SdhSpeakerTurn(5.5, 7.5, "John", "JOHN", "Sorry, traffic was awful."),
        ]

    monkeypatch.setattr(tracks_mod, "extract_dialogue_track", fake_extract_dialogue_track)
    monkeypatch.setattr(tracks_mod, "extract_sdh_speaker_turns", fake_extract_sdh_speaker_turns)
    monkeypatch.setattr(audio_mod, "extract_audio_track", lambda **_kw: None)

    ctx = PipelineContext(
        job_id="sdh_job",
        video_path=str(tmp_path / "movie.mkv"),
        file_name="movie.mkv",
        duration=15.0,
        subtitle_streams=[clean_stream, sdh_stream],
        use_embedded_subtitles=True,
        enable_diarization=False,
        enable_translation=True,
        target_language="Hebrew",
    )

    await AudioExtractionStage().execute(ctx)
    assert len(ctx.sdh_speaker_turns) == 3

    await RefineStage().execute(ctx)
    assert ctx.speakers
    # Untranslated SDH seed glossary should be populated after RefineStage
    assert ctx.glossary is not None
    assert {c["name"] for c in ctx.glossary["characters"]} == {"John", "Sarah"}
    assert ctx.refined_segments[0]["speaker"] != ctx.refined_segments[1]["speaker"]

    captured: dict = {}

    class CapturingTranslator(BaseTranslator):
        async def build_glossary(self, segments, source_lang, target_lang, context_notes="", known_glossary=None):
            captured["glossary_segments"] = [(s.index, s.speaker, s.speaker_info) for s in segments]
            return {
                "summary": "Two friends meet.",
                "characters": [
                    {"name": "John", "target_name": "ג'ון", "gender": "male", "notes": "Friend", "speaker_id": ""},
                    # Intentionally omit Sarah to verify merge_sdh_speakers_into_glossary keeps all SDH cast!
                ],
                "terms": [],
                "register_notes": "Casual",
            }

        async def translate_segments(
            self,
            segments,
            source_lang,
            target_lang,
            context_notes="",
            apply_rtl=True,
            on_batch_complete=None,
            glossary=None,
            context_segments=None,
            batch_instruction=None,
        ):
            captured["translated_inputs"] = [
                (s.index, s.speaker, s.speaker_info, s.addressee_info) for s in segments
            ]
            for s in segments:
                s.translated_text = f"תרגום #{s.index}"
            if on_batch_complete:
                await on_batch_complete(segments, 100.0)
            return segments

    await TranslateStage(translator=CapturingTranslator()).execute(ctx)

    # 1. Glossary pass ran (not skipped by untranslated seed) and received named speaker_info
    assert len(captured["glossary_segments"]) == 3
    assert any("John" in (info or "") for _, _, info in captured["glossary_segments"])
    # 2. Both AI-translated character + minor omitted SDH character appear in final glossary
    by_name = {c["name"]: c for c in ctx.glossary["characters"]}
    assert by_name["John"]["target_name"] == "ג'ון"
    assert by_name["John"]["speaker_id"] in ctx.speakers
    assert "Sarah" in by_name
    # 3. Speaker profile received Hebrew label + gender from glossary sync, and translator received speaker + addressee context
    john_sid = by_name["John"]["speaker_id"]
    assert ctx.speakers[john_sid]["label"] == "ג'ון"
    assert ctx.speakers[john_sid]["gender"] == "male"
    assert any(
        "Sarah" in (sp or "") and ("ג'ון" in (addr or "") or "John" in (addr or ""))
        for _, _, sp, addr in captured["translated_inputs"]
    )


def test_map_sdh_speakers_blocks_complete_sentence_dual_cue_vocative_and_runaway_carry():
    turns = [
        SdhSpeakerTurn(10.0, 12.0, "Site Foreman", "SITE FOREMAN", "Corporate was adamant."),
        SdhSpeakerTurn(40.0, 42.0, "Grandfather", "GRANDFATHER", "The movies nowadays, that's the trouble."),
        SdhSpeakerTurn(60.0, 62.0, "Darcy", "DARCY", "This ore you've got us digging for"),
    ]
    speakers, timeline = build_sdh_speaker_registry(turns)

    # 1. Site Foreman ends with '.' / '."' / '...' / '--' -> must NOT bleed onto Darcy ("I'm shutting us down.")
    # 2. Grandfather complete sentence -> must NOT bleed onto Grandson reply
    # 3. Dual-speaker '- ...' cue -> must never receive a single speaker or carry forward
    # 4. Mid-sentence unpunctuated split DOES carry forward up to max_continuation_hops=2, then stops
    # 5. Direct vocative of previous speaker ("Darcy, I think...") blocks carry-forward
    segments = [
        # Site Foreman + Darcy scene
        {"index": 1, "start_time": 10.0, "end_time": 12.0, "original_text": "Corporate was adamant.", "segment_type": "DIALOGUE"},
        {"index": 2, "start_time": 12.2, "end_time": 13.5, "original_text": "No stopping operations.", "segment_type": "DIALOGUE"},
        {"index": 3, "start_time": 14.0, "end_time": 16.0, "original_text": "We are geologists first.", "segment_type": "DIALOGUE"},
        {"index": 4, "start_time": 16.2, "end_time": 18.0, "original_text": "we are shutting down.\nI'm shutting us down.", "segment_type": "DIALOGUE"},
        # Quoted sentence ending with '."' / '...' / '--'
        {"index": 5, "start_time": 40.0, "end_time": 42.0, "original_text": 'The movies nowadays, that\'s the trouble."', "segment_type": "DIALOGUE"},
        {"index": 6, "start_time": 42.3, "end_time": 44.0, "original_text": "Sequels and remakes, bunch of crap.", "segment_type": "DIALOGUE"},
        # Dual-speaker cue overlapping a turn boundary must NOT get a single speaker
        {"index": 7, "start_time": 60.0, "end_time": 61.8, "original_text": "- Vaguely.\n- We were wrong.", "segment_type": "DIALOGUE"},
        # Mid-sentence continuation chain (no terminal punctuation, <= 2 hops allowed) + vocative break
        {"index": 8, "start_time": 60.0, "end_time": 62.0, "original_text": "This ore you've got us digging for", "segment_type": "DIALOGUE"},
        {"index": 9, "start_time": 62.1, "end_time": 63.5, "original_text": "is a lot more dangerous", "segment_type": "DIALOGUE"},
        {"index": 10, "start_time": 63.6, "end_time": 65.0, "original_text": "than you think", "segment_type": "DIALOGUE"},
        {"index": 11, "start_time": 65.1, "end_time": 66.5, "original_text": "even now", "segment_type": "DIALOGUE"},  # hop 3 blocked!
        # Vocative case even within hop limit
        {"index": 12, "start_time": 80.0, "end_time": 81.5, "original_text": "This ore you've got us digging for", "segment_type": "DIALOGUE"},
        {"index": 13, "start_time": 81.6, "end_time": 83.5, "original_text": "Darcy, I think you've been out too long.", "segment_type": "DIALOGUE"},
    ]
    # Add turn matching #12 cleanly so hop starts at #12 as Darcy
    turns.append(SdhSpeakerTurn(80.0, 81.5, "Darcy", "DARCY", "This ore you've got us digging for"))
    speakers, timeline = build_sdh_speaker_registry(turns)

    map_sdh_speakers_to_segments(segments, timeline, max_continuation_hops=2)
    by_idx = {s["index"]: s.get("speaker") for s in segments}
    foreman_sid = next(sid for sid, p in speakers.items() if p["character_name"] == "Site Foreman")
    darcy_sid = next(sid for sid, p in speakers.items() if p["character_name"] == "Darcy")
    grandpa_sid = next(sid for sid, p in speakers.items() if p["character_name"] == "Grandfather")

    assert by_idx[1] == foreman_sid
    assert by_idx[2] is None  # '.' blocked carry-forward
    assert by_idx[3] is None
    assert by_idx[4] is None

    assert by_idx[5] == grandpa_sid
    assert by_idx[6] is None  # '."' blocked carry-forward

    assert by_idx[7] is None  # dual-speaker cue skipped

    assert by_idx[8] == darcy_sid
    assert by_idx[9] == darcy_sid   # hop 1 (mid-sentence)
    assert by_idx[10] == darcy_sid  # hop 2 (mid-sentence)
    assert by_idx[11] is None       # hop 3 > max_continuation_hops=2

    assert by_idx[12] == darcy_sid
    assert by_idx[13] is None       # vocative 'Darcy,' blocked carry-forward

