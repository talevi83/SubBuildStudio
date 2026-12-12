"""Unit and regression tests for translation quality (dual-speaker, glossary, idioms, plural addressee)
and OCR overlay filtering (end credits, 1-word noise, and abnormal durations)."""
import json
import types

import pytest

import app.providers.translation.gemini_provider as gp
from app.pipeline.addressee import resolve_addressees
from app.pipeline.onscreen_merge import FrameDetection, merge_frame_detections
from app.pipeline.timeline_merge import merge_timeline
from app.providers.translation.base import TranslatableSegment
from app.providers.translation.postprocess import (
    enforce_cross_chunk_consistency,
    normalize_glossary_terms,
    repair_dual_speaker_translation,
    strip_echoed_speaker_label,
)
from app.utils.rtl_fixer import PDF, RLE, RLM
from app.utils.speaker_split import split_dual_speaker_segment


async def _no_sleep(_):
    return None


# ---------------------------------------------------------------------------
# 1. Dual-speaker dialogue preservation & RTL BiDi formatting
# ---------------------------------------------------------------------------

def test_prompt_requires_dual_speaker_lines_and_idiom_guardrails():
    prompt = gp.build_subtitle_system_prompt("English", "Hebrew")
    assert "MANDATORY Dual-Speaker Preservation" in prompt
    assert "- Vaguely.\\n- We were wrong." in prompt
    assert "Come on!" in prompt and "קדימה!" in prompt
    assert "grease monkeys" in prompt and "מכונאים" in prompt
    assert "Optimus, Autobots, you alive?" in prompt and "אתם חיים?" in prompt


def test_repair_dual_speaker_translation_variants():
    src = "- Vaguely.\n- We were wrong."

    # Collapsed single line with two sentences -> split proportionally with '- '
    repaired, heuristic = repair_dual_speaker_translation(src, "במעורפל. טעינו.")
    assert heuristic is True
    assert repaired == "- במעורפל.\n- טעינו."

    # Two lines missing dashes -> restore '- ' on both lines without flagging heuristic retry
    repaired2, heuristic2 = repair_dual_speaker_translation(src, "במעורפל.\nטעינו.")
    assert heuristic2 is False
    assert repaired2 == "- במעורפל.\n- טעינו."

    # Inline turn dash -> split onto two '- ' lines
    repaired3, heuristic3 = repair_dual_speaker_translation(src, "במעורפל. - טעינו.")
    assert heuristic3 is False
    assert repaired3 == "- במעורפל.\n- טעינו."

    # Non-dual source cue is left untouched
    single_out, single_h = repair_dual_speaker_translation("Single line.", "שורה אחת.")
    assert single_h is False
    assert single_out == "שורה אחת."


@pytest.mark.asyncio
async def test_translator_retries_and_preserves_dual_speaker_with_rtl(monkeypatch):
    monkeypatch.setattr(gp.asyncio, "sleep", _no_sleep)
    seen_instructions = []

    class _FakeModels:
        def generate_content(self, model, contents, config):
            payload = json.loads(contents)
            seen_instructions.append(payload.get("batch_instruction", ""))
            # Always collapse the dual-speaker cue to exercise both retry and deterministic fallback
            return types.SimpleNamespace(
                text=json.dumps({
                    "translations": [
                        {"id": item["id"], "text": "במעורפל. טעינו."}
                        for item in payload["target_batch"]
                    ]
                })
            )

    tr = gp.GeminiTranslator(api_key="test-key", batch_size=5, max_retries=2)
    tr.client = types.SimpleNamespace(models=_FakeModels())

    segs = [
        TranslatableSegment(
            index=1,
            start_time=10.0,
            end_time=11.4,
            original_text="- Vaguely.\n- We were wrong.",
        )
    ]
    await tr.translate_segments(segs, "English", "Hebrew", apply_rtl=True)

    assert len(seen_instructions) == 2
    assert "DUAL-SPEAKER FORMAT CHECK" in seen_instructions[1]
    assert segs[0].translation_failed is False
    assert segs[0].translated_text == (
        f"{RLE}{RLM}- במעורפל.{RLM}{PDF}\n{RLE}{RLM}- טעינו.{RLM}{PDF}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic", "ollama"])
async def test_non_google_providers_share_dual_speaker_and_glossary_postprocess(monkeypatch, provider):
    import app.core.provider_keys as pk
    import app.providers.llm as llm_mod

    monkeypatch.setattr(gp.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(
        pk,
        "resolve_secret_key",
        lambda prov, key_id=None: types.SimpleNamespace(id="k1", api_key="secret", base_url=None),
    )

    async def _fake_call_text_json(spec, **kwargs):
        payload = json.loads(kwargs["prompt"])
        out = []
        for item in payload["target_batch"]:
            if item["id"] == 1:
                out.append({"id": 1, "text": "במעורפל. טעינו."})
            else:
                out.append({"id": 2, "text": "מגתרון הגיע."})
        return types.SimpleNamespace(text=json.dumps({"translations": out}))

    monkeypatch.setattr(llm_mod, "resolve_provider_spec", lambda *a, **k: types.SimpleNamespace(provider=provider))
    monkeypatch.setattr(llm_mod, "call_text_json", _fake_call_text_json)

    glossary = {
        "characters": [{"name": "Megatron", "target_name": "מגטרון", "gender": "male"}],
        "terms": [],
    }
    tr = gp.GeminiTranslator(provider=provider, model_name="test-model", batch_size=5, max_retries=2)
    segs = [
        TranslatableSegment(index=1, start_time=1.0, end_time=2.5, original_text="- Vaguely.\n- We were wrong."),
        TranslatableSegment(index=2, start_time=3.0, end_time=5.0, original_text="Megatron arrived."),
    ]
    await tr.translate_segments(segs, "English", "Hebrew", apply_rtl=True, glossary=glossary)

    assert segs[0].translated_text == f"{RLE}{RLM}- במעורפל.{RLM}{PDF}\n{RLE}{RLM}- טעינו.{RLM}{PDF}"
    assert segs[1].translated_text == f"{RLE}{RLM}מגטרון הגיע.{RLM}{PDF}"


def test_split_dual_speaker_segment_repairs_collapsed_short_cue():
    seg = {
        "index": 1,
        "start_time": 10.0,
        "end_time": 11.2,
        "original_text": "- Vaguely.\n- We were wrong.",
        "translated_text": "במעורפל. טעינו.",
        "segment_type": "DIALOGUE",
    }
    res = split_dual_speaker_segment(seg, max_chars_per_line=42)
    assert len(res) == 1
    assert res[0]["translated_text"] == "- במעורפל.\n- טעינו."


# ---------------------------------------------------------------------------
# 2. Cross-chunk glossary consistency, spelling normalization & plural addressee
# ---------------------------------------------------------------------------

def test_normalize_glossary_terms_enforces_locked_spelling_and_semantics():
    glossary = {
        "characters": [
            {"name": "Megatron", "target_name": "מגטרון", "gender": "male"},
        ],
        "terms": [
            {"source": "Decepticons", "translation": "שקרניקים"},
            {"source": "Lucky Charms", "translation": "קמעות מזל"},
        ],
    }
    # Orthographic drift with and without Hebrew prefix
    assert normalize_glossary_terms("Megatron is back.", "מגתרון חזר.", glossary) == "מגטרון חזר."
    assert normalize_glossary_terms("Tell Megatron now.", "תגיד למגתרון עכשיו.", glossary) == "תגיד למגטרון עכשיו."

    # Phonetic transliteration drifted away from locked semantic translation
    assert normalize_glossary_terms("The Decepticons are here.", "הדספטיקונים מגיעים.", glossary) == "השקרניקים מגיעים."
    assert normalize_glossary_terms("Pass the Lucky Charms.", "תעביר את לאקי צ׳ארמס.", glossary) == "תעביר את קמעות מזל."

    # Untranslated Latin leak replaced cleanly
    assert normalize_glossary_terms("Megatron is coming.", "ה-Megatron מגיע.", glossary) == "המגטרון מגיע."

    # Source-anchored guard: unrelated segments without the English term are untouched
    assert normalize_glossary_terms("Look over there.", "לאקי צ׳ארמס זה טעים.", glossary) == "לאקי צ׳ארמס זה טעים."


@pytest.mark.asyncio
async def test_cross_chunk_consistency_across_multiple_batches(monkeypatch):
    monkeypatch.setattr(gp.asyncio, "sleep", _no_sleep)

    class _FakeModels:
        def generate_content(self, model, contents, config):
            payload = json.loads(contents)
            out = []
            for item in payload["target_batch"]:
                idx = item["id"]
                if idx == 1:
                    out.append({"id": idx, "text": "מגטרון תוקף."})
                elif idx == 2:
                    out.append({"id": idx, "text": "מגטרון כאן."})
                else:
                    # Chunk 2 drifts to 'מגתרון' and transliterates 'Decepticons'
                    out.append({"id": idx, "text": "למגתרון והדספטיקונים."})
            return types.SimpleNamespace(text=json.dumps({"translations": out}))

    glossary = {
        "characters": [{"name": "Megatron", "target_name": "מגטרון", "gender": "male"}],
        "terms": [{"source": "Decepticons", "translation": "שקרניקים"}],
    }
    tr = gp.GeminiTranslator(api_key="test-key", batch_size=2)
    tr.client = types.SimpleNamespace(models=_FakeModels())

    segs = [
        TranslatableSegment(index=1, start_time=1.0, end_time=2.0, original_text="Megatron attacks."),
        TranslatableSegment(index=2, start_time=3.0, end_time=4.0, original_text="Megatron is here."),
        TranslatableSegment(index=3, start_time=5.0, end_time=7.0, original_text="To Megatron and the Decepticons."),
    ]
    await tr.translate_segments(segs, "English", "Hebrew", apply_rtl=False, glossary=glossary)
    assert segs[2].translated_text == "למגטרון והשקרניקים."

    # Also verify cross-chunk consistency when no glossary was provided
    segs_no_glossary = [
        TranslatableSegment(index=1, start_time=1.0, end_time=2.0, original_text="Stop Starscream.", translated_text="עצור את סטארסקרים."),
        TranslatableSegment(index=2, start_time=3.0, end_time=4.0, original_text="Starscream left.", translated_text="סטארסקרים הלך."),
        TranslatableSegment(index=3, start_time=5.0, end_time=6.0, original_text="Where is Starscream?", translated_text="איפה סטרסקרים?"),
    ]
    updated = enforce_cross_chunk_consistency(segs_no_glossary, glossary=None, target_lang="Hebrew")
    assert updated == 1
    assert segs_no_glossary[2].translated_text == "איפה סטארסקרים?"


def test_strip_echoed_speaker_label_removes_context_tags_and_preserves_onscreen():
    glossary = {"characters": [{"name": "Optimus", "target_name": "אופטימוס", "gender": "male"}]}
    assert (
        strip_echoed_speaker_label(
            "Roll out!",
            "אופטימוס: צאו לדרך!",
            speaker="SPEAKER_01",
            speaker_info="SPEAKER_01 (אופטימוס, male)",
            glossary=glossary,
        )
        == "צאו לדרך!"
    )
    assert (
        strip_echoed_speaker_label(
            "- Move!\n- Copy.",
            "- [SPEAKER_01] זוזו!\n- קיבלתי.",
            speaker="SPEAKER_01",
            glossary=glossary,
        )
        == "- זוזו!\n- קיבלתי."
    )
    # Standalone bracketed line is kept intact
    assert strip_echoed_speaker_label("[CHICAGO]", "[שיקגו]", remove_sdh_speakers=True) == "[שיקגו]"


def test_resolve_addressees_plural_character_and_faction_vocatives():
    segments = [
        {"index": 1, "start_time": 10.0, "end_time": 12.5, "original_text": "Optimus, Autobots, you alive?"},
        {"index": 2, "start_time": 20.0, "end_time": 22.0, "original_text": "Sam and Mikaela, run!"},
    ]
    chars = [
        {"name": "Optimus", "target_name": "אופטימוס", "gender": "male"},
        {"name": "Sam", "target_name": "סאם", "gender": "male"},
        {"name": "Mikaela", "target_name": "מיקאלה", "gender": "female"},
    ]
    terms = [{"source": "Autobots", "translation": "רובוטריקים"}]
    records = resolve_addressees(segments, characters=chars, terms=terms)
    assert records[1].number == "plural"
    assert records[1].form == "pl"
    assert records[1].display() == "group (plural)"
    assert records[2].number == "plural"
    assert records[2].form == "pl"


# ---------------------------------------------------------------------------
# 3. OCR overlay filtering (end credits, 1-word noise, abnormal durations)
# ---------------------------------------------------------------------------

def test_ocr_filters_end_credits_and_keeps_stingers():
    dets = [
        FrameDetection(9430.0, "Directed by Michael Bay"),
        FrameDetection(9436.0, "Produced by Lorenzo di Bonaventura"),
        FrameDetection(9442.0, "Written by Ehren Kruger"),
        FrameDetection(9448.0, "CAST\nShia LaBeouf\nMegan Fox"),
        FrameDetection(9454.0, "תורגם על ידי"),
        FrameDetection(9470.0, "THOR WILL RETURN"),
    ]
    kept = merge_frame_detections(dets, frame_interval=2.0, drop_tags=True, skip_end_credits=True)
    assert [s["original_text"] for s in kept] == ["[THOR WILL RETURN]"]

    # Explicit opt-out keeps credit overlays when requested
    kept_disabled = merge_frame_detections(
        [FrameDetection(9430.0, "Directed by Michael Bay")],
        frame_interval=2.0,
        drop_tags=True,
        skip_end_credits=False,
    )
    assert [s["original_text"] for s in kept_disabled] == ["[Directed by Michael Bay]"]


def test_ocr_filters_low_confidence_one_word_noise_and_caps_duration():
    dets = [
        FrameDetection(100.0, "בסדר", confidence=1.0),                 # stray 1-word filler noise -> dropped
        FrameDetection(110.0, "Alright", confidence=1.0),              # stray 1-word filler noise -> dropped
        FrameDetection(120.0, "Sector", confidence=0.72),              # single-frame low-conf 1-word -> dropped
        FrameDetection(140.0, "Sector", confidence=0.80),              # 2-frame confirmed 1-word -> kept
        FrameDetection(142.0, "Sector", confidence=0.80),
        FrameDetection(200.0, "PENTAGON", confidence=1.0),             # high-conf 1-word sign -> kept
        FrameDetection(9430.0, "SECTOR SEVEN", until=9489.0),          # 59s frozen overlay -> capped at 10s
    ]
    segs = merge_frame_detections(dets, frame_interval=2.0, drop_tags=True, sensitivity=2)
    assert [s["original_text"] for s in segs] == ["[Sector]", "[PENTAGON]", "[SECTOR SEVEN]"]
    assert segs[2]["end_time"] - segs[2]["start_time"] <= 10.0


def test_timeline_merge_caps_abnormal_onscreen_duration():
    spoken = [
        {"index": 1, "start_time": 9432.0, "end_time": 9435.0, "original_text": "Move out!", "segment_type": "DIALOGUE"},
    ]
    onscreen = [
        {"start_time": 9430.0, "end_time": 9489.0, "original_text": "[SECTOR SEVEN]", "segment_type": "ON_SCREEN"},
    ]
    merged = merge_timeline(spoken, onscreen)
    os_seg = [s for s in merged if s["segment_type"] == "ON_SCREEN"][0]
    assert os_seg["end_time"] - os_seg["start_time"] <= 10.0
