"""Regression tests for Run 3 full-movie benchmark (English -> Hebrew):
1. Destructive Hebrew glossary normalization (singular vs. plural factions, ב/ל/כ + ה contraction,
   generic nouns & quantifiers `כולכם`/`שניכם`/`לעולם` preserved, transliteration drift still fixed).
2. Generic SDH label filtering (`All`, `Both`, `Agent`, `Robot`, `Pilot`).
3. Entity number & gender misclassification (`Lucky Charms` singular nickname, dual-speaker
   `- Dad! / - Tessa! Break the glass!`, and short note alias `Bee` -> `Bumblebee`).
4. Cue-boundary text leakage detection & targeted retry (`#1650/#1651/#1652`).
5. Stray 1-word on-screen filler filtering (`حسنٌ` / `[בסדר.]`).
"""
import json
import types

import pytest

import app.providers.translation.gemini_provider as gp
from app.pipeline.addressee import resolve_addressees
from app.pipeline.credits_detect import drop_stray_one_word_onscreen
from app.pipeline.sdh_speakers import is_glossary_worthy_speaker, merge_sdh_speakers_into_glossary
from app.providers.translation.base import TranslatableSegment
from app.providers.translation.postprocess import (
    detect_cue_leakage_indices,
    normalize_glossary_terms,
)


RUN3_GLOSSARY = {
    "characters": [
        {"name": "Cade Yeager", "target_name": "קייד ייגר", "gender": "male", "notes": ""},
        {"name": "Tessa Yeager", "target_name": "טסה ייגר", "gender": "female", "notes": "מכונה גם Tess."},
        {"name": "Bumblebee", "target_name": "באמבלבי", "gender": "male", "notes": "רובוטריק המכונה גם Bee."},
        {"name": "Hound", "target_name": "האונד", "gender": "male", "notes": ""},
        {"name": "Megatron", "target_name": "מגטרון", "gender": "male", "notes": ""},
        {"name": "Galvatron", "target_name": "גלווטרון", "gender": "male", "notes": ""},
        {"name": "Agent", "target_name": "הסוכן", "gender": "unknown", "notes": ""},
        {"name": "Robot", "target_name": "הרובוט", "gender": "unknown", "notes": ""},
        {"name": "Pilot", "target_name": "הטייס", "gender": "unknown", "notes": ""},
        {"name": "All", "target_name": "כולם", "gender": "mixed group", "notes": ""},
        {"name": "Both", "target_name": "שניהם", "gender": "male", "notes": ""},
    ],
    "terms": [
        {"source": "Transformers", "translation": "רובוטריקים", "notes": ""},
        {"source": "Autobots", "translation": "רובוטריקים", "notes": ""},
        {"source": "Decepticons", "translation": "שקרניקים", "notes": ""},
        {"source": "Creators", "translation": "היוצרים", "notes": ""},
        {"source": "Seed", "translation": "הזרע", "notes": ""},
        {"source": "Arctic", "translation": "האזור הארקטי", "notes": ""},
        {"source": "Mongolian desert", "translation": "המדבר המונגולי", "notes": ""},
        {"source": "White House", "translation": "הבית הלבן", "notes": ""},
        {"source": "Lucky Charms", "translation": "לאקי צ'ארמס", "notes": "כינוי לעגני לשיין."},
    ],
}


def test_singular_entities_not_overwritten_by_plural_factions():
    assert normalize_glossary_terms("I'm an Autobot!", "אני רובוטריק!", RUN3_GLOSSARY) == "אני רובוטריק!"
    assert normalize_glossary_terms("We found a Transformer.", "מצאנו רובוטריק.", RUN3_GLOSSARY) == "מצאנו רובוטריק."
    assert normalize_glossary_terms("That's an Autobot there.", "זה רובוטריק שם.", RUN3_GLOSSARY) == "זה רובוטריק שם."
    assert normalize_glossary_terms("the Decepticon that started it", "השקרניק שהתחיל את זה", RUN3_GLOSSARY) == "השקרניק שהתחיל את זה"
    # Plural occurrence still normalizes transliterated plural form
    assert normalize_glossary_terms("The Decepticons are here.", "הדספטיקונים כאן.", RUN3_GLOSSARY) == "השקרניקים כאן."


def test_hebrew_prepositions_preserved_and_contracted_without_double_definite():
    assert normalize_glossary_terms("Do not let Galvatron anywhere near that Seed.", "אל תיתן לגלווטרון להתקרב לזרע.", RUN3_GLOSSARY) == "אל תיתן לגלווטרון להתקרב לזרע."
    assert normalize_glossary_terms("It belongs to our creators.", "זה שייך ליוצרים שלנו.", RUN3_GLOSSARY) == "זה שייך ליוצרים שלנו."
    assert normalize_glossary_terms("Fly over to the White House.", "טוס לבית הלבן.", RUN3_GLOSSARY) == "טוס לבית הלבן."
    assert normalize_glossary_terms("Meeting at the White House.", "פגישה בבית הלבן.", RUN3_GLOSSARY) == "פגישה בבית הלבן."
    # Multi-word definite contraction: ב + האזור הארקטי -> באזור הארקטי (never בהאזור הארקטי)
    assert normalize_glossary_terms("What the Arctic find means?", "מה המשמעות של הממצא באזור הארקטי?", RUN3_GLOSSARY) == "מה המשמעות של הממצא באזור הארקטי?"
    assert normalize_glossary_terms("Digging in the Mongolian desert.", "חופרים במדבר המונגולי.", RUN3_GLOSSARY) == "חופרים במדבר המונגולי."
    # Leaked Latin term with prefix contracts properly too
    assert normalize_glossary_terms("Digging in the Mongolian desert.", "חופרים ב-Mongolian desert.", RUN3_GLOSSARY) == "חופרים במדבר המונגולי."


def test_generic_nouns_and_quantifiers_not_corrupted_while_translit_still_snaps():
    assert normalize_glossary_terms("I'm a federal agent.", "אני סוכן פדרלי.", RUN3_GLOSSARY) == "אני סוכן פדרלי."
    assert normalize_glossary_terms("That's a bad-ass robot.", "זה רובוט פשוט קטלני.", RUN3_GLOSSARY) == "זה רובוט פשוט קטלני."
    assert normalize_glossary_terms("I'm a sucky pilot.", "אני טייס גרוע.", RUN3_GLOSSARY) == "אני טייס גרוע."
    assert normalize_glossary_terms("All of you think so?", "כולכם חושבים כך?", RUN3_GLOSSARY) == "כולכם חושבים כך?"
    assert normalize_glossary_terms("Invite both of you.", "להזמין את שניכם.", RUN3_GLOSSARY) == "להזמין את שניכם."
    assert normalize_glossary_terms("All right, don't ever forget it.", "טוב, לעולם אל תשכח את זה.", RUN3_GLOSSARY) == "טוב, לעולם אל תשכח את זה."
    # Genuine transliteration drift on proper nouns still snaps cleanly
    assert normalize_glossary_terms("Tell Megatron now.", "תגיד למגתרון עכשיו.", RUN3_GLOSSARY) == "תגיד למגטרון עכשיו."
    assert normalize_glossary_terms("Hound is firing.", "האונד יורה.", RUN3_GLOSSARY) == "האונד יורה."


def test_sdh_generic_labels_never_leak_into_glossary():
    for bad in ("All", "Both", "Agent", "Robot", "Pilot", "Soldier 1", "Air Force Operator 2", "Joshua On Pa"):
        assert is_glossary_worthy_speaker(bad) is False
    assert is_glossary_worthy_speaker("Cade Yeager") is True

    speakers = {
        "SPEAKER_14": {"label": "All", "character_name": "All", "gender": "unknown", "source": "sdh"},
        "SPEAKER_21": {"label": "Agent", "character_name": "Agent", "gender": "unknown", "source": "sdh"},
        "SPEAKER_32": {"label": "Robot", "character_name": "Robot", "gender": "unknown", "source": "sdh"},
        "SPEAKER_01": {"label": "Tessa Yeager", "character_name": "Tessa Yeager", "gender": "female", "source": "sdh"},
    }
    merged = merge_sdh_speakers_into_glossary({"summary": "", "characters": [], "terms": []}, speakers)
    names = {c["name"] for c in merged["characters"]}
    assert "Tessa Yeager" in names
    assert "All" not in names
    assert "Agent" not in names
    assert "Robot" not in names


def test_entity_number_aliases_and_dual_speaker_addressee():
    segments = [
        {"index": 1, "start_time": 10.0, "end_time": 12.0, "original_text": "You stay here, Lucky Charms!"},
        {"index": 2, "start_time": 20.0, "end_time": 22.0, "original_text": "Optimus, Autobots, you alive?"},
        {"index": 3, "start_time": 30.0, "end_time": 32.0, "original_text": "- Dad!\n- Tessa! Break the glass!"},
        {"index": 4, "start_time": 40.0, "end_time": 42.0, "original_text": "My fat ass is stuck! Bee, take the shot!"},
    ]
    records = resolve_addressees(
        segments,
        characters=RUN3_GLOSSARY["characters"],
        terms=RUN3_GLOSSARY["terms"],
    )
    # Lucky Charms is a singular nickname -> must NOT be marked plural
    assert records.get(1) is None or records[1].number != "plural"
    # Autobots IS a plural faction
    assert records[2].number == "plural"
    assert records[2].form == "pl"
    # Dual-speaker cue where only turn 2 has an imperative -> resolves Tessa (female), not Dad (male)
    assert records[3].gender == "female"
    assert records[3].form == "f"
    # Short alias "Bee" from Bumblebee's notes -> resolves male
    assert records[4].gender == "male"
    assert records[4].form == "m"


def test_detect_cue_leakage_indices_catches_run3_adjacent_duplication():
    segs = [
        TranslatableSegment(index=1650, start_time=6617.78, end_time=6618.97, original_text="I control Galvatron."),
        TranslatableSegment(index=1651, start_time=6619.05, end_time=6620.24, original_text="I created him."),
        TranslatableSegment(index=1652, start_time=6620.91, end_time=6622.41, original_text="Deep down, I know you know."),
        TranslatableSegment(index=1653, start_time=6623.49, end_time=6625.91, original_text="Your prototype's been controlling you."),
    ]
    tmap = {
        1650: "אני שולט בגלווטרון. יצרתי אותו.",
        1651: "עמוק בפנים, אני יודע שאתה מבין.",
        1652: "עמוק בפנים, אני יודע שאתה יודע.",
        1653: "אב הטיפוס שלך שולט בך.",
    }
    flagged = detect_cue_leakage_indices(segs, tmap)
    assert flagged == {1650, 1651, 1652}


@pytest.mark.asyncio
async def test_translator_retries_leaked_cues_with_boundary_instruction(monkeypatch):
    async def _no_sleep(_sec):
        return None

    monkeypatch.setattr(gp.asyncio, "sleep", _no_sleep)
    calls = []

    class _FakeModels:
        def generate_content(self, model, contents, config):
            payload = json.loads(contents)
            calls.append(payload)
            if len(calls) == 1:
                return types.SimpleNamespace(text=json.dumps({
                    "translations": [
                        {"id": 1650, "text": "אני שולט בגלווטרון. יצרתי אותו."},
                        {"id": 1651, "text": "עמוק בפנים, אני יודע שאתה מבין."},
                        {"id": 1652, "text": "עמוק בפנים, אני יודע שאתה יודע."},
                    ]
                }))
            return types.SimpleNamespace(text=json.dumps({
                "translations": [
                    {"id": 1650, "text": "אני שולט בגלווטרון."},
                    {"id": 1651, "text": "אני יצרתי אותו."},
                    {"id": 1652, "text": "עמוק בפנים, אני יודע שאתה יודע."},
                ]
            }))

    tr = gp.GeminiTranslator(api_key="test-key", batch_size=10)
    tr.client = types.SimpleNamespace(models=_FakeModels())
    segs = [
        TranslatableSegment(index=1650, start_time=6617.78, end_time=6618.97, original_text="I control Galvatron."),
        TranslatableSegment(index=1651, start_time=6619.05, end_time=6620.24, original_text="I created him."),
        TranslatableSegment(index=1652, start_time=6620.91, end_time=6622.41, original_text="Deep down, I know you know."),
    ]
    await tr.translate_segments(segs, "English", "Hebrew", apply_rtl=False)
    assert len(calls) == 2
    assert "CUE BOUNDARY CHECK" in (calls[1].get("batch_instruction") or "")
    assert segs[0].translated_text == "אני שולט בגלווטרון."
    assert segs[1].translated_text == "אני יצרתי אותו."
    assert segs[2].translated_text == "עמוק בפנים, אני יודע שאתה יודע."


def test_stray_one_word_onscreen_filler_filtered_in_postfilter():
    segs = [
        {"index": 1, "start_time": 7305.36, "end_time": 7308.36, "segment_type": "ON_SCREEN", "original_text": "حسنٌ", "translated_text": "[בסדר.]"},
        {"index": 2, "start_time": 3423.10, "end_time": 3426.10, "segment_type": "ON_SCREEN", "original_text": '"شيكاغو"', "translated_text": "[שיקגו]"},
        {"index": 3, "start_time": 463.56, "end_time": 466.56, "segment_type": "ON_SCREEN", "original_text": '"مرفوض"', "translated_text": "[נדחה]"},
        {"index": 4, "start_time": 1914.20, "end_time": 1917.43, "segment_type": "ON_SCREEN", "original_text": '"CIA"', "translated_text": "[CIA]"},
    ]
    kept, dropped = drop_stray_one_word_onscreen(segs, field="translated_text")
    assert dropped == 1
    assert [s["translated_text"] for s in kept] == ["[שיקגו]", "[נדחה]", "[CIA]"]
