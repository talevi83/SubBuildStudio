"""Regression tests for the second full-movie benchmark (English -> Hebrew):
dual-speaker collapse after layout passes, speaker gender anchoring, glossary prompt scoping,
locked transliteration / acronym normalization, 2nd-person plural prompt rule, and OCR
end-credit / 1-word noise filtering (including on-screen cues reused from an earlier run)."""
import json
import types
import uuid

import pytest

import app.providers.translation.gemini_provider as gp
from app.core.config import settings
from app.pipeline.context import PipelineContext
from app.pipeline.credits_detect import drop_end_credit_onscreen, is_end_credit_cue
from app.pipeline.onscreen_merge import FrameDetection, merge_frame_detections
from app.pipeline.segmentation import enforce_min_duration, merge_subsecond_cues
from app.pipeline.speaker_match import format_speaker_identity
from app.pipeline.stages.translate_stage import TranslateStage, _anchor_speaker_gender
from app.providers.translation.base import TranslatableSegment
from app.providers.translation.postprocess import (
    enforce_cross_chunk_consistency,
    enforce_dual_speaker_lines,
    normalize_glossary_terms,
    repair_dual_speaker_translation,
)
from app.utils.rtl_fixer import apply_rtl_fix
from app.utils.speaker_split import split_dual_speaker_segments

# Exact benchmark cues: (source, model output as observed in the collapsed export)
BENCHMARK_DUAL_CUES = [
    ("- Voice recognition. It's me!\n- I am dialling 911.", "זיהוי קולי. זו אני! אני מחייג ל-911."),
    ("- My brother ain't no joke!\n- Who, Jerry?", "עם אחי לא מתעסקים! מי, ג'רי?"),
    ("- Vaguely.\n- We were wrong.", "במעורפל. טעינו."),
    ("- What's going on?\n- Your Galvatron has gone active.", "מה קורה כאן? גלבטרון שלך הופעל."),
    ("- You better listen.\n- No, you listen.", "מוטב שתקשיבי. לא, את תקשיבי."),
]


def _post_translation_layout(segments):
    """The post-translation layout passes TranslateStage runs, in order."""
    segs = split_dual_speaker_segments(segments, max_chars_per_line=42, min_gap=0.08)
    segs = merge_subsecond_cues(segs, min_duration=1.0, max_gap=0.35, max_chars_per_line=42, max_duration=7.0)
    segs = enforce_min_duration(segs, min_duration=1.0, buffer_sec=0.05, max_chars_per_line=42)
    enforce_dual_speaker_lines(segs)
    return segs


# ---------------------------------------------------------------------------
# 1. Dual-speaker collapse
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("duration", [2.0, 2.4, 3.5])
@pytest.mark.parametrize("source,collapsed", BENCHMARK_DUAL_CUES)
def test_dual_speaker_cue_survives_split_and_subsecond_merge(source, collapsed, duration):
    """A 2s cue used to be time-sliced into sub-second turns that merge_subsecond_cues glued back
    together with a space, dropping both hyphens. Hyphenated or collapsed model output must end up
    as one cue with two '- ' lines."""
    hyphenated, _ = repair_dual_speaker_translation(source, collapsed)
    for model_output in (hyphenated, collapsed):
        seg = {
            "index": 1, "start_time": 100.0, "end_time": 100.0 + duration, "original_text": source,
            "translated_text": model_output, "segment_type": "DIALOGUE", "speaker": "SPEAKER_01",
        }
        out = _post_translation_layout([seg])
        assert len(out) == 1
        lines = out[0]["translated_text"].split("\n")
        assert len(lines) == 2 and all(ln.startswith("- ") for ln in lines), out[0]["translated_text"]


def test_dual_speaker_lines_get_per_line_rtl_wrapping():
    seg = {
        "index": 1, "start_time": 0.0, "end_time": 2.0, "original_text": "- Vaguely.\n- We were wrong.",
        "translated_text": "במעורפל. טעינו.", "segment_type": "DIALOGUE",
    }
    text = _post_translation_layout([seg])[0]["translated_text"]
    wrapped = apply_rtl_fix(text).split("\n")
    assert len(wrapped) == 2
    assert all("- " in ln for ln in wrapped)


def test_enforce_dual_speaker_lines_restores_hyphens_after_late_merge():
    segs = [{"original_text": "- You better listen.\n- No, you listen.", "translated_text": "מוטב שתקשיב. לא, אתה תקשיב.",
             "segment_type": "DIALOGUE"},
            {"original_text": "[One week later]", "translated_text": "[שבוע לאחר מכן]", "segment_type": "ON_SCREEN"}]
    assert enforce_dual_speaker_lines(segs) == 1
    assert segs[0]["translated_text"] == "- מוטב שתקשיב.\n- לא, אתה תקשיב."
    assert segs[1]["translated_text"] == "[שבוע לאחר מכן]"


def test_long_dual_speaker_turns_still_time_slice():
    """Turns too long for one line each keep the old behaviour (separate cues, each long enough)."""
    seg = {
        "index": 1, "start_time": 0.0, "end_time": 6.0,
        "original_text": "- I told you we should never have come back to this town.\n- And I told you we had no other choice left.",
        "translated_text": "- אמרתי לך שאסור היה לנו לחזור לעיר הזאת אף פעם.\n- ואני אמרתי לך שלא נשארה לנו שום ברירה אחרת.",
        "segment_type": "DIALOGUE",
    }
    out = _post_translation_layout([seg])
    assert len(out) == 2
    assert all(s["end_time"] - s["start_time"] >= 1.0 for s in out)


# ---------------------------------------------------------------------------
# 2. Gender anchoring & glossary over-substitution
# ---------------------------------------------------------------------------

GENDER_CHARACTERS = [
    {"name": "Darcy", "target_name": "דארסי", "gender": "female"},
    {"name": "Su Yueming", "target_name": "סו יואמינג", "gender": "female"},
    {"name": "Bumblebee", "target_name": "במבלבי", "gender": "male"},
]


def test_speaker_identity_uses_locked_glossary_gender_over_voice_estimate():
    speakers = {
        "SPEAKER_02": {"label": "Darcy", "gender": "male", "gender_source": "voice"},
        "SPEAKER_05": {"label": "Speaker 5", "character_name": "Su Yueming", "gender": "unknown"},
    }
    assert format_speaker_identity("SPEAKER_02", speakers, GENDER_CHARACTERS) == "SPEAKER_02 (Darcy, female)"
    assert format_speaker_identity("SPEAKER_05", speakers, GENDER_CHARACTERS) == "SPEAKER_05 (female)"
    # Without the glossary the old tag is unchanged
    assert format_speaker_identity("SPEAKER_02", speakers) == "SPEAKER_02 (Darcy, male by voice)"


def test_sdh_speaker_tag_anchors_self_reference_gender():
    assert _anchor_speaker_gender(None, "[DARCY] I'm digging there looking for him.", GENDER_CHARACTERS) == "Darcy (female)"
    assert _anchor_speaker_gender("SPEAKER_03", "SU YUEMING: I know how to slip past.", GENDER_CHARACTERS) == (
        "SPEAKER_03 (Su Yueming, female)"
    )
    # Already gendered, untagged, or two tagged speakers in one cue: unchanged
    assert _anchor_speaker_gender("SPEAKER_01 (male)", "[DARCY] Hi.", GENDER_CHARACTERS) == "SPEAKER_01 (male)"
    assert _anchor_speaker_gender(None, "I know a garrison there.", GENDER_CHARACTERS) is None
    assert _anchor_speaker_gender(None, "[DARCY] Go.\n[BUMBLEBEE] No.", GENDER_CHARACTERS) is None


def test_prompt_scopes_glossary_and_states_vocative_and_reply_rules():
    prompt = gp.build_subtitle_system_prompt(
        "English", "Hebrew", glossary={"characters": GENDER_CHARACTERS, "terms": [{"source": "Transformers", "translation": "רובוטריקים"}]},
    )
    assert "never replace a plain pronoun" in prompt
    assert "If speech recognition phonetically distorted" not in prompt
    assert "Character gender (M/F) is fixed for the whole film" in prompt
    assert '"Tessa! Break the glass!"' in prompt
    assert "speaker and listener swap" in prompt


# ---------------------------------------------------------------------------
# 3. Deterministic spelling & acronym normalization
# ---------------------------------------------------------------------------

MEGATRON_GLOSSARY = {
    "characters": [{"name": "Megatron", "target_name": "מגטרון", "gender": "male"}],
    "terms": [{"source": "Allspark", "translation": "אולספארק"}],
}


@pytest.mark.parametrize("source,translated,expected", [
    ("Megatron is coming.", "מגתרון מגיע.", "מגטרון מגיע."),
    ("He is back.", "מגתרון חזר.", "מגטרון חזר."),               # source never names him
    ("Tell him.", "תגיד למגתרון.", "תגיד למגטרון."),             # Hebrew prefix kept
    ("It's ours.", "המטרה שלנו.", "המטרה שלנו."),                # ordinary word untouched
    ("Megatron's army.", "הצבא של מגטרון.", "הצבא של מגטרון."),  # already canonical
])
def test_locked_transliteration_variant_is_normalized(source, translated, expected):
    assert normalize_glossary_terms(source, translated, MEGATRON_GLOSSARY, target_lang="Hebrew") == expected


def test_locked_transliteration_normalized_across_chunks():
    segs = [
        {"original_text": "Megatron!", "translated_text": "מגטרון!"},
        {"original_text": "He did it.", "translated_text": "מגתרון עשה את זה."},
    ]
    enforce_cross_chunk_consistency(segs, MEGATRON_GLOSSARY, target_lang="Hebrew")
    assert segs[1]["translated_text"] == "מגטרון עשה את זה."


def test_acronym_majority_policy_unifies_cia():
    segs = [
        {"original_text": "The CIA knows.", "translated_text": "ה-CIA יודעת."},
        {"original_text": "Call the CIA.", "translated_text": "תתקשר לסי-איי-איי."},
        {"original_text": "CIA agents.", "translated_text": "סוכני CIA."},
    ]
    enforce_cross_chunk_consistency(segs, None, target_lang="Hebrew")
    assert [s["translated_text"] for s in segs] == ["ה-CIA יודעת.", "תתקשר ל-CIA.", "סוכני CIA."]


def test_acronym_glossary_policy_wins():
    glossary = {"terms": [{"source": "CIA", "translation": "סי-איי-איי"}]}
    segs = [
        {"original_text": "The CIA knows.", "translated_text": "ה-CIA יודעת."},
        {"original_text": "CIA agents.", "translated_text": "סוכני CIA."},
        {"original_text": "Call the CIA.", "translated_text": "תתקשר לסי איי איי."},
    ]
    enforce_cross_chunk_consistency(segs, glossary, target_lang="Hebrew")
    assert [s["translated_text"] for s in segs] == ["הסי-איי-איי יודעת.", "סוכני סי-איי-איי.", "תתקשר לסי-איי-איי."]


def test_shouted_line_is_not_read_as_acronyms():
    segs = [
        {"original_text": "HELP US NOW!", "translated_text": "תעזרו לנו עכשיו!"},
        {"original_text": "Help us.", "translated_text": "תעזרו לנו."},
    ]
    assert enforce_cross_chunk_consistency(segs, None, target_lang="Hebrew") == 0


def test_glossary_build_prompt_locks_nicknames_and_acronyms(monkeypatch):
    seen = {}

    async def fake_generate(self, contents, system_prompt, schema, **kw):
        seen["prompt"] = system_prompt
        return types.SimpleNamespace(text=json.dumps({"summary": "s", "characters": [], "terms": []}))

    monkeypatch.setattr(gp.GeminiTranslator, "_generate", fake_generate)
    tr = gp.GeminiTranslator(api_key="k")
    import asyncio

    asyncio.run(tr.build_glossary([TranslatableSegment(1, 0, 1, "Hey, Lucky Charms! The CIA called.")], "English", "Hebrew"))
    assert "acronyms" in seen["prompt"]
    assert "recurring nickname keeps one rendering" in seen["prompt"]


# ---------------------------------------------------------------------------
# 4. 2nd-person plural rule
# ---------------------------------------------------------------------------

def test_hebrew_prompt_preserves_second_person_plural():
    prompt = gp.build_subtitle_system_prompt("English", "Hebrew")
    assert "2nd-Person Plural" in prompt
    for token in ('"you all"', '"you both"', '"you guys"', "כולכם", "שניכם", "never 3rd person"):
        assert token in prompt
    assert "2nd-Person Plural" not in gp.build_subtitle_system_prompt("English", "French")


# ---------------------------------------------------------------------------
# 5. OCR end credits & stray 1-word overlays
# ---------------------------------------------------------------------------

MOVIE_DURATION = 2 * 3600 + 39 * 60  # 02:39:00


def test_end_credit_cue_detected_from_translated_and_misread_text():
    start = 2 * 3600 + 37 * 60 + 10  # 02:37:10
    assert is_end_credit_cue("[תורגם על ידי]", start, MOVIE_DURATION)
    assert is_end_credit_cue("[Dlrected bv]", start, MOVIE_DURATION)
    assert is_end_credit_cue("[ترجمة]", start, MOVIE_DURATION)
    assert is_end_credit_cue("[Directed by Michael Bay]", 600.0, MOVIE_DURATION)  # explicit: anywhere
    # Loose patterns are not trusted mid-film, and stinger cards stay
    assert not is_end_credit_cue("[Dlrected bv]", 3600.0, MOVIE_DURATION)
    assert not is_end_credit_cue("[Bumblebee will return]", start, MOVIE_DURATION)


def test_end_credit_filter_applies_to_stored_and_translated_cues():
    start = 2 * 3600 + 37 * 60 + 10
    segments = [
        {"index": 1, "start_time": 7265.0, "end_time": 7267.0, "original_text": "[APPROVED]", "segment_type": "ON_SCREEN"},
        {"index": 2, "start_time": start, "end_time": start + 10.0, "original_text": "[Traduzido por]",
         "translated_text": "[תורגם על ידי]", "segment_type": "ON_SCREEN"},
        {"index": 3, "start_time": start + 2, "end_time": start + 4, "original_text": "Thank you.",
         "translated_text": "תודה.", "segment_type": "DIALOGUE"},
    ]
    kept, dropped = drop_end_credit_onscreen(segments, MOVIE_DURATION, field="translated_text")
    assert dropped == 1
    assert [s["index"] for s in kept] == [1, 3]


@pytest.mark.asyncio
async def test_translate_stage_drops_reused_end_credit_cue_before_translation(monkeypatch):
    """On-screen cues stored by an earlier run (no new OCR pass) are filtered before translation."""
    sent = []

    def fake_generate(model, contents, config):
        payload = json.loads(contents)
        sent.extend(it["original_text"] for it in payload["target_batch"])
        return types.SimpleNamespace(text=json.dumps({"translations": [
            {"index": it["id"], "translated_text": "תרגום מלא של השורה הזאת"} for it in payload["target_batch"]
        ]}))

    monkeypatch.setattr(gp.asyncio, "sleep", lambda _: None)
    monkeypatch.setattr(settings, "gemini_glossary_pass", False)
    translator = gp.GeminiTranslator(api_key="test-key")
    translator.client = types.SimpleNamespace(models=types.SimpleNamespace(generate_content=fake_generate))
    start = 2 * 3600 + 37 * 60 + 10
    segments = [
        {"index": 1, "start_time": 5000.0, "end_time": 5003.0, "original_text": "We have to move, now.",
         "segment_type": "DIALOGUE"},
        {"index": 2, "start_time": start, "end_time": start + 10.0, "original_text": "[Translated by]",
         "segment_type": "ON_SCREEN"},
    ]
    for s in segments:
        s.update(translated_text=None, translation_failed=False)
    ctx = PipelineContext(
        job_id=f"job_{uuid.uuid4().hex[:6]}", video_path="clip.mp4", file_name="clip.mp4",
        enable_translation=True, target_language="Hebrew", source_language="en",
        glossary={"summary": "", "characters": [], "terms": [], "register_notes": ""},
        refined_segments=segments, duration=float(MOVIE_DURATION),
    )
    await TranslateStage(translator=translator).execute(ctx)
    assert "[Translated by]" not in sent
    assert all(s["segment_type"] != "ON_SCREEN" for s in ctx.refined_segments)


def test_isolated_one_word_status_overlay_is_dropped():
    dets = [
        FrameDetection(7305.0, "APPROVED", confidence=1.0),            # 02:01:45 mid-action flash -> dropped
        FrameDetection(7400.0, "ACCESS", confidence=0.97),             # stable over 2 frames, conf >= 0.95 -> kept
        FrameDetection(7402.0, "ACCESS", confidence=0.97),
        FrameDetection(7500.0, "PENTAGON", confidence=1.0),            # location title -> kept
        FrameDetection(7600.0, "Sector", confidence=0.88),             # single-frame, below 0.9 -> dropped
    ]
    segs = merge_frame_detections(dets, frame_interval=2.0, drop_tags=True, sensitivity=2)
    assert [s["original_text"] for s in segs] == ["[ACCESS]", "[PENTAGON]"]
