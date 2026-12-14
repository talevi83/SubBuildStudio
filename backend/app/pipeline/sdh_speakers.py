"""Extract SDH speaker labels, map them onto timeline segments, and seed cast glossaries."""
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.models.db_models import SegmentType
from app.models.schemas import SubtitleStreamInfo
from app.pipeline.diarization import SPEAKER_PALETTE
from app.pipeline.embedded_tracks import (
    _ACRONYM_SKIP,
    _SDH_PARENS_SPAN,
    _SDH_SOUND_KEYWORDS,
    _SRT_TIME,
    _TAGS,
    _is_sdh_stage_direction,
    _ts,
    clean_embedded_dialogue_text,
)
from app.utils.speaker_split import allocate_turn_timings

logger = logging.getLogger(__name__)

# Leading line patterns for SDH speaker prefixes
_BRACKET_SPEAKER_RE = re.compile(r"^\s*[-–—]?\s*\[([^\[\]]{2,45})\]\s*:?\s*(.+)$")
_COLON_SPEAKER_RE = re.compile(
    r"^\s*[-–—]?\s*([A-Za-z\u0590-\u05FF][A-Za-z0-9\u0590-\u05FF .'\-#()/,]{1,45})\s*:\s*(.+)$"
)
_LEADING_STAGE_TAG_RE = re.compile(r"^\s*[-–—]?\s*(?:\([^()]{1,60}\)|\[[^\[\]]{1,60}\])\s*")
_LEADING_TURN_DASH_RE = re.compile(r"^\s*[-–—]\s*")
_PURE_MUSIC_RE = re.compile(r"^[\s♪♫#*+\-—–~]+$")

# Delivery modifiers attached to speaker names in SDH captions
_DELIVERY_PARENS_RE = re.compile(r"\s*\([^()]{1,40}\)\s*")
_DELIVERY_SUFFIX_RE = re.compile(
    r"(?:,\s*(?:whispering|muffled|shouting|yelling|screaming|laughing|chuckling|"
    r"sighing|crying|sobbing|panting|coughing|groaning|singing|softly|quietly|"
    r"sarcastically|voice-over|off-screen|offscreen|on radio|on phone|on tv|over radio|over pa)"
    r"|\s+(?:over radio|on radio|on phone|on tv|over pa|off-screen|offscreen))\s*$",
    re.IGNORECASE,
)

# Extended non-speech descriptors and UI/caption metadata headings to reject
_NON_SPEAKER_KEYWORDS = frozenset(_SDH_SOUND_KEYWORDS) | frozenset({
    "door", "doors", "knock", "knocks", "knocking", "slam", "slams", "slamming",
    "footstep", "applauding", "snoring", "snort", "crying", "yawning", "humming",
    "whistling", "snapping", "tapping", "honk", "honking", "static", "crackle",
    "gunshot", "gunshots", "shots", "sirens", "bell", "bells", "chime", "phone",
    "theme", "intro", "outro", "credits", "narrating", "in spanish", "in french",
    "in german", "in russian", "in arabic", "in hebrew", "in italian", "in japanese",
    "in chinese", "in korean", "foreign", "speaking foreign", "unintelligible",
})

_REJECT_METADATA_WORDS = set(_ACRONYM_SKIP) | {
    "NOTE", "TIP", "WARNING", "CAUTION", "IMPORTANT", "CHAPTER", "PART", "SCENE",
    "ACT", "DAY", "TIME", "DATE", "LOCATION", "HTTP", "HTTPS", "URL", "EPISODE",
    "TITLE", "SUBTITLE", "SUBTITLES", "TRANSLATION", "QUESTION", "ANSWER",
    "BREAKING", "LIVE", "UPDATE", "SUMMARY",
}

_SENTENCE_STARTER_WORDS = frozenset({
    "here", "there", "this", "that", "these", "those", "what", "why", "how",
    "when", "where", "which", "who", "note", "remember", "listen", "look",
    "guess", "rule", "reason", "fact", "truth", "problem", "step", "example",
})

_UPPER_TOKENS_KEEP = frozenset({"DJ", "AJ", "TJ", "CJ", "JR", "SR", "II", "III", "IV", "VI"})
_ABBREV_MAP = {
    "DR": "Dr.",
    "DR.": "Dr.",
    "MR": "Mr.",
    "MR.": "Mr.",
    "MRS": "Mrs.",
    "MRS.": "Mrs.",
    "MS": "Ms.",
    "MS.": "Ms.",
    "SGT": "Sgt.",
    "SGT.": "Sgt.",
    "LT": "Lt.",
    "LT.": "Lt.",
    "CAPT": "Capt.",
    "CAPT.": "Capt.",
    "CPL": "Cpl.",
    "CPL.": "Cpl.",
    "COL": "Col.",
    "COL.": "Col.",
    "GEN": "Gen.",
    "GEN.": "Gen.",
    "PROF": "Prof.",
    "PROF.": "Prof.",
    "REV": "Rev.",
    "REV.": "Rev.",
    "ST": "St.",
    "ST.": "St.",
}

_MALE_TITLE_TOKENS = frozenset({"mr", "mr.", "sir", "lord", "king", "prince"})
_FEMALE_TITLE_TOKENS = frozenset({"mrs", "mrs.", "ms", "ms.", "miss", "madam", "ma'am", "lady", "queen", "princess"})
_MALE_ROLE_WORDS = frozenset({
    "man", "boy", "gentleman", "father", "dad", "brother", "son", "husband",
    "uncle", "grandpa", "grandfather", "waiter", "actor", "policeman", "fireman",
})
_FEMALE_ROLE_WORDS = frozenset({
    "woman", "girl", "mother", "mom", "mum", "sister", "daughter", "wife",
    "aunt", "grandma", "grandmother", "waitress", "actress", "policewoman",
})

_GENERIC_ROLE_WORDS = frozenset({
    "voice", "voices", "crowd", "all", "both", "everyone", "everybody", "group",
    "man", "men", "woman", "women", "boy", "boys", "girl", "girls", "kid", "kids",
    "child", "children", "person", "people", "speaker", "guard", "guards",
    "officer", "officers", "doctor", "nurse", "driver", "waiter", "waitress",
    "announcer", "reporter", "narrator", "soldier", "soldiers", "cop", "cops",
    "agent", "customer", "caller", "operator", "news anchor", "anchor",
    "pilot", "dispatch", "dispatcher", "computer", "system", "radio", "tv",
    "robot", "robots", "gunner", "host", "mercenary", "grandson", "grandfather",
    "grandmother", "female reporter", "female tech", "man on pa",
    "chief of staff", "site foreman", "air force operator",
    "male voice", "female voice", "young man", "young woman", "old man", "old woman",
})
_NUMBERED_GENERIC_ROLE_RE = re.compile(
    r"^(?:agent|soldier|officer|guard|pilot|operator|gunner|driver|man|woman|voice|cop|"
    r"tech|reporter|speaker|mercenary|air\s+force\s+operator)\s*#?\d+$",
    re.IGNORECASE,
)
_PA_GENERIC_RE = re.compile(r"^.{1,30}\s+on\s+pa$", re.IGNORECASE)

_WORD_TOKEN_RE = re.compile(r"[a-z0-9\u0590-\u05FF]+")


@dataclass
class SdhSpeakerTurn:
    """Single dated dialogue utterance attributed to a named SDH speaker."""

    start_time: float
    end_time: float
    speaker_name: str
    raw_label: str
    clean_text: str


def pick_sdh_track(
    streams: Sequence[SubtitleStreamInfo],
    source_language: Optional[str] = "auto",
    audio_streams: Sequence[Any] = (),
    selected_audio_stream: int = 0,
) -> Optional[SubtitleStreamInfo]:
    """Return the best embedded text-based SDH subtitle track matching the source speech language."""
    candidates = [s for s in streams if s.text_based and not s.looks_forced and s.looks_sdh]
    if not candidates:
        return None

    filtered: List[SubtitleStreamInfo] = []
    for s in candidates:
        title = (s.title or "").lower()
        if any(bad in title for bad in ("commentary", "director", "audio desc")):
            continue
        filtered.append(s)
    if not filtered:
        filtered = candidates

    from app.utils.languages import language_code, language_name

    desired_code: Optional[str] = None
    if source_language and source_language.lower() not in ("auto", "none"):
        desired_code = language_code(source_language) or source_language.lower()
    elif audio_streams:
        audio = next((a for a in audio_streams if getattr(a, "index", None) == selected_audio_stream), None)
        if audio and getattr(audio, "language", None) and audio.language.lower() not in ("und", "unknown"):
            desired_code = language_code(audio.language) or audio.language.lower()

    def _lang_match_score(s: SubtitleStreamInfo) -> int:
        s_code = language_code(s.language) or (s.language or "").lower()
        s_title = (s.title or "").lower()
        if desired_code:
            desired_name = language_name(desired_code, "").lower()
            if s_code == desired_code or (desired_name and desired_name in s_title) or desired_code in s_title:
                return 0
            if s_code in ("und", ""):
                return 1
            return 2
        if s_code == "en" or "english" in s_title:
            return 0
        if s_code in ("und", ""):
            return 1
        return 2

    filtered.sort(
        key=lambda s: (
            _lang_match_score(s),
            0 if getattr(s, "hearing_impaired", False) else 1,
            0 if s.default else 1,
            s.index,
        )
    )
    return filtered[0]


def _format_speaker_word(word: str, *, force_title: bool) -> str:
    """Format a single word in a speaker name, preserving prefixes like Mc/O' and standard titles."""
    w = word.strip()
    if not w:
        return ""
    if re.fullmatch(r"#?\d+", w):
        return w
    upper = w.upper()
    if upper in _ABBREV_MAP:
        return _ABBREV_MAP[upper]
    if upper in _UPPER_TOKENS_KEEP:
        return upper
    if not force_title:
        return w

    low = w.lower()
    if low.startswith("mc") and len(low) > 3 and low[2].isalpha():
        return "Mc" + low[2].upper() + low[3:]
    if "'" in low and low.index("'") in (1, 2) and len(low) > low.index("'") + 1:
        apos = low.index("'")
        return low[:apos].capitalize() + "'" + low[apos + 1:].capitalize()
    if "-" in low:
        return "-".join(_format_speaker_word(part, force_title=True) for part in low.split("-") if part)
    return w.capitalize()


def normalize_sdh_speaker_name(raw: str) -> Optional[str]:
    """Validate and canonicalize an SDH speaker label, returning None for noise or non-names."""
    text = (raw or "").strip().strip("[]:").strip()
    if not text:
        return None
    # Strip parenthetical delivery notes such as "(O.S.)", "(V.O.)", "(whispering)" before trimming stray parens
    text = _DELIVERY_PARENS_RE.sub(" ", text).strip()
    text = _DELIVERY_SUFFIX_RE.sub("", text).strip()
    text = re.sub(r"\s{2,}", " ", text).strip(" ,:;-–—[]()")
    if len(text) < 2 or len(text) > 42:
        return None
    if not any(ch.isalpha() for ch in text):
        return None

    words = text.split()
    if len(words) > 4:
        return None

    low = text.lower()
    if text.upper() in _REJECT_METADATA_WORDS:
        return None
    if any(kw in low for kw in _NON_SPEAKER_KEYWORDS):
        return None
    # Reject standalone "-ing" action Gerunds such as "door closing" or "tires screeching"
    if any(w.lower().endswith("ing") and len(w) > 4 for w in words):
        return None

    letters = [ch for ch in text if ch.isalpha()]
    is_all_upper = bool(letters) and all(ch.isupper() for ch in letters)
    is_all_lower = bool(letters) and all(ch.islower() for ch in letters)
    force_title = is_all_upper or is_all_lower

    formatted = " ".join(
        p for p in (_format_speaker_word(w, force_title=force_title) for w in words) if p
    ).strip()
    return formatted if len(formatted) >= 2 else None


def infer_gender_from_sdh_name(name: str) -> str:
    """Infer grammatical speaker gender only from unambiguous titles or gendered role nouns."""
    words = [w.strip(".,!?:;'\"").lower() for w in (name or "").split() if w.strip()]
    if not words:
        return "unknown"
    first = words[0]
    first_with_dot = (name or "").split()[0].strip().lower()
    if first in _MALE_TITLE_TOKENS or first_with_dot in _MALE_TITLE_TOKENS:
        return "male"
    if first in _FEMALE_TITLE_TOKENS or first_with_dot in _FEMALE_TITLE_TOKENS:
        return "female"
    for w in words:
        if w in _MALE_ROLE_WORDS:
            return "male"
        if w in _FEMALE_ROLE_WORDS:
            return "female"
    return "unknown"


def is_glossary_worthy_speaker(name: str) -> bool:
    """Return True when an SDH speaker looks like a named character rather than an anonymous role."""
    raw = (name or "").strip()
    if not raw:
        return False
    if _NUMBERED_GENERIC_ROLE_RE.match(raw) or _PA_GENERIC_RE.match(raw):
        return False
    clean = re.sub(r"\s+#?\d+\s*$", "", raw).lower()
    if not clean:
        return False
    if clean in _GENERIC_ROLE_WORDS:
        return False
    # Single word like "Guard" or "Voice" rejected above; multi-word "Old Man" rejected above;
    # named characters like "John", "Dr. Smith", "Mr. Darcy", "Sarah Connor" return True.
    return True


def _looks_like_colon_speaker(raw_label: str) -> bool:
    """Guard against treating normal prose with a colon ('Here is why: ...') as a speaker tag."""
    cleaned = _DELIVERY_PARENS_RE.sub(" ", (raw_label or "").strip()).strip()
    if not cleaned:
        return False
    words = cleaned.split()
    if len(words) > 4:
        return False
    letters = [ch for ch in cleaned if ch.isalpha()]
    if not letters:
        return False
    if all(ch.isupper() for ch in letters):
        return True
    first_low = words[0].strip(".,'\"").lower()
    if first_low in _SENTENCE_STARTER_WORDS:
        return False
    # Require Title Case / uppercase initials on unbracketed mixed-case labels ("John:", "Dr. Smith:")
    non_num = [w for w in words if not re.fullmatch(r"#?\d+", w) and any(c.isalpha() for c in w)]
    if not non_num:
        return False
    return all(w[0].isupper() or ("\u0590" <= w[0] <= "\u05FF") for w in non_num)


def _extract_speaker_from_line(
    line: str,
) -> Optional[Tuple[str, str, str]]:
    """
    Parse one dialogue line for an SDH speaker prefix.
    Returns (canonical_name, raw_label, spoken_remainder) or None.
    """
    work = (line or "").strip()
    # Strip any leading stage-direction cue like "[sighs] JOHN: ..." before checking the speaker tag
    while True:
        m_lead = _LEADING_STAGE_TAG_RE.match(work)
        if not m_lead:
            break
        matched_span = _SDH_PARENS_SPAN.search(m_lead.group(0))
        if not matched_span:
            break
        paren_txt, brack_txt = matched_span.group(1), matched_span.group(2)
        inner = paren_txt if paren_txt is not None else (brack_txt or "")
        if _is_sdh_stage_direction(inner, is_sdh=True, is_brackets=(brack_txt is not None)):
            # Preserve any leading turn dash so caller knows it started a turn
            has_dash = bool(_LEADING_TURN_DASH_RE.match(work))
            rest = work[m_lead.end():].strip()
            work = (f"- {rest}" if has_dash and rest else rest)
        else:
            break

    m_br = _BRACKET_SPEAKER_RE.match(work)
    if m_br:
        raw_label = m_br.group(1).strip()
        spoken = m_br.group(2).strip()
        norm = normalize_sdh_speaker_name(raw_label)
        if norm and spoken:
            return norm, raw_label, spoken

    m_col = _COLON_SPEAKER_RE.match(work)
    if m_col:
        raw_label = m_col.group(1).strip()
        spoken = m_col.group(2).strip()
        if _looks_like_colon_speaker(raw_label):
            norm = normalize_sdh_speaker_name(raw_label)
            if norm and spoken:
                return norm, raw_label, spoken

    return None


def extract_sdh_speaker_turns_from_block(
    raw_text: str,
    start_time: float,
    end_time: float,
) -> List[SdhSpeakerTurn]:
    """Extract speaker-attributed turns with clean spoken text and timestamps from one subtitle block."""
    clean = _TAGS.sub("", raw_text or "").strip()
    if not clean:
        return []
    raw_lines = [ln.strip() for ln in clean.splitlines() if ln.strip() and not _PURE_MUSIC_RE.match(ln)]
    if not raw_lines:
        return []

    # Group lines into speaker turns: start a new turn on leading '-' or on a fresh speaker prefix
    grouped_turns: List[Tuple[Optional[Tuple[str, str]], List[str]]] = []
    for ln in raw_lines:
        parsed = _extract_speaker_from_line(ln)
        has_dash = bool(_LEADING_TURN_DASH_RE.match(ln))
        if parsed is not None:
            name, raw_lbl, spoken_part = parsed
            grouped_turns.append(((name, raw_lbl), [spoken_part]))
        elif has_dash or not grouped_turns:
            grouped_turns.append((None, [_LEADING_TURN_DASH_RE.sub("", ln).strip()]))
        else:
            grouped_turns[-1][1].append(ln)

    turn_texts = ["\n".join(parts).strip() for _, parts in grouped_turns]
    timings = allocate_turn_timings(float(start_time), float(max(end_time, start_time + 0.2)), turn_texts)

    out: List[SdhSpeakerTurn] = []
    for (spk_info, _parts), txt, (t_start, t_end) in zip(grouped_turns, turn_texts, timings):
        if spk_info is None:
            continue
        speaker_name, raw_lbl = spk_info
        cleaned_dialogue = clean_embedded_dialogue_text(txt, is_sdh=True, strip_speaker_labels=True)
        if not cleaned_dialogue:
            continue
        out.append(
            SdhSpeakerTurn(
                start_time=round(t_start, 3),
                end_time=round(t_end, 3),
                speaker_name=speaker_name,
                raw_label=raw_lbl,
                clean_text=cleaned_dialogue,
            )
        )
    return out


def _passes_activation_guard(turns: Sequence[SdhSpeakerTurn]) -> bool:
    """Require either >=3 attributed turns or >=2 distinct speakers across >=2 turns."""
    if not turns:
        return False
    distinct = {t.speaker_name.lower() for t in turns}
    return len(turns) >= 3 or (len(distinct) >= 2 and len(turns) >= 2)


def parse_sdh_srt_speakers(srt_content: str) -> List[SdhSpeakerTurn]:
    """Parse raw SRT content and return validated SDH speaker turns (empty if below guard)."""
    content = (srt_content or "").replace("\ufeff", "").strip()
    if not content:
        return []
    blocks = re.split(r"\r?\n\s*\r?\n", content)
    turns: List[SdhSpeakerTurn] = []
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        for i, line in enumerate(lines):
            m = _SRT_TIME.search(line)
            if not m:
                continue
            g = m.groups()
            t_start = _ts(*g[:4])
            t_end = max(_ts(*g[4:]), t_start + 0.2)
            raw_text = "\n".join(lines[i + 1:])
            if "{\\an8}" in raw_text or "\\an8" in raw_text:
                break
            turns.extend(extract_sdh_speaker_turns_from_block(raw_text, t_start, t_end))
            break

    return turns if _passes_activation_guard(turns) else []


def build_sdh_speaker_registry(
    turns: Sequence[SdhSpeakerTurn],
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Build App speaker profiles (`SPEAKER_XX`) and timeline entries from extracted SDH turns."""
    counts: Dict[str, int] = {}
    first_seen: Dict[str, Tuple[float, float]] = {}
    canonical_name: Dict[str, str] = {}

    for t in turns:
        key = t.speaker_name.lower()
        canonical_name.setdefault(key, t.speaker_name)
        counts[key] = counts.get(key, 0) + 1
        if key not in first_seen:
            first_seen[key] = (t.start_time, t.end_time)

    ordered_keys = sorted(
        counts.keys(),
        key=lambda k: (-counts[k], first_seen[k][0], k),
    )

    speakers: Dict[str, Dict[str, Any]] = {}
    key_to_sid: Dict[str, str] = {}
    for idx, key in enumerate(ordered_keys):
        sid = f"SPEAKER_{idx:02d}"
        key_to_sid[key] = sid
        cname = canonical_name[key]
        s_start, s_end = first_seen[key]
        speakers[sid] = {
            "label": cname,
            "character_name": cname,
            "color": SPEAKER_PALETTE[idx % len(SPEAKER_PALETTE)],
            "gender": infer_gender_from_sdh_name(cname),
            "confidence": "high",
            "source": "sdh",
            "utterances": counts[key],
            "sample_start": round(s_start, 3),
            "sample_end": round(s_end, 3),
        }

    timeline = [
        {
            "start": round(t.start_time, 3),
            "end": round(t.end_time, 3),
            "speaker": key_to_sid[t.speaker_name.lower()],
            "speaker_name": canonical_name[t.speaker_name.lower()],
            "text": t.clean_text,
        }
        for t in turns
    ]
    return speakers, timeline


def _token_overlap_ratio(text_a: str, text_b: str) -> float:
    toks_a = set(_WORD_TOKEN_RE.findall((text_a or "").lower()))
    toks_b = set(_WORD_TOKEN_RE.findall((text_b or "").lower()))
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / max(1, min(len(toks_a), len(toks_b)))


def _seg_get(seg: Any, field: str, default: Any = None) -> Any:
    return seg.get(field, default) if isinstance(seg, dict) else getattr(seg, field, default)


def _seg_set(seg: Any, field: str, value: Any) -> None:
    if isinstance(seg, dict):
        seg[field] = value
    else:
        setattr(seg, field, value)


_VOCATIVE_TITLE_WORDS = frozenset({
    "mr", "mrs", "ms", "dr", "sgt", "lt", "capt", "col", "gen", "prof",
    "sir", "lady", "site", "old", "young", "male", "female",
})


def _is_dual_speaker_cue(text: str) -> bool:
    """Return True when a cue contains two or more `- ` dialogue turns."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return sum(1 for ln in lines if _LEADING_TURN_DASH_RE.match(ln)) >= 2


def _ends_complete_or_interrupted(text: str) -> bool:
    """Return True when a cue ends a complete or interrupted sentence rather than running mid-clause."""
    cleaned = (text or "").rstrip().rstrip("\"'”’»)] ")
    if not cleaned:
        return True
    return cleaned[-1] in ".!?…-–—"


def _starts_with_vocative_of(cur_text: str, speaker_name: str) -> bool:
    """Return True when `cur_text` opens by addressing `speaker_name` directly (vocative)."""
    if not speaker_name or not cur_text:
        return False
    lead = cur_text.lstrip(" \t\"'“‘«([")
    if not lead:
        return False
    candidates = [speaker_name.strip()]
    for word in speaker_name.split():
        clean_w = word.strip(".,!?:;'\"")
        if len(clean_w) >= 3 and clean_w.lower() not in _VOCATIVE_TITLE_WORDS:
            candidates.append(clean_w)
    for cand in candidates:
        if not cand:
            continue
        if re.match(rf"^{re.escape(cand)}\s*[,:!?]", lead, re.IGNORECASE):
            return True
    return False


def map_sdh_speakers_to_segments(
    segments: Sequence[Any],
    sdh_timeline: Sequence[Dict[str, Any]],
    *,
    propagate_continuation: bool = True,
    max_continuation_gap: float = 2.0,
    max_continuation_hops: int = 2,
    strip_inline_labels: bool = False,
) -> int:
    """
    Map `SPEAKER_XX` labels from `sdh_timeline` onto dialogue segments using overlap + text scoring,
    followed by conservative continuation propagation onto unmarked mid-sentence continuations.
    """
    if not segments or not sdh_timeline:
        return 0

    dialogue: List[Any] = []
    for seg in segments:
        seg_type = (_seg_get(seg, "segment_type", SegmentType.DIALOGUE.value) or SegmentType.DIALOGUE.value)
        if seg_type == SegmentType.ON_SCREEN.value:
            _seg_set(seg, "speaker", None)
            continue
        dialogue.append(seg)

    dialogue.sort(key=lambda s: (float(_seg_get(s, "start_time", 0.0)), int(_seg_get(s, "index", 0))))
    sid_to_name: Dict[str, str] = {
        str(e["speaker"]): str(e.get("speaker_name") or "")
        for e in sdh_timeline
        if e.get("speaker")
    }
    hops: Dict[int, int] = {}
    mapped = 0

    for i, seg in enumerate(dialogue):
        start = float(_seg_get(seg, "start_time", 0.0))
        end = float(_seg_get(seg, "end_time", start))
        seg_text = str(_seg_get(seg, "original_text", "") or "")
        if _is_dual_speaker_cue(seg_text):
            continue

        best_sp: Optional[str] = None
        best_score = 0.0
        for entry in sdh_timeline:
            es, ee = float(entry["start"]), float(entry["end"])
            ov = min(end, ee) - max(start, es)
            if ov > 0.0:
                tok_sim = _token_overlap_ratio(seg_text, str(entry.get("text") or ""))
                score = ov * (1.0 + 2.0 * tok_sim)
                if score > best_score:
                    best_score = score
                    best_sp = str(entry["speaker"])

        if best_sp is None:
            # Nearest fallback within 0.75s when wording clearly matches
            best_dist = 0.76
            for entry in sdh_timeline:
                es, ee = float(entry["start"]), float(entry["end"])
                dist = max(0.0, es - end, start - ee)
                if dist < best_dist:
                    tok_sim = _token_overlap_ratio(seg_text, str(entry.get("text") or ""))
                    if tok_sim >= 0.35:
                        best_dist = dist
                        best_sp = str(entry["speaker"])

        if best_sp is not None:
            _seg_set(seg, "speaker", best_sp)
            hops[i] = 0
            if strip_inline_labels and seg_text:
                extracted = extract_sdh_speaker_turns_from_block(seg_text, start, end)
                if len(extracted) == 1 and extracted[0].clean_text:
                    _seg_set(seg, "original_text", extracted[0].clean_text)
            mapped += 1

    if propagate_continuation and dialogue:
        for i in range(1, len(dialogue)):
            cur = dialogue[i]
            if _seg_get(cur, "speaker"):
                continue
            prev_hops = hops.get(i - 1)
            if prev_hops is None or prev_hops >= max_continuation_hops:
                continue
            prev = dialogue[i - 1]
            prev_sp = _seg_get(prev, "speaker")
            if not prev_sp:
                continue
            cur_text = str(_seg_get(cur, "original_text", "") or "").strip()
            prev_text = str(_seg_get(prev, "original_text", "") or "").strip()
            if not prev_text or not cur_text:
                continue
            if _is_dual_speaker_cue(prev_text) or _is_dual_speaker_cue(cur_text) or _LEADING_TURN_DASH_RE.match(cur_text):
                continue
            if _ends_complete_or_interrupted(prev_text):
                continue
            gap = float(_seg_get(cur, "start_time", 0.0)) - float(_seg_get(prev, "end_time", 0.0))
            if gap < -0.5:
                continue
            allowed_gap = 3.0 if cur_text[0].islower() else max_continuation_gap
            if gap > allowed_gap:
                continue
            if _starts_with_vocative_of(cur_text, sid_to_name.get(str(prev_sp), "")):
                continue
            _seg_set(cur, "speaker", prev_sp)
            hops[i] = prev_hops + 1
            mapped += 1

    return mapped


def enrich_acoustic_speakers_with_sdh(
    segments: Sequence[Any],
    acoustic_speakers: Dict[str, Dict[str, Any]],
    sdh_turns: Sequence[SdhSpeakerTurn],
) -> int:
    """
    Bind SDH character identities onto acoustic diarization clusters by majority segment vote
    and stamp any unlabelled segments whose spans match a bound SDH turn.
    """
    if not segments or not acoustic_speakers or not sdh_turns:
        return 0

    votes: Dict[str, Dict[str, int]] = {}
    canonical: Dict[str, str] = {}
    total_per_cluster: Dict[str, int] = {}

    for seg in segments:
        if (_seg_get(seg, "segment_type", SegmentType.DIALOGUE.value) or SegmentType.DIALOGUE.value) == SegmentType.ON_SCREEN.value:
            continue
        sp = (_seg_get(seg, "speaker") or "").strip()
        if sp and sp in acoustic_speakers:
            total_per_cluster[sp] = total_per_cluster.get(sp, 0) + 1

    for seg in segments:
        if (_seg_get(seg, "segment_type", SegmentType.DIALOGUE.value) or SegmentType.DIALOGUE.value) == SegmentType.ON_SCREEN.value:
            continue
        sp = (_seg_get(seg, "speaker") or "").strip()
        if not sp or sp not in acoustic_speakers:
            continue
        start = float(_seg_get(seg, "start_time", 0.0))
        end = float(_seg_get(seg, "end_time", start))
        seg_text = str(_seg_get(seg, "original_text", "") or "")

        best_name: Optional[str] = None
        best_score = 0.0
        for turn in sdh_turns:
            ov = min(end, turn.end_time) - max(start, turn.start_time)
            if ov > 0.0:
                score = ov * (1.0 + 2.0 * _token_overlap_ratio(seg_text, turn.clean_text))
                if score > best_score:
                    best_score = score
                    best_name = turn.speaker_name
        if best_name is None:
            continue
        nkey = best_name.lower()
        canonical.setdefault(nkey, best_name)
        bucket = votes.setdefault(sp, {})
        bucket[nkey] = bucket.get(nkey, 0) + 1

    bound = 0
    for sid, counts in votes.items():
        profile = acoustic_speakers.get(sid)
        if not isinstance(profile, dict):
            continue
        total_votes = sum(counts.values())
        top_key, top_votes = max(counts.items(), key=lambda kv: kv[1])
        cluster_segs = total_per_cluster.get(sid, total_votes)
        if not ((top_votes >= 2 and top_votes / max(1, total_votes) >= 0.65) or (cluster_segs <= 2 and top_votes >= 1)):
            continue

        cname = canonical[top_key]
        profile["label"] = cname
        profile["character_name"] = cname
        profile["confidence"] = "high"
        profile["source"] = "sdh+acoustic"
        sdh_gender = infer_gender_from_sdh_name(cname)
        cur_gender = str(profile.get("gender") or "unknown").strip().lower()
        from_voice = profile.get("gender_source") == "voice"
        if sdh_gender in ("male", "female") and (cur_gender in ("", "unknown") or from_voice):
            profile["gender"] = sdh_gender
            profile.pop("gender_source", None)
        bound += 1

    # Also fill any segment missing an acoustic speaker when its span matches a bound SDH turn
    name_to_sid = {
        str(prof.get("character_name") or "").strip().lower(): sid
        for sid, prof in acoustic_speakers.items()
        if prof.get("source") == "sdh+acoustic" and prof.get("character_name")
    }
    if name_to_sid:
        for seg in segments:
            if (_seg_get(seg, "segment_type", SegmentType.DIALOGUE.value) or SegmentType.DIALOGUE.value) == SegmentType.ON_SCREEN.value:
                continue
            if _seg_get(seg, "speaker"):
                continue
            start = float(_seg_get(seg, "start_time", 0.0))
            end = float(_seg_get(seg, "end_time", start))
            seg_text = str(_seg_get(seg, "original_text", "") or "")
            best_sid: Optional[str] = None
            best_score = 0.0
            for turn in sdh_turns:
                sid = name_to_sid.get(turn.speaker_name.lower())
                if not sid:
                    continue
                ov = min(end, turn.end_time) - max(start, turn.start_time)
                if ov > 0.0:
                    score = ov * (1.0 + 2.0 * _token_overlap_ratio(seg_text, turn.clean_text))
                    if score > best_score:
                        best_score = score
                        best_sid = sid
            if best_sid:
                _seg_set(seg, "speaker", best_sid)

    return bound


def merge_sdh_speakers_into_glossary(
    glossary: Optional[Dict[str, Any]],
    speakers: Optional[Dict[str, Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """
    Ensure every glossary-worthy SDH character appears in `glossary['characters']` with `speaker_id`,
    without overwriting existing AI-translated spellings or richer character notes.
    """
    if not isinstance(speakers, dict) or not speakers:
        return glossary

    sdh_entries: List[Tuple[str, Dict[str, Any]]] = []
    for sid, prof in speakers.items():
        if not isinstance(prof, dict):
            continue
        if prof.get("source") not in ("sdh", "sdh+acoustic"):
            continue
        cname = str(prof.get("character_name") or prof.get("label") or "").strip()
        if not cname or not is_glossary_worthy_speaker(cname):
            continue
        sdh_entries.append((sid, prof))

    if not sdh_entries:
        return glossary

    out: Dict[str, Any] = {
        "summary": str((glossary or {}).get("summary") or ""),
        "characters": [dict(c) for c in ((glossary or {}).get("characters") or []) if isinstance(c, dict)],
        "terms": [dict(t) for t in ((glossary or {}).get("terms") or []) if isinstance(t, dict)],
        "register_notes": str((glossary or {}).get("register_notes") or ""),
    }
    if isinstance(glossary, dict) and "memory" in glossary:
        out["memory"] = glossary["memory"]

    chars_by_sid: Dict[str, Dict[str, Any]] = {}
    chars_by_name: Dict[str, Dict[str, Any]] = {}
    for ch in out["characters"]:
        sp_id = str(ch.get("speaker_id") or "").strip()
        if sp_id:
            chars_by_sid[sp_id] = ch
        cname = str(ch.get("name") or "").strip().lower()
        if cname and cname not in chars_by_name:
            chars_by_name[cname] = ch

    for sid, prof in sdh_entries:
        cname = str(prof.get("character_name") or prof.get("label") or "").strip()
        key = cname.lower()
        existing = chars_by_sid.get(sid) or chars_by_name.get(key)
        if existing is not None:
            if not str(existing.get("speaker_id") or "").strip():
                existing["speaker_id"] = sid
                chars_by_sid[sid] = existing
            if str(existing.get("gender") or "unknown").lower() in ("", "unknown") and prof.get("gender") in ("male", "female"):
                existing["gender"] = prof["gender"]
            continue

        entry = {
            "name": cname,
            "target_name": "",
            "gender": prof.get("gender") if prof.get("gender") in ("male", "female") else "unknown",
            "notes": "Speaker identified from embedded SDH subtitle track",
            "speaker_id": sid,
        }
        out["characters"].append(entry)
        chars_by_sid[sid] = entry
        chars_by_name[key] = entry

    return out


def extract_sdh_speakers_from_segments(
    segments: List[Dict[str, Any]],
    *,
    strip_labels: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Detect inline SDH speaker labels inside already-extracted or OCR'd dialogue segments
    (e.g., from PGS .sup tracks), build a speaker registry, stamp `speaker`, and optionally strip labels.
    """
    if not segments:
        return {}, []

    turns: List[SdhSpeakerTurn] = []
    matched_refs: List[Tuple[Dict[str, Any], SdhSpeakerTurn]] = []

    for seg in segments:
        if (seg.get("segment_type") or SegmentType.DIALOGUE.value) == SegmentType.ON_SCREEN.value:
            continue
        raw_text = str(seg.get("original_text") or "")
        extracted = extract_sdh_speaker_turns_from_block(
            raw_text,
            float(seg.get("start_time", 0.0)),
            float(seg.get("end_time", seg.get("start_time", 0.0))),
        )
        if len(extracted) == 1:
            t = extracted[0]
            turns.append(t)
            matched_refs.append((seg, t))

    if not _passes_activation_guard(turns):
        return {}, []

    speakers, timeline = build_sdh_speaker_registry(turns)
    key_to_sid = {
        str(prof.get("character_name") or "").lower(): sid
        for sid, prof in speakers.items()
    }
    for seg, turn in matched_refs:
        sid = key_to_sid.get(turn.speaker_name.lower())
        if sid:
            seg["speaker"] = sid
        if strip_labels and turn.clean_text:
            seg["original_text"] = turn.clean_text

    map_sdh_speakers_to_segments(segments, timeline, propagate_continuation=True)
    return speakers, timeline
