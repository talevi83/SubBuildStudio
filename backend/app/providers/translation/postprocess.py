"""Deterministic post-processing for subtitle translations:
- Dual-speaker dialogue hyphen preservation and repair.
- Accidental echoed speaker-label stripping.
- Source-anchored glossary normalization and cross-chunk spelling consistency.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.utils.languages import is_rtl
from app.utils.rtl_fixer import apply_rtl_fix, contains_rtl, strip_directional_marks
from app.utils.speaker_split import (
    _CENTERED_TITLE,
    _INLINE_TURN_SPLIT,
    _LEADING_DASH,
    _TRAILING_DASH_BEFORE_NL,
    _is_bracketed_line,
    _partition_items,
    _split_into_sentences,
    _strip_leading_dash,
    extract_speaker_turns,
)

_HEBREW_PREFIXES = frozenset("הובלמכש")
_HEBREW_CHAR_RE = re.compile(r"[\u0590-\u05FF]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]{1,}")
_TARGET_TOKEN_RE = re.compile(r"([\u0590-\u05FF][\"'׳״\u0590-\u05FF\-]*)")
_SENTENCE_BREAK_FALLBACK_RE = re.compile(r"(?<=[.!?…])\s+")

_SDH_BRACKET_PREFIX_RE = re.compile(r"^(\s*[-–—]?\s*)\[[^\]\n]{1,35}\]\s*:?\s*")
_SDH_COLON_PREFIX_RE = re.compile(r"^(\s*[-–—]?\s*)[A-Za-z\u0590-\u05fe]{2,20}\s*:\s*")

_COMMON_SENTENCE_STARTERS = frozenset({
    "after", "all", "and", "another", "any", "are", "because", "before", "being",
    "between", "both", "but", "come", "could", "did", "does", "don't", "dont",
    "every", "everyone", "everything", "first", "for", "from", "good", "great",
    "have", "here", "hey", "hello", "his", "her", "how", "just", "keep", "know",
    "later", "let", "like", "listen", "look", "maybe", "meanwhile", "more", "most",
    "never", "next", "nothing", "now", "okay", "only", "other", "our", "people",
    "please", "really", "right", "same", "she", "should", "since", "some",
    "someone", "something", "sorry", "still", "stop", "sure", "take", "tell",
    "thank", "thanks", "that", "their", "then", "there", "these", "they", "thing",
    "think", "this", "those", "though", "three", "through", "today", "tomorrow",
    "tonight", "under", "until", "very", "wait", "watch", "well", "what", "when",
    "where", "which", "while", "who", "why", "will", "with", "would", "yeah",
    "yes", "yesterday", "you", "your",
})

# Confusable Hebrew transliteration pairs that incur half penalty in edit distance.
_HEBREW_CONFUSABLE_PAIRS = frozenset({
    frozenset(("ט", "ת")),
    frozenset(("כ", "ק")),
    frozenset(("ך", "ק")),
    frozenset(("ס", "ש")),
    frozenset(("ב", "ו")),
    frozenset(("א", "ע")),
    frozenset(("א", "ה")),
    frozenset(("'", "׳")),
    frozenset(('"', "״")),
})

# Generic roles, quantifiers, and common words that must never drive fuzzy glossary rewrites.
_NON_NORMALIZABLE_EN_ENTITIES = frozenset({
    "all", "both", "everyone", "everybody", "someone", "anyone", "nobody",
    "man", "men", "woman", "women", "boy", "girl", "guy", "guys", "kid", "kids",
    "person", "people", "crowd", "voice", "voices", "speaker",
    "agent", "agents", "robot", "robots", "pilot", "pilots", "soldier", "soldiers",
    "guard", "guards", "officer", "officers", "driver", "drivers", "gunner",
    "host", "mercenary", "grandson", "grandfather", "grandmother",
    "doctor", "nurse", "reporter", "tech", "operator", "caller", "customer",
    "male voice", "female voice", "female reporter", "female tech",
    "man on pa", "chief of staff", "site foreman", "young man", "young woman",
    "old man", "old woman", "news anchor", "anchor", "announcer", "narrator",
})
_NUMBERED_GENERIC_ROLE_RE = re.compile(
    r"^(?:agent|soldier|officer|guard|pilot|operator|gunner|driver|man|woman|voice|cop|"
    r"tech|reporter|speaker|mercenary|air\s+force\s+operator)\s*#?\d+$",
    re.IGNORECASE,
)
_NON_NORMALIZABLE_HE_TARGETS = frozenset({
    "כולם", "כולכם", "כולכן", "שניהם", "שניכם", "שתיכן", "לעולם",
    "סוכן", "הסוכן", "רובוט", "הרובוט", "טייס", "הטייס", "חייל", "החייל",
    "שומר", "השומר", "קצין", "הקצין", "נהג", "הנהג", "איש", "האיש",
    "אישה", "האישה", "ילד", "הילד", "ילדה", "הילדה", "מנחה", "המנחה",
    "מקלען", "המקלען", "טכנאית", "הטכנאית", "כתבת", "הכתבת", "הנכד", "הסבא",
    "שכיר חרב", "שכיר החרב", "הקול הנשי", "הכרוז", "ראש הסגל", "מנהל האתר",
})
_HEBREW_CONFUSABLE_INITIALS = _HEBREW_CONFUSABLE_PAIRS | frozenset({frozenset(("ו", "ב"))})
_HEBREW_MATER_CHARS = frozenset(("י", "ו", "א", "ע", "׳", "'"))

_HEBREW_SKELETON_MAP = {
    "א": "", "ע": "", "י": "", "ו": "v",
    "ב": "v", "פ": "p", "ף": "p",
    "ג": "g", "ד": "d", "ז": "z",
    "ח": "h", "ה": "h",
    "ט": "t", "ת": "t",
    "כ": "k", "ך": "k", "ק": "k",
    "ל": "l", "מ": "m", "ם": "m",
    "נ": "n", "ן": "n",
    "ס": "s", "ש": "s",
    "צ": "c", "ץ": "c",
    "ר": "r",
}


# ---------------------------------------------------------------------
# Dual-speaker dialogue validation and repair
# ---------------------------------------------------------------------

def _dialogue_lines(text: str) -> List[str]:
    clean = strip_directional_marks(text or "").strip()
    if not clean:
        return []
    clean = _TRAILING_DASH_BEFORE_NL.sub("\n- ", clean)
    raw_lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if len(raw_lines) >= 2 and _is_bracketed_line(raw_lines[0]):
        raw_lines = raw_lines[1:]
    return raw_lines


def has_dual_speaker_lines(text: str) -> bool:
    """Return True when `text` contains at least two hyphen-marked speaker turns."""
    lines = _dialogue_lines(text)
    if len(lines) < 2:
        return False
    if all(_is_bracketed_line(ln) or _CENTERED_TITLE.match(ln) for ln in lines):
        return False
    dash_count = sum(1 for ln in lines if _LEADING_DASH.match(ln) and not _CENTERED_TITLE.match(ln))
    return dash_count >= 2


def has_preserved_dual_speakers(text: str) -> bool:
    """Return True when `text` has two separate lines each starting with a speaker dash."""
    lines = _dialogue_lines(text)
    if len(lines) < 2:
        return False
    return (
        bool(_LEADING_DASH.match(lines[0]))
        and bool(_LEADING_DASH.match(lines[1]))
        and not _CENTERED_TITLE.match(lines[0])
        and not _CENTERED_TITLE.match(lines[1])
    )


def normalize_dual_speaker_dashes(text: str) -> str:
    """Normalize leading speaker dashes on multi-line dual-speaker cues to canonical '- '."""
    clean = strip_directional_marks(text or "").strip()
    if not clean:
        return ""
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    header: Optional[str] = None
    if len(lines) >= 3 and _is_bracketed_line(lines[0]):
        header = lines[0]
        lines = lines[1:]
    if len(lines) < 2:
        return clean

    turns: List[str] = []
    for ln in lines:
        body = _strip_leading_dash(ln)
        if not body:
            continue
        if len(turns) < 2 and (_LEADING_DASH.match(ln) or len(turns) < 2):
            if len(turns) == 0 or _LEADING_DASH.match(ln) or len(lines) == 2:
                turns.append(f"- {body}")
            else:
                turns[-1] = f"{turns[-1]} {body}"
        else:
            turns[-1] = f"{turns[-1]} {body}"

    if len(turns) < 2:
        return clean
    out = turns[:2] if header is None else [header, *turns[:2]]
    return "\n".join(out)


def repair_dual_speaker_translation(source_text: str, translated_text: str) -> Tuple[str, bool]:
    """Validate and repair a translated dual-speaker cue.

    Returns `(repaired_text, used_heuristic_split)` where `used_heuristic_split` is True
    when the model collapsed both turns into a single un-hyphenated line so the caller can
    either retry with a targeted reminder or keep the deterministic fallback.
    """
    clean_trans = strip_directional_marks(translated_text or "").strip()
    if not clean_trans or not has_dual_speaker_lines(source_text):
        return clean_trans, False

    if has_preserved_dual_speakers(clean_trans):
        return normalize_dual_speaker_dashes(clean_trans), False

    lines = _dialogue_lines(clean_trans)
    # Two lines already exist (e.g. missing '-' on line 1 or both lines)
    if len(lines) >= 2:
        return normalize_dual_speaker_dashes(clean_trans), False

    # Inline speaker change in a single line (e.g. "Yes. - No.")
    inline_parts = [p.strip() for p in _INLINE_TURN_SPLIT.split(lines[0]) if p.strip()]
    if len(inline_parts) >= 2:
        t0 = _strip_leading_dash(inline_parts[0])
        t1 = _strip_leading_dash(" ".join(inline_parts[1:]))
        if t0 and t1:
            return f"- {t0}\n- {t1}", False

    # Collapsed single line with multiple sentences: partition proportionally to source turns
    sentences = _split_into_sentences(lines[0])
    if len(sentences) < 2:
        sentences = [s.strip() for s in _SENTENCE_BREAK_FALLBACK_RE.split(lines[0]) if s.strip()]
    if len(sentences) >= 2:
        _, src_turns = extract_speaker_turns(source_text)
        target_ref = src_turns[:2] if len(src_turns) >= 2 else [lines[0][: len(lines[0]) // 2], lines[0][len(lines[0]) // 2 :]]
        turns = _partition_items(sentences, target_ref)
        t0 = _strip_leading_dash(turns[0])
        t1 = _strip_leading_dash(turns[1])
        if t0 and t1:
            return f"- {t0}\n- {t1}", True

    return clean_trans, True


def enforce_dual_speaker_lines(segments: Sequence[Any]) -> int:
    """Final safety net: re-split translations that lost the `- ` turns of a dual-speaker source cue.

    Runs after every post-translation split/merge step, so a later layout pass can never silently
    drop the hyphens. Returns the number of segments repaired.
    """
    repaired_count = 0
    for seg in segments or ():
        if (_get_seg_field(seg, "segment_type") or "DIALOGUE") == "ON_SCREEN":
            continue
        orig = _get_seg_field(seg, "original_text", "") or ""
        trans = _get_seg_field(seg, "translated_text")
        if not trans or not has_dual_speaker_lines(orig) or has_preserved_dual_speakers(trans):
            continue
        repaired, _ = repair_dual_speaker_translation(orig, trans)
        if has_preserved_dual_speakers(repaired):
            _set_seg_field(seg, "translated_text", repaired)
            repaired_count += 1
    return repaired_count


# ---------------------------------------------------------------------
# Echoed speaker-label stripping
# ---------------------------------------------------------------------

def _source_has_explicit_label(source_text: str) -> bool:
    for ln in (source_text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if _SDH_BRACKET_PREFIX_RE.match(s) or _SDH_COLON_PREFIX_RE.match(s):
            return True
    return False


def strip_echoed_speaker_label(
    source_text: str,
    translated_text: str,
    *,
    speaker: Optional[str] = None,
    speaker_info: Optional[str] = None,
    glossary: Optional[Dict[str, Any]] = None,
    remove_sdh_speakers: bool = False,
) -> str:
    """Strip SDH labels or accidental echoed speaker context tags from dialogue translations."""
    clean = strip_directional_marks(translated_text or "")
    if not clean:
        return ""

    known_labels: set[str] = set()
    for raw_sp in (speaker, speaker_info):
        val = (raw_sp or "").strip()
        if not val:
            continue
        known_labels.add(val.casefold())
        # Extract SPEAKER_XX and parenthesized name from e.g. "SPEAKER_01 (Optimus, male)"
        m_id = re.match(r"^(SPEAKER_\d+)", val, re.IGNORECASE)
        if m_id:
            known_labels.add(m_id.group(1).casefold())
        m_paren = re.search(r"\(([^()]+)\)", val)
        if m_paren:
            for part in m_paren.group(1).split(","):
                p = part.strip()
                if p and p.casefold() not in {"male", "female", "unknown", "male by voice", "female by voice"}:
                    known_labels.add(p.casefold())
    if glossary:
        for ch in glossary.get("characters") or []:
            if not isinstance(ch, dict):
                continue
            for key in ("name", "target_name", "speaker_id"):
                val = str(ch.get(key) or "").strip()
                if val and len(val) >= 2:
                    known_labels.add(val.casefold())

    src_had_label = _source_has_explicit_label(source_text)
    out_lines: List[str] = []
    for line in clean.splitlines():
        s = line.strip()
        if _is_bracketed_line(s):
            out_lines.append(line)
            continue
        cleaned = line
        if remove_sdh_speakers:
            cleaned = _SDH_BRACKET_PREFIX_RE.sub(r"\1", cleaned)
            cleaned = _SDH_COLON_PREFIX_RE.sub(r"\1", cleaned)
        elif known_labels and not src_had_label:
            m_br = re.match(r"^(\s*[-–—]?\s*)\[([^\]\n]{1,35})\]\s*:?\s*(.+)$", cleaned)
            if m_br and m_br.group(2).strip().casefold() in known_labels:
                cleaned = f"{m_br.group(1)}{m_br.group(3)}"
            else:
                m_col = re.match(r"^(\s*[-–—]?\s*)([^:\n]{2,35}?)\s*:\s*(.+)$", cleaned)
                if m_col and m_col.group(2).strip().casefold() in known_labels:
                    cleaned = f"{m_col.group(1)}{m_col.group(3)}"
        out_lines.append(cleaned)
    return "\n".join(out_lines)


# ---------------------------------------------------------------------
# Glossary normalization and cross-chunk spelling consistency
# ---------------------------------------------------------------------

def _hebrew_consonant_skeleton(word: str, *, strip_plural_suffix: bool = True) -> str:
    """Normalize a Hebrew word into a rough consonant skeleton for transliteration matching."""
    w = re.sub(r"[\"'״׳\-.,!?;:()\[\]\s]+", "", word or "")
    if not w:
        return ""
    if strip_plural_suffix and len(w) >= 5 and (w.endswith("ים") or w.endswith("ות")):
        w = w[:-2]
    # Replace Hebrew affricates (צ׳ / ג׳) before letter-by-letter mapping
    w = w.replace("צ", "c")
    out: List[str] = []
    for idx, ch in enumerate(w):
        if ch == "ו":
            # Keep initial vav or doubled vav as 'v'; skip single interior mater lectionis vav
            prev_vav = idx > 0 and w[idx - 1] == "ו"
            next_vav = idx + 1 < len(w) and w[idx + 1] == "ו"
            if idx == 0 or prev_vav or next_vav:
                if not (out and out[-1] == "v"):
                    out.append("v")
            continue
        mapped = _HEBREW_SKELETON_MAP.get(ch)
        if mapped is not None:
            if mapped and not (out and out[-1] == mapped):
                out.append(mapped)
        elif ch.isalnum():
            low = ch.lower()
            if not (out and out[-1] == low):
                out.append(low)
    return "".join(out)


def _latin_to_hebrew_skeleton(word: str, *, strip_plural_s: bool = True) -> str:
    """Convert an English/Latin proper noun into the same consonant skeleton namespace."""
    w = re.sub(r"[^A-Za-z]+", "", (word or "").lower())
    if not w:
        return ""
    if strip_plural_s and len(w) >= 5 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    out: List[str] = []
    i = 0
    n = len(w)
    while i < n:
        pair = w[i : i + 2]
        if pair == "ch":
            sym = "c"
            i += 2
        elif pair == "sh":
            sym = "s"
            i += 2
        elif pair == "th":
            sym = "t"
            i += 2
        elif pair == "ph":
            sym = "p"
            i += 2
        elif pair == "ck":
            sym = "k"
            i += 2
        elif pair == "qu":
            sym = "kv"
            i += 2
        elif pair == "wh":
            sym = "v"
            i += 2
        else:
            ch = w[i]
            i += 1
            if ch in "aeiouy":
                continue
            if ch == "c":
                nxt = w[i] if i < n else ""
                sym = "s" if nxt in "eiy" else "k"
            elif ch == "j":
                sym = "g"
            elif ch == "q":
                sym = "k"
            elif ch in ("w", "b"):
                sym = "v"
            elif ch == "f":
                sym = "p"
            elif ch == "x":
                sym = "ks"
            else:
                sym = ch
        for c in sym:
            if not (out and out[-1] == c):
                out.append(c)
    return "".join(out)


def _weighted_edit_distance(a: str, b: str) -> float:
    """Levenshtein distance with reduced cost for common Hebrew transliteration variations."""
    if a == b:
        return 0.0
    la, lb = len(a), len(b)
    if la == 0:
        return float(lb)
    if lb == 0:
        return float(la)

    prev = [float(j) for j in range(lb + 1)]
    for i, ca in enumerate(a, start=1):
        ins_del_a = 0.5 if ca in _HEBREW_MATER_CHARS else 1.0
        curr = [prev[0] + ins_del_a]
        for j, cb in enumerate(b, start=1):
            ins_b = 0.5 if cb in _HEBREW_MATER_CHARS else 1.0
            if ca == cb:
                sub_cost = 0.0
            elif frozenset((ca, cb)) in _HEBREW_CONFUSABLE_PAIRS:
                sub_cost = 0.5
            else:
                sub_cost = 1.0
            curr.append(min(
                prev[j] + ins_del_a,
                curr[j - 1] + ins_b,
                prev[j - 1] + sub_cost,
            ))
        prev = curr
    return prev[-1]


_HEBREW_DOUBLE_PREFIXES = frozenset({
    "וה", "ול", "וב", "ומ", "וכ", "וש",
    "מה", "לה", "בה", "שה", "כש", "לכ", "מכ",
})


def _hebrew_prefix_candidates(token: str, *, allow_four_letter_split: bool = False) -> List[Tuple[str, str]]:
    """Return candidate `(prefix, stem)` splits for a Hebrew token (0, 1, or 2 prefix letters)."""
    cands: List[Tuple[str, str]] = [("", token)]
    min_one = 4 if allow_four_letter_split else 5
    if len(token) >= min_one and token[0] in _HEBREW_PREFIXES and _HEBREW_CHAR_RE.match(token[1]):
        cands.append((token[0], token[1:]))
    if len(token) >= 6 and token[:2] in _HEBREW_DOUBLE_PREFIXES and _HEBREW_CHAR_RE.match(token[2]):
        cands.append((token[:2], token[2:]))
    return cands


def _split_hebrew_prefix_and_stem(token: str, *, allow_four_letter_split: bool = False) -> Tuple[str, str]:
    """Return `(prefix, stem)` if `token` starts with a 1- or 2-letter Hebrew prefix."""
    min_one = 4 if allow_four_letter_split else 5
    if len(token) >= 6 and token[:2] in _HEBREW_DOUBLE_PREFIXES and _HEBREW_CHAR_RE.match(token[2]):
        return token[:2], token[2:]
    if len(token) >= min_one and token[0] in _HEBREW_PREFIXES and _HEBREW_CHAR_RE.match(token[1]):
        return token[0], token[1:]
    return "", token


def _is_hebrew_plural_form(word: str) -> bool:
    """Return True when a Hebrew word carries a standard plural suffix (excluding singular 'פריים'-like stems)."""
    w = (word or "").strip()
    if len(w) < 5:
        return False
    if w.endswith("ות"):
        return True
    if w.endswith("ים") and not w.endswith("יים"):
        return True
    return False


def _canonical_has_definite_he(src_entity: str, canonical: str) -> bool:
    """True when `canonical` starts with the Hebrew definite article `ה` rather than an `H-` root."""
    canon = (canonical or "").strip()
    if not canon.startswith("ה") or len(canon.split()[0]) < 4:
        return False
    # English names starting with H (Hound -> האונד, Harold -> הרולד, Hong Kong -> הונג קונג) keep their ה
    src_first = (src_entity or "").lstrip(" '\"-").casefold()
    return not src_first.startswith("h")


def _attach_hebrew_prefix(prefix: str, canonical: str, *, canonical_has_definite_he: bool) -> str:
    """Attach a Hebrew proclitic prefix cleanly, contracting `ב/ל/כ + ה` when needed."""
    if not prefix:
        return canonical
    if canonical_has_definite_he and canonical.startswith("ה"):
        if prefix[-1] in ("ב", "ל", "כ", "ה"):
            return f"{prefix}{canonical[1:]}"
    return f"{prefix}{canonical}"


def _initials_compatible(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a[0] == b[0]:
        return True
    return frozenset((a[0], b[0])) in _HEBREW_CONFUSABLE_INITIALS


def _is_normalizable_glossary_entry(src: str, tgt: str) -> bool:
    """Only allow verified proper nouns, acronyms, and multi-word named entities into fuzzy normalization."""
    s_clean = " ".join((src or "").strip().split())
    t_clean = " ".join((tgt or "").strip().split())
    if len(s_clean) < 3 or len(t_clean) < 3:
        return False
    if " / " in s_clean or " / " in t_clean:
        return False
    s_low = s_clean.casefold()
    if s_low in _NON_NORMALIZABLE_EN_ENTITIES or _NUMBERED_GENERIC_ROLE_RE.match(s_clean):
        return False
    if t_clean in _NON_NORMALIZABLE_HE_TARGETS:
        return False
    return True


def _source_mentions_entity(source_cf: str, entity_cf: str, *, canonical: str = "") -> bool:
    if not source_cf or not entity_cf:
        return False
    # Plural English terms (Autobots, Decepticons, Creators) must NEVER match singular English words
    entity_is_plural = (
        len(entity_cf) >= 5
        and " " not in entity_cf
        and entity_cf.endswith("s")
        and not entity_cf.endswith("ss")
        and (not canonical or _is_hebrew_plural_form(canonical.split()[-1]))
    )
    if entity_is_plural:
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(entity_cf)}(?:['’])?(?![A-Za-z0-9_])"
        return bool(re.search(pattern, source_cf))
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(entity_cf)}(?:['’]s)?(?![A-Za-z0-9_])"
    return bool(re.search(pattern, source_cf))


def _collect_glossary_pairs(glossary: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
    if not glossary:
        return []
    pairs: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for ch in glossary.get("characters") or []:
        if not isinstance(ch, dict):
            continue
        src = str(ch.get("name") or "").strip()
        tgt = str(ch.get("target_name") or "").strip()
        if _is_normalizable_glossary_entry(src, tgt) and src.casefold() not in seen:
            pairs.append((src, tgt))
            seen.add(src.casefold())
    for tm in glossary.get("terms") or []:
        if not isinstance(tm, dict):
            continue
        src = str(tm.get("source") or "").strip()
        tgt = str(tm.get("translation") or "").strip()
        if _is_normalizable_glossary_entry(src, tgt) and src.casefold() not in seen:
            pairs.append((src, tgt))
            seen.add(src.casefold())
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def _max_allowed_distance(canonical: str) -> float:
    n = len(canonical)
    if n <= 5:
        return 1.0
    if n <= 8:
        return 1.5
    return 2.0


def _skeleton_similarity(skel_a: str, skel_b: str) -> float:
    if not skel_a or not skel_b:
        return 0.0
    return difflib.SequenceMatcher(None, skel_a, skel_b).ratio()


def _replace_span(text: str, start: int, end: int, replacement: str) -> str:
    return text[:start] + replacement + text[end:]


def normalize_glossary_terms(
    source_text: str,
    translated_text: str,
    glossary: Optional[Dict[str, Any]],
    target_lang: str = "Hebrew",
) -> str:
    """Enforce canonical glossary spellings in `translated_text` when `source_text` mentions them."""
    clean = strip_directional_marks(translated_text or "")
    if not clean or not glossary:
        return clean

    pairs = _collect_glossary_pairs(glossary)
    if not pairs:
        return clean

    src_cf = strip_directional_marks(source_text or "").casefold()
    rtl_target = is_rtl(target_lang)
    out = clean

    for src_entity, canonical in pairs:
        if not _source_mentions_entity(src_cf, src_entity.casefold(), canonical=canonical):
            continue
        if canonical in out:
            continue

        canon_has_def = _canonical_has_definite_he(src_entity, canonical) if rtl_target else False
        canon_bare = canonical[1:] if canon_has_def else canonical

        # Skip when a valid prefixed/bare form of the definite canonical already appears (e.g. לזרע, לבית הלבן, באזור הארקטי)
        if canon_has_def:
            bare_pat = rf"(?<![\u0590-\u05FF])[{''.join(_HEBREW_PREFIXES)}]{{0,2}}{re.escape(canon_bare)}(?![\u0590-\u05FF])"
            if re.search(bare_pat, out):
                continue

        # 1. Replace leaked untranslated Latin entity in RTL output
        if rtl_target and _HEBREW_CHAR_RE.search(canonical) and re.fullmatch(r"[A-Za-z0-9 .'\-]+", src_entity):
            leak_re = re.compile(
                rf"(?P<pref>[{''.join(_HEBREW_PREFIXES)}]{{0,2}})-?(?<![A-Za-z0-9_]){re.escape(src_entity)}(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
            if leak_re.search(out):
                out = leak_re.sub(
                    lambda m: _attach_hebrew_prefix(m.group("pref") or "", canonical, canonical_has_definite_he=canon_has_def),
                    out,
                    count=1,
                )
                continue

        if not (_HEBREW_CHAR_RE.search(canonical) and rtl_target):
            continue

        canon_words = canonical.split()
        canon_bare_words = canon_bare.split()
        src_is_latin = bool(re.fullmatch(r"[A-Za-z0-9 .'\-]+", src_entity))
        src_skel = _latin_to_hebrew_skeleton(src_entity) if (src_is_latin and len(src_entity) >= 5) else ""
        matches = list(_TARGET_TOKEN_RE.finditer(out))
        if not matches:
            continue

        # 2. Match single-word canonical target or multi-word canonical target / transliteration window
        replaced = False
        if len(canon_words) == 1 and len(canon_bare) >= 4:
            canon_is_plural = _is_hebrew_plural_form(canon_bare)
            max_dist = min(1.5 if len(canon_bare) >= 7 else 1.0, _max_allowed_distance(canon_bare))
            best: Optional[Tuple[float, int, int, str]] = None
            for m in matches:
                tok = m.group(1)
                candidates = _hebrew_prefix_candidates(tok, allow_four_letter_split=canon_has_def)
                for cand_pref, cand_stem in candidates:
                    if len(cand_stem) < 4:
                        continue
                    # Never overwrite singular with plural or plural with singular
                    if _is_hebrew_plural_form(cand_stem) != canon_is_plural:
                        continue
                    # Never replace an indefinite noun ("סוכן", "זרע") with a definite "ה"-prefixed canonical
                    if canon_has_def and not cand_pref and cand_stem == canon_bare:
                        continue
                    # Require >= 5 chars and matching/confusable initial for edit-distance fuzzy snapping
                    if len(canon_bare) >= 5 and _initials_compatible(cand_stem, canon_bare):
                        ratio_len = min(len(cand_stem), len(canon_bare)) / float(max(len(cand_stem), len(canon_bare)))
                        if ratio_len >= 0.75:
                            dist = _weighted_edit_distance(cand_stem, canon_bare)
                            if dist <= max_dist and (best is None or dist < best[0]):
                                replacement = _attach_hebrew_prefix(
                                    cand_pref, canonical, canonical_has_definite_he=canon_has_def
                                )
                                best = (dist, m.start(), m.end(), replacement)
                    if src_skel and len(src_skel) >= 4:
                        tok_skel = _hebrew_consonant_skeleton(cand_stem)
                        if len(tok_skel) >= 4 and _skeleton_similarity(tok_skel, src_skel) >= 0.80:
                            # Score slightly higher than exact ortho drift so closer match wins
                            score = 1.6 - _skeleton_similarity(tok_skel, src_skel)
                            if best is None or score < best[0]:
                                replacement = _attach_hebrew_prefix(
                                    cand_pref, canonical, canonical_has_definite_he=canon_has_def
                                )
                                best = (score, m.start(), m.end(), replacement)
            if best is not None:
                out = _replace_span(out, best[1], best[2], best[3])
                replaced = True

        if not replaced:
            # Multi-word canonical target OR multi-word transliteration (e.g., "לאקי צ׳ארמס" -> "קמעות מזל")
            src_words_count = len(src_entity.split()) if src_is_latin else len(canon_words)
            window_sizes = sorted({len(canon_words), src_words_count} - {0, 1})
            if not window_sizes and len(canon_words) >= 2:
                window_sizes = [len(canon_words)]
            for win_n in window_sizes:
                if len(matches) < win_n:
                    continue
                for idx in range(len(matches) - win_n + 1):
                    win = matches[idx : idx + win_n]
                    # Adjacent tokens separated only by whitespace/hyphen
                    contiguous = all(
                        re.fullmatch(r"[\s\-–]+", out[win[k].end() : win[k + 1].start()])
                        for k in range(win_n - 1)
                    )
                    if not contiguous:
                        continue
                    first_tok = win[0].group(1)
                    allow_4 = canon_has_def and first_tok[1:] == canon_bare_words[0]
                    first_pref, first_stem = _split_hebrew_prefix_and_stem(first_tok, allow_four_letter_split=allow_4)
                    if canon_has_def and first_tok.startswith("ה"):
                        first_pref, first_stem = "", first_tok
                    span_parts = [first_stem] + [w.group(1) for w in win[1:]]
                    joined_stem = " ".join(span_parts)
                    matched_window = False
                    if len(canon_words) == win_n:
                        if canon_has_def:
                            if joined_stem == " ".join(canon_bare_words) and first_pref:
                                matched_window = True
                            elif (
                                first_pref
                                and len(canon_bare) >= 5
                                and _initials_compatible(first_stem, canon_bare_words[0])
                                and _weighted_edit_distance(joined_stem, " ".join(canon_bare_words)) <= min(1.5, _max_allowed_distance(canon_bare))
                            ):
                                matched_window = True
                        else:
                            dist = _weighted_edit_distance(joined_stem, canonical)
                            if dist <= min(1.5, _max_allowed_distance(canonical)) and _initials_compatible(first_stem, canon_words[0]):
                                matched_window = True
                    if not matched_window and src_skel and len(src_skel) >= 4:
                        win_skel = _hebrew_consonant_skeleton("".join(span_parts))
                        if len(win_skel) >= 4 and _skeleton_similarity(win_skel, src_skel) >= 0.80:
                            matched_window = True
                    if matched_window:
                        replacement = _attach_hebrew_prefix(
                            first_pref, canonical, canonical_has_definite_he=canon_has_def
                        )
                        out = _replace_span(out, win[0].start(), win[-1].end(), replacement)
                        replaced = True
                        break
                if replaced:
                    break

    if rtl_target:
        out = normalize_locked_transliterations(out, glossary)
    return out


def _locked_transliterations(glossary: Optional[Dict[str, Any]]) -> List[str]:
    """Single-word Hebrew glossary renderings that transliterate their Latin source (e.g. Megatron -> מגטרון)."""
    canon: List[str] = []
    for src, tgt in _collect_glossary_pairs(glossary):
        tgt_clean = tgt.strip()
        if " " in tgt_clean or len(tgt_clean) < 4 or not re.fullmatch(r"[\u0590-\u05FF\"'׳״\-]+", tgt_clean):
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z'\-]+", src.strip()):
            continue
        tgt_skel = _hebrew_consonant_skeleton(tgt_clean, strip_plural_suffix=False)
        src_skel = _latin_to_hebrew_skeleton(src, strip_plural_s=False)
        if len(tgt_skel) >= 4 and _skeleton_similarity(tgt_skel, src_skel) >= 0.8:
            canon.append(tgt_clean)
    return canon


def normalize_locked_transliterations(translated_text: str, glossary: Optional[Dict[str, Any]]) -> str:
    """Snap near-duplicate Hebrew spellings of a locked transliterated name onto the locked spelling.

    Source-independent (catches a slip even when the line never names the entity in English), but
    strict: the variant must share the full consonant skeleton with the locked spelling and differ only
    by confusable letters / matres lectionis (`מגתרון` -> `מגטרון`, `למגתרון` -> `למגטרון`).
    """
    clean = translated_text or ""
    if not clean or not glossary:
        return clean
    canonicals = _locked_transliterations(glossary)
    if not canonicals:
        return clean
    locked_set = set(canonicals)
    out = clean
    for canonical in canonicals:
        canon_skel = _hebrew_consonant_skeleton(canonical, strip_plural_suffix=False)
        hits: List[Tuple[int, int, str]] = []
        for m in _TARGET_TOKEN_RE.finditer(out):
            tok = m.group(1)
            for pref, stem in _hebrew_prefix_candidates(tok):
                if stem == canonical or stem in locked_set or len(stem) < 4:
                    if stem == canonical:
                        break
                    continue
                if _hebrew_consonant_skeleton(stem, strip_plural_suffix=False) != canon_skel:
                    continue
                if _weighted_edit_distance(stem, canonical) <= 1.0:
                    hits.append((m.start(), m.end(), f"{pref}{canonical}"))
                    break
        for start, end, repl in sorted(hits, key=lambda h: h[0], reverse=True):
            out = _replace_span(out, start, end, repl)
    return out


# ---------------------------------------------------------------------
# Acronym policy (CIA vs סי-איי-איי)
# ---------------------------------------------------------------------

_HEBREW_LETTER_NAMES: Dict[str, Tuple[str, ...]] = {
    "A": ("איי", "אי"), "B": ("בי",), "C": ("סי",), "D": ("די",), "E": ("אי",),
    "F": ("אף",), "G": ("ג'י", "ג׳י", "גי"), "H": ("אייץ'", "אייץ׳", "אייץ", "אייטש"),
    "I": ("איי", "אי"), "J": ("ג'יי", "ג׳יי", "ג'י", "ג׳י"), "K": ("קיי", "קי"), "L": ("אל",),
    "M": ("אם",), "N": ("אן",), "O": ("או",), "P": ("פי",), "Q": ("קיו",), "R": ("אר",),
    "S": ("אס",), "T": ("טי",), "U": ("יו",), "V": ("וי",), "W": ("דאבליו", "דאבל-יו"),
    "X": ("אקס",), "Y": ("וואי",), "Z": ("זי", "זד"),
}
_ACRONYM_RE = re.compile(r"(?<![A-Za-z])([A-Z]{2,5})(?![A-Za-z])")
_ACRONYM_STOPLIST = frozenset({"OK", "TV", "AM", "PM", "II", "III", "IV", "VI", "VII", "XI", "XL", "USA"})
_HEB_PREFIX_GROUP = r"(?P<pref>[הובלמכש]{0,2})"


def _spelled_acronym_re(acronym: str) -> re.Pattern:
    parts = ["(?:" + "|".join(re.escape(n) for n in sorted(_HEBREW_LETTER_NAMES[ch], key=len, reverse=True)) + ")" for ch in acronym]
    body = r"[\-\s.־]".join(parts)
    return re.compile(rf"(?<![\u0590-\u05FF]){_HEB_PREFIX_GROUP}-?(?P<form>{body})(?![\u0590-\u05FF'׳])")


def _latin_acronym_re(acronym: str) -> re.Pattern:
    return re.compile(rf"(?:(?<![\u0590-\u05FF])(?P<pref>[הובלמכש]{{1,2}})-?)?(?<![A-Za-z]){re.escape(acronym)}(?![A-Za-z])")


def _is_shouted_line(text: str) -> bool:
    letters = re.findall(r"[A-Za-z]", text or "")
    return len(letters) >= 8 and sum(1 for c in letters if c.isupper()) / len(letters) > 0.6


def _source_acronyms(text: str) -> List[str]:
    if _is_shouted_line(text):
        return []
    found = []
    for m in _ACRONYM_RE.finditer(text or ""):
        ac = m.group(1)
        if ac not in _ACRONYM_STOPLIST and all(c in _HEBREW_LETTER_NAMES for c in ac) and ac not in found:
            found.append(ac)
    return found


def _glossary_acronym_policy(acronym: str, glossary: Optional[Dict[str, Any]]) -> Optional[str]:
    for src, tgt in _collect_glossary_pairs(glossary) + [
        (str(t.get("source") or "").strip(), str(t.get("translation") or "").strip())
        for t in ((glossary or {}).get("terms") or []) if isinstance(t, dict)
    ]:
        if src == acronym and tgt:
            return tgt
    return None


def _normalize_acronyms(segments: Sequence[Any], glossary: Optional[Dict[str, Any]], apply_rtl: bool) -> set[int]:
    """Use one acronym form for the whole film: the glossary's, else the majority form."""
    by_acronym: Dict[str, List[int]] = {}
    for idx, seg in enumerate(segments):
        if not _get_seg_field(seg, "translated_text"):
            continue
        for ac in _source_acronyms(_get_seg_field(seg, "original_text", "") or ""):
            by_acronym.setdefault(ac, []).append(idx)

    updated: set[int] = set()
    for ac, idxs in by_acronym.items():
        latin_re = _latin_acronym_re(ac)
        spelled_re = _spelled_acronym_re(ac)
        counts: Counter[str] = Counter()
        first_seen: Dict[str, int] = {}
        for idx in idxs:
            trans = strip_directional_marks(_get_seg_field(segments[idx], "translated_text") or "")
            for m in latin_re.finditer(trans):
                counts["latin"] += 1
                first_seen.setdefault("latin", len(first_seen))
            for m in spelled_re.finditer(trans):
                form = m.group("form")
                counts[form] += 1
                first_seen.setdefault(form, len(first_seen))

        policy = _glossary_acronym_policy(ac, glossary)
        if policy is not None:
            canonical_kind = "latin" if policy == ac else "hebrew"
            hebrew_form = policy if canonical_kind == "hebrew" else None
        else:
            if len(counts) < 2:
                continue
            latin_n = counts.get("latin", 0)
            heb_forms = {k: v for k, v in counts.items() if k != "latin"}
            heb_n = sum(heb_forms.values())
            best_heb = max(heb_forms, key=lambda k: (heb_forms[k], -first_seen[k])) if heb_forms else None
            if latin_n > heb_n or (latin_n == heb_n and first_seen.get("latin", 99) < min(first_seen[k] for k in heb_forms)):
                canonical_kind, hebrew_form = "latin", None
            else:
                canonical_kind, hebrew_form = "hebrew", best_heb

        for idx in idxs:
            trans = strip_directional_marks(_get_seg_field(segments[idx], "translated_text") or "")
            if canonical_kind == "latin":
                fixed = spelled_re.sub(lambda m: f"{m.group('pref')}-{ac}" if m.group("pref") else ac, trans)
            else:
                fixed = latin_re.sub(lambda m: f"{m.group('pref') or ''}{hebrew_form}", trans)
                fixed = spelled_re.sub(lambda m: f"{m.group('pref')}{hebrew_form}", fixed)
            if fixed != trans:
                _set_seg_field(segments[idx], "translated_text", apply_rtl_fix(fixed) if apply_rtl else fixed)
                updated.add(idx)
    return updated


def _get_seg_field(seg: Any, key: str, default: Any = None) -> Any:
    return seg.get(key, default) if isinstance(seg, dict) else getattr(seg, key, default)


def _set_seg_field(seg: Any, key: str, value: Any) -> None:
    if isinstance(seg, dict):
        seg[key] = value
    else:
        setattr(seg, key, value)


def enforce_cross_chunk_consistency(
    segments: Sequence[Any],
    glossary: Optional[Dict[str, Any]],
    target_lang: str = "Hebrew",
    apply_rtl: bool = False,
) -> int:
    """Normalize glossary terms and recurring proper-noun transliterations across all segments."""
    if not segments:
        return 0
    rtl_target = is_rtl(target_lang)
    updated_indices: set[int] = set()

    # Pass 1: apply locked glossary normalization per segment
    if glossary:
        for idx, seg in enumerate(segments):
            orig = _get_seg_field(seg, "original_text", "") or ""
            trans = _get_seg_field(seg, "translated_text")
            if not trans:
                continue
            clean = strip_directional_marks(trans)
            fixed = normalize_glossary_terms(orig, clean, glossary, target_lang=target_lang)
            if fixed != clean:
                _set_seg_field(seg, "translated_text", apply_rtl_fix(fixed) if apply_rtl else fixed)
                updated_indices.add(idx)

    if not rtl_target:
        return len(updated_indices)

    # Pass 1b: one acronym form for the whole film (glossary policy, else majority)
    updated_indices |= _normalize_acronyms(segments, glossary, apply_rtl)

    # Pass 2: unify recurring capitalized Latin nouns not already locked in `glossary`
    glossary_sources = {src.casefold() for src, _ in _collect_glossary_pairs(glossary)}
    noun_occurrences: Dict[str, List[int]] = {}
    for idx, seg in enumerate(segments):
        orig = _get_seg_field(seg, "original_text", "") or ""
        trans = _get_seg_field(seg, "translated_text")
        if not trans:
            continue
        for m in _LATIN_WORD_RE.finditer(orig):
            w = m.group(0).strip("'-")
            if len(w) < 5 or not w[0].isupper() or w.casefold() in _COMMON_SENTENCE_STARTERS:
                continue
            if w.casefold() in glossary_sources:
                continue
            noun_occurrences.setdefault(w, []).append(idx)

    for noun, seg_idxs in noun_occurrences.items():
        if len(set(seg_idxs)) < 2:
            continue
        skel = _latin_to_hebrew_skeleton(noun)
        if len(skel) < 4:
            continue
        variants: Counter[str] = Counter()
        first_order: Dict[str, int] = {}
        matches_by_seg: Dict[int, List[Tuple[int, int, str, str]]] = {}

        for idx in seg_idxs:
            trans = strip_directional_marks(_get_seg_field(segments[idx], "translated_text") or "")
            if not contains_rtl(trans):
                continue
            for m in _TARGET_TOKEN_RE.finditer(trans):
                tok = m.group(1)
                for cand_pref, cand_stem in _hebrew_prefix_candidates(tok):
                    if len(cand_stem) < 4:
                        continue
                    tok_skel = _hebrew_consonant_skeleton(cand_stem)
                    if len(tok_skel) >= 4 and _skeleton_similarity(tok_skel, skel) >= 0.85:
                        variants[cand_stem] += 1
                        first_order.setdefault(cand_stem, len(first_order))
                        matches_by_seg.setdefault(idx, []).append((m.start(), m.end(), cand_pref, cand_stem))
                        break

        if len(variants) < 2:
            continue
        canonical = max(variants.keys(), key=lambda k: (variants[k], -first_order[k]))
        max_dist = _max_allowed_distance(canonical)

        for idx, hits in matches_by_seg.items():
            trans = strip_directional_marks(_get_seg_field(segments[idx], "translated_text") or "")
            changed = False
            # Replace right-to-left so character offsets stay valid
            for start, end, pref, stem in sorted(hits, key=lambda h: h[0], reverse=True):
                if stem == canonical:
                    continue
                if _weighted_edit_distance(stem, canonical) <= max_dist:
                    trans = _replace_span(trans, start, end, f"{pref}{canonical}")
                    changed = True
            if changed:
                _set_seg_field(segments[idx], "translated_text", apply_rtl_fix(trans) if apply_rtl else trans)
                updated_indices.add(idx)

    return len(updated_indices)


_PUNCT_NORM_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_SENTENCE_END_RE = re.compile(r"[.!?…]+(?:\s|$)")


def _norm_for_leakage(text: str) -> str:
    cleaned = _PUNCT_NORM_RE.sub(" ", strip_directional_marks(text or "")).casefold()
    return " ".join(cleaned.split())


def detect_cue_leakage_indices(
    segments: Sequence[Any],
    translation_map: Dict[int, str],
) -> set[int]:
    """Detect adjacent cue translations that strongly duplicate each other despite distinct source lines."""
    ordered = [s for s in segments if (_get_seg_field(s, "segment_type", "DIALOGUE") or "DIALOGUE") != "ON_SCREEN"]
    flagged: set[int] = set()
    for i in range(len(ordered) - 1):
        a = ordered[i]
        b = ordered[i + 1]
        idx_a = int(_get_seg_field(a, "index"))
        idx_b = int(_get_seg_field(b, "index"))
        raw_ta = (translation_map.get(idx_a) or "").strip()
        raw_tb = (translation_map.get(idx_b) or "").strip()
        if not raw_ta or not raw_tb:
            continue

        orig_a = _norm_for_leakage(_get_seg_field(a, "original_text", "") or "")
        orig_b = _norm_for_leakage(_get_seg_field(b, "original_text", "") or "")
        trans_a = _norm_for_leakage(raw_ta)
        trans_b = _norm_for_leakage(raw_tb)

        words_a = trans_a.split()
        words_b = trans_b.split()
        min_words = min(len(words_a), len(words_b))
        if min_words < 3 or min(len(trans_a), len(trans_b)) < 12:
            continue

        orig_sim = difflib.SequenceMatcher(None, orig_a, orig_b).ratio()
        if orig_sim >= 0.35:
            continue

        trans_sim = difflib.SequenceMatcher(None, trans_a, trans_b).ratio()
        overlap = len(set(words_a) & set(words_b)) / float(max(1, min_words))
        if trans_sim >= 0.70 or (min_words >= 4 and overlap >= 0.70):
            flagged.add(idx_a)
            flagged.add(idx_b)
            # Also catch an absorbed-sentence predecessor (e.g. #1650 absorbed #1651 before #1651 leaked #1652)
            if i > 0:
                prev_seg = ordered[i - 1]
                prev_idx = int(_get_seg_field(prev_seg, "index"))
                prev_orig = (_get_seg_field(prev_seg, "original_text", "") or "").strip()
                prev_trans = (translation_map.get(prev_idx) or "").strip()
                if prev_trans and len(_SENTENCE_END_RE.findall(prev_orig)) <= 1 and len(_SENTENCE_END_RE.findall(prev_trans)) >= 2:
                    flagged.add(prev_idx)
    return flagged
