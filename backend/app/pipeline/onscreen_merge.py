"""
On-screen text segments: build bracketed ON_SCREEN segments, and turn the per-frame text
detections of the vision pass into timed segments (merging repeats and partial reveals,
dropping HUD/callsign labels, credits and document boilerplate).
"""
import difflib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from app.models.db_models import SegmentType
from app.pipeline.credits_detect import is_explicit_credit_text, is_stinger_narrative_card

logger = logging.getLogger(__name__)

_ONSCREEN_BUFFER = 1.0    # seconds added after the last frame a text was seen in
_ONSCREEN_MIN_DURATION = 3.0
_ONSCREEN_MAX_DURATION = 10.0
_TAG_MAX_CHARS = 6               # a lone short word ("EAGLE", "LIVE") is a HUD/callsign label, not a title
_TAG_MAX_UPPER = 12              # a lone ALL-CAPS word ("VULTURE") is a callsign even when longer
_ONE_WORD_NOISE_WORDS = frozenset({
    "ok", "okay", "alright", "fine", "good", "great", "right", "sure",
    "yes", "no", "yeah", "yep", "nope", "hey", "hi", "hello", "bye",
    "wait", "stop", "go", "run", "done", "ready", "sorry", "thanks",
    "please", "well", "hmm", "huh", "wow", "oh", "ah", "uh", "um",
    "בסדר", "טוב", "כן", "לא", "אוקיי", "היי", "ביי", "רגע", "חכה", "עצור",
})

# Lone interface/status words flashed on screens mid-action ("APPROVED", "ERROR"): kept only when
# stable across several frames with very high confidence.
_ONE_WORD_UI_STATUS_WORDS = frozenset({
    "approved", "approve", "confirmed", "confirm", "accepted", "accept", "denied", "granted",
    "access", "error", "warning", "alert", "alarm", "loading", "connecting", "connected",
    "disconnected", "locked", "unlocked", "online", "offline", "login", "logout", "password",
    "verified", "verify", "complete", "completed", "success", "failed", "failure", "pending",
    "processing", "searching", "scanning", "uploading", "downloading", "sending", "sent",
    "delivered", "calling", "incoming", "outgoing", "enter", "cancel", "submit", "select",
    "start", "pause", "record", "recording", "armed", "disarmed", "target", "match", "analyzing",
    "אישור", "מאושר", "אושר", "מאשר", "גישה", "נדחה", "שגיאה", "אזהרה", "התראה", "טוען",
    "מתחבר", "מחובר", "נעול", "סיסמה", "הושלם", "נכשל", "ממתין", "סורק", "שולח", "נשלח",
    "מתקשר", "הקלטה", "מטרה", "התאמה",
})


def format_onscreen_text(text: str) -> str:
    """'One week later...' -> '[One week later...]'; multi-line cards joined with an em dash."""
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.splitlines()]
    lines = [l.strip("[]").strip() for l in lines if l.strip("[] ")]
    return f"[{' — '.join(lines)}]" if lines else ""


def make_onscreen_segment(
    start: float,
    end: float,
    text: str,
    bracket: bool = True,
    min_duration: float = _ONSCREEN_MIN_DURATION,
) -> Dict[str, Any]:
    clean = format_onscreen_text(text) if bracket else text.strip()
    return {
        "start_time": round(start, 3),
        "end_time": round(max(end, start + min_duration), 3),
        "original_text": clean,
        "translated_text": None,
        "translation_failed": False,
        "segment_type": SegmentType.ON_SCREEN.value,
        "confidence": 1.0,
    }


@dataclass
class FrameDetection:
    time: float
    text: str
    until: Optional[float] = None  # last moment the same picture was on screen
    confidence: float = 1.0


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def _is_partial_reveal(a: str, b: str) -> bool:
    """True if one text is a mid-animation typewriter/fade-in fragment of the other
    (e.g. 'THE MESA DRI' vs 'THE MESA DRILL SITE', or 'BARD — IGATOR' vs
    'ERIK BARD — PRINCIPAL INVESTIGATOR')."""
    na, nb = _norm(a), _norm(b)
    if not na or not nb or na == nb:
        return False
    short_n, long_n = (na, nb) if len(na) <= len(nb) else (nb, na)
    if len(short_n) >= 4 and short_n in long_n:
        return True
    short_raw, long_raw = (a, b) if len(na) <= len(nb) else (b, a)
    tokens = [_norm(t) for t in re.split(r"[\s—–\-/,:;|]+", short_raw) if len(_norm(t)) >= 3]
    if len(tokens) >= 2 and sum(len(t) for t in tokens) >= 6:
        pos = 0
        for tok in tokens:
            idx = long_n.find(tok, pos)
            if idx < 0:
                return False
            pos = idx + len(tok)
        return True
    return False


def _same_text(a: str, b: str, threshold: float = 0.85) -> bool:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    return (
        na == nb
        or difflib.SequenceMatcher(None, na, nb).ratio() >= threshold
        or _is_partial_reveal(a, b)
    )


def merge_frame_detections(
    detections: Sequence[FrameDetection],
    frame_interval: float = 2.0,
    buffer: float = _ONSCREEN_BUFFER,
    min_duration: float = _ONSCREEN_MIN_DURATION,
    bracket: bool = True,
    segment_type: str = SegmentType.ON_SCREEN.value,
    drop_tags: bool = False,
    repeat_window: float = 0.0,
    file_name: str = "",
    sensitivity: int = 2,
    max_duration: Optional[float] = _ONSCREEN_MAX_DURATION,
    min_confidence: float = 0.65,
    one_word_min_confidence: float = 0.9,
    skip_end_credits: bool = True,
    credit_spans: Sequence[tuple[float, float]] = (),
) -> List[Dict[str, Any]]:
    """
    Collapse consecutive frames showing the same text into one ON_SCREEN segment:
    start = first appearance, end = last appearance (+ static run) + buffer, at least
    min_duration long, capped by `max_duration` for ON_SCREEN overlays, text in brackets.
    Slight OCR variations ("One Week Later" vs "One week later...") count as the same text.

    For narrative titles (not burned-in subtitles) `drop_tags` discards lone short words
    (HUD labels, unit callsigns, filler noise), random document boilerplate, and the show's
    own title logo, `skip_end_credits` drops credit-roll overlays, and `repeat_window` keeps
    a sign that was already shown from being repeated when the camera returns to it shortly after.
    """
    is_onscreen = segment_type == SegmentType.ON_SCREEN.value
    max_gap = frame_interval * 2.5
    groups: List[Dict[str, Any]] = []
    for det in sorted(detections, key=lambda d: d.time):
        if not det.text or not det.text.strip():
            continue
        if not re.search(r"[^\W\d_]", det.text):
            continue  # bare numbers / clocks ("151", "00:35") are not readable text
        conf = float(getattr(det, "confidence", 1.0) if getattr(det, "confidence", None) is not None else 1.0)
        if is_onscreen and conf < min_confidence:
            logger.info(f"On-screen text at {det.time:.1f}s dropped (low confidence {conf:.2f}): {det.text.strip()!r}")
            continue
        if (
            is_onscreen
            and skip_end_credits
            and not is_stinger_narrative_card(det.text)
            and (
                is_explicit_credit_text(det.text)
                or any(s - 0.5 <= det.time <= e + 0.5 for s, e in (credit_spans or ()))
            )
        ):
            logger.info(f"On-screen text at {det.time:.1f}s dropped as end-credits overlay: {det.text.strip()!r}")
            continue
        if drop_tags and (
            _is_tag(det.text, sensitivity=sensitivity)
            or _is_unwanted_onscreen(
                det.text,
                file_name=file_name,
                sensitivity=sensitivity,
                skip_end_credits=skip_end_credits,
            )
        ):
            logger.info(f"On-screen text at {det.time:.1f}s dropped as non-narrative/label: {det.text.strip()!r}")
            continue
        last_seen = max(det.time, det.until or det.time)
        match = None
        for g in reversed(groups):
            if det.time - g["last"] > max_gap:
                break  # older groups are even further away
            if _same_text(g["text"], det.text):
                match = g
                break
        if match is None:
            groups.append({
                "start": det.time,
                "last": last_seen,
                "text": det.text.strip(),
                "count": 1,
                "max_conf": conf,
            })
        else:
            match["last"] = max(match["last"], last_seen)
            match["count"] += 1
            match["max_conf"] = max(match["max_conf"], conf)
            # Keep the longest (most complete) reading of the text
            if len(det.text.strip()) > len(match["text"]):
                match["text"] = det.text.strip()

    segments = []
    shown: List[Dict[str, Any]] = []
    for idx, g in enumerate(groups):
        if drop_tags and is_onscreen:
            clean_words = g["text"].strip("[]").split()
            if len(clean_words) == 1 and not any(c.isdigit() for c in clean_words[0]):
                norm_word = _norm(clean_words[0])
                if norm_word in _ONE_WORD_NOISE_WORDS and (g["count"] == 1 or g["max_conf"] < 0.95):
                    logger.info(f"On-screen 1-word noise at {g['start']:.1f}s dropped: {g['text']!r}")
                    continue
                if norm_word in _ONE_WORD_UI_STATUS_WORDS and not (g["count"] >= 2 and g["max_conf"] >= 0.95):
                    logger.info(f"On-screen 1-word interface/status text at {g['start']:.1f}s dropped: {g['text']!r}")
                    continue
                is_single_unconfirmed = g["count"] == 1 and (g["last"] - g["start"]) < frame_interval
                if is_single_unconfirmed and g["max_conf"] < one_word_min_confidence:
                    logger.info(
                        f"Isolated 1-word overlay at {g['start']:.1f}s dropped (conf={g['max_conf']:.2f}): {g['text']!r}"
                    )
                    continue
                if g["count"] >= 2 and g["max_conf"] < 0.75:
                    logger.info(
                        f"Low-confidence 1-word overlay at {g['start']:.1f}s dropped (conf={g['max_conf']:.2f}): {g['text']!r}"
                    )
                    continue
        if repeat_window and any(
            g["start"] - p["start"] <= repeat_window and _same_text(p["text"], g["text"]) for p in shown
        ):
            logger.info(f"On-screen text at {g['start']:.1f}s already shown, not repeated: {g['text']!r}")
            continue
        shown.append(g)
        clean_len = len(re.sub(r"[\s\[\]]+", "", g["text"]))
        reading_time = max(min_duration, clean_len / 15.0) if is_onscreen else min_duration
        end = max(g["last"] + buffer, g["start"] + reading_time)
        if is_onscreen and max_duration is not None and max_duration > 0:
            end = min(end, g["start"] + max_duration)
        if is_onscreen and idx + 1 < len(groups):
            nxt_start = groups[idx + 1]["start"]
            if nxt_start > g["start"] and end > nxt_start:
                end = max(g["start"] + 0.5, nxt_start - 0.084)
        seg = make_onscreen_segment(
            g["start"],
            end,
            g["text"],
            bracket=bracket,
            min_duration=min_duration if is_onscreen else 0.5,
        )
        seg["segment_type"] = segment_type
        if seg["original_text"]:
            segments.append(seg)
    return segments


def _is_tag(text: str, sensitivity: int = 2) -> bool:
    """One short word with no digits: a HUD label or callsign rather than a title card.
    An ALL-CAPS single word ("VULTURE") is a callsign even when a bit longer; a capitalized
    one ("Siberia") may be a location title and is kept."""
    words = text.strip("[]").split()
    if len(words) != 1 or any(c.isdigit() for c in words[0]):
        return False
    bare = _norm(words[0])
    if bare in _ONE_WORD_NOISE_WORDS and sensitivity < 3:
        return True
    if sensitivity >= 3:
        return False
    if sensitivity == 2:
        return len(bare) <= 5
    if len(bare) <= _TAG_MAX_CHARS:
        return True
    return words[0].isupper() and len(bare) <= _TAG_MAX_UPPER


_DOCUMENT_BOILERPLATE = re.compile(
    r"""\b(
        arrest\s+report
      | police\s+(department|report)
      | incident\s+report
      | medical\s+(report|record)
      | autopsy\s+report
      | lab(oratory)?\s+report
      | case\s+(file|number|no\b)
      | personnel\s+file
      |search\s+warrant
      | certificate\s+of
      | department\s+of\s+justice
      | form\s+#?\d+
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)

_ALWAYS_REJECTED_KINDS = {"credits", "show_title", "background", "incidental"}
_REJECTED_KINDS = {"document", "report", "form", "credits", "show_title", "background", "incidental"}


def _series_stem_norm(file_name: str) -> str:
    """Extract normalized series/movie title stem before S01E01 / year tokens."""
    if not file_name:
        return ""
    stem = Path(file_name).stem
    m = re.split(r"[.\s_-]+(?:S\d{1,2}E\d{1,2}|\d{3,4}p|(?:19|20)\d{2})\b", stem, maxsplit=1, flags=re.IGNORECASE)
    head = m[0] if m else stem
    return _norm(head)


def _is_unwanted_onscreen(
    text: str,
    kind: str = "",
    file_name: str = "",
    sensitivity: int = 2,
    skip_end_credits: bool = True,
) -> bool:
    """
    Return True if `text` looks like random document/form boilerplate, end credits, an overly
    long document dump, or the show's own main title card rather than narrative titles,
    speaker identification chyrons, or viewer-intended messages (like phone texts).
    """
    k = (kind or "").strip().lower()
    if k in _ALWAYS_REJECTED_KINDS:
        return True
    if sensitivity <= 1:
        if k in {"document", "report", "form", "sign", "hud"}:
            return True
    elif sensitivity == 2:
        if k in {"report", "form"}:
            return True

    clean = text.strip().strip("[]").strip()
    if not clean:
        return True
    if skip_end_credits and not is_stinger_narrative_card(clean) and is_explicit_credit_text(clean):
        return True
    if sensitivity < 3 and _DOCUMENT_BOILERPLATE.search(clean):
        return True
    words = clean.split()
    if sensitivity <= 1:
        if len(words) > 14 or len(clean) > 95:
            return True
    elif sensitivity == 2:
        if len(words) > 26 or len(clean) > 180:
            return True
    else:  # Level 3 (Broad)
        if len(words) > 45 or len(clean) > 300:
            return True

    series_norm = _series_stem_norm(file_name)
    if series_norm and len(series_norm) >= 6 and _norm(clean) == series_norm:
        return True
    return False
