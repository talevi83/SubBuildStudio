"""Creator pack: what a YouTuber needs besides the subtitles, written from the transcript.

One AI call reads the timed transcript and suggests titles, a description, hashtags, YouTube
chapters and the strongest moments for Shorts / Reels. The answer is checked against the video
before anyone sees it: chapters follow YouTube's rules (the first at 0:00, at least three, each at
least 10 seconds long) and clips are snapped to whole subtitle lines and kept between 10 and 60
seconds, so every time shown can be used as is.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

MIN_CHAPTER_SECONDS = 10.0       # YouTube ignores chapters shorter than this
MIN_CHAPTERS = 3                 # ... and needs at least three, the first at 0:00
MAX_CHAPTERS = 20
SHORT_MIN_SECONDS = 10.0
SHORT_MAX_SECONDS = 60.0
MAX_SHORTS = 5
MAX_HASHTAGS = 15
MAX_TITLES = 5
TRANSCRIPT_CHAR_BUDGET = 120_000


class _Chapter(BaseModel):
    start: float = Field(description="Start time in seconds")
    title: str


class _Short(BaseModel):
    start: float = Field(description="Start time in seconds")
    end: float = Field(description="End time in seconds")
    title: str
    hook: str = Field(default="", description="Why this moment works as a short (<= 20 words)")


class CreatorPackAI(BaseModel):
    titles: List[str] = Field(default_factory=list)
    description: str = ""
    hashtags: List[str] = Field(default_factory=list)
    chapters: List[_Chapter] = Field(default_factory=list)
    shorts: List[_Short] = Field(default_factory=list)


def fmt_time(seconds: float) -> str:
    """YouTube's chapter format: 0:00, 4:05, 1:02:03."""
    total = max(0, int(seconds))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def condensed_transcript(lines: Sequence[Dict[str, Any]], budget: int = TRANSCRIPT_CHAR_BUDGET) -> str:
    """The transcript as timed paragraphs ("[4:05] ..."), merged into longer blocks until it fits."""
    block = 15.0
    while True:
        out: List[str] = []
        start: Optional[float] = None
        words: List[str] = []
        for line in lines:
            text = " ".join(str(line.get("text") or "").split())
            if not text:
                continue
            if start is None:
                start = float(line["start"])
            words.append(text)
            if float(line["end"]) - start >= block:
                out.append(f"[{fmt_time(start)}] {' '.join(words)}")
                start, words = None, []
        if words and start is not None:
            out.append(f"[{fmt_time(start)}] {' '.join(words)}")
        text = "\n".join(out)
        if len(text) <= budget or block >= 600:
            return text[:budget]
        block *= 2


def _clean_hashtags(tags: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for tag in tags:
        word = re.sub(r"[\s#]+", "", str(tag or ""))
        word = re.sub(r"[^\w]", "", word)
        if not word or word.casefold() in seen:
            continue
        seen.add(word.casefold())
        out.append(f"#{word}")
    return out[:MAX_HASHTAGS]


def clean_chapters(chapters: Sequence[_Chapter], duration: float) -> List[Dict[str, Any]]:
    """YouTube's rules: sorted, the first at 0:00, each at least 10 s, at least three - else none."""
    points = sorted(
        ((max(0.0, float(c.start)), " ".join(c.title.split())[:100]) for c in chapters if c.title and c.title.strip()),
        key=lambda p: p[0],
    )
    points = [p for p in points if duration <= 0 or p[0] < duration - MIN_CHAPTER_SECONDS]
    if not points:
        return []
    points[0] = (0.0, points[0][1])
    kept = [points[0]]
    for start, title in points[1:]:
        if start - kept[-1][0] >= MIN_CHAPTER_SECONDS:
            kept.append((start, title))
    kept = kept[:MAX_CHAPTERS]
    if len(kept) < MIN_CHAPTERS:
        return []
    return [{"start": round(s, 2), "time": fmt_time(s), "title": t} for s, t in kept]


def clean_shorts(shorts: Sequence[_Short], lines: Sequence[Dict[str, Any]], duration: float) -> List[Dict[str, Any]]:
    """Clips start and end on whole subtitle lines and last 10-60 s."""
    if not lines:
        return []
    out: List[Dict[str, Any]] = []
    for clip in shorts:
        start, end = float(clip.start), float(clip.end)
        if end <= start:
            continue
        # The line the clip starts in (or the next one), the last line that starts before its end
        first = next((ln for ln in lines if float(ln["end"]) > start), None)
        if first is None:
            continue
        snapped_start = float(first["start"])
        inside = [ln for ln in lines if float(ln["start"]) >= snapped_start and float(ln["start"]) < end]
        if not inside:
            continue
        snapped_end = float(inside[-1]["end"])
        if snapped_end - snapped_start > SHORT_MAX_SECONDS:
            fitting = [ln for ln in inside if float(ln["end"]) - snapped_start <= SHORT_MAX_SECONDS]
            if not fitting:
                continue
            snapped_end = float(fitting[-1]["end"])
        if duration > 0:
            snapped_end = min(snapped_end, duration)
        if snapped_end - snapped_start < SHORT_MIN_SECONDS:
            continue
        if any(not (snapped_end <= o["start"] or snapped_start >= o["end"]) for o in out):
            continue  # overlaps a better clip listed earlier
        out.append({
            "start": round(snapped_start, 2),
            "end": round(snapped_end, 2),
            "time": f"{fmt_time(snapped_start)}-{fmt_time(snapped_end)}",
            "title": " ".join(clip.title.split())[:100],
            "hook": " ".join((clip.hook or "").split())[:200],
        })
        if len(out) >= MAX_SHORTS:
            break
    return out


def finalize(raw: CreatorPackAI, lines: Sequence[Dict[str, Any]], duration: float, language: str) -> Dict[str, Any]:
    chapters = clean_chapters(raw.chapters, duration)
    titles = []
    for t in raw.titles:
        title = " ".join(str(t).split())[:100]
        if title and title not in titles:
            titles.append(title)
    return {
        "language": language,
        "titles": titles[:MAX_TITLES],
        "description": (raw.description or "").strip()[:4500],
        "hashtags": _clean_hashtags(raw.hashtags),
        "chapters": chapters,
        "shorts": clean_shorts(raw.shorts, lines, duration),
    }


def description_with_chapters(pack: Dict[str, Any]) -> str:
    """The description as it is pasted into YouTube: text, chapters, hashtags."""
    parts = [pack.get("description") or ""]
    if pack.get("chapters"):
        parts.append("\n".join(f"{c['time']} {c['title']}" for c in pack["chapters"]))
    if pack.get("hashtags"):
        parts.append(" ".join(pack["hashtags"]))
    return "\n\n".join(p for p in parts if p).strip()


def to_markdown(pack: Dict[str, Any], file_name: str) -> str:
    lines = [f"# Creator pack - {file_name}", ""]
    if pack.get("titles"):
        lines += ["## Title ideas", *[f"- {t}" for t in pack["titles"]], ""]
    lines += ["## Description (with chapters)", "", description_with_chapters(pack), ""]
    if pack.get("shorts"):
        lines += ["## Moments for Shorts / Reels"]
        for s in pack["shorts"]:
            lines.append(f"- **{s['time']}** {s['title']}" + (f" - {s['hook']}" if s.get("hook") else ""))
        lines.append("")
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You are an experienced YouTube strategist and editor. From a timed video transcript you write the "
    "publishing package a creator needs. Rules:\n"
    "1. Write everything in {language}, in the creator's own voice and register; never invent facts that "
    "are not in the transcript.\n"
    "2. `titles`: 3-5 honest, specific, curiosity-raising titles under 70 characters (no clickbait lies).\n"
    "3. `description`: 2-4 short paragraphs (what the video covers, who it is for, a call to action). "
    "Do NOT put chapters or hashtags inside the description.\n"
    "4. `hashtags`: 5-12 relevant hashtags without spaces.\n"
    "5. `chapters`: the video's real topic changes, start times in seconds taken from the transcript "
    "timestamps; the first at 0; usually one every few minutes; short, descriptive titles. Return [] for "
    "a video shorter than 90 seconds.\n"
    "6. `shorts`: up to 5 self-contained moments of 15-60 seconds that work without the rest of the video "
    "(a strong opinion, a surprising fact, a punchline, a clear tip), best first, with start/end in "
    "seconds from the transcript and a one-line `hook` explaining why it works."
)


async def generate_creator_pack(
    lines: Sequence[Dict[str, Any]],
    *,
    duration: float,
    language: str,
    notes: Optional[str] = None,
    usage: Any = None,
) -> Dict[str, Any]:
    """Ask the configured analysis model (Settings -> Glossary) for the pack, then check it."""
    from app.core.user_settings import load_settings
    from app.providers.llm import call_text_json, resolve_provider_spec

    if not lines:
        raise ValueError("This project has no subtitles yet")
    app_settings = load_settings()
    cfg = app_settings.glossary if app_settings.glossary.model else app_settings.translation
    spec = resolve_provider_spec(cfg.provider, cfg.model, key_id=cfg.key_id, thinking=cfg.thinking,
                                 flex=bool(cfg.flex))
    if not spec.api_key and not spec.is_local:
        raise ValueError("No AI provider is configured")
    prompt = (
        f"Video length: {fmt_time(duration)} ({int(duration)} seconds).\n"
        + (f"Notes from the creator: {notes.strip()}\n" if notes and notes.strip() else "")
        + "\nTRANSCRIPT:\n"
        + condensed_transcript(lines)
    )
    resp = await call_text_json(
        spec,
        system_instruction=SYSTEM_PROMPT.format(language=language),
        prompt=prompt,
        schema_cls=CreatorPackAI,
        temperature=0.6,
        max_output_tokens=16384,
        usage=usage,
        stage="creator",
    )
    try:
        raw = CreatorPackAI.model_validate_json(resp.text)
    except Exception:
        raw = CreatorPackAI.model_validate(json.loads(resp.text))
    return finalize(raw, lines, duration, language)
