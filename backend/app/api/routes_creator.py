"""Creator pack for a project: titles, description, hashtags, chapters, Shorts moments."""
import json
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import Field
from sqlmodel import Session

from app.core.database import get_session
from app.core.model_catalog import UsageTracker
from app.models.db_models import Job
from app.models.schemas import RequestModel
from app.pipeline import creator_pack as cp
from app.utils.filenames import safe_basename
from app.utils.languages import language_name

router = APIRouter(prefix="/api/jobs", tags=["Creator pack"])


class CreatorPackRequest(RequestModel):
    # Write it from the translation (when there is one) or from the original lines
    use_translated: bool = True
    notes: Optional[str] = Field(default=None, max_length=500)


def _stored(job: Job) -> Optional[dict]:
    try:
        value = json.loads(job.creator_pack_json or "null")
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


@router.get("/{job_id}/creator-pack")
def get_creator_pack(job_id: str, session: Session = Depends(get_session)):
    """The last creator pack made for this project (null when there is none yet)."""
    job = session.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return _stored(job)


@router.post("/{job_id}/creator-pack")
async def make_creator_pack(job_id: str, req: CreatorPackRequest, session: Session = Depends(get_session)):
    """Write a new creator pack from the project's subtitles (one AI call) and keep it with the project."""
    from app.pipeline.orchestrator import ACTIVE_STATUSES

    job = session.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job.status in ACTIVE_STATUSES:
        raise HTTPException(status_code=409, detail="This project is still running")
    translated = req.use_translated and any(s.translated_text for s in job.segments)
    lines = [
        {"start": s.start_time, "end": s.end_time,
         "text": (s.translated_text or s.original_text) if translated else s.original_text}
        for s in job.segments
    ]
    lines = [ln for ln in lines if (ln["text"] or "").strip()]
    if not lines:
        raise HTTPException(status_code=400, detail="This project has no subtitles yet")
    language = job.target_language if translated else language_name(job.effective_source_language, "the transcript's language")
    duration = float(job.video_duration or 0) or max(float(ln["end"]) for ln in lines)

    usage = UsageTracker()
    try:
        pack = await cp.generate_creator_pack(lines, duration=duration, language=language, notes=req.notes, usage=usage)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"The AI model could not write the creator pack: {exc}")

    pack["generated_at"] = datetime.now(timezone.utc).isoformat()
    pack["from_translation"] = translated
    session.expire_all()
    job = session.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    job.creator_pack_json = json.dumps(pack, ensure_ascii=False)
    if usage.has_activity():
        total = UsageTracker()
        try:
            total.merge_dict(json.loads(job.usage_json or "null"))
        except (TypeError, ValueError):
            pass
        total.merge_dict(usage.to_dict())
        job.usage_json = json.dumps(total.to_dict())
    session.add(job)
    session.commit()
    return pack


@router.get("/{job_id}/export/creator-pack")
def download_creator_pack(job_id: str, session: Session = Depends(get_session)):
    """The creator pack as a Markdown file (titles, description with chapters and hashtags, Shorts)."""
    from app.api.routes_export import _attachment_headers

    job = session.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    pack = _stored(job)
    if not pack:
        raise HTTPException(status_code=404, detail="This project has no creator pack yet")
    from pathlib import Path

    stem = safe_basename(Path(job.file_name).stem, fallback="video")
    return Response(
        content=cp.to_markdown(pack, job.file_name).encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers=_attachment_headers(f"{stem}.creator-pack.md"),
    )
