"""A whole project as one .subbuild file: export, import, and linking a project to its video."""
import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field
from sqlmodel import Session

from app.core import project_bundle as pb
from app.core.database import get_session
from app.models.db_models import Job
from app.models.schemas import JobResponse

router = APIRouter(tags=["Projects"])


class RelinkRequest(BaseModel):
    video_path: str = Field(min_length=1, max_length=4096)


def _response(session: Session, job_id: str) -> JobResponse:
    from app.api.routes_jobs import _job_to_response

    session.expire_all()
    return _job_to_response(session.get(Job, job_id))


@router.get("/api/jobs/{job_id}/export/project")
def export_project(job_id: str):
    """The project as a .subbuild file (subtitles, history, glossary, settings - not the video)."""
    from app.api.routes_export import _attachment_headers

    try:
        data, name = pb.export_project(job_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return Response(content=data, media_type="application/octet-stream", headers=_attachment_headers(name))


@router.post("/api/projects/import", response_model=JobResponse)
async def import_project(
    file: UploadFile = File(...),
    video_path: Optional[str] = Form(None),
    session: Session = Depends(get_session),
):
    """Open a .subbuild file as a new project (linked to its video when it can be found here)."""
    data = await file.read(pb.MAX_FILE_BYTES + 1)
    try:
        job_id = await asyncio.to_thread(pb.import_project, data, video_path)
    except ValueError as exc:  # BundleError, or a video path that can't be used
        raise HTTPException(status_code=400, detail=str(exc))
    return _response(session, job_id)


@router.post("/api/jobs/{job_id}/relink", response_model=JobResponse)
async def relink_video(job_id: str, req: RelinkRequest, session: Session = Depends(get_session)):
    """Link a project to its video on this computer (after an import, or when the video moved)."""
    try:
        await asyncio.to_thread(pb.relink_video, job_id, req.video_path)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return _response(session, job_id)
