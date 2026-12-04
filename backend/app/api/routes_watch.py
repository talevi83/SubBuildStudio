"""Watch folders: new videos in a folder become projects automatically (app/core/watch_folders.py)."""
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.core import watch_folders as wf

router = APIRouter(prefix="/api/watch-folders", tags=["Watch folders"])


class WatchFolderCreate(BaseModel):
    path: str = Field(min_length=1, max_length=1024)
    # The Setup screen's settings for every file of this folder (no API key is kept)
    config: Dict[str, Any] = Field(default_factory=dict)
    process_existing: bool = False


class WatchFolderUpdate(BaseModel):
    enabled: Optional[bool] = None
    config: Optional[Dict[str, Any]] = None


@router.get("")
def get_watch_folders():
    return wf.folders_with_activity()


@router.post("")
def add_watch_folder(req: WatchFolderCreate):
    try:
        wf.add_folder(req.path, req.config, req.process_existing)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return wf.folders_with_activity()


@router.patch("/{folder_id}")
def update_watch_folder(folder_id: str, req: WatchFolderUpdate):
    try:
        wf.update_folder(folder_id, enabled=req.enabled, config=req.config)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return wf.folders_with_activity()


@router.delete("/{folder_id}")
def remove_watch_folder(folder_id: str):
    try:
        wf.remove_folder(folder_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return wf.folders_with_activity()


class WatchFolderRetry(BaseModel):
    file_name: str = Field(min_length=1, max_length=512)


@router.post("/{folder_id}/retry")
async def retry_watch_file(folder_id: str, req: WatchFolderRetry):
    """Try a file again whose project could not be started the first time."""
    try:
        await wf.watch_service.retry_file(folder_id, req.file_name)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return wf.folders_with_activity()
