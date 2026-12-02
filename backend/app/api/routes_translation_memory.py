"""Translation memory: approved translations reused across projects (app/core/translation_memory.py)."""
from typing import Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.core import translation_memory as tm

router = APIRouter(prefix="/api/translation-memory", tags=["Translation memory"])


class MemorySettings(BaseModel):
    enabled: bool


@router.get("")
def memory_stats():
    """How many approved lines the memory holds, per language pair, and whether it is used."""
    return tm.stats()


@router.put("/settings")
def update_memory_settings(req: MemorySettings):
    tm.set_enabled(req.enabled)
    return tm.stats()


@router.delete("")
def clear_memory(target_language: Optional[str] = Query(None)):
    """Forget every approved line (or only those of one target language)."""
    return {"deleted": tm.clear(target_language), **tm.stats()}
