"""Pause / resume the project queue.

While paused, projects that are waiting for their turn (a batch of episodes, a watch folder that
just picked up several videos) stay QUEUED instead of starting; the ones already running finish
normally. The choice is kept in storage/queue_state.json, so a queue paused before closing the app
is still paused when it starts again (and its projects are resumed only when the user says so).
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.core.private_files import write_text_atomic

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_paused: Optional[bool] = None
_event: Optional[asyncio.Event] = None  # set while the queue runs
_event_loop: Optional[asyncio.AbstractEventLoop] = None


def _state_path() -> Path:
    return settings.storage_dir / "queue_state.json"


def is_paused() -> bool:
    global _paused
    with _lock:
        if _paused is None:
            try:
                _paused = bool(json.loads(_state_path().read_text(encoding="utf-8")).get("paused"))
            except (OSError, ValueError, AttributeError):
                _paused = False
        return _paused


def _running_event() -> asyncio.Event:
    """The event for the current loop (tests and the app each run their own loop)."""
    global _event, _event_loop
    loop = asyncio.get_running_loop()
    if _event is None or _event_loop is not loop:
        _event = asyncio.Event()
        _event_loop = loop
        if not is_paused():
            _event.set()
    return _event


def set_paused(paused: bool) -> bool:
    """Pause or resume the queue (from any thread). Returns the new state."""
    global _paused
    with _lock:
        _paused = bool(paused)
        event, loop = _event, _event_loop
    try:
        write_text_atomic(_state_path(), json.dumps({"paused": bool(paused)}))
    except OSError as exc:
        logger.warning(f"Could not save the queue state: {exc}")
    if event is not None and loop is not None and not loop.is_closed():
        loop.call_soon_threadsafe(event.clear if paused else event.set)
    logger.info("Queue paused" if paused else "Queue resumed")
    return bool(paused)


async def wait_until_resumed(cancel_event: asyncio.Event) -> bool:
    """Wait while the queue is paused. False when `cancel_event` fired first."""
    running = _running_event()
    if running.is_set():
        return True
    waiter = asyncio.ensure_future(running.wait())
    cancelled = asyncio.ensure_future(cancel_event.wait())
    try:
        await asyncio.wait({waiter, cancelled}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in (waiter, cancelled):
            if not t.done():
                t.cancel()
        await asyncio.gather(waiter, cancelled, return_exceptions=True)
    return running.is_set() and not cancel_event.is_set()
