"""Cancel / delete requests run on worker threads (sync endpoints); the pipeline waits on an
asyncio.Event in its own loop. Setting that event from another thread must still wake it promptly."""
from __future__ import annotations

import asyncio
import threading

import pytest

from app.pipeline.orchestrator import PipelineOrchestrator, active_pipelines

pytestmark = pytest.mark.unit


def test_cancel_from_a_worker_thread_wakes_the_waiting_pipeline():
    async def scenario():
        pipeline = PipelineOrchestrator("job_threadsafe_cancel")
        try:
            waiter = asyncio.ensure_future(pipeline.cancel_event.wait())
            await asyncio.sleep(0)  # the waiter is parked; nothing else will wake the loop

            calls = []
            original = pipeline._loop.call_soon_threadsafe

            def spy(*args, **kwargs):
                calls.append(args)
                return original(*args, **kwargs)

            pipeline._loop.call_soon_threadsafe = spy
            worker = threading.Thread(target=PipelineOrchestrator.cancel_job, args=("job_threadsafe_cancel",))
            worker.start()
            await asyncio.wait_for(waiter, timeout=2.0)
            worker.join()
            assert pipeline.cancel_flag.is_set()
            assert calls, "the event must be set through the loop, not directly from the thread"
        finally:
            active_pipelines.pop("job_threadsafe_cancel", None)

    asyncio.run(scenario())


def test_cancel_on_the_loop_itself_sets_the_event_directly():
    async def scenario():
        pipeline = PipelineOrchestrator("job_loop_cancel")
        try:
            assert PipelineOrchestrator.cancel_job("job_loop_cancel") is True
            assert pipeline.cancel_event.is_set() and pipeline.cancel_flag.is_set()
        finally:
            active_pipelines.pop("job_loop_cancel", None)

    asyncio.run(scenario())


def test_cancel_after_the_loop_closed_does_not_raise():
    async def make():
        return PipelineOrchestrator("job_closed_loop")

    pipeline = asyncio.run(make())  # asyncio.run closes the loop afterwards
    try:
        assert PipelineOrchestrator.cancel_job("job_closed_loop") is True
        assert pipeline.cancel_flag.is_set()
    finally:
        active_pipelines.pop("job_closed_loop", None)
