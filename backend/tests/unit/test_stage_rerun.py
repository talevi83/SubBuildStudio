import time
from pathlib import Path
from sqlmodel import Session, select

from app.core.database import engine
from app.models.db_models import Job, JobStatus, SegmentType, SubtitleSegmentRecord
from app.pipeline.context import PipelineContext, RawSegment, TranscribedWord
from app.pipeline.stage_rerun import (
    is_in_range,
    merge_ocr_rerun,
    merge_transcribe_rerun,
    shift_context_after_slice,
)
from app.pipeline.stages.audio_stage import _build_command
from app.pipeline.stages.ocr_stage import OnScreenTextStage


def test_shift_context_after_slice_offsets_all_timestamps():
    ctx = PipelineContext(
        job_id="job_shift",
        video_path="dummy.mp4",
        file_name="dummy.mp4",
        raw_segments=[
            RawSegment(
                index=1,
                start_time=1.25,
                end_time=3.5,
                text="Hello there",
                words=[TranscribedWord(word="Hello", start=1.25, end=1.8)],
            )
        ],
        foreign_spans=[{"start": 4.0, "end": 6.0, "read_start": 3.8, "read_end": 6.5, "cores": [(4.1, 5.9)]}],
        diarization_timeline=[{"start": 1.2, "end": 3.6, "speaker": "SPEAKER_01"}],
    )
    shift_context_after_slice(ctx, 120.0)

    assert ctx.raw_segments[0].start_time == 121.25
    assert ctx.raw_segments[0].end_time == 123.5
    assert ctx.raw_segments[0].words[0].start == 121.25
    assert ctx.raw_segments[0].words[0].end == 121.8
    assert ctx.foreign_spans[0]["start"] == 124.0
    assert ctx.foreign_spans[0]["read_start"] == 123.8
    assert ctx.foreign_spans[0]["cores"] == [(124.1, 125.9)]
    assert ctx.diarization_timeline[0]["start"] == 121.2


def test_merge_ocr_rerun_range_preserves_outside_and_replaces_in_range():
    existing = [
        {
            "id": 101,
            "index": 1,
            "start_time": 2.0,
            "end_time": 4.0,
            "original_text": "[DAY 1]",
            "translated_text": "[יום 1]",
            "segment_type": SegmentType.ON_SCREEN.value,
            "confidence": 1.0,
            "cps": 4.0,
        },
        {
            "id": 102,
            "index": 2,
            "start_time": 12.0,
            "end_time": 15.0,
            "original_text": "We just landed.",
            "translated_text": "בדיוק נחתנו.",
            "segment_type": SegmentType.DIALOGUE.value,
            "confidence": 0.95,
            "cps": 5.0,
        },
        {
            "id": 103,
            "index": 3,
            "start_time": 13.0,
            "end_time": 16.0,
            "original_text": "[OLD WRONG SIGN]",
            "translated_text": "[שלט ישן]",
            "segment_type": SegmentType.ON_SCREEN.value,
            "confidence": 1.0,
            "cps": 5.0,
        },
        {
            "id": 104,
            "index": 4,
            "start_time": 25.0,
            "end_time": 28.0,
            "original_text": "[DAY 2]",
            "translated_text": "[יום 2]",
            "segment_type": SegmentType.ON_SCREEN.value,
            "confidence": 1.0,
            "cps": 4.0,
        },
    ]
    fresh_onscreen = [
        {
            "start_time": 12.5,
            "end_time": 16.5,
            "original_text": "[BERLIN AIRPORT]",
            "segment_type": SegmentType.ON_SCREEN.value,
            "confidence": 1.0,
        }
    ]

    merged, new_indices = merge_ocr_rerun(
        existing,
        fresh_onscreen,
        foreign_ocr_segments=[],
        range_start=10.0,
        range_end=20.0,
        allow_overlap=True,
    )

    texts = [s["original_text"] for s in merged]
    assert "[DAY 1]" in texts
    assert "[DAY 2]" in texts
    assert "We just landed." in texts
    assert "[BERLIN AIRPORT]" in texts
    assert "[OLD WRONG SIGN]" not in texts

    by_text = {s["original_text"]: s for s in merged}
    assert by_text["[DAY 1]"]["id"] == 101
    assert by_text["[DAY 1]"]["translated_text"] == "[יום 1]"
    assert by_text["We just landed."]["id"] == 102
    assert by_text["We just landed."]["translated_text"] == "בדיוק נחתנו."
    assert by_text["[BERLIN AIRPORT]"]["id"] is None
    assert new_indices == [by_text["[BERLIN AIRPORT]"]["index"]]


def test_merge_transcribe_rerun_range_splices_cleanly_and_keeps_onscreen():
    existing = [
        {
            "id": 1,
            "index": 1,
            "start_time": 2.0,
            "end_time": 5.0,
            "original_text": "Keep me before",
            "translated_text": "שמור אותי לפני",
            "segment_type": SegmentType.DIALOGUE.value,
            "confidence": 0.9,
            "cps": 5.0,
        },
        {
            "id": 2,
            "index": 2,
            "start_time": 12.0,
            "end_time": 15.0,
            "original_text": "[HEADQUARTERS]",
            "translated_text": "[מפקדה]",
            "segment_type": SegmentType.ON_SCREEN.value,
            "confidence": 1.0,
            "cps": 4.0,
        },
        {
            "id": 3,
            "index": 3,
            "start_time": 13.0,
            "end_time": 16.0,
            "original_text": "Garbled line in range",
            "translated_text": "שורה משובשת",
            "segment_type": SegmentType.DIALOGUE.value,
            "confidence": 0.4,
            "cps": 6.0,
        },
        {
            "id": 4,
            "index": 4,
            "start_time": 22.0,
            "end_time": 25.0,
            "original_text": "Keep me after",
            "translated_text": "שמור אותי אחרי",
            "segment_type": SegmentType.DIALOGUE.value,
            "confidence": 0.9,
            "cps": 5.0,
        },
    ]
    fresh_spoken = [
        {
            "index": 1,
            "start_time": 11.5,
            "end_time": 14.0,
            "original_text": "Cleanly re-transcribed first part.",
            "segment_type": SegmentType.DIALOGUE.value,
            "confidence": 0.98,
            "cps": 8.0,
        },
        {
            "index": 2,
            "start_time": 15.0,
            "end_time": 18.0,
            "original_text": "Cleanly re-transcribed second part.",
            "segment_type": SegmentType.DIALOGUE.value,
            "confidence": 0.97,
            "cps": 8.0,
        },
    ]

    merged, new_indices = merge_transcribe_rerun(
        existing,
        fresh_spoken,
        range_start=10.0,
        range_end=20.0,
        allow_overlap=True,
    )

    texts = [s["original_text"] for s in merged]
    assert "Keep me before" in texts
    assert "Keep me after" in texts
    assert "[HEADQUARTERS]" in texts
    assert "Garbled line in range" not in texts
    assert "Cleanly re-transcribed first part." in texts
    assert "Cleanly re-transcribed second part." in texts
    assert len(new_indices) == 2
    assert is_in_range({"start_time": 11.5, "end_time": 14.0}, 10.0, 20.0)


def test_audio_build_command_supports_slice_flags():
    cmd = _build_command(
        "movie.mkv",
        "slice.wav",
        0,
        dialogue_mix=False,
        comms_boost=False,
        start_time=30.5,
        end_time=45.5,
    )
    ss_idx = cmd.index("-ss")
    t_idx = cmd.index("-t")
    i_idx = cmd.index("-i")
    assert ss_idx < i_idx
    assert t_idx < i_idx
    assert cmd[ss_idx + 1] == "30.500"
    assert cmd[t_idx + 1] == "15.000"


def test_select_frames_targeted_slice_keeps_non_static_frames_during_speech():
    from app.pipeline.frame_sampling import Frame, select_frames

    frames = [
        Frame(10.0, Path("10.jpg"), change=1.0),
        Frame(12.0, Path("12.jpg"), change=0.005),  # static repeat -> dropped
        Frame(14.0, Path("14.jpg"), change=0.05),   # subtle graphic during speech -> kept on targeted slice
    ]
    chosen = select_frames(frames, [(9.0, 20.0)], budget=50, targeted_slice=True)
    assert [f.time for f in chosen] == [10.0, 14.0]


def test_rerun_stage_endpoint_merges_ocr_and_supports_undo(client, monkeypatch, tmp_path):
    dummy_video = tmp_path / "sample.mp4"
    dummy_video.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    job_id = "job_rerun_ocr_1"
    with Session(engine) as session:
        job = Job(
            id=job_id,
            video_path=str(dummy_video),
            file_name="sample.mp4",
            status=JobStatus.COMPLETED,
            current_stage="COMPLETED",
            progress_percent=100.0,
            video_duration=60.0,
            detect_onscreen_text=False,
            enable_translation=True,
            target_language="Hebrew",
        )
        session.add(job)
        session.add(
            SubtitleSegmentRecord(
                job_id=job_id,
                index=1,
                start_time=2.0,
                end_time=5.0,
                original_text="Hello world",
                translated_text="שלום עולם",
                segment_type="DIALOGUE",
                confidence=0.95,
                cps=4.0,
            )
        )
        session.add(
            SubtitleSegmentRecord(
                job_id=job_id,
                index=2,
                start_time=30.0,
                end_time=34.0,
                original_text="Later line",
                translated_text="שורה מאוחרת",
                segment_type="DIALOGUE",
                confidence=0.95,
                cps=4.0,
            )
        )
        session.commit()

    async def _fake_ocr_execute(self, ctx, on_progress=None):
        assert ctx.range_start == 10.0
        assert ctx.range_end == 25.0
        assert ctx.force_vision_ocr is True
        assert ctx.scan_burned_subtitles is True
        ctx.onscreen_segments = [
            {
                "start_time": 12.0,
                "end_time": 16.0,
                "original_text": "[3 WEEKS EARLIER]",
                "segment_type": "ON_SCREEN",
                "confidence": 1.0,
            }
        ]

    monkeypatch.setattr(OnScreenTextStage, "execute", _fake_ocr_execute)

    # Reject too-short range (< 0.5s)
    bad_res = client.post(
        f"/api/jobs/{job_id}/rerun-stage",
        json={"stage": "SCANNING_ONSCREEN", "start_time": 10.0, "end_time": 10.2},
    )
    assert bad_res.status_code == 400

    # Launch valid scoped OCR re-run (without auto_translate so no LLM call is needed)
    res = client.post(
        f"/api/jobs/{job_id}/rerun-stage",
        json={
            "stage": "SCANNING_ONSCREEN",
            "start_time": 10.0,
            "end_time": 25.0,
            "scan_burned_subtitles": True,
            "auto_translate": False,
        },
    )
    assert res.status_code == 200

    # Poll briefly until background task finishes
    deadline = time.monotonic() + 5.0
    final_job = None
    while time.monotonic() < deadline:
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        data = poll.json()
        if data["status"] == "COMPLETED":
            final_job = data
            break
        time.sleep(0.05)

    assert final_job is not None
    assert final_job["detect_onscreen_text"] is True
    segs = final_job["segments"]
    assert len(segs) == 3
    assert [s["original_text"] for s in segs] == ["Hello world", "[3 WEEKS EARLIER]", "Later line"]
    assert segs[0]["translated_text"] == "שלום עולם"
    assert segs[1]["segment_type"] == "ON_SCREEN"
    assert segs[2]["translated_text"] == "שורה מאוחרת"

    # Verify edit history recorded 'rerun_stage' and 1-click Undo restores original 2 lines
    hist_res = client.get(f"/api/jobs/{job_id}/history")
    assert hist_res.status_code == 200
    entries = hist_res.json()["entries"]
    assert any(e["action"] == "rerun_stage" and e["details"].get("stage") == "SCANNING_ONSCREEN" for e in entries)

    undo_res = client.post(f"/api/jobs/{job_id}/history/undo")
    assert undo_res.status_code == 200
    undone_segs = undo_res.json()["segments"]
    assert [s["original_text"] for s in undone_segs] == ["Hello world", "Later line"]

    with Session(engine) as session:
        remaining = session.exec(select(SubtitleSegmentRecord).where(SubtitleSegmentRecord.job_id == job_id)).all()
        assert len(remaining) == 2
