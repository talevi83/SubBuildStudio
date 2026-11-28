// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { WaveformTimeline } from '../components/studio/WaveformTimeline';
import { LivePipelineBar } from '../components/monitor/LivePipelineBar';
import { useJobStore } from '../store/useJobStore';
import { api } from '../services/api';
import type { Job } from '../types';

const makeCompletedJob = (): Job => ({
  id: 'job_rerun_ui_1',
  video_path: 'C:\\Movies\\TheFix.mkv',
  file_name: 'TheFix.mkv',
  file_size: 4096000,
  is_upload: false,
  status: 'COMPLETED',
  current_stage: 'COMPLETED',
  progress_percent: 100,
  video_duration: 120,
  audio_streams: [],
  selected_audio_stream: 0,
  whisper_model: 'medium',
  source_language: 'en',
  vad_filter: true,
  comms_boost: false,
  detect_onscreen_text: false,
  allow_onscreen_overlap: true,
  enable_translation: true,
  target_language: 'Hebrew',
  gemini_model: 'gemini-3.8-flash',
  segment_count: 2,
  failed_translation_count: 0,
  created_at: '2026-11-27T12:00:00Z',
  updated_at: '2026-11-27T12:00:00Z',
  segments: [
    {
      id: 11,
      job_id: 'job_rerun_ui_1',
      index: 1,
      start_time: 2.0,
      end_time: 4.5,
      original_text: 'Opening line',
      translated_text: 'שורת פתיחה',
      segment_type: 'DIALOGUE',
      cps: 4.2,
    },
    {
      id: 12,
      job_id: 'job_rerun_ui_1',
      index: 2,
      start_time: 40.0,
      end_time: 43.0,
      original_text: 'Second scene',
      translated_text: 'סצנה שנייה',
      segment_type: 'DIALOGUE',
      cps: 4.0,
    },
  ],
});

describe('Waveform Range Selection & Proactive Stage Re-Run UI', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    localStorage.removeItem('subbuild.waveformVisible');
    const job = makeCompletedJob();
    useJobStore.setState({
      activeJob: job,
      jobs: [job],
      waveformRange: null,
      rerunStageDialog: null,
      videoCurrentTime: 10,
      selectedSegmentIndex: null,
      savingCount: 0,
      error: null,
    });
  });

  it('marks a range via Shift+drag or Select Range mode on the waveform and launches RerunStageDialog on that slice', async () => {
    vi.spyOn(api, 'getWaveform').mockResolvedValue({
      job_id: 'job_rerun_ui_1',
      peaks_per_second: 50,
      duration: 120,
      peaks: Array.from({ length: 600 }, () => 0.5),
    });

    const rerunSpy = vi.spyOn(api, 'rerunStage').mockImplementation(async (_jobId, opts) => ({
      ...makeCompletedJob(),
      status: opts.stage === 'SCANNING_ONSCREEN' ? 'SCANNING_ONSCREEN' : 'EXTRACTING_AUDIO',
      current_stage: opts.stage,
      progress_percent: 0,
    }));
    vi.spyOn(useJobStore.getState(), 'connectWebSocket').mockImplementation(() => {});

    const onSeek = vi.fn();
    const view = render(
      <div>
        <LivePipelineBar />
        <WaveformTimeline jobId="job_rerun_ui_1" currentTime={4.0} duration={120} onSeek={onSeek} />
      </div>
    );

    await waitFor(() => {
      expect(api.getWaveform).toHaveBeenCalledWith('job_rerun_ui_1');
    });

    const canvas = view.getByTestId('waveform-canvas') as HTMLCanvasElement;
    // currentTime=4.0, windowSec=15 => viewStart=0, viewEnd=15; width=600 => 40 px/sec
    vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 600,
      height: 88,
      right: 600,
      bottom: 88,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });

    // Shift + drag from x=200 (5.0s) to x=480 (12.0s)
    fireEvent.pointerDown(canvas, { button: 0, pointerId: 10, clientX: 200, clientY: 50, shiftKey: true });
    fireEvent.pointerMove(canvas, { button: 0, pointerId: 10, clientX: 480, clientY: 50, shiftKey: true });
    fireEvent.pointerUp(canvas, { button: 0, pointerId: 10, clientX: 480, clientY: 50, shiftKey: true });

    expect(useJobStore.getState().waveformRange).toEqual({ start: 5, end: 12 });
    expect(view.getByTestId('waveform-range-bar')).toBeTruthy();

    // Click "Run stage on range…" directly from the waveform range bar
    fireEvent.click(view.getByTestId('waveform-run-stage-range'));
    expect(view.getByTestId('rerun-stage-dialog')).toBeTruthy();

    // Default stage is SCANNING_ONSCREEN and scope is pre-selected to 'range' (00:05 – 00:12)
    const startInput = view.getByTestId('rerun-range-start-input') as HTMLInputElement;
    const endInput = view.getByTestId('rerun-range-end-input') as HTMLInputElement;
    expect(startInput.value).toBe('00:05');
    expect(endInput.value).toBe('00:12');

    // Submit the stage re-run
    fireEvent.click(view.getByTestId('rerun-stage-submit'));

    await waitFor(() => {
      expect(rerunSpy).toHaveBeenCalledTimes(1);
    });
    expect(rerunSpy).toHaveBeenCalledWith(
      'job_rerun_ui_1',
      expect.objectContaining({
        stage: 'SCANNING_ONSCREEN',
        start_time: 5,
        end_time: 12,
        force_vision: true,
      })
    );
  });

  it('supports [ IN / OUT ] playhead range buttons and clicking a stage pill in LivePipelineBar', async () => {
    vi.spyOn(api, 'getWaveform').mockResolvedValue({
      job_id: 'job_rerun_ui_1',
      peaks_per_second: 50,
      duration: 120,
      peaks: Array.from({ length: 600 }, () => 0.3),
    });

    const onSeek = vi.fn();
    const view = render(
      <div>
        <LivePipelineBar />
        <WaveformTimeline jobId="job_rerun_ui_1" currentTime={25.0} duration={120} onSeek={onSeek} />
      </div>
    );

    // Click "[ IN" at currentTime=25s => sets [25, 55]
    fireEvent.click(view.getByTestId('waveform-range-set-in'));
    expect(useJobStore.getState().waveformRange).toEqual({ start: 25, end: 55 });

    // Click TRANSCRIBING pill in LivePipelineBar => opens dialog on TRANSCRIBING with range scope active
    fireEvent.click(view.getByTestId('pipeline-stage-TRANSCRIBING'));
    expect(view.getByTestId('rerun-stage-dialog')).toBeTruthy();
    expect(useJobStore.getState().rerunStageDialog?.stage).toBe('TRANSCRIBING');

    // Clear range via clear button
    fireEvent.click(view.getByTestId('waveform-range-clear'));
    expect(useJobStore.getState().waveformRange).toBeNull();
  });
});
