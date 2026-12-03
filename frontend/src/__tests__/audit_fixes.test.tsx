// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, act, cleanup } from '@testing-library/react';
import { buildSearchPattern } from '../utils/textSearch';
import { findSegmentAt, isTypingTarget } from '../utils/time';
import { UpdateAvailableDialog, STARTUP_CHECK_DELAY_MS } from '../components/common/UpdateAvailableDialog';
import { useJobStore } from '../store/useJobStore';
import { api } from '../services/api';
import type { Job, SubtitleSegment } from '../types';

vi.mock('../services/api', () => ({
  api: {
    getJob: vi.fn(),
    getHistory: vi.fn(),
    updateSegment: vi.fn(),
    createJob: vi.fn(),
    getUpdateStatus: vi.fn(),
    getSystemInfo: vi.fn(),
    listJobs: vi.fn(),
  },
}));

describe('Security and reliability audit fixes', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    useJobStore.getState().disconnectWebSocket();
    useJobStore.setState({ activeJob: null, jobs: [], error: null, notice: null });
    vi.mocked(api.getHistory).mockResolvedValue({ cursor: null, can_undo: false, can_redo: false, entries: [] });
  });
  afterEach(() => {
    cleanup();
    useJobStore.getState().disconnectWebSocket();
    vi.useRealTimers();
  });

  it('blocks nested quantifier regexes and oversized patterns in buildSearchPattern', () => {
    const redos = buildSearchPattern('(a+)+$', { useRegex: true, matchCase: false, wholeWord: false });
    expect(redos.regex).toBeNull();
    expect(redos.error).toBeTruthy();

    const tooLong = buildSearchPattern('a'.repeat(205), { useRegex: true, matchCase: false, wholeWord: false });
    expect(tooLong.regex).toBeNull();
    expect(tooLong.error).toContain('too long');
  });

  it('rejects unsafe non-https URLs in UpdateAvailableDialog', async () => {
    vi.useFakeTimers();
    localStorage.clear();
    vi.mocked(api.getUpdateStatus).mockResolvedValue({
      update_available: true,
      current_version: '1.0.0',
      latest_version: '2.0.0',
      installer: 'windows',
      release_notes: 'Notes',
      release_url: 'javascript:alert(1)',
      download_url: 'javascript:alert(2)',
    } as any);

    render(<UpdateAvailableDialog />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(STARTUP_CHECK_DELAY_MS + 10);
    });
    const dl = screen.getByTestId('update-dialog-download');
    expect(dl.getAttribute('href')).toBe('https://subbuildstudio.com');
    expect(screen.queryByTestId('update-dialog-release-page')).toBeNull();
  });

  it('treats checkbox and range inputs as non-typing targets', () => {
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    const range = document.createElement('input');
    range.type = 'range';
    const text = document.createElement('input');
    text.type = 'text';
    const ta = document.createElement('textarea');

    expect(isTypingTarget(cb)).toBe(false);
    expect(isTypingTarget(range)).toBe(false);
    expect(isTypingTarget(text)).toBe(true);
    expect(isTypingTarget(ta)).toBe(true);
  });

  it('findSegmentAt matches segments longer than 30 seconds', () => {
    const segs: SubtitleSegment[] = [
      {
        id: 1,
        job_id: 'job_1',
        index: 1,
        start_time: 5,
        end_time: 65,
        original_text: 'Long title card',
        translated_text: null,
        translation_failed: false,
        segment_type: 'ON_SCREEN',
        confidence: 1,
        cps: 5,
      },
    ];
    expect(findSegmentAt(segs, 50)).toBe(0);
  });

  it('selectJob ignores stale out-of-order responses', async () => {
    let resolveA!: (job: Job) => void;
    let resolveB!: (job: Job) => void;
    vi.mocked(api.getJob)
      .mockImplementationOnce(() => new Promise<Job>((r) => { resolveA = r; }))
      .mockImplementationOnce(() => new Promise<Job>((r) => { resolveB = r; }));

    const makeJob = (id: string): Job => ({
      id,
      video_path: '',
      file_name: `${id}.mp4`,
      file_size: 100,
      is_upload: false,
      status: 'COMPLETED',
      current_stage: 'COMPLETED',
      progress_percent: 100,
      source_language: 'en',
      target_language: 'Hebrew',
      enable_translation: true,
      enable_diarization: false,
      segments: [],
      created_at: '2026-01-01T00:00:00Z',
    } as unknown as Job);

    useJobStore.setState({ activeJob: null });
    const pA = useJobStore.getState().selectJob('job_a');
    await vi.waitFor(() => {
      expect(typeof resolveA).toBe('function');
    });
    const pB = useJobStore.getState().selectJob('job_b');
    await vi.waitFor(() => {
      expect(typeof resolveB).toBe('function');
    });
    resolveB(makeJob('job_b'));
    await pB;
    resolveA(makeJob('job_a'));
    await pA;

    expect(useJobStore.getState().activeJob?.id).toBe('job_b');
  });

  it('clears gemini_api_key_override after createAndStartJob succeeds', async () => {
    vi.spyOn(useJobStore.getState(), 'connectWebSocket').mockImplementation(() => {});
    vi.mocked(api.createJob).mockResolvedValue({
      id: 'job_new',
      video_path: 'C:/video.mp4',
      file_name: 'video.mp4',
      status: 'QUEUED',
      segments: [],
    } as any);

    useJobStore.setState({
      probeResult: { file_path: 'C:/video.mp4', file_name: 'video.mp4', is_upload: false } as any,
      batchProbes: [],
      ingestMode: 'transcribe',
      pipelineConfig: {
        ...useJobStore.getState().pipelineConfig,
        gemini_api_key_override: 'AIzaSyOneOffOverride1234567890',
      },
    });

    await useJobStore.getState().createAndStartJob();
    expect(useJobStore.getState().pipelineConfig.gemini_api_key_override).toBe('');
  });
});
