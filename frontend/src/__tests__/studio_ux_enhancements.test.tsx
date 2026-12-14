// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, fireEvent, cleanup, waitFor } from '@testing-library/react';
import { VideoSyncPlayer } from '../components/studio/VideoSyncPlayer';
import { SubtitleTable } from '../components/studio/SubtitleTable';
import { Sidebar } from '../components/layout/Sidebar';
import { LivePipelineBar } from '../components/monitor/LivePipelineBar';
import { App } from '../App';
import { api } from '../services/api';
import { useJobStore } from '../store/useJobStore';
import { useSettingsStore } from '../store/useSettingsStore';
import { useUiStore, DEFAULT_STUDIO_SPLIT_RATIO } from '../store/useUiStore';
import type { AppSettings, Job, SubtitleSegment, SystemInfo } from '../types';

const sysInfo: SystemInfo = {
  is_gemini_configured: true,
  is_ai_configured: true,
  gemini_model: 'gemini-3-flash-preview',
  gemini_models: ['gemini-3-flash-preview'],
  whisper_models: ['medium'],
  whisper_default_model: 'medium',
  max_cps_warning: 20,
  hardware: {
    cuda_available: false,
    device_count: 0,
    cpu_count: 8,
    recommended_device: 'cpu',
    recommended_compute_type: 'int8',
  },
};

function makeSegment(id: number, overrides: Partial<SubtitleSegment> = {}): SubtitleSegment {
  return {
    id,
    job_id: 'job_ux',
    index: id,
    start_time: (id - 1) * 3,
    end_time: (id - 1) * 3 + 2,
    original_text: `Line ${id}`,
    translated_text: `שורה ${id}`,
    translation_failed: false,
    segment_type: 'DIALOGUE',
    confidence: 0.95,
    cps: 10,
    ...overrides,
  };
}

function makeJob(overrides: Partial<Job> = {}): Job {
  return {
    id: 'job_ux',
    video_path: 'C:/Videos/Episode.mp4',
    file_name: 'Episode.mp4',
    file_size: 4096,
    is_upload: false,
    video_available: true,
    status: 'COMPLETED',
    current_stage: 'COMPLETED',
    progress_percent: 100,
    video_duration: 60,
    audio_streams: [],
    selected_audio_stream: 0,
    whisper_model: 'medium',
    source_language: 'en',
    detected_language: 'en',
    vad_filter: true,
    comms_boost: false,
    detect_onscreen_text: false,
    enable_translation: true,
    target_language: 'Hebrew',
    gemini_model: 'gemini-3-flash-preview',
    segment_count: 3,
    failed_translation_count: 0,
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
    segments: [makeSegment(1), makeSegment(2), makeSegment(3)],
    ...overrides,
  } as Job;
}

describe('Studio UX enhancements', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    localStorage.clear();
    useUiStore.setState({
      language: 'en',
      theme: 'dark',
      view: 'studio',
      shortcutsOpen: false,
      studioSplitRatio: DEFAULT_STUDIO_SPLIT_RATIO,
    });
    useSettingsStore.setState({
      settings: null,
      catalog: [],
      providers: {},
      keys: [],
      pricingChecked: '',
      pricingSource: '',
      loaded: false,
      refreshing: false,
      error: null,
    });
    useJobStore.getState().disconnectWebSocket();
    useJobStore.setState({
      systemInfo: sysInfo,
      jobs: [],
      activeJob: null,
      selectedSegmentIndex: null,
      problemFilter: 'NONE',
      speakerFilter: 'ALL',
    });
    vi.spyOn(api, 'getHistory').mockResolvedValue({ cursor: null, can_undo: false, can_redo: false, entries: [] });
    vi.spyOn(api, 'getWaveform').mockResolvedValue({ job_id: 'job_ux', peaks_per_second: 50, duration: 60, peaks: [0.2] });
    vi.spyOn(useJobStore.getState(), 'connectWebSocket').mockImplementation(() => {});
  });

  afterEach(() => {
    useJobStore.getState().disconnectWebSocket();
    cleanup();
  });

  it('cycles playback speed, toggles mute/volume, and loops the active subtitle on L', () => {
    const job = makeJob();
    useJobStore.setState({ activeJob: job, selectedSegmentIndex: 1 });
    vi.spyOn(api, 'getWaveform').mockResolvedValue({ job_id: job.id, peaks_per_second: 50, duration: 60, peaks: [0.2] });

    const { container } = render(<VideoSyncPlayer />);
    const video = container.querySelector('video') as HTMLVideoElement;
    expect(video).toBeTruthy();

    const forward3Btn = screen.getByTestId('player-forward3-btn');
    fireEvent.click(forward3Btn);
    expect(video.currentTime).toBe(3);

    const speedBtn = screen.getByTestId('player-speed-btn');
    expect(speedBtn.textContent).toBe('1×');
    fireEvent.click(speedBtn);
    expect(speedBtn.textContent).toBe('1.25×');
    expect(video.playbackRate).toBe(1.25);

    const muteBtn = screen.getByTestId('player-mute-btn');
    fireEvent.click(muteBtn);
    expect(video.muted).toBe(true);

    const volumeSlider = screen.getByTestId('player-volume-slider') as HTMLInputElement;
    fireEvent.change(volumeSlider, { target: { value: '0.5' } });
    expect(video.volume).toBe(0.5);
    expect(video.muted).toBe(false);

    const loopBtn = screen.getByTestId('player-loop-btn');
    expect(loopBtn.getAttribute('aria-pressed')).toBe('false');
    fireEvent.keyDown(window, { code: 'KeyL', key: 'l' });
    expect(loopBtn.getAttribute('aria-pressed')).toBe('true');

    // Passing end_time (2.0) while loop is active seeks back to start_time (0)
    video.currentTime = 2.2;
    fireEvent.timeUpdate(video);
    expect(video.currentTime).toBe(0);
  });

  it('shows live per-line CPL indicator on focus and flags >42c or >2-line overflow', () => {
    const longText = 'A'.repeat(45);
    const job = makeJob({
      segments: [makeSegment(1, { translated_text: longText }), makeSegment(2, { translated_text: 'Short' })],
    });
    useJobStore.setState({ activeJob: job });

    render(<SubtitleTable />);
    // Overflow row displays CPL badge immediately even without focus
    const badges = screen.getAllByTestId('cpl-indicator');
    expect(badges).toHaveLength(1);
    expect(badges[0].textContent).toBe('45');

    // Focusing a normal line reveals its CPL counter
    const textareas = document.querySelectorAll('tbody textarea');
    fireEvent.focus(textareas[3]); // translated cell of row 2 ('Short')
    expect(screen.getAllByTestId('cpl-indicator').some((el) => el.textContent === '5')).toBe(true);

    // >2 lines triggers line-count indicator
    fireEvent.change(textareas[3], { target: { value: 'L1\nL2\nL3' } });
    expect(screen.getAllByTestId('cpl-indicator').some((el) => el.textContent?.includes('3L'))).toBe(true);
  });

  it('allows setting Speaking To via interactive popover and triggering row re-translate', async () => {
    const job = makeJob({
      segments: [
        makeSegment(1, {
          addressee: { gender: 'unknown', number: 'unknown', confidence: 0, source: 'unresolved' },
        }),
      ],
    });
    useJobStore.setState({ activeJob: job });
    const updatedSeg = {
      ...job.segments[0],
      addressee: { gender: 'female' as const, number: 'singular' as const, confidence: 1, source: 'manual' as const, locked: true },
    };
    const updateSpy = vi.spyOn(api, 'updateSegment').mockResolvedValue(updatedSeg);
    vi.spyOn(api, 'getJob').mockResolvedValue({ ...job, segments: [updatedSeg] });
    const retranslateSpy = vi.spyOn(api, 'retranslate').mockResolvedValue({ ...job, status: 'TRANSLATING' });

    render(<SubtitleTable />);
    fireEvent.click(screen.getByTestId('segment-addressee-pill'));
    expect(screen.getByTestId('addressee-popover')).toBeTruthy();
    expect(updateSpy).not.toHaveBeenCalled();

    fireEvent.click(screen.getByTestId('addressee-pick-female'));
    await waitFor(() => {
      expect(updateSpy).toHaveBeenCalledWith('job_ux', 1, { addressee_gender: 'female' });
    });

    // Re-open popover and click Re-translate line
    fireEvent.click(screen.getByTestId('segment-addressee-pill'));
    fireEvent.click(screen.getByTestId('addressee-retranslate-btn'));
    await waitFor(() => {
      expect(retranslateSpy).toHaveBeenCalledWith('job_ux', expect.objectContaining({ segment_ids: [1], addressee_gender: 'female' }));
    });
  });

  it('persists studio split ratio and supports keyboard resize and double-click reset', () => {
    const job = makeJob();
    useJobStore.setState({ jobs: [job], activeJob: job });
    vi.spyOn(api, 'listJobs').mockResolvedValue([job]);
    vi.spyOn(api, 'getSystemInfo').mockResolvedValue(sysInfo);
    vi.spyOn(api, 'getUpdateStatus').mockResolvedValue({ update_available: false } as any);
    vi.spyOn(api, 'getSettings').mockResolvedValue({
      settings: {
        translation: { provider: 'google', model: 'gemini-3-flash-preview', thinking: 'default' },
        glossary: { provider: 'google', model: 'gemini-3-flash-preview', thinking: 'default' },
        vision: { provider: 'google', model: 'gemini-3-flash-preview', thinking: 'default' },
        vision_media_resolution: 'medium',
      } satisfies AppSettings,
      catalog: [],
      providers: {},
      keys: [],
      pricing_checked: '',
      pricing_source: '',
    });
    vi.spyOn(api, 'getWaveform').mockResolvedValue({ job_id: job.id, peaks_per_second: 50, duration: 60, peaks: [0.1] });
    vi.spyOn(api, 'getHistory').mockResolvedValue({ cursor: null, can_undo: false, can_redo: false, entries: [] });

    render(<App />);
    const handle = screen.getByTestId('studio-split-handle');
    fireEvent.keyDown(handle, { key: 'ArrowRight' });
    const expectedExpanded = Number((DEFAULT_STUDIO_SPLIT_RATIO + 0.02).toFixed(3));
    expect(useUiStore.getState().studioSplitRatio).toBeCloseTo(expectedExpanded, 3);
    expect(JSON.parse(localStorage.getItem('subbuild.ui') || '{}').studioSplitRatio).toBeCloseTo(expectedExpanded, 3);

    fireEvent.doubleClick(handle);
    expect(useUiStore.getState().studioSplitRatio).toBe(DEFAULT_STUDIO_SPLIT_RATIO);
    expect(JSON.parse(localStorage.getItem('subbuild.ui') || '{}').studioSplitRatio).toBe(DEFAULT_STUDIO_SPLIT_RATIO);
  });

  it('filters sidebar projects and triggers bulk save-next-to-video and bulk ZIP export', async () => {
    const j1 = makeJob({ id: 'j1', file_name: 'Alpha.mp4', target_language: 'Hebrew', status: 'COMPLETED' });
    const j2 = makeJob({ id: 'j2', file_name: 'Beta.mp4', target_language: 'Spanish', status: 'FAILED' });
    useJobStore.setState({ jobs: [j1, j2] });
    vi.spyOn(api, 'listJobs').mockResolvedValue([j1, j2]);
    vi.spyOn(api, 'getSystemInfo').mockResolvedValue(sysInfo);
    const bulkSaveSpy = vi.spyOn(api, 'bulkSaveNextToVideo').mockResolvedValue({ saved_count: 1, skipped_count: 0, items: [] });
    const bulkZipSpy = vi.spyOn(api, 'bulkExportZip').mockResolvedValue(new Blob(['zip']));
    const origCreateObjectURL = URL.createObjectURL;
    const origRevokeObjectURL = URL.revokeObjectURL;
    const createUrlMock = vi.fn(() => 'blob:mock');
    URL.createObjectURL = createUrlMock;
    URL.revokeObjectURL = vi.fn();
    try {
      render(<Sidebar />);
      expect(screen.getByText('Alpha.mp4')).toBeTruthy();
      expect(screen.getByText('Beta.mp4')).toBeTruthy();

      fireEvent.change(screen.getByTestId('sidebar-search-input'), { target: { value: 'Alpha' } });
      expect(screen.getByText('Alpha.mp4')).toBeTruthy();
      expect(screen.queryByText('Beta.mp4')).toBeNull();

      fireEvent.click(screen.getByTestId('sidebar-search-clear'));
      fireEvent.click(screen.getByTestId('sidebar-filter-FAILED'));
      expect(screen.queryByText('Alpha.mp4')).toBeNull();
      expect(screen.getByText('Beta.mp4')).toBeTruthy();

      fireEvent.click(screen.getByTestId('sidebar-filter-ALL'));
      fireEvent.click(screen.getByTestId('sidebar-select-j1'));
      fireEvent.click(screen.getByTestId('sidebar-bulk-save-btn'));
      await waitFor(() => expect(bulkSaveSpy).toHaveBeenCalledWith(['j1']));
      await waitFor(() => expect(screen.getByTestId('sidebar-bulk-feedback').textContent).toContain('Saved 1'));

      fireEvent.click(screen.getByTestId('sidebar-bulk-zip-btn'));
      await waitFor(() => expect(bulkZipSpy).toHaveBeenCalledWith(['j1']));
      await waitFor(() => expect(createUrlMock).toHaveBeenCalledTimes(1));
    } finally {
      URL.createObjectURL = origCreateObjectURL;
      URL.revokeObjectURL = origRevokeObjectURL;
    }
  });

  it('shows active filter chips with 1-click reset and jumps between problems on Alt+N / Alt+P', () => {
    const job = makeJob({
      segments: [
        makeSegment(1, { cps: 10 }),
        makeSegment(2, { cps: 35 }),
        makeSegment(3, { translation_failed: true, translated_text: '' }),
      ],
    });
    useJobStore.setState({ activeJob: job });

    render(<SubtitleTable />);
    // Jump to next/prev problem via Alt+N / Alt+P
    fireEvent.keyDown(window, { altKey: true, code: 'KeyN', key: 'n' });
    expect(useJobStore.getState().selectedSegmentIndex).toBe(2);
    fireEvent.keyDown(window, { altKey: true, code: 'KeyN', key: 'n' });
    expect(useJobStore.getState().selectedSegmentIndex).toBe(3);
    fireEvent.keyDown(window, { altKey: true, code: 'KeyP', key: 'p' });
    expect(useJobStore.getState().selectedSegmentIndex).toBe(2);

    // Filter with search + problem filter, verify chips and reset
    const searchInput = screen.getByPlaceholderText(/Search subtitle/i);
    fireEvent.change(searchInput, { target: { value: 'nonexistent-text' } });
    expect(screen.getByTestId('active-filters-bar')).toBeTruthy();
    expect(screen.getByTestId('chip-clear-search')).toBeTruthy();
    fireEvent.click(screen.getByTestId('empty-reset-filters-btn'));
    expect(screen.queryByTestId('active-filters-bar')).toBeNull();
  });

  it('renders non-shrinking pipeline stage pills separated from telemetry badges in LivePipelineBar', () => {
    const job = makeJob({
      status: 'TRANSLATING',
      progress_percent: 65,
      transcription_provider: 'whisperx',
      vocal_isolation_mode: 'auto',
      comms_boost_mode: 'on',
      enable_diarization: true,
      detect_onscreen_text: true,
      enable_translation: true,
      detected_language: 'en',
      usage: { total_cost_usd: 0.1234, stages: {} },
    });
    useJobStore.setState({ activeJob: job, systemInfo: sysInfo, stageMessage: 'Translated batch up to #607' });

    render(<LivePipelineBar />);
    const stagesRow = screen.getByTestId('pipeline-stages-row');
    const metaStrip = screen.getByTestId('pipeline-meta-strip');

    expect(stagesRow.className).toContain('flex-wrap');
    const transcribingPill = screen.getByTestId('pipeline-stage-TRANSCRIBING');
    expect(transcribingPill.className).toContain('flex-shrink-0');
    expect(stagesRow.contains(transcribingPill)).toBe(true);
    expect(stagesRow.querySelector('[data-testid="gemini-cost"]')).toBeNull();
    expect(metaStrip.contains(screen.getByTestId('gemini-cost'))).toBe(true);
  });
});
