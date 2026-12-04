// @vitest-environment jsdom
import { describe, it, expect, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { Sidebar } from '../components/layout/Sidebar';
import { ConfirmDialog } from '../components/common/ConfirmDialog';
import { OnboardingWizard } from '../components/common/OnboardingWizard';
import { api } from '../services/api';
import { useJobStore } from '../store/useJobStore';
import { useUiStore } from '../store/useUiStore';
import { glossaryFromCsv, glossaryToCsv, mergeCharacters, parseCsv } from '../utils/glossaryCsv';
import { recommendWhisperModel } from '../utils/recommendModel';
import type { HardwareInfo, Job, SystemInfo } from '../types';

const MODELS = ['tiny', 'base', 'small', 'medium', 'large-v3-turbo', 'large-v3'];

const hw = (over: Partial<HardwareInfo>): HardwareInfo => ({
  cuda_available: false,
  device_count: 0,
  cpu_count: 4,
  recommended_device: 'cpu',
  recommended_compute_type: 'int8',
  ...over,
});

const sysInfo = (over: Partial<SystemInfo> = {}): SystemInfo => ({
  is_gemini_configured: false,
  is_ai_configured: false,
  gemini_model: 'gemini-3-flash-preview',
  gemini_models: [],
  whisper_models: MODELS,
  whisper_default_model: 'medium',
  max_cps_warning: 20,
  hardware: hw({ cuda_available: true, gpu_name: 'RTX 4070', vram_total_mb: 12282 }),
  ...over,
});

const job = (id: string, file_name: string): Job =>
  ({
    id,
    file_name,
    video_path: `C:/Videos/${file_name}`,
    status: 'COMPLETED',
    progress_percent: 100,
    enable_translation: true,
    target_language: 'Hebrew',
    segments: [],
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
  }) as unknown as Job;

afterEach(() => {
  vi.restoreAllMocks();
});

describe('glossary CSV', () => {
  it('round-trips characters and terms, with quotes, commas, newlines and Hebrew', () => {
    const csv = glossaryToCsv(
      [{ name: 'Dana, Jr.', target_name: 'דנה', gender: 'female', notes: 'says "hi"\nalways' }],
      [{ source: 'The Agency', translation: 'הסוכנות', notes: '' }],
    );
    expect(csv.startsWith('\uFEFF')).toBe(true);
    const back = glossaryFromCsv(csv)!;
    expect(back.characters).toEqual([{ name: 'Dana, Jr.', target_name: 'דנה', gender: 'female', notes: 'says "hi"\nalways' }]);
    expect(back.terms).toEqual([{ source: 'The Agency', translation: 'הסוכנות', notes: '' }]);
  });

  it('keeps cells that look like formulas as text, and reads them back unchanged', () => {
    const csv = glossaryToCsv([], [{ source: '=HYPERLINK("x")', translation: '+972', notes: '' }]);
    expect(csv).toContain(`"'=HYPERLINK(""x"")"`);
    expect(glossaryFromCsv(csv)!.terms[0]).toEqual({ source: '=HYPERLINK("x")', translation: '+972', notes: '' });
  });

  it('reads semicolon files (Excel in some locales) and refuses other CSVs', () => {
    expect(parseCsv('type;source;translation\r\nterm;Hello;שלום\r\n')).toEqual([
      ['type', 'source', 'translation'],
      ['term', 'Hello', 'שלום'],
    ]);
    expect(glossaryFromCsv('type;source;translation\nterm;Hello;שלום\n')!.terms[0].translation).toBe('שלום');
    expect(glossaryFromCsv('name,age\nDana,3\n')).toBeNull();
  });

  it('updates a character already in the list and keeps its linked voice', () => {
    const merged = mergeCharacters(
      [{ name: 'Dana', target_name: '', gender: 'unknown', speaker_id: 'SPEAKER_01' }],
      [{ name: 'dana', target_name: 'דנה', gender: 'female' }, { name: 'Avi', target_name: 'אבי', gender: 'male' }],
    );
    expect(merged).toHaveLength(2);
    expect(merged[0]).toMatchObject({ target_name: 'דנה', gender: 'female', speaker_id: 'SPEAKER_01' });
  });
});

describe('recommended Whisper model', () => {
  it('fits the model to the graphics card or the processor', () => {
    expect(recommendWhisperModel(hw({ cuda_available: true, vram_total_mb: 12000 }), MODELS, 'medium')).toBe('large-v3-turbo');
    expect(recommendWhisperModel(hw({ cuda_available: true, vram_total_mb: 4096 }), MODELS, 'medium')).toBe('medium');
    expect(recommendWhisperModel(hw({ cuda_available: true, vram_total_mb: 2048 }), MODELS, 'medium')).toBe('small');
    expect(recommendWhisperModel(hw({ cpu_count: 16 }), MODELS, 'medium')).toBe('small');
    expect(recommendWhisperModel(hw({ cpu_count: 4 }), MODELS, 'medium')).toBe('base');
    expect(recommendWhisperModel(hw({ cpu_count: 4 }), ['medium'], 'medium')).toBe('medium');
    expect(recommendWhisperModel(null, MODELS, 'medium')).toBe('medium');
  });
});

describe('bulk save next to video', () => {
  it('asks before replacing subtitle files that already exist, and replaces only after yes', async () => {
    const j1 = job('j1', 'Alpha.mp4');
    useJobStore.setState({ jobs: [j1] });
    vi.spyOn(api, 'listJobs').mockResolvedValue([j1]);
    vi.spyOn(api, 'getSystemInfo').mockResolvedValue(sysInfo());
    vi.spyOn(api, 'getQueueState').mockResolvedValue({ paused: false });
    const save = vi
      .spyOn(api, 'bulkSaveNextToVideo')
      .mockResolvedValueOnce({
        saved_count: 0,
        skipped_count: 1,
        items: [{ job_id: 'j1', file_name: 'Alpha.mp4', saved: false, exists: true, reason: 'File already exists' }],
      })
      .mockResolvedValueOnce({ saved_count: 1, skipped_count: 0, items: [] });

    render(
      <>
        <Sidebar />
        <ConfirmDialog />
      </>,
    );
    fireEvent.click(screen.getByTestId('sidebar-select-j1'));
    fireEvent.click(screen.getByTestId('sidebar-bulk-save-btn'));
    await waitFor(() => expect(screen.getByTestId('confirm-dialog')).toBeTruthy());
    expect(save).toHaveBeenCalledTimes(1);
    expect(save.mock.calls[0]).toEqual([['j1']]);

    fireEvent.click(screen.getByTestId('confirm-dialog-ok'));
    await waitFor(() => expect(save).toHaveBeenCalledTimes(2));
    expect(save.mock.calls[1]).toEqual([['j1'], { overwrite: true }]);
    await waitFor(() => expect(screen.getByTestId('sidebar-bulk-feedback').textContent).toContain('Saved 1'));
  });
});

describe('queue pause', () => {
  it('shows a paused queue and resumes it', async () => {
    const queued = { ...job('q1', 'Queued.mp4'), status: 'QUEUED', progress_percent: 0 } as Job;
    useJobStore.setState({ jobs: [queued] });
    vi.spyOn(api, 'listJobs').mockResolvedValue([queued]);
    vi.spyOn(api, 'getSystemInfo').mockResolvedValue(sysInfo());
    vi.spyOn(api, 'getQueueState').mockResolvedValue({ paused: true });
    const setPaused = vi.spyOn(api, 'setQueuePaused').mockResolvedValue({ paused: false });

    render(<Sidebar />);
    await waitFor(() => expect(screen.getByTestId('sidebar-queue-paused')).toBeTruthy());
    fireEvent.click(screen.getByTestId('sidebar-pause-queue-btn'));
    await waitFor(() => expect(setPaused).toHaveBeenCalledWith(false));
    await waitFor(() => expect(screen.queryByTestId('sidebar-queue-paused')).toBeNull());
  });
});

describe('welcome tour', () => {
  it('opens on a first start, recommends a model for the computer and can apply it', () => {
    useUiStore.setState({ onboardingDone: false, tourOpen: false });
    useJobStore.setState({ jobs: [], jobsLoaded: true, systemInfo: sysInfo() });
    useJobStore.setState({ pipelineConfig: { ...useJobStore.getState().pipelineConfig, whisper_model: 'medium' } });

    render(<OnboardingWizard />);
    expect(screen.getByTestId('onboarding')).toBeTruthy();
    fireEvent.click(screen.getByTestId('onboarding-next'));
    expect(screen.getByTestId('onboarding-hardware').textContent).toContain('RTX 4070');
    expect(screen.getByTestId('onboarding-model').textContent).toContain('large-v3-turbo');
    fireEvent.click(screen.getByTestId('onboarding-use-model'));
    expect(useJobStore.getState().pipelineConfig.whisper_model).toBe('large-v3-turbo');
    fireEvent.click(screen.getByTestId('onboarding-next'));
    expect(screen.getByTestId('onboarding-ai').textContent).toContain('needs a key');
    fireEvent.click(screen.getByTestId('onboarding-next'));
    fireEvent.click(screen.getByTestId('onboarding-finish'));
    expect(screen.queryByTestId('onboarding')).toBeNull();
    expect(useUiStore.getState().onboardingDone).toBe(true);
  });

  it('stays away for someone who already has projects, until asked for from Help', () => {
    useUiStore.setState({ onboardingDone: false, tourOpen: false });
    useJobStore.setState({ jobs: [job('j1', 'A.mp4')], jobsLoaded: true, systemInfo: sysInfo() });

    const { rerender } = render(<OnboardingWizard />);
    expect(screen.queryByTestId('onboarding')).toBeNull();
    expect(useUiStore.getState().onboardingDone).toBe(true);

    useUiStore.getState().setTourOpen(true);
    rerender(<OnboardingWizard />);
    expect(screen.getByTestId('onboarding')).toBeTruthy();
    fireEvent.click(screen.getByTestId('onboarding-skip'));
    expect(useUiStore.getState().tourOpen).toBe(false);
  });
});

describe('spell check preference', () => {
  it('is on by default and remembered', () => {
    useUiStore.getState().setSpellCheck(false);
    expect(JSON.parse(localStorage.getItem('subbuild.ui') || '{}').spellCheck).toBe(false);
    useUiStore.getState().setSpellCheck(true);
    expect(useUiStore.getState().spellCheck).toBe(true);
  });
});
