// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, fireEvent, waitFor, cleanup, act } from '@testing-library/react';
import { MissingVideoBanner } from '../components/studio/MissingVideoBanner';
import { useJobStore } from '../store/useJobStore';
import { useUiStore } from '../store/useUiStore';
import { api } from '../services/api';
import type { Job } from '../types';

const job = (over: Partial<Job> = {}): Job =>
  ({
    id: 'job_imp',
    video_path: 'C:\\Users\\Dana\\Talk.mp4',
    file_name: 'Talk.mp4',
    status: 'COMPLETED',
    progress_percent: 100,
    audio_streams: [],
    selected_audio_stream: 0,
    whisper_model: 'medium',
    source_language: 'en',
    vad_filter: true,
    comms_boost: false,
    detect_onscreen_text: false,
    enable_translation: true,
    target_language: 'Hebrew',
    gemini_model: 'gemini-3.8-flash',
    segment_count: 1,
    failed_translation_count: 0,
    created_at: '2026-12-01T20:00:00Z',
    updated_at: '2026-12-01T20:00:00Z',
    segments: [],
    video_available: false,
    ...over,
  }) as Job;

describe('project files', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    useUiStore.setState({ language: 'en' });
    useJobStore.setState({ activeJob: null, jobs: [], error: null });
  });

  it('opens a project file and shows it', async () => {
    vi.spyOn(api, 'importProject').mockResolvedValue(job());
    vi.spyOn(api, 'getJob').mockResolvedValue(job());
    vi.spyOn(useJobStore.getState(), 'connectWebSocket').mockImplementation(() => {});
    const file = new File(['zip'], 'Talk.subbuild');
    const result = await useJobStore.getState().importProject(file);
    expect(result?.id).toBe('job_imp');
    expect(useJobStore.getState().jobs[0].id).toBe('job_imp');
    expect(useJobStore.getState().activeJob?.id).toBe('job_imp');
  });

  it('reports a file that is not a project', async () => {
    vi.spyOn(api, 'importProject').mockRejectedValue(new Error('This is not a SubBuild Studio project file (.subbuild)'));
    expect(await useJobStore.getState().importProject(new File(['x'], 'x.subbuild'))).toBeNull();
    expect(useJobStore.getState().error).toContain('not a SubBuild Studio project');
  });

  it('asks to link a missing video and links it', async () => {
    useJobStore.setState({ activeJob: job() });
    const relink = vi.spyOn(api, 'relinkVideo').mockResolvedValue(job({ video_path: 'D:\\Videos\\Talk.mp4', video_available: true }));
    const view = render(<MissingVideoBanner />);
    expect(view.getByTestId('missing-video').textContent).toContain('C:\\Users\\Dana\\Talk.mp4');
    fireEvent.click(view.getByTestId('relink-open'));
    fireEvent.change(view.getByTestId('relink-path'), { target: { value: 'D:\\Videos\\Talk.mp4' } });
    await act(async () => {
      fireEvent.click(view.getByTestId('relink-submit'));
    });
    expect(relink).toHaveBeenCalledWith('job_imp', 'D:\\Videos\\Talk.mp4');
    await waitFor(() => expect(view.queryByTestId('missing-video')).toBeNull());
    expect(useJobStore.getState().activeJob?.video_path).toBe('D:\\Videos\\Talk.mp4');
  });

  it('says nothing when the video is there', () => {
    useJobStore.setState({ activeJob: job({ video_available: true }) });
    const view = render(<MissingVideoBanner />);
    expect(view.queryByTestId('missing-video')).toBeNull();
  });
});
