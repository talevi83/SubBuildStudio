// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { PipelineConfig } from '../components/ingest/PipelineConfig';
import { LanguageCopiesDialog } from '../components/studio/LanguageCopiesDialog';
import { ErrorToast } from '../App';
import { useJobStore } from '../store/useJobStore';
import { api } from '../services/api';
import type { Job, ProbeResponse } from '../types';

const probe: ProbeResponse = {
  file_path: 'C:\\Videos\\Talk.mp4',
  file_name: 'Talk.mp4',
  file_size: 10 * 1024 * 1024,
  duration: 600,
  format_name: 'mp4',
  is_upload: false,
  video_streams: [{ codec_name: 'h264', width: 1920, height: 1080 }],
  audio_streams: [{ index: 0, codec_name: 'aac', channels: 2, language: 'en' }],
};

const job = (id: string, target = 'Hebrew'): Job =>
  ({
    id,
    video_path: probe.file_path,
    file_name: probe.file_name,
    status: 'IDLE',
    progress_percent: 0,
    audio_streams: [],
    selected_audio_stream: 0,
    whisper_model: 'medium',
    source_language: 'en',
    vad_filter: true,
    comms_boost: false,
    detect_onscreen_text: false,
    enable_translation: true,
    target_language: target,
    gemini_model: 'gemini-3.8-flash',
    segment_count: 0,
    failed_translation_count: 0,
    created_at: '2026-12-01T20:00:00Z',
    updated_at: '2026-12-01T20:00:00Z',
    segments: [],
  }) as Job;

describe('more target languages', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.spyOn(api, 'listGlossaryProfiles').mockResolvedValue([]);
    vi.spyOn(api, 'estimateCost').mockResolvedValue({ duration_seconds: 600, segments: 100, stages: {}, total_cost_usd: 0.01 });
    useJobStore.setState({
      activeJob: null,
      jobs: [],
      probeResult: probe,
      batchProbes: [probe],
      ingestMode: 'transcribe',
      syncFile: null,
      error: null,
      isLoading: false,
    });
    useJobStore.getState().updatePipelineConfig({ enable_translation: true, target_language: 'Hebrew', extra_target_languages: [] });
  });

  it('picks extra languages next to the target and sends them with the new project', async () => {
    const createSpy = vi.spyOn(api, 'createJob').mockResolvedValue(job('job_new'));
    vi.spyOn(useJobStore.getState(), 'connectWebSocket').mockImplementation(() => {});
    const view = render(<PipelineConfig />);

    expect(view.queryByTestId('extra-lang-Hebrew')).toBeNull(); // the target itself is not offered
    fireEvent.click(view.getByTestId('extra-lang-Arabic'));
    fireEvent.click(view.getByTestId('extra-lang-Russian'));
    fireEvent.click(view.getByTestId('extra-lang-Russian')); // and off again
    expect(useJobStore.getState().pipelineConfig.extra_target_languages).toEqual(['Arabic']);

    fireEvent.click(view.getByTestId('launch'));
    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy.mock.calls[0][0]).toMatchObject({ target_language: 'Hebrew', extra_target_languages: ['Arabic'] });
  });

  it('never sends the target again or languages for an untranslated project', async () => {
    const createSpy = vi.spyOn(api, 'createJob').mockResolvedValue(job('job_new'));
    vi.spyOn(useJobStore.getState(), 'connectWebSocket').mockImplementation(() => {});
    useJobStore.getState().updatePipelineConfig({ target_language: 'Arabic', extra_target_languages: ['Arabic', 'Russian'] });
    await useJobStore.getState().createAndStartJob();
    expect(createSpy.mock.calls[0][0].extra_target_languages).toEqual(['Russian']);

    useJobStore.getState().updatePipelineConfig({ enable_translation: false });
    useJobStore.setState({ probeResult: probe, batchProbes: [probe] });
    await useJobStore.getState().createAndStartJob();
    expect(createSpy.mock.calls[1][0].extra_target_languages).toEqual([]);
  });

  it('translates the open project into more languages and lists the new projects', async () => {
    useJobStore.setState({ activeJob: job('job_src'), jobs: [job('job_src')] });
    const copies = [job('job_ar', 'Arabic'), job('job_ru', 'Russian')];
    const spy = vi.spyOn(api, 'translateCopies').mockResolvedValue(copies);
    const onCancel = vi.fn();
    const view = render(
      <LanguageCopiesDialog
        fileName="Talk.mp4"
        targetLanguage="Hebrew"
        onCancel={onCancel}
        onSubmit={useJobStore.getState().translateIntoLanguages}
      />
    );
    expect((view.getByTestId('language-copies-start') as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(view.getByTestId('copy-lang-Arabic'));
    fireEvent.click(view.getByTestId('copy-lang-Russian'));
    fireEvent.click(view.getByTestId('language-copies-start'));

    await waitFor(() => expect(onCancel).toHaveBeenCalled());
    expect(spy).toHaveBeenCalledWith('job_src', ['Arabic', 'Russian']);
    expect(useJobStore.getState().jobs.map((j) => j.id)).toEqual(['job_ar', 'job_ru', 'job_src']);
  });

  it('keeps the dialog open and shows the error when starting fails', async () => {
    useJobStore.setState({ activeJob: job('job_src'), jobs: [job('job_src')] });
    vi.spyOn(api, 'translateCopies').mockRejectedValue(new Error('This project is still running'));
    const onCancel = vi.fn();
    const view = render(
      <>
        <ErrorToast />
        <LanguageCopiesDialog fileName="Talk.mp4" targetLanguage="Hebrew" onCancel={onCancel}
          onSubmit={useJobStore.getState().translateIntoLanguages} />
      </>
    );
    fireEvent.click(view.getByTestId('copy-lang-Arabic'));
    fireEvent.click(view.getByTestId('language-copies-start'));
    await waitFor(() => expect(view.getByRole('alert').textContent).toContain('This project is still running'));
    expect(useJobStore.getState().error).toBe('This project is still running');
    expect(onCancel).not.toHaveBeenCalled();
  });
});
