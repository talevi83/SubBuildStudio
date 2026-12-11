// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, fireEvent, cleanup } from '@testing-library/react';
import { PipelineConfig } from '../components/ingest/PipelineConfig';
import { useJobStore } from '../store/useJobStore';
import { useSettingsStore } from '../store/useSettingsStore';
import { api } from '../services/api';
import type { ProbeResponse } from '../types';

const makeProbe = (hasPgs: boolean): ProbeResponse => ({
  file_path: 'C:\\Movies\\BluRayMovie.mkv',
  file_name: 'BluRayMovie.mkv',
  file_size: 204800000,
  duration: 5400,
  format_name: 'matroska,webm',
  video_streams: [{ codec_name: 'h264', width: 1920, height: 1080 }],
  audio_streams: [{ index: 0, codec_name: 'dts', channels: 6, language: 'eng', title: 'English 5.1' }],
  has_pgs_subtitles: hasPgs,
  subtitle_streams: hasPgs
    ? [
        {
          index: 0,
          stream_index: 2,
          subtitle_index: 0,
          codec_name: 'hdmv_pgs_subtitle',
          language: 'eng',
          title: 'English Full',
          forced: false,
          default: true,
          is_forced: false,
          is_default: true,
          text_based: false,
          is_pgs: true,
        },
        {
          index: 1,
          stream_index: 3,
          subtitle_index: 1,
          codec_name: 'hdmv_pgs_subtitle',
          language: 'eng',
          title: 'English Signs',
          forced: true,
          default: false,
          is_forced: true,
          is_default: false,
          text_based: false,
          is_pgs: true,
        },
      ]
    : [],
});

describe('PGS OCR & Fallback UI in PipelineConfig', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.spyOn(api, 'listGlossaryProfiles').mockResolvedValue([]);
    vi.spyOn(api, 'estimateCost').mockResolvedValue({
      duration_seconds: 5400,
      segments: 1200,
      stages: {},
      total_cost_usd: 0,
    });
    useSettingsStore.setState({
      settings: {
        translation: { provider: 'google', model: 'gemini-3.8-flash', thinking: 'minimal' },
        glossary: { provider: 'google', model: 'gemini-3.8-flash', thinking: 'default' },
        vision: { provider: 'google', model: 'gemini-3.8-flash', thinking: 'minimal' },
        vision_media_resolution: 'medium',
      },
      catalog: [],
    });
    useJobStore.setState({
      ingestMode: 'transcribe',
      systemInfo: {
        is_gemini_configured: true,
        is_ai_configured: true,
        gemini_model: 'gemini-3.8-flash',
        gemini_models: ['gemini-3.8-flash'],
        whisper_default_model: 'medium',
        whisper_models: ['medium'],
        max_cps_warning: 20,
        pgs_local_ocr_available: false,
        hardware: {
          cuda_available: false,
          device_count: 0,
          cpu_count: 8,
          recommended_device: 'cpu',
          recommended_compute_type: 'int8',
        },
      },
      batchProbes: [],
    });
  });

  it('defaults to Embedded PGS Subtitle OCR when PGS tracks exist and allows switching to fallback Video OCR', () => {
    useJobStore.getState().setProbeResult(makeProbe(true));
    useJobStore.getState().updatePipelineConfig({ detect_onscreen_text: true });

    const view = render(<PipelineConfig />);

    expect(view.getByTestId('ocr-source-mode-toggle')).toBeTruthy();
    const pgsSelect = view.getByTestId('pgs-track-select') as HTMLSelectElement;
    expect(pgsSelect.options.length).toBe(2);
    expect(pgsSelect.options[1].text).toContain('Forced');

    // Change PGS track & enable Forced subtitles only
    fireEvent.change(pgsSelect, { target: { value: '1' } });
    fireEvent.click(view.getByTestId('pgs-forced-only-checkbox'));
    expect(useJobStore.getState().pipelineConfig.selected_pgs_stream).toBe(1);
    expect(useJobStore.getState().pipelineConfig.pgs_forced_only).toBe(true);

    // Switch manually to Video Frame OCR fallback
    fireEvent.click(view.getByTestId('ocr-source-video-btn'));
    expect(useJobStore.getState().pipelineConfig.ocr_source_mode).toBe('video_frames');
    expect(view.queryByTestId('pgs-track-select')).toBeNull();
  });

  it('seamlessly falls back to Video Frame OCR with status note when no PGS tracks exist', () => {
    useJobStore.getState().setProbeResult(makeProbe(false));
    useJobStore.getState().updatePipelineConfig({ detect_onscreen_text: true });

    const view = render(<PipelineConfig />);

    expect(view.queryByTestId('ocr-source-mode-toggle')).toBeNull();
    expect(view.queryByTestId('pgs-track-select')).toBeNull();
    expect(view.getByTestId('no-pgs-fallback-note').textContent).toContain('No embedded PGS track found');
  });
});
