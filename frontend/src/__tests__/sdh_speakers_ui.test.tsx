// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, cleanup } from '@testing-library/react';
import { StreamSelector } from '../components/ingest/StreamSelector';
import { PipelineConfig } from '../components/ingest/PipelineConfig';
import { useJobStore } from '../store/useJobStore';
import { useSettingsStore } from '../store/useSettingsStore';
import { api } from '../services/api';
import type { ProbeResponse } from '../types';

const makeSdhProbe = (hasSdh: boolean): ProbeResponse => ({
  file_path: 'C:\\Movies\\DramaMovie.mkv',
  file_name: 'DramaMovie.mkv',
  file_size: 102400000,
  duration: 3600,
  format_name: 'matroska,webm',
  video_streams: [{ codec_name: 'h264', width: 1920, height: 1080 }],
  audio_streams: [{ index: 0, codec_name: 'aac', channels: 2, language: 'eng', title: 'English' }],
  has_pgs_subtitles: false,
  has_sdh_subtitles: hasSdh,
  subtitle_streams: hasSdh
    ? [
        {
          index: 0,
          stream_index: 2,
          subtitle_index: 0,
          codec_name: 'subrip',
          language: 'eng',
          title: 'English (SDH)',
          forced: false,
          default: true,
          is_forced: false,
          is_default: true,
          hearing_impaired: true,
          is_sdh: true,
          text_based: true,
          is_pgs: false,
        },
      ]
    : [
        {
          index: 0,
          stream_index: 2,
          subtitle_index: 0,
          codec_name: 'subrip',
          language: 'eng',
          title: 'English',
          forced: false,
          default: true,
          is_forced: false,
          is_default: true,
          hearing_impaired: false,
          is_sdh: false,
          text_based: true,
          is_pgs: false,
        },
      ],
});

describe('Embedded SDH speaker attribution UI badges & hints', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.spyOn(api, 'listGlossaryProfiles').mockResolvedValue([]);
    vi.spyOn(api, 'estimateCost').mockResolvedValue({
      duration_seconds: 3600,
      segments: 800,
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

  it('shows SDH badge in StreamSelector and speaker/glossary hint in PipelineConfig when SDH track exists', () => {
    useJobStore.getState().setProbeResult(makeSdhProbe(true));

    const streamsView = render(<StreamSelector />);
    expect(streamsView.getByText('SDH')).toBeTruthy();

    const cfgView = render(<PipelineConfig />);
    expect(cfgView.getByTestId('sdh-speakers-hint').textContent).toContain('SDH');
  });

  it('omits SDH badge and hint when no SDH track exists', () => {
    useJobStore.getState().setProbeResult(makeSdhProbe(false));

    const streamsView = render(<StreamSelector />);
    expect(streamsView.queryByText('SDH')).toBeNull();

    const cfgView = render(<PipelineConfig />);
    expect(cfgView.queryByTestId('sdh-speakers-hint')).toBeNull();
  });
});
