import React, { useEffect, useMemo, useState } from 'react';
import {
  Languages,
  Mic,
  Play,
  ScanText,
  Sliders,
  Sparkles,
  Users,
  X,
} from 'lucide-react';
import { useJobStore } from '../../store/useJobStore';
import { useT } from '../../i18n';
import type { MessageKey } from '../../i18n';
import type { AudioProcessingMode, OcrSourceMode, PgsOcrMode, RerunStageName, TranscriptionProvider } from '../../types';

function formatClock(sec: number): string {
  const safe = Math.max(0, sec);
  const totalTenths = Math.round(safe * 10);
  const whole = Math.floor(totalTenths / 10);
  const tenths = totalTenths % 10;
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  const base =
    h > 0
      ? `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
      : `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  return tenths > 0 ? `${base}.${tenths}` : base;
}

function parseClock(raw: string): number | null {
  const trimmed = raw.trim().replace(',', '.');
  if (!trimmed) return null;
  if (/^\d+(\.\d+)?$/.test(trimmed)) {
    const val = Number(trimmed);
    return Number.isFinite(val) && val >= 0 ? val : null;
  }
  const parts = trimmed.split(':');
  if (parts.length < 2 || parts.length > 3) return null;
  const nums = parts.map((p) => Number(p));
  if (nums.some((n) => !Number.isFinite(n) || n < 0)) return null;
  if (parts.length === 2) {
    return nums[0] * 60 + nums[1];
  }
  return nums[0] * 3600 + nums[1] * 60 + nums[2];
}

const STAGE_OPTIONS: ReadonlyArray<{
  key: RerunStageName;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { key: 'SCANNING_ONSCREEN', icon: ScanText },
  { key: 'TRANSCRIBING', icon: Mic },
  { key: 'DIARIZING', icon: Users },
  { key: 'REFINING', icon: Sliders },
  { key: 'TRANSLATING', icon: Languages },
];

export const RerunStageDialog: React.FC = () => {
  const dialog = useJobStore((s) => s.rerunStageDialog);
  const closeDialog = useJobStore((s) => s.closeRerunStageDialog);
  const activeJob = useJobStore((s) => s.activeJob);
  const systemInfo = useJobStore((s) => s.systemInfo);
  const waveformRange = useJobStore((s) => s.waveformRange);
  const setWaveformRange = useJobStore((s) => s.setWaveformRange);
  const videoCurrentTime = useJobStore((s) => s.videoCurrentTime);
  const rerunStageActiveJob = useJobStore((s) => s.rerunStageActiveJob);
  const t = useT();

  const duration = useMemo(() => {
    if (!activeJob) return 60;
    const maxSeg = activeJob.segments.reduce((m, s) => Math.max(m, s.end_time), 0);
    return Math.max(activeJob.video_duration || 0, maxSeg, 10);
  }, [activeJob]);

  const hasTranslations = useMemo(
    () =>
      Boolean(
        activeJob?.enable_translation ||
          activeJob?.segments.some((s) => Boolean((s.translated_text || '').trim()))
      ),
    [activeJob]
  );

  const [stage, setStage] = useState<RerunStageName>('SCANNING_ONSCREEN');
  const [scope, setScope] = useState<'full' | 'range'>('full');
  const [startInput, setStartInput] = useState<string>('00:00');
  const [endInput, setEndInput] = useState<string>('00:30');

  const pgsTracks = useMemo(
    () =>
      (activeJob?.subtitle_streams || []).filter(
        (s) => s.is_pgs || s.codec_name === 'hdmv_pgs_subtitle'
      ),
    [activeJob?.subtitle_streams]
  );
  const hasPgsSubtitles = Boolean(activeJob?.has_pgs_subtitles || pgsTracks.length > 0);

  // Stage-specific states
  const [sensitivity, setSensitivity] = useState<number>(2);
  const [scanBurned, setScanBurned] = useState<boolean>(false);
  const [forceVision, setForceVision] = useState<boolean>(true);
  const [ocrSourceMode, setOcrSourceMode] = useState<OcrSourceMode>('auto');
  const [selectedPgsStream, setSelectedPgsStream] = useState<number | null>(null);
  const [pgsForcedOnly, setPgsForcedOnly] = useState<boolean>(false);
  const [pgsOcrMode, setPgsOcrMode] = useState<PgsOcrMode>('vision_batch');
  const [autoTranslate, setAutoTranslate] = useState<boolean>(true);

  const [provider, setProvider] = useState<TranscriptionProvider>('faster_whisper');
  const [whisperModel, setWhisperModel] = useState<string>('medium');
  const [vocalMode, setVocalMode] = useState<AudioProcessingMode>('off');
  const [highSpeech, setHighSpeech] = useState<boolean>(false);

  const [minSpeakers, setMinSpeakers] = useState<string>('');
  const [maxSpeakers, setMaxSpeakers] = useState<string>('');
  const [rebuildGlossary, setRebuildGlossary] = useState<boolean>(false);
  const [submitting, setSubmitting] = useState<boolean>(false);

  useEffect(() => {
    if (!dialog || !activeJob) return;
    setStage(dialog.stage || 'SCANNING_ONSCREEN');
    const preferRange = dialog.useRange ?? Boolean(waveformRange);
    setScope(preferRange ? 'range' : 'full');

    if (waveformRange && waveformRange.end - waveformRange.start >= 0.5) {
      setStartInput(formatClock(waveformRange.start));
      setEndInput(formatClock(waveformRange.end));
    } else {
      const lo = Math.max(0, Math.min(videoCurrentTime, Math.max(0, duration - 1)));
      const hi = Math.min(duration, lo + 30);
      setStartInput(formatClock(lo));
      setEndInput(formatClock(Math.max(lo + 1, hi)));
    }

    setSensitivity(activeJob.onscreen_sensitivity ?? 2);
    setScanBurned(false);
    setForceVision(true);
    setOcrSourceMode(
      hasPgsSubtitles
        ? activeJob.ocr_source_mode === 'video_frames'
          ? 'video_frames'
          : 'pgs'
        : 'auto'
    );
    setSelectedPgsStream(
      activeJob.selected_pgs_stream ?? pgsTracks[0]?.subtitle_index ?? pgsTracks[0]?.index ?? null
    );
    setPgsForcedOnly(Boolean(activeJob.pgs_forced_only));
    setPgsOcrMode((activeJob.pgs_ocr_mode as PgsOcrMode) || 'vision_batch');
    setAutoTranslate(hasTranslations);
    setProvider(activeJob.transcription_provider || 'faster_whisper');
    setWhisperModel(activeJob.whisper_model || systemInfo?.whisper_default_model || 'medium');
    setVocalMode(activeJob.vocal_isolation_mode || (activeJob.vocal_isolation ? 'on' : 'off'));
    setHighSpeech(Boolean(activeJob.high_speech_sensitivity));
    setMinSpeakers('');
    setMaxSpeakers('');
    setRebuildGlossary(false);
    setSubmitting(false);
  }, [dialog, activeJob?.id]);

  if (!dialog || !activeJob) return null;

  const parsedStart = parseClock(startInput);
  const parsedEnd = parseClock(endInput);
  const clampedEnd = parsedEnd !== null ? Math.min(parsedEnd, duration) : null;
  const rangeValid =
    scope === 'full' ||
    (parsedStart !== null && clampedEnd !== null && clampedEnd - parsedStart >= 0.5);

  const whisperModels = systemInfo?.whisper_models?.length
    ? systemInfo.whisper_models
    : ['tiny', 'base', 'small', 'medium', 'large-v3-turbo', 'large-v3'];

  const handleUsePlayhead = () => {
    const lo = Math.max(0, Math.min(videoCurrentTime, Math.max(0, duration - 1)));
    const hi = Math.min(duration, Math.max(lo + 1, lo + 30));
    setScope('range');
    setStartInput(formatClock(lo));
    setEndInput(formatClock(hi));
  };

  const handleUseWaveform = () => {
    if (!waveformRange) return;
    setScope('range');
    setStartInput(formatClock(waveformRange.start));
    setEndInput(formatClock(waveformRange.end));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rangeValid || submitting) return;
    setSubmitting(true);

    const startTime = scope === 'range' && parsedStart !== null ? Math.round(parsedStart * 1000) / 1000 : undefined;
    const endTime = scope === 'range' && clampedEnd !== null ? Math.round(clampedEnd * 1000) / 1000 : undefined;

    if (scope === 'range' && startTime !== undefined && endTime !== undefined) {
      setWaveformRange({ start: startTime, end: endTime });
    }

    const minSp = minSpeakers.trim() ? Number(minSpeakers) : undefined;
    const maxSp = maxSpeakers.trim() ? Number(maxSpeakers) : undefined;

    await rerunStageActiveJob({
      stage,
      start_time: startTime,
      end_time: endTime,
      ...(stage === 'SCANNING_ONSCREEN'
        ? {
            onscreen_sensitivity: sensitivity,
            scan_burned_subtitles: scanBurned,
            force_vision: ocrSourceMode === 'pgs' ? false : forceVision,
            ...(hasPgsSubtitles
              ? {
                  ocr_source_mode: ocrSourceMode,
                  selected_pgs_stream: selectedPgsStream,
                  pgs_forced_only: pgsForcedOnly,
                  pgs_ocr_mode: pgsOcrMode,
                }
              : {}),
            auto_translate: autoTranslate,
          }
        : {}),
      ...(stage === 'TRANSCRIBING'
        ? {
            transcription_provider: provider,
            whisper_model: whisperModel,
            vocal_isolation_mode: vocalMode,
            high_speech_sensitivity: highSpeech,
            auto_translate: autoTranslate,
          }
        : {}),
      ...(stage === 'DIARIZING'
        ? {
            ...(minSp && Number.isFinite(minSp) ? { min_speakers: minSp } : {}),
            ...(maxSp && Number.isFinite(maxSp) ? { max_speakers: maxSp } : {}),
          }
        : {}),
      ...(stage === 'TRANSLATING'
        ? {
            rebuild_glossary: rebuildGlossary,
          }
        : {}),
    });
    setSubmitting(false);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4"
      onClick={closeDialog}
      data-testid="rerun-stage-dialog"
    >
      <form
        onSubmit={handleSubmit}
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-xl rounded-2xl bg-surface border border-line shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
      >
        <div className="px-5 py-4 border-b border-line flex items-start justify-between gap-3 bg-sunken/50">
          <div>
            <h2 className="text-base font-semibold text-zinc-100 flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-indigo-400" />
              {t('rerunStage.title')}
            </h2>
            <p className="text-xs text-zinc-400 mt-0.5">{t('rerunStage.subtitle')}</p>
          </div>
          <button
            type="button"
            onClick={closeDialog}
            className="p-1 rounded-lg text-zinc-400 hover:text-white hover:bg-zinc-800 cursor-pointer"
            aria-label={t('rerunStage.cancel')}
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4 overflow-y-auto text-xs">
          {/* Stage picker */}
          <div className="space-y-1.5">
            <label className="block font-medium text-zinc-200">{t('rerunStage.stageLabel')}</label>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
              {STAGE_OPTIONS.map((opt) => {
                const Icon = opt.icon;
                const active = stage === opt.key;
                return (
                  <button
                    key={opt.key}
                    type="button"
                    data-testid={`rerun-stage-pick-${opt.key}`}
                    onClick={() => setStage(opt.key)}
                    className={`flex items-center gap-2 px-3 py-2 rounded-xl border text-start transition-all cursor-pointer ${
                      active
                        ? 'bg-indigo-600/20 border-indigo-500/60 text-indigo-200 shadow-sm'
                        : 'bg-sunken border-line text-zinc-300 hover:border-zinc-600'
                    }`}
                  >
                    <Icon className={`w-4 h-4 flex-shrink-0 ${active ? 'text-indigo-400' : 'text-zinc-400'}`} />
                    <span className="font-medium truncate">{t(`stages.${opt.key}` as MessageKey)}</span>
                  </button>
                );
              })}
            </div>
            <p className="text-[11px] text-zinc-400 pt-0.5">
              {t(`rerunStage.stageDesc.${stage}` as MessageKey)}
            </p>
          </div>

          {/* Target range selector */}
          <div className="space-y-2 p-3 rounded-xl bg-sunken/70 border border-line">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span className="font-medium text-zinc-200">{t('rerunStage.scopeLabel')}</span>
              <div className="flex items-center gap-1.5">
                {waveformRange && (
                  <button
                    type="button"
                    onClick={handleUseWaveform}
                    className="px-2 py-0.5 rounded bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/30 text-[11px] cursor-pointer"
                  >
                    {t('rerunStage.useWaveformSelection')} ({formatClock(waveformRange.start)}–{formatClock(waveformRange.end)})
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleUsePlayhead}
                  className="px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-300 border border-line text-[11px] cursor-pointer"
                >
                  {t('rerunStage.usePlayheadWindow')}
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <button
                type="button"
                data-testid="rerun-scope-full"
                onClick={() => setScope('full')}
                className={`px-3 py-2 rounded-lg border text-start transition-colors cursor-pointer ${
                  scope === 'full'
                    ? 'bg-indigo-600/20 border-indigo-500/60 text-indigo-200 font-medium'
                    : 'bg-surface border-line text-zinc-300 hover:border-zinc-600'
                }`}
              >
                <div>{t('rerunStage.scopeFull')}</div>
                <div className="text-[10px] font-mono text-zinc-400 mt-0.5" dir="ltr">
                  00:00 – {formatClock(duration)}
                </div>
              </button>

              <button
                type="button"
                data-testid="rerun-scope-range"
                onClick={() => setScope('range')}
                className={`px-3 py-2 rounded-lg border text-start transition-colors cursor-pointer ${
                  scope === 'range'
                    ? 'bg-emerald-500/15 border-emerald-500/60 text-emerald-200 font-medium'
                    : 'bg-surface border-line text-zinc-300 hover:border-zinc-600'
                }`}
              >
                <div>{t('rerunStage.scopeRange')}</div>
                <div className="text-[10px] font-mono text-emerald-300/80 mt-0.5" dir="ltr">
                  {startInput || '00:00'} – {endInput || formatClock(duration)}
                </div>
              </button>
            </div>

            {scope === 'range' && (
              <div className="pt-1 space-y-2">
                <div className="grid grid-cols-2 gap-3" dir="ltr">
                  <div>
                    <label className="block text-[11px] text-zinc-400 mb-1">{t('rerunStage.rangeStart')}</label>
                    <input
                      type="text"
                      data-testid="rerun-range-start-input"
                      value={startInput}
                      onChange={(e) => setStartInput(e.target.value)}
                      placeholder="00:00"
                      className="w-full px-2.5 py-1.5 rounded-lg bg-surface border border-line font-mono text-zinc-100 focus:outline-none focus:border-emerald-500"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-zinc-400 mb-1">{t('rerunStage.rangeEnd')}</label>
                    <input
                      type="text"
                      data-testid="rerun-range-end-input"
                      value={endInput}
                      onChange={(e) => setEndInput(e.target.value)}
                      placeholder={formatClock(duration)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-surface border border-line font-mono text-zinc-100 focus:outline-none focus:border-emerald-500"
                    />
                  </div>
                </div>
                {!rangeValid ? (
                  <p className="text-[11px] text-rose-400">{t('rerunStage.rangeInvalid')}</p>
                ) : (
                  <p className="text-[11px] text-emerald-300/90">
                    {t('rerunStage.preserveOutsideNote', {
                      start: formatClock(parsedStart ?? 0),
                      end: formatClock(clampedEnd ?? duration),
                    })}
                  </p>
                )}
              </div>
            )}
          </div>

          {/* Stage-specific options */}
          {stage === 'SCANNING_ONSCREEN' && (
            <div className="space-y-3 p-3 rounded-xl bg-sunken/40 border border-line">
              {hasPgsSubtitles ? (
                <div className="space-y-2.5 pb-2 border-b border-line/60">
                  <span className="block font-medium text-zinc-200">{t('config.ocrSourceLabel')}</span>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5" role="radiogroup">
                    <button
                      type="button"
                      role="radio"
                      aria-checked={ocrSourceMode !== 'video_frames'}
                      onClick={() => setOcrSourceMode('pgs')}
                      className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-medium text-start transition-colors cursor-pointer ${
                        ocrSourceMode !== 'video_frames'
                          ? 'bg-cyan-500/20 border-cyan-500/60 text-cyan-200'
                          : 'bg-surface border-line text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      {t('config.ocrSourcePgs')}
                    </button>
                    <button
                      type="button"
                      role="radio"
                      aria-checked={ocrSourceMode === 'video_frames'}
                      onClick={() => setOcrSourceMode('video_frames')}
                      className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-medium text-start transition-colors cursor-pointer ${
                        ocrSourceMode === 'video_frames'
                          ? 'bg-indigo-600/20 border-indigo-500/60 text-indigo-200'
                          : 'bg-surface border-line text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      {t('config.ocrSourceVideoFallback')}
                    </button>
                  </div>
                  {ocrSourceMode !== 'video_frames' && (
                    <div className="space-y-2 pt-1">
                      <div>
                        <label className="block text-[11px] text-zinc-400 mb-1">
                          {t('config.pgsTrackLabel')}
                        </label>
                        <select
                          value={selectedPgsStream != null ? String(selectedPgsStream) : ''}
                          onChange={(e) =>
                            setSelectedPgsStream(e.target.value ? Number(e.target.value) : null)
                          }
                          className="w-full px-2.5 py-1.5 rounded-lg bg-surface border border-line text-zinc-100"
                        >
                          {pgsTracks.map((tr) => {
                            const subIdx = tr.subtitle_index ?? tr.index;
                            const isForced = Boolean(
                              tr.is_forced || tr.forced || /forced|signs/i.test(tr.title || '')
                            );
                            const langLabel = tr.language ? tr.language.toUpperCase() : 'UND';
                            return (
                              <option key={subIdx} value={String(subIdx)}>
                                #{subIdx} {tr.title || langLabel} ({langLabel})
                                {isForced ? ` [${t('config.pgsForcedBadge')}]` : ''}
                              </option>
                            );
                          })}
                        </select>
                      </div>
                      <label className="flex items-center gap-2.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={pgsForcedOnly}
                          onChange={(e) => setPgsForcedOnly(e.target.checked)}
                          className="rounded border-zinc-600 bg-surface text-cyan-500"
                        />
                        <span className="text-zinc-200">{t('config.pgsForcedOnlyTitle')}</span>
                      </label>
                      <div>
                        <label className="block text-[11px] text-zinc-400 mb-1">
                          {t('config.pgsEngineLabel')}
                        </label>
                        <select
                          value={pgsOcrMode}
                          onChange={(e) => setPgsOcrMode(e.target.value as PgsOcrMode)}
                          className="w-full px-2.5 py-1.5 rounded-lg bg-surface border border-line text-zinc-100"
                        >
                          <option value="vision_batch">{t('config.pgsEngineVisionBatch')}</option>
                          <option value="local" disabled={systemInfo?.pgs_local_ocr_available === false}>
                            {t('config.pgsEngineLocal')}
                          </option>
                        </select>
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-[11px] text-zinc-400">{t('config.noPgsFallbackNote')}</p>
              )}
              {(!hasPgsSubtitles || ocrSourceMode === 'video_frames') && (
                <>
                  <div>
                    <label className="block font-medium text-zinc-200 mb-1.5">
                      {t('config.onscreenSensitivityLabel')}
                    </label>
                    <div className="grid grid-cols-3 gap-1.5">
                      {[
                        { val: 1, label: t('config.onscreenSensitivityStrict') },
                        { val: 2, label: t('config.onscreenSensitivityBalanced') },
                        { val: 3, label: t('config.onscreenSensitivityBroad') },
                      ].map((opt) => (
                        <button
                          key={opt.val}
                          type="button"
                          onClick={() => setSensitivity(opt.val)}
                          className={`px-2.5 py-1.5 rounded-lg border text-[11px] transition-colors cursor-pointer ${
                            sensitivity === opt.val
                              ? 'bg-indigo-600/20 border-indigo-500/50 text-indigo-200 font-medium'
                              : 'bg-surface border-line text-zinc-400 hover:text-zinc-200'
                          }`}
                        >
                          {opt.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <label className="flex items-start gap-2.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={scanBurned}
                      onChange={(e) => setScanBurned(e.target.checked)}
                      className="mt-0.5 rounded border-zinc-600 bg-surface text-indigo-500"
                    />
                    <div>
                      <div className="font-medium text-zinc-200">{t('rerunStage.scanBurnedTitle')}</div>
                      <div className="text-[11px] text-zinc-400">{t('rerunStage.scanBurnedDesc')}</div>
                    </div>
                  </label>

                  <label className="flex items-center gap-2.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={forceVision}
                      onChange={(e) => setForceVision(e.target.checked)}
                      className="rounded border-zinc-600 bg-surface text-indigo-500"
                    />
                    <span className="text-zinc-200">{t('rerunStage.forceVisionTitle')}</span>
                  </label>
                </>
              )}

              {hasTranslations && (
                <label className="flex items-center gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoTranslate}
                    onChange={(e) => setAutoTranslate(e.target.checked)}
                    className="rounded border-zinc-600 bg-surface text-indigo-500"
                  />
                  <span className="text-zinc-200">
                    {t('rerunStage.autoTranslateTitle', { lang: activeJob.target_language })}
                  </span>
                </label>
              )}
            </div>
          )}

          {stage === 'TRANSCRIBING' && (
            <div className="space-y-3 p-3 rounded-xl bg-sunken/40 border border-line">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-[11px] text-zinc-400 mb-1">
                    {t('config.transcriptionEngineLabel')}
                  </label>
                  <select
                    value={provider}
                    onChange={(e) => setProvider(e.target.value as TranscriptionProvider)}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-surface border border-line text-zinc-100"
                  >
                    <option value="faster_whisper">Faster-Whisper</option>
                    <option value="whisperx">WhisperX</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] text-zinc-400 mb-1">{t('config.whisperModel')}</label>
                  <select
                    value={whisperModel}
                    onChange={(e) => setWhisperModel(e.target.value)}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-surface border border-line text-zinc-100"
                  >
                    {whisperModels.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <label className="block text-[11px] text-zinc-400 mb-1">{t('config.vocalIsolationTitle')}</label>
                <select
                  value={vocalMode}
                  onChange={(e) => setVocalMode(e.target.value as AudioProcessingMode)}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-surface border border-line text-zinc-100"
                >
                  <option value="off">{t('config.audioModeOff')}</option>
                  <option value="auto">{t('config.vocalModeAuto')}</option>
                  <option value="on">{t('config.audioModeOn')}</option>
                </select>
              </div>

              <label className="flex items-center gap-2.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={highSpeech}
                  onChange={(e) => setHighSpeech(e.target.checked)}
                  className="rounded border-zinc-600 bg-surface text-indigo-500"
                />
                <span className="text-zinc-200">{t('config.highSpeechSensitivityTitle')}</span>
              </label>

              {hasTranslations && (
                <label className="flex items-center gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoTranslate}
                    onChange={(e) => setAutoTranslate(e.target.checked)}
                    className="rounded border-zinc-600 bg-surface text-indigo-500"
                  />
                  <span className="text-zinc-200">
                    {t('rerunStage.autoTranslateTitle', { lang: activeJob.target_language })}
                  </span>
                </label>
              )}
            </div>
          )}

          {stage === 'DIARIZING' && (
            <div className="grid grid-cols-2 gap-3 p-3 rounded-xl bg-sunken/40 border border-line">
              <div>
                <label className="block text-[11px] text-zinc-400 mb-1">{t('rerunStage.minSpeakers')}</label>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={minSpeakers}
                  onChange={(e) => setMinSpeakers(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-surface border border-line text-zinc-100"
                />
              </div>
              <div>
                <label className="block text-[11px] text-zinc-400 mb-1">{t('rerunStage.maxSpeakers')}</label>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={maxSpeakers}
                  onChange={(e) => setMaxSpeakers(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-surface border border-line text-zinc-100"
                />
              </div>
            </div>
          )}

          {stage === 'TRANSLATING' && (
            <div className="p-3 rounded-xl bg-sunken/40 border border-line">
              <label className="flex items-center gap-2.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={rebuildGlossary}
                  onChange={(e) => setRebuildGlossary(e.target.checked)}
                  className="rounded border-zinc-600 bg-surface text-indigo-500"
                />
                <span className="text-zinc-200">{t('rerunStage.rebuildGlossary')}</span>
              </label>
            </div>
          )}
        </div>

        <div className="px-5 py-3.5 border-t border-line bg-sunken/50 flex items-center justify-end gap-2">
          <button
            type="button"
            onClick={closeDialog}
            className="px-3.5 py-1.5 rounded-lg border border-line bg-surface hover:bg-zinc-800 text-zinc-300 text-xs font-medium cursor-pointer"
          >
            {t('rerunStage.cancel')}
          </button>
          <button
            type="submit"
            disabled={!rangeValid || submitting}
            data-testid="rerun-stage-submit"
            className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white text-xs font-semibold shadow-sm cursor-pointer"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            {submitting
              ? t('rerunStage.starting')
              : scope === 'range' && parsedStart !== null && clampedEnd !== null
                ? t('rerunStage.runRangeBtn', {
                    start: formatClock(parsedStart),
                    end: formatClock(clampedEnd),
                  })
                : t('rerunStage.runFullBtn')}
          </button>
        </div>
      </form>
    </div>
  );
};
