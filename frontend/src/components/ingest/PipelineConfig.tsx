import React, { useEffect, useState } from 'react';
import { LanguageChips } from './LanguageChips';
import type { OcrSourceMode, OnscreenPosition, PgsOcrMode, TranscriptionProvider } from '../../types';
import { api } from '../../services/api';
import { useJobStore } from '../../store/useJobStore';
import { useUiStore } from '../../store/useUiStore';
import { useSettingsStore } from '../../store/useSettingsStore';
import { useT, formatUsd } from '../../i18n';
import type { MessageKey } from '../../i18n';
import { useCostEstimate } from '../../hooks/useCostEstimate';
import { SOURCE_LANGUAGES, TARGET_LANGUAGES, extraLanguagesFor, sameLanguage, isSameExplicitLanguage } from './languages';
import {
  inferProviderFromModelId,
  isProviderReady,
  modelLabel,
  providerKeyEnvLabel,
  thinkingLabel,
} from '../settings/labels';
import { SyncOptions } from './SyncOptions';
import { GenrePresets } from './GenrePresets';
import { AlertTriangle, Sparkles, Settings, Mic, Key, Play, Loader2, FileText, Coins, Users, Layers, ChevronDown, ChevronUp } from 'lucide-react';

/** Accessible on/off switch with a title and a one-line description. */
export const FeatureToggle: React.FC<{
  icon: string;
  title: string;
  description: string;
  checked: boolean;
  onChange: (value: boolean) => void;
  note?: React.ReactNode;
  children?: React.ReactNode;
  testId?: string;
}> = ({ icon, title, description, checked, onChange, note, children, testId }) => (
  <div
    className={`min-w-0 overflow-hidden p-3 rounded-lg border transition-colors ${
      checked ? 'bg-indigo-500/10 border-indigo-500/40' : 'bg-surface border-line hover:border-zinc-600'
    }`}
  >
    <label className="flex items-start gap-3 cursor-pointer">
      <span className="text-lg leading-none mt-0.5" aria-hidden>
        {icon}
      </span>
      <span className="flex-1 min-w-0">
        <span className="block text-xs font-semibold text-zinc-200">{title}</span>
        <span className="block text-[11px] text-zinc-400 mt-0.5 leading-relaxed">{description}</span>
        {note && <span className="block text-[11px] mt-1">{note}</span>}
      </span>
      <input
        type="checkbox"
        role="switch"
        aria-checked={checked}
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        data-testid={testId}
        className="sr-only peer"
      />
      <span
        className={`relative mt-0.5 inline-flex h-5 w-9 flex-shrink-0 rounded-full transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-indigo-500 ${
          checked ? 'bg-indigo-600' : 'bg-zinc-700'
        }`}
        aria-hidden
      >
        <span
          className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-all ${checked ? 'start-4.5' : 'start-0.5'}`}
        />
      </span>
    </label>
    {children}
  </div>
);

const selectClass =
  'w-full bg-surface border border-line rounded-lg px-3 py-2 text-zinc-200 focus:outline-none focus:border-indigo-500';

export const PipelineConfig: React.FC = () => {
  const pipelineConfig = useJobStore((s) => s.pipelineConfig);
  const updatePipelineConfig = useJobStore((s) => s.updatePipelineConfig);
  const createAndStartJob = useJobStore((s) => s.createAndStartJob);
  const probeResult = useJobStore((s) => s.probeResult);
  const batchProbes = useJobStore((s) => s.batchProbes);
  const systemInfo = useJobStore((s) => s.systemInfo);
  const isLoading = useJobStore((s) => s.isLoading);
  const syncing = useJobStore((s) => s.ingestMode === 'sync');
  const syncFile = useJobStore((s) => s.syncFile);
  const syncLanguage = useJobStore((s) => s.syncLanguage);
  const syncUseGemini = useJobStore((s) => s.syncUseGemini);
  const [seriesProfiles, setSeriesProfiles] = useState<string[]>([]);
  useEffect(() => {
    api.listGlossaryProfiles().then(setSeriesProfiles).catch(() => setSeriesProfiles([]));
  }, []);
  const appSettings = useSettingsStore((s) => s.settings);
  const catalog = useSettingsStore((s) => s.catalog);
  const setView = useUiStore((s) => s.setView);
  const language = useUiStore((s) => s.language);
  const t = useT();

  const [showKeyOverride, setShowKeyOverride] = useState(false);
  const [advancedAudioOpen, setAdvancedAudioOpen] = useState(false);
  const [dualSourceEnName, setDualSourceEnName] = useState<string | null>(null);
  const [dualSourceArName, setDualSourceArName] = useState<string | null>(null);
  const [activeSection, setActiveSection] = useState<'all' | 'workflow' | 'transcription' | 'translation'>('all');
  const activeTranslationProvider =
    appSettings?.translation.provider || inferProviderFromModelId(appSettings?.translation.model) || 'google';
  const activeVisionProvider =
    appSettings?.vision.provider || inferProviderFromModelId(appSettings?.vision.model) || activeTranslationProvider;
  const isTranslationReady = isProviderReady(
    systemInfo,
    activeTranslationProvider,
    pipelineConfig.gemini_api_key_override,
  );
  const isVisionReady = isProviderReady(
    systemInfo,
    activeVisionProvider,
    pipelineConfig.gemini_api_key_override,
  );
  const whisperModels = systemInfo?.whisper_models?.length
    ? systemInfo.whisper_models
    : ['tiny', 'base', 'small', 'medium', 'large-v3-turbo', 'ivrit-ai/whisper-large-v3-turbo-ct2', 'large-v3'];
  // Mirrors the backend's choice: a text-based forced/"signs" track beats scanning frames
  const forcedTrack = (probeResult?.subtitle_streams || []).find(
    (s) => s.text_based && (s.forced || /forced|signs/i.test(s.title || ''))
  );
  const pgsTracks = (probeResult?.subtitle_streams || []).filter(
    (s) => s.is_pgs || s.codec_name === 'hdmv_pgs_subtitle'
  );
  const hasPgsSubtitles = Boolean(probeResult?.has_pgs_subtitles || pgsTracks.length > 0);
  const hasSdhSubtitles = Boolean(
    probeResult?.has_sdh_subtitles ||
      (probeResult?.subtitle_streams || []).some(
        (s) =>
          s.text_based &&
          !(s.forced || s.is_forced || /forced|signs/i.test(s.title || '')) &&
          (s.is_sdh || s.hearing_impaired || /sdh|hearing|deaf|\(cc\)|\[cc\]/i.test(s.title || ''))
      )
  );
  const effectiveOcrSource: 'pgs' | 'video_frames' = hasPgsSubtitles
    ? pipelineConfig.ocr_source_mode === 'video_frames'
      ? 'video_frames'
      : 'pgs'
    : 'video_frames';
  const selectedPgsTrackIndex =
    pipelineConfig.selected_pgs_stream ?? pgsTracks[0]?.subtitle_index ?? pgsTracks[0]?.index ?? null;
  const pgsOcrMode: PgsOcrMode = pipelineConfig.pgs_ocr_mode ?? 'vision_batch';
  // Embedded text-based full dialogue subtitle tracks that can be extracted directly
  const dialogueTracks = (probeResult?.subtitle_streams || []).filter(
    (s) => s.text_based && !s.forced && !/forced|signs|commentary|director/i.test(s.title || '')
  );
  const dialogueTrack =
    dialogueTracks.find((s) => s.index === pipelineConfig.selected_subtitle_stream) || dialogueTracks[0];
  const dialogueTrackLabel = dialogueTrack
    ? (dialogueTrack.title || dialogueTrack.language?.toUpperCase() || `#${dialogueTrack.index}`) +
      (dialogueTrack.language &&
      dialogueTrack.title &&
      !dialogueTrack.title.toLowerCase().includes(dialogueTrack.language.toLowerCase())
        ? ` (${dialogueTrack.language.toUpperCase()})`
        : '')
    : '';
  const translationWithoutKey = pipelineConfig.enable_translation && !isTranslationReady;

  const activeProbes = batchProbes.length > 0 ? batchProbes : probeResult ? [probeResult] : [];
  const hasEmbeddedSubtitles = activeProbes.some((p) => (p.subtitle_streams ?? []).some((s) => s.text_based));
  const dualSourceFeatureEnabled = systemInfo?.dual_source_pivot_enabled === true && hasEmbeddedSubtitles;
  const isSubtitlesFirstMode =
    !syncing && dualSourceFeatureEnabled && Boolean(pipelineConfig.enable_dual_source_pivot);
  const isEmbeddedOnlyMode =
    !syncing &&
    !isSubtitlesFirstMode &&
    Boolean(dialogueTrack) &&
    pipelineConfig.use_embedded_subtitles !== false &&
    !pipelineConfig.supplement_with_whisper;
  const needsWhisper = syncing || (!isSubtitlesFirstMode && !isEmbeddedOnlyMode);
  const showRadioComms = needsWhisper;
  const showAcousticDiarization =
    !syncing && !isSubtitlesFirstMode && !(isEmbeddedOnlyMode && hasSdhSubtitles);
  const showTranscriptionTab = needsWhisper || showAcousticDiarization;

  useEffect(() => {
    if (
      (activeSection === 'transcription' && !showTranscriptionTab) ||
      (activeSection === 'workflow' && (!dualSourceFeatureEnabled || syncing))
    ) {
      setActiveSection('all');
    }
  }, [activeSection, showTranscriptionTab, dualSourceFeatureEnabled, syncing]);

  const isBatch = activeProbes.length > 1 && !syncing;
  const totalDuration = activeProbes.reduce((sum, p) => sum + (p.duration || 0), 0);
  const hasLocalPath = activeProbes.some((p) => !p.is_upload);

  // Syncing a file in another language than the speech asks Gemini to match its lines
  const syncGeminiLines =
    syncing && syncFile && syncUseGemini && !sameLanguage(syncLanguage || syncFile.language, pipelineConfig.source_language)
      ? syncFile.cue_count
      : 0;
  const estimate = useCostEstimate(
    probeResult
      ? {
          duration_seconds: totalDuration,
          enable_translation: syncing ? false : pipelineConfig.enable_translation,
          detect_onscreen_text: pipelineConfig.detect_onscreen_text,
          has_forced_track: !!forcedTrack,
          sync_lines: syncGeminiLines,
          cost_saver_mode: appSettings?.cost_saver_mode,
          settings: appSettings,
        }
      : null
  );
  const cannotLaunch = syncing && !syncFile;

  if (!probeResult) return null;

  const translationModel = appSettings?.translation.model;
  const translationInfo = catalog.find(
    (m) => (m.provider || 'google') === activeTranslationProvider && m.id === translationModel
  );
  const estimateStages = estimate ? Object.entries(estimate.stages) : [];
  const sectionTabs = [
    { id: 'all' as const, label: t('config.sectionAll') },
    ...(!syncing && dualSourceFeatureEnabled
      ? [{ id: 'workflow' as const, label: t('config.sectionWorkflow') }]
      : []),
    ...(showTranscriptionTab ? [{ id: 'transcription' as const, label: t('config.sectionTranscription') }] : []),
    { id: 'translation' as const, label: t('config.sectionTranslation') },
  ];
  const showWhisperCard = needsWhisper && (activeSection === 'all' || activeSection === 'transcription');
  const showTranslationCard = activeSection === 'all' || activeSection === 'translation';
  const showBottomComms = showRadioComms && (activeSection === 'all' || activeSection === 'transcription');
  const showBottomDiarization =
    showAcousticDiarization && (activeSection === 'all' || activeSection === 'transcription');
  const showBottomOnscreen =
    activeSection === 'all' || activeSection === 'workflow' || activeSection === 'transcription';
  const visibleBottomCount =
    (showBottomComms ? 1 : 0) + (showBottomDiarization ? 1 : 0) + (showBottomOnscreen ? 1 : 0);

  return (
    <div className="bg-surface border border-line rounded-xl p-5 shadow-lg space-y-6">
      <div className="flex items-center justify-between border-b border-line pb-3">
        <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
          <Settings className="w-4 h-4 text-indigo-400" />
          {t('config.title')}
        </h2>
        <span className="text-xs text-zinc-400">{t('config.subtitle')}</span>
      </div>

      {isBatch && (
        <div
          data-testid="pipeline-batch-banner"
          className="p-3 rounded-lg bg-indigo-500/10 border border-indigo-500/35 flex items-start gap-3 text-xs"
        >
          <Layers className="w-4 h-4 text-indigo-400 flex-shrink-0 mt-0.5" />
          <div className="space-y-0.5 min-w-0">
            <div className="font-semibold text-indigo-200">
              {t('config.batchBannerTitle', { count: activeProbes.length })}
            </div>
            <p className="text-[11px] text-zinc-300 leading-relaxed">{t('config.batchBannerDesc')}</p>
          </div>
        </div>
      )}

      {/* Organized Section Filter Bar (shown only when multiple technical sections are active) */}
      {sectionTabs.length > 2 && (
        <div className="flex flex-wrap items-center gap-1.5" role="tablist" data-testid="pipeline-section-tabs">
          {sectionTabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeSection === tab.id}
              data-testid={`pipeline-tab-${tab.id}`}
              onClick={() => setActiveSection(tab.id)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                activeSection === tab.id
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'bg-sunken border border-line text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      )}

      {!syncing && (activeSection === 'all' || activeSection === 'workflow') && (
        <GenrePresets
          pipelineConfig={pipelineConfig}
          whisperModels={whisperModels}
          onApply={updatePipelineConfig}
        />
      )}

      {/* Embedded-Only Dual-Source Workflow Card (shown only when embedded text subtitles exist) */}
      {!syncing && dualSourceFeatureEnabled && (activeSection === 'all' || activeSection === 'workflow') && (
        <div
          data-testid="dual-source-workflow-card"
          className="p-4 rounded-xl bg-sunken border border-indigo-500/30 space-y-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-semibold text-zinc-100">{t('config.dualSourceModeTitle')}</h3>
              <p className="text-[11px] text-zinc-400 mt-0.5">
                {pipelineConfig.enable_dual_source_pivot
                  ? t('config.dualSourceModeDescSubtitles')
                  : t('config.dualSourceModeDescAsr')}
              </p>
            </div>
            <div className="inline-flex bg-surface p-1 rounded-lg border border-line" role="radiogroup">
              <button
                type="button"
                role="radio"
                aria-checked={Boolean(pipelineConfig.enable_dual_source_pivot)}
                data-testid="dual-source-pivot-toggle"
                onClick={() => updatePipelineConfig({ enable_dual_source_pivot: true, use_embedded_subtitles: true })}
                className={`px-3 py-1.5 rounded text-xs font-medium transition-colors cursor-pointer ${
                  pipelineConfig.enable_dual_source_pivot
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {t('config.dualSourceModeSubtitlesFirst')}
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={!pipelineConfig.enable_dual_source_pivot}
                data-testid="dual-source-direct-asr-toggle"
                onClick={() => updatePipelineConfig({ enable_dual_source_pivot: false, use_embedded_subtitles: false })}
                className={`px-3 py-1.5 rounded text-xs font-medium transition-colors cursor-pointer ${
                  !pipelineConfig.enable_dual_source_pivot
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {t('config.dualSourceModeDirectAsr')}
              </button>
            </div>
          </div>

          {Boolean(pipelineConfig.enable_dual_source_pivot) && (
            <div className="pt-3 border-t border-indigo-500/20 space-y-3 text-xs">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div>
                  <label className="block text-zinc-400 mb-1 font-medium">
                    {t('config.dualSourceFallbackOrderLabel')}
                  </label>
                  <select
                    data-testid="dual-source-fallback-order-select"
                    value={(pipelineConfig.dual_source_fallback_languages || ['ar', 'ru', 'pl', 'es', 'fr']).join(',')}
                    onChange={(e) =>
                      updatePipelineConfig({ dual_source_fallback_languages: e.target.value.split(',') })
                    }
                    className={selectClass}
                  >
                    <option value="ar,ru,pl,es,fr">AR → RU → PL → ES → FR</option>
                    <option value="ar,es,fr,ru,pl">AR → ES → FR → RU → PL</option>
                    <option value="ru,pl,es,fr,ar">RU → PL → ES → FR → AR</option>
                  </select>
                </div>

                <label className="flex items-start gap-2.5 p-2 rounded-lg bg-surface border border-line cursor-pointer select-none">
                  <input
                    type="checkbox"
                    data-testid="dual-source-smart-asr-toggle"
                    checked={pipelineConfig.dual_source_smart_asr_fallback !== false}
                    onChange={(e) =>
                      updatePipelineConfig({ dual_source_smart_asr_fallback: e.target.checked })
                    }
                    className="mt-0.5 w-4 h-4 rounded border-zinc-700 text-indigo-600 focus:ring-indigo-500 bg-zinc-800 cursor-pointer"
                  />
                  <span className="min-w-0">
                    <span className="block font-medium text-zinc-200">
                      {t('config.dualSourceSmartAsrFallbackTitle')}
                    </span>
                    <span className="block text-[11px] text-zinc-400">
                      {t('config.dualSourceSmartAsrFallbackDesc')}
                    </span>
                  </span>
                </label>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <div className="p-2 rounded bg-surface border border-line flex items-center justify-between gap-2">
                  <label className="flex-1 min-w-0 cursor-pointer">
                    <span className="block font-medium text-zinc-300 truncate">
                      {dualSourceEnName ? `${t('config.dualSourceLoaded')}: ${dualSourceEnName}` : t('config.dualSourceEnLabel')}
                    </span>
                    <input
                      type="file"
                      accept=".srt"
                      data-testid="dual-source-en-input"
                      className="sr-only"
                      onChange={async (e) => {
                        const file = e.target.files?.[0];
                        if (!file) return;
                        const txt = await file.text();
                        setDualSourceEnName(file.name);
                        updatePipelineConfig({ dual_source_en_srt: txt });
                      }}
                    />
                  </label>
                  {pipelineConfig.dual_source_en_srt && (
                    <button
                      type="button"
                      onClick={() => {
                        setDualSourceEnName(null);
                        updatePipelineConfig({ dual_source_en_srt: null });
                      }}
                      className="text-[11px] text-zinc-400 hover:text-zinc-200 underline cursor-pointer"
                    >
                      {t('config.dualSourceClear')}
                    </button>
                  )}
                </div>

                <div className="p-2 rounded bg-surface border border-line flex items-center justify-between gap-2">
                  <label className="flex-1 min-w-0 cursor-pointer">
                    <span className="block font-medium text-zinc-300 truncate">
                      {dualSourceArName ? `${t('config.dualSourceLoaded')}: ${dualSourceArName}` : t('config.dualSourceArLabel')}
                    </span>
                    <input
                      type="file"
                      accept=".srt"
                      data-testid="dual-source-ar-input"
                      className="sr-only"
                      onChange={async (e) => {
                        const file = e.target.files?.[0];
                        if (!file) return;
                        const txt = await file.text();
                        setDualSourceArName(file.name);
                        updatePipelineConfig({ dual_source_ar_srt: txt });
                      }}
                    />
                  </label>
                  {pipelineConfig.dual_source_ar_srt && (
                    <button
                      type="button"
                      onClick={() => {
                        setDualSourceArName(null);
                        updatePipelineConfig({ dual_source_ar_srt: null });
                      }}
                      className="text-[11px] text-zinc-400 hover:text-zinc-200 underline cursor-pointer"
                    >
                      {t('config.dualSourceClear')}
                    </button>
                  )}
                </div>
              </div>

              {dialogueTrack && (
                <div
                  data-testid="dual-source-embedded-detected"
                  className="p-2.5 rounded-lg bg-emerald-500/10 border border-emerald-500/35 space-y-2"
                >
                  <div className="flex items-start gap-2 text-[11px] text-emerald-300 leading-relaxed">
                    <FileText className="w-4 h-4 mt-0.5 shrink-0 text-emerald-400" />
                    <span>{t('config.dualSourceEmbeddedPriorityNote', { name: dialogueTrackLabel })}</span>
                  </div>
                  {hasSdhSubtitles && (
                    <p className="text-[11px] text-emerald-200/90" data-testid="sdh-speakers-hint">
                      {t('config.sdhSpeakersHint')}
                    </p>
                  )}
                  {dialogueTracks.length > 1 && (
                    <div>
                      <label className="block text-zinc-400 mb-1 text-[11px] font-medium">
                        {t('config.selectEmbeddedTrack')}
                      </label>
                      <select
                        data-testid="dual-source-embedded-track-select"
                        value={
                          pipelineConfig.selected_subtitle_stream == null
                            ? 'auto'
                            : String(pipelineConfig.selected_subtitle_stream)
                        }
                        onChange={(e) =>
                          updatePipelineConfig({
                            selected_subtitle_stream: e.target.value === 'auto' ? null : Number(e.target.value),
                          })
                        }
                        className={selectClass}
                      >
                        <option value="auto">
                          {t('config.embeddedAutoTrack', {
                            name:
                              dialogueTracks[0].title ||
                              dialogueTracks[0].language?.toUpperCase() ||
                              `#${dialogueTracks[0].index}`,
                          })}
                        </option>
                        {dialogueTracks.map((tr) => (
                          <option key={tr.index} value={String(tr.index)}>
                            #{tr.index} {tr.title || tr.language?.toUpperCase() || t('streams.subtitles')}
                            {tr.language ? ` (${tr.language.toUpperCase()})` : ''} · {tr.codec_name}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Embedded Subtitle Source Selector (promoted above Whisper so hiding Whisper never hides source selection) */}
      {!syncing &&
        !isSubtitlesFirstMode &&
        Boolean(dialogueTrack) &&
        (activeSection === 'all' || activeSection === 'workflow' || activeSection === 'transcription') && (
          <div
            data-testid="embedded-subtitles-source-card"
            className={`p-3.5 rounded-xl border text-xs space-y-2.5 transition-colors ${
              pipelineConfig.use_embedded_subtitles !== false
                ? 'bg-emerald-500/10 border-emerald-500/40'
                : 'bg-sunken border-line'
            }`}
          >
            <label className="flex items-start justify-between gap-3 cursor-pointer select-none">
              <span className="flex items-start gap-2.5 min-w-0">
                <FileText
                  className={`w-4 h-4 mt-0.5 shrink-0 ${
                    pipelineConfig.use_embedded_subtitles !== false ? 'text-emerald-400' : 'text-zinc-400'
                  }`}
                />
                <span className="space-y-0.5">
                  <span className="block font-semibold text-zinc-200">{t('config.useEmbeddedTitle')}</span>
                  <span className="block text-[11px] text-zinc-400 leading-relaxed">
                    {t('config.useEmbeddedDescription')}
                  </span>
                </span>
              </span>
              <input
                type="checkbox"
                role="switch"
                data-testid="use-embedded-subtitles-toggle"
                aria-checked={pipelineConfig.use_embedded_subtitles !== false}
                checked={pipelineConfig.use_embedded_subtitles !== false}
                onChange={(e) => updatePipelineConfig({ use_embedded_subtitles: e.target.checked })}
                className="sr-only peer"
              />
              <span
                className={`relative mt-0.5 inline-flex h-5 w-9 flex-shrink-0 rounded-full transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-emerald-500 ${
                  pipelineConfig.use_embedded_subtitles !== false ? 'bg-emerald-600' : 'bg-zinc-700'
                }`}
                aria-hidden
              >
                <span
                  className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-all ${
                    pipelineConfig.use_embedded_subtitles !== false ? 'start-4.5' : 'start-0.5'
                  }`}
                />
              </span>
            </label>

            {pipelineConfig.use_embedded_subtitles !== false ? (
              <div className="pt-2.5 border-t border-emerald-500/20 space-y-2 text-[11px]">
                <p className="text-emerald-300 font-medium">
                  {t('config.embeddedDialogueFound', {
                    name: dialogueTrackLabel,
                  })}
                </p>
                {hasSdhSubtitles && !pipelineConfig.supplement_with_whisper && (
                  <p className="text-emerald-200/90" data-testid="sdh-speakers-hint">
                    {t('config.sdhSpeakersHint')}
                  </p>
                )}
                {dialogueTracks.length > 1 && (
                  <div>
                    <label className="block text-zinc-400 mb-1 font-medium">{t('config.selectEmbeddedTrack')}</label>
                    <select
                      value={
                        pipelineConfig.selected_subtitle_stream == null
                          ? 'auto'
                          : String(pipelineConfig.selected_subtitle_stream)
                      }
                      onChange={(e) =>
                        updatePipelineConfig({
                          selected_subtitle_stream: e.target.value === 'auto' ? null : Number(e.target.value),
                        })
                      }
                      className={selectClass}
                    >
                      <option value="auto">
                        {t('config.embeddedAutoTrack', {
                          name:
                            dialogueTracks[0].title ||
                            dialogueTracks[0].language?.toUpperCase() ||
                            `#${dialogueTracks[0].index}`,
                        })}
                      </option>
                      {dialogueTracks.map((tr) => (
                        <option key={tr.index} value={String(tr.index)}>
                          #{tr.index} {tr.title || tr.language?.toUpperCase() || t('streams.subtitles')}
                          {tr.language ? ` (${tr.language.toUpperCase()})` : ''} · {tr.codec_name}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                <label className="flex items-start justify-between gap-3 pt-2 border-t border-emerald-500/20 cursor-pointer select-none">
                  <span className="space-y-0.5">
                    <span className="block font-semibold text-zinc-200">{t('config.supplementWithWhisperTitle')}</span>
                    <span className="block text-zinc-400 text-[10px] leading-relaxed">
                      {t('config.supplementWithWhisperDesc')}
                    </span>
                  </span>
                  <input
                    type="checkbox"
                    data-testid="supplement-with-whisper-checkbox"
                    checked={pipelineConfig.supplement_with_whisper ?? false}
                    onChange={(e) => updatePipelineConfig({ supplement_with_whisper: e.target.checked })}
                    className="mt-0.5 w-4 h-4 rounded border-zinc-700 text-emerald-600 focus:ring-emerald-500 bg-zinc-800 cursor-pointer"
                  />
                </label>
              </div>
            ) : (
              <p className="pt-2 border-t border-line text-[11px] text-amber-300/90 font-medium">
                {t('config.embeddedWhipserActive')}
              </p>
            )}
          </div>
        )}

      <div className={showWhisperCard && showTranslationCard ? 'grid grid-cols-1 md:grid-cols-2 gap-6' : 'grid grid-cols-1 gap-6'}>
        {/* Transcription & Audio */}
        {showWhisperCard && (
        <div data-testid="whisper-transcription-card" className="space-y-4 p-4 rounded-xl bg-sunken border border-line">
          <div className="flex items-center gap-2 text-xs font-semibold text-zinc-200 border-b border-line pb-2">
            <Mic className="w-4 h-4 text-indigo-400" />
            {pipelineConfig.transcription_provider === 'whisperx' ? t('config.whisperxTitle') : t('config.whisperTitle')}
          </div>
          <div className="space-y-3 text-xs">
            <div>
              <label htmlFor="transcription-provider-select" className="block text-zinc-400 mb-1 font-medium">
                {t('config.transcriptionEngineLabel')}
              </label>
              <select
                id="transcription-provider-select"
                data-testid="transcription-provider-select"
                value={pipelineConfig.transcription_provider ?? 'faster_whisper'}
                onChange={(e) =>
                  updatePipelineConfig({ transcription_provider: e.target.value as TranscriptionProvider })
                }
                className={selectClass}
              >
                <option value="faster_whisper">{t('config.engineFasterWhisper')}</option>
                <option value="whisperx">{t('config.engineWhisperX')}</option>
              </select>
              {pipelineConfig.transcription_provider === 'whisperx' && (
                <div className="mt-1.5 space-y-1 text-[11px] leading-snug">
                  <p className="text-indigo-300/90" dir="auto">{t('config.engineWhisperXHint')}</p>
                  {systemInfo?.whisperx_available === false && (
                    <p className="text-amber-300" dir="auto">{t('config.engineWhisperXFallbackNote')}</p>
                  )}
                </div>
              )}
            </div>
            <div>
              <label className="block text-zinc-400 mb-1 font-medium">{t('config.whisperModel')}</label>
              <select
                value={pipelineConfig.whisper_model}
                onChange={(e) => updatePipelineConfig({ whisper_model: e.target.value })}
                className={selectClass}
              >
                {whisperModels.map((m) => (
                  <option key={m} value={m}>
                    {m in
                    {
                      tiny: 1,
                      base: 1,
                      small: 1,
                      medium: 1,
                      'large-v3-turbo': 1,
                      'ivrit-ai/whisper-large-v3-turbo-ct2': 1,
                      'large-v3': 1,
                    }
                      ? t(`whisperModels.${m}` as MessageKey)
                      : m}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-zinc-400 mb-1 font-medium">{t('config.sourceLanguage')}</label>
              <select
                value={pipelineConfig.source_language}
                onChange={(e) => updatePipelineConfig({ source_language: e.target.value })}
                className={selectClass}
              >
                {SOURCE_LANGUAGES.map((l) => (
                  <option key={l.value} value={l.value}>
                    {l.value === 'auto' ? t('languages.auto') : l.label}
                  </option>
                ))}
              </select>
              {pipelineConfig.source_language === 'he' &&
                pipelineConfig.whisper_model !== 'ivrit-ai/whisper-large-v3-turbo-ct2' &&
                whisperModels.includes('ivrit-ai/whisper-large-v3-turbo-ct2') && (
                  <div
                    data-testid="hebrew-model-banner"
                    className="mt-2 p-2 rounded-lg bg-amber-500/10 border border-amber-500/30 flex items-center justify-between gap-2 text-[11px] text-amber-200"
                  >
                    <span>{t('config.hebrewModelHint')}</span>
                    <button
                      type="button"
                      data-testid="use-ivrit-model"
                      onClick={() => updatePipelineConfig({ whisper_model: 'ivrit-ai/whisper-large-v3-turbo-ct2' })}
                      className="px-2 py-1 rounded bg-amber-500/20 hover:bg-amber-500/30 border border-amber-400/40 text-amber-100 font-semibold whitespace-nowrap cursor-pointer"
                    >
                      {t('config.hebrewModelSwitch')}
                    </button>
                  </div>
                )}
            </div>
            {(() => {
              const vocalMode =
                pipelineConfig.vocal_isolation_mode ?? (pipelineConfig.vocal_isolation ? 'on' : 'off');
              const smartAudioOn = pipelineConfig.comms_boost_mode === 'auto' || vocalMode === 'auto';
              const hasAdvancedOverrides =
                !pipelineConfig.vad_filter ||
                Boolean(pipelineConfig.high_speech_sensitivity) ||
                Boolean(pipelineConfig.vocal_isolation) ||
                vocalMode !== 'off';
              const isVocalActive = vocalMode !== 'off';

              return (
                <>
                  <div
                    className={`p-2.5 rounded-lg border transition-colors ${
                      smartAudioOn
                        ? 'bg-teal-500/10 border-teal-500/40'
                        : 'bg-surface border-line hover:border-zinc-600'
                    }`}
                  >
                    <label className="flex items-start justify-between gap-3 cursor-pointer">
                      <span className="min-w-0">
                        <span className="text-zinc-200 font-semibold block">{t('config.smartAudioTitle')}</span>
                        <span className="text-[11px] text-zinc-400 block mt-0.5 leading-relaxed">
                          {t('config.smartAudioDesc')}
                        </span>
                      </span>
                      <input
                        type="checkbox"
                        role="switch"
                        data-testid="smart-audio-toggle"
                        aria-checked={smartAudioOn}
                        checked={smartAudioOn}
                        onChange={(e) => {
                          if (e.target.checked) {
                            updatePipelineConfig({
                              comms_boost: false,
                              comms_boost_mode: 'auto',
                            });
                          } else {
                            updatePipelineConfig({
                              comms_boost: false,
                              comms_boost_mode: 'off',
                              vocal_isolation: false,
                              vocal_isolation_mode: 'off',
                            });
                          }
                        }}
                        className="sr-only peer"
                      />
                      <span
                        className={`relative mt-0.5 inline-flex h-5 w-9 flex-shrink-0 rounded-full transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-teal-500 ${
                          smartAudioOn ? 'bg-teal-600' : 'bg-zinc-700'
                        }`}
                        aria-hidden
                      >
                        <span
                          className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-all ${
                            smartAudioOn ? 'start-4.5' : 'start-0.5'
                          }`}
                        />
                      </span>
                    </label>
                  </div>

                  <div className="pt-1">
                    <button
                      type="button"
                      data-testid="advanced-audio-toggle"
                      aria-expanded={advancedAudioOpen}
                      onClick={() => setAdvancedAudioOpen((o) => !o)}
                      className="w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-surface hover:bg-zinc-800/70 border border-line/80 text-[11px] font-medium text-zinc-300 transition-colors cursor-pointer"
                    >
                      <span className="flex items-center gap-2">
                        <span>{t('config.advancedAudioToggle')}</span>
                        {hasAdvancedOverrides && (
                          <span className="w-1.5 h-1.5 rounded-full bg-indigo-400" aria-hidden />
                        )}
                      </span>
                      {advancedAudioOpen ? (
                        <ChevronUp className="w-3.5 h-3.5 text-zinc-400" />
                      ) : (
                        <ChevronDown className="w-3.5 h-3.5 text-zinc-400" />
                      )}
                    </button>

                    {advancedAudioOpen && (
                      <div
                        data-testid="advanced-audio-panel"
                        className="mt-2 p-2.5 rounded-lg bg-surface/70 border border-line/80 space-y-2.5"
                      >
                        <label className="flex items-center justify-between gap-3 cursor-pointer">
                          <span>
                            <span className="text-zinc-300 font-medium block">{t('config.vad')}</span>
                            <span className="text-[11px] text-zinc-500 block">{t('config.vadHint')}</span>
                          </span>
                          <input
                            type="checkbox"
                            data-testid="vad-filter-checkbox"
                            checked={pipelineConfig.vad_filter}
                            onChange={(e) => updatePipelineConfig({ vad_filter: e.target.checked })}
                            className="w-4 h-4 rounded border-zinc-700 text-indigo-600 focus:ring-indigo-500 bg-zinc-800 cursor-pointer"
                          />
                        </label>

                        <label className="pt-2 border-t border-line/50 flex items-start justify-between gap-3 cursor-pointer">
                          <span>
                            <span className="text-zinc-300 font-medium block">{t('config.highSpeechSensitivityTitle')}</span>
                            <span className="text-[11px] text-zinc-500 block">{t('config.highSpeechSensitivityDesc')}</span>
                            {smartAudioOn && (
                              <span className="text-[11px] text-teal-400 block mt-0.5">
                                {t('config.highSpeechAutoActiveNote')}
                              </span>
                            )}
                          </span>
                          <input
                            type="checkbox"
                            data-testid="high-speech-sensitivity-checkbox"
                            checked={pipelineConfig.high_speech_sensitivity ?? false}
                            onChange={(e) => updatePipelineConfig({ high_speech_sensitivity: e.target.checked })}
                            className="mt-0.5 w-4 h-4 rounded border-zinc-700 text-indigo-600 focus:ring-indigo-500 bg-zinc-800 cursor-pointer"
                          />
                        </label>

                        <div
                          className={`p-2.5 rounded-lg border transition-colors space-y-2 ${
                            isVocalActive
                              ? 'bg-indigo-500/10 border-indigo-500/40'
                              : 'bg-sunken border-line hover:border-zinc-600'
                          }`}
                        >
                          <label className="flex items-start justify-between gap-3 cursor-pointer">
                            <span className="min-w-0">
                              <span className="text-zinc-200 font-semibold block">{t('config.vocalIsolationTitle')}</span>
                              <span className="text-[11px] text-zinc-400 block mt-0.5 leading-relaxed">
                                {t('config.vocalIsolationDesc')}
                              </span>
                            </span>
                            <input
                              type="checkbox"
                              role="switch"
                              data-testid="vocal-isolation-toggle"
                              aria-checked={isVocalActive}
                              checked={isVocalActive}
                              onChange={(e) => {
                                const nextMode = e.target.checked ? 'on' : 'off';
                                updatePipelineConfig({
                                  vocal_isolation: nextMode === 'on',
                                  vocal_isolation_mode: nextMode,
                                });
                              }}
                              className="sr-only peer"
                            />
                            <span
                              className={`relative mt-0.5 inline-flex h-5 w-9 flex-shrink-0 rounded-full transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-indigo-500 ${
                                isVocalActive ? 'bg-indigo-600' : 'bg-zinc-700'
                              }`}
                              aria-hidden
                            >
                              <span
                                className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-all ${
                                  isVocalActive ? 'start-4.5' : 'start-0.5'
                                }`}
                              />
                            </span>
                          </label>
                          <div className="space-y-1.5 pt-2 border-t border-line/60">
                            <span className="block text-[11px] text-zinc-400 font-medium">{t('config.audioModeLabel')}</span>
                            <select
                              data-testid="vocal-isolation-mode-select"
                              value={vocalMode}
                              onChange={(e) => {
                                const m = e.target.value as 'off' | 'auto' | 'on';
                                updatePipelineConfig({
                                  vocal_isolation: m === 'on',
                                  vocal_isolation_mode: m,
                                });
                              }}
                              className="w-full min-w-0 max-w-full truncate bg-zinc-800 border border-zinc-700 rounded px-2.5 py-1.5 text-[11px] text-zinc-200 focus:outline-none focus:border-indigo-500 cursor-pointer"
                            >
                              <option value="off">{t('config.audioModeOff')}</option>
                              <option value="auto">{t('config.vocalModeAuto')}</option>
                              <option value="on">{t('config.audioModeOn')}</option>
                            </select>
                          </div>
                          {isVocalActive && systemInfo?.vocal_isolation_available === false && (
                            <p className="text-[11px] text-amber-300 leading-snug" dir="auto">
                              {t('config.vocalIsolationFallbackNote')}
                            </p>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                </>
              );
            })()}

            <div className="pt-2 border-t border-line/60">
              <label
                htmlFor="transcription-context-glossary"
                className="text-zinc-300 mb-1 font-medium flex items-center gap-1.5"
              >
                <FileText className="w-3.5 h-3.5 text-indigo-400" />
                {t('config.contextGlossaryLabel')}
              </label>
              <textarea
                id="transcription-context-glossary"
                data-testid="transcription-context-glossary"
                rows={2}
                dir="auto"
                value={pipelineConfig.initial_prompt ?? pipelineConfig.context_notes ?? ''}
                onChange={(e) =>
                  updatePipelineConfig({
                    initial_prompt: e.target.value,
                    context_notes: e.target.value,
                  })
                }
                placeholder={t('config.contextGlossaryPlaceholder')}
                className="w-full bg-surface border border-line rounded-lg p-2 text-xs text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-indigo-500 resize-none"
              />
              <p className="mt-1 text-[11px] text-zinc-500 leading-snug">{t('config.contextGlossaryHint')}</p>
            </div>
          </div>
        </div>
        )}

        {/* Translation (or, when syncing a file, how its lines are matched) */}
        {showTranslationCard && (syncing ? (
          <SyncOptions />
        ) : (
        <div className="space-y-4 p-4 rounded-xl bg-sunken border border-line">
          <div className="flex items-center justify-between border-b border-line pb-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-zinc-200">
              <Sparkles className="w-4 h-4 text-indigo-400" />
              {t('config.translationTitle')}
            </div>
            <label className="flex items-center gap-2 cursor-pointer">
              <span className="text-[11px] text-zinc-400">{t('config.enable')}</span>
              <input
                type="checkbox"
                checked={pipelineConfig.enable_translation}
                onChange={(e) => updatePipelineConfig({ enable_translation: e.target.checked })}
                className="w-4 h-4 rounded border-zinc-700 text-indigo-600 focus:ring-indigo-500 bg-zinc-800 cursor-pointer"
              />
            </label>
          </div>

          {pipelineConfig.enable_translation ? (
            <div className={!showWhisperCard ? 'grid grid-cols-1 md:grid-cols-2 gap-4 text-xs' : 'space-y-3 text-xs'}>
              <div className="space-y-3">
              <div>
                <label className="block text-zinc-400 mb-1 font-medium">{t('config.targetLanguage')}</label>
                <select
                  value={pipelineConfig.target_language}
                  onChange={(e) => updatePipelineConfig({ target_language: e.target.value })}
                  className={selectClass}
                >
                  {TARGET_LANGUAGES.map((l) => (
                    <option key={l.value} value={l.value}>
                      {l.label}
                    </option>
                  ))}
                </select>
                <div className="mt-3" data-testid="extra-languages">
                  <label className="block text-zinc-400 mb-1 font-medium">{t('languageCopies.alsoTranslateTo')}</label>
                  <LanguageChips
                    value={extraLanguagesFor(pipelineConfig.extra_target_languages, pipelineConfig.target_language)}
                    onChange={(next) => updatePipelineConfig({ extra_target_languages: next })}
                    exclude={pipelineConfig.target_language}
                    testIdPrefix="extra-lang"
                  />
                  <p className="mt-1 text-[11px] text-zinc-500 leading-relaxed">{t('languageCopies.alsoTranslateHint')}</p>
                </div>
                {isSameExplicitLanguage(pipelineConfig.source_language, pipelineConfig.target_language) && (
                  <div
                    data-testid="same-lang-polish-banner"
                    className="mt-2 p-2.5 rounded-lg bg-cyan-500/10 border border-cyan-500/30 space-y-1.5 text-[11px]"
                  >
                    <div className="font-semibold text-cyan-200">{t('config.sameLangPolishTitle')}</div>
                    <p className="text-cyan-300/90 leading-relaxed">{t('config.sameLangPolishDesc')}</p>
                    <button
                      type="button"
                      data-testid="disable-translation-btn"
                      onClick={() => updatePipelineConfig({ enable_translation: false })}
                      className="px-2 py-1 rounded bg-surface hover:bg-zinc-800 border border-line text-zinc-200 font-medium cursor-pointer"
                    >
                      {t('config.sameLangDisableAi')}
                    </button>
                  </div>
                )}
              </div>

              <div className="p-2.5 rounded-lg bg-surface border border-line space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[11px] text-zinc-300 min-w-0 truncate">
                    {appSettings
                      ? t('config.modelSummary', {
                          model: modelLabel(catalog, appSettings.translation.model),
                          thinking: thinkingLabel(t, appSettings.translation.thinking, translationInfo),
                        }) + (appSettings.translation.flex ? ` · ${t('settings.flexTag')}` : '')
                      : t('config.models')}
                  </span>
                  <div className="flex items-center gap-2">
                    <span
                      className={`inline-flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded ${
                        isTranslationReady ? 'bg-emerald-500/15 text-emerald-400' : 'bg-amber-500/15 text-amber-400'
                      }`}
                      title={providerKeyEnvLabel(activeTranslationProvider)}
                    >
                      <Key className="w-2.5 h-2.5" />
                      {isTranslationReady ? t('config.keyLoaded') : t('config.keyMissing')}
                    </span>
                    <button
                      type="button"
                      onClick={() => setView('settings')}
                      className="text-[11px] text-indigo-400 hover:text-indigo-300 underline cursor-pointer whitespace-nowrap"
                    >
                      {t('config.changeInSettings')}
                    </button>
                  </div>
                </div>
                {translationWithoutKey && (
                  <div className="flex items-start gap-1.5 text-[11px] text-amber-300 pt-1 border-t border-line/60">
                    <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0 mt-0.5" />
                    <span>{t('config.noKeyWarning')}</span>
                  </div>
                )}
                {activeTranslationProvider === 'google' && (
                  <div className="pt-1 border-t border-line/60 space-y-1.5">
                    <div className="flex items-center justify-between text-[10px] text-zinc-400">
                      <span dir="ltr">{providerKeyEnvLabel(activeTranslationProvider)}</span>
                      <button
                        type="button"
                        onClick={() => setShowKeyOverride(!showKeyOverride)}
                        className="text-indigo-400 hover:text-indigo-300 underline cursor-pointer"
                      >
                        {showKeyOverride ? t('config.hideOverride') : t('config.overrideKey')}
                      </button>
                    </div>
                    {(showKeyOverride || translationWithoutKey) && (
                      <input
                        type="password"
                        dir="ltr"
                        placeholder={t('config.keyPlaceholder')}
                        value={pipelineConfig.gemini_api_key_override || ''}
                        onChange={(e) => updatePipelineConfig({ gemini_api_key_override: e.target.value })}
                        className="w-full bg-sunken border border-line rounded px-2.5 py-1.5 text-xs text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-indigo-500 font-mono"
                      />
                    )}
                  </div>
                )}
              </div>

              <div>
                <label className="text-zinc-400 mb-1 font-medium flex items-center gap-1.5">
                  <Users className="w-3.5 h-3.5 text-zinc-400" />
                  {t('config.series')}
                </label>
                <input
                  dir="auto"
                  list="series-profiles"
                  value={pipelineConfig.glossary_profile || ''}
                  onChange={(e) => updatePipelineConfig({ glossary_profile: e.target.value })}
                  placeholder={t('config.seriesPlaceholder')}
                  data-testid="series-profile"
                  className="w-full bg-surface border border-line rounded-lg px-2.5 py-1.5 text-xs text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-indigo-500"
                />
                <datalist id="series-profiles">
                  {seriesProfiles.map((p) => (
                    <option key={p} value={p} />
                  ))}
                </datalist>
                <p className="mt-1 text-[11px] text-zinc-500">{t('config.seriesHelp')}</p>
              </div>
              </div>

              <div className="space-y-3">
              <div>
                <label className="text-zinc-400 mb-1 font-medium flex items-center gap-1.5">
                  <FileText className="w-3.5 h-3.5 text-zinc-400" />
                  {t('config.notes')}
                </label>
                <textarea
                  rows={2}
                  dir="auto"
                  value={pipelineConfig.context_notes ?? pipelineConfig.initial_prompt ?? ''}
                  onChange={(e) =>
                    updatePipelineConfig({
                      context_notes: e.target.value,
                      initial_prompt: e.target.value,
                    })
                  }
                  placeholder={t('config.notesPlaceholder')}
                  className="w-full bg-surface border border-line rounded-lg p-2 text-xs text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-indigo-500 resize-none"
                />
              </div>

              <label className="flex items-start gap-2.5 pt-2.5 border-t border-line/40 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={pipelineConfig.convert_to_metric ?? false}
                  onChange={(e) => updatePipelineConfig({ convert_to_metric: e.target.checked })}
                  className="mt-0.5 rounded border-zinc-700 text-indigo-500 focus:ring-indigo-400 bg-zinc-800 cursor-pointer"
                />
                <div className="space-y-0.5">
                  <span className="text-zinc-200 font-medium text-xs flex items-center gap-1.5">
                    <span>📏</span>
                    <span>{t('config.metricTitle')}</span>
                  </span>
                  <span className="text-zinc-400 text-[11px] leading-relaxed block">
                    {t('config.metricDescription')}
                  </span>
                </div>
              </label>

              <label className="flex items-start gap-2.5 pt-2.5 border-t border-line/40 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={pipelineConfig.remove_sdh_speakers ?? false}
                  onChange={(e) => updatePipelineConfig({ remove_sdh_speakers: e.target.checked })}
                  className="mt-0.5 rounded border-zinc-700 text-indigo-500 focus:ring-indigo-400 bg-zinc-800 cursor-pointer"
                />
                <div className="space-y-0.5">
                  <span className="text-zinc-200 font-medium text-xs flex items-center gap-1.5">
                    <span>🔇</span>
                    <span>{t('config.removeSdhSpeakersTitle')}</span>
                  </span>
                  <span className="text-zinc-400 text-[11px] leading-relaxed block">
                    {t('config.removeSdhSpeakersDescription')}
                  </span>
                </div>
              </label>

              <label className="flex items-start gap-2.5 pt-2.5 border-t border-line/40 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={pipelineConfig.skip_end_credits ?? true}
                  onChange={(e) => updatePipelineConfig({ skip_end_credits: e.target.checked })}
                  className="mt-0.5 rounded border-zinc-700 text-indigo-500 focus:ring-indigo-400 bg-zinc-800 cursor-pointer"
                />
                <div className="space-y-0.5">
                  <span className="text-zinc-200 font-medium text-xs flex items-center gap-1.5">
                    <span>🎬</span>
                    <span>{t('config.skipEndCreditsTitle')}</span>
                  </span>
                  <span className="text-zinc-400 text-[11px] leading-relaxed block">
                    {t('config.skipEndCreditsDescription')}
                  </span>
                </div>
              </label>
              </div>
            </div>
          ) : (
            <div className="py-6 text-center text-zinc-500 text-xs">{t('config.translationDisabled')}</div>
          )}
        </div>
        ))}
      </div>

      {visibleBottomCount > 0 && (
      <div className={visibleBottomCount > 1 ? 'grid grid-cols-1 md:grid-cols-2 gap-3' : 'grid grid-cols-1 gap-3'}>
        {showBottomComms && (() => {
          const commsForcedOn = Boolean(pipelineConfig.comms_boost) || pipelineConfig.comms_boost_mode === 'on';
          return (
            <FeatureToggle
              icon="📻"
              title={t('config.commsTitle')}
              description={t('config.commsDescription')}
              checked={commsForcedOn}
              testId="radio-comms-toggle"
              onChange={(v) => {
                updatePipelineConfig({
                  comms_boost: v,
                  comms_boost_mode: v ? 'on' : 'off',
                });
              }}
            />
          );
        })()}
        {showBottomDiarization && (
        <FeatureToggle
          icon="🗣️"
          title={t('config.diarization')}
          description={t('config.diarizationDesc')}
          checked={!!pipelineConfig.enable_diarization}
          onChange={(v) => updatePipelineConfig({ enable_diarization: v })}
          testId="toggle-diarization"
          note={
            hasSdhSubtitles ? (
              <span className="text-emerald-300" data-testid="sdh-speakers-hint">
                {t('config.sdhSpeakersHint')}
              </span>
            ) : null
          }
        />
        )}
        {showBottomOnscreen && (
        <FeatureToggle
          icon="📺"
          title={syncing ? t('config.syncOnscreenTitle') : t('config.onscreenTitle')}
          description={syncing ? t('config.syncOnscreenDescription') : t('config.onscreenDescription')}
          checked={pipelineConfig.detect_onscreen_text}
          testId="detect-onscreen-toggle"
          onChange={(v) =>
            updatePipelineConfig({
              detect_onscreen_text: v,
              ...(v && hasPgsSubtitles && pipelineConfig.ocr_source_mode !== 'video_frames'
                ? {
                    ocr_source_mode: 'pgs' as OcrSourceMode,
                    selected_pgs_stream: selectedPgsTrackIndex,
                  }
                : {}),
            })
          }
          note={
            hasPgsSubtitles && !pipelineConfig.detect_onscreen_text ? (
              <span className="text-cyan-300" data-testid="pgs-detected-badge">
                {t('config.pgsDetectedNote')}
              </span>
            ) : pipelineConfig.detect_onscreen_text ? (
              forcedTrack && effectiveOcrSource !== 'pgs' ? (
                <span className="text-emerald-400">
                  {t('config.forcedFound', { name: forcedTrack.title || forcedTrack.language || `#${forcedTrack.index}` })}
                </span>
              ) : effectiveOcrSource === 'pgs' ? (
                pgsOcrMode === 'vision_batch' && !isVisionReady ? (
                  <span className="text-amber-300">{t('config.onscreenNeedsKey')}</span>
                ) : (
                  <span className="text-cyan-300" data-testid="pgs-detected-badge">
                    {t('config.pgsDetectedNote')}
                  </span>
                )
              ) : !isVisionReady ? (
                <span className="text-amber-300">{t('config.onscreenNeedsKey')}</span>
              ) : (
                <span className="text-zinc-400" data-testid="no-pgs-fallback-note">
                  {t('config.noPgsFallbackNote')}
                </span>
              )
            ) : null
          }
        >
          {pipelineConfig.detect_onscreen_text && hasPgsSubtitles && (
            <div className="mt-3 pt-3 border-t border-indigo-500/20 space-y-2.5 text-xs">
              <div>
                <span className="block text-zinc-300 font-medium mb-1.5">{t('config.ocrSourceLabel')}</span>
                <div
                  className="grid grid-cols-1 sm:grid-cols-2 gap-1.5"
                  role="radiogroup"
                  data-testid="ocr-source-mode-toggle"
                >
                  <button
                    type="button"
                    role="radio"
                    aria-checked={effectiveOcrSource === 'pgs'}
                    data-testid="ocr-source-pgs-btn"
                    onClick={() =>
                      updatePipelineConfig({
                        ocr_source_mode: 'pgs',
                        selected_pgs_stream: selectedPgsTrackIndex,
                      })
                    }
                    className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-medium text-start transition-colors cursor-pointer ${
                      effectiveOcrSource === 'pgs'
                        ? 'bg-cyan-500/20 border-cyan-500/60 text-cyan-200'
                        : 'bg-surface border-line text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {t('config.ocrSourcePgs')}
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={effectiveOcrSource === 'video_frames'}
                    data-testid="ocr-source-video-btn"
                    onClick={() => updatePipelineConfig({ ocr_source_mode: 'video_frames' })}
                    className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-medium text-start transition-colors cursor-pointer ${
                      effectiveOcrSource === 'video_frames'
                        ? 'bg-indigo-600/20 border-indigo-500/60 text-indigo-200'
                        : 'bg-surface border-line text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {t('config.ocrSourceVideoFallback')}
                  </button>
                </div>
              </div>

              {effectiveOcrSource === 'pgs' && (
                <div className="space-y-2.5 pt-1">
                  <div>
                    <label htmlFor="pgs-track-select" className="block text-zinc-400 mb-1 font-medium">
                      {t('config.pgsTrackLabel')}
                    </label>
                    <select
                      id="pgs-track-select"
                      data-testid="pgs-track-select"
                      value={selectedPgsTrackIndex != null ? String(selectedPgsTrackIndex) : ''}
                      onChange={(e) =>
                        updatePipelineConfig({
                          selected_pgs_stream: e.target.value ? Number(e.target.value) : null,
                        })
                      }
                      className={selectClass}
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

                  <label className="flex items-start gap-2.5 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      data-testid="pgs-forced-only-checkbox"
                      checked={Boolean(pipelineConfig.pgs_forced_only)}
                      onChange={(e) => updatePipelineConfig({ pgs_forced_only: e.target.checked })}
                      className="mt-0.5 rounded border-zinc-700 text-cyan-500 focus:ring-cyan-400 bg-zinc-800 cursor-pointer"
                    />
                    <span className="space-y-0.5">
                      <span className="text-zinc-200 font-medium block">{t('config.pgsForcedOnlyTitle')}</span>
                      <span className="text-zinc-400 text-[11px] leading-relaxed block">
                        {t('config.pgsForcedOnlyDesc')}
                      </span>
                    </span>
                  </label>

                  <div>
                    <label htmlFor="pgs-ocr-mode-select" className="block text-zinc-400 mb-1 font-medium">
                      {t('config.pgsEngineLabel')}
                    </label>
                    <select
                      id="pgs-ocr-mode-select"
                      data-testid="pgs-ocr-mode-select"
                      value={pgsOcrMode}
                      onChange={(e) => updatePipelineConfig({ pgs_ocr_mode: e.target.value as PgsOcrMode })}
                      className={selectClass}
                    >
                      <option value="vision_batch">{t('config.pgsEngineVisionBatch')}</option>
                      <option value="local" disabled={systemInfo?.pgs_local_ocr_available === false}>
                        {t('config.pgsEngineLocal')}
                      </option>
                    </select>
                    {pgsOcrMode === 'vision_batch' && appSettings?.vision && (
                      <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] text-zinc-400">
                        <span className="truncate">
                          {t('config.pgsVisionProviderSummary', {
                            provider: appSettings.vision.provider || activeVisionProvider,
                            model: modelLabel(catalog, appSettings.vision.model),
                          })}
                        </span>
                        <button
                          type="button"
                          onClick={() => setView('settings')}
                          className="text-indigo-400 hover:text-indigo-300 underline cursor-pointer whitespace-nowrap"
                        >
                          {t('config.changeInSettings')}
                        </button>
                      </div>
                    )}
                    {pgsOcrMode === 'local' && systemInfo?.pgs_local_ocr_available === false && (
                      <p className="mt-1 text-[11px] text-amber-300">{t('config.pgsEngineLocalUnavailable')}</p>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}
          {pipelineConfig.detect_onscreen_text && !forcedTrack && effectiveOcrSource === 'video_frames' && (
            <div className="mt-3 pt-3 border-t border-indigo-500/20 space-y-2 text-xs">
              <div className="flex items-center justify-between text-zinc-300 font-medium">
                <span>{t('config.onscreenSensitivityLabel')}</span>
                <span className="text-indigo-400 font-semibold text-[11px]">
                  {(pipelineConfig.onscreen_sensitivity ?? 2) === 1 && t('config.onscreenSensitivityStrict')}
                  {(pipelineConfig.onscreen_sensitivity ?? 2) === 2 && t('config.onscreenSensitivityBalanced')}
                  {(pipelineConfig.onscreen_sensitivity ?? 2) === 3 && t('config.onscreenSensitivityBroad')}
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={3}
                step={1}
                value={pipelineConfig.onscreen_sensitivity ?? 2}
                onChange={(e) => updatePipelineConfig({ onscreen_sensitivity: Number(e.target.value) })}
                className="w-full accent-indigo-500 cursor-pointer"
              />
              <div className="flex justify-between text-[10px] text-zinc-400">
                <button
                  type="button"
                  onClick={() => updatePipelineConfig({ onscreen_sensitivity: 1 })}
                  className={`hover:text-zinc-200 cursor-pointer ${(pipelineConfig.onscreen_sensitivity ?? 2) === 1 ? 'text-indigo-300 font-bold' : ''}`}
                >
                  1 · {t('config.onscreenSensitivityStrict')}
                </button>
                <button
                  type="button"
                  onClick={() => updatePipelineConfig({ onscreen_sensitivity: 2 })}
                  className={`hover:text-zinc-200 cursor-pointer ${(pipelineConfig.onscreen_sensitivity ?? 2) === 2 ? 'text-indigo-300 font-bold' : ''}`}
                >
                  2 · {t('config.onscreenSensitivityBalanced')}
                </button>
                <button
                  type="button"
                  onClick={() => updatePipelineConfig({ onscreen_sensitivity: 3 })}
                  className={`hover:text-zinc-200 cursor-pointer ${(pipelineConfig.onscreen_sensitivity ?? 2) === 3 ? 'text-indigo-300 font-bold' : ''}`}
                >
                  3 · {t('config.onscreenSensitivityBroad')}
                </button>
              </div>
              <p className="text-[11px] text-zinc-400 leading-relaxed">
                {(pipelineConfig.onscreen_sensitivity ?? 2) === 1 && t('config.onscreenSensitivityDescStrict')}
                {(pipelineConfig.onscreen_sensitivity ?? 2) === 2 && t('config.onscreenSensitivityDescBalanced')}
                {(pipelineConfig.onscreen_sensitivity ?? 2) === 3 && t('config.onscreenSensitivityDescBroad')}
              </p>
            </div>
          )}
          {pipelineConfig.detect_onscreen_text && (
            <>
              <label className="flex items-start gap-2.5 mt-3 pt-3 border-t border-indigo-500/20 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={pipelineConfig.allow_onscreen_overlap ?? true}
                  onChange={(e) => updatePipelineConfig({ allow_onscreen_overlap: e.target.checked })}
                  className="mt-0.5 rounded border-zinc-700 text-indigo-500 focus:ring-indigo-400 bg-zinc-800 cursor-pointer"
                />
                <div className="space-y-0.5">
                  <span className="text-zinc-200 font-medium text-xs block">
                    {t('config.onscreenOverlapTitle')}
                  </span>
                  <span className="text-zinc-400 text-[11px] leading-relaxed block">
                    {t('config.onscreenOverlapDescription')}
                  </span>
                </div>
              </label>

              <div className="pt-2.5 mt-2.5 border-t border-indigo-500/20 flex items-center justify-between text-xs">
                <span className="text-zinc-300 font-medium">
                  {t('config.onscreenPositionLabel')}
                </span>
                <select
                  value={pipelineConfig.onscreen_position || 'top_center'}
                  onChange={(e) => updatePipelineConfig({ onscreen_position: e.target.value as OnscreenPosition })}
                  className="bg-zinc-800 border border-zinc-700 rounded px-2 py-1 text-xs text-zinc-200 focus:outline-none focus:border-indigo-500 cursor-pointer"
                >
                  <option value="top_center">{t('settings.pos.top_center')}</option>
                  <option value="middle_right">{t('settings.pos.middle_right')}</option>
                  <option value="middle_left">{t('settings.pos.middle_left')}</option>
                  <option value="top_right">{t('settings.pos.top_right')}</option>
                  <option value="top_left">{t('settings.pos.top_left')}</option>
                </select>
              </div>
            </>
          )}
        </FeatureToggle>
        )}
      </div>
      )}

      {!syncing && hasLocalPath && (
        <div data-testid="auto-save-srt-toggle-wrapper">
          <FeatureToggle
            icon="💾"
            title={t('config.autoSaveSrtTitle')}
            description={t('config.autoSaveSrtDescription')}
            checked={Boolean(pipelineConfig.auto_save_srt)}
            onChange={(v) => updatePipelineConfig({ auto_save_srt: v })}
          />
        </div>
      )}

      {/* Cost estimate for this file */}
      {estimate && (
        <div className="p-3 rounded-lg bg-sunken border border-line text-xs flex items-start gap-3" data-testid="file-estimate">
          <Coins className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
          <div className="flex-1 min-w-0">
            {estimateStages.length === 0 ? (
              <span className="text-zinc-400">{t('config.estimateNone')}</span>
            ) : (
              <>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-zinc-300 font-medium">
                    {isBatch ? t('config.estimateBatchTitle', { count: activeProbes.length }) : t('config.estimateTitle')}
                  </span>
                  <span className="text-zinc-50 font-semibold" dir="ltr">
                    ≈ {formatUsd(estimate.total_cost_usd, language)}
                  </span>
                </div>
                <div className="mt-1 flex flex-wrap gap-x-4 gap-y-0.5 text-[11px] text-zinc-500">
                  {estimateStages.map(([stage, s]) => (
                    <span key={stage}>
                      {t(`stages.${stage}` as MessageKey)}: {modelLabel(catalog, s!.model)}
                      {s!.flex ? ` (${t('settings.flexTag')})` : ''} ·{' '}
                      <span dir="ltr">{formatUsd(s!.cost_usd, language)}</span>
                    </span>
                  ))}
                </div>
              </>
            )}
          </div>
        </div>
      )}

      <div className="pt-2 space-y-2">
        {cannotLaunch && <p className="text-center text-[11px] text-amber-300">{t('config.syncNeedFile')}</p>}
        <button
          onClick={createAndStartJob}
          disabled={isLoading || cannotLaunch}
          data-testid="launch"
          className="w-full py-3 px-6 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 disabled:opacity-60 text-white font-bold text-sm shadow-lg shadow-indigo-600/30 flex items-center justify-center gap-2 cursor-pointer transition-all active:scale-[0.99]"
        >
          {isLoading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              {t('config.launching')}
            </>
          ) : (
            <>
              <Play className="w-4 h-4 fill-white" />
              {syncing
                ? t('config.launchSync')
                : isBatch
                ? t('config.launchBatch', { count: activeProbes.length })
                : t('config.launch')}
            </>
          )}
        </button>
      </div>
    </div>
  );
};
