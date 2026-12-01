import React, { useEffect, useRef, useState } from 'react';
import { useJobStore } from '../../store/useJobStore';
import { useUiStore } from '../../store/useUiStore';
import { confirmDialog } from '../../store/useDialogStore';
import { useSettingsStore } from '../../store/useSettingsStore';
import { inferProviderFromModelId, isAnyAiReady, isProviderReady } from '../settings/labels';
import { api } from '../../services/api';
import { isActiveStatus, isRtlLanguage } from '../../types';
import type { OnscreenPosition } from '../../types';
import { TARGET_LANGUAGES } from '../ingest/languages';
import { useT } from '../../i18n';
import { GlossaryDialog } from './GlossaryDialog';
import { EmbedVideoDialog } from './EmbedVideoDialog';
import { LanguageCopiesDialog } from './LanguageCopiesDialog';
import { CreatorPackDialog } from './CreatorPackDialog';
import { AlertTriangle, BookmarkPlus, Sparkles, ChevronDown, Download, Film, FileText, FolderDown, Languages, LayoutTemplate, Loader2, RotateCw, ScrollText, Users } from 'lucide-react';

export const ExportToolbar: React.FC = () => {
  const activeJob = useJobStore((s) => s.activeJob);
  const applyRtlExport = useJobStore((s) => s.applyRtlExport);
  const setApplyRtlExport = useJobStore((s) => s.setApplyRtlExport);
  const retranslate = useJobStore((s) => s.retranslateActiveJob);
  const updateJobOnscreenPosition = useJobStore((s) => s.updateJobOnscreenPosition);
  const systemInfo = useJobStore((s) => s.systemInfo);
  const keyOverride = useJobStore((s) => s.pipelineConfig.gemini_api_key_override);
  const saveGlossary = useJobStore((s) => s.saveGlossary);
  const saveSpeakers = useJobStore((s) => s.saveSpeakers);
  const diarizeActiveJob = useJobStore((s) => s.diarizeActiveJob);
  const matchSpeakersActiveJob = useJobStore((s) => s.matchSpeakersActiveJob);
  const mergeSpeakersActiveJob = useJobStore((s) => s.mergeSpeakersActiveJob);
  const seekTo = useJobStore((s) => s.seekTo);
  const problemFilter = useJobStore((s) => s.problemFilter);
  const setProblemFilter = useJobStore((s) => s.setProblemFilter);
  const setSelectedSegmentIndex = useJobStore((s) => s.setSelectedSegmentIndex);
  const flushPendingEdits = useJobStore((s) => s.flushPendingEdits);
  const subtitleStyle = useUiStore((s) => s.subtitleStyle);
  const appSettings = useSettingsStore((s) => s.settings);
  const [targetLanguage, setTargetLanguage] = useState<string | null>(null);
  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [embedOpen, setEmbedOpen] = useState(false);
  const [copiesOpen, setCopiesOpen] = useState(false);
  const [savingMemory, setSavingMemory] = useState(false);
  const [creatorOpen, setCreatorOpen] = useState(false);
  const translateIntoLanguages = useJobStore((s) => s.translateIntoLanguages);
  const [moreExportsOpen, setMoreExportsOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveNote, setSaveNote] = useState<{ ok: boolean; text: string } | null>(null);
  const moreMenuRef = useRef<HTMLDivElement | null>(null);
  const t = useT();

  useEffect(() => {
    if (!moreExportsOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (moreMenuRef.current && !moreMenuRef.current.contains(e.target as Node)) {
        setMoreExportsOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMoreExportsOpen(false);
    };
    document.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [moreExportsOpen]);

  if (!activeJob) return null;

  const busy = isActiveStatus(activeJob.status);
  const hasSegments = activeJob.segments.some((s) => s.id);
  const hasTranslation = activeJob.segments.some((s) => s.translated_text);
  const failedCount = activeJob.segments.filter((s) => s.translation_failed).length;
  // Lines a translated export would still show in the original language
  const untranslatedCount = hasTranslation ? activeJob.segments.filter((s) => !s.translated_text).length : 0;
  const target = targetLanguage ?? activeJob.target_language;
  const isRtlSource = isRtlLanguage(activeJob.detected_language || activeJob.source_language);
  const isRtl = hasTranslation ? isRtlLanguage(target) : isRtlSource;
  const hasSpeakers = Boolean(activeJob.speakers && Object.keys(activeJob.speakers).length > 0);
  const activeProvider =
    appSettings?.translation.provider || inferProviderFromModelId(activeJob.gemini_model || appSettings?.translation.model);
  const canTranslate =
    isProviderReady(systemInfo, activeProvider, keyOverride) || isAnyAiReady(systemInfo, keyOverride);
  const onscreenPos: OnscreenPosition = activeJob.onscreen_position || 'top_center';

  const downloadFile = async (url: string) => {
    await flushPendingEdits();
    const a = document.createElement('a');
    a.href = url;
    a.download = '';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const showSaveNote = (ok: boolean, text: string) => {
    setSaveNote({ ok, text });
    setTimeout(() => setSaveNote((cur) => (cur?.text === text ? null : cur)), ok ? 6000 : 9000);
  };

  const saveToMemory = async () => {
    setSavingMemory(true);
    try {
      await flushPendingEdits();
      const { saved } = await api.saveToTranslationMemory(activeJob.id);
      showSaveNote(true, t('memory.savedProject', { count: saved }));
    } catch (e) {
      showSaveNote(false, e instanceof Error ? e.message : String(e));
    } finally {
      setSavingMemory(false);
    }
  };

  const saveNextToVideo = async () => {
    setSaving(true);
    try {
      await flushPendingEdits();
      const options = { format: 'srt' as const, use_translated: hasTranslation, apply_rtl: isRtl && applyRtlExport };
      let result = await api.saveNextToVideo(activeJob.id, options);
      if (!result.saved && result.exists) {
        const replace = await confirmDialog({
          title: t('toolbar.confirmOverwrite', { path: result.path }),
          confirmLabel: t('ux.replaceFile'),
          danger: true,
        });
        if (!replace) return;
        result = await api.saveNextToVideo(activeJob.id, { ...options, overwrite: true });
      }
      if (result.saved) showSaveNote(true, t('toolbar.savedNextToVideo', { path: result.path }));
    } catch (e) {
      showSaveNote(false, e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const translateAll = async () => {
    if (
      hasTranslation &&
      !(await confirmDialog({
        title: t('toolbar.confirmRetranslate', { count: activeJob.segments.length }),
        confirmLabel: t('ux.retranslate'),
      }))
    ) {
      return;
    }
    retranslate({ only_failed: false, target_language: target });
  };

  return (
    <div className="bg-surface border-t border-line p-3 px-4 flex flex-wrap items-center justify-between gap-3">
      {/* Translation controls */}
      <div className="flex items-center gap-2 flex-wrap">
        <Languages className="w-4 h-4 text-indigo-400" />
        <select
          value={target}
          onChange={(e) => setTargetLanguage(e.target.value)}
          disabled={busy}
          className="bg-sunken border border-line rounded-lg px-2 py-1.5 text-xs text-zinc-300 focus:outline-none focus:border-indigo-500"
          title={t('toolbar.targetLanguage')}
        >
          {!TARGET_LANGUAGES.some((l) => l.value === activeJob.target_language) && (
            <option value={activeJob.target_language}>{activeJob.target_language}</option>
          )}
          {TARGET_LANGUAGES.map((l) => (
            <option key={l.value} value={l.value}>
              {l.label}
            </option>
          ))}
        </select>
        <button
          onClick={() => void translateAll()}
          disabled={busy || !hasSegments || !canTranslate}
          title={canTranslate ? t('toolbar.translateTitle') : t('toolbar.needsKey')}
          className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer"
        >
          <Languages className="w-3.5 h-3.5" />
          {hasTranslation ? t('toolbar.retranslateAll') : t('toolbar.translate')}
        </button>
        {hasTranslation && (
          <button
            onClick={() => void saveToMemory()}
            disabled={busy || savingMemory}
            title={t('memory.saveProjectTitle')}
            data-testid="save-to-memory"
            className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer"
          >
            {savingMemory ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <BookmarkPlus className="w-3.5 h-3.5 text-emerald-400" />}
            {t('memory.saveProject')}
          </button>
        )}
        <button
          onClick={() => setCopiesOpen(true)}
          disabled={busy || !hasSegments || !canTranslate}
          title={canTranslate ? t('languageCopies.buttonTitle') : t('toolbar.needsKey')}
          data-testid="open-language-copies"
          className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer"
        >
          <Languages className="w-3.5 h-3.5 text-indigo-400" />
          {t('languageCopies.button')}
        </button>
        <button
          onClick={() => setGlossaryOpen(true)}
          disabled={busy || !hasSegments}
          title={t('glossary.openTitle')}
          data-testid="open-glossary"
          className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer"
        >
          <Users className="w-3.5 h-3.5 text-zinc-400" />
          {t('glossary.open')}
        </button>
        {failedCount > 0 && (
          <button
            onClick={() => retranslate({ only_failed: true })}
            disabled={busy || !canTranslate}
            className="flex items-center gap-1.5 px-3 py-1.5 bg-rose-500/15 hover:bg-rose-500/25 disabled:opacity-40 text-rose-300 border border-rose-500/30 rounded-lg text-xs font-medium transition-colors cursor-pointer"
          >
            <RotateCw className="w-3.5 h-3.5" />
            {t('toolbar.retranslateFailed', { count: failedCount })}
          </button>
        )}
        <div
          className="flex items-center gap-1.5 bg-sunken border border-line rounded-lg px-2 py-1 text-xs text-zinc-300"
          title={t('toolbar.onscreenPositionTitle')}
        >
          <LayoutTemplate className="w-3.5 h-3.5 text-cyan-400 flex-shrink-0" />
          <span className="text-[11px] text-zinc-400 whitespace-nowrap">{t('toolbar.onscreenPositionLabel')}</span>
          <select
            aria-label={t('toolbar.onscreenPositionLabel')}
            data-testid="studio-onscreen-position"
            value={onscreenPos}
            onChange={(e) => void updateJobOnscreenPosition(e.target.value as OnscreenPosition)}
            className="bg-transparent border-0 text-xs text-cyan-300 font-medium focus:outline-none cursor-pointer"
          >
            <option value="top_center" className="bg-zinc-900 text-zinc-200">{t('settings.pos.top_center')}</option>
            <option value="middle_right" className="bg-zinc-900 text-zinc-200">{t('settings.pos.middle_right')}</option>
            <option value="middle_left" className="bg-zinc-900 text-zinc-200">{t('settings.pos.middle_left')}</option>
            <option value="top_right" className="bg-zinc-900 text-zinc-200">{t('settings.pos.top_right')}</option>
            <option value="top_left" className="bg-zinc-900 text-zinc-200">{t('settings.pos.top_left')}</option>
          </select>
        </div>
      </div>

      {glossaryOpen && (
        <GlossaryDialog
          glossary={activeJob.glossary}
          profile={activeJob.glossary_profile}
          canTranslate={canTranslate}
          speakers={activeJob.speakers}
          segments={activeJob.segments}
          onSaveSpeakers={saveSpeakers}
          onDiarize={diarizeActiveJob}
          onMatchSpeakers={matchSpeakersActiveJob}
          onMergeSpeakers={mergeSpeakersActiveJob}
          onPreviewTime={(timeSeconds) => seekTo(timeSeconds, true)}
          onClose={() => setGlossaryOpen(false)}
          onSave={async (g, thenTranslate, profile) => {
            const ok = await saveGlossary(g, profile);
            if (!ok) return;
            setGlossaryOpen(false);
            if (thenTranslate) retranslate({ only_failed: false, target_language: target });
          }}
        />
      )}

      {creatorOpen && (
        <CreatorPackDialog
          jobId={activeJob.id}
          hasTranslation={hasTranslation}
          targetLanguage={activeJob.target_language}
          onClose={() => setCreatorOpen(false)}
          onSeek={(seconds) => seekTo(seconds, true)}
          onDownload={(url) => void downloadFile(url)}
        />
      )}

      {copiesOpen && (
        <LanguageCopiesDialog
          fileName={activeJob.file_name}
          targetLanguage={activeJob.enable_translation ? activeJob.target_language : null}
          onCancel={() => setCopiesOpen(false)}
          onSubmit={translateIntoLanguages}
        />
      )}

      {embedOpen && (
        <EmbedVideoDialog
          jobId={activeJob.id}
          isUpload={!!activeJob.is_upload}
          hasTranslation={hasTranslation}
          applyRtl={applyRtlExport}
          hasSpeakers={hasSpeakers}
          onClose={() => setEmbedOpen(false)}
          onDownload={downloadFile}
        />
      )}

      {/* Export */}
      <div className="flex items-center gap-2 flex-wrap">
        {untranslatedCount > 0 && (
          <button
            type="button"
            onClick={() => {
              const nextFilter = problemFilter === 'UNTRANSLATED' ? 'NONE' : 'UNTRANSLATED';
              setProblemFilter(nextFilter);
              if (nextFilter === 'UNTRANSLATED') {
                const firstUntranslated = activeJob.segments.find((s) => s.translation_failed || !s.translated_text?.trim());
                if (firstUntranslated) setSelectedSegmentIndex(firstUntranslated.index);
              }
            }}
            className={`flex items-center gap-1 text-[11px] px-2 py-1 rounded-lg border transition-colors cursor-pointer me-1 ${
              problemFilter === 'UNTRANSLATED'
                ? 'bg-amber-500/20 border-amber-400/60 text-amber-200 font-semibold'
                : 'bg-amber-500/10 hover:bg-amber-500/20 border-amber-500/30 text-amber-300'
            }`}
            data-testid="untranslated-note"
            title={t('toolbar.untranslatedTitle')}
          >
            <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0" />
            {busy
              ? t('toolbar.stillTranslating', { count: untranslatedCount })
              : t('toolbar.untranslated', { count: untranslatedCount })}
          </button>
        )}
        <label className="flex items-center gap-2 text-xs text-zinc-300 cursor-pointer select-none me-2" title={t('toolbar.rtlTitle')}>
          <input
            type="checkbox"
            checked={applyRtlExport}
            onChange={(e) => setApplyRtlExport(e.target.checked)}
            className="w-4 h-4 rounded border-zinc-700 text-indigo-600 focus:ring-indigo-500 bg-zinc-800"
          />
          <span className="font-medium">{t('toolbar.rtlFix')}</span>
          {isRtl && (
            <span className="text-[10px] bg-indigo-500/15 text-indigo-400 border border-indigo-500/30 px-1.5 rounded font-semibold">
              {t('toolbar.recommended')}
            </span>
          )}
        </label>

        {hasTranslation && (
          <button
            onClick={() => void downloadFile(api.getExportUrl(activeJob.id, 'srt', true, applyRtlExport))}
            disabled={!hasSegments}
            data-testid="export-translated-srt"
            className="flex items-center gap-1.5 px-3 py-1.5 bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 disabled:opacity-40 text-white rounded-lg text-xs font-semibold shadow-md shadow-indigo-600/20 transition-all cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            {t('toolbar.translatedSrt')}
          </button>
        )}
        {hasTranslation && (
          <button
            onClick={() => void downloadFile(api.getExportUrl(activeJob.id, 'srt', true, applyRtlExport, true))}
            disabled={!hasSegments}
            title={t('toolbar.bilingualSrtTitle')}
            data-testid="export-bilingual-srt"
            className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer"
          >
            <Languages className="w-3.5 h-3.5 text-indigo-300" />
            {t('toolbar.bilingualSrt')}
          </button>
        )}
        {hasSegments && (
          <button
            onClick={() => void saveNextToVideo()}
            disabled={!hasSegments || saving || !!activeJob.is_upload}
            title={activeJob.is_upload ? t('toolbar.saveNextToVideoUploaded') : t('toolbar.saveNextToVideoTitle')}
            data-testid="save-next-to-video"
            className="flex items-center gap-1.5 px-3 py-1.5 bg-indigo-600/15 hover:bg-indigo-600/25 disabled:opacity-40 text-indigo-200 border border-indigo-500/40 rounded-lg text-xs font-semibold transition-colors cursor-pointer disabled:cursor-not-allowed"
          >
            {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FolderDown className="w-3.5 h-3.5" />}
            {t('toolbar.saveNextToVideo')}
          </button>
        )}
        <button
          onClick={() => void flushPendingEdits().then(() => setCreatorOpen(true))}
          disabled={!hasSegments || busy}
          title={t('creator.buttonTitle')}
          data-testid="open-creator-pack"
          className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer disabled:cursor-not-allowed"
        >
          <Sparkles className="w-3.5 h-3.5 text-amber-400" />
          {t('creator.button')}
        </button>
        <button
          onClick={() => void flushPendingEdits().then(() => setEmbedOpen(true))}
          disabled={!hasSegments || busy}
          title={t('embed.buttonTitle')}
          data-testid="open-embed"
          className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer disabled:cursor-not-allowed"
        >
          <Film className="w-3.5 h-3.5 text-indigo-300" />
          {t('embed.button')}
        </button>
        {saveNote && (
          <span
            role="status"
            dir="auto"
            data-testid="save-next-to-video-note"
            title={saveNote.text}
            className={`basis-full text-[11px] truncate ${saveNote.ok ? 'text-emerald-300' : 'text-rose-300'}`}
          >
            {saveNote.text}
          </span>
        )}
        <button
          onClick={() => void downloadFile(api.getExportUrl(activeJob.id, 'srt', false, isRtlSource ? applyRtlExport : false))}
          disabled={!hasSegments}
          data-testid="export-original-srt"
          className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer"
        >
          <FileText className="w-3.5 h-3.5 text-zinc-400" />
          {t('toolbar.originalSrt')}
        </button>
        <button
          onClick={() => void downloadFile(api.getExportUrl(activeJob.id, 'vtt', hasTranslation, isRtl && applyRtlExport))}
          disabled={!hasSegments}
          data-testid="export-vtt"
          className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer"
        >
          <FileText className="w-3.5 h-3.5 text-zinc-400" />
          {t('toolbar.webvtt')}
        </button>
        <div ref={moreMenuRef} className="relative">
          <button
            type="button"
            disabled={!hasSegments}
            onClick={() => setMoreExportsOpen((o) => !o)}
            data-testid="more-exports-toggle"
            aria-expanded={moreExportsOpen}
            className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer"
          >
            <Download className="w-3.5 h-3.5 text-indigo-300" />
            <span>{t('toolbar.moreFormats')}</span>
            <ChevronDown className="w-3 h-3 text-zinc-400" />
          </button>
          {moreExportsOpen && (
            <div
              data-testid="more-exports-menu"
              className="absolute bottom-full end-0 mb-1.5 w-64 bg-surface border border-line rounded-xl shadow-2xl p-1.5 space-y-0.5 z-40"
            >
              <button
                type="button"
                data-testid="export-ass"
                onClick={() => {
                  setMoreExportsOpen(false);
                  void downloadFile(
                    api.getAssExportUrl(activeJob.id, {
                      useTranslated: hasTranslation,
                      applyRtl: isRtl && applyRtlExport,
                      style: subtitleStyle,
                      colorSpeakers: hasSpeakers,
                    })
                  );
                }}
                className="w-full text-start px-2.5 py-1.5 rounded-lg text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer flex items-center gap-2"
              >
                <FileText className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                <span className="truncate">{t('toolbar.exportAss')}</span>
              </button>
              <button
                type="button"
                data-testid="export-project"
                onClick={() => {
                  setMoreExportsOpen(false);
                  void downloadFile(api.getProjectExportUrl(activeJob.id));
                }}
                disabled={busy}
                title={t('project.exportTitle')}
                className="w-full text-start px-2.5 py-1.5 rounded-lg text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer flex items-center gap-2 disabled:opacity-40"
              >
                <FolderDown className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                <span className="truncate">{t('project.export')}</span>
              </button>
              <button
                type="button"
                data-testid="export-fcpxml"
                onClick={() => {
                  setMoreExportsOpen(false);
                  void downloadFile(
                    api.getFcpxmlExportUrl(activeJob.id, hasTranslation, isRtl && applyRtlExport)
                  );
                }}
                className="w-full text-start px-2.5 py-1.5 rounded-lg text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer flex items-center gap-2"
              >
                <Film className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                <span className="truncate">{t('toolbar.exportFcpxml')}</span>
              </button>
              <button
                type="button"
                data-testid="export-markdown"
                onClick={() => {
                  setMoreExportsOpen(false);
                  void downloadFile(api.getMarkdownExportUrl(activeJob.id, hasTranslation, false));
                }}
                className="w-full text-start px-2.5 py-1.5 rounded-lg text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer flex items-center gap-2"
              >
                <FileText className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                <span className="truncate">{t('toolbar.exportMarkdown')}</span>
              </button>
              <button
                type="button"
                data-testid="export-docx"
                onClick={() => {
                  setMoreExportsOpen(false);
                  void downloadFile(api.getDocxExportUrl(activeJob.id, hasTranslation, false));
                }}
                className="w-full text-start px-2.5 py-1.5 rounded-lg text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer flex items-center gap-2"
              >
                <FileText className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                <span className="truncate">{t('toolbar.exportDocx')}</span>
              </button>
            </div>
          )}
        </div>
        <button
          onClick={() => downloadFile(api.getJobLogUrl(activeJob.id))}
          title={t('toolbar.jobLogTitle')}
          data-testid="job-log"
          className="flex items-center gap-1.5 px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700/60 rounded-lg text-xs font-medium transition-colors cursor-pointer"
        >
          <ScrollText className="w-3.5 h-3.5 text-zinc-400" />
          {t('toolbar.jobLog')}
        </button>
      </div>
    </div>
  );
};
