import React, { useEffect, useMemo, useState } from 'react';
import { useJobStore } from '../../store/useJobStore';
import { confirmDialog } from '../../store/useDialogStore';
import { useUiStore } from '../../store/useUiStore';
import { useSettingsStore } from '../../store/useSettingsStore';
import { api } from '../../services/api';
import {
  inferProviderFromModelId,
  isAnyAiReady,
  isProviderReady,
  providerDisplayName,
} from '../settings/labels';
import { useT, formatUsd } from '../../i18n';
import { isActiveStatus } from '../../types';
import { languageCode } from '../ingest/languages';
import { Film, PlusCircle, Cpu, Trash2, CheckCircle2, AlertCircle, Loader2, Settings, HelpCircle, X, Clock, Ban, FolderInput, Search, Save, Archive, Pause, Play } from 'lucide-react';

export const Sidebar: React.FC = () => {
  const jobs = useJobStore((s) => s.jobs);
  const activeJob = useJobStore((s) => s.activeJob);
  const systemInfo = useJobStore((s) => s.systemInfo);
  const fetchJobs = useJobStore((s) => s.fetchJobs);
  const importProject = useJobStore((s) => s.importProject);
  const fetchSystemInfo = useJobStore((s) => s.fetchSystemInfo);
  const selectJob = useJobStore((s) => s.selectJob);
  const clearActiveJob = useJobStore((s) => s.clearActiveJob);
  const deleteJob = useJobStore((s) => s.deleteJob);
  const deleteJobs = useJobStore((s) => s.deleteJobs);
  const deleteAllJobs = useJobStore((s) => s.deleteAllJobs);
  const cancelJobById = useJobStore((s) => s.cancelJobById);
  const cancelAllActiveJobs = useJobStore((s) => s.cancelAllActiveJobs);
  const view = useUiStore((s) => s.view);
  const setView = useUiStore((s) => s.setView);
  const language = useUiStore((s) => s.language);
  const t = useT();

  const [selectedJobIds, setSelectedJobIds] = useState<Set<string>>(new Set());
  const [lastSelectedJobId, setLastSelectedJobId] = useState<string | null>(null);
  const [deletingBulk, setDeletingBulk] = useState(false);
  const [bulkExportBusy, setBulkExportBusy] = useState(false);
  const [bulkFeedback, setBulkFeedback] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<'ALL' | 'COMPLETED' | 'ACTIVE' | 'FAILED'>('ALL');

  const filteredJobs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return jobs.filter((job) => {
      if (statusFilter === 'COMPLETED' && job.status !== 'COMPLETED') return false;
      if (statusFilter === 'ACTIVE' && !isActiveStatus(job.status)) return false;
      if (statusFilter === 'FAILED' && job.status !== 'FAILED' && job.status !== 'CANCELLED') return false;
      if (!q) return true;
      const code = languageCode(job.target_language)?.toLowerCase() || '';
      const target = (job.target_language || '').toLowerCase();
      return (
        job.file_name.toLowerCase().includes(q) ||
        target.includes(q) ||
        code.includes(q) ||
        job.status.toLowerCase().includes(q)
      );
    });
  }, [jobs, searchQuery, statusFilter]);

  useEffect(() => {
    if (!bulkFeedback) return;
    const timer = setTimeout(() => setBulkFeedback(null), 4000);
    return () => clearTimeout(timer);
  }, [bulkFeedback]);

  // Keep selectedJobIds pruned to jobs that still exist
  useEffect(() => {
    setSelectedJobIds((prev) => {
      if (prev.size === 0) return prev;
      const existing = new Set(jobs.map((j) => j.id));
      const next = new Set([...prev].filter((id) => existing.has(id)));
      return next.size === prev.size ? prev : next;
    });
  }, [jobs]);

  const toggleSelectJob = (jobId: string, shiftKey: boolean) => {
    setSelectedJobIds((prev) => {
      const next = new Set(prev);
      if (shiftKey && lastSelectedJobId) {
        const a = filteredJobs.findIndex((j) => j.id === lastSelectedJobId);
        const b = filteredJobs.findIndex((j) => j.id === jobId);
        if (a >= 0 && b >= 0) {
          const [lo, hi] = a < b ? [a, b] : [b, a];
          for (let i = lo; i <= hi; i++) next.add(filteredJobs[i].id);
          return next;
        }
      }
      if (next.has(jobId)) next.delete(jobId);
      else next.add(jobId);
      return next;
    });
    setLastSelectedJobId(jobId);
  };

  const allSelected = filteredJobs.length > 0 && filteredJobs.every((j) => selectedJobIds.has(j.id));

  const toggleSelectAll = () => {
    if (allSelected) {
      const shown = new Set(filteredJobs.map((j) => j.id));
      setSelectedJobIds((prev) => new Set([...prev].filter((id) => !shown.has(id))));
      setLastSelectedJobId(null);
    } else {
      setSelectedJobIds((prev) => new Set([...prev, ...filteredJobs.map((j) => j.id)]));
    }
  };

  const handleBulkSaveNextToVideo = async () => {
    const ids = [...selectedJobIds];
    if (ids.length === 0 || bulkExportBusy) return;
    setBulkExportBusy(true);
    try {
      const res = await api.bulkSaveNextToVideo(ids);
      let saved = res.saved_count;
      let skippedCount = res.skipped_count;
      // Files already next to their videos are never replaced without asking (they may be hand-edited)
      const existing = res.items.filter((item) => item.exists).map((item) => item.job_id);
      if (existing.length > 0) {
        const replace = await confirmDialog({
          title: t('extras.bulkExistsTitle', { count: existing.length }),
          message: t('extras.bulkExistsMessage'),
          confirmLabel: t('extras.bulkReplace'),
          danger: true,
        });
        if (replace) {
          const again = await api.bulkSaveNextToVideo(existing, { overwrite: true });
          saved += again.saved_count;
          skippedCount -= again.saved_count;
        }
      }
      const skipped = skippedCount > 0 ? t('sidebar.bulkSkippedSuffix', { count: skippedCount }) : '';
      setBulkFeedback(t('sidebar.bulkSavedSummary', { saved, skipped }));
    } catch (e: unknown) {
      setBulkFeedback(e instanceof Error ? e.message : String(e));
    } finally {
      setBulkExportBusy(false);
    }
  };

  const handleBulkExportZip = async () => {
    const ids = [...selectedJobIds];
    if (ids.length === 0 || bulkExportBusy) return;
    setBulkExportBusy(true);
    try {
      const blob = await api.bulkExportZip(ids);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'subbuild-subtitles.zip';
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e: unknown) {
      setBulkFeedback(e instanceof Error ? e.message : String(e));
    } finally {
      setBulkExportBusy(false);
    }
  };

  const handleClearAll = async () => {
    if (jobs.length === 0 || deletingBulk) return;
    const anyUpload = jobs.some((j) => j.is_upload);
    const extra = anyUpload ? `\n\n${t('sidebar.confirmDeleteUpload')}` : '';
    const ok = await confirmDialog({
      title: t('sidebar.confirmClearAll', { count: jobs.length }),
      message: extra.trim() || undefined,
      confirmLabel: t('ux.delete'),
      danger: true,
    });
    if (!ok) return;
    setDeletingBulk(true);
    try {
      await deleteAllJobs();
      setSelectedJobIds(new Set());
      setLastSelectedJobId(null);
    } finally {
      setDeletingBulk(false);
    }
  };

  const handleDeleteSelected = async () => {
    const ids = [...selectedJobIds];
    if (ids.length === 0 || deletingBulk) return;
    const anyUpload = jobs.some((j) => selectedJobIds.has(j.id) && j.is_upload);
    const extra = anyUpload ? `\n\n${t('sidebar.confirmDeleteUpload')}` : '';
    const ok = await confirmDialog({
      title: t('sidebar.confirmDeleteSelected', { count: ids.length }),
      message: extra.trim() || undefined,
      confirmLabel: t('ux.delete'),
      danger: true,
    });
    if (!ok) return;
    setDeletingBulk(true);
    try {
      await deleteJobs(ids);
      setSelectedJobIds(new Set());
      setLastSelectedJobId(null);
    } finally {
      setDeletingBulk(false);
    }
  };

  useEffect(() => {
    fetchJobs();
    fetchSystemInfo();
  }, [fetchJobs, fetchSystemInfo]);

  // Jobs running in the background (not the one open in the studio) get no WebSocket
  // updates here, so poll the list while any of them is still working.
  const hasBackgroundWork = jobs.some((j) => isActiveStatus(j.status) && j.id !== activeJob?.id);
  useEffect(() => {
    if (!hasBackgroundWork) return;
    const timer = setInterval(fetchJobs, 3000);
    return () => clearInterval(timer);
  }, [hasBackgroundWork, fetchJobs]);

  // Projects can also start on their own (a watch folder, extra languages): look now and then
  useEffect(() => {
    const timer = setInterval(fetchJobs, 15000);
    return () => clearInterval(timer);
  }, [fetchJobs]);

  const activeQueueJobs = jobs.filter((j) => isActiveStatus(j.status));
  const queuedJobs = activeQueueJobs.filter((j) => j.status === 'QUEUED' || j.status === 'IDLE');
  const runningJobs = activeQueueJobs.filter((j) => j.status !== 'QUEUED' && j.status !== 'IDLE');
  const [queuePaused, setQueuePaused] = useState(false);
  const [queueBusy, setQueueBusy] = useState(false);
  useEffect(() => {
    let cancelled = false;
    // Tolerates test doubles of `api` that don't have the queue calls
    void Promise.resolve(typeof api.getQueueState === 'function' ? api.getQueueState() : null)
      .then((state) => {
        if (!cancelled && state) setQueuePaused(Boolean(state.paused));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [queuedJobs.length]);
  const toggleQueuePaused = async () => {
    setQueueBusy(true);
    try {
      setQueuePaused((await api.setQueuePaused(!queuePaused)).paused);
      void fetchJobs();
    } catch {
      /* the button stays as it was */
    } finally {
      setQueueBusy(false);
    }
  };
  const showQueueBar = activeQueueJobs.length > 1 || queuedJobs.length > 0 || queuePaused;
  const queueProgress =
    activeQueueJobs.length > 0
      ? Math.round(activeQueueJobs.reduce((acc, j) => acc + (j.progress_percent || 0), 0) / activeQueueJobs.length)
      : 0;

  const hw = systemInfo?.hardware;
  const isCuda = hw?.cuda_available;
  const appSettings = useSettingsStore((s) => s.settings);
  const stageProviders = appSettings
    ? ([appSettings.translation, appSettings.glossary, appSettings.vision]
        .filter((c): c is NonNullable<typeof c> => Boolean(c))
        .map((c) => c.provider || inferProviderFromModelId(c.model))
        .filter((p): p is NonNullable<typeof p> => !!p))
    : [];
  const uniqueProviders = Array.from(new Set(stageProviders));
  const isAiReady =
    uniqueProviders.length > 0
      ? uniqueProviders.every((prov) => isProviderReady(systemInfo, prov))
      : isAnyAiReady(systemInfo);
  const aiSummaryLabel =
    uniqueProviders.length > 0
      ? uniqueProviders.map((prov) => providerDisplayName(prov)).join(' · ')
      : t('sidebar.gemini');

  return (
    <aside className="w-80 h-screen bg-sunken border-e border-line flex flex-col flex-shrink-0 select-none">
      <div className="p-4 border-b border-line flex items-center gap-3">
        <div className="w-9 h-9 rounded-lg bg-gradient-to-tr from-indigo-600 to-violet-500 flex items-center justify-center shadow-lg shadow-indigo-500/20">
          <Film className="w-5 h-5 text-white" />
        </div>
        <div className="min-w-0 flex-1">
          <h1 className="font-bold text-base tracking-tight text-zinc-50 flex flex-wrap items-center gap-1.5" dir="ltr">
            SubBuild
            <span className="text-[10px] px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-400 font-semibold tracking-wider uppercase border border-indigo-500/30">
              Studio
            </span>
            <span
              data-testid="sidebar-version-badge"
              className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-400 font-mono border border-line"
            >
              v{systemInfo?.version || '1.5.0'}
            </span>
          </h1>
          <div className="flex items-center justify-between gap-2 mt-0.5">
            <p className="text-[11px] text-zinc-400 font-medium truncate">{t('sidebar.tagline')}</p>
            {systemInfo?.update?.update_available && (
              <button
                type="button"
                onClick={() => setView('settings')}
                data-testid="sidebar-update-badge"
                className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/25 font-medium cursor-pointer flex-shrink-0 transition-colors"
              >
                {t('sidebar.updateAvailable')}
              </button>
            )}
          </div>
        </div>
      </div>

      <div className="p-3">
        <button
          onClick={() => {
            clearActiveJob();
            setView('studio');
          }}
          className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold shadow-md shadow-indigo-600/25 transition-all active:scale-[0.98] cursor-pointer"
        >
          <PlusCircle className="w-4 h-4" />
          <span>{t('sidebar.newProject')}</span>
        </button>
        <label
          className="mt-1.5 w-full flex items-center justify-center gap-1.5 py-1.5 px-4 rounded-lg text-[11px] text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/60 cursor-pointer transition-colors"
          title={t('project.importTitle')}
        >
          <FolderInput className="w-3.5 h-3.5" />
          <span>{t('project.import')}</span>
          <input
            type="file"
            accept=".subbuild"
            className="hidden"
            data-testid="import-project"
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = '';
              if (!file) return;
              setView('studio');
              void importProject(file);
            }}
          />
        </label>
      </div>

      <div className="flex-1 overflow-y-auto px-3 py-2 space-y-1.5">
        <div className="flex items-center justify-between px-2 pb-1 text-[11px] font-semibold tracking-wider text-zinc-400 uppercase gap-2">
          <div className="flex items-center gap-2 min-w-0">
            {jobs.length > 0 && (
              <input
                type="checkbox"
                checked={allSelected}
                onChange={toggleSelectAll}
                title={allSelected ? t('sidebar.deselectAll') : t('sidebar.selectAll')}
                aria-label={allSelected ? t('sidebar.deselectAll') : t('sidebar.selectAll')}
                data-testid="sidebar-select-all"
                className="w-3.5 h-3.5 rounded border-zinc-700 text-indigo-600 bg-zinc-800 cursor-pointer flex-shrink-0"
              />
            )}
            <span className="truncate">{t('sidebar.recent')}</span>
            <span className="text-[10px] bg-zinc-800 px-1.5 rounded text-zinc-400">{jobs.length}</span>
          </div>
          {jobs.length > 0 && (
            <button
              onClick={handleClearAll}
              disabled={deletingBulk}
              title={t('sidebar.clearAllTitle')}
              data-testid="sidebar-clear-all-btn"
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium normal-case tracking-normal text-zinc-400 hover:text-rose-400 hover:bg-rose-500/10 border border-transparent hover:border-rose-500/30 transition-colors cursor-pointer disabled:opacity-50"
            >
              {deletingBulk && selectedJobIds.size === 0 ? (
                <Loader2 className="w-3 h-3 animate-spin" />
              ) : (
                <Trash2 className="w-3 h-3" />
              )}
              <span>{t('sidebar.clearAll')}</span>
            </button>
          )}
        </div>

        {jobs.length > 0 && (
          <div className="px-1 pb-1.5 space-y-1.5">
            <div className="relative flex items-center">
              <Search className="w-3 h-3 text-zinc-500 absolute start-2.5 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder={t('sidebar.searchPlaceholder')}
                aria-label={t('sidebar.searchPlaceholder')}
                data-testid="sidebar-search-input"
                className="w-full bg-surface border border-line rounded-md ps-7 pe-7 py-1 text-[11px] text-zinc-200 placeholder-zinc-500 focus:outline-none focus:border-indigo-500"
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => setSearchQuery('')}
                  aria-label={t('sidebar.clearSearch')}
                  data-testid="sidebar-search-clear"
                  className="absolute end-1.5 p-0.5 text-zinc-400 hover:text-zinc-200 cursor-pointer"
                >
                  <X className="w-3 h-3" />
                </button>
              )}
            </div>
            <div className="flex items-center gap-1" role="group">
              {(
                [
                  ['ALL', 'sidebar.filterAll'],
                  ['COMPLETED', 'sidebar.filterCompleted'],
                  ['ACTIVE', 'sidebar.filterActive'],
                  ['FAILED', 'sidebar.filterFailed'],
                ] as const
              ).map(([key, labelKey]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setStatusFilter(key)}
                  data-testid={`sidebar-filter-${key}`}
                  className={`flex-1 py-0.5 px-1.5 rounded text-[10px] font-medium transition-colors cursor-pointer ${
                    statusFilter === key
                      ? 'bg-indigo-600/25 text-indigo-300 border border-indigo-500/40'
                      : 'bg-surface/60 text-zinc-400 hover:text-zinc-200 border border-transparent'
                  }`}
                >
                  {t(labelKey)}
                </button>
              ))}
            </div>
          </div>
        )}

        {showQueueBar && (
          <div
            className="p-2.5 rounded-lg bg-indigo-950/35 border border-indigo-500/35 space-y-1.5 text-xs"
            data-testid="sidebar-batch-queue-bar"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-indigo-200 truncate">
                {t('sidebar.batchQueueStatus', {
                  running: runningJobs.length,
                  queued: queuedJobs.length,
                  percent: queueProgress,
                })}
              </span>
              <button
                type="button"
                onClick={() => void toggleQueuePaused()}
                disabled={queueBusy}
                data-testid="sidebar-pause-queue-btn"
                title={t('extras.queuePausedHint')}
                className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-zinc-700/80 hover:bg-zinc-600 text-white text-[10px] font-semibold transition-colors cursor-pointer flex-shrink-0 disabled:opacity-50"
              >
                {queuePaused ? <Play className="w-2.5 h-2.5" /> : <Pause className="w-2.5 h-2.5" />}
                {queuePaused ? t('extras.resumeQueue') : t('extras.pauseQueue')}
              </button>
              <button
                type="button"
                onClick={() => void cancelAllActiveJobs()}
                data-testid="sidebar-cancel-queue-btn"
                className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-rose-600/80 hover:bg-rose-500 text-white text-[10px] font-semibold transition-colors cursor-pointer flex-shrink-0"
              >
                <Ban className="w-2.5 h-2.5" />
                {t('sidebar.cancelQueue')}
              </button>
            </div>
            {queuePaused && (
              <p className="text-[10px] text-amber-300 leading-snug" data-testid="sidebar-queue-paused">
                {t('extras.queuePaused')} · {t('extras.queuePausedHint')}
              </p>
            )}
            <div className="h-1.5 rounded-full bg-zinc-800 overflow-hidden" dir="ltr">
              <div
                className="h-full bg-indigo-500 transition-all duration-300"
                style={{ width: `${Math.max(4, queueProgress)}%` }}
              />
            </div>
          </div>
        )}

        {selectedJobIds.size > 0 && (
          <div
            className="flex flex-col gap-1.5 px-2.5 py-2 rounded-lg bg-rose-950/30 border border-rose-500/30 text-xs"
            data-testid="sidebar-bulk-bar"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-medium text-rose-200 truncate">
                {t('sidebar.selectedCount', { count: selectedJobIds.size })}
              </span>
              <button
                onClick={() => {
                  setSelectedJobIds(new Set());
                  setLastSelectedJobId(null);
                }}
                title={t('sidebar.deselectAll')}
                data-testid="sidebar-clear-selection-btn"
                className="p-1 rounded text-zinc-400 hover:text-white hover:bg-zinc-800 transition-colors cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={handleBulkSaveNextToVideo}
                disabled={bulkExportBusy || deletingBulk}
                title={t('sidebar.bulkSaveTitle')}
                data-testid="sidebar-bulk-save-btn"
                className="inline-flex items-center gap-1 px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 border border-line text-zinc-200 text-[10px] font-semibold transition-colors cursor-pointer disabled:opacity-50"
              >
                <Save className="w-3 h-3" />
                <span>{t('sidebar.bulkSave')}</span>
              </button>
              <button
                type="button"
                onClick={handleBulkExportZip}
                disabled={bulkExportBusy || deletingBulk}
                title={t('sidebar.bulkZipTitle')}
                data-testid="sidebar-bulk-zip-btn"
                className="inline-flex items-center gap-1 px-2 py-1 rounded bg-indigo-600/80 hover:bg-indigo-500 text-white text-[10px] font-semibold transition-colors cursor-pointer disabled:opacity-50"
              >
                <Archive className="w-3 h-3" />
                <span>{t('sidebar.bulkZip')}</span>
              </button>
              <button
                onClick={handleDeleteSelected}
                disabled={deletingBulk || bulkExportBusy}
                data-testid="sidebar-delete-selected-btn"
                className="inline-flex items-center gap-1 px-2 py-1 rounded bg-rose-600 hover:bg-rose-500 text-white text-[10px] font-semibold transition-colors cursor-pointer disabled:opacity-50"
              >
                {deletingBulk ? <Loader2 className="w-3 h-3 animate-spin" /> : <Trash2 className="w-3 h-3" />}
                <span>{t('sidebar.deleteSelected', { count: selectedJobIds.size })}</span>
              </button>
            </div>
          </div>
        )}

        {bulkFeedback && (
          <div
            data-testid="sidebar-bulk-feedback"
            className="px-2.5 py-1.5 rounded-lg bg-emerald-950/40 border border-emerald-500/35 text-[11px] text-emerald-200"
          >
            {bulkFeedback}
          </div>
        )}

        {jobs.length === 0 ? (
          <div className="px-4 py-8 text-center text-zinc-400 text-xs">{t('sidebar.empty')}</div>
        ) : filteredJobs.length === 0 ? (
          <div className="px-4 py-8 text-center text-zinc-400 text-xs" data-testid="sidebar-no-match">
            {t('sidebar.noFilteredMatch')}
          </div>
        ) : (
          filteredJobs.map((job) => {
            const isSelected = activeJob?.id === job.id && view === 'studio';
            const isChecked = selectedJobIds.has(job.id);
            const isProcessing = isActiveStatus(job.status);
            const cost = job.usage?.total_cost_usd;

            return (
              <div
                key={job.id}
                onClick={() => {
                  selectJob(job.id);
                  setView('studio');
                }}
                className={`group relative flex flex-col p-2.5 rounded-lg border text-start transition-all cursor-pointer ${
                  isChecked
                    ? 'bg-rose-950/20 border-rose-500/40 shadow-sm'
                    : isSelected
                    ? 'bg-zinc-800/80 border-indigo-500/50 shadow-sm'
                    : 'bg-surface/60 hover:bg-zinc-800/40 border-transparent hover:border-zinc-700/60'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <input
                    type="checkbox"
                    checked={isChecked}
                    onChange={() => {}}
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleSelectJob(job.id, e.shiftKey);
                    }}
                    title={t('sidebar.selectProject')}
                    aria-label={t('sidebar.selectProject')}
                    data-testid={`sidebar-select-${job.id}`}
                    className={`mt-0.5 w-3.5 h-3.5 rounded border-zinc-700 text-indigo-600 bg-zinc-800 cursor-pointer flex-shrink-0 transition-opacity ${
                      isChecked || selectedJobIds.size > 0 ? 'opacity-100' : 'opacity-60 group-hover:opacity-100'
                    }`}
                  />
                  <span className="text-xs font-medium text-zinc-200 truncate flex-1" dir="auto">
                    {job.file_name}
                  </span>
                  {job.enable_translation && languageCode(job.target_language) && (
                    <span
                      className="flex-shrink-0 px-1 rounded bg-sunken border border-line text-[9px] font-mono font-semibold text-zinc-400 uppercase"
                      title={job.target_language}
                      data-testid={`sidebar-lang-${job.id}`}
                    >
                      {languageCode(job.target_language)}
                    </span>
                  )}
                  {isProcessing && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void cancelJobById(job.id);
                      }}
                      data-testid={`sidebar-cancel-job-${job.id}`}
                      className="opacity-70 group-hover:opacity-100 text-zinc-400 hover:text-amber-400 p-0.5 rounded transition-opacity cursor-pointer"
                      title={t('sidebar.cancelJobTitle')}
                      aria-label={t('sidebar.cancelJobTitle')}
                    >
                      <Ban className="w-3.5 h-3.5" />
                    </button>
                  )}
                  <button
                    onClick={async (e) => {
                      e.stopPropagation();
                      const ok = await confirmDialog({
                        title: t('sidebar.confirmDelete', { name: job.file_name }),
                        message: job.is_upload ? t('sidebar.confirmDeleteUpload') : undefined,
                        confirmLabel: t('ux.delete'),
                        danger: true,
                      });
                      if (ok) deleteJob(job.id);
                    }}
                    className="opacity-0 group-hover:opacity-100 text-zinc-400 hover:text-rose-400 p-0.5 rounded transition-opacity"
                    title={t('sidebar.deleteTitle')}
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="mt-2 flex items-center justify-between text-[11px] gap-2">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    {job.status === 'COMPLETED' && (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-emerald-500/10 text-emerald-400 font-medium">
                        <CheckCircle2 className="w-3 h-3" />
                        {t('status.COMPLETED')}
                      </span>
                    )}
                    {job.status === 'COMPLETED' && (job.failed_translation_count > 0 || job.warning_message) && (
                      <span
                        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-amber-500/10 text-amber-400 font-medium"
                        title={job.warning_message || undefined}
                      >
                        <AlertCircle className="w-3 h-3" />
                        {job.failed_translation_count > 0
                          ? t('sidebar.untranslated', { count: job.failed_translation_count })
                          : t('sidebar.warning')}
                      </span>
                    )}
                    {job.status === 'FAILED' && (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-rose-500/10 text-rose-400 font-medium">
                        <AlertCircle className="w-3 h-3" />
                        {t('status.FAILED')}
                      </span>
                    )}
                    {job.status === 'CANCELLED' && (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-zinc-500/10 text-zinc-400 font-medium">
                        {t('status.CANCELLED')}
                      </span>
                    )}
                    {isProcessing && job.status === 'QUEUED' && (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-amber-500/10 text-amber-300 border border-amber-500/20 font-medium">
                        <Clock className="w-3 h-3" />
                        {t('status.QUEUED')}
                      </span>
                    )}
                    {isProcessing && job.status !== 'QUEUED' && (
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] bg-indigo-500/10 text-indigo-400 font-medium animate-pulse">
                        <Loader2 className="w-3 h-3 animate-spin" />
                        {`${t(`status.${job.status}`)} (${Math.round(job.progress_percent)}%)`}
                      </span>
                    )}
                  </div>
                  <span className="text-zinc-400 text-[10px] whitespace-nowrap">
                    {job.job_kind === 'sync' && (
                      <span className="me-1.5 px-1 rounded bg-indigo-500/15 text-indigo-300" data-testid="sync-badge">
                        {t('sidebar.syncBadge')}
                      </span>
                    )}
                    {t('sidebar.subs', { count: job.segment_count || 0 })}
                    {cost ? ` · ${formatUsd(cost, language)}` : ''}
                  </span>
                </div>
              </div>
            );
          })
        )}
      </div>

      <div className="p-3 border-t border-line bg-sunken space-y-2 text-xs">
        <button
          onClick={() => setView(view === 'settings' ? 'studio' : 'settings')}
          className={`w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded-md border text-[11px] font-medium transition-colors cursor-pointer ${
            view === 'settings'
              ? 'bg-indigo-600/15 border-indigo-500/50 text-indigo-300'
              : 'bg-raised border-line text-zinc-300 hover:border-zinc-600'
          }`}
        >
          <span className="flex items-center gap-2">
            <Settings className="w-3.5 h-3.5" />
            {t('sidebar.settings')}
          </span>
          <span
            data-testid="sidebar-ai-status"
            className={`inline-flex items-center gap-1.5 text-[10px] font-semibold px-1.5 py-0.5 rounded max-w-[140px] ${
              isAiReady
                ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/25'
                : 'bg-amber-500/15 text-amber-400 border border-amber-500/30'
            }`}
          >
            <span className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${isAiReady ? 'bg-emerald-400' : 'bg-amber-400'}`} />
            <span className="truncate" dir={isAiReady ? 'ltr' : undefined}>
              {isAiReady ? aiSummaryLabel : t('sidebar.geminiNoKey')}
            </span>
          </span>
        </button>

        <button
          onClick={() => setView(view === 'help' ? 'studio' : 'help')}
          data-testid="sidebar-help-btn"
          className={`w-full flex items-center gap-2 px-2.5 py-2 rounded-md border text-[11px] font-medium transition-colors cursor-pointer ${
            view === 'help'
              ? 'bg-indigo-600/15 border-indigo-500/50 text-indigo-300'
              : 'bg-raised border-line text-zinc-300 hover:border-zinc-600'
          }`}
        >
          <HelpCircle className="w-3.5 h-3.5" />
          {t('sidebar.help')}
        </button>

        <div className="flex items-center justify-between gap-2 px-1.5 pt-1 text-[10px] text-zinc-500">
          <div className="flex items-center gap-1.5 min-w-0">
            <Cpu className="w-3 h-3 text-zinc-500 flex-shrink-0" />
            <span className="truncate">
              {isCuda ? hw?.gpu_name || t('sidebar.cudaFallback') : t('sidebar.cpuMode')}
            </span>
          </div>
          <span className={`font-mono font-semibold flex-shrink-0 ${isCuda ? 'text-emerald-400/80' : 'text-zinc-500'}`}>
            {isCuda ? 'CUDA FP16' : 'CPU'}
          </span>
        </div>
      </div>
    </aside>
  );
};
