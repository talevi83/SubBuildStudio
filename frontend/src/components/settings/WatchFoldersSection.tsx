import React, { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, FolderOpen, FolderSearch, Loader2, Plus, RotateCcw, Trash2 } from 'lucide-react';
import { api } from '../../services/api';
import { useT } from '../../i18n';
import { useJobStore } from '../../store/useJobStore';
import { useUiStore } from '../../store/useUiStore';
import { confirmDialog } from '../../store/useDialogStore';
import { pickLocalFolder, isDesktopWindow } from '../../utils/desktop';
import { folderConfigFrom } from '../../utils/watchFolders';
import type { JobConfig, WatchFolder } from '../../types';

const card = 'bg-surface border border-line rounded-xl p-5 shadow-lg space-y-4';

/** Settings → System: folders whose new videos are subtitled automatically. */
export const WatchFoldersSection: React.FC = () => {
  const t = useT();
  const pipelineConfig = useJobStore((s) => s.pipelineConfig);
  const selectJob = useJobStore((s) => s.selectJob);
  const setView = useUiStore((s) => s.setView);
  const [folders, setFolders] = useState<WatchFolder[] | null>(null);
  const [path, setPath] = useState('');
  const [processExisting, setProcessExisting] = useState(false);
  const [saveNextToVideo, setSaveNextToVideo] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setFolders(await api.listWatchFolders());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void load(); // eslint-disable-line react-hooks/set-state-in-effect
    const timer = window.setInterval(() => void load(), 15000); // new files show up as they are taken
    return () => window.clearInterval(timer);
  }, [load]);

  const run = async (action: () => Promise<WatchFolder[]>) => {
    setBusy(true);
    setError(null);
    try {
      setFolders(await action());
      return true;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return false;
    } finally {
      setBusy(false);
    }
  };

  const browse = async () => {
    const picked = await pickLocalFolder();
    if (picked) setPath(picked);
  };

  const add = async () => {
    if (!path.trim()) return;
    const ok = await run(() => api.addWatchFolder(path.trim(), folderConfigFrom(pipelineConfig, saveNextToVideo), processExisting));
    if (ok) {
      setPath('');
      setProcessExisting(false);
    }
  };

  const remove = async (folder: WatchFolder) => {
    const ok = await confirmDialog({
      title: t('watch.confirmRemove', { path: folder.path }),
      confirmLabel: t('watch.remove'),
      danger: true,
    });
    if (ok) await run(() => api.removeWatchFolder(folder.id));
  };

  const summary = (c: Partial<JobConfig>) => {
    const parts: string[] = [c.whisper_model || ''];
    if (c.enable_translation) {
      parts.push([c.target_language, ...(c.extra_target_languages || [])].filter(Boolean).join(' + '));
    } else {
      parts.push(t('watch.noTranslation'));
    }
    if (c.auto_save_srt) parts.push(t('watch.savesNextToVideo'));
    return parts.filter(Boolean).join(' · ');
  };

  const openJob = (jobId: string) => {
    setView('studio');
    void selectJob(jobId);
  };

  return (
    <section className={card} data-testid="settings-watch-folders">
      <div className="border-b border-line pb-3">
        <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
          <FolderSearch className="w-4 h-4 text-cyan-400" />
          {t('watch.title')}
        </h2>
        <p className="text-[11px] text-zinc-400 mt-0.5 leading-relaxed">{t('watch.hint')}</p>
      </div>

      {folders === null && !error && <Loader2 className="w-4 h-4 animate-spin text-zinc-500" />}
      {folders && folders.length > 0 && (
        <ul className="space-y-2" data-testid="watch-list">
          {folders.map((f) => (
            <li key={f.id} className="p-3 rounded-xl bg-sunken border border-line space-y-2">
              <div className="flex items-start gap-3">
                <FolderOpen className="w-4 h-4 text-cyan-400 mt-0.5 flex-shrink-0" />
                <div className="flex-1 min-w-0">
                  <div className="text-xs font-medium text-zinc-100 truncate" dir="ltr" title={f.path}>{f.path}</div>
                  <div className="text-[11px] text-zinc-400 truncate">{summary(f.config)}</div>
                  {!f.exists && (
                    <div className="text-[11px] text-amber-300 flex items-center gap-1 mt-0.5">
                      <AlertTriangle className="w-3 h-3" />
                      {t('watch.missing')}
                    </div>
                  )}
                </div>
                <label className="flex items-center gap-1.5 text-[11px] text-zinc-400 cursor-pointer flex-shrink-0">
                  <input
                    type="checkbox"
                    role="switch"
                    checked={f.enabled}
                    disabled={busy}
                    data-testid={`watch-enabled-${f.id}`}
                    onChange={(e) => void run(() => api.updateWatchFolder(f.id, { enabled: e.target.checked }))}
                    className="w-4 h-4 rounded border-zinc-700 text-cyan-600 bg-zinc-800 cursor-pointer"
                  />
                  {t('watch.active')}
                </label>
                <button
                  type="button"
                  onClick={() => void remove(f)}
                  disabled={busy}
                  title={t('watch.remove')}
                  aria-label={t('watch.remove')}
                  data-testid={`watch-remove-${f.id}`}
                  className="p-1 rounded text-zinc-500 hover:text-rose-400 cursor-pointer disabled:opacity-40"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              {f.recent.length > 0 && (
                <ul className="ps-7 space-y-0.5">
                  {f.recent.slice(0, 5).map((r) => (
                    <li key={`${r.file_name}-${r.at}`} className="text-[11px] flex items-center gap-2">
                      {r.job_id ? (
                        <button
                          type="button"
                          onClick={() => openJob(r.job_id!)}
                          className="text-indigo-300 hover:text-indigo-200 underline truncate cursor-pointer"
                          dir="auto"
                        >
                          {r.file_name}
                        </button>
                      ) : (
                        <>
                          <span className="text-rose-300 truncate" dir="auto" title={r.error || ''}>
                            {r.file_name} - {r.error}
                          </span>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={async () => {
                              const ok = await run(() => api.retryWatchFile(f.id, r.file_name));
                              if (ok) void useJobStore.getState().fetchJobs();
                            }}
                            data-testid="watch-retry"
                            className="inline-flex items-center gap-1 flex-shrink-0 text-cyan-300 hover:text-cyan-200 underline cursor-pointer disabled:opacity-40"
                          >
                            <RotateCcw className="w-3 h-3" />
                            {t('extras.watchRetry')}
                          </button>
                        </>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </li>
          ))}
        </ul>
      )}

      <div className="space-y-2 p-3 rounded-xl bg-sunken border border-line">
        <div className="flex gap-2">
          <input
            value={path}
            onChange={(e) => setPath(e.target.value)}
            placeholder={t('watch.pathPlaceholder')}
            data-testid="watch-path"
            dir="ltr"
            className="flex-1 min-w-0 bg-surface border border-line rounded-lg px-2.5 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-cyan-500"
          />
          {isDesktopWindow() && (
            <button
              type="button"
              onClick={() => void browse()}
              data-testid="watch-browse"
              className="px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 border border-zinc-700/60 text-xs text-zinc-200 cursor-pointer"
            >
              {t('watch.browse')}
            </button>
          )}
        </div>
        <label className="flex items-center gap-2 text-[11px] text-zinc-300 cursor-pointer">
          <input type="checkbox" checked={saveNextToVideo} onChange={(e) => setSaveNextToVideo(e.target.checked)} data-testid="watch-save-next" />
          {t('watch.saveNextToVideo')}
        </label>
        <label className="flex items-center gap-2 text-[11px] text-zinc-300 cursor-pointer">
          <input type="checkbox" checked={processExisting} onChange={(e) => setProcessExisting(e.target.checked)} data-testid="watch-existing" />
          {t('watch.processExisting')}
        </label>
        <p className="text-[11px] text-zinc-500">{t('watch.usesSetup', { settings: summary(folderConfigFrom(pipelineConfig, saveNextToVideo)) })}</p>
        <button
          type="button"
          onClick={() => void add()}
          disabled={busy || !path.trim()}
          data-testid="watch-add"
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-700 hover:bg-cyan-600 disabled:opacity-40 text-xs font-semibold text-white cursor-pointer"
        >
          {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
          {t('watch.add')}
        </button>
      </div>
      {error && <p className="text-[11px] text-rose-300" data-testid="watch-error">{error}</p>}
    </section>
  );
};
