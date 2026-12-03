import React, { useCallback, useEffect, useState } from 'react';
import { DatabaseBackup, Loader2, RotateCcw } from 'lucide-react';
import { api } from '../../services/api';
import { useT, formatNumber } from '../../i18n';
import { useUiStore } from '../../store/useUiStore';
import { confirmDialog } from '../../store/useDialogStore';
import type { BackupsState } from '../../types';

const card = 'bg-surface border border-line rounded-xl p-5 shadow-lg space-y-4';

/** Settings → System: the automatic copies of the projects database, back up now, restore. */
export const BackupsSection: React.FC = () => {
  const t = useT();
  const language = useUiStore((s) => s.language);
  const [state, setState] = useState<BackupsState | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const when = (iso: string) => {
    const date = new Date(iso);
    return Number.isNaN(date.getTime())
      ? iso
      : date.toLocaleString(language === 'he' ? 'he-IL' : 'en-GB', { dateStyle: 'medium', timeStyle: 'short' });
  };

  const run = useCallback(async (action: () => Promise<BackupsState>) => {
    setBusy(true);
    try {
      setState(await action());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    void run(() => api.listBackups()); // eslint-disable-line react-hooks/set-state-in-effect
  }, [run]);

  const restore = async (name: string, createdAt: string) => {
    const ok = await confirmDialog({
      title: t('extras.restoreConfirmTitle', { date: when(createdAt) }),
      message: t('extras.restoreConfirmMessage'),
      confirmLabel: t('extras.restore'),
      danger: true,
    });
    if (ok) await run(() => api.restoreBackup(name));
  };

  const pending = state?.pending_restore ? state.backups.find((b) => b.name === state.pending_restore) : undefined;

  return (
    <section className={card} data-testid="settings-backups">
      <div className="flex items-start justify-between gap-3 border-b border-line pb-3">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
            <DatabaseBackup className="w-4 h-4 text-emerald-400" />
            {t('extras.backupsTitle')}
          </h2>
          <p className="text-[11px] text-zinc-400 mt-0.5 leading-relaxed">
            {t('extras.backupsHint', { keep: state?.keep ?? 7 })}
          </p>
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={() => void run(() => api.backupNow())}
          data-testid="backup-now"
          className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold cursor-pointer disabled:opacity-40 flex-shrink-0"
        >
          {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
          {t('extras.backupNow')}
        </button>
      </div>

      {pending && (
        <div className="flex flex-wrap items-center justify-between gap-2 p-2.5 rounded-lg bg-amber-950/40 border border-amber-500/40 text-[11px] text-amber-200" data-testid="backup-pending">
          <span>{t('extras.restorePending', { date: when(pending.created_at) })}</span>
          <button
            type="button"
            disabled={busy}
            onClick={() => void run(() => api.cancelRestore())}
            className="underline cursor-pointer disabled:opacity-40"
          >
            {t('extras.cancelRestore')}
          </button>
        </div>
      )}

      {state && state.backups.length === 0 && <p className="text-[11px] text-zinc-500">{t('extras.backupsNone')}</p>}
      {state && state.backups.length > 0 && (
        <ul className="space-y-1" data-testid="backup-list">
          {state.backups.map((b) => (
            <li key={b.name} className="flex items-center justify-between gap-2 text-[11px] px-2.5 py-1.5 rounded-lg bg-sunken border border-line">
              <span className="text-zinc-300">{when(b.created_at)}</span>
              <span className="text-zinc-500 font-mono" dir="ltr">{formatNumber(Math.max(1, Math.round(b.bytes / 1024)), language)} KB</span>
              <button
                type="button"
                disabled={busy}
                onClick={() => void restore(b.name, b.created_at)}
                className="inline-flex items-center gap-1 text-indigo-300 hover:text-indigo-200 underline cursor-pointer disabled:opacity-40"
              >
                <RotateCcw className="w-3 h-3" />
                {t('extras.restore')}
              </button>
            </li>
          ))}
        </ul>
      )}
      {error && <p className="text-[11px] text-rose-300">{error}</p>}
    </section>
  );
};
