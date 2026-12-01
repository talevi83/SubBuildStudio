import React, { useCallback, useEffect, useState } from 'react';
import { BookMarked, Loader2, Trash2 } from 'lucide-react';
import { api } from '../../services/api';
import { useT } from '../../i18n';
import { confirmDialog } from '../../store/useDialogStore';
import { languageLabel } from '../ingest/languages';
import type { TranslationMemoryStats } from '../../types';

const card = 'bg-surface border border-line rounded-xl p-5 shadow-lg space-y-4';

const titleCase = (s: string) => s.replace(/\b\w/g, (c) => c.toUpperCase());

/** Settings: the translation memory (approved lines reused by later projects) - on/off, size, clear. */
export const TranslationMemorySection: React.FC = () => {
  const t = useT();
  const [stats, setStats] = useState<TranslationMemoryStats | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setStats(await api.translationMemoryStats());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void load(); // eslint-disable-line react-hooks/set-state-in-effect
  }, [load]);

  const run = async (action: () => Promise<TranslationMemoryStats>) => {
    setBusy(true);
    try {
      setStats(await action());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const clear = async (targetLanguage?: string) => {
    const ok = await confirmDialog({
      title: targetLanguage
        ? t('memory.confirmClearLanguage', { language: titleCase(targetLanguage) })
        : t('memory.confirmClearAll'),
      confirmLabel: t('memory.clear'),
      danger: true,
    });
    if (ok) await run(() => api.clearTranslationMemory(targetLanguage));
  };

  const enabled = stats?.enabled ?? true;

  return (
    <section className={card} data-testid="settings-translation-memory">
      <div className="flex items-start justify-between gap-3 border-b border-line pb-3">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
            <BookMarked className="w-4 h-4 text-emerald-400" />
            {t('memory.title')}
          </h2>
          <p className="text-[11px] text-zinc-400 mt-0.5 leading-relaxed">{t('memory.hint')}</p>
        </div>
        <label className="flex items-center gap-2 cursor-pointer flex-shrink-0">
          <span className="text-[11px] text-zinc-400">{t('memory.use')}</span>
          <input
            type="checkbox"
            role="switch"
            data-testid="memory-enabled"
            checked={enabled}
            disabled={busy || !stats}
            onChange={(e) => void run(() => api.setTranslationMemoryEnabled(e.target.checked))}
            className="w-4 h-4 rounded border-zinc-700 text-emerald-600 focus:ring-emerald-500 bg-zinc-800 cursor-pointer"
          />
        </label>
      </div>

      {!stats && !error && <Loader2 className="w-4 h-4 animate-spin text-zinc-500" />}
      {stats && stats.total === 0 && (
        <p className="text-xs text-zinc-400" data-testid="memory-empty">{t('memory.empty')}</p>
      )}
      {stats && stats.total > 0 && (
        <div className="space-y-2">
          <ul className="space-y-1.5" data-testid="memory-pairs">
            {stats.pairs.map((p) => (
              <li
                key={`${p.source_lang}-${p.target_lang}`}
                className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-sunken border border-line text-xs"
              >
                <span className="text-zinc-200">
                  {(p.source_lang ? languageLabel(p.source_lang) : t('memory.anyLanguage'))} → {titleCase(p.target_lang)}
                </span>
                <span className="flex items-center gap-2">
                  <span className="text-zinc-400">{t('memory.lines', { count: p.count })}</span>
                  <button
                    type="button"
                    onClick={() => void clear(p.target_lang)}
                    disabled={busy}
                    title={t('memory.clear')}
                    aria-label={t('memory.clear')}
                    className="p-1 rounded text-zinc-500 hover:text-rose-400 cursor-pointer disabled:opacity-40"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </span>
              </li>
            ))}
          </ul>
          <button
            type="button"
            onClick={() => void clear()}
            disabled={busy}
            data-testid="memory-clear-all"
            className="text-[11px] text-zinc-400 hover:text-rose-300 underline cursor-pointer disabled:opacity-40"
          >
            {t('memory.clearAll', { count: stats.total })}
          </button>
        </div>
      )}
      {error && <p className="text-[11px] text-rose-300">{error}</p>}
    </section>
  );
};
