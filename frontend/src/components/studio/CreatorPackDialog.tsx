import React, { useEffect, useState } from 'react';
import { Check, Copy, Download, Loader2, Scissors, Sparkles, X } from 'lucide-react';
import { api } from '../../services/api';
import { useT } from '../../i18n';
import { copyText } from '../../utils/clipboard';
import { descriptionWithChapters } from '../../utils/creatorPack';
import type { CreatorPack } from '../../types';

interface Props {
  jobId: string;
  hasTranslation: boolean;
  targetLanguage?: string | null;
  onClose: () => void;
  /** Jump the player to a moment (chapters, Shorts) */
  onSeek: (seconds: number) => void;
  onDownload: (url: string) => void;
}

const CopyButton: React.FC<{ text: string; testId: string; label: string }> = ({ text, testId, label }) => {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      data-testid={testId}
      title={label}
      aria-label={label}
      onClick={async () => {
        if (await copyText(text)) {
          setDone(true);
          setTimeout(() => setDone(false), 1500);
        }
      }}
      className="p-1 rounded text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 cursor-pointer flex-shrink-0"
    >
      {done ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
    </button>
  );
};

/** Titles, description with chapters, hashtags and Shorts moments, written from the transcript. */
export const CreatorPackDialog: React.FC<Props> = ({ jobId, hasTranslation, targetLanguage, onClose, onSeek, onDownload }) => {
  const t = useT();
  const [pack, setPack] = useState<CreatorPack | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [useTranslated, setUseTranslated] = useState(hasTranslation);
  const [notes, setNotes] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    api
      .getCreatorPack(jobId)
      .then((p) => {
        if (!alive) return;
        setPack(p);
        if (p) setUseTranslated(p.from_translation);
      })
      .catch(() => {})
      .finally(() => alive && setLoaded(true));
    return () => {
      alive = false;
    };
  }, [jobId]);

  const generate = async () => {
    setBusy(true);
    setError(null);
    try {
      setPack(await api.makeCreatorPack(jobId, { use_translated: useTranslated, notes: notes.trim() || undefined }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const section = 'space-y-1.5';
  const heading = 'text-[11px] font-semibold uppercase tracking-wide text-zinc-400 flex items-center justify-between gap-2';

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      role="dialog"
      aria-modal="true"
      onClick={onClose}
      data-testid="creator-pack-dialog"
    >
      <div
        className="w-full max-w-2xl max-h-[90vh] overflow-y-auto bg-surface border border-line rounded-xl p-5 space-y-4 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-amber-400" />
              {t('creator.title')}
            </h2>
            <p className="text-[11px] text-zinc-400 mt-0.5 leading-relaxed">{t('creator.hint')}</p>
          </div>
          <button type="button" onClick={onClose} aria-label={t('creator.close')} className="p-1 rounded text-zinc-400 hover:text-zinc-100 cursor-pointer">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="space-y-2 p-3 rounded-xl bg-sunken border border-line">
          {hasTranslation && (
            <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-300">
              <span className="text-zinc-400">{t('creator.writeIn')}</span>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="radio" checked={useTranslated} onChange={() => setUseTranslated(true)} data-testid="creator-use-translated" />
                {targetLanguage || t('creator.translation')}
              </label>
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="radio" checked={!useTranslated} onChange={() => setUseTranslated(false)} data-testid="creator-use-original" />
                {t('creator.original')}
              </label>
            </div>
          )}
          <textarea
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            maxLength={500}
            rows={2}
            placeholder={t('creator.notesPlaceholder')}
            data-testid="creator-notes"
            className="w-full bg-surface border border-line rounded-lg px-2.5 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-indigo-500 resize-none"
          />
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void generate()}
              disabled={busy || !loaded}
              data-testid="creator-generate"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-xs font-semibold text-white cursor-pointer"
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              {pack ? t('creator.regenerate') : t('creator.generate')}
            </button>
            {busy && <span className="text-[11px] text-zinc-400">{t('creator.working')}</span>}
            {pack && !busy && (
              <button
                type="button"
                onClick={() => onDownload(api.getCreatorPackDownloadUrl(jobId))}
                data-testid="creator-download"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 border border-zinc-700/60 text-xs text-zinc-200 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                {t('creator.download')}
              </button>
            )}
          </div>
          {error && <p className="text-[11px] text-rose-300" data-testid="creator-error">{error}</p>}
        </div>

        {pack && (
          <div className="space-y-4" data-testid="creator-result">
            {pack.titles.length > 0 && (
              <div className={section}>
                <div className={heading}>{t('creator.titles')}</div>
                <ul className="space-y-1">
                  {pack.titles.map((title, i) => (
                    <li key={i} className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-sunken border border-line text-xs text-zinc-100" dir="auto">
                      <span>{title}</span>
                      <CopyButton text={title} testId={`creator-copy-title-${i}`} label={t('creator.copy')} />
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className={section}>
              <div className={heading}>
                <span>{t('creator.description')}</span>
                <CopyButton text={descriptionWithChapters(pack)} testId="creator-copy-description" label={t('creator.copy')} />
              </div>
              <pre className="whitespace-pre-wrap px-2.5 py-2 rounded-lg bg-sunken border border-line text-xs text-zinc-200 font-sans leading-relaxed" dir="auto" data-testid="creator-description">
                {descriptionWithChapters(pack)}
              </pre>
              {pack.chapters.length === 0 && <p className="text-[11px] text-zinc-500">{t('creator.noChapters')}</p>}
            </div>

            {pack.chapters.length > 0 && (
              <div className={section}>
                <div className={heading}>{t('creator.chapters')}</div>
                <div className="flex flex-wrap gap-1.5">
                  {pack.chapters.map((c) => (
                    <button
                      key={c.start}
                      type="button"
                      onClick={() => onSeek(c.start)}
                      className="px-2 py-1 rounded-lg bg-sunken border border-line hover:border-indigo-500/50 text-[11px] text-zinc-300 cursor-pointer"
                      dir="auto"
                    >
                      <span className="font-mono text-indigo-300" dir="ltr">{c.time}</span> {c.title}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {pack.shorts.length > 0 && (
              <div className={section}>
                <div className={heading}>{t('creator.shorts')}</div>
                <ul className="space-y-1.5">
                  {pack.shorts.map((s, i) => (
                    <li key={i}>
                      <button
                        type="button"
                        onClick={() => onSeek(s.start)}
                        data-testid={`creator-short-${i}`}
                        className="w-full text-start px-2.5 py-2 rounded-lg bg-sunken border border-line hover:border-amber-500/50 cursor-pointer"
                      >
                        <span className="flex items-center gap-2 text-xs text-zinc-100" dir="auto">
                          <Scissors className="w-3.5 h-3.5 text-amber-400 flex-shrink-0" />
                          <span className="font-mono text-amber-300" dir="ltr">{s.time}</span>
                          <span className="font-medium">{s.title}</span>
                        </span>
                        {s.hook && <span className="block mt-0.5 text-[11px] text-zinc-400" dir="auto">{s.hook}</span>}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
