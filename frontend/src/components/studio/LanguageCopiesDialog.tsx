import React, { useState } from 'react';
import { Languages, Loader2 } from 'lucide-react';
import { useT } from '../../i18n';
import { LanguageChips } from '../ingest/LanguageChips';

interface Props {
  fileName: string;
  /** The project's own language (not offered) */
  targetLanguage?: string | null;
  onCancel: () => void;
  onSubmit: (languages: string[]) => Promise<boolean>;
}

/** "Translate into more languages": a new project per language, sharing this one's transcription. */
export const LanguageCopiesDialog: React.FC<Props> = ({ fileName, targetLanguage, onCancel, onSubmit }) => {
  const t = useT();
  const [picked, setPicked] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    if (!picked.length || busy) return;
    setBusy(true);
    const ok = await onSubmit(picked);
    setBusy(false);
    if (ok) onCancel();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      role="dialog"
      aria-modal="true"
      onClick={onCancel}
      data-testid="language-copies-dialog"
    >
      <div
        className="w-full max-w-md bg-surface border border-line rounded-xl p-5 space-y-4 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
          <Languages className="w-4 h-4 text-indigo-400" />
          {t('languageCopies.title')}
        </h2>
        <p className="text-xs text-zinc-400 leading-relaxed">{t('languageCopies.help', { file: fileName })}</p>
        <LanguageChips value={picked} onChange={setPicked} exclude={targetLanguage} disabled={busy} testIdPrefix="copy-lang" />
        <div className="flex justify-end gap-2 pt-1">
          <button
            type="button"
            onClick={onCancel}
            className="px-3 py-1.5 rounded-lg bg-sunken hover:bg-zinc-800 border border-line text-xs text-zinc-300 cursor-pointer"
          >
            {t('languageCopies.cancel')}
          </button>
          <button
            type="button"
            onClick={() => void submit()}
            disabled={!picked.length || busy}
            data-testid="language-copies-start"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-xs font-semibold text-white cursor-pointer"
          >
            {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
            {t('languageCopies.start', { count: picked.length })}
          </button>
        </div>
      </div>
    </div>
  );
};
