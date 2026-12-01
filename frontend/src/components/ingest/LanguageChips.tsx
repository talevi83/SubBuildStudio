import React from 'react';
import { Check } from 'lucide-react';
import { TARGET_LANGUAGES } from './languages';

interface Props {
  /** Languages picked so far (names as in TARGET_LANGUAGES, e.g. "Arabic") */
  value: string[];
  onChange: (next: string[]) => void;
  /** The project's own target language: not offered again */
  exclude?: string | null;
  disabled?: boolean;
  testIdPrefix?: string;
}

/** Toggle chips for picking several target languages. */
export const LanguageChips: React.FC<Props> = ({ value, onChange, exclude, disabled, testIdPrefix = 'lang-chip' }) => {
  const excluded = (exclude || '').toLowerCase();
  const picked = new Set(value.map((v) => v.toLowerCase()));
  const toggle = (lang: string) => {
    if (disabled) return;
    onChange(picked.has(lang.toLowerCase()) ? value.filter((v) => v.toLowerCase() !== lang.toLowerCase()) : [...value, lang]);
  };
  return (
    <div className="flex flex-wrap gap-1.5">
      {TARGET_LANGUAGES.filter((l) => l.value.toLowerCase() !== excluded).map((l) => {
        const on = picked.has(l.value.toLowerCase());
        return (
          <button
            key={l.value}
            type="button"
            role="checkbox"
            aria-checked={on}
            disabled={disabled}
            data-testid={`${testIdPrefix}-${l.value}`}
            onClick={() => toggle(l.value)}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg border text-[11px] font-medium transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
              on
                ? 'bg-indigo-600/20 border-indigo-500/60 text-indigo-200'
                : 'bg-surface border-line text-zinc-400 hover:text-zinc-200 hover:border-zinc-600'
            }`}
          >
            {on && <Check className="w-3 h-3" />}
            {l.label}
          </button>
        );
      })}
    </div>
  );
};
