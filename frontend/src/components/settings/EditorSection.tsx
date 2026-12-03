import React from 'react';
import { SpellCheck } from 'lucide-react';
import { useT } from '../../i18n';
import { useUiStore } from '../../store/useUiStore';

const card = 'bg-surface border border-line rounded-xl p-5 shadow-lg space-y-4';

/** Settings → System: editor preferences (spell check while editing subtitles). */
export const EditorSection: React.FC = () => {
  const t = useT();
  const spellCheck = useUiStore((s) => s.spellCheck);
  const setSpellCheck = useUiStore((s) => s.setSpellCheck);
  return (
    <section className={card} data-testid="settings-editor">
      <h2 className="text-sm font-semibold text-zinc-100 border-b border-line pb-3">{t('extras.editorTitle')}</h2>
      <label className="flex items-start gap-3 p-3 rounded-xl bg-sunken border border-line hover:border-zinc-600 cursor-pointer transition-colors">
        <SpellCheck className="w-4 h-4 mt-0.5 text-indigo-400" />
        <span className="flex-1 min-w-0">
          <span className="block text-xs font-semibold text-zinc-100">{t('extras.spellCheck')}</span>
          <span className="block text-[11px] text-zinc-400 mt-0.5 leading-relaxed">{t('extras.spellCheckHint')}</span>
        </span>
        <input
          type="checkbox"
          role="switch"
          data-testid="settings-spellcheck"
          checked={spellCheck}
          onChange={(e) => setSpellCheck(e.target.checked)}
          className="w-4 h-4 mt-0.5 rounded border-zinc-700 text-indigo-600 focus:ring-indigo-500 bg-zinc-800 cursor-pointer"
        />
      </label>
    </section>
  );
};
