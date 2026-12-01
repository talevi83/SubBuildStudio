import React, { useState } from 'react';
import { FileVideo, Link2, Loader2 } from 'lucide-react';
import { useJobStore } from '../../store/useJobStore';
import { useT } from '../../i18n';
import { isActiveStatus } from '../../types';
import { isDesktopWindow, pickLocalMediaFile } from '../../utils/desktop';

/** The open project's video isn't on this computer (an imported project, a moved file): link it. */
export const MissingVideoBanner: React.FC = () => {
  const t = useT();
  const activeJob = useJobStore((s) => s.activeJob);
  const relink = useJobStore((s) => s.relinkActiveVideo);
  const [open, setOpen] = useState(false);
  const [path, setPath] = useState('');
  const [busy, setBusy] = useState(false);

  if (!activeJob || activeJob.video_available !== false || isActiveStatus(activeJob.status)) return null;

  const submit = async (value: string) => {
    if (!value.trim()) return;
    setBusy(true);
    const ok = await relink(value.trim());
    setBusy(false);
    if (ok) {
      setOpen(false);
      setPath('');
    }
  };

  const browse = async () => {
    const picked = await pickLocalMediaFile();
    if (picked) void submit(picked);
  };

  return (
    <div className="mx-4 mt-3 p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 text-xs space-y-2" data-testid="missing-video">
      <div className="flex flex-wrap items-center gap-2">
        <FileVideo className="w-4 h-4 text-amber-400 flex-shrink-0" />
        <span className="text-amber-200 flex-1 min-w-0">
          {t('project.videoMissing')} <span className="font-mono text-[11px] text-amber-300/80" dir="ltr">{activeJob.video_path}</span>
        </span>
        {!open && (
          <button
            type="button"
            onClick={() => (isDesktopWindow() ? void browse() : setOpen(true))}
            data-testid="relink-open"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-500 text-white font-semibold cursor-pointer"
          >
            <Link2 className="w-3.5 h-3.5" />
            {t('project.linkVideo')}
          </button>
        )}
      </div>
      {open && (
        <div className="flex gap-2">
          <input
            value={path}
            onChange={(e) => setPath(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && void submit(path)}
            placeholder={t('project.videoPathPlaceholder')}
            data-testid="relink-path"
            dir="ltr"
            autoFocus
            className="flex-1 min-w-0 bg-surface border border-line rounded-lg px-2.5 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-amber-500"
          />
          <button
            type="button"
            onClick={() => void submit(path)}
            disabled={busy || !path.trim()}
            data-testid="relink-submit"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-500 disabled:opacity-40 text-white font-semibold cursor-pointer"
          >
            {busy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
            {t('project.link')}
          </button>
        </div>
      )}
    </div>
  );
};
