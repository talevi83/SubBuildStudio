import React, { useEffect, useState } from 'react';
import { Bug, ChevronDown, ChevronUp, Copy, ExternalLink, Loader2, X } from 'lucide-react';
import { api } from '../../services/api';
import { useT } from '../../i18n';
import { useReportStore } from '../../store/useReportStore';
import { copyText } from '../../utils/clipboard';
import { issueUrl, reportBody } from '../../utils/issueReport';

/** "Report a problem": a GitHub issue filled in with what happened and (if allowed) the system facts and log. */
export const ReportProblemDialog: React.FC = () => {
  const t = useT();
  const open = useReportStore((s) => s.open);
  const prefill = useReportStore((s) => s.prefill);
  const close = useReportStore((s) => s.closeReport);
  if (!open) return null;
  return <ReportForm key={prefill ?? ''} prefill={prefill} onClose={close} t={t} />;
};

const ReportForm: React.FC<{ prefill: string | null; onClose: () => void; t: ReturnType<typeof useT> }> = ({ prefill, onClose, t }) => {
  const [title, setTitle] = useState(prefill ? prefill.split('\n')[0].slice(0, 120) : '');
  const [whatHappened, setWhatHappened] = useState(prefill ? `${t('report.errorShown')}\n> ${prefill}\n\n` : '');
  const [steps, setSteps] = useState('');
  const [includeDetails, setIncludeDetails] = useState(true);
  const [details, setDetails] = useState<string | null>(null);
  const [loadingDetails, setLoadingDetails] = useState(true);
  const [showDetails, setShowDetails] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    api
      .getDiagnostics()
      .then((d) => alive && setDetails(d.text))
      .catch(() => alive && setDetails(null))
      .finally(() => alive && setLoadingDetails(false));
    return () => {
      alive = false;
    };
  }, []);

  const parts = () => ({ title, whatHappened, steps, details: includeDetails ? details : null });

  const openOnGitHub = async () => {
    const { url, logOmitted } = issueUrl(parts());
    if (logOmitted) {
      await copyText(reportBody(parts()));
      setNote(t('report.logCopied'));
    }
    window.open(url, '_blank', 'noopener,noreferrer');
  };

  const copyAll = async () => {
    if (await copyText(`${title.trim()}\n\n${reportBody(parts())}`)) setNote(t('report.copied'));
  };

  const field = 'w-full bg-sunken border border-line rounded-lg px-2.5 py-1.5 text-xs text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-rose-500';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4" role="dialog" aria-modal="true" onClick={onClose} data-testid="report-dialog">
      <div className="w-full max-w-lg max-h-[90vh] overflow-y-auto bg-surface border border-line rounded-xl p-5 space-y-3 shadow-2xl" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
              <Bug className="w-4 h-4 text-rose-400" />
              {t('report.title')}
            </h2>
            <p className="text-[11px] text-zinc-400 mt-0.5 leading-relaxed">{t('report.hint')}</p>
          </div>
          <button type="button" onClick={onClose} aria-label={t('report.close')} className="p-1 rounded text-zinc-400 hover:text-zinc-100 cursor-pointer">
            <X className="w-4 h-4" />
          </button>
        </div>

        <input value={title} onChange={(e) => setTitle(e.target.value)} maxLength={150} placeholder={t('report.titlePlaceholder')} className={field} data-testid="report-title" />
        <textarea value={whatHappened} onChange={(e) => setWhatHappened(e.target.value)} rows={4} placeholder={t('report.whatPlaceholder')} className={`${field} resize-y`} data-testid="report-what" />
        <textarea value={steps} onChange={(e) => setSteps(e.target.value)} rows={3} placeholder={t('report.stepsPlaceholder')} className={`${field} resize-y`} data-testid="report-steps" />

        <div className="p-2.5 rounded-lg bg-sunken border border-line space-y-2">
          <div className="flex items-center justify-between gap-2">
            <label className="flex items-center gap-2 text-[11px] text-zinc-300 cursor-pointer">
              <input type="checkbox" checked={includeDetails} onChange={(e) => setIncludeDetails(e.target.checked)} data-testid="report-include-details" />
              {t('report.includeDetails')}
            </label>
            <button type="button" onClick={() => setShowDetails((v) => !v)} className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-zinc-200 cursor-pointer" data-testid="report-show-details">
              {t('report.preview')}
              {showDetails ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
            </button>
          </div>
          <p className="text-[10px] text-zinc-500">{t('report.privacy')}</p>
          {showDetails && (
            loadingDetails ? (
              <Loader2 className="w-4 h-4 animate-spin text-zinc-500" />
            ) : (
              <pre className="max-h-48 overflow-auto whitespace-pre-wrap text-[10px] text-zinc-400 font-mono" dir="ltr" data-testid="report-details">
                {details || t('report.noDetails')}
              </pre>
            )
          )}
        </div>

        <div className="flex flex-wrap justify-end gap-2 pt-1">
          <button type="button" onClick={() => void copyAll()} data-testid="report-copy" className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 border border-zinc-700/60 text-xs text-zinc-200 cursor-pointer">
            <Copy className="w-3.5 h-3.5" />
            {t('report.copy')}
          </button>
          <button
            type="button"
            onClick={() => void openOnGitHub()}
            disabled={!whatHappened.trim() && !title.trim()}
            data-testid="report-open-github"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 disabled:opacity-40 text-xs font-semibold text-white cursor-pointer"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            {t('report.openGitHub')}
          </button>
        </div>
        {note && <p className="text-[11px] text-emerald-300" data-testid="report-note">{note}</p>}
      </div>
    </div>
  );
};
