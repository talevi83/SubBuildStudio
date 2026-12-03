import React, { useEffect, useState } from 'react';
import { CheckCircle2, Cpu, Languages, Rocket, Sparkles, X } from 'lucide-react';
import { useT } from '../../i18n';
import { useUiStore } from '../../store/useUiStore';
import { useJobStore } from '../../store/useJobStore';
import { recommendWhisperModel } from '../../utils/recommendModel';

const STEPS = 4;

/**
 * First start: what the app does, what this computer can run (and the speech model that fits it),
 * whether translation is ready. Shown once; Help → "Show the welcome tour" brings it back.
 * The API-key dialog (FirstRunApiKeyModal) waits until this is closed.
 */
export const OnboardingWizard: React.FC = () => {
  const t = useT();
  const done = useUiStore((s) => s.onboardingDone);
  const setDone = useUiStore((s) => s.setOnboardingDone);
  const tourOpen = useUiStore((s) => s.tourOpen);
  const setTourOpen = useUiStore((s) => s.setTourOpen);
  const systemInfo = useJobStore((s) => s.systemInfo);
  const jobsLoaded = useJobStore((s) => s.jobsLoaded);
  const hasJobs = useJobStore((s) => s.jobs.length > 0);
  const pipelineConfig = useJobStore((s) => s.pipelineConfig);
  const updatePipelineConfig = useJobStore((s) => s.updatePipelineConfig);
  const [step, setStep] = useState(0);

  // Someone who already has projects knows the app: no tour unless asked for from Help
  const existingUser = !done && jobsLoaded && hasJobs;
  useEffect(() => {
    if (existingUser) setDone(true);
  }, [existingUser, setDone]);

  const firstRun = !done && jobsLoaded && !hasJobs;
  if (!systemInfo || !(tourOpen || firstRun)) return null;

  const hw = systemInfo.hardware;
  const models = systemInfo.whisper_models ?? [];
  const recommended = recommendWhisperModel(hw, models, systemInfo.whisper_default_model);
  const aiReady = Boolean(systemInfo.is_ai_configured || systemInfo.is_gemini_configured);
  const close = () => {
    setDone(true);
    setTourOpen(false);
    setStep(0);
  };

  const point = (text: string) => (
    <li className="flex items-start gap-2">
      <CheckCircle2 className="w-4 h-4 text-emerald-400 flex-shrink-0 mt-0.5" />
      <span>{text}</span>
    </li>
  );

  const body = [
    <div key="welcome" className="space-y-3">
      <h3 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
        <Sparkles className="w-4 h-4 text-indigo-400" />
        {t('onboarding.welcomeLead')}
      </h3>
      <ul className="space-y-2 text-xs text-zinc-300 leading-relaxed">
        {point(t('onboarding.welcomePoint1'))}
        {point(t('onboarding.welcomePoint2'))}
        {point(t('onboarding.welcomePoint3'))}
      </ul>
    </div>,
    <div key="computer" className="space-y-3 text-xs text-zinc-300 leading-relaxed">
      <h3 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
        <Cpu className="w-4 h-4 text-cyan-400" />
        {t('onboarding.computerTitle')}
      </h3>
      <p data-testid="onboarding-hardware">
        {hw?.cuda_available && hw.gpu_name
          ? t('onboarding.computerGpu', {
              gpu: hw.gpu_name,
              vram: hw.vram_total_mb ? Math.round(hw.vram_total_mb / 1024) : '?',
            })
          : t('onboarding.computerCpu', { cores: hw?.cpu_count ?? '?' })}
      </p>
      <p className="font-semibold text-zinc-100" data-testid="onboarding-model">
        {t('onboarding.computerRecommend', { model: recommended })}
      </p>
      <p className="text-zinc-400">{t('onboarding.computerWhy')}</p>
      {pipelineConfig.whisper_model === recommended ? (
        <p className="text-emerald-300 flex items-center gap-1.5">
          <CheckCircle2 className="w-3.5 h-3.5" />
          {t('onboarding.modelChosen')}
        </p>
      ) : (
        <button
          type="button"
          onClick={() => updatePipelineConfig({ whisper_model: recommended })}
          data-testid="onboarding-use-model"
          className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold cursor-pointer"
        >
          {t('onboarding.useModel')}
        </button>
      )}
    </div>,
    <div key="ai" className="space-y-3 text-xs text-zinc-300 leading-relaxed">
      <h3 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
        <Languages className="w-4 h-4 text-amber-400" />
        {t('onboarding.aiTitle')}
      </h3>
      <p data-testid="onboarding-ai">{aiReady ? t('onboarding.aiReady') : t('onboarding.aiMissing')}</p>
    </div>,
    <div key="start" className="space-y-3 text-xs text-zinc-300 leading-relaxed">
      <h3 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
        <Rocket className="w-4 h-4 text-emerald-400" />
        {t('onboarding.startTitle')}
      </h3>
      <p>{t('onboarding.startBody')}</p>
    </div>,
  ];

  const last = step === STEPS - 1;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4" role="dialog" aria-modal="true" aria-labelledby="onboarding-title" data-testid="onboarding">
      <div className="w-full max-w-lg bg-surface border border-line rounded-2xl shadow-2xl">
        <div className="flex items-center justify-between px-5 py-3 border-b border-line">
          <div>
            <h2 id="onboarding-title" className="text-sm font-bold text-zinc-50">{t('onboarding.title')}</h2>
            <p className="text-[11px] text-zinc-500">{t('onboarding.step', { n: step + 1, total: STEPS })}</p>
          </div>
          <button type="button" onClick={close} aria-label={t('onboarding.skip')} className="text-zinc-400 hover:text-zinc-100 cursor-pointer" data-testid="onboarding-close">
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="px-5 py-4 min-h-[180px]">{body[step]}</div>
        <div className="flex items-center justify-between gap-2 px-5 py-3 border-t border-line">
          <div className="flex gap-1" aria-hidden>
            {Array.from({ length: STEPS }, (_, i) => (
              <span key={i} className={`h-1.5 w-6 rounded-full ${i <= step ? 'bg-indigo-500' : 'bg-zinc-700'}`} />
            ))}
          </div>
          <div className="flex gap-2">
            {step === 0 ? (
              <button type="button" onClick={close} className="px-3 py-1.5 rounded-lg text-xs text-zinc-400 hover:text-zinc-100 cursor-pointer" data-testid="onboarding-skip">
                {t('onboarding.skip')}
              </button>
            ) : (
              <button type="button" onClick={() => setStep(step - 1)} className="px-3 py-1.5 rounded-lg text-xs text-zinc-300 border border-line hover:text-white cursor-pointer">
                {t('onboarding.back')}
              </button>
            )}
            <button
              type="button"
              onClick={() => (last ? close() : setStep(step + 1))}
              data-testid={last ? 'onboarding-finish' : 'onboarding-next'}
              className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white cursor-pointer"
            >
              {last ? t('onboarding.finish') : t('onboarding.next')}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
