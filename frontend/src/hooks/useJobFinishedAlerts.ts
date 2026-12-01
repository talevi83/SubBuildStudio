import { useEffect } from 'react';
import { useJobStore } from '../store/useJobStore';
import { useNotifyStore } from '../store/useNotifyStore';
import { useUiStore } from '../store/useUiStore';
import { translate } from '../i18n';
import {
  AlertDeduper,
  detectActiveJobFinished,
  detectFinishedJobs,
  isStudioInBackground,
  playChime,
  primeAudioOnFirstGesture,
  showSystemNotification,
} from '../utils/notifications';
import type { FinishedJob } from '../utils/notifications';

/** Rendering a list of finished projects as one notification (a batch can end several at once). */
export function alertText(finished: FinishedJob[], language: 'en' | 'he'): { title: string; body: string } {
  const failed = finished.filter((f) => f.outcome === 'failed');
  if (finished.length === 1) {
    const only = finished[0];
    return {
      title: translate(language, only.outcome === 'completed' ? 'notifications.doneTitle' : 'notifications.failedTitle'),
      body: only.fileName,
    };
  }
  return {
    title: translate(language, 'notifications.manyTitle', { count: finished.length }),
    body: failed.length
      ? translate(language, 'notifications.manyFailedBody', { failed: failed.length })
      : finished.map((f) => f.fileName).join(', '),
  };
}

/**
 * Watches the project list and the open project: when one goes from running to completed or failed,
 * plays a chime and - if the studio is in the background - shows a system notification.
 */
export function useJobFinishedAlerts() {
  useEffect(() => {
    const deduper = new AlertDeduper();
    const unprime = primeAudioOnFirstGesture();
    const unsubscribe = useJobStore.subscribe((state, prev) => {
      const found: FinishedJob[] = [];
      if (state.jobs !== prev.jobs) found.push(...detectFinishedJobs(prev.jobs, state.jobs));
      if (state.activeJob !== prev.activeJob) {
        const active = detectActiveJobFinished(prev.activeJob, state.activeJob);
        if (active) found.push(active);
      }
      const finished = deduper.fresh(found);
      if (!finished.length) return;

      const prefs = useNotifyStore.getState();
      if (prefs.sound) playChime(finished.some((f) => f.outcome === 'failed') ? 'failed' : 'completed');
      if (prefs.systemNotification && isStudioInBackground()) {
        const { title, body } = alertText(finished, useUiStore.getState().language);
        const target = finished[0].id;
        void showSystemNotification(title, body, () => {
          useUiStore.getState().setView('studio');
          void useJobStore.getState().selectJob(target);
        });
      }
    });
    return () => {
      unsubscribe();
      unprime();
    };
  }, []);
}
