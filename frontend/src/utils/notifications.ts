/**
 * "Your subtitles are ready": a short chime and, while the studio is in the background, a system
 * notification - through the desktop app's tray icon, or the browser's Notification API.
 */
import type { Job, JobStatus } from '../types';
import { isActiveStatus } from '../types';
import { desktopApi } from './desktop';

export type FinishOutcome = 'completed' | 'failed';

export interface FinishedJob {
  id: string;
  fileName: string;
  outcome: FinishOutcome;
}

type JobLike = Pick<Job, 'id' | 'status' | 'file_name'>;

function outcomeOf(status: JobStatus): FinishOutcome | null {
  if (status === 'COMPLETED') return 'completed';
  if (status === 'FAILED') return 'failed';
  return null; // CANCELLED is the user's own doing: nothing to announce
}

/** Jobs that were running in `prev` and have now completed or failed. */
export function detectFinishedJobs(prev: readonly JobLike[], next: readonly JobLike[]): FinishedJob[] {
  const before = new Map(prev.map((j) => [j.id, j.status]));
  const finished: FinishedJob[] = [];
  for (const job of next) {
    const was = before.get(job.id);
    if (!was || !isActiveStatus(was)) continue;
    const outcome = outcomeOf(job.status);
    if (outcome) finished.push({ id: job.id, fileName: job.file_name, outcome });
  }
  return finished;
}

/** The open project going from running to completed / failed (its WebSocket sees that first). */
export function detectActiveJobFinished(prev: JobLike | null, next: JobLike | null): FinishedJob | null {
  if (!prev || !next || prev.id !== next.id || !isActiveStatus(prev.status)) return null;
  const outcome = outcomeOf(next.status);
  return outcome ? { id: next.id, fileName: next.file_name, outcome } : null;
}

/** A job reported by both the list and the open project is announced once. */
export class AlertDeduper {
  private seen = new Map<string, number>();
  private windowMs: number;
  private now: () => number;

  constructor(windowMs = 15000, now: () => number = () => Date.now()) {
    this.windowMs = windowMs;
    this.now = now;
  }

  fresh(items: FinishedJob[]): FinishedJob[] {
    const t = this.now();
    for (const [key, at] of this.seen) if (t - at > this.windowMs) this.seen.delete(key);
    return items.filter((item) => {
      const key = `${item.id}:${item.outcome}`;
      if (this.seen.has(key)) return false;
      this.seen.set(key, t);
      return true;
    });
  }
}

// ----------------------------------------------------------------------------- sound

let audioContext: AudioContext | null = null;

function context(): AudioContext | null {
  if (audioContext) return audioContext;
  const Ctx =
    (typeof window !== 'undefined' &&
      (window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext)) ||
    null;
  if (!Ctx) return null;
  try {
    audioContext = new Ctx();
  } catch {
    audioContext = null;
  }
  return audioContext;
}

/** Browsers start audio only after a user gesture: unlock it on the first click / key press. */
export function primeAudioOnFirstGesture(): () => void {
  if (typeof window === 'undefined') return () => {};
  const unlock = () => {
    const ctx = context();
    if (ctx && ctx.state === 'suspended') void ctx.resume().catch(() => {});
    window.removeEventListener('pointerdown', unlock);
    window.removeEventListener('keydown', unlock);
  };
  window.addEventListener('pointerdown', unlock, { once: true });
  window.addEventListener('keydown', unlock, { once: true });
  return () => {
    window.removeEventListener('pointerdown', unlock);
    window.removeEventListener('keydown', unlock);
  };
}

/** Two rising notes for "done", two falling ones for "failed" (synthesized: no audio file). */
export function playChime(outcome: FinishOutcome): boolean {
  const ctx = context();
  if (!ctx) return false;
  try {
    if (ctx.state === 'suspended') void ctx.resume().catch(() => {});
    const notes = outcome === 'completed' ? [660, 880] : [494, 349];
    const start = ctx.currentTime + 0.02;
    notes.forEach((freq, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.value = freq;
      const t0 = start + i * 0.17;
      gain.gain.setValueAtTime(0.0001, t0);
      gain.gain.exponentialRampToValueAtTime(0.22, t0 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.38);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + 0.4);
    });
    return true;
  } catch {
    return false;
  }
}

// ----------------------------------------------------------------------------- system notification

export type NotificationSupport = 'desktop' | 'granted' | 'default' | 'denied' | 'unsupported';

export function notificationSupport(): NotificationSupport {
  if (desktopApi()?.notify) return 'desktop';
  if (typeof Notification === 'undefined') return 'unsupported';
  return Notification.permission;
}

/** Ask the browser once (call it from a click). The desktop app needs no permission. */
export async function requestNotificationPermission(): Promise<NotificationSupport> {
  const current = notificationSupport();
  if (current !== 'default') return current;
  try {
    await Notification.requestPermission();
  } catch {
    /* older browsers: callback form only - the setting simply stays "default" */
  }
  return notificationSupport();
}

/** True while the user is looking at another window / tab (then a notification is worth showing). */
export function isStudioInBackground(): boolean {
  if (typeof document === 'undefined') return false;
  return document.visibilityState === 'hidden' || !document.hasFocus();
}

export async function showSystemNotification(title: string, body: string, onClick?: () => void): Promise<boolean> {
  const api = desktopApi();
  if (api?.notify) {
    try {
      return Boolean(await api.notify(title, body));
    } catch {
      return false;
    }
  }
  if (typeof Notification === 'undefined' || Notification.permission !== 'granted') return false;
  try {
    const n = new Notification(title, { body, tag: 'subbuild-job' });
    n.onclick = () => {
      window.focus();
      onClick?.();
      n.close();
    };
    return true;
  } catch {
    return false;
  }
}
