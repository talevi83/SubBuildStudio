// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, fireEvent, cleanup, act } from '@testing-library/react';
import {
  AlertDeduper,
  detectActiveJobFinished,
  detectFinishedJobs,
} from '../utils/notifications';
import * as notifications from '../utils/notifications';
import { alertText, useJobFinishedAlerts } from '../hooks/useJobFinishedAlerts';
import { useJobStore } from '../store/useJobStore';
import { useNotifyStore } from '../store/useNotifyStore';
import { useUiStore } from '../store/useUiStore';
import { NotificationsSection } from '../components/settings/NotificationsSection';
import type { Job, JobStatus } from '../types';

const job = (id: string, status: JobStatus, file_name = `${id}.mkv`) => ({ id, status, file_name }) as Job;

describe('detecting finished projects', () => {
  it('reports running -> completed / failed, never cancelled or already finished ones', () => {
    const prev = [job('a', 'TRANSCRIBING'), job('b', 'TRANSLATING'), job('c', 'QUEUED'), job('d', 'COMPLETED')];
    const next = [job('a', 'COMPLETED'), job('b', 'FAILED'), job('c', 'CANCELLED'), job('d', 'COMPLETED'), job('e', 'COMPLETED')];
    expect(detectFinishedJobs(prev, next)).toEqual([
      { id: 'a', fileName: 'a.mkv', outcome: 'completed' },
      { id: 'b', fileName: 'b.mkv', outcome: 'failed' },
    ]);
  });

  it('reports the open project finishing, only for the same project', () => {
    expect(detectActiveJobFinished(job('a', 'TRANSLATING'), job('a', 'COMPLETED'))?.outcome).toBe('completed');
    expect(detectActiveJobFinished(job('a', 'TRANSLATING'), job('b', 'COMPLETED'))).toBeNull();
    expect(detectActiveJobFinished(job('a', 'COMPLETED'), job('a', 'COMPLETED'))).toBeNull();
    expect(detectActiveJobFinished(null, job('a', 'COMPLETED'))).toBeNull();
  });

  it('announces a project once even when the list and the open project both report it', () => {
    let now = 1000;
    const dedupe = new AlertDeduper(15000, () => now);
    const item = { id: 'a', fileName: 'a.mkv', outcome: 'completed' as const };
    expect(dedupe.fresh([item])).toHaveLength(1);
    expect(dedupe.fresh([item])).toHaveLength(0);
    now += 20000; // a later run of the same project is news again
    expect(dedupe.fresh([item])).toHaveLength(1);
  });

  it('words one or many finished projects', () => {
    expect(alertText([{ id: 'a', fileName: 'Movie.mkv', outcome: 'completed' }], 'en')).toEqual({
      title: 'Subtitles ready',
      body: 'Movie.mkv',
    });
    expect(alertText([{ id: 'a', fileName: 'Movie.mkv', outcome: 'failed' }], 'he').title).toBe('פרויקט נכשל');
    const many = alertText(
      [
        { id: 'a', fileName: 'A.mkv', outcome: 'completed' },
        { id: 'b', fileName: 'B.mkv', outcome: 'failed' },
      ],
      'en'
    );
    expect(many.title).toBe('2 projects finished');
    expect(many.body).toContain('1 of them failed');
  });
});

const Harness = () => {
  useJobFinishedAlerts();
  return null;
};

describe('alerts when a project finishes', () => {
  beforeEach(() => {
    localStorage.clear();
    useUiStore.setState({ language: 'en' });
    useNotifyStore.setState({ systemNotification: true, sound: true });
    useJobStore.setState({ jobs: [job('a', 'TRANSCRIBING', 'Movie.mkv')], activeJob: null });
  });
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('plays a chime, and notifies only while the studio is in the background', async () => {
    const chime = vi.spyOn(notifications, 'playChime').mockReturnValue(true);
    const notify = vi.spyOn(notifications, 'showSystemNotification').mockResolvedValue(true);
    const background = vi.spyOn(notifications, 'isStudioInBackground').mockReturnValue(true);
    render(<Harness />);

    act(() => useJobStore.setState({ jobs: [job('a', 'COMPLETED', 'Movie.mkv')] }));
    expect(chime).toHaveBeenCalledWith('completed');
    expect(notify).toHaveBeenCalledWith('Subtitles ready', 'Movie.mkv', expect.any(Function));

    background.mockReturnValue(false);
    act(() => useJobStore.setState({ jobs: [job('b', 'TRANSLATING')] }));
    act(() => useJobStore.setState({ jobs: [job('b', 'FAILED')] }));
    expect(chime).toHaveBeenLastCalledWith('failed');
    expect(notify).toHaveBeenCalledTimes(1); // the user is looking at the studio: the chime is enough
  });

  it('stays silent when both are switched off', () => {
    const chime = vi.spyOn(notifications, 'playChime').mockReturnValue(true);
    const notify = vi.spyOn(notifications, 'showSystemNotification').mockResolvedValue(true);
    vi.spyOn(notifications, 'isStudioInBackground').mockReturnValue(true);
    useNotifyStore.setState({ systemNotification: false, sound: false });
    render(<Harness />);
    act(() => useJobStore.setState({ jobs: [job('a', 'COMPLETED')] }));
    expect(chime).not.toHaveBeenCalled();
    expect(notify).not.toHaveBeenCalled();
  });
});

describe('notification settings', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    localStorage.clear();
  });

  it('remembers both switches', () => {
    useNotifyStore.setState({ systemNotification: true, sound: true });
    vi.spyOn(notifications, 'requestNotificationPermission').mockResolvedValue('granted');
    const { getByTestId } = render(<NotificationsSection />);
    fireEvent.click(getByTestId('notifications-sound-switch'));
    fireEvent.click(getByTestId('notifications-system-switch'));
    expect(useNotifyStore.getState().sound).toBe(false);
    expect(useNotifyStore.getState().systemNotification).toBe(false);
    const saved = JSON.parse(localStorage.getItem('subbuild.notifications') || '{}');
    expect(saved.sound).toBe(false);
    expect(saved.systemNotification).toBe(false);
  });

  it('explains when the browser blocks notifications', async () => {
    useNotifyStore.setState({ systemNotification: false, sound: true });
    vi.spyOn(notifications, 'notificationSupport').mockReturnValue('default');
    vi.spyOn(notifications, 'requestNotificationPermission').mockResolvedValue('denied');
    const { getByTestId, findByTestId } = render(<NotificationsSection />);
    await act(async () => {
      fireEvent.click(getByTestId('notifications-system-switch'));
    });
    expect(useNotifyStore.getState().systemNotification).toBe(true);
    expect((await findByTestId('notifications-blocked')).textContent).toContain('blocks notifications');
  });
});
