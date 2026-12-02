import React, { useState } from 'react';
import { Bell, BellRing, Volume2 } from 'lucide-react';
import { useT } from '../../i18n';
import { useNotifyStore } from '../../store/useNotifyStore';
import {
  notificationSupport,
  playChime,
  requestNotificationPermission,
  showSystemNotification,
} from '../../utils/notifications';
import type { NotificationSupport } from '../../utils/notifications';

const card = 'bg-surface border border-line rounded-xl p-5 shadow-lg space-y-4';

const Switch: React.FC<{
  checked: boolean;
  onChange: (on: boolean) => void;
  label: string;
  hint: string;
  icon: React.ReactNode;
  testId: string;
}> = ({ checked, onChange, label, hint, icon, testId }) => (
  <label className="flex items-start gap-3 p-3 rounded-xl bg-sunken border border-line hover:border-zinc-600 cursor-pointer transition-colors">
    <span className="mt-0.5 text-indigo-400">{icon}</span>
    <span className="flex-1 min-w-0">
      <span className="block text-xs font-semibold text-zinc-100">{label}</span>
      <span className="block text-[11px] text-zinc-400 mt-0.5 leading-relaxed">{hint}</span>
    </span>
    <input
      type="checkbox"
      role="switch"
      data-testid={testId}
      aria-checked={checked}
      checked={checked}
      onChange={(e) => onChange(e.target.checked)}
      className="sr-only peer"
    />
    <span
      className={`relative mt-0.5 inline-flex h-5 w-9 flex-shrink-0 rounded-full transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-indigo-500 ${
        checked ? 'bg-indigo-600' : 'bg-zinc-700'
      }`}
      aria-hidden
    >
      <span
        className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-all ${
          checked ? 'start-4.5' : 'start-0.5'
        }`}
      />
    </span>
  </label>
);

/** Settings → System: a notification and / or a chime when a project finishes. */
export const NotificationsSection: React.FC = () => {
  const t = useT();
  const systemNotification = useNotifyStore((s) => s.systemNotification);
  const sound = useNotifyStore((s) => s.sound);
  const setSystemNotification = useNotifyStore((s) => s.setSystemNotification);
  const setSound = useNotifyStore((s) => s.setSound);
  const [support, setSupport] = useState<NotificationSupport>(() => notificationSupport());

  const toggleSystem = async (on: boolean) => {
    setSystemNotification(on);
    // The browser only asks from a click: this is the moment
    if (on) setSupport(await requestNotificationPermission());
  };

  const test = async () => {
    if (sound) playChime('completed');
    if (systemNotification) {
      const now = await requestNotificationPermission();
      setSupport(now);
      await showSystemNotification(t('notifications.doneTitle'), t('notifications.testBody'));
    }
  };

  return (
    <section className={card} data-testid="settings-notifications">
      <div className="flex items-start justify-between gap-3 border-b border-line pb-3">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
            <Bell className="w-4 h-4 text-indigo-400" />
            {t('notifications.title')}
          </h2>
          <p className="text-[11px] text-zinc-400 mt-0.5">{t('notifications.hint')}</p>
        </div>
        <button
          type="button"
          onClick={() => void test()}
          disabled={!sound && !systemNotification}
          data-testid="notifications-test"
          className="px-3 py-1.5 rounded-lg bg-sunken hover:bg-zinc-800 border border-line text-xs text-zinc-300 hover:text-zinc-100 cursor-pointer transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
        >
          {t('notifications.test')}
        </button>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <Switch
          checked={systemNotification}
          onChange={(on) => void toggleSystem(on)}
          label={t('notifications.systemLabel')}
          hint={t('notifications.systemHint')}
          icon={<BellRing className="w-4 h-4" />}
          testId="notifications-system-switch"
        />
        <Switch
          checked={sound}
          onChange={setSound}
          label={t('notifications.soundLabel')}
          hint={t('notifications.soundHint')}
          icon={<Volume2 className="w-4 h-4" />}
          testId="notifications-sound-switch"
        />
      </div>
      {systemNotification && (support === 'denied' || support === 'unsupported') && (
        <p className="text-[11px] text-amber-300" data-testid="notifications-blocked">
          {support === 'denied' ? t('notifications.blocked') : t('notifications.unsupported')}
        </p>
      )}
    </section>
  );
};
