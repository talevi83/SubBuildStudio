import { create } from 'zustand';

/** "Tell me when a project finishes": a system notification and / or a chime (kept in this browser). */
const STORAGE_KEY = 'subbuild.notifications';

interface NotifyPrefs {
  systemNotification: boolean;
  sound: boolean;
}

interface NotifyState extends NotifyPrefs {
  setSystemNotification: (on: boolean) => void;
  setSound: (on: boolean) => void;
}

const DEFAULTS: NotifyPrefs = { systemNotification: true, sound: true };

function load(): NotifyPrefs {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}') as Partial<NotifyPrefs>;
    return {
      systemNotification: typeof raw.systemNotification === 'boolean' ? raw.systemNotification : DEFAULTS.systemNotification,
      sound: typeof raw.sound === 'boolean' ? raw.sound : DEFAULTS.sound,
    };
  } catch {
    return { ...DEFAULTS };
  }
}

function save(prefs: NotifyPrefs) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    /* storage unavailable: the choice lasts until the page is reloaded */
  }
}

export const useNotifyStore = create<NotifyState>((set, get) => ({
  ...load(),
  setSystemNotification: (systemNotification) => {
    save({ systemNotification, sound: get().sound });
    set({ systemNotification });
  },
  setSound: (sound) => {
    save({ systemNotification: get().systemNotification, sound });
    set({ sound });
  },
}));
