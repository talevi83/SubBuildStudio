import type { MessageKey } from '../../i18n';

export type SettingsCategory = 'keys' | 'models' | 'cost' | 'system';
export type SettingsWidgetSpan = 4 | 5 | 6 | 7 | 8 | 12;
export type SettingsWidgetSize = 'default' | 'half' | 'full';

export interface SettingsLayout {
  order: string[];
  hidden: string[];
  sizes: Record<string, SettingsWidgetSize>;
}

export interface SettingsWidgetMeta {
  id: string;
  category: SettingsCategory;
  titleKey: MessageKey;
  defaultSpan: SettingsWidgetSpan;
  resizable: boolean;
}

export interface SettingsCategoryMeta {
  id: SettingsCategory;
  labelKey: MessageKey;
}

export const SETTINGS_CATEGORIES: readonly SettingsCategoryMeta[] = [
  { id: 'keys', labelKey: 'settings.navKeys' },
  { id: 'models', labelKey: 'settings.navModels' },
  { id: 'cost', labelKey: 'settings.navCost' },
  { id: 'system', labelKey: 'settings.navSystem' },
];

export const SETTINGS_WIDGETS: readonly SettingsWidgetMeta[] = [
  { id: 'apiKeys', category: 'keys', titleKey: 'settings.apiKey.title', defaultSpan: 12, resizable: true },
  { id: 'aiModels', category: 'models', titleKey: 'settings.aiModels', defaultSpan: 12, resizable: false },
  { id: 'costSaver', category: 'cost', titleKey: 'settings.costSaver.label', defaultSpan: 5, resizable: true },
  { id: 'costEstimate', category: 'cost', titleKey: 'settings.estimate', defaultSpan: 7, resizable: true },
  { id: 'translationMemory', category: 'models', titleKey: 'memory.title', defaultSpan: 12, resizable: true },
  { id: 'notifications', category: 'system', titleKey: 'notifications.title', defaultSpan: 12, resizable: true },
  { id: 'watchFolders', category: 'system', titleKey: 'watch.title', defaultSpan: 12, resizable: true },
  { id: 'editor', category: 'system', titleKey: 'extras.editorTitle', defaultSpan: 4, resizable: true },
  { id: 'backups', category: 'system', titleKey: 'extras.backupsTitle', defaultSpan: 8, resizable: true },
  { id: 'storage', category: 'system', titleKey: 'settings.storage', defaultSpan: 8, resizable: true },
  { id: 'diagnostics', category: 'system', titleKey: 'settings.diagnostics', defaultSpan: 4, resizable: true },
];

export const SPAN_CLASSES: Record<SettingsWidgetSpan, string> = {
  4: 'lg:col-span-4',
  5: 'lg:col-span-5',
  6: 'lg:col-span-6',
  7: 'lg:col-span-7',
  8: 'lg:col-span-8',
  12: 'lg:col-span-12',
};

export const DEFAULT_SETTINGS_LAYOUT: SettingsLayout = {
  order: [],
  hidden: [],
  sizes: {},
};

function uniqueStrings(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item === 'string' && item.length > 0 && !seen.has(item)) {
      seen.add(item);
      out.push(item);
    }
  }
  return out;
}

export function sanitizeSettingsLayout(raw: unknown): SettingsLayout {
  if (!raw || typeof raw !== 'object') {
    return { order: [], hidden: [], sizes: {} };
  }
  const rec = raw as Record<string, unknown>;
  const sizes: Record<string, SettingsWidgetSize> = {};
  if (rec.sizes && typeof rec.sizes === 'object' && !Array.isArray(rec.sizes)) {
    for (const [key, val] of Object.entries(rec.sizes as Record<string, unknown>)) {
      if (key.length > 0 && (val === 'half' || val === 'full')) {
        sizes[key] = val;
      }
    }
  }
  return {
    order: uniqueStrings(rec.order),
    hidden: uniqueStrings(rec.hidden),
    sizes,
  };
}

/** Resolve the full ordered list of available widget IDs, preserving saved order and appending any new IDs. */
export function resolveWidgetOrder(availableIds: readonly string[], savedOrder: readonly string[]): string[] {
  const availableSet = new Set(availableIds);
  const seen = new Set<string>();
  const out: string[] = [];
  for (const id of savedOrder) {
    if (availableSet.has(id) && !seen.has(id)) {
      seen.add(id);
      out.push(id);
    }
  }
  for (const id of availableIds) {
    if (!seen.has(id)) {
      seen.add(id);
      out.push(id);
    }
  }
  return out;
}

/**
 * Move `sourceId` to `targetId`'s position within the resolved active widget list,
 * preserving any unknown extra IDs from `savedOrder` (e.g. personal-edition widgets) at the end.
 */
export function moveWidgetInOrder(
  availableIds: readonly string[],
  savedOrder: readonly string[],
  sourceId: string,
  targetId: string,
): string[] {
  const current = resolveWidgetOrder(availableIds, savedOrder);
  const availableSet = new Set(availableIds);
  const extras = uniqueStrings(savedOrder).filter((id) => !availableSet.has(id));
  if (sourceId === targetId) return [...current, ...extras];
  const from = current.indexOf(sourceId);
  const to = current.indexOf(targetId);
  if (from === -1 || to === -1) return [...current, ...extras];
  const next = [...current];
  const [moved] = next.splice(from, 1);
  next.splice(to, 0, moved);
  return [...next, ...extras];
}

/** Move `widgetId` one step earlier (-1) or later (+1) in the currently visible subset of widgets. */
export function stepWidgetInVisibleList(
  availableIds: readonly string[],
  savedOrder: readonly string[],
  visibleIds: readonly string[],
  widgetId: string,
  direction: -1 | 1,
): string[] {
  const idx = visibleIds.indexOf(widgetId);
  const neighborIdx = idx + direction;
  if (idx === -1 || neighborIdx < 0 || neighborIdx >= visibleIds.length) {
    return resolveWidgetOrder(availableIds, savedOrder);
  }
  return moveWidgetInOrder(availableIds, savedOrder, widgetId, visibleIds[neighborIdx]);
}

export function resolveWidgetSpan(meta: SettingsWidgetMeta, size?: SettingsWidgetSize): SettingsWidgetSpan {
  if (!meta.resizable) return 12;
  if (size === 'full') return 12;
  if (size === 'half') return 6;
  return meta.defaultSpan;
}

export function nextWidgetSize(meta: SettingsWidgetMeta, current?: SettingsWidgetSize): SettingsWidgetSize {
  if (!meta.resizable) return 'default';
  const currentSpan = resolveWidgetSpan(meta, current);
  return currentSpan === 12 ? 'half' : 'full';
}

export function isLayoutCustomized(layout: SettingsLayout, availableIds: readonly string[]): boolean {
  const availableSet = new Set(availableIds);
  if (layout.hidden.some((id) => availableSet.has(id))) return true;
  if (Object.entries(layout.sizes).some(([id, size]) => availableSet.has(id) && (size === 'half' || size === 'full'))) {
    return true;
  }
  const resolved = resolveWidgetOrder(availableIds, layout.order);
  return resolved.some((id, i) => id !== availableIds[i]);
}
