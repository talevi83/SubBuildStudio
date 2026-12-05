import React from 'react';
import {
  ArrowDown,
  ArrowUp,
  Check,
  Columns2,
  EyeOff,
  GripVertical,
  LayoutGrid,
  Maximize2,
  Plus,
  RotateCcw,
} from 'lucide-react';
import { useT } from '../../i18n';
import {
  SETTINGS_CATEGORIES,
  SPAN_CLASSES,
  nextWidgetSize,
  resolveWidgetSpan,
  type SettingsCategory,
  type SettingsWidgetMeta,
  type SettingsWidgetSize,
} from './settingsWidgets';

const CATEGORY_LABEL_MAP: Record<SettingsCategory, (typeof SETTINGS_CATEGORIES)[number]['labelKey']> = {
  keys: 'settings.navKeys',
  models: 'settings.navModels',
  cost: 'settings.navCost',
  system: 'settings.navSystem',
};

export interface SettingsWidgetManagerProps {
  widgets: readonly SettingsWidgetMeta[];
  hiddenIds: ReadonlySet<string>;
  customized: boolean;
  onToggleHidden: (id: string, hide: boolean) => void;
  onShowAll: () => void;
  onResetLayout: () => void;
  onDone: () => void;
}

export const SettingsWidgetManager: React.FC<SettingsWidgetManagerProps> = ({
  widgets,
  hiddenIds,
  customized,
  onToggleHidden,
  onShowAll,
  onResetLayout,
  onDone,
}) => {
  const t = useT();
  const hiddenCount = widgets.filter((w) => hiddenIds.has(w.id)).length;
  const visibleCount = widgets.length - hiddenCount;

  return (
    <section
      className="bg-surface border border-indigo-500/40 rounded-xl p-4 sm:p-5 shadow-lg space-y-4"
      data-testid="settings-widget-manager"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line pb-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
              <LayoutGrid className="w-4 h-4 text-indigo-400" />
              <span>{t('settings.widgets.managerTitle')}</span>
            </h2>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
              {t('settings.widgets.shownCount', { visible: visibleCount, total: widgets.length })}
            </span>
          </div>
          <p className="text-[11px] text-zinc-400 leading-relaxed">{t('settings.widgets.managerHint')}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {hiddenCount > 0 && (
            <button
              type="button"
              onClick={onShowAll}
              data-testid="settings-widgets-show-all"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-sunken hover:bg-zinc-800 border border-line text-xs font-medium text-zinc-200 cursor-pointer transition-colors"
            >
              <Plus className="w-3.5 h-3.5 text-emerald-400" />
              <span>{t('settings.widgets.showAll')}</span>
            </button>
          )}
          {customized && (
            <button
              type="button"
              onClick={onResetLayout}
              data-testid="settings-widgets-reset"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-sunken hover:bg-zinc-800 border border-line text-xs font-medium text-zinc-300 hover:text-zinc-100 cursor-pointer transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>{t('settings.widgets.reset')}</span>
            </button>
          )}
          <button
            type="button"
            onClick={onDone}
            data-testid="settings-widgets-done"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white cursor-pointer transition-colors shadow-sm"
          >
            <Check className="w-3.5 h-3.5" />
            <span>{t('settings.widgets.done')}</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {SETTINGS_CATEGORIES.map((category) => {
          const items = widgets.filter((w) => w.category === category.id);
          if (items.length === 0) return null;
          return (
            <div key={category.id} className="p-3 rounded-xl bg-sunken border border-line space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-zinc-400">
                {t(category.labelKey)}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {items.map((w) => {
                  const visible = !hiddenIds.has(w.id);
                  return (
                    <button
                      key={w.id}
                      type="button"
                      aria-pressed={visible}
                      onClick={() => onToggleHidden(w.id, visible)}
                      data-testid={`widget-toggle-${w.id}`}
                      title={visible ? t('settings.widgets.hide') : t('settings.widgets.show')}
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer ${
                        visible
                          ? 'bg-indigo-500/15 border border-indigo-500/40 text-indigo-200 hover:bg-indigo-500/25'
                          : 'bg-surface border border-dashed border-line text-zinc-400 hover:text-zinc-200 hover:border-zinc-500'
                      }`}
                    >
                      {visible ? (
                        <Check className="w-3.5 h-3.5 text-indigo-400 flex-shrink-0" />
                      ) : (
                        <Plus className="w-3.5 h-3.5 text-zinc-400 flex-shrink-0" />
                      )}
                      <span>{t(w.titleKey)}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};

export interface SettingsWidgetFrameProps {
  meta: SettingsWidgetMeta;
  customizing: boolean;
  sizeOverride?: SettingsWidgetSize;
  isFirst: boolean;
  isLast: boolean;
  draggingId: string | null;
  dragOverId: string | null;
  onMoveStep: (id: string, direction: -1 | 1) => void;
  onChangeSize: (id: string, nextSize: SettingsWidgetSize) => void;
  onHide: (id: string) => void;
  onDragStartWidget: (id: string) => void;
  onDragOverWidget: (id: string) => void;
  onDropWidget: (sourceId: string, targetId: string) => void;
  onDragEndWidget: () => void;
  children: React.ReactNode;
}

export const SettingsWidgetFrame: React.FC<SettingsWidgetFrameProps> = ({
  meta,
  customizing,
  sizeOverride,
  isFirst,
  isLast,
  draggingId,
  dragOverId,
  onMoveStep,
  onChangeSize,
  onHide,
  onDragStartWidget,
  onDragOverWidget,
  onDropWidget,
  onDragEndWidget,
  children,
}) => {
  const t = useT();
  const span = resolveWidgetSpan(meta, sizeOverride);
  const spanClass = SPAN_CLASSES[span];

  if (!customizing) {
    return (
      <div className={spanClass} data-testid={`settings-widget-${meta.id}`} data-widget-id={meta.id}>
        {children}
      </div>
    );
  }

  const isDragging = draggingId === meta.id;
  const isDropTarget = dragOverId === meta.id && draggingId !== null && draggingId !== meta.id;
  const nextSize = nextWidgetSize(meta, sizeOverride);
  const nextSizeLabel = nextSize === 'half' ? t('settings.widgets.makeHalf') : t('settings.widgets.makeFull');

  const handleDragStart = (e: React.DragEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement | null;
    if (target?.closest('input, textarea, select, option')) {
      e.preventDefault();
      return;
    }
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData('text/plain', meta.id);
    onDragStartWidget(meta.id);
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    onDragOverWidget(meta.id);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const sourceId = e.dataTransfer.getData('text/plain') || draggingId;
    if (sourceId) {
      onDropWidget(sourceId, meta.id);
    }
  };

  return (
    <div
      draggable
      onDragStart={handleDragStart}
      onDragOver={handleDragOver}
      onDrop={handleDrop}
      onDragEnd={onDragEndWidget}
      data-testid={`settings-widget-${meta.id}`}
      data-widget-id={meta.id}
      className={`${spanClass} rounded-xl transition-all ${
        isDragging
          ? 'opacity-50 ring-2 ring-indigo-500'
          : isDropTarget
            ? 'ring-2 ring-indigo-400 shadow-lg'
            : 'ring-1 ring-indigo-500/30'
      }`}
    >
      <div
        data-testid={`widget-toolbar-${meta.id}`}
        className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 mb-1.5 rounded-lg bg-raised border border-indigo-500/30 text-xs"
      >
        <div className="flex items-center gap-2 min-w-0">
          <span
            className="text-zinc-400 cursor-grab active:cursor-grabbing flex-shrink-0"
            title={t('settings.widgets.dragHandle')}
          >
            <GripVertical className="w-4 h-4" />
          </span>
          <span className="font-semibold text-zinc-100 truncate">{t(meta.titleKey)}</span>
          <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-sunken border border-line text-zinc-400">
            {t(CATEGORY_LABEL_MAP[meta.category])}
          </span>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={isFirst}
            onClick={() => onMoveStep(meta.id, -1)}
            data-testid={`widget-move-up-${meta.id}`}
            title={t('settings.widgets.moveUp')}
            aria-label={t('settings.widgets.moveUp')}
            className="p-1.5 rounded-lg bg-sunken hover:bg-zinc-800 border border-line text-zinc-300 hover:text-zinc-100 disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-colors"
          >
            <ArrowUp className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={isLast}
            onClick={() => onMoveStep(meta.id, 1)}
            data-testid={`widget-move-down-${meta.id}`}
            title={t('settings.widgets.moveDown')}
            aria-label={t('settings.widgets.moveDown')}
            className="p-1.5 rounded-lg bg-sunken hover:bg-zinc-800 border border-line text-zinc-300 hover:text-zinc-100 disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-colors"
          >
            <ArrowDown className="w-3.5 h-3.5" />
          </button>
          {meta.resizable && (
            <button
              type="button"
              onClick={() => onChangeSize(meta.id, nextSize)}
              data-testid={`widget-width-${meta.id}`}
              title={nextSizeLabel}
              aria-label={nextSizeLabel}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-sunken hover:bg-zinc-800 border border-line text-[11px] font-medium text-zinc-300 hover:text-zinc-100 cursor-pointer transition-colors"
            >
              {nextSize === 'half' ? (
                <Columns2 className="w-3.5 h-3.5 text-indigo-400" />
              ) : (
                <Maximize2 className="w-3.5 h-3.5 text-indigo-400" />
              )}
              <span className="hidden sm:inline">{nextSizeLabel}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => onHide(meta.id)}
            data-testid={`widget-hide-${meta.id}`}
            title={t('settings.widgets.hide')}
            aria-label={t('settings.widgets.hide')}
            className="p-1.5 rounded-lg bg-sunken hover:bg-rose-500/15 border border-line hover:border-rose-500/40 text-zinc-300 hover:text-rose-300 cursor-pointer transition-colors"
          >
            <EyeOff className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {children}
    </div>
  );
};

export interface HiddenWidgetsTrayProps {
  hiddenWidgets: readonly SettingsWidgetMeta[];
  onRestore: (id: string) => void;
}

export const HiddenWidgetsTray: React.FC<HiddenWidgetsTrayProps> = ({ hiddenWidgets, onRestore }) => {
  const t = useT();
  if (hiddenWidgets.length === 0) return null;
  return (
    <div
      data-testid="settings-hidden-widgets-tray"
      className="bg-surface border border-dashed border-line rounded-xl px-4 py-3 flex flex-wrap items-center gap-2"
    >
      <span className="text-[11px] font-medium text-zinc-400">{t('settings.widgets.hiddenTrayLabel')}</span>
      {hiddenWidgets.map((w) => (
        <button
          key={w.id}
          type="button"
          onClick={() => onRestore(w.id)}
          data-testid={`widget-quick-add-${w.id}`}
          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-sunken hover:bg-indigo-500/15 border border-line hover:border-indigo-500/40 text-xs font-medium text-zinc-300 hover:text-indigo-200 cursor-pointer transition-colors"
        >
          <Plus className="w-3 h-3 text-indigo-400" />
          <span>{t(w.titleKey)}</span>
        </button>
      ))}
    </div>
  );
};
