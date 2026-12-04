// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, fireEvent } from '@testing-library/react';
import { SettingsScreen } from '../components/settings/SettingsScreen';
import {
  SETTINGS_WIDGETS,
  isLayoutCustomized,
  moveWidgetInOrder,
  nextWidgetSize,
  resolveWidgetOrder,
  resolveWidgetSpan,
  sanitizeSettingsLayout,
  stepWidgetInVisibleList,
} from '../components/settings/settingsWidgets';
import { api } from '../services/api';
import { useJobStore } from '../store/useJobStore';
import { useSettingsStore } from '../store/useSettingsStore';
import { useUiStore } from '../store/useUiStore';
import type { AppSettings, CatalogModel, ProviderKeyRecord, ProviderSummary } from '../types';

const sampleCatalog: CatalogModel[] = [
  {
    id: 'gemini-3.8-flash',
    provider: 'google',
    label: 'Gemini 3.8 Flash',
    family: '3',
    preview: false,
    available: true,
    key_ids: ['env_google'],
    is_local: false,
    thinking: ['default', 'low', 'medium', 'high'],
    default_level: 'medium',
    input_per_m: 0.75,
    output_per_m: 3.75,
    episode_cost_usd: 0.145,
    movie_cost_usd: 0.34,
    episode_vision_cost_usd: 0.32,
    movie_vision_cost_usd: 0.32,
    supports_media_resolution: true,
    tasks: ['translation', 'glossary', 'vision'],
    recommended_for: ['translation', 'glossary', 'vision'],
    warnings_by_task: {},
    supports_flex: true,
    flex_price_factor: 0.5,
  },
];

const sampleProviders: Partial<Record<'google', ProviderSummary>> = {
  google: {
    provider: 'google',
    configured: true,
    key_count: 1,
    default_key_id: 'env_google',
    masked_default_key: 'AIza••••••••1234',
  },
};

const sampleKeys: ProviderKeyRecord[] = [
  {
    id: 'env_google',
    provider: 'google',
    label: 'Default Google',
    masked_key: 'AIza••••••••1234',
    has_key: true,
    is_default: true,
    source: 'env',
    discovered_count: 1,
  },
];

const initialSettings: AppSettings = {
  translation: { provider: 'google', model: 'gemini-3.8-flash', thinking: 'low', flex: false },
  glossary: { provider: 'google', model: 'gemini-3.8-flash', thinking: 'low', flex: false },
  vision: { provider: 'google', model: 'gemini-3.8-flash', thinking: 'minimal', flex: false },
  vision_media_resolution: 'medium',
  onscreen_frame_max_width: 640,
  cost_saver_mode: false,
  onscreen_position: 'top_center',
  convert_to_metric: false,
  remove_sdh_speakers: false,
};

function mockSettingsApis() {
  vi.spyOn(api, 'getOllamaStatus').mockResolvedValue({
    installed: false,
    running: false,
    models: [],
    selected_model: null,
    recommended_model: 'qwen2.5:7b',
    download_url: 'https://ollama.com/download',
    installing: false,
    step: null,
    error: null,
  });
  vi.spyOn(api, 'estimateCost').mockResolvedValue({
    duration_seconds: 2700,
    segments: 630,
    stages: {},
    total_cost_usd: 0.06,
  });
  vi.spyOn(api, 'translationMemoryStats').mockResolvedValue({
    enabled: true,
    total: 0,
    pairs: [],
  });
  vi.spyOn(api, 'listWatchFolders').mockResolvedValue([]);
  vi.spyOn(api, 'listBackups').mockResolvedValue({
    backups: [],
    keep: 7,
    pending_restore: null,
  });
  vi.spyOn(api, 'storageReport').mockResolvedValue({
    categories: [],
    database_bytes: 0,
  });
}

function getGridWidgetIds(container: HTMLElement): string[] {
  const grid = container.querySelector('[data-testid="settings-widgets-grid"]');
  if (!grid) return [];
  return Array.from(grid.children)
    .map((el) => el.getAttribute('data-widget-id') || '')
    .filter(Boolean);
}

describe('settingsWidgets helpers', () => {
  const defaultIds = SETTINGS_WIDGETS.map((w) => w.id);

  it('sanitizes invalid layout payloads and deduplicates arrays', () => {
    expect(sanitizeSettingsLayout(null)).toEqual({ order: [], hidden: [], sizes: {} });
    expect(
      sanitizeSettingsLayout({
        order: ['storage', 'storage', '', 123, 'apiKeys'],
        hidden: ['editor', 'editor', null],
        sizes: { storage: 'half', editor: 'full', bad: 'giant', empty: 'default' },
      }),
    ).toEqual({
      order: ['storage', 'apiKeys'],
      hidden: ['editor'],
      sizes: { storage: 'half', editor: 'full' },
    });
  });

  it('resolves order by keeping saved items and appending new widgets', () => {
    expect(resolveWidgetOrder(['a', 'b', 'c', 'd'], ['c', 'unknown', 'a', 'c'])).toEqual(['c', 'a', 'b', 'd']);
  });

  it('moves widgets while preserving unknown edition-specific IDs', () => {
    const moved = moveWidgetInOrder(['a', 'b', 'c'], ['serviceKeys', 'c', 'a', 'b'], 'b', 'c');
    expect(moved).toEqual(['b', 'c', 'a', 'serviceKeys']);
  });

  it('steps within visible list so hidden or filtered-out widgets are skipped cleanly', () => {
    const next = stepWidgetInVisibleList(['a', 'b', 'c', 'd'], ['a', 'b', 'c', 'd'], ['a', 'd'], 'a', 1);
    expect(next).toEqual(['b', 'c', 'd', 'a']);
  });

  it('computes widget span, next size toggle, and customized detection', () => {
    const resizable = SETTINGS_WIDGETS.find((w) => w.id === 'apiKeys')!;
    const fixed = SETTINGS_WIDGETS.find((w) => w.id === 'aiModels')!;
    const medium = SETTINGS_WIDGETS.find((w) => w.id === 'costSaver')!;

    expect(resolveWidgetSpan(resizable)).toBe(12);
    expect(resolveWidgetSpan(resizable, 'half')).toBe(6);
    expect(nextWidgetSize(resizable)).toBe('half');
    expect(nextWidgetSize(resizable, 'half')).toBe('full');

    expect(resolveWidgetSpan(medium)).toBe(5);
    expect(nextWidgetSize(medium)).toBe('full');
    expect(nextWidgetSize(medium, 'full')).toBe('half');

    expect(resolveWidgetSpan(fixed, 'half')).toBe(12);
    expect(nextWidgetSize(fixed, 'half')).toBe('default');

    expect(isLayoutCustomized({ order: [], hidden: [], sizes: {} }, defaultIds)).toBe(false);
    expect(isLayoutCustomized({ order: ['serviceKeys'], hidden: ['serviceKeys'], sizes: { serviceKeys: 'half' } }, defaultIds)).toBe(false);
    expect(isLayoutCustomized({ order: [], hidden: ['backups'], sizes: {} }, defaultIds)).toBe(true);
  });
});

describe('SettingsScreen dynamic widgets', () => {
  beforeEach(() => {
    localStorage.clear();
    useUiStore.getState().resetSettingsLayout();
    vi.restoreAllMocks();
    mockSettingsApis();
    useJobStore.setState({
      systemInfo: {
        is_gemini_configured: true,
        is_ai_configured: true,
        masked_api_key: 'AIza••••••••1234',
        gemini_model: 'gemini-3.8-flash',
        gemini_models: ['gemini-3.8-flash'],
        providers: sampleProviders,
        whisper_default_model: 'medium',
        whisper_models: ['tiny', 'base', 'small', 'medium'],
        max_cps_warning: 20,
        hardware: {
          cuda_available: false,
          device_count: 0,
          cpu_count: 8,
          recommended_device: 'cpu',
          recommended_compute_type: 'int8',
        },
      },
      fetchSystemInfo: vi.fn().mockResolvedValue(undefined),
    });
    useSettingsStore.setState({
      settings: initialSettings,
      catalog: sampleCatalog,
      providers: sampleProviders,
      keys: sampleKeys,
      loaded: true,
      refreshing: false,
      error: null,
      pricingChecked: '2026-10',
      pricingSource: 'https://ai.google.dev/gemini-api/docs/pricing',
    });
  });

  afterEach(() => {
    useUiStore.getState().resetSettingsLayout();
    localStorage.clear();
    vi.restoreAllMocks();
  });

  it('renders all 11 widgets in default order without edit toolbars initially', () => {
    const view = render(<SettingsScreen />);
    expect(getGridWidgetIds(view.container)).toEqual(SETTINGS_WIDGETS.map((w) => w.id));
    expect(view.queryByTestId('settings-widget-manager')).toBeNull();
    expect(view.queryByTestId('widget-toolbar-apiKeys')).toBeNull();
    expect(view.queryByTestId('settings-hidden-widgets-tray')).toBeNull();
  });

  it('opens customize mode grouped by categories, hides a widget, persists, and restores from tray', () => {
    const view = render(<SettingsScreen />);

    fireEvent.click(view.getByTestId('settings-customize-toggle'));
    expect(view.getByTestId('settings-widget-manager')).toBeTruthy();
    expect(view.getByTestId('widget-toolbar-backups')).toBeTruthy();

    // Hide Backups from its widget toolbar
    fireEvent.click(view.getByTestId('widget-hide-backups'));
    expect(view.queryByTestId('settings-widget-backups')).toBeNull();
    expect(view.getByTestId('widget-toggle-backups').getAttribute('aria-pressed')).toBe('false');

    const persisted = JSON.parse(localStorage.getItem('subbuild.ui') || '{}');
    expect(persisted.settingsLayout.hidden).toContain('backups');

    // Exit customize mode -> hidden count pill and hidden widgets tray appear
    fireEvent.click(view.getByTestId('settings-widgets-done'));
    expect(view.queryByTestId('settings-widget-manager')).toBeNull();
    expect(view.getByTestId('settings-hidden-count-btn')).toBeTruthy();
    expect(view.getByTestId('settings-hidden-widgets-tray')).toBeTruthy();

    // Re-add from quick-add tray
    fireEvent.click(view.getByTestId('widget-quick-add-backups'));
    expect(view.getByTestId('settings-widget-backups')).toBeTruthy();
    expect(view.queryByTestId('settings-hidden-widgets-tray')).toBeNull();
  });

  it('reorders widgets via arrow buttons and HTML5 drag-and-drop and persists to localStorage', () => {
    const view = render(<SettingsScreen />);
    fireEvent.click(view.getByTestId('settings-customize-toggle'));

    // Move aiModels up above apiKeys with arrow button
    fireEvent.click(view.getByTestId('widget-move-up-aiModels'));
    const afterArrow = getGridWidgetIds(view.container);
    expect(afterArrow.slice(0, 3)).toEqual(['aiModels', 'apiKeys', 'costSaver']);

    // Drag storage onto aiModels (first slot)
    const storeMap: Record<string, string> = {};
    const dataTransfer = {
      effectAllowed: 'move',
      dropEffect: 'move',
      setData: (type: string, val: string) => {
        storeMap[type] = val;
      },
      getData: (type: string) => storeMap[type] || '',
    };
    const storageFrame = view.getByTestId('settings-widget-storage');
    const firstFrame = view.getByTestId('settings-widget-aiModels');

    fireEvent.dragStart(storageFrame, { dataTransfer });
    fireEvent.dragOver(firstFrame, { dataTransfer });
    fireEvent.drop(firstFrame, { dataTransfer });
    fireEvent.dragEnd(storageFrame, { dataTransfer });

    const afterDrop = getGridWidgetIds(view.container);
    expect(afterDrop[0]).toBe('storage');
    expect(afterDrop[1]).toBe('aiModels');

    const persisted = JSON.parse(localStorage.getItem('subbuild.ui') || '{}');
    expect(persisted.settingsLayout.order[0]).toBe('storage');
    expect(persisted.settingsLayout.order[1]).toBe('aiModels');
  });

  it('toggles width on resizable widgets only and resets layout cleanly', () => {
    const view = render(<SettingsScreen />);
    fireEvent.click(view.getByTestId('settings-customize-toggle'));

    expect(view.queryByTestId('widget-width-aiModels')).toBeNull();
    expect(view.getByTestId('settings-widget-apiKeys').className).toContain('lg:col-span-12');

    fireEvent.click(view.getByTestId('widget-width-apiKeys'));
    expect(view.getByTestId('settings-widget-apiKeys').className).toContain('lg:col-span-6');

    fireEvent.click(view.getByTestId('settings-widgets-reset'));
    expect(view.getByTestId('settings-widget-apiKeys').className).toContain('lg:col-span-12');
    expect(getGridWidgetIds(view.container)).toEqual(SETTINGS_WIDGETS.map((w) => w.id));
  });

  it('respects custom order and hidden state across category tabs and shows empty recovery state', () => {
    const view = render(<SettingsScreen />);
    fireEvent.click(view.getByTestId('settings-customize-toggle'));

    // Move translationMemory above aiModels, then hide both in the 'models' category
    fireEvent.click(view.getByTestId('widget-move-up-translationMemory'));
    fireEvent.click(view.getByTestId('widget-move-up-translationMemory'));
    fireEvent.click(view.getByTestId('widget-move-up-translationMemory'));

    fireEvent.click(view.getByTestId('settings-tab-models'));
    expect(getGridWidgetIds(view.container)).toEqual(['translationMemory', 'aiModels']);

    // Hide both widgets in 'models' tab -> empty state appears
    fireEvent.click(view.getByTestId('widget-toggle-translationMemory'));
    fireEvent.click(view.getByTestId('widget-toggle-aiModels'));
    expect(view.getByTestId('settings-widgets-empty')).toBeTruthy();

    // Recover via empty-state Show All button
    fireEvent.click(view.getByTestId('settings-empty-show-all'));
    expect(getGridWidgetIds(view.container)).toEqual(['translationMemory', 'aiModels']);
  });
});
