// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, fireEvent, waitFor, cleanup, act } from '@testing-library/react';
import { WatchFoldersSection } from '../components/settings/WatchFoldersSection';
import { ConfirmDialog } from '../components/common/ConfirmDialog';
import { folderConfigFrom } from '../utils/watchFolders';
import { api } from '../services/api';
import { useJobStore } from '../store/useJobStore';
import { useUiStore } from '../store/useUiStore';
import type { WatchFolder } from '../types';

const folder = (over: Partial<WatchFolder> = {}): WatchFolder => ({
  id: 'watch_1',
  path: 'D:\\Exports',
  enabled: true,
  exists: true,
  config: { whisper_model: 'large-v3', enable_translation: true, target_language: 'Hebrew', extra_target_languages: ['Arabic'], auto_save_srt: true },
  created_at: '2026-12-01T20:00:00Z',
  recent: [{ file_name: 'Ep1.mp4', job_id: 'job_ep1', at: '2026-12-01T21:00:00Z' }],
  ...over,
});

describe('watch folders', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    useUiStore.setState({ language: 'en', view: 'settings' });
    useJobStore.getState().updatePipelineConfig({
      enable_translation: true, target_language: 'Hebrew', extra_target_languages: [], gemini_api_key_override: 'secret',
    });
  });

  it('keeps the Setup settings for the folder, never the API key', () => {
    const config = folderConfigFrom(useJobStore.getState().pipelineConfig, true);
    expect(config.gemini_api_key_override).toBeUndefined();
    expect(config.auto_save_srt).toBe(true);
    expect(config.target_language).toBe('Hebrew');
  });

  it('lists folders with their settings and opens a project made from one', async () => {
    vi.spyOn(api, 'listWatchFolders').mockResolvedValue([folder()]);
    const select = vi.spyOn(useJobStore.getState(), 'selectJob').mockResolvedValue();
    const view = render(<WatchFoldersSection />);
    const list = await view.findByTestId('watch-list');
    expect(list.textContent).toContain('D:\\Exports');
    expect(list.textContent).toContain('Hebrew + Arabic');
    fireEvent.click(view.getByText('Ep1.mp4'));
    expect(select).toHaveBeenCalledWith('job_ep1');
    expect(useUiStore.getState().view).toBe('studio');
  });

  it('adds a folder with the current settings', async () => {
    vi.spyOn(api, 'listWatchFolders').mockResolvedValue([]);
    const add = vi.spyOn(api, 'addWatchFolder').mockResolvedValue([folder()]);
    const view = render(<WatchFoldersSection />);
    fireEvent.change(view.getByTestId('watch-path'), { target: { value: ' D:\\Exports ' } });
    fireEvent.click(view.getByTestId('watch-existing'));
    await act(async () => {
      fireEvent.click(view.getByTestId('watch-add'));
    });
    expect(add).toHaveBeenCalledTimes(1);
    const [path, config, existing] = add.mock.calls[0];
    expect(path).toBe('D:\\Exports');
    expect(existing).toBe(true);
    expect(config).toMatchObject({ target_language: 'Hebrew', auto_save_srt: true });
    expect(config).not.toHaveProperty('gemini_api_key_override');
    expect(await view.findByTestId('watch-list')).toBeTruthy();
    expect((view.getByTestId('watch-path') as HTMLInputElement).value).toBe('');
  });

  it('shows why a folder could not be added', async () => {
    vi.spyOn(api, 'listWatchFolders').mockResolvedValue([]);
    vi.spyOn(api, 'addWatchFolder').mockRejectedValue(new Error('Folder not found: X:\\Nope'));
    const view = render(<WatchFoldersSection />);
    fireEvent.change(view.getByTestId('watch-path'), { target: { value: 'X:\\Nope' } });
    await act(async () => {
      fireEvent.click(view.getByTestId('watch-add'));
    });
    expect((await view.findByTestId('watch-error')).textContent).toContain('Folder not found');
  });

  it('pauses and removes a folder (after asking)', async () => {
    vi.spyOn(api, 'listWatchFolders').mockResolvedValue([folder()]);
    const update = vi.spyOn(api, 'updateWatchFolder').mockResolvedValue([folder({ enabled: false })]);
    const remove = vi.spyOn(api, 'removeWatchFolder').mockResolvedValue([]);
    const view = render(
      <>
        <WatchFoldersSection />
        <ConfirmDialog />
      </>
    );
    await view.findByTestId('watch-list');
    await act(async () => {
      fireEvent.click(view.getByTestId('watch-enabled-watch_1'));
    });
    expect(update).toHaveBeenCalledWith('watch_1', { enabled: false });
    await act(async () => {
      fireEvent.click(view.getByTestId('watch-remove-watch_1'));
    });
    fireEvent.click(await view.findByText('Stop watching', { selector: 'button' }));
    await waitFor(() => expect(remove).toHaveBeenCalledWith('watch_1'));
  });
});
