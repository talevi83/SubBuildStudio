// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, fireEvent, waitFor, cleanup } from '@testing-library/react';
import { CreatorPackDialog } from '../components/studio/CreatorPackDialog';
import { descriptionWithChapters } from '../utils/creatorPack';
import { api } from '../services/api';
import { useUiStore } from '../store/useUiStore';
import type { CreatorPack } from '../types';

const pack: CreatorPack = {
  language: 'Hebrew',
  titles: ['בונים רובוט', 'רובוט ביום אחד'],
  description: 'בונים רובוט מאפס.',
  hashtags: ['#robots', '#DIY'],
  chapters: [
    { start: 0, time: '0:00', title: 'פתיחה' },
    { start: 120, time: '2:00', title: 'חלקים' },
    { start: 300, time: '5:00', title: 'חיווט' },
  ],
  shorts: [{ start: 100, end: 149, time: '1:40-2:29', title: 'הניצוץ', hook: 'ניצוצות עפים' }],
  from_translation: true,
};

const renderDialog = (props: Partial<React.ComponentProps<typeof CreatorPackDialog>> = {}) => {
  const onSeek = vi.fn();
  const onDownload = vi.fn();
  const view = render(
    <CreatorPackDialog jobId="job_1" hasTranslation targetLanguage="Hebrew" onClose={() => {}}
      onSeek={onSeek} onDownload={onDownload} {...props} />
  );
  return { view, onSeek, onDownload };
};

describe('creator pack', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    useUiStore.setState({ language: 'en' });
  });

  it('puts chapters and hashtags under the description, the way YouTube takes them', () => {
    expect(descriptionWithChapters(pack)).toBe('בונים רובוט מאפס.\n\n0:00 פתיחה\n2:00 חלקים\n5:00 חיווט\n\n#robots #DIY');
  });

  it('writes a pack from the translation with the creator notes, and shows it', async () => {
    vi.spyOn(api, 'getCreatorPack').mockResolvedValue(null);
    const make = vi.spyOn(api, 'makeCreatorPack').mockResolvedValue(pack);
    const { view, onSeek, onDownload } = renderDialog();
    await waitFor(() => expect((view.getByTestId('creator-generate') as HTMLButtonElement).disabled).toBe(false));
    fireEvent.change(view.getByTestId('creator-notes'), { target: { value: 'Channel: Robo Tal' } });
    fireEvent.click(view.getByTestId('creator-generate'));
    await view.findByTestId('creator-result');
    expect(make).toHaveBeenCalledWith('job_1', { use_translated: true, notes: 'Channel: Robo Tal' });
    expect(view.getByTestId('creator-description').textContent).toContain('0:00 פתיחה');

    fireEvent.click(view.getByTestId('creator-short-0'));
    expect(onSeek).toHaveBeenCalledWith(100);
    fireEvent.click(view.getByTestId('creator-download'));
    expect(onDownload).toHaveBeenCalledWith('/api/jobs/job_1/export/creator-pack');
  });

  it('opens with the pack made before and can write it from the original instead', async () => {
    vi.spyOn(api, 'getCreatorPack').mockResolvedValue(pack);
    const make = vi.spyOn(api, 'makeCreatorPack').mockResolvedValue({ ...pack, from_translation: false });
    const { view } = renderDialog();
    expect(await view.findByTestId('creator-result')).toBeTruthy();
    expect(view.getByTestId('creator-generate').textContent).toContain('Write again');
    fireEvent.click(view.getByTestId('creator-use-original'));
    fireEvent.click(view.getByTestId('creator-generate'));
    await waitFor(() => expect(make).toHaveBeenCalledWith('job_1', { use_translated: false, notes: undefined }));
  });

  it('copies the description', async () => {
    vi.spyOn(api, 'getCreatorPack').mockResolvedValue(pack);
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });
    const { view } = renderDialog();
    fireEvent.click(await view.findByTestId('creator-copy-description'));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(descriptionWithChapters(pack)));
  });

  it('shows why writing failed', async () => {
    vi.spyOn(api, 'getCreatorPack').mockResolvedValue(null);
    vi.spyOn(api, 'makeCreatorPack').mockRejectedValue(new Error('No AI provider is configured'));
    const { view } = renderDialog({ hasTranslation: false });
    await waitFor(() => expect((view.getByTestId('creator-generate') as HTMLButtonElement).disabled).toBe(false));
    expect(view.queryByTestId('creator-use-original')).toBeNull(); // nothing to choose without a translation
    fireEvent.click(view.getByTestId('creator-generate'));
    expect((await view.findByTestId('creator-error')).textContent).toBe('No AI provider is configured');
  });
});
