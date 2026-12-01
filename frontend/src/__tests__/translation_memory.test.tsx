// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, fireEvent, waitFor, cleanup, act } from '@testing-library/react';
import { TranslationMemorySection } from '../components/settings/TranslationMemorySection';
import { ConfirmDialog } from '../components/common/ConfirmDialog';
import { api } from '../services/api';
import { useUiStore } from '../store/useUiStore';
import type { TranslationMemoryStats } from '../types';

const stats = (over: Partial<TranslationMemoryStats> = {}): TranslationMemoryStats => ({
  enabled: true,
  total: 42,
  pairs: [
    { source_lang: 'en', target_lang: 'hebrew', count: 40 },
    { source_lang: 'en', target_lang: 'arabic', count: 2 },
  ],
  ...over,
});

describe('translation memory settings', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    useUiStore.setState({ language: 'en' });
  });

  it('shows what is remembered per language pair', async () => {
    vi.spyOn(api, 'translationMemoryStats').mockResolvedValue(stats());
    const view = render(<TranslationMemorySection />);
    const list = await view.findByTestId('memory-pairs');
    expect(list.textContent).toContain('English → Hebrew');
    expect(list.textContent).toContain('40 lines');
    expect(view.getByTestId('memory-clear-all').textContent).toContain('42');
  });

  it('explains how to fill an empty memory', async () => {
    vi.spyOn(api, 'translationMemoryStats').mockResolvedValue(stats({ total: 0, pairs: [] }));
    const view = render(<TranslationMemorySection />);
    expect((await view.findByTestId('memory-empty')).textContent).toContain('Save to memory');
  });

  it('switches the memory off', async () => {
    vi.spyOn(api, 'translationMemoryStats').mockResolvedValue(stats());
    const spy = vi.spyOn(api, 'setTranslationMemoryEnabled').mockResolvedValue(stats({ enabled: false }));
    const view = render(<TranslationMemorySection />);
    await view.findByTestId('memory-pairs');
    fireEvent.click(view.getByTestId('memory-enabled'));
    await waitFor(() => expect(spy).toHaveBeenCalledWith(false));
    expect((view.getByTestId('memory-enabled') as HTMLInputElement).checked).toBe(false);
  });

  it('asks before clearing everything', async () => {
    vi.spyOn(api, 'translationMemoryStats').mockResolvedValue(stats());
    const clearSpy = vi.spyOn(api, 'clearTranslationMemory').mockResolvedValue(stats({ total: 0, pairs: [] }));
    const view = render(
      <>
        <TranslationMemorySection />
        <ConfirmDialog />
      </>
    );
    await view.findByTestId('memory-pairs');
    await act(async () => {
      fireEvent.click(view.getByTestId('memory-clear-all'));
    });
    expect(clearSpy).not.toHaveBeenCalled();
    const confirm = await view.findByText('Clear', { selector: 'button' });
    await act(async () => {
      fireEvent.click(confirm);
    });
    await waitFor(() => expect(clearSpy).toHaveBeenCalledWith(undefined));
    expect(await view.findByTestId('memory-empty')).toBeTruthy();
  });
});
