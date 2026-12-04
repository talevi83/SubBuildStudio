import type { HardwareInfo } from '../types';

/**
 * The Whisper model that fits this computer: accurate enough, but not so big that a 2-hour video
 * takes all night. VRAM figures are what each model needs in FP16 with batched decoding.
 */
export function recommendWhisperModel(hw: HardwareInfo | null | undefined, available: string[], fallback: string): string {
  const pick = (...wanted: string[]) => wanted.find((m) => available.includes(m)) ?? fallback;
  if (!hw) return fallback;
  const vram = hw.vram_total_mb ?? 0;
  if (hw.cuda_available) {
    if (vram >= 6000) return pick('large-v3-turbo', 'large-v3', 'medium');
    if (vram >= 4000) return pick('medium', 'small');
    return pick('small', 'base');
  }
  return hw.cpu_count >= 8 ? pick('small', 'base') : pick('base', 'tiny');
}
