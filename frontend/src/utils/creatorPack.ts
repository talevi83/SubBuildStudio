import type { CreatorPack } from '../types';

/** The text YouTube takes in its description box: description, chapters, hashtags. */
export function descriptionWithChapters(pack: CreatorPack): string {
  const parts = [pack.description];
  if (pack.chapters.length) parts.push(pack.chapters.map((c) => `${c.time} ${c.title}`).join('\n'));
  if (pack.hashtags.length) parts.push(pack.hashtags.join(' '));
  return parts.filter(Boolean).join('\n\n').trim();
}
