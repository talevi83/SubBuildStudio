import type { GlossaryCharacter } from '../types';

/**
 * A glossary as a spreadsheet: one row per character or term, so a translator (or a series
 * bible kept in Excel / Google Sheets) can fill it in and bring it back.
 *
 * Columns: type, source, translation, gender, notes
 *   type "character": source = the name as spoken, translation = how it is written in the target
 *   type "term":      source = the term, translation = its translation (gender is ignored)
 */
export type GlossaryTerm = { source: string; translation: string; notes?: string };

const HEADER = ['type', 'source', 'translation', 'gender', 'notes'] as const;
const GENDERS = new Set(['male', 'female', 'unknown', 'mixed', 'plural']);

function cell(value: string | undefined | null): string {
  const text = (value ?? '').replace(/\r\n?/g, '\n');
  // Excel runs cells that start with = + - @ as formulas: keep them text
  const safe = /^[=+\-@\t]/.test(text) ? `'${text}` : text;
  return /[",\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
}

export function glossaryToCsv(characters: GlossaryCharacter[], terms: GlossaryTerm[]): string {
  const rows: string[][] = [[...HEADER]];
  for (const c of characters) {
    if (!c.name?.trim()) continue;
    rows.push(['character', c.name, c.target_name ?? '', c.gender || 'unknown', c.notes ?? '']);
  }
  for (const term of terms) {
    if (!term.source?.trim()) continue;
    rows.push(['term', term.source, term.translation ?? '', '', term.notes ?? '']);
  }
  // BOM: Excel opens UTF-8 (Hebrew, Arabic) correctly only with it
  return '﻿' + rows.map((r) => r.map(cell).join(',')).join('\r\n') + '\r\n';
}

/** RFC 4180 rows (quoted fields, "" escapes, newlines inside quotes); `,` or `;` (Excel in some locales). */
export function parseCsv(text: string): string[][] {
  const source = text.replace(/^﻿/, '');
  const firstLine = source.split(/\r?\n/, 1)[0] ?? '';
  const sep = (firstLine.match(/;/g)?.length ?? 0) > (firstLine.match(/,/g)?.length ?? 0) ? ';' : ',';
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let quoted = false;
  for (let i = 0; i < source.length; i++) {
    const ch = source[i];
    if (quoted) {
      if (ch === '"') {
        if (source[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          quoted = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"' && field === '') {
      quoted = true;
    } else if (ch === sep) {
      row.push(field);
      field = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && source[i + 1] === '\n') i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }
  if (field !== '' || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim() !== ''));
}

const unquoteFormula = (value: string) => (/^'[=+\-@\t]/.test(value) ? value.slice(1) : value);

/** Characters and terms from a CSV; null when it has no type / source / translation columns. */
export function glossaryFromCsv(text: string): { characters: GlossaryCharacter[]; terms: GlossaryTerm[] } | null {
  const rows = parseCsv(text);
  if (rows.length === 0) return null;
  const header = rows[0].map((h) => h.trim().toLowerCase());
  const col = (name: string) => header.indexOf(name);
  const [iType, iSource, iTranslation, iGender, iNotes] = HEADER.map(col);
  if (iType < 0 || iSource < 0 || iTranslation < 0) return null;
  const get = (r: string[], i: number) => (i >= 0 ? unquoteFormula((r[i] ?? '').trim()) : '');
  const characters: GlossaryCharacter[] = [];
  const terms: GlossaryTerm[] = [];
  for (const r of rows.slice(1)) {
    const type = get(r, iType).toLowerCase();
    const source = get(r, iSource);
    if (!source) continue;
    const notes = get(r, iNotes);
    if (type === 'character' || type === 'name') {
      const gender = get(r, iGender).toLowerCase();
      characters.push({
        name: source,
        target_name: get(r, iTranslation),
        gender: GENDERS.has(gender) ? gender : 'unknown',
        notes,
      });
    } else if (type === 'term' || type === '') {
      terms.push({ source, translation: get(r, iTranslation), notes });
    }
  }
  return { characters, terms };
}

const sameKey = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

/** Add imported characters; a name already in the list is updated (its linked voice is kept). */
export function mergeCharacters(current: GlossaryCharacter[], incoming: GlossaryCharacter[]): GlossaryCharacter[] {
  const out = [...current];
  for (const item of incoming) {
    const i = out.findIndex((c) => sameKey(c.name, item.name));
    if (i >= 0) out[i] = { ...out[i], ...item, speaker_id: out[i].speaker_id };
    else out.push(item);
  }
  return out;
}

/** Add imported terms; a term already in the list gets the imported translation. */
export function mergeTerms(current: GlossaryTerm[], incoming: GlossaryTerm[]): GlossaryTerm[] {
  const out = [...current];
  for (const item of incoming) {
    const i = out.findIndex((c) => sameKey(c.source, item.source));
    if (i >= 0) out[i] = { ...out[i], ...item };
    else out.push(item);
  }
  return out;
}
