/** Builds the GitHub "new issue" link for a problem report. */
export const ISSUES_URL = 'https://github.com/talevi83/SubBuildStudio/issues/new';
/** Browsers and GitHub refuse very long links; above this the log is left for the clipboard */
export const MAX_URL_LENGTH = 7500;

export interface ReportParts {
  title: string;
  whatHappened: string;
  steps: string;
  details: string | null;
}

export function reportBody(parts: ReportParts, detailsNote?: string): string {
  const sections = [
    '### What happened',
    parts.whatHappened.trim() || '_(not described)_',
  ];
  if (parts.steps.trim()) sections.push('', '### Steps to reproduce', parts.steps.trim());
  if (parts.details) sections.push('', '### Technical details', parts.details.trim());
  if (detailsNote) sections.push('', detailsNote);
  sections.push('', '_Sent from SubBuild Studio\'s "Report a problem"._');
  return sections.join('\n');
}

/** The issue link, and whether the technical log had to be left out of it (to paste instead). */
export function issueUrl(parts: ReportParts): { url: string; logOmitted: boolean } {
  const build = (body: string) =>
    `${ISSUES_URL}?${new URLSearchParams({ title: parts.title.trim() || 'Problem report', labels: 'bug', body })}`;
  const full = build(reportBody(parts));
  if (full.length <= MAX_URL_LENGTH) return { url: full, logOmitted: false };
  // Keep the facts, leave the log for the clipboard
  const facts = parts.details ? parts.details.split('<details>')[0].trim() : null;
  const shorter = build(
    reportBody({ ...parts, details: facts }, '_The recent server log was too long for the link: it is on the clipboard - please paste it here._')
  );
  if (shorter.length <= MAX_URL_LENGTH) return { url: shorter, logOmitted: true };
  const trimmed = { ...parts, whatHappened: parts.whatHappened.slice(0, 1500), steps: parts.steps.slice(0, 1000), details: facts };
  return { url: build(reportBody(trimmed, '_Part of the report is on the clipboard - please paste it here._')), logOmitted: true };
}
