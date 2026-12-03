// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, fireEvent, waitFor, cleanup, act } from '@testing-library/react';
import { ReportProblemDialog } from '../components/common/ReportProblemDialog';
import { ErrorToast } from '../App';
import { useReportStore } from '../store/useReportStore';
import { useJobStore } from '../store/useJobStore';
import { useUiStore } from '../store/useUiStore';
import { api } from '../services/api';
import { ISSUES_URL, MAX_URL_LENGTH, issueUrl, reportBody } from '../utils/issueReport';

const DETAILS = '- Version: 2.4.0 (windows installer)\n- GPU: RTX 4070\n\n<details><summary>Recent server log</summary>\n\n```\nERROR boom\n```\n</details>';

describe('report a problem', () => {
  beforeEach(() => {
    cleanup();
    vi.restoreAllMocks();
    useUiStore.setState({ language: 'en' });
    useReportStore.setState({ open: false, prefill: null });
    useJobStore.setState({ error: null, notice: null });
  });

  it('builds an issue link with the description and the technical details', () => {
    const { url, logOmitted } = issueUrl({ title: 'Stops at 80%', whatHappened: 'It stops.', steps: '1. Translate', details: DETAILS });
    expect(logOmitted).toBe(false);
    expect(url.startsWith(`${ISSUES_URL}?`)).toBe(true);
    const params = new URL(url).searchParams;
    expect(params.get('title')).toBe('Stops at 80%');
    expect(params.get('body')).toContain('### Steps to reproduce\n1. Translate');
    expect(params.get('body')).toContain('ERROR boom');
  });

  it('leaves a long log for the clipboard and keeps the link short enough', () => {
    const longLog = DETAILS.replace('ERROR boom', 'x'.repeat(9000));
    const { url, logOmitted } = issueUrl({ title: 't', whatHappened: 'w', steps: '', details: longLog });
    expect(logOmitted).toBe(true);
    expect(url.length).toBeLessThanOrEqual(MAX_URL_LENGTH + 200);
    expect(new URL(url).searchParams.get('body')).toContain('RTX 4070'); // the facts stay in the link
    expect(reportBody({ title: 't', whatHappened: '', steps: '', details: null })).toContain('_(not described)_');
  });

  it('opens a GitHub issue from the dialog, with a preview of what is sent', async () => {
    vi.spyOn(api, 'getDiagnostics').mockResolvedValue({ text: DETAILS });
    const openSpy = vi.spyOn(window, 'open').mockReturnValue(null);
    useReportStore.getState().openReport();
    const view = render(<ReportProblemDialog />);
    fireEvent.change(view.getByTestId('report-title'), { target: { value: 'Crash on export' } });
    fireEvent.change(view.getByTestId('report-what'), { target: { value: 'Export to SRT crashes.' } });
    fireEvent.click(view.getByTestId('report-show-details'));
    expect((await view.findByTestId('report-details')).textContent).toContain('RTX 4070');

    await act(async () => {
      fireEvent.click(view.getByTestId('report-open-github'));
    });
    const url = new URL(openSpy.mock.calls[0][0] as string);
    expect(url.searchParams.get('title')).toBe('Crash on export');
    expect(url.searchParams.get('body')).toContain('RTX 4070');
  });

  it('leaves the technical details out when asked', async () => {
    vi.spyOn(api, 'getDiagnostics').mockResolvedValue({ text: DETAILS });
    const openSpy = vi.spyOn(window, 'open').mockReturnValue(null);
    useReportStore.getState().openReport();
    const view = render(<ReportProblemDialog />);
    await waitFor(() => expect(api.getDiagnostics).toHaveBeenCalled());
    fireEvent.change(view.getByTestId('report-what'), { target: { value: 'Something odd.' } });
    fireEvent.click(view.getByTestId('report-include-details'));
    await act(async () => {
      fireEvent.click(view.getByTestId('report-open-github'));
    });
    expect(new URL(openSpy.mock.calls[0][0] as string).searchParams.get('body')).not.toContain('RTX 4070');
  });

  it('starts a report from an error message', async () => {
    vi.spyOn(api, 'getDiagnostics').mockResolvedValue({ text: DETAILS });
    useJobStore.setState({ error: 'Failed to start translation' });
    const view = render(
      <>
        <ErrorToast />
        <ReportProblemDialog />
      </>
    );
    fireEvent.click(await view.findByTestId('error-report'));
    expect((await view.findByTestId('report-title') as HTMLInputElement).value).toBe('Failed to start translation');
    expect((view.getByTestId('report-what') as HTMLTextAreaElement).value).toContain('> Failed to start translation');
  });
});
