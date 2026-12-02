import { create } from 'zustand';

/** The "Report a problem" dialog: opened from Settings, or from an error with that error filled in. */
interface ReportState {
  open: boolean;
  /** An error message to start the report from */
  prefill: string | null;
  openReport: (prefill?: string | null) => void;
  closeReport: () => void;
}

export const useReportStore = create<ReportState>((set) => ({
  open: false,
  prefill: null,
  openReport: (prefill = null) => set({ open: true, prefill }),
  closeReport: () => set({ open: false, prefill: null }),
}));
