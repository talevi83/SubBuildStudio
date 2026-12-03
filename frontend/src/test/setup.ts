import { afterEach, beforeEach } from 'vitest';
import { cleanup, configure } from '@testing-library/react';
import { useUiStore } from '../store/useUiStore';

// How long waitFor / findBy* keep retrying: longer on CI (see test.env in vite.config.ts)
configure({ asyncUtilTimeout: Number(import.meta.env.VITE_TEST_ASYNC_TIMEOUT) || 1000 });

// The welcome tour would cover every screen under test; its own tests open it on purpose
beforeEach(() => {
  useUiStore.setState({ onboardingDone: true, tourOpen: false });
});

afterEach(() => {
  cleanup();
});
