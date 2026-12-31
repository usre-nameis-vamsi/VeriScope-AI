import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  analyzeFactCheck,
  DEFAULT_API_BASE_URL,
  DEFAULT_REQUEST_TIMEOUT_MS,
  FACT_CHECK_TIMEOUT_MS,
  fetchHealth,
  getApiBaseUrl,
  httpClient,
} from '../api/client';

describe('getApiBaseUrl production reverse-proxy configuration', () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it('falls back to DEFAULT_API_BASE_URL when unset or empty', () => {
    vi.stubEnv('VITE_API_BASE_URL', '');
    expect(getApiBaseUrl()).toBe(DEFAULT_API_BASE_URL);
  });

  it('returns empty string for same-origin reverse proxy markers', () => {
    vi.stubEnv('VITE_API_BASE_URL', '/');
    expect(getApiBaseUrl()).toBe('');

    vi.stubEnv('VITE_API_BASE_URL', 'same-origin');
    expect(getApiBaseUrl()).toBe('');
  });

  it('strips trailing slashes on explicit backend URLs', () => {
    vi.stubEnv('VITE_API_BASE_URL', 'https://api.veriscope.example///');
    expect(getApiBaseUrl()).toBe('https://api.veriscope.example');
  });

  it('uses an extended 60s timeout only for fact-check analysis while keeping 15s default', async () => {
    expect(DEFAULT_REQUEST_TIMEOUT_MS).toBe(15000);
    expect(FACT_CHECK_TIMEOUT_MS).toBe(60000);
    expect(httpClient.defaults.timeout).toBe(DEFAULT_REQUEST_TIMEOUT_MS);

    const postSpy = vi.spyOn(httpClient, 'post').mockResolvedValue({
      data: {
        overall_verdict: 'INSUFFICIENT_EVIDENCE',
        claims: [],
      },
    });
    const getSpy = vi.spyOn(httpClient, 'get').mockResolvedValue({
      data: {
        status: 'healthy',
        model_loaded: true,
      },
    });

    await analyzeFactCheck({ text: 'Sample claim text for timeout check.' });
    expect(postSpy).toHaveBeenCalledWith(
      '/api/v1/fact-check/analyze',
      { text: 'Sample claim text for timeout check.' },
      { timeout: FACT_CHECK_TIMEOUT_MS },
    );

    await fetchHealth();
    expect(getSpy).toHaveBeenCalledWith('/api/v1/health');

    const controller = new AbortController();
    await analyzeFactCheck({ text: 'Sample claim with signal.' }, { signal: controller.signal });
    expect(postSpy).toHaveBeenLastCalledWith(
      '/api/v1/fact-check/analyze',
      { text: 'Sample claim with signal.' },
      { timeout: FACT_CHECK_TIMEOUT_MS, signal: controller.signal },
    );
  });
});
