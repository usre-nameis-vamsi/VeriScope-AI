import { afterEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_API_BASE_URL, getApiBaseUrl } from '../api/client';

describe('getApiBaseUrl production reverse-proxy configuration', () => {
  afterEach(() => {
    vi.unstubAllEnvs();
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
});
