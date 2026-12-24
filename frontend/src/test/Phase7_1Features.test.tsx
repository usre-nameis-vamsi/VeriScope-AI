import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import * as apiClient from '../api/client';
import { ResearchBaselineNotice } from '../components/ResearchBaselineNotice';
import { AuthProvider } from '../context/AuthContext';
import { HelpPage } from '../pages/HelpPage';
import { LoginPage } from '../pages/LoginPage';
import { ProfilePage } from '../pages/ProfilePage';
import { RegisterPage } from '../pages/RegisterPage';
import type { UserProfile } from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    fetchCurrentUser: vi.fn(),
    updateUserProfile: vi.fn(),
    changeUserPassword: vi.fn(),
    fetchGoogleOAuthConfig: vi.fn(),
    loginWithGoogle: vi.fn(),
    logoutUser: vi.fn(),
  };
});

const SAMPLE_USER: UserProfile = {
  id: 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa',
  full_name: 'Alex Rivera',
  display_name: 'AlexR',
  email: 'alex@example.com',
  avatar_url: 'https://lh3.googleusercontent.com/a/sample',
  phone_number: '+1 555 010 2020',
  auth_provider: 'local',
  email_verified: true,
  has_password: true,
  is_active: true,
  created_at: '2026-06-01T10:00:00Z',
  updated_at: '2026-06-01T10:00:00Z',
};

describe('Phase 7.1 Profile, Change Password, Help, Google OAuth & Baseline Notice', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
  });

  it('edits extended profile fields and changes password with session token rotation', async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(apiClient.AUTH_TOKEN_STORAGE_KEY, 'initial.jwt.token');
    vi.mocked(apiClient.fetchCurrentUser).mockResolvedValue(SAMPLE_USER);
    vi.mocked(apiClient.updateUserProfile).mockResolvedValue({
      ...SAMPLE_USER,
      display_name: 'AlexNew',
      phone_number: '+1 555 999 0000',
    });
    vi.mocked(apiClient.changeUserPassword).mockResolvedValue({
      password_updated: true,
      sessions_revoked: true,
      message: 'Password updated successfully. All previous sessions have been revoked.',
      access_token: 'rotated.jwt.token',
      token_type: 'bearer',
      expires_in: 3600,
      user: SAMPLE_USER,
    });

    render(
      <MemoryRouter initialEntries={['/profile']}>
        <AuthProvider>
          <Routes>
            <Route path="/profile" element={<ProfilePage />} />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByText('Your Profile')).toBeInTheDocument();
    const displayField = screen.getByLabelText(/Display Name/i);
    await user.clear(displayField);
    await user.type(displayField, 'AlexNew');
    const phoneField = screen.getByLabelText(/Phone Number/i);
    await user.clear(phoneField);
    await user.type(phoneField, '+1 555 999 0000');
    await user.click(screen.getByRole('button', { name: /Save Changes/i }));

    await waitFor(() => {
      expect(apiClient.updateUserProfile).toHaveBeenCalledWith(
        expect.objectContaining({
          display_name: 'AlexNew',
          phone_number: '+1 555 999 0000',
        }),
      );
    });

    // Change password validation & submission
    await user.type(screen.getByLabelText('Current Password'), 'OldPassword123');
    await user.type(screen.getByLabelText('New Password'), 'NewPassword789');
    await user.type(screen.getByLabelText('Confirm New Password'), 'NewPassword789');
    await user.click(screen.getByRole('button', { name: /Update Password/i }));

    expect(
      await screen.findByText(
        'Password updated successfully. All previous sessions have been revoked.',
      ),
    ).toBeInTheDocument();
    expect(window.localStorage.getItem(apiClient.AUTH_TOKEN_STORAGE_KEY)).toBe('rotated.jwt.token');
  });

  it('renders Google OAuth setup guidance when unconfigured on Login and Register without fake sign-in', async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.fetchGoogleOAuthConfig).mockResolvedValue({
      enabled: false,
      client_id: null,
      redirect_uri: null,
      code_flow_enabled: false,
      message: 'Google OAuth is not configured yet.',
    });

    const { unmount } = render(
      <MemoryRouter initialEntries={['/login']}>
        <AuthProvider>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    );

    const googleLoginBtn = await screen.findByRole('button', { name: /Continue with Google/i });
    expect(screen.getByText('Setup Required')).toBeInTheDocument();
    await user.click(googleLoginBtn);
    expect(await screen.findByText('Google OAuth Credentials Not Configured')).toBeInTheDocument();
    expect(window.localStorage.getItem(apiClient.AUTH_TOKEN_STORAGE_KEY)).toBeNull();
    unmount();

    render(
      <MemoryRouter initialEntries={['/register']}>
        <AuthProvider>
          <Routes>
            <Route path="/register" element={<RegisterPage />} />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByRole('button', { name: /Sign up with Google/i })).toBeInTheDocument();
  });

  it('retrieves backend Google client_id dynamically and signs in when Google Identity returns a credential', async () => {
    const initMock = vi.fn();
    const renderButtonMock = vi.fn();
    let capturedCallback: ((resp: { credential?: string }) => void) | undefined;
    initMock.mockImplementation((opts: { client_id: string; callback: (r: { credential?: string }) => void }) => {
      capturedCallback = opts.callback;
    });

    (window as Window).google = {
      accounts: {
        id: {
          initialize: initMock,
          renderButton: renderButtonMock,
          prompt: vi.fn(),
        },
      },
    };

    vi.mocked(apiClient.fetchGoogleOAuthConfig).mockResolvedValue({
      enabled: true,
      client_id: 'sample-dynamic-client-id.apps.googleusercontent.com',
      redirect_uri: null,
      code_flow_enabled: false,
      message: 'Google Sign-In is configured and available.',
    });
    vi.mocked(apiClient.loginWithGoogle).mockResolvedValue({
      access_token: 'google.jwt.session',
      token_type: 'bearer',
      expires_in: 3600,
      user: { ...SAMPLE_USER, auth_provider: 'google' },
    });

    render(
      <MemoryRouter initialEntries={['/login']}>
        <AuthProvider>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/dashboard" element={<div>Workspace Dashboard</div>} />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(initMock).toHaveBeenCalledWith(
        expect.objectContaining({
          client_id: 'sample-dynamic-client-id.apps.googleusercontent.com',
        }),
      );
    });
    expect(renderButtonMock).toHaveBeenCalledTimes(1);

    capturedCallback?.({ credential: 'mock.google.id.token' });
    expect(await screen.findByText('Workspace Dashboard')).toBeInTheDocument();
    expect(apiClient.loginWithGoogle).toHaveBeenCalledWith({ credential: 'mock.google.id.token' });
    expect(window.localStorage.getItem(apiClient.AUTH_TOKEN_STORAGE_KEY)).toBe('google.jwt.session');

    delete (window as Window).google;
  });

  it('renders Help & Support workspace, FAQ accordion, and Research Baseline expandable notice', async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <AuthProvider>
          <ResearchBaselineNotice productionValidated={false} />
          <HelpPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(screen.getByText('Research Baseline (Not Production-Validated)')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'About Research Baseline notice' }));
    expect(screen.getByLabelText('Research Baseline explanation')).toBeInTheDocument();

    expect(screen.getByText(/VeriScope AI Guide & Documentation/i)).toBeInTheDocument();
    expect(
      screen.getByText(/External support email ticketing is not configured/i),
    ).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Sign in to your account/i })).toBeInTheDocument();
  });
});
