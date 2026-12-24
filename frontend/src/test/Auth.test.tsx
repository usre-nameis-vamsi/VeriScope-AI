import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { ProtectedRoute } from '../components/ProtectedRoute';
import { AuthProvider } from '../context/AuthContext';
import { LoginPage } from '../pages/LoginPage';
import { ProfilePage } from '../pages/ProfilePage';
import { RegisterPage } from '../pages/RegisterPage';
import { Navbar } from '../components/Navbar';
import * as apiClient from '../api/client';
import type { AuthResponse, UserProfile } from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    loginUser: vi.fn(),
    registerUser: vi.fn(),
    fetchCurrentUser: vi.fn(),
    updateUserProfile: vi.fn(),
    logoutUser: vi.fn(),
  };
});

const SAMPLE_USER: UserProfile = {
  id: 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa',
  full_name: 'Alex Rivera',
  email: 'alex.rivera@example.com',
  is_active: true,
  created_at: '2026-06-01T10:00:00Z',
  updated_at: '2026-06-01T10:00:00Z',
};

const SAMPLE_AUTH: AuthResponse = {
  access_token: 'jwt.test.token',
  token_type: 'bearer',
  expires_in: 3600,
  user: SAMPLE_USER,
};

describe('Phase 5 Authentication Frontend', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
  });

  it('validates login inputs, toggles password visibility, and surfaces API errors', async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.loginUser).mockRejectedValue({
      message: 'Invalid email or password.',
      code: 'HTTP_401',
    });

    render(
      <MemoryRouter initialEntries={['/login']}>
        <AuthProvider>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    );

    await user.click(screen.getByRole('button', { name: /Sign In/i }));
    expect(await screen.findByText('Please enter a valid email address.')).toBeInTheDocument();

    const passwordInput = screen.getByLabelText('Password') as HTMLInputElement;
    expect(passwordInput.type).toBe('password');
    await user.click(screen.getByRole('button', { name: 'Show password' }));
    expect(passwordInput.type).toBe('text');

    await user.type(screen.getByLabelText('Email Address'), 'alex.rivera@example.com');
    await user.type(passwordInput, 'WrongPass123');
    await user.click(screen.getByRole('button', { name: /Sign In/i }));

    expect(await screen.findByText('Invalid email or password.')).toBeInTheDocument();
  });

  it('validates registration password confirmation and completes registration', async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.registerUser).mockResolvedValue(SAMPLE_AUTH);

    render(
      <MemoryRouter initialEntries={['/register']}>
        <AuthProvider>
          <Routes>
            <Route path="/register" element={<RegisterPage />} />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    );

    await user.type(screen.getByLabelText('Full Name'), 'Alex Rivera');
    await user.type(screen.getByLabelText('Email Address'), 'alex.rivera@example.com');
    await user.type(screen.getByLabelText('Password'), 'StrongPass123');
    await user.type(screen.getByLabelText('Confirm Password'), 'Mismatch123');
    await user.click(screen.getByRole('button', { name: /Create Account/i }));

    expect(await screen.findByText('Passwords do not match.')).toBeInTheDocument();

    await user.clear(screen.getByLabelText('Confirm Password'));
    await user.type(screen.getByLabelText('Confirm Password'), 'StrongPass123');
    await user.click(screen.getByRole('button', { name: /Create Account/i }));

    expect(await screen.findByText('Account Created')).toBeInTheDocument();
    expect(window.localStorage.getItem(apiClient.AUTH_TOKEN_STORAGE_KEY)).toBe('jwt.test.token');
  });

  it('redirects unauthenticated users from protected routes to /login', async () => {
    render(
      <MemoryRouter initialEntries={['/profile']}>
        <AuthProvider>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route
              path="/profile"
              element={
                <ProtectedRoute>
                  <ProfilePage />
                </ProtectedRoute>
              }
            />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByText('Sign In to VeriScope AI')).toBeInTheDocument();
  });

  it('restores auth session from localStorage, renders Profile, updates name, and logs out', async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(apiClient.AUTH_TOKEN_STORAGE_KEY, 'stored.jwt.token');
    vi.mocked(apiClient.fetchCurrentUser).mockResolvedValue(SAMPLE_USER);
    vi.mocked(apiClient.updateUserProfile).mockResolvedValue({
      ...SAMPLE_USER,
      full_name: 'Alex M. Rivera',
    });
    vi.mocked(apiClient.logoutUser).mockResolvedValue({
      logged_out: true,
      message: 'Logged out.',
    });

    render(
      <MemoryRouter initialEntries={['/profile']}>
        <AuthProvider>
          <Navbar
            health={null}
            healthError={false}
            mobileOpen={false}
            onToggleMobile={() => {}}
          />
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route
              path="/profile"
              element={
                <ProtectedRoute>
                  <ProfilePage />
                </ProtectedRoute>
              }
            />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByText('Your Profile')).toBeInTheDocument();
    expect(screen.getByText('Active Account')).toBeInTheDocument();
    expect(screen.getByDisplayValue('alex.rivera@example.com')).toBeDisabled();

    const nameField = screen.getByLabelText('Full Name');
    await user.clear(nameField);
    await user.type(nameField, 'Alex M. Rivera');
    await user.click(screen.getByRole('button', { name: /Save Changes/i }));

    expect(await screen.findByText('Profile details updated successfully.')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Logout/i }));
    await waitFor(() => {
      expect(window.localStorage.getItem(apiClient.AUTH_TOKEN_STORAGE_KEY)).toBeNull();
    });
    expect(await screen.findByText('Sign In to VeriScope AI')).toBeInTheDocument();
  });
});
