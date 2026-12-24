import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import {
  AUTH_TOKEN_STORAGE_KEY,
  changeUserPassword,
  deleteUserAvatar,
  fetchCurrentUser,
  loginUser,
  loginWithGoogle,
  logoutUser,
  registerUser,
  setAuthTokenHeader,
  updateUserProfile,
  uploadUserAvatar,
} from '../api/client';
import type {
  AuthResponse,
  GoogleAuthRequest,
  LoginRequest,
  PasswordChangeRequest,
  PasswordChangeResponse,
  RegisterRequest,
  UserProfile,
  UserUpdateRequest,
} from '../types/api';

/**
 * Development JWT storage strategy:
 * Stores the Bearer JWT in `window.localStorage` under `AUTH_TOKEN_STORAGE_KEY`
 * so page reloads restore the authenticated session via `GET /api/v1/auth/me`.
 *
 * Security trade-off: `localStorage` is readable by any JavaScript running in
 * the origin (not immune to XSS). Production deployments should consider short
 * access-token lifetimes paired with `HttpOnly`, `Secure`, `SameSite` cookies.
 */
interface AuthContextValue {
  user: UserProfile | null;
  token: string | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  login: (payload: LoginRequest) => Promise<AuthResponse>;
  loginWithGoogleCredential: (payload: GoogleAuthRequest) => Promise<AuthResponse>;
  register: (payload: RegisterRequest) => Promise<AuthResponse>;
  logout: () => Promise<void>;
  refreshUser: () => Promise<UserProfile | null>;
  updateProfile: (payload: UserUpdateRequest) => Promise<UserProfile>;
  uploadAvatar: (file: File) => Promise<UserProfile>;
  removeAvatar: () => Promise<UserProfile>;
  changePassword: (payload: PasswordChangeRequest) => Promise<PasswordChangeResponse>;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

function readStoredToken(): string | null {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage.getItem(AUTH_TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

function writeStoredToken(token: string | null): void {
  if (typeof window === 'undefined') return;
  try {
    if (token) {
      window.localStorage.setItem(AUTH_TOKEN_STORAGE_KEY, token);
    } else {
      window.localStorage.removeItem(AUTH_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage write failures cleanly.
  }
}

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [token, setToken] = useState<string | null>(() => readStoredToken());
  const [user, setUser] = useState<UserProfile | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(() => Boolean(readStoredToken()));

  const applySession = useCallback((nextToken: string | null, nextUser: UserProfile | null) => {
    writeStoredToken(nextToken);
    setAuthTokenHeader(nextToken);
    setToken(nextToken);
    setUser(nextUser);
  }, []);

  useEffect(() => {
    const initialToken = readStoredToken();
    if (!initialToken) {
      setAuthTokenHeader(null);
      setIsLoading(false);
      return;
    }

    let active = true;
    setAuthTokenHeader(initialToken);
    fetchCurrentUser()
      .then((profile) => {
        if (active) {
          setUser(profile);
        }
      })
      .catch(() => {
        if (active) {
          applySession(null, null);
        }
      })
      .finally(() => {
        if (active) {
          setIsLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, [applySession]);

  const login = useCallback(
    async (payload: LoginRequest): Promise<AuthResponse> => {
      const response = await loginUser(payload);
      applySession(response.access_token, response.user);
      return response;
    },
    [applySession],
  );

  const loginWithGoogleCredential = useCallback(
    async (payload: GoogleAuthRequest): Promise<AuthResponse> => {
      const response = await loginWithGoogle(payload);
      applySession(response.access_token, response.user);
      return response;
    },
    [applySession],
  );

  const register = useCallback(
    async (payload: RegisterRequest): Promise<AuthResponse> => {
      const response = await registerUser(payload);
      applySession(response.access_token, response.user);
      return response;
    },
    [applySession],
  );

  const logout = useCallback(async (): Promise<void> => {
    try {
      if (token) {
        await logoutUser();
      }
    } catch {
      // Always clear local session state even if network/token already expired.
    } finally {
      applySession(null, null);
    }
  }, [token, applySession]);

  const refreshUser = useCallback(async (): Promise<UserProfile | null> => {
    if (!token) return null;
    try {
      const profile = await fetchCurrentUser();
      setUser(profile);
      return profile;
    } catch {
      applySession(null, null);
      return null;
    }
  }, [token, applySession]);

  const updateProfile = useCallback(async (payload: UserUpdateRequest): Promise<UserProfile> => {
    const updated = await updateUserProfile(payload);
    setUser(updated);
    return updated;
  }, []);

  const uploadAvatar = useCallback(async (file: File): Promise<UserProfile> => {
    const updated = await uploadUserAvatar(file);
    setUser(updated);
    return updated;
  }, []);

  const removeAvatar = useCallback(async (): Promise<UserProfile> => {
    const updated = await deleteUserAvatar();
    setUser(updated);
    return updated;
  }, []);

  const changePassword = useCallback(
    async (payload: PasswordChangeRequest): Promise<PasswordChangeResponse> => {
      const response = await changeUserPassword(payload);
      applySession(response.access_token, response.user);
      return response;
    },
    [applySession],
  );

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        isAuthenticated: Boolean(user && token),
        isLoading,
        login,
        loginWithGoogleCredential,
        register,
        logout,
        refreshUser,
        updateProfile,
        uploadAvatar,
        removeAvatar,
        changePassword,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

// eslint-disable-next-line react-refresh/only-export-components
export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used within an AuthProvider.');
  }
  return ctx;
}
