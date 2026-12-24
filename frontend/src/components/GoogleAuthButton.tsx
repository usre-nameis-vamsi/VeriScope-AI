import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, ExternalLink, Loader2 } from 'lucide-react';
import { fetchGoogleOAuthConfig } from '../api/client';
import { useAuth } from '../context/AuthContext';
import type { GoogleConfigResponse } from '../types/api';

declare global {
  interface Window {
    google?: {
      accounts?: {
        id?: {
          initialize: (options: {
            client_id: string;
            callback: (response: { credential?: string }) => void;
            cancel_on_tap_outside?: boolean;
          }) => void;
          renderButton: (
            parent: HTMLElement,
            options: {
              theme?: 'outline' | 'filled_blue' | 'filled_black';
              size?: 'large' | 'medium' | 'small';
              text?: 'signin_with' | 'signup_with' | 'continue_with' | 'signup';
              width?: number;
            },
          ) => void;
          prompt: (
            listener?: (notification: {
              isNotDisplayed?: () => boolean;
              isSkippedMoment?: () => boolean;
              isDismissedMoment?: () => boolean;
            }) => void,
          ) => void;
        };
      };
    };
  }
}

interface GoogleAuthButtonProps {
  mode: 'login' | 'register';
  onSuccess: () => void;
  onError: (message: string, code?: string | null) => void;
}

const GSI_SCRIPT_SRC = 'https://accounts.google.com/gsi/client';

function loadGoogleIdentityScript(): Promise<void> {
  if (typeof window === 'undefined') {
    return Promise.reject(new Error('Browser window is unavailable.'));
  }
  if (window.google?.accounts?.id) {
    return Promise.resolve();
  }

  return new Promise((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>(
      `script[src="${GSI_SCRIPT_SRC}"]`,
    );
    if (existing) {
      existing.addEventListener('load', () => resolve(), { once: true });
      existing.addEventListener(
        'error',
        () => reject(new Error('Failed to load Google Identity script.')),
        { once: true },
      );
      return;
    }

    const script = document.createElement('script');
    script.src = GSI_SCRIPT_SRC;
    script.async = true;
    script.defer = true;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error('Failed to load Google Identity script.'));
    document.head.appendChild(script);
  });
}

export const GoogleAuthButton: React.FC<GoogleAuthButtonProps> = ({
  mode,
  onSuccess,
  onError,
}) => {
  const { loginWithGoogleCredential } = useAuth();
  const [config, setConfig] = useState<GoogleConfigResponse | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);
  const [working, setWorking] = useState(false);
  const [gsiRendered, setGsiRendered] = useState(false);
  const [setupNoticeVisible, setSetupNoticeVisible] = useState(false);
  const gsiContainerRef = useRef<HTMLDivElement | null>(null);

  const label = mode === 'login' ? 'Continue with Google' : 'Sign up with Google';

  useEffect(() => {
    let active = true;
    fetchGoogleOAuthConfig()
      .then((res) => {
        if (active) {
          setConfig(res);
        }
      })
      .catch(() => {
        if (active) {
          setConfig({
            enabled: false,
            client_id: null,
            redirect_uri: null,
            code_flow_enabled: false,
            message: 'Unable to check Google OAuth configuration from backend.',
          });
        }
      })
      .finally(() => {
        if (active) {
          setLoadingConfig(false);
        }
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!config?.enabled || !config.client_id) return;
    let active = true;

    loadGoogleIdentityScript()
      .then(() => {
        if (!active || !window.google?.accounts?.id || !config.client_id) return;
        window.google.accounts.id.initialize({
          client_id: config.client_id,
          callback: async (response) => {
            if (!response.credential) {
              onError('Google sign-in did not return an identity credential.', 'GOOGLE_CANCELLED');
              return;
            }
            setWorking(true);
            try {
              await loginWithGoogleCredential({ credential: response.credential });
              onSuccess();
            } catch (err: unknown) {
              const errObj = err as { message?: string; code?: string };
              onError(
                errObj.message ?? 'Google authentication verification failed.',
                errObj.code ?? null,
              );
            } finally {
              setWorking(false);
            }
          },
        });
        if (gsiContainerRef.current) {
          gsiContainerRef.current.innerHTML = '';
          window.google.accounts.id.renderButton(gsiContainerRef.current, {
            theme: 'filled_black',
            size: 'large',
            text: mode === 'login' ? 'continue_with' : 'signup_with',
          });
          setGsiRendered(true);
        }
      })
      .catch(() => {
        if (active) {
          setGsiRendered(false);
        }
      });

    return () => {
      active = false;
    };
  }, [config, loginWithGoogleCredential, mode, onError, onSuccess]);

  const handleFallbackClick = async () => {
    if (!config?.enabled || !config.client_id) {
      setSetupNoticeVisible((prev) => !prev);
      return;
    }

    setWorking(true);
    try {
      await loadGoogleIdentityScript();
      const idApi = window.google?.accounts?.id;
      if (!idApi) {
        throw new Error('Google Identity client unavailable.');
      }
      idApi.prompt((notification) => {
        if (
          notification.isNotDisplayed?.() ||
          notification.isSkippedMoment?.() ||
          notification.isDismissedMoment?.()
        ) {
          setWorking(false);
          onError(
            'Google sign-in prompt was cancelled or blocked by browser settings.',
            'GOOGLE_CANCELLED',
          );
        }
      });
    } catch {
      setWorking(false);
      onError(
        'Could not load Google Identity Services. Check network access or pop-up/tracker blockers.',
        'GOOGLE_SCRIPT_UNAVAILABLE',
      );
    }
  };

  return (
    <div className="space-y-2.5">
      {config?.enabled && config.client_id ? (
        <div className="space-y-2">
          <div
            ref={gsiContainerRef}
            className={gsiRendered && !working ? 'flex justify-center' : 'hidden'}
          />
          {!gsiRendered || working ? (
            <button
              type="button"
              onClick={() => void handleFallbackClick()}
              disabled={working}
              className="inline-flex w-full items-center justify-center gap-2.5 rounded-xl border border-slate-700/80 bg-slate-900/90 px-4 py-2.5 text-sm font-medium text-slate-100 transition hover:border-slate-500 hover:bg-slate-800 disabled:opacity-50"
            >
              {working ? (
                <Loader2 className="h-4 w-4 animate-spin text-sky-400" aria-hidden="true" />
              ) : (
                <svg className="h-4 w-4 shrink-0" viewBox="0 0 24 24" aria-hidden="true">
                  <path
                    fill="#4285F4"
                    d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"
                  />
                  <path
                    fill="#34A853"
                    d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24Z"
                  />
                  <path
                    fill="#FBBC05"
                    d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14Z"
                  />
                  <path
                    fill="#EA4335"
                    d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96Z"
                  />
                </svg>
              )}
              <span>{working ? 'Verifying with Google...' : label}</span>
            </button>
          ) : null}
        </div>
      ) : (
        <button
          type="button"
          onClick={() => void handleFallbackClick()}
          disabled={loadingConfig}
          aria-expanded={setupNoticeVisible}
          className="inline-flex w-full items-center justify-center gap-2.5 rounded-xl border border-slate-700/80 bg-slate-900/80 px-4 py-2.5 text-sm font-medium text-slate-200 transition hover:border-amber-500/40 hover:bg-slate-800 disabled:opacity-50"
        >
          <svg className="h-4 w-4 shrink-0" viewBox="0 0 24 24" aria-hidden="true">
            <path
              fill="#4285F4"
              d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z"
            />
            <path
              fill="#34A853"
              d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24Z"
            />
            <path
              fill="#FBBC05"
              d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14Z"
            />
            <path
              fill="#EA4335"
              d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96Z"
            />
          </svg>
          <span>{label}</span>
          <span className="rounded-md border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.5 text-[10px] font-semibold text-amber-200">
            Setup Required
          </span>
        </button>
      )}

      {setupNoticeVisible && !config?.enabled ? (
        <div
          role="status"
          className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-3 text-xs leading-relaxed text-amber-100"
        >
          <p className="flex items-center gap-1.5 font-semibold text-amber-200">
            <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            Google OAuth Credentials Not Configured
          </p>
          <p className="mt-1 text-slate-300">
            Configure <code className="font-mono text-amber-200">GOOGLE_CLIENT_ID</code> in{' '}
            <code className="font-mono">backend/.env</code> and add your app origin under Authorized
            JavaScript origins in Google Cloud Console.
          </p>
          <a
            href="https://console.cloud.google.com/apis/credentials"
            target="_blank"
            rel="noopener noreferrer"
            className="mt-1.5 inline-flex items-center gap-1 font-medium text-sky-300 hover:underline"
          >
            <span>Google Cloud Console Credentials</span>
            <ExternalLink className="h-3 w-3" aria-hidden="true" />
          </a>
        </div>
      ) : null}
    </div>
  );
};
