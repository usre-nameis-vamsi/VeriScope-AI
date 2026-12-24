import React, { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { Eye, EyeOff, LogIn, ShieldCheck } from 'lucide-react';
import { AuthSplitLayout } from '../components/AuthSplitLayout';
import { ErrorMessage } from '../components/ErrorMessage';
import { GoogleAuthButton } from '../components/GoogleAuthButton';
import { useAuth } from '../context/AuthContext';

interface LocationState {
  from?: { pathname?: string };
}

export const LoginPage: React.FC = () => {
  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const state = location.state as LocationState | null;
  const redirectTarget = state?.from?.pathname || '/dashboard';

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<{ message: string; code?: string | null } | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setValidationError(null);
    setApiError(null);

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !trimmedEmail.includes('@')) {
      setValidationError('Please enter a valid email address.');
      return;
    }
    if (!password) {
      setValidationError('Please enter your password.');
      return;
    }

    setSubmitting(true);
    try {
      await login({ email: trimmedEmail, password });
      navigate(redirectTarget, { replace: true });
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setApiError({
        message: errObj.message ?? 'Login failed. Please check your credentials.',
        code: errObj.code ?? null,
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <AuthSplitLayout badgeLabel="Secure Access">
      <div className="mx-auto w-full max-w-md space-y-6">
        <div className="space-y-2">
          <div className="inline-flex items-center gap-2 rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 text-xs font-medium text-sky-300">
            <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Authenticated Workspace</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Sign In to VeriScope AI
          </h1>
          <p className="text-sm text-slate-400">
            Access your personal analysis history, saved explanations, and account profile.
          </p>
        </div>

        <form onSubmit={handleSubmit} noValidate className="space-y-4">
          <div>
            <label htmlFor="login-email" className="mb-1.5 block text-xs font-medium text-slate-300">
              Email Address
            </label>
            <input
              id="login-email"
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="alex.rivera@example.com"
              className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 transition-colors focus:border-sky-400 focus:outline-none focus:ring-1 focus:ring-sky-400/40"
            />
          </div>

          <div>
            <label
              htmlFor="login-password"
              className="mb-1.5 block text-xs font-medium text-slate-300"
            >
              Password
            </label>
            <div className="relative">
              <input
                id="login-password"
                type={showPassword ? 'text' : 'password'}
                autoComplete="current-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter your password"
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 pr-11 text-sm text-slate-100 placeholder-slate-500 transition-colors focus:border-sky-400 focus:outline-none focus:ring-1 focus:ring-sky-400/40"
              />
              <button
                type="button"
                onClick={() => setShowPassword((prev) => !prev)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                className="absolute inset-y-0 right-0 flex items-center px-3 text-slate-400 transition-colors hover:text-slate-200"
              >
                {showPassword ? (
                  <EyeOff className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <Eye className="h-4 w-4" aria-hidden="true" />
                )}
              </button>
            </div>
          </div>

          {validationError ? (
            <ErrorMessage title="Validation Error" message={validationError} />
          ) : null}

          {apiError ? (
            <ErrorMessage title="Authentication Failed" message={apiError.message} code={apiError.code} />
          ) : null}

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 via-indigo-600 to-sky-600 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition-all hover:from-violet-500 hover:via-indigo-500 hover:to-sky-500 disabled:opacity-50"
          >
            <LogIn className="h-4 w-4" aria-hidden="true" />
            {submitting ? 'Signing In...' : 'Sign In'}
          </button>
        </form>

        <div className="relative flex items-center py-1">
          <div className="flex-grow border-t border-slate-800" />
          <span className="mx-3 text-[11px] uppercase tracking-wider text-slate-500">or</span>
          <div className="flex-grow border-t border-slate-800" />
        </div>

        <GoogleAuthButton
          mode="login"
          onSuccess={() => navigate(redirectTarget, { replace: true })}
          onError={(msg, code) => setApiError({ message: msg, code: code ?? null })}
        />

        <p className="border-t border-slate-800/80 pt-4 text-center text-xs text-slate-400">
          Need a VeriScope AI account?{' '}
          <Link to="/register" className="font-semibold text-sky-300 transition-colors hover:text-sky-200">
            Create an account
          </Link>
        </p>
      </div>
    </AuthSplitLayout>
  );
};
