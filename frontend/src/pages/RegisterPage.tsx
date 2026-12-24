import React, { useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { CheckCircle2, Circle, Eye, EyeOff, UserPlus } from 'lucide-react';
import { AuthSplitLayout } from '../components/AuthSplitLayout';
import { ErrorMessage } from '../components/ErrorMessage';
import { GoogleAuthButton } from '../components/GoogleAuthButton';
import { useAuth } from '../context/AuthContext';
import type { UserProfile } from '../types/api';

interface PasswordRule {
  label: string;
  passed: boolean;
}

export const RegisterPage: React.FC = () => {
  const { register } = useAuth();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);

  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<{ message: string; code?: string | null } | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [createdUser, setCreatedUser] = useState<UserProfile | null>(null);

  const passwordRules = useMemo<PasswordRule[]>(
    () => [
      { label: 'At least 8 characters', passed: password.length >= 8 },
      { label: 'Contains an uppercase letter', passed: /[A-Z]/.test(password) },
      { label: 'Contains a lowercase letter', passed: /[a-z]/.test(password) },
      { label: 'Contains a digit (0-9)', passed: /\d/.test(password) },
    ],
    [password],
  );

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setValidationError(null);
    setApiError(null);

    const cleanedName = fullName.trim().replace(/\s+/g, ' ');
    const trimmedEmail = email.trim();

    if (cleanedName.length < 2) {
      setValidationError('Full name must contain at least 2 characters.');
      return;
    }
    if (!trimmedEmail || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmedEmail)) {
      setValidationError('Please enter a valid email address.');
      return;
    }
    if (passwordRules.some((rule) => !rule.passed)) {
      setValidationError('Password does not meet all strength requirements.');
      return;
    }
    if (password !== confirmPassword) {
      setValidationError('Passwords do not match.');
      return;
    }

    setSubmitting(true);
    try {
      const response = await register({
        full_name: cleanedName,
        email: trimmedEmail,
        password,
      });
      setCreatedUser(response.user);
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setApiError({
        message: errObj.message ?? 'Registration failed. Please check your details.',
        code: errObj.code ?? null,
      });
    } finally {
      setSubmitting(false);
    }
  };

  if (createdUser) {
    return (
      <AuthSplitLayout badgeLabel="Account Ready">
        <div className="mx-auto w-full max-w-md space-y-5 rounded-2xl border border-emerald-500/35 bg-emerald-950/15 p-6 text-center">
          <span className="mx-auto inline-flex h-12 w-12 items-center justify-center rounded-full bg-emerald-500/15 text-emerald-300">
            <CheckCircle2 className="h-6 w-6" aria-hidden="true" />
          </span>
          <h1 className="text-2xl font-bold text-white">Account Created</h1>
          <p className="text-sm text-slate-300">
            Welcome, <span className="font-semibold text-white">{createdUser.full_name}</span>. Your
            account (<span className="font-mono text-xs">{createdUser.email}</span>) is active and
            signed in.
          </p>
          <div className="flex flex-col gap-2.5 sm:flex-row sm:justify-center">
            <Link
              to="/dashboard"
              className="rounded-xl bg-gradient-to-r from-violet-600 to-sky-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:from-violet-500 hover:to-sky-500"
            >
              Open Detection Workspace
            </Link>
            <Link
              to="/history"
              className="rounded-xl border border-slate-700 bg-slate-900/70 px-4 py-2.5 text-sm font-semibold text-slate-200 transition hover:bg-slate-800"
            >
              View History
            </Link>
          </div>
        </div>
      </AuthSplitLayout>
    );
  }

  return (
    <AuthSplitLayout badgeLabel="New Account">
      <div className="mx-auto w-full max-w-md space-y-5">
        <div className="space-y-2">
          <div className="inline-flex items-center gap-2 rounded-full border border-violet-500/30 bg-violet-500/10 px-3 py-1 text-xs font-medium text-violet-300">
            <UserPlus className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Private History &amp; Profiles</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Create Your Account
          </h1>
          <p className="text-sm text-slate-400">
            Register to save predictions to your private PostgreSQL history.
          </p>
        </div>

        <form onSubmit={handleSubmit} noValidate className="space-y-3.5">
          <div>
            <label htmlFor="register-name" className="mb-1.5 block text-xs font-medium text-slate-300">
              Full Name
            </label>
            <input
              id="register-name"
              type="text"
              autoComplete="name"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Alex Rivera"
              className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 transition-colors focus:border-violet-400 focus:outline-none focus:ring-1 focus:ring-violet-400/40"
            />
          </div>

          <div>
            <label htmlFor="register-email" className="mb-1.5 block text-xs font-medium text-slate-300">
              Email Address
            </label>
            <input
              id="register-email"
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="alex.rivera@example.com"
              className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 transition-colors focus:border-violet-400 focus:outline-none focus:ring-1 focus:ring-violet-400/40"
            />
          </div>

          <div>
            <label
              htmlFor="register-password"
              className="mb-1.5 block text-xs font-medium text-slate-300"
            >
              Password
            </label>
            <div className="relative">
              <input
                id="register-password"
                type={showPassword ? 'text' : 'password'}
                autoComplete="new-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="At least 8 characters"
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 pr-11 text-sm text-slate-100 placeholder-slate-500 transition-colors focus:border-violet-400 focus:outline-none focus:ring-1 focus:ring-violet-400/40"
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

            <ul
              aria-label="Password strength requirements"
              className="mt-2.5 grid grid-cols-1 gap-1 sm:grid-cols-2"
            >
              {passwordRules.map((rule) => (
                <li
                  key={rule.label}
                  className={`flex items-center gap-1.5 text-xs ${
                    rule.passed ? 'text-emerald-300' : 'text-slate-400'
                  }`}
                >
                  {rule.passed ? (
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  ) : (
                    <Circle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  )}
                  <span>{rule.label}</span>
                </li>
              ))}
            </ul>
          </div>

          <div>
            <label
              htmlFor="register-confirm-password"
              className="mb-1.5 block text-xs font-medium text-slate-300"
            >
              Confirm Password
            </label>
            <input
              id="register-confirm-password"
              type={showPassword ? 'text' : 'password'}
              autoComplete="new-password"
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              placeholder="Re-enter your password"
              className="w-full rounded-xl border border-slate-700/80 bg-slate-950/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 transition-colors focus:border-violet-400 focus:outline-none focus:ring-1 focus:ring-violet-400/40"
            />
          </div>

          {validationError ? (
            <ErrorMessage title="Validation Error" message={validationError} />
          ) : null}

          {apiError ? (
            <ErrorMessage title="Registration Error" message={apiError.message} code={apiError.code} />
          ) : null}

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 via-indigo-600 to-sky-600 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition-all hover:from-violet-500 hover:via-indigo-500 hover:to-sky-500 disabled:opacity-50"
          >
            <UserPlus className="h-4 w-4" aria-hidden="true" />
            {submitting ? 'Creating Account...' : 'Create Account'}
          </button>
        </form>

        <div className="relative flex items-center py-1">
          <div className="flex-grow border-t border-slate-800" />
          <span className="mx-3 text-[11px] uppercase tracking-wider text-slate-500">or</span>
          <div className="flex-grow border-t border-slate-800" />
        </div>

        <GoogleAuthButton
          mode="register"
          onSuccess={() => navigate('/dashboard', { replace: true })}
          onError={(msg, code) => setApiError({ message: msg, code: code ?? null })}
        />

        <p className="border-t border-slate-800/80 pt-4 text-center text-xs text-slate-400">
          Already have an account?{' '}
          <Link to="/login" className="font-semibold text-sky-300 transition-colors hover:text-sky-200">
            Sign in
          </Link>
        </p>
      </div>
    </AuthSplitLayout>
  );
};
