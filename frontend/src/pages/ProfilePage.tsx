import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  Calendar,
  Camera,
  CheckCircle2,
  Circle,
  Eye,
  EyeOff,
  KeyRound,
  LogOut,
  Mail,
  Phone,
  Save,
  ShieldCheck,
  Trash2,
  UserCheck,
} from 'lucide-react';
import { ErrorMessage } from '../components/ErrorMessage';
import { LoadingSkeleton } from '../components/LoadingSkeleton';
import { StatusBadge } from '../components/StatusBadge';
import { UserAvatar } from '../components/UserAvatar';
import { useAuth } from '../context/AuthContext';

function formatDate(iso: string): string {
  const parsed = new Date(iso);
  return Number.isNaN(parsed.getTime()) ? iso : parsed.toLocaleString();
}

export const ProfilePage: React.FC = () => {
  const { user, updateProfile, uploadAvatar, changePassword, refreshUser, logout } = useAuth();
  const [searchParams] = useSearchParams();
  const activeSection = searchParams.get('section') || 'personal';

  const personalRef = useRef<HTMLElement | null>(null);
  const customizeRef = useRef<HTMLElement | null>(null);
  const accountRef = useRef<HTMLElement | null>(null);
  const passwordRef = useRef<HTMLElement | null>(null);
  const syncedVersionRef = useRef<string | null>(null);
  const hasFetchedOnMountRef = useRef(false);

  const [fullName, setFullName] = useState(user?.full_name ?? '');
  const [displayName, setDisplayName] = useState(user?.display_name ?? '');
  const [phoneNumber, setPhoneNumber] = useState(user?.phone_number ?? '');
  const [avatarUrl, setAvatarUrl] = useState(user?.avatar_url ?? '');
  const [pendingAvatarFile, setPendingAvatarFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveSuccess, setSaveSuccess] = useState<string | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<{ message: string; code?: string | null } | null>(null);

  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPasswords, setShowPasswords] = useState(false);
  const [pwSaving, setPwSaving] = useState(false);
  const [pwSuccess, setPwSuccess] = useState<string | null>(null);
  const [pwValidationError, setPwValidationError] = useState<string | null>(null);
  const [pwApiError, setPwApiError] = useState<{ message: string; code?: string | null } | null>(
    null,
  );

  useEffect(() => {
    if (hasFetchedOnMountRef.current) return;
    hasFetchedOnMountRef.current = true;
    void refreshUser();
  }, [refreshUser]);

  useEffect(() => {
    return () => {
      if (localPreviewUrl && typeof URL.revokeObjectURL === 'function') {
        URL.revokeObjectURL(localPreviewUrl);
      }
    };
  }, [localPreviewUrl]);

  useEffect(() => {
    if (!user) return;
    const syncKey = `${user.id}:${user.updated_at}`;
    if (syncedVersionRef.current !== syncKey) {
      syncedVersionRef.current = syncKey;
      setFullName(user.full_name);
      setDisplayName(user.display_name ?? '');
      setPhoneNumber(user.phone_number ?? '');
      setAvatarUrl(user.avatar_url ?? '');
    }
  }, [user]);

  useEffect(() => {
    const map: Record<string, React.RefObject<HTMLElement | null>> = {
      personal: personalRef,
      customize: customizeRef,
      account: accountRef,
      password: passwordRef,
    };
    const target = map[activeSection]?.current;
    if (target && typeof target.scrollIntoView === 'function') {
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [activeSection]);

  const passwordRules = useMemo(
    () => [
      { label: 'At least 8 characters', passed: newPassword.length >= 8 },
      { label: 'Contains an uppercase letter', passed: /[A-Z]/.test(newPassword) },
      { label: 'Contains a lowercase letter', passed: /[a-z]/.test(newPassword) },
      { label: 'Contains a digit (0-9)', passed: /\d/.test(newPassword) },
    ],
    [newPassword],
  );

  if (!user) {
    return (
      <div className="mx-auto max-w-4xl px-4 py-10">
        <LoadingSkeleton rows={4} label="Loading profile..." />
      </div>
    );
  }

  const previewLabel = displayName.trim() || fullName.trim() || user.full_name;
  const hasPassword = user.has_password !== false;
  const providersList = (user.auth_provider || 'local')
    .split(',')
    .map((p) => p.trim())
    .filter(Boolean);

  const clearLocalPreview = () => {
    if (localPreviewUrl && typeof URL.revokeObjectURL === 'function') {
      URL.revokeObjectURL(localPreviewUrl);
    }
    setLocalPreviewUrl(null);
    setPendingAvatarFile(null);
  };

  const handleAvatarUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    setValidationError(null);
    setSaveSuccess(null);
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;

    if (!['image/png', 'image/jpeg', 'image/webp', 'image/gif'].includes(file.type)) {
      setValidationError('Profile photo must be a PNG, JPEG, WEBP, or GIF image.');
      return;
    }
    if (file.size > 2 * 1024 * 1024) {
      setValidationError('Profile photo file must be 2 MB or smaller.');
      return;
    }

    if (localPreviewUrl && typeof URL.revokeObjectURL === 'function') {
      URL.revokeObjectURL(localPreviewUrl);
    }
    setPendingAvatarFile(file);

    if (typeof URL.createObjectURL === 'function') {
      // Ephemeral preview URL is strictly for local UI preview and never persisted to backend.
      setLocalPreviewUrl(URL.createObjectURL(file));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setLocalPreviewUrl(reader.result);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleSave = async (event: React.FormEvent) => {
    event.preventDefault();
    setSaveSuccess(null);
    setValidationError(null);
    setApiError(null);

    const trimmedFull = fullName.trim().replace(/\s+/g, ' ');
    const trimmedDisplay = displayName.trim().replace(/\s+/g, ' ');
    const trimmedPhone = phoneNumber.trim().replace(/\s+/g, ' ');
    const trimmedAvatar = avatarUrl.trim();

    if (trimmedFull.length < 2) {
      setValidationError('Full name must contain at least 2 characters.');
      return;
    }
    if (trimmedDisplay && trimmedDisplay.length < 2) {
      setValidationError('Display name must contain at least 2 characters when provided.');
      return;
    }
    if (trimmedPhone && !/^\+?[0-9()\-\s]{7,20}$/.test(trimmedPhone)) {
      setValidationError('Phone number must be 7-20 digits and may include +, -, spaces, or ().');
      return;
    }
    if (!pendingAvatarFile && trimmedAvatar.toLowerCase().startsWith('blob:')) {
      setValidationError('Temporary browser blob URLs cannot be saved as persistent profile images.');
      return;
    }

    setSaving(true);
    try {
      const payload: {
        full_name: string;
        display_name: string | null;
        phone_number: string | null;
        avatar_url?: string | null;
      } = {
        full_name: trimmedFull,
        display_name: trimmedDisplay || null,
        phone_number: trimmedPhone || null,
      };
      if (!pendingAvatarFile) {
        payload.avatar_url = trimmedAvatar || null;
      }

      let updated = await updateProfile(payload);
      if (pendingAvatarFile) {
        updated = await uploadAvatar(pendingAvatarFile);
      }

      syncedVersionRef.current = `${updated.id}:${updated.updated_at}`;
      clearLocalPreview();
      setFullName(updated.full_name);
      setDisplayName(updated.display_name ?? '');
      setPhoneNumber(updated.phone_number ?? '');
      setAvatarUrl(updated.avatar_url ?? '');
      setSaveSuccess('Profile details updated successfully.');
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setApiError({
        message: errObj.message ?? 'Could not update profile.',
        code: errObj.code ?? null,
      });
    } finally {
      setSaving(false);
    }
  };

  const handlePasswordChange = async (event: React.FormEvent) => {
    event.preventDefault();
    setPwSuccess(null);
    setPwValidationError(null);
    setPwApiError(null);

    if (hasPassword && !currentPassword) {
      setPwValidationError('Please enter your current password.');
      return;
    }
    if (passwordRules.some((r) => !r.passed)) {
      setPwValidationError('New password does not meet all strength requirements.');
      return;
    }
    if (newPassword !== confirmPassword) {
      setPwValidationError('New password and confirmation password do not match.');
      return;
    }
    if (hasPassword && currentPassword === newPassword) {
      setPwValidationError('New password must differ from your current password.');
      return;
    }

    setPwSaving(true);
    try {
      const res = await changePassword({
        current_password: hasPassword ? currentPassword : null,
        new_password: newPassword,
        confirm_password: confirmPassword,
      });
      setCurrentPassword('');
      setNewPassword('');
      setConfirmPassword('');
      setPwSuccess(res.message);
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setPwApiError({
        message: errObj.message ?? 'Password update failed.',
        code: errObj.code ?? null,
      });
    } finally {
      setPwSaving(false);
    }
  };

  return (
    <div className="mx-auto w-full max-w-5xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-violet-500/30 bg-violet-500/10 px-3 py-1 text-xs font-medium text-violet-300">
          <UserCheck className="h-3.5 w-3.5" aria-hidden="true" />
          Account Profile &amp; Security
        </span>
        <h1 className="mt-3 text-2xl font-bold tracking-tight text-white sm:text-3xl">
          Your Profile
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Customize your profile identity, manage connected authentication providers, and update your
          password.
        </p>
      </div>

      {/* Section 1: Personal Information */}
      <section
        ref={personalRef}
        aria-label="Account summary"
        className={`glass-panel space-y-5 rounded-2xl p-6 ${
          activeSection === 'personal' ? 'border-violet-500/35' : ''
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 pb-5">
          <div className="flex items-center gap-4">
            <UserAvatar
              fullName={fullName || user.full_name}
              displayName={displayName}
              email={user.email}
              avatarUrl={localPreviewUrl || avatarUrl || null}
              googleAvatarUrl={user.google_avatar_url ?? null}
              size="lg"
              alt={`${previewLabel} preview`}
            />
            <div>
              <h2 className="text-lg font-semibold text-white">{previewLabel}</h2>
              {user.display_name ? (
                <p className="text-xs text-slate-400">Legal / Full Name: {user.full_name}</p>
              ) : null}
              <p className="mt-0.5 flex items-center gap-1.5 text-sm text-slate-400">
                <Mail className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                <span>{user.email}</span>
                {user.email_verified ? (
                  <span className="rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                    Verified
                  </span>
                ) : null}
              </p>
              {user.phone_number ? (
                <p className="mt-0.5 flex items-center gap-1.5 text-xs text-slate-400">
                  <Phone className="h-3 w-3 text-slate-500" aria-hidden="true" />
                  <span>{user.phone_number}</span>
                </p>
              ) : null}
            </div>
          </div>
          <StatusBadge
            variant={user.is_active ? 'true' : 'false'}
            label={user.is_active ? 'Active Account' : 'Inactive Account'}
            size="md"
          />
        </div>

        <dl className="grid gap-4 text-sm sm:grid-cols-3">
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-4">
            <dt className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <Calendar className="h-3.5 w-3.5" aria-hidden="true" />
              Account Created
            </dt>
            <dd className="mt-1 font-medium text-slate-200">{formatDate(user.created_at)}</dd>
          </div>
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-4">
            <dt className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <Calendar className="h-3.5 w-3.5" aria-hidden="true" />
              Last Updated
            </dt>
            <dd className="mt-1 font-medium text-slate-200">{formatDate(user.updated_at)}</dd>
          </div>
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-4">
            <dt className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              Sign-In Providers
            </dt>
            <dd className="mt-1 flex flex-wrap gap-1.5">
              {providersList.map((prov) => (
                <span
                  key={prov}
                  className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-xs font-semibold capitalize text-sky-300"
                >
                  {prov}
                </span>
              ))}
            </dd>
          </div>
        </dl>
      </section>

      {/* Section 2: Profile Customization */}
      <section
        ref={customizeRef}
        aria-label="Edit profile"
        className={`glass-panel space-y-5 rounded-2xl p-6 ${
          activeSection === 'customize' ? 'border-violet-500/45 ring-1 ring-violet-500/20' : ''
        }`}
      >
        <div>
          <h2 className="text-base font-semibold text-white">Update Profile Details</h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Preview changes above and save directly to PostgreSQL.
          </p>
        </div>

        <form onSubmit={handleSave} className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="profile-full-name"
                className="mb-1.5 block text-xs font-medium text-slate-300"
              >
                Full Name
              </label>
              <input
                id="profile-full-name"
                type="text"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-slate-100 focus:border-violet-500 focus:outline-none"
              />
            </div>

            <div>
              <label
                htmlFor="profile-display-name"
                className="mb-1.5 block text-xs font-medium text-slate-300"
              >
                Display Name (optional)
              </label>
              <input
                id="profile-display-name"
                type="text"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder="Shown in header & workspace"
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-violet-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="profile-phone-number"
                className="mb-1.5 block text-xs font-medium text-slate-300"
              >
                Phone Number (optional)
              </label>
              <input
                id="profile-phone-number"
                type="tel"
                value={phoneNumber}
                onChange={(e) => setPhoneNumber(e.target.value)}
                placeholder="+1 555 010 2020"
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-violet-500 focus:outline-none"
              />
            </div>

            <div>
              <label
                htmlFor="profile-email-readonly"
                className="mb-1.5 block text-xs font-medium text-slate-400"
              >
                Email Address (read-only)
              </label>
              <input
                id="profile-email-readonly"
                type="email"
                value={user.email}
                disabled
                readOnly
                className="w-full cursor-not-allowed rounded-xl border border-slate-800 bg-slate-900/50 px-3.5 py-2.5 text-sm text-slate-400"
              />
            </div>
          </div>

          <div className="space-y-2 rounded-xl border border-slate-800/90 bg-slate-950/40 p-4">
            <label
              htmlFor="profile-avatar-url"
              className="block text-xs font-medium text-slate-300"
            >
              Custom Profile Picture (upload image or enter HTTPS URL)
            </label>
            {user.google_avatar_url ? (
              <p className="text-[11px] text-slate-400">
                A custom picture takes priority over your Google profile picture. Clearing your
                custom picture restores your Google profile picture automatically.
              </p>
            ) : null}
            <div className="flex flex-wrap items-center gap-3">
              <input
                id="profile-avatar-url"
                type="text"
                value={
                  pendingAvatarFile
                    ? ''
                    : avatarUrl.startsWith('data:image/') || avatarUrl.startsWith('/api/v1/users/')
                      ? ''
                      : avatarUrl
                }
                onChange={(e) => {
                  clearLocalPreview();
                  setAvatarUrl(e.target.value);
                }}
                placeholder="https://... or upload an image file (max 2 MB)"
                className="min-w-0 flex-1 rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-violet-500 focus:outline-none"
              />
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:border-violet-500/50 hover:text-white">
                <Camera className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Upload Photo</span>
                <input
                  type="file"
                  accept="image/png,image/jpeg,image/webp,image/gif"
                  onChange={handleAvatarUpload}
                  className="sr-only"
                />
              </label>
              {pendingAvatarFile || avatarUrl ? (
                <button
                  type="button"
                  onClick={() => {
                    clearLocalPreview();
                    setAvatarUrl('');
                  }}
                  className="inline-flex items-center gap-1 rounded-xl border border-rose-500/30 bg-rose-950/30 px-3 py-2 text-xs font-medium text-rose-200 hover:bg-rose-900/40"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Remove Photo
                </button>
              ) : null}
            </div>
            {pendingAvatarFile ? (
              <p className="text-[11px] text-sky-300">
                Selected image ({pendingAvatarFile.name}) — click Save Changes to upload and
                persist to PostgreSQL.
              </p>
            ) : avatarUrl.startsWith('/api/v1/users/') || avatarUrl.startsWith('data:image/') ? (
              <p className="text-[11px] text-emerald-300">
                Custom uploaded photo saved in your PostgreSQL account profile.
              </p>
            ) : null}
          </div>

          {validationError ? (
            <ErrorMessage title="Validation Error" message={validationError} />
          ) : null}

          {apiError ? (
            <ErrorMessage title="Update Failed" message={apiError.message} code={apiError.code} />
          ) : null}

          {saveSuccess ? (
            <div
              role="status"
              className="flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-950/30 px-4 py-3 text-sm text-emerald-200"
            >
              <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{saveSuccess}</span>
            </div>
          ) : null}

          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-sky-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:from-violet-500 hover:to-sky-500 disabled:opacity-50"
          >
            <Save className="h-4 w-4" aria-hidden="true" />
            {saving ? 'Saving...' : 'Save Changes'}
          </button>
        </form>
      </section>

      {/* Section 3: Account Settings */}
      <section
        ref={accountRef}
        aria-label="Account settings"
        className={`glass-panel space-y-4 rounded-2xl p-6 ${
          activeSection === 'account' ? 'border-sky-500/45 ring-1 ring-sky-500/20' : ''
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-white">Account Settings &amp; Session</h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Active JWT Bearer session authenticated with server-side token version revocation.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void logout()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/35 bg-rose-950/30 px-3.5 py-2 text-xs font-semibold text-rose-200 transition hover:bg-rose-900/40"
          >
            <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Sign Out of Current Session</span>
          </button>
        </div>
        <div className="grid gap-3 text-xs sm:grid-cols-2">
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3.5">
            <p className="font-semibold text-slate-200">Primary Account Email</p>
            <p className="mt-1 font-mono text-slate-400">{user.email}</p>
          </div>
          <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-3.5">
            <p className="font-semibold text-slate-200">Password Authentication</p>
            <p className="mt-1 text-slate-400">
              {hasPassword
                ? 'Enabled (Argon2id hashed password configured).'
                : 'Not set yet (Google OAuth account — set a local password below if desired).'}
            </p>
          </div>
        </div>
      </section>

      {/* Section 4: Change Password */}
      <section
        ref={passwordRef}
        aria-label="Change password"
        className={`glass-panel space-y-5 rounded-2xl p-6 ${
          activeSection === 'password' ? 'border-amber-500/45 ring-1 ring-amber-500/20' : ''
        }`}
      >
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-white">
            <KeyRound className="h-4 w-4 text-amber-400" aria-hidden="true" />
            {hasPassword ? 'Change Password' : 'Set Local Password'}
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Updating your password uses Argon2id hashing and immediately revokes all previous
            sessions across devices.
          </p>
        </div>

        <form onSubmit={handlePasswordChange} noValidate className="space-y-4">
          {hasPassword ? (
            <div>
              <label
                htmlFor="current-password"
                className="mb-1.5 block text-xs font-medium text-slate-300"
              >
                Current Password
              </label>
              <div className="relative">
                <input
                  id="current-password"
                  type={showPasswords ? 'text' : 'password'}
                  autoComplete="current-password"
                  value={currentPassword}
                  onChange={(e) => setCurrentPassword(e.target.value)}
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 pr-11 text-sm text-slate-100 focus:border-violet-500 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setShowPasswords((prev) => !prev)}
                  aria-label={showPasswords ? 'Hide password fields' : 'Show password fields'}
                  className="absolute inset-y-0 right-0 flex items-center px-3 text-slate-400 hover:text-slate-200"
                >
                  {showPasswords ? (
                    <EyeOff className="h-4 w-4" aria-hidden="true" />
                  ) : (
                    <Eye className="h-4 w-4" aria-hidden="true" />
                  )}
                </button>
              </div>
            </div>
          ) : null}

          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="new-password"
                className="mb-1.5 block text-xs font-medium text-slate-300"
              >
                New Password
              </label>
              <input
                id="new-password"
                type={showPasswords ? 'text' : 'password'}
                autoComplete="new-password"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-slate-100 focus:border-violet-500 focus:outline-none"
              />
            </div>

            <div>
              <label
                htmlFor="confirm-new-password"
                className="mb-1.5 block text-xs font-medium text-slate-300"
              >
                Confirm New Password
              </label>
              <input
                id="confirm-new-password"
                type={showPasswords ? 'text' : 'password'}
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-slate-100 focus:border-violet-500 focus:outline-none"
              />
            </div>
          </div>

          <ul
            aria-label="New password strength requirements"
            className="grid grid-cols-1 gap-1 sm:grid-cols-2"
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

          {pwValidationError ? (
            <ErrorMessage title="Password Validation Error" message={pwValidationError} />
          ) : null}

          {pwApiError ? (
            <ErrorMessage
              title="Password Change Failed"
              message={pwApiError.message}
              code={pwApiError.code}
            />
          ) : null}

          {pwSuccess ? (
            <div
              role="status"
              className="flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-950/30 px-4 py-3 text-sm text-emerald-200"
            >
              <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{pwSuccess}</span>
            </div>
          ) : null}

          <button
            type="submit"
            disabled={pwSaving}
            className="inline-flex items-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/15 px-4 py-2.5 text-sm font-semibold text-amber-100 transition hover:bg-amber-500/25 disabled:opacity-50"
          >
            <KeyRound className="h-4 w-4" aria-hidden="true" />
            {pwSaving ? 'Updating Password...' : 'Update Password'}
          </button>
        </form>
      </section>
    </div>
  );
};
