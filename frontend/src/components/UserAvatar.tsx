import React, { useMemo, useState } from 'react';
import { resolveAssetUrl } from '../api/client';
import { computeAvatarInitials } from '../utils/avatar';

export interface UserAvatarProps {
  fullName?: string | null;
  displayName?: string | null;
  email?: string | null;
  avatarUrl?: string | null;
  googleAvatarUrl?: string | null;
  size?: 'sm' | 'md' | 'lg';
  alt?: string;
}

const SIZE_CLASSES: Record<'sm' | 'md' | 'lg', string> = {
  sm: 'h-7 w-7 text-[11px]',
  md: 'h-9 w-9 text-xs',
  lg: 'h-16 w-16 text-lg',
};

export const UserAvatar: React.FC<UserAvatarProps> = ({
  fullName,
  displayName,
  email,
  avatarUrl,
  googleAvatarUrl,
  size = 'sm',
  alt,
}) => {
  const [failedUrls, setFailedUrls] = useState<Record<string, true>>({});

  const candidates = useMemo(() => {
    const list: string[] = [];
    const custom = resolveAssetUrl(avatarUrl);
    const google = resolveAssetUrl(googleAvatarUrl);
    if (custom) list.push(custom);
    if (google && google !== custom) list.push(google);
    return list;
  }, [avatarUrl, googleAvatarUrl]);

  const activeSrc = candidates.find((src) => !failedUrls[src]) ?? null;
  const initials = useMemo(
    () => computeAvatarInitials(fullName, displayName, email),
    [fullName, displayName, email],
  );
  const label = alt || `${displayName?.trim() || fullName?.trim() || email?.trim() || 'User'} avatar`;
  const sizeClass = SIZE_CLASSES[size];

  if (activeSrc) {
    return (
      <img
        src={activeSrc}
        alt={label}
        referrerPolicy="no-referrer"
        decoding="async"
        onError={() => {
          setFailedUrls((prev) => (prev[activeSrc] ? prev : { ...prev, [activeSrc]: true }));
        }}
        className={`${sizeClass} shrink-0 rounded-full border border-slate-700/90 object-cover`}
      />
    );
  }

  return (
    <span
      role="img"
      aria-label={label}
      className={`${sizeClass} flex shrink-0 items-center justify-center rounded-full border border-violet-500/30 bg-gradient-to-br from-violet-600 to-sky-600 font-bold text-white shadow-sm`}
    >
      {initials}
    </span>
  );
};
