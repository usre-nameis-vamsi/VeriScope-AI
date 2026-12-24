import React, { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ChevronDown,
  HelpCircle,
  KeyRound,
  LogOut,
  Settings,
  User,
  UserPen,
} from 'lucide-react';
import type { UserProfile } from '../types/api';
import { UserAvatar } from './UserAvatar';

interface ProfileDropdownProps {
  user: UserProfile;
  onLogout: () => Promise<void> | void;
}

export const ProfileDropdown: React.FC<ProfileDropdownProps> = ({ user, onLogout }) => {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const displayName = user.display_name?.trim() || user.full_name;

  useEffect(() => {
    if (!open) return;

    const handleOutsideClick = (event: MouseEvent | TouchEvent) => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };

    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    document.addEventListener('mousedown', handleOutsideClick);
    document.addEventListener('touchstart', handleOutsideClick);
    document.addEventListener('keydown', handleEscape);
    return () => {
      document.removeEventListener('mousedown', handleOutsideClick);
      document.removeEventListener('touchstart', handleOutsideClick);
      document.removeEventListener('keydown', handleEscape);
    };
  }, [open]);

  const closeMenu = () => setOpen(false);

  const handleTriggerKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>) => {
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      if (!open) {
        setOpen(true);
        window.requestAnimationFrame(() => {
          const firstItem = menuRef.current?.querySelector<HTMLElement>('[role="menuitem"]');
          firstItem?.focus();
        });
      } else {
        const firstItem = menuRef.current?.querySelector<HTMLElement>('[role="menuitem"]');
        firstItem?.focus();
      }
    }
  };

  const handleMenuKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const items = Array.from(
      menuRef.current?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? [],
    );
    if (items.length === 0) return;

    const currentIdx = items.indexOf(document.activeElement as HTMLElement);
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      const next = currentIdx < 0 ? 0 : (currentIdx + 1) % items.length;
      items[next]?.focus();
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      const prev = currentIdx <= 0 ? items.length - 1 : currentIdx - 1;
      items[prev]?.focus();
    } else if (event.key === 'Home') {
      event.preventDefault();
      items[0]?.focus();
    } else if (event.key === 'End') {
      event.preventDefault();
      items[items.length - 1]?.focus();
    }
  };

  return (
    <div ref={containerRef} className="relative">
      <button
        ref={triggerRef}
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        onKeyDown={handleTriggerKeyDown}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`Account menu for ${displayName}`}
        className={`inline-flex items-center gap-2 rounded-xl border px-2.5 py-1.5 text-left text-xs font-medium text-slate-200 transition focus:outline-none focus:ring-2 focus:ring-violet-500/60 ${
          open
            ? 'border-violet-500/60 bg-slate-800/90 text-white'
            : 'border-slate-700/80 bg-slate-900/90 hover:border-violet-500/50 hover:bg-slate-800'
        }`}
      >
        <UserAvatar
          fullName={user.full_name}
          displayName={user.display_name}
          email={user.email}
          avatarUrl={user.avatar_url}
          googleAvatarUrl={user.google_avatar_url}
          size="sm"
        />
        <span className="hidden max-w-[140px] truncate sm:inline">{displayName}</span>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 text-slate-400 transition-transform duration-150 ${
            open ? 'rotate-180 text-violet-300' : ''
          }`}
          aria-hidden="true"
        />
      </button>

      {open ? (
        <div
          ref={menuRef}
          role="menu"
          aria-label="Profile actions"
          onKeyDown={handleMenuKeyDown}
          className="absolute right-0 top-full z-50 mt-2 w-64 max-w-[calc(100vw-1.5rem)] overflow-hidden rounded-2xl border border-slate-700/90 bg-[#0B1224] p-2 shadow-2xl shadow-black/80 ring-1 ring-white/5"
        >
          <div className="flex items-center gap-3 border-b border-slate-800 px-3 py-2.5">
            <UserAvatar
              fullName={user.full_name}
              displayName={user.display_name}
              email={user.email}
              avatarUrl={user.avatar_url}
              googleAvatarUrl={user.google_avatar_url}
              size="md"
            />
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-semibold text-white">{displayName}</p>
              <p className="truncate text-xs text-slate-400">{user.email}</p>
            </div>
          </div>

          <div className="space-y-0.5 py-1.5">
            <Link
              role="menuitem"
              to="/profile?section=personal"
              onClick={closeMenu}
              className="flex items-center gap-2.5 rounded-xl px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800/90 hover:text-white focus:bg-slate-800 focus:text-white focus:outline-none"
            >
              <User className="h-4 w-4 shrink-0 text-sky-400" aria-hidden="true" />
              <span>My Profile</span>
            </Link>
            <Link
              role="menuitem"
              to="/profile?section=customize"
              onClick={closeMenu}
              className="flex items-center gap-2.5 rounded-xl px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800/90 hover:text-white focus:bg-slate-800 focus:text-white focus:outline-none"
            >
              <UserPen className="h-4 w-4 shrink-0 text-violet-400" aria-hidden="true" />
              <span>Edit Profile</span>
            </Link>
            <Link
              role="menuitem"
              to="/profile?section=account"
              onClick={closeMenu}
              className="flex items-center gap-2.5 rounded-xl px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800/90 hover:text-white focus:bg-slate-800 focus:text-white focus:outline-none"
            >
              <Settings className="h-4 w-4 shrink-0 text-slate-400" aria-hidden="true" />
              <span>Account Settings</span>
            </Link>
            <Link
              role="menuitem"
              to="/profile?section=password"
              onClick={closeMenu}
              className="flex items-center gap-2.5 rounded-xl px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800/90 hover:text-white focus:bg-slate-800 focus:text-white focus:outline-none"
            >
              <KeyRound className="h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
              <span>Change Password</span>
            </Link>
            <Link
              role="menuitem"
              to="/help"
              onClick={closeMenu}
              className="flex items-center gap-2.5 rounded-xl px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800/90 hover:text-white focus:bg-slate-800 focus:text-white focus:outline-none"
            >
              <HelpCircle className="h-4 w-4 shrink-0 text-emerald-400" aria-hidden="true" />
              <span>Help &amp; Support</span>
            </Link>
          </div>

          <div className="border-t border-slate-800 pt-1.5">
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                closeMenu();
                void onLogout();
              }}
              className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-left text-xs font-semibold text-rose-300 transition hover:bg-rose-950/50 hover:text-rose-200 focus:bg-rose-950/50 focus:outline-none"
            >
              <LogOut className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>Logout</span>
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
};
