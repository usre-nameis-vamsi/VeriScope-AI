import React from 'react';
import { Link, NavLink, useNavigate } from 'react-router-dom';
import {
  LogOut,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Radar,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import type { HealthResponse } from '../types/api';
import { ProfileDropdown } from './ProfileDropdown';
import { StatusBadge } from './StatusBadge';

interface NavbarProps {
  health: HealthResponse | null;
  healthError: boolean;
  showSidebar?: boolean;
  sidebarCollapsed?: boolean;
  onToggleSidebarCollapse?: () => void;
  mobileOpen: boolean;
  onToggleMobile: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  health,
  healthError,
  showSidebar = false,
  sidebarCollapsed = false,
  onToggleSidebarCollapse = () => {},
  mobileOpen,
  onToggleMobile,
}) => {
  const { user, isAuthenticated, isLoading, logout } = useAuth();
  const navigate = useNavigate();

  const showAuthenticatedNav = !isLoading && isAuthenticated && user !== null;

  const handleLogout = async () => {
    await logout();
    navigate('/login');
  };

  return (
    <header className="sticky top-0 z-40 h-16 border-b border-slate-800/80 bg-[#060B18]/95 backdrop-blur-md">
      <div className="flex h-full w-full items-center justify-between gap-3 px-4 sm:px-6">
        {/* Far-Left Brand & Sidebar Controls */}
        <div className="flex min-w-0 items-center gap-2.5">
          {showSidebar ? (
            <>
              <button
                type="button"
                onClick={onToggleMobile}
                aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
                aria-expanded={mobileOpen}
                className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-slate-700/80 text-slate-300 transition hover:bg-slate-800 hover:text-white md:hidden"
              >
                {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
              </button>
              <button
                type="button"
                onClick={onToggleSidebarCollapse}
                aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
                aria-pressed={sidebarCollapsed}
                className="hidden h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-slate-800 bg-slate-900/60 text-slate-300 transition hover:border-slate-700 hover:bg-slate-800 hover:text-white md:inline-flex"
              >
                {sidebarCollapsed ? (
                  <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
                )}
              </button>
            </>
          ) : null}

          <Link to="/" className="flex min-w-0 items-center gap-2.5 text-white">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-violet-500 to-sky-500 shadow-lg shadow-violet-500/20">
              <Radar className="h-5 w-5 text-white" aria-hidden="true" />
            </span>
            <div className="min-w-0 leading-tight">
              <span className="block truncate text-base font-bold tracking-tight">
                VeriScope AI
              </span>
              <span className="hidden truncate text-[11px] text-slate-400 sm:block">
                Misinformation Detection Platform
              </span>
            </div>
          </Link>
        </div>

        {/* Right Controls: API Status + Account / Auth Actions */}
        <div className="flex shrink-0 items-center gap-2 sm:gap-3">
          {!showAuthenticatedNav ? (
            <nav aria-label="Primary navigation" className="hidden items-center gap-1 sm:flex">
              <NavLink
                to="/"
                end
                className={({ isActive }) =>
                  `rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                    isActive
                      ? 'bg-violet-500/15 text-violet-200'
                      : 'text-slate-300 hover:bg-slate-800/70 hover:text-white'
                  }`
                }
              >
                Home
              </NavLink>
            </nav>
          ) : null}

          {healthError ? (
            <StatusBadge variant="offline" label="API Offline" />
          ) : health?.model_loaded ? (
            <StatusBadge variant="online" label="API Connected" />
          ) : (
            <StatusBadge variant="neutral" label="Checking API..." />
          )}

          {isLoading ? (
            <span
              aria-hidden="true"
              className="h-8 w-28 animate-pulse rounded-xl bg-slate-800/70"
            />
          ) : showAuthenticatedNav && user ? (
            <div className="flex items-center gap-2">
              <ProfileDropdown user={user} onLogout={handleLogout} />
              <button
                type="button"
                onClick={() => void handleLogout()}
                className="hidden items-center gap-1.5 rounded-xl border border-slate-700/80 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-rose-500/40 hover:bg-rose-950/30 hover:text-rose-200 sm:inline-flex"
              >
                <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Logout</span>
              </button>
            </div>
          ) : (
            <div className="flex items-center gap-1.5">
              <NavLink
                to="/login"
                className="rounded-xl px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-slate-800/70 hover:text-white"
              >
                Login
              </NavLink>
              <NavLink
                to="/register"
                className="rounded-xl bg-gradient-to-r from-violet-600 to-sky-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:from-violet-500 hover:to-sky-500"
              >
                Register
              </NavLink>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
