import React, { useEffect } from 'react';
import { NavLink } from 'react-router-dom';
import {
  Cpu,
  FileSearch,
  History,
  Home,
  Layers,
  SearchCheck,
  User,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export const WORKSPACE_LINKS = [
  { to: '/', label: 'Overview', icon: Home },
  { to: '/dashboard', label: 'Detection Workspace', icon: SearchCheck },
  { to: '/batch', label: 'Batch Analysis', icon: Layers },
  { to: '/fact-check', label: 'Fact Check', icon: FileSearch },
  { to: '/history', label: 'Analysis History', icon: History },
  { to: '/model', label: 'Model Card & Metrics', icon: Cpu },
  { to: '/profile', label: 'Profile', icon: User },
] as const;

interface SidebarProps {
  collapsed: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  collapsed,
  mobileOpen,
  onCloseMobile,
}) => {
  const { isAuthenticated, isLoading } = useAuth();

  useEffect(() => {
    if (!mobileOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onCloseMobile();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileOpen, onCloseMobile]);

  if (isLoading || !isAuthenticated) {
    return null;
  }

  return (
    <>
      {/* Desktop / Tablet Persistent Rail */}
      <aside
        aria-label="Workspace sidebar"
        className={`hidden shrink-0 border-r border-slate-800/80 bg-[#080E1F] transition-[width] duration-200 md:sticky md:top-16 md:flex md:h-[calc(100vh-4rem)] md:flex-col ${
          collapsed ? 'w-20 px-2.5 py-4' : 'w-64 p-4'
        }`}
      >
        <p
          className={`px-3 text-xs font-semibold uppercase tracking-wider text-slate-500 ${
            collapsed ? 'sr-only' : ''
          }`}
        >
          Workspace
        </p>
        <nav className="mt-3 flex-1 space-y-1 overflow-y-auto">
          {WORKSPACE_LINKS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              title={collapsed ? label : undefined}
              className={({ isActive }) =>
                `flex items-center rounded-xl py-2.5 text-sm font-medium transition-colors ${
                  collapsed ? 'justify-center px-2' : 'gap-3 px-3'
                } ${
                  isActive
                    ? 'border border-violet-500/35 bg-violet-500/15 text-violet-200'
                    : 'border border-transparent text-slate-300 hover:bg-slate-800/60 hover:text-white'
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
              {collapsed ? <span className="sr-only">{label}</span> : <span className="truncate">{label}</span>}
            </NavLink>
          ))}
        </nav>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen ? (
        <div className="fixed inset-0 z-50 flex md:hidden" role="dialog" aria-modal="true" aria-label="Workspace navigation drawer">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-sm"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 flex h-full w-72 max-w-[85vw] flex-col border-r border-slate-800 bg-[#080E1F] p-4 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Workspace Navigation
              </span>
              <button
                type="button"
                onClick={onCloseMobile}
                aria-label="Close workspace navigation"
                className="rounded-lg border border-slate-700/80 p-1.5 text-slate-300 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            <nav className="mt-4 flex-1 space-y-1 overflow-y-auto">
              {WORKSPACE_LINKS.map(({ to, label, icon: Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === '/'}
                  onClick={onCloseMobile}
                  className={({ isActive }) =>
                    `flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors ${
                      isActive
                        ? 'border border-violet-500/35 bg-violet-500/15 text-violet-200'
                        : 'border border-transparent text-slate-300 hover:bg-slate-800/60 hover:text-white'
                    }`
                  }
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{label}</span>
                </NavLink>
              ))}
            </nav>
          </aside>
        </div>
      ) : null}
    </>
  );
};
