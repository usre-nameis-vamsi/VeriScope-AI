import React, { useState } from 'react';
import type { HealthResponse } from '../types/api';
import { Footer } from './Footer';
import { Navbar } from './Navbar';
import { Sidebar } from './Sidebar';

interface LayoutProps {
  children: React.ReactNode;
  showSidebar?: boolean;
  health: HealthResponse | null;
  healthError: boolean;
}

export const Layout: React.FC<LayoutProps> = ({
  children,
  showSidebar = false,
  health,
  healthError,
}) => {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  return (
    <div className="flex min-h-screen flex-col overflow-x-clip bg-[#060B18] text-slate-100">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-sky-600 focus:px-4 focus:py-2 focus:text-sm focus:font-semibold focus:text-white focus:shadow-lg"
      >
        Skip to main content
      </a>
      <Navbar
        health={health}
        healthError={healthError}
        showSidebar={showSidebar}
        sidebarCollapsed={sidebarCollapsed}
        onToggleSidebarCollapse={() => setSidebarCollapsed((prev) => !prev)}
        mobileOpen={mobileOpen}
        onToggleMobile={() => setMobileOpen((prev) => !prev)}
      />
      <div className="flex min-w-0 flex-1">
        {showSidebar ? (
          <Sidebar
            collapsed={sidebarCollapsed}
            mobileOpen={mobileOpen}
            onCloseMobile={() => setMobileOpen(false)}
          />
        ) : null}
        <main id="main-content" tabIndex={-1} className="min-w-0 flex-1 overflow-x-hidden focus:outline-none">
          {children}
        </main>
      </div>
      <Footer />
    </div>
  );
};
