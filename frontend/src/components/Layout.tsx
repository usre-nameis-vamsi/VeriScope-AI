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
        <main className="min-w-0 flex-1 overflow-x-hidden">{children}</main>
      </div>
      <Footer />
    </div>
  );
};
