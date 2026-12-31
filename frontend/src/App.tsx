import React, { Suspense, useEffect, useState } from 'react';
import { BrowserRouter, Route, Routes, useLocation } from 'react-router-dom';
import { fetchHealth } from './api/client';
import { Layout } from './components/Layout';
import { LoadingSkeleton } from './components/LoadingSkeleton';
import { ProtectedRoute } from './components/ProtectedRoute';
import { AuthProvider, useAuth } from './context/AuthContext';
import { LandingPage } from './pages/LandingPage';
import type { HealthResponse } from './types/api';

const BatchPage = React.lazy(() =>
  import('./pages/BatchPage').then((m) => ({ default: m.BatchPage })),
);
const DashboardPage = React.lazy(() =>
  import('./pages/DashboardPage').then((m) => ({ default: m.DashboardPage })),
);
const FactCheckPage = React.lazy(() =>
  import('./pages/FactCheckPage').then((m) => ({ default: m.FactCheckPage })),
);
const HelpPage = React.lazy(() =>
  import('./pages/HelpPage').then((m) => ({ default: m.HelpPage })),
);
const HistoryPage = React.lazy(() =>
  import('./pages/HistoryPage').then((m) => ({ default: m.HistoryPage })),
);
const LoginPage = React.lazy(() =>
  import('./pages/LoginPage').then((m) => ({ default: m.LoginPage })),
);
const ModelInfoPage = React.lazy(() =>
  import('./pages/ModelInfoPage').then((m) => ({ default: m.ModelInfoPage })),
);
const ProfilePage = React.lazy(() =>
  import('./pages/ProfilePage').then((m) => ({ default: m.ProfilePage })),
);
const RegisterPage = React.lazy(() =>
  import('./pages/RegisterPage').then((m) => ({ default: m.RegisterPage })),
);

const RouteLoadingFallback: React.FC = () => (
  <div className="mx-auto max-w-5xl px-4 py-8 sm:px-6 lg:px-8" role="status" aria-label="Loading page">
    <LoadingSkeleton rows={4} label="Loading workspace view..." />
  </div>
);

const AppShell: React.FC = () => {
  const location = useLocation();
  const { isAuthenticated, isLoading } = useAuth();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((res) => {
        if (active) {
          setHealth(res);
          setHealthError(false);
        }
      })
      .catch(() => {
        if (active) {
          setHealth(null);
          setHealthError(true);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const hideSidebarRoutes = location.pathname === '/login' || location.pathname === '/register';
  const showSidebar = !isLoading && isAuthenticated && !hideSidebarRoutes;

  return (
    <Layout showSidebar={showSidebar} health={health} healthError={healthError}>
      <Suspense fallback={<RouteLoadingFallback />}>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route
            path="/dashboard"
            element={<DashboardPage health={health} healthError={healthError} />}
          />
          <Route path="/batch" element={<BatchPage />} />
          <Route path="/fact-check" element={<FactCheckPage />} />
          <Route
            path="/history"
            element={
              <ProtectedRoute>
                <HistoryPage />
              </ProtectedRoute>
            }
          />
          <Route
            path="/profile"
            element={
              <ProtectedRoute>
                <ProfilePage />
              </ProtectedRoute>
            }
          />
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          <Route path="/help" element={<HelpPage />} />
          <Route path="/model" element={<ModelInfoPage />} />
        </Routes>
      </Suspense>
    </Layout>
  );
};

export function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AppShell />
      </AuthProvider>
    </BrowserRouter>
  );
}

export default App;
