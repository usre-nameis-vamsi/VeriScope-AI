import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import * as apiClient from '../api/client';
import App from '../App';
import type {
  AuthResponse,
  HealthResponse,
  HistoryListResponse,
  ModelInfoResponse,
  UserProfile,
} from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    fetchHealth: vi.fn(),
    loginUser: vi.fn(),
    fetchCurrentUser: vi.fn(),
    logoutUser: vi.fn(),
    fetchHistory: vi.fn(),
    fetchModelInfo: vi.fn(),
  };
});

const MOCK_HEALTH: HealthResponse = {
  status: 'healthy',
  app_name: 'VeriScope AI API',
  app_version: '1.0.0',
  model_loaded: true,
  model_version: '1.0.0-logreg-c0.5-balanced',
  database_configured: true,
  database_connected: true,
  disclaimer: 'Statistical ML prediction only.',
};

const SAMPLE_USER: UserProfile = {
  id: 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa',
  full_name: 'Alex Rivera',
  email: 'alex.rivera@example.com',
  is_active: true,
  created_at: '2026-06-01T10:00:00Z',
  updated_at: '2026-06-01T10:00:00Z',
};

const SAMPLE_AUTH: AuthResponse = {
  access_token: 'jwt.nav.token',
  token_type: 'bearer',
  expires_in: 3600,
  user: SAMPLE_USER,
};

const EMPTY_HISTORY: HistoryListResponse = {
  items: [],
  total: 0,
  page: 1,
  page_size: 10,
  total_pages: 0,
};

const MOCK_MODEL_INFO: ModelInfoResponse = {
  model_name: 'logreg_c0.5_balanced_sub',
  model_version: '1.0.0-logreg-c0.5-balanced',
  algorithm: 'LogisticRegression',
  dataset_name: 'LIAR',
  dataset_splits: {
    train: { n_samples: 10231, class_counts: { TRUE: 5756, FALSE: 4475 } },
  },
  binary_classification_mapping: { TRUE: ['true'], FALSE: ['false'] },
  tfidf_configuration: {
    ngram_range: [1, 2],
    min_df: 2,
    max_df: 0.95,
    max_features: 25000,
    sublinear_tf: true,
    stop_words_mode: 'none',
    token_pattern: '\\b\\w+\\b',
  },
  validation_metrics: {
    selection_split: 'validation_clean.csv',
    selected_logistic_regression: {
      name: 'logreg',
      hyperparameters: { C: 0.5 },
      metrics: {
        n_samples: 1284,
        accuracy: 0.62,
        precision: 0.63,
        recall: 0.63,
        f1_positive: 0.63,
        macro_f1: 0.62,
        weighted_f1: 0.62,
        roc_auc: 0.67,
        per_class: {
          FALSE: { precision: 0.6, recall: 0.6, f1: 0.6, support: 616 },
          TRUE: { precision: 0.63, recall: 0.63, f1: 0.63, support: 668 },
        },
        confusion_matrix: [
          [375, 241],
          [243, 425],
        ],
      },
    },
    comparison_linear_svm: {
      name: 'linsvc',
      C: 0.1,
      class_weight: 'balanced',
      metrics: {
        n_samples: 1284,
        accuracy: 0.61,
        precision: 0.63,
        recall: 0.63,
        f1_positive: 0.63,
        macro_f1: 0.61,
        weighted_f1: 0.61,
        roc_auc: 0.67,
        per_class: {
          FALSE: { precision: 0.6, recall: 0.59, f1: 0.59, support: 616 },
          TRUE: { precision: 0.63, recall: 0.63, f1: 0.63, support: 668 },
        },
        confusion_matrix: [
          [367, 249],
          [241, 427],
        ],
      },
    },
  },
  frozen_test_metrics: {
    n_samples: 1283,
    accuracy: 0.6376,
    precision: 0.6882,
    recall: 0.6589,
    f1_positive: 0.6732,
    macro_f1: 0.6332,
    weighted_f1: 0.6385,
    roc_auc: 0.6781,
    per_class: {
      FALSE: { precision: 0.5775, recall: 0.6097, f1: 0.5932, support: 556 },
      TRUE: { precision: 0.6882, recall: 0.6589, f1: 0.6732, support: 727 },
    },
    confusion_matrix: [
      [339, 217],
      [248, 479],
    ],
  },
  known_limitations: ['Short political claims only.'],
  production_validated: false,
  readiness_status: {
    production_validated: false,
    recommended_default_abstention_threshold: 0.55,
    status: 'research_baseline_integration_ready',
    note: 'Not production-validated.',
  },
  disclaimer: 'Statistical ML prediction only.',
};

function assertLoggedOutNavbar(): void {
  const header = screen.getByRole('banner');
  const nav = within(header).getByRole('navigation', { name: 'Primary navigation' });
  expect(within(nav).getByRole('link', { name: 'Home' })).toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'Detect' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'Batch' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'History' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'Model' })).not.toBeInTheDocument();
  expect(within(header).getByRole('link', { name: 'Login' })).toBeInTheDocument();
  expect(within(header).getByRole('link', { name: 'Register' })).toBeInTheDocument();
  expect(within(header).queryByRole('button', { name: /Logout/i })).not.toBeInTheDocument();
  expect(screen.queryByLabelText('Workspace sidebar')).not.toBeInTheDocument();
}

function assertAuthenticatedNavAndSidebar(expectedName: string): void {
  const header = screen.getByRole('banner');
  // Top header must NOT duplicate primary sidebar links (Home/Detect/Batch/Fact Check/History/Model)
  expect(within(header).queryByRole('navigation', { name: 'Primary navigation' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'Detect' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'Batch' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'Fact Check' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'History' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'Model' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'Login' })).not.toBeInTheDocument();
  expect(within(header).queryByRole('link', { name: 'Register' })).not.toBeInTheDocument();

  // Header shows API badge, Profile Dropdown trigger with user name, and Logout button
  expect(within(header).getByText('API Connected')).toBeInTheDocument();
  expect(within(header).getByText(expectedName)).toBeInTheDocument();
  expect(
    within(header).getByRole('button', { name: new RegExp(`Account menu for ${expectedName}`, 'i') }),
  ).toBeInTheDocument();
  expect(within(header).getByRole('button', { name: /Logout/i })).toBeInTheDocument();

  const sidebar = screen.getByLabelText('Workspace sidebar');
  expect(sidebar).toBeInTheDocument();
  expect(within(sidebar).getByRole('link', { name: 'Overview' })).toBeInTheDocument();
  expect(within(sidebar).getByRole('link', { name: 'Detection Workspace' })).toBeInTheDocument();
  expect(within(sidebar).getByRole('link', { name: 'Batch Analysis' })).toBeInTheDocument();
  expect(within(sidebar).getByRole('link', { name: 'Fact Check' })).toBeInTheDocument();
  expect(within(sidebar).getByRole('link', { name: 'Analysis History' })).toBeInTheDocument();
  expect(within(sidebar).getByRole('link', { name: 'Model Card & Metrics' })).toBeInTheDocument();
  expect(within(sidebar).getByRole('link', { name: 'Profile' })).toBeInTheDocument();
}

describe('Authenticated Navigation & Sidebar Visibility', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    vi.mocked(apiClient.fetchHealth).mockResolvedValue(MOCK_HEALTH);
    vi.mocked(apiClient.fetchHistory).mockResolvedValue(EMPTY_HISTORY);
    vi.mocked(apiClient.fetchModelInfo).mockResolvedValue(MOCK_MODEL_INFO);
    vi.mocked(apiClient.logoutUser).mockResolvedValue({ logged_out: true, message: 'Logged out.' });
  });

  it('hides sidebar and authenticated links on /login and /register when logged out', async () => {
    window.history.pushState({}, '', '/login');
    const { unmount } = render(<App />);

    expect(await screen.findByText('Sign In to VeriScope AI')).toBeInTheDocument();
    assertLoggedOutNavbar();
    unmount();

    window.history.pushState({}, '', '/register');
    render(<App />);
    expect(await screen.findByText('Create Your Account')).toBeInTheDocument();
    assertLoggedOutNavbar();
  });

  it('shows authenticated navigation and sidebar after login across /dashboard, /history, /profile, and removes them on logout', async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.loginUser).mockResolvedValue(SAMPLE_AUTH);
    vi.mocked(apiClient.fetchCurrentUser).mockResolvedValue(SAMPLE_USER);

    window.history.pushState({}, '', '/login');
    render(<App />);

    expect(await screen.findByText('Sign In to VeriScope AI')).toBeInTheDocument();
    assertLoggedOutNavbar();

    await user.type(screen.getByLabelText('Email Address'), 'alex.rivera@example.com');
    await user.type(screen.getByLabelText('Password'), 'StrongPassword123');
    await user.click(screen.getByRole('button', { name: /Sign In/i }));

    // Scenario 3 & 4: Redirected to /dashboard with authenticated nav + sidebar
    expect(await screen.findByRole('heading', { name: /Detection Workspace/i })).toBeInTheDocument();
    assertAuthenticatedNavAndSidebar('Alex Rivera');

    // Scenario 5: Navigate to /history via sidebar (single source of workspace nav)
    await user.click(within(screen.getByLabelText('Workspace sidebar')).getByRole('link', { name: 'Analysis History' }));
    expect(await screen.findByRole('heading', { name: /Analysis History/i })).toBeInTheDocument();
    assertAuthenticatedNavAndSidebar('Alex Rivera');

    // Scenario 6: Open Profile Dropdown and inspect all 6 items, then navigate to Profile
    const menuTrigger = screen.getByRole('button', { name: /Account menu for Alex Rivera/i });
    await user.click(menuTrigger);
    const dropdown = screen.getByRole('menu', { name: 'Profile actions' });
    expect(within(dropdown).getByRole('menuitem', { name: 'My Profile' })).toBeInTheDocument();
    expect(within(dropdown).getByRole('menuitem', { name: 'Edit Profile' })).toBeInTheDocument();
    expect(within(dropdown).getByRole('menuitem', { name: 'Account Settings' })).toBeInTheDocument();
    expect(within(dropdown).getByRole('menuitem', { name: 'Change Password' })).toBeInTheDocument();
    expect(within(dropdown).getByRole('menuitem', { name: 'Help & Support' })).toBeInTheDocument();
    expect(within(dropdown).getByRole('menuitem', { name: 'Logout' })).toBeInTheDocument();

    await user.click(within(dropdown).getByRole('menuitem', { name: 'My Profile' }));
    expect(await screen.findByRole('heading', { name: /Your Profile/i })).toBeInTheDocument();
    assertAuthenticatedNavAndSidebar('Alex Rivera');

    // Scenario 7: Click Logout -> sidebar and auth nav vanish immediately
    await user.click(screen.getByRole('button', { name: /Logout/i }));
    expect(await screen.findByText('Sign In to VeriScope AI')).toBeInTheDocument();
    await waitFor(() => {
      assertLoggedOutNavbar();
    });
  });

  it('handles refresh while logged out and avoids flashing authenticated nav while restoring a logged-in session', async () => {
    // Scenario 8: Refresh while logged out
    window.history.pushState({}, '', '/dashboard');
    const { unmount } = render(<App />);
    expect(await screen.findByRole('heading', { name: /Detection Workspace/i })).toBeInTheDocument();
    assertLoggedOutNavbar();
    unmount();

    // Scenario 9: Refresh while logged in (async token validation)
    window.localStorage.setItem(apiClient.AUTH_TOKEN_STORAGE_KEY, 'stored.jwt.token');
    let resolveAuth!: (u: UserProfile) => void;
    vi.mocked(apiClient.fetchCurrentUser).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveAuth = resolve;
        }),
    );

    window.history.pushState({}, '', '/dashboard');
    render(<App />);

    // While restoring auth, do NOT show sidebar or authenticated links prematurely
    expect(screen.queryByLabelText('Workspace sidebar')).not.toBeInTheDocument();
    const navDuringLoad = screen.getByRole('navigation', { name: 'Primary navigation' });
    expect(within(navDuringLoad).queryByRole('link', { name: 'History' })).not.toBeInTheDocument();

    resolveAuth(SAMPLE_USER);

    await waitFor(() => {
      assertAuthenticatedNavAndSidebar('Alex Rivera');
    });
  });
});
