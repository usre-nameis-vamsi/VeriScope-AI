import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import * as apiClient from '../api/client';
import App from '../App';
import type {
  BatchPredictResponse,
  HealthResponse,
  ModelInfoResponse,
  PredictionResponse,
} from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    fetchHealth: vi.fn(),
    predictStatement: vi.fn(),
    predictBatch: vi.fn(),
    fetchModelInfo: vi.fn(),
  };
});

const MOCK_HEALTH: HealthResponse = {
  status: 'healthy',
  app_name: 'VeriScope AI API',
  app_version: '1.0.0',
  model_loaded: true,
  model_version: '1.0.0-logreg-c0.5-balanced',
  disclaimer: 'Statistical ML prediction only.',
};

const MOCK_TRUE_PREDICTION: PredictionResponse = {
  status: 'classified',
  prediction: 'TRUE',
  probabilities: { TRUE: 0.7167, FALSE: 0.2833 },
  confidence: 0.7167,
  abstained: false,
  abstention_reason: null,
  explanation: {
    available: true,
    status: 'included',
    reason: null,
    cleaned_statement: 'more than 50 percent of voters agreed.',
    intercept: -0.1558,
    decision_score: 0.9282,
    active_feature_count: 12,
    low_influence_feature_count: 4,
    positive_contributions: [
      { term: 'than', tfidf_weight: 0.1, coefficient: 2.02, contribution: 0.202, direction: 'TRUE' },
      { term: 'percent', tfidf_weight: 0.1, coefficient: 1.73, contribution: 0.173, direction: 'TRUE' },
    ],
    negative_contributions: [
      { term: 'obama', tfidf_weight: 0.1, coefficient: -1.36, contribution: -0.136, direction: 'FALSE' },
    ],
    summary: 'Model predicted TRUE (71.7% confidence).',
    limitation_notice: 'Statistical n-gram correlation only; not factual verification.',
  },
  model_version: '1.0.0-logreg-c0.5-balanced',
  disclaimer: 'Predictions reflect LIAR patterns and do NOT verify factual truth.',
  error: null,
};

const MOCK_ABSTAINED_PREDICTION: PredictionResponse = {
  status: 'abstained',
  prediction: 'UNCERTAIN',
  probabilities: { TRUE: 0.51, FALSE: 0.49 },
  confidence: 0.51,
  abstained: true,
  abstention_reason: 'Model confidence (0.5100) is below the configured abstention threshold (0.8500).',
  explanation: {
    available: true,
    status: 'included',
    reason: null,
    cleaned_statement: 'some ambiguous political claim',
    intercept: -0.1558,
    decision_score: 0.04,
    active_feature_count: 3,
    low_influence_feature_count: 2,
    positive_contributions: [],
    negative_contributions: [],
    summary: 'Model abstained due to low confidence.',
    limitation_notice: 'Statistical n-gram correlation only.',
  },
  model_version: '1.0.0-logreg-c0.5-balanced',
  disclaimer: 'Predictions reflect LIAR patterns and do NOT verify factual truth.',
  error: null,
};

const MOCK_MODEL_INFO: ModelInfoResponse = {
  model_name: 'logreg_c0.5_balanced_sub',
  model_version: '1.0.0-logreg-c0.5-balanced',
  algorithm: 'LogisticRegression',
  dataset_name: 'LIAR (ACL 2017, Reconstructed Clean Splits)',
  dataset_splits: {
    train: { n_samples: 10231, class_counts: { TRUE: 5756, FALSE: 4475 } },
    validation: { n_samples: 1284, class_counts: { TRUE: 668, FALSE: 616 } },
    test: { n_samples: 1283, class_counts: { TRUE: 727, FALSE: 556 } },
  },
  binary_classification_mapping: {
    TRUE: ['true', 'mostly-true', 'half-true'],
    FALSE: ['barely-true', 'false', 'pants-fire'],
  },
  tfidf_configuration: {
    ngram_range: [1, 2],
    min_df: 2,
    max_df: 0.95,
    max_features: 25000,
    sublinear_tf: true,
    stop_words_mode: 'none',
    token_pattern: '(?u)\\b[a-zA-Z0-9][a-zA-Z0-9\'-]*\\b',
  },
  validation_metrics: {
    selection_split: 'validation_clean.csv (n=1,284)',
    selected_logistic_regression: {
      name: 'logreg_c0.5_balanced_sub',
      hyperparameters: { C: 0.5, class_weight: 'balanced' },
      metrics: {
        n_samples: 1284,
        accuracy: 0.6231,
        precision: 0.6381,
        recall: 0.6362,
        f1_positive: 0.6372,
        macro_f1: 0.6225,
        weighted_f1: 0.6231,
        roc_auc: 0.6756,
        per_class: {
          FALSE: { precision: 0.6068, recall: 0.6088, f1: 0.6078, support: 616 },
          TRUE: { precision: 0.6381, recall: 0.6362, f1: 0.6372, support: 668 },
        },
        confusion_matrix: [
          [375, 241],
          [243, 425],
        ],
      },
    },
    comparison_linear_svm: {
      name: 'linsvc_c0.1_balanced_sub',
      C: 0.1,
      class_weight: 'balanced',
      metrics: {
        n_samples: 1284,
        accuracy: 0.6184,
        precision: 0.6317,
        recall: 0.6392,
        f1_positive: 0.6354,
        macro_f1: 0.6175,
        weighted_f1: 0.6183,
        roc_auc: 0.6728,
        per_class: {
          FALSE: { precision: 0.6036, recall: 0.5958, f1: 0.5997, support: 616 },
          TRUE: { precision: 0.6317, recall: 0.6392, f1: 0.6354, support: 668 },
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
    evaluation_note: 'Evaluated once on held-out test_clean.csv (n=1,283).',
  },
  known_limitations: ['Trained exclusively on short LIAR political claims.'],
  production_validated: false,
  readiness_status: {
    production_validated: false,
    recommended_default_abstention_threshold: 0.55,
    status: 'research_baseline_integration_ready',
    note: 'Not production-validated; research baseline.',
  },
  disclaimer: 'Statistical ML prediction only.',
};

describe('VeriScope AI Frontend', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.history.pushState({}, '', '/');
    vi.mocked(apiClient.fetchHealth).mockResolvedValue(MOCK_HEALTH);
  });

  it('renders landing page and navigates to Detection Workspace', async () => {
    const user = userEvent.setup();
    render(<App />);

    expect(
      await screen.findByRole('heading', {
        level: 1,
        name: /Intelligent Fake News & Misinformation Detection Platform/i,
      }),
    ).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Analyze a Statement/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Explore the Technology/i })).toBeInTheDocument();

    await user.click(screen.getByRole('link', { name: /Analyze a Statement/i }));
    expect(await screen.findByRole('heading', { name: /Detection Workspace/i })).toBeInTheDocument();
  });

  it('validates empty statements without calling API', async () => {
    const user = userEvent.setup();
    window.history.pushState({}, '', '/dashboard');
    render(<App />);

    await user.click(await screen.findByRole('button', { name: /Analyze Statement/i }));
    expect(
      screen.getByText(/Please enter a non-empty statement or claim before analyzing/i),
    ).toBeInTheDocument();
    expect(apiClient.predictStatement).not.toHaveBeenCalled();
  });

  it('shows loading state, renders TRUE prediction and explanation', async () => {
    const user = userEvent.setup();
    window.history.pushState({}, '', '/dashboard');

    let resolvePromise!: (value: PredictionResponse) => void;
    vi.mocked(apiClient.predictStatement).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePromise = resolve;
        }),
    );

    render(<App />);
    const textarea = await screen.findByLabelText(/Statement or Claim/i);
    await user.type(textarea, 'More than 50 percent of voters agreed.');
    await user.click(screen.getByRole('button', { name: /Analyze Statement/i }));

    expect(screen.getByRole('button', { name: /Analyzing\.\.\./i })).toBeDisabled();
    expect(screen.getByRole('status', { name: /Analyzing statement via FastAPI/i })).toBeInTheDocument();

    resolvePromise(MOCK_TRUE_PREDICTION);

    expect(await screen.findByText('TRUE (Model Pattern)')).toBeInTheDocument();
    expect(screen.getByText('71.7%')).toBeInTheDocument();
    expect(screen.getByText(/Features Supporting TRUE/i)).toBeInTheDocument();
    expect(screen.getByText(/Features Supporting FALSE/i)).toBeInTheDocument();
    expect(screen.getByText('than')).toBeInTheDocument();
    expect(screen.getByText('obama')).toBeInTheDocument();
  });

  it('renders abstention state and API errors cleanly', async () => {
    const user = userEvent.setup();
    window.history.pushState({}, '', '/dashboard');
    vi.mocked(apiClient.predictStatement).mockResolvedValueOnce(MOCK_ABSTAINED_PREDICTION);

    render(<App />);
    const textarea = await screen.findByLabelText(/Statement or Claim/i);
    await user.type(textarea, 'Some ambiguous statement');
    await user.click(screen.getByRole('button', { name: /Analyze Statement/i }));

    expect(await screen.findByText('UNCERTAIN (Abstained)')).toBeInTheDocument();
    expect(screen.getByText(/Abstention Notice:/i)).toBeInTheDocument();

    vi.mocked(apiClient.predictStatement).mockRejectedValueOnce(
      new apiClient.ApiClientError('Cannot reach backend', {
        code: 'BACKEND_UNAVAILABLE',
        isNetworkError: true,
      }),
    );
    await user.click(screen.getByRole('button', { name: /Analyze Statement/i }));
    expect(await screen.findByText(/API Request Failed/i)).toBeInTheDocument();
    expect(screen.getByText(/Cannot reach backend/i)).toBeInTheDocument();
  });

  it('validates batch inputs and renders indexed batch responses', async () => {
    const user = userEvent.setup();
    window.history.pushState({}, '', '/batch');

    const mockBatch: BatchPredictResponse = {
      total_requested: 2,
      classified_count: 1,
      abstained_count: 0,
      invalid_count: 1,
      model_version: '1.0.0-logreg-c0.5-balanced',
      results: [
        { index: 0, result: MOCK_TRUE_PREDICTION },
        {
          index: 1,
          result: {
            ...MOCK_TRUE_PREDICTION,
            status: 'invalid_input',
            prediction: null,
            probabilities: null,
            confidence: null,
            error: { code: 'EMPTY_INPUT', message: 'Statement cannot be empty.' },
          },
        },
      ],
      disclaimer: 'Statistical ML prediction only.',
    };
    vi.mocked(apiClient.predictBatch).mockResolvedValueOnce(mockBatch);

    render(<App />);

    // Empty batch rejected client-side
    await user.click(await screen.findByRole('button', { name: /Run Batch Analysis/i }));
    expect(
      screen.getByText(/Enter at least one non-empty statement in the batch/i),
    ).toBeInTheDocument();

    // Fill first input, leave second blank to test mixed batch rendering
    const firstInput = screen.getByLabelText('Batch statement 1');
    await user.type(firstInput, 'More than 50 percent of voters agreed.');
    await user.click(screen.getByRole('button', { name: /Run Batch Analysis/i }));

    expect(await screen.findByRole('region', { name: /Batch results/i })).toBeInTheDocument();
    expect(screen.getAllByText('#1')).toHaveLength(2);
    expect(screen.getAllByText('#2')).toHaveLength(2);
    expect(screen.getByText('Invalid Item')).toBeInTheDocument();
    expect(screen.getByText(/EMPTY_INPUT/i)).toBeInTheDocument();
  });

  it('fetches and renders Model Information with separated validation and test metrics', async () => {
    window.history.pushState({}, '', '/model');
    vi.mocked(apiClient.fetchModelInfo).mockResolvedValueOnce(MOCK_MODEL_INFO);

    render(<App />);

    expect(await screen.findByText('logreg_c0.5_balanced_sub')).toBeInTheDocument();
    expect(screen.getByText('Research Baseline (Not Production-Validated)')).toBeInTheDocument();
    expect(screen.getByText(/Validation Metrics \(Model Selection Split\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Frozen Held-Out Test Metrics \(Single Evaluation\)/i)).toBeInTheDocument();
    expect(screen.getByText('63.76%')).toBeInTheDocument();
    expect(screen.getByText('63.32%')).toBeInTheDocument();
  });
});
