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
    analyzeFactCheck: vi.fn(),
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
    expect(
      await screen.findByRole('heading', { name: /Detection Workspace/i }, { timeout: 5000 }),
    ).toBeInTheDocument();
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

  it('defaults abstention cutoff to 0.60, shows vocabulary coverage warnings, and navigates to Fact Check without auto-submitting', async () => {
    const user = userEvent.setup();
    window.history.pushState({}, '', '/dashboard');

    const seawaterStatement =
      'Scientists have confirmed that drinking ordinary seawater provides more hydration than drinking fresh water.';

    const mockSeawaterAbstained: PredictionResponse = {
      status: 'abstained',
      prediction: 'UNCERTAIN',
      probabilities: { TRUE: 0.5779, FALSE: 0.4221 },
      confidence: 0.5779,
      abstained: true,
      abstention_reason:
        'Model confidence (0.5779) is below the configured abstention threshold (0.6000); raw lean was TRUE.',
      explanation: {
        available: true,
        status: 'included',
        reason: null,
        cleaned_statement: seawaterStatement.toLowerCase(),
        intercept: -0.1558,
        decision_score: 0.3141,
        active_feature_count: 12,
        low_influence_feature_count: 5,
        positive_contributions: [
          { term: 'than', tfidf_weight: 0.124, coefficient: 2.023, contribution: 0.2512, direction: 'TRUE' },
        ],
        negative_contributions: [
          { term: 'drinking', tfidf_weight: 0.532, coefficient: -0.16, contribution: -0.0849, direction: 'FALSE' },
        ],
        summary: 'Model abstained under 0.60 default threshold.',
        limitation_notice: 'Statistical n-gram correlation only.',
        vocabulary_coverage: {
          total_tokens: 13,
          meaningful_tokens: 9,
          in_vocabulary_tokens: 7,
          oov_terms: ['seawater', 'hydration'],
          oov_count: 2,
          coverage_ratio: 0.7778,
          is_low_coverage: true,
          coverage_level: 'limited',
          notice:
            '7 of 9 meaningful terms (78%) appear in the frozen LIAR vocabulary. Unrecognized terms reduce what the text classifier can evaluate; not every out-of-vocabulary word is critical, and unseen terms are NOT evidence that a statement is false or true.',
        },
      },
      model_version: '1.0.0-logreg-c0.5-balanced',
      disclaimer: 'Statistical ML prediction only.',
      error: null,
    };

    vi.mocked(apiClient.predictStatement).mockResolvedValueOnce(mockSeawaterAbstained);

    render(<App />);

    const cutoffSelect = (await screen.findByLabelText(/Abstention cutoff/i)) as HTMLSelectElement;
    expect(cutoffSelect.value).toBe('0.6');
    expect(
      screen.getByText(
        /ML-based linguistic pattern prediction using the trained LIAR dataset\. This prediction is not independent factual verification\./i,
      ),
    ).toBeInTheDocument();

    const textarea = screen.getByLabelText(/Statement or Claim/i);
    await user.type(textarea, seawaterStatement);
    await user.click(screen.getByRole('button', { name: /Analyze Statement/i }));

    expect(apiClient.predictStatement).toHaveBeenCalledWith({
      statement: seawaterStatement,
      include_explanation: true,
      abstention_threshold: 0.6,
    });

    expect(await screen.findByText('UNCERTAIN (Abstained)')).toBeInTheDocument();
    expect(screen.getByText(/LIAR Vocabulary Coverage/i)).toBeInTheDocument();
    expect(screen.getByText(/77\.8% \(7\/9 meaningful tokens\)/i)).toBeInTheDocument();
    expect(screen.getByText('seawater')).toBeInTheDocument();
    expect(screen.getByText('hydration')).toBeInTheDocument();
    expect(screen.getByText(/Vocabulary Coverage Warning:/i)).toBeInTheDocument();

    const verifyButton = screen.getByRole('button', { name: /Verify with Evidence/i });
    await user.click(verifyButton);

    expect(
      await screen.findByRole('heading', { name: /Fact-Checking & Evidence Workspace/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Evidence-based assessment using retrieved sources and claim-level analysis\./i),
    ).toBeInTheDocument();
    const fcTextarea = screen.getByLabelText(/Claim or Article Excerpt/i) as HTMLTextAreaElement;
    expect(fcTextarea.value).toBe(seawaterStatement);
    expect(apiClient.analyzeFactCheck).not.toHaveBeenCalled();
  });

  it('shows Verify with Evidence for borderline (<65%) and high-OOV predictions, but omits it for high-confidence high-coverage predictions', async () => {
    const user = userEvent.setup();
    window.history.pushState({}, '', '/dashboard');

    const borderlineTrue: PredictionResponse = {
      ...MOCK_TRUE_PREDICTION,
      probabilities: { TRUE: 0.62, FALSE: 0.38 },
      confidence: 0.62,
      explanation: {
        ...MOCK_TRUE_PREDICTION.explanation,
        vocabulary_coverage: {
          total_tokens: 8,
          meaningful_tokens: 6,
          in_vocabulary_tokens: 6,
          oov_terms: [],
          oov_count: 0,
          coverage_ratio: 1,
          is_low_coverage: false,
          coverage_level: 'high',
          notice: 'All 6 meaningful terms appear in the LIAR vocabulary.',
        },
      },
    };
    const highConfOov: PredictionResponse = {
      ...MOCK_TRUE_PREDICTION,
      probabilities: { TRUE: 0.72, FALSE: 0.28 },
      confidence: 0.72,
      explanation: {
        ...MOCK_TRUE_PREDICTION.explanation,
        vocabulary_coverage: {
          total_tokens: 10,
          meaningful_tokens: 7,
          in_vocabulary_tokens: 4,
          oov_terms: ['chlorophyll', 'osmosis', 'mitochondria'],
          oov_count: 3,
          coverage_ratio: 0.5714,
          is_low_coverage: true,
          coverage_level: 'low',
          notice: '4 of 7 meaningful terms appear in the LIAR vocabulary.',
        },
      },
    };
    const highConfPolitical: PredictionResponse = {
      ...MOCK_TRUE_PREDICTION,
      probabilities: { TRUE: 0.81, FALSE: 0.19 },
      confidence: 0.81,
      explanation: {
        ...MOCK_TRUE_PREDICTION.explanation,
        vocabulary_coverage: {
          total_tokens: 12,
          meaningful_tokens: 9,
          in_vocabulary_tokens: 9,
          oov_terms: [],
          oov_count: 0,
          coverage_ratio: 1,
          is_low_coverage: false,
          coverage_level: 'high',
          notice: 'All 9 meaningful terms appear in the LIAR vocabulary.',
        },
      },
    };

    vi.mocked(apiClient.predictStatement)
      .mockResolvedValueOnce(borderlineTrue)
      .mockResolvedValueOnce(highConfOov)
      .mockResolvedValueOnce(highConfPolitical);

    render(<App />);
    const textarea = await screen.findByLabelText(/Statement or Claim/i);
    await user.type(textarea, 'Test claim');

    // Borderline 62% classified -> Verify with Evidence shown
    await user.click(screen.getByRole('button', { name: /Analyze Statement/i }));
    expect(await screen.findByRole('button', { name: /Verify with Evidence/i })).toBeInTheDocument();

    // High confidence 72% with low OOV coverage -> Verify with Evidence shown
    await user.click(screen.getByRole('button', { name: /Analyze Statement/i }));
    expect(await screen.findByRole('button', { name: /Verify with Evidence/i })).toBeInTheDocument();

    // High confidence 81% + high coverage -> Verify with Evidence hidden
    await user.click(screen.getByRole('button', { name: /Analyze Statement/i }));
    expect(await screen.findByText('81.0%')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Verify with Evidence/i })).not.toBeInTheDocument();
  });
});
