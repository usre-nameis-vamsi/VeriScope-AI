import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { AuthProvider } from '../context/AuthContext';
import { FactCheckPage } from '../pages/FactCheckPage';
import * as apiClient from '../api/client';
import type {
  DeleteFactCheckReportResponse,
  FactCheckHistoryListResponse,
  FactCheckReportResponse,
  UserProfile,
} from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    fetchCurrentUser: vi.fn(),
    analyzeFactCheck: vi.fn(),
    fetchFactCheckHistory: vi.fn(),
    fetchFactCheckReport: vi.fn(),
    deleteFactCheckReport: vi.fn(),
  };
});

const SAMPLE_USER: UserProfile = {
  id: 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa',
  full_name: 'Alex Rivera',
  email: 'alex@example.com',
  is_active: true,
  created_at: '2026-06-01T10:00:00Z',
  updated_at: '2026-06-01T10:00:00Z',
};

const SAMPLE_REPORT: FactCheckReportResponse = {
  report_id: '44444444-4444-4444-4444-444444444444',
  user_id: SAMPLE_USER.id,
  persisted: true,
  persistence_notice: null,
  input_text: 'The state education budget increased by 4 percent this fiscal year.',
  overall_verdict: 'MIXED_EVIDENCE',
  summary: 'Retrieved sources provide conflicting evidence across extracted claims.',
  provider_name: 'mock',
  provider_is_mock: true,
  provider_status: 'ok',
  ml_linguistic_assessment: {
    status: 'classified',
    prediction: 'TRUE',
    probabilities: { TRUE: 0.68, FALSE: 0.32 },
    confidence: 0.68,
    abstained: false,
    model_version: '1.0.0-logreg-c0.5-balanced',
    separation_notice: 'Measures LIAR wording patterns only — independent of external evidence.',
  },
  claims: [
    {
      claim_id: '55555555-5555-5555-5555-555555555555',
      claim_index: 0,
      original_text: 'The state education budget increased by 4 percent this fiscal year.',
      cleaned_claim: 'The state education budget increased by 4 percent this fiscal year.',
      search_query: 'state education budget increased 4 percent fiscal year',
      verdict: 'MIXED_EVIDENCE',
      explanation: 'Retrieved 1 supporting and 1 contradicting direct source(s).',
      evidence_coverage: 'Conflicting multi-source evidence',
      supporting_evidence: [
        {
          id: 'ev-1',
          claim_id: '55555555-5555-5555-5555-555555555555',
          title: 'State Fiscal Office Summary',
          publisher: 'State Fiscal Office',
          publisher_domain: 'fiscal.state.gov',
          normalized_domain: 'fiscal.state.gov',
          url: 'https://fiscal.state.gov/records/supporting',
          excerpt: 'Confirmed budget documents show a 4 percent increase.',
          publication_date: '2025-07-01',
          author: null,
          retrieved_at: '2026-12-19T12:00:00Z',
          classification: 'SUPPORTING',
          directness: 'direct',
          classification_reason: 'Corroborates the 4 percent increase.',
          relevance_score: 0.88,
          source_tier: 'primary',
          official_status: 'official_primary_record',
          source_quality_level: 'high_provenance',
          source_quality_rationale: 'Official government domain (fiscal.state.gov); publication date present.',
          metadata_completeness: 'partial',
          is_syndicated_duplicate: false,
          independence_note: null,
          is_mock: true,
          source_metadata: {},
        },
      ],
      contradicting_evidence: [
        {
          id: 'ev-2',
          claim_id: '55555555-5555-5555-5555-555555555555',
          title: 'Fiscal Watchdog Analysis',
          publisher: 'Fiscal Watchdog',
          publisher_domain: 'www.fiscalwatchdog.org',
          normalized_domain: 'fiscalwatchdog.org',
          url: 'https://www.fiscalwatchdog.org/records/contradicting',
          excerpt: 'Inflation-adjusted funding decreased by 2 percent.',
          publication_date: null,
          author: 'Alex Analyst',
          retrieved_at: '2026-12-19T12:00:00Z',
          classification: 'CONTRADICTING',
          directness: 'direct',
          classification_reason: 'Reports conflicting numeric figure (-2%).',
          relevance_score: 0.86,
          source_tier: 'secondary',
          official_status: 'general_web',
          source_quality_level: 'standard_provenance',
          source_quality_rationale: 'General web source (fiscalwatchdog.org); publication date unavailable.',
          metadata_completeness: 'partial',
          is_syndicated_duplicate: false,
          independence_note: null,
          is_mock: true,
          source_metadata: {},
        },
      ],
      neutral_evidence: [],
      insufficient_evidence: [],
      total_source_count: 2,
      unique_publisher_count: 2,
      primary_source_count: 1,
      secondary_source_count: 1,
      syndicated_duplicate_count: 0,
      citations: [],
      limitations: ['Snippet comparison only.'],
    },
  ],
  limitations: ['Simulated mock search provider active.'],
  created_at: '2026-12-19T12:00:00Z',
  disclaimer: 'Automated evidence research disclaimer.',
};

const SAMPLE_HISTORY: FactCheckHistoryListResponse = {
  items: [
    {
      id: '44444444-4444-4444-4444-444444444444',
      user_id: SAMPLE_USER.id,
      input_text: 'The state education budget increased by 4 percent this fiscal year.',
      overall_verdict: 'MIXED_EVIDENCE',
      summary: 'Conflicting evidence.',
      provider_name: 'mock',
      provider_is_mock: true,
      claim_count: 1,
      created_at: '2026-12-19T12:00:00Z',
    },
  ],
  total: 1,
  page: 1,
  page_size: 10,
  total_pages: 1,
};

describe('FactCheckPage', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
  });

  it('validates empty input, shows loading state, renders evidence categories, source links, and separate ML panel', async () => {
    const user = userEvent.setup();
    let resolveAnalyze!: (value: FactCheckReportResponse) => void;
    vi.mocked(apiClient.analyzeFactCheck).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveAnalyze = resolve;
        }),
    );

    render(
      <MemoryRouter>
        <AuthProvider>
          <FactCheckPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));
    expect(
      await screen.findByText(/Please enter a statement or article excerpt to fact-check/i),
    ).toBeInTheDocument();

    await user.type(
      screen.getByLabelText(/Claim or Article Excerpt/i),
      'The state education budget increased by 4 percent this fiscal year.',
    );
    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));

    expect(screen.getByRole('status', { name: /Retrieving external evidence/i })).toBeInTheDocument();

    resolveAnalyze(SAMPLE_REPORT);

    expect(await screen.findByText('External Evidence Assessment')).toBeInTheDocument();
    expect(screen.getByText('Simulated Mock Evidence Provider Active')).toBeInTheDocument();
    expect(screen.getByText('Primary Sources')).toBeInTheDocument();
    expect(screen.getByText('Secondary Sources')).toBeInTheDocument();
    expect(screen.getByText('Unique Publishers: 2')).toBeInTheDocument();
    expect(screen.getByText('Total Sources: 2')).toBeInTheDocument();
    expect(screen.getByText('SUPPORTING')).toBeInTheDocument();
    expect(screen.getByText('CONTRADICTING')).toBeInTheDocument();
    expect(screen.getByText('Official Primary Record')).toBeInTheDocument();
    expect(screen.getByText(/Why Supporting:/i)).toBeInTheDocument();
    expect(screen.getByText(/Why Contradicting:/i)).toBeInTheDocument();
    expect(
      screen.getByText(/Official government domain \(fiscal\.state\.gov\)/i),
    ).toBeInTheDocument();

    const supLink = screen.getByRole('link', { name: /State Fiscal Office Summary/i });
    expect(supLink).toHaveAttribute('href', 'https://fiscal.state.gov/records/supporting');
    expect(supLink).toHaveAttribute('target', '_blank');
    expect(supLink).toHaveAttribute('rel', 'noopener noreferrer');

    const mlAside = screen.getByLabelText('Separate ML linguistic assessment');
    expect(within(mlAside).getByText('Separate ML Linguistic Baseline')).toBeInTheDocument();
    expect(within(mlAside).getByText('TRUE')).toBeInTheDocument();
  });

  it('surfaces API errors cleanly', async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.analyzeFactCheck).mockRejectedValue({
      message: 'Rate limit exceeded.',
      code: 'HTTP_429',
    });

    render(
      <MemoryRouter>
        <AuthProvider>
          <FactCheckPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    await user.type(screen.getByLabelText(/Claim or Article Excerpt/i), 'Test claim text.');
    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));

    expect(await screen.findByText('Fact-Check Request Failed')).toBeInTheDocument();
    expect(screen.getByText('Rate limit exceeded.')).toBeInTheDocument();
  });

  it('loads authenticated fact-check history, opens saved report, and deletes with confirmation', async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(apiClient.AUTH_TOKEN_STORAGE_KEY, 'jwt.token');
    vi.mocked(apiClient.fetchCurrentUser).mockResolvedValue(SAMPLE_USER);
    vi.mocked(apiClient.fetchFactCheckHistory).mockResolvedValue(SAMPLE_HISTORY);
    vi.mocked(apiClient.fetchFactCheckReport).mockResolvedValue(SAMPLE_REPORT);
    const delRes: DeleteFactCheckReportResponse = {
      deleted: true,
      report_id: SAMPLE_HISTORY.items[0].id,
      deletion_policy: 'cascade_delete_claims_evidence_assessments',
    };
    vi.mocked(apiClient.deleteFactCheckReport).mockResolvedValue(delRes);

    render(
      <MemoryRouter>
        <AuthProvider>
          <FactCheckPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    const historySection = await screen.findByLabelText('Saved fact-check reports');
    expect(
      await within(historySection).findByText(
        'The state education budget increased by 4 percent this fiscal year.',
      ),
    ).toBeInTheDocument();

    await user.click(within(historySection).getByRole('button', { name: /Open Report/i }));
    expect(await screen.findByText('External Evidence Assessment')).toBeInTheDocument();

    await user.click(
      within(historySection).getByRole('button', {
        name: `Delete report ${SAMPLE_HISTORY.items[0].id}`,
      }),
    );
    await user.click(within(historySection).getByRole('button', { name: 'Confirm' }));

    await waitFor(() => {
      expect(apiClient.deleteFactCheckReport).toHaveBeenCalledWith(SAMPLE_HISTORY.items[0].id);
    });
  });

  it('displays relevant primary-source coverage honestly when no relevant primary source exists', async () => {
    const user = userEvent.setup();
    const noPrimaryReport: FactCheckReportResponse = {
      ...SAMPLE_REPORT,
      claims: [
        {
          ...SAMPLE_REPORT.claims[0],
          supporting_evidence: [],
          contradicting_evidence: [SAMPLE_REPORT.claims[0].contradicting_evidence[0]],
          primary_source_count: 0,
          relevant_primary_source_count: 0,
          secondary_source_count: 1,
          primary_source_status: 'no_primary_found',
          primary_source_coverage_note:
            'No relevant primary source (official record or original research) was found for this claim; assessment relies on secondary reporting only without altering the verdict.',
        },
      ],
    };
    vi.mocked(apiClient.analyzeFactCheck).mockResolvedValue(noPrimaryReport);

    render(
      <MemoryRouter>
        <AuthProvider>
          <FactCheckPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    await user.type(
      screen.getByLabelText(/Claim or Article Excerpt/i),
      'Test claim lacking primary records.',
    );
    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));

    expect(await screen.findByText(/Primary: 0 \(0 relevant\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Primary-Source Coverage:/i)).toBeInTheDocument();
    expect(
      screen.getByText(/No relevant primary source \(official record or original research\) was found/i),
    ).toBeInTheDocument();
  });
});
