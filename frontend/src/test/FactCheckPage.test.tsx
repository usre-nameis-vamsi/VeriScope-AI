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

  it('renders Phase 8.3 evidence strength, disagreements, compound components, temporal context, and insufficient-vs-contradicted notice', async () => {
    const user = userEvent.setup();
    const phase83Report: FactCheckReportResponse = {
      ...SAMPLE_REPORT,
      overall_verdict: 'MIXED_EVIDENCE',
      claims: [
        {
          ...SAMPLE_REPORT.claims[0],
          evidence_strength: 'weak',
          evidence_strength_rationale:
            'Weak / contested evidence: retrieved sources or sub-components actively conflict.',
          disagreement_summary: {
            has_conflict: true,
            conflict_type: 'stance_conflict',
            supporting_independent_publishers: 1,
            contradicting_independent_publishers: 1,
            primary_supporting_count: 1,
            primary_contradicting_count: 0,
            summary: 'Primary record supports Component 1 while secondary reporting conflicts on Component 2.',
            disagreement_points: ['Component conflict identified.'],
          },
          temporal_assessment: {
            is_time_sensitive: true,
            is_historical_fixed_event: false,
            temporal_status: 'mixed_temporal_evidence',
            reference_year: 2026,
            newest_evidence_year: 2026,
            oldest_evidence_year: 2020,
            outdated_evidence_count: 1,
            undated_evidence_count: 0,
            summary: 'Time-sensitive claim: retrieved 1 recent source alongside 1 older source.',
          },
          component_assessments: [
            {
              component_index: 0,
              component_text: 'Component one is supported.',
              verdict: 'SUPPORTED',
              explanation: 'Component 1 supported by 1 source(s).',
              supporting_sources: ['State Fiscal Office (fiscal.state.gov)'],
              contradicting_sources: [],
            },
            {
              component_index: 1,
              component_text: 'Component two is contradicted.',
              verdict: 'CONTRADICTED',
              explanation: 'Component 2 contradicted by 1 source(s).',
              supporting_sources: [],
              contradicting_sources: ['Fiscal Watchdog (fiscalwatchdog.org)'],
            },
          ],
          independence_summary: '2 retrieved item(s) across 2 unique domain(s) (2 non-syndicated).',
          supporting_evidence: [
            {
              ...SAMPLE_REPORT.claims[0].supporting_evidence[0],
              temporal_relevance: 'potentially_outdated',
              shared_origin_source: 'Reuters',
              shared_origin_reason: 'Explicit wire-service dateline attributing dispatch to Reuters',
            },
          ],
        },
        {
          ...SAMPLE_REPORT.claims[0],
          claim_id: '66666666-6666-6666-6666-666666666666',
          claim_index: 1,
          original_text: 'Unverified speculative claim.',
          cleaned_claim: 'Unverified speculative claim.',
          verdict: 'INSUFFICIENT_EVIDENCE',
          explanation: 'No direct evidence retrieved.',
          evidence_coverage: 'No relevant evidence retrieved',
          supporting_evidence: [],
          contradicting_evidence: [],
          neutral_evidence: [],
          insufficient_evidence: [],
          evidence_strength: 'insufficient',
          evidence_strength_rationale:
            'Insufficient direct evidence: retrieved sources are indirect or unverified.',
        },
      ],
    };

    vi.mocked(apiClient.analyzeFactCheck).mockResolvedValue(phase83Report);

    render(
      <MemoryRouter>
        <AuthProvider>
          <FactCheckPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    await user.type(
      screen.getByLabelText(/Claim or Article Excerpt/i),
      'Compound claim and unverified claim.',
    );
    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));

    expect(await screen.findByText('Weak / Contested Evidence')).toBeInTheDocument();
    expect(screen.getByText('Source Disagreements Detected')).toBeInTheDocument();
    expect(screen.getByText(/Time-Sensitive Claim Context:/i)).toBeInTheDocument();
    expect(screen.getByText('Potentially Outdated')).toBeInTheDocument();
    expect(screen.getByText(/Shared Origin \(Reuters\):/i)).toBeInTheDocument();
    expect(screen.getByText(/Compound Claim Component Breakdown \(2\)/i)).toBeInTheDocument();
    expect(screen.getByText('Component one is supported.')).toBeInTheDocument();
    expect(screen.getByText('Component two is contradicted.')).toBeInTheDocument();
    expect(
      screen.getByText(/Insufficient Evidence \(Distinct from Contradicted\):/i),
    ).toBeInTheDocument();
  });

  it('distinguishes unavailable persisted component analysis from genuinely empty single-claim breakdown', async () => {
    const user = userEvent.setup();
    const savedSnapshotReport: FactCheckReportResponse = {
      ...SAMPLE_REPORT,
      claims: [
        {
          ...SAMPLE_REPORT.claims[0],
          component_assessments: [],
          component_analysis_status: 'unavailable_persisted_snapshot',
          component_analysis_note:
            'Component-level results are not available in the saved snapshot. Rerunning the fact-check can generate a fresh breakdown.',
        },
      ],
    };
    vi.mocked(apiClient.analyzeFactCheck).mockResolvedValue(savedSnapshotReport);

    render(
      <MemoryRouter>
        <AuthProvider>
          <FactCheckPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    await user.type(
      screen.getByLabelText(/Claim or Article Excerpt/i),
      'Compound saved report.',
    );
    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));

    expect(
      await screen.findByText(/Component Breakdown Unavailable in Saved Snapshot:/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Component-level results are not available in the saved snapshot\. Rerunning the fact-check can generate a fresh breakdown\./i),
    ).toBeInTheDocument();
  });

  it('displays per-stance publisher counts and distinguishes repeated saved reports by ID and timestamp', async () => {
    const mockHistory: FactCheckHistoryListResponse = {
      items: [
        {
          id: 'aaaaaaaa-1111-2222-3333-444444444444',
          user_id: SAMPLE_USER.id,
          input_text: 'The Earth revolves around the Sun.',
          overall_verdict: 'SUPPORTED',
          summary: 'Supported across sources.',
          provider_name: 'tavily',
          provider_is_mock: false,
          claim_count: 1,
          created_at: '2026-12-25T16:12:25Z',
        },
        {
          id: 'bbbbbbbb-1111-2222-3333-444444444444',
          user_id: SAMPLE_USER.id,
          input_text: 'The Earth revolves around the Sun.',
          overall_verdict: 'MIXED_EVIDENCE',
          summary: 'Earlier snapshot.',
          provider_name: 'tavily',
          provider_is_mock: false,
          claim_count: 1,
          created_at: '2026-12-25T15:38:38Z',
        },
      ],
      total: 2,
      page: 1,
      page_size: 10,
      total_pages: 1,
    };

    localStorage.setItem(apiClient.AUTH_TOKEN_STORAGE_KEY, 'test-token');
    vi.mocked(apiClient.fetchCurrentUser).mockResolvedValue(SAMPLE_USER);
    vi.mocked(apiClient.fetchFactCheckHistory).mockResolvedValue(mockHistory);

    const earthReport: FactCheckReportResponse = {
      ...SAMPLE_REPORT,
      overall_verdict: 'SUPPORTED',
      claims: [
        {
          ...SAMPLE_REPORT.claims[0],
          verdict: 'SUPPORTED',
          contradicting_evidence: [],
          total_source_count: 3,
          unique_publisher_count: 2,
          supporting_unique_publisher_count: 2,
          contradicting_unique_publisher_count: 0,
        },
      ],
    };
    vi.mocked(apiClient.analyzeFactCheck).mockResolvedValue(earthReport);

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <AuthProvider>
          <FactCheckPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByText('#aaaaaaaa')).toBeInTheDocument();
    expect(screen.getByText('#bbbbbbbb')).toBeInTheDocument();

    await user.type(screen.getByLabelText(/Claim or Article Excerpt/i), 'The Earth revolves around the Sun.');
    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));

    expect(await screen.findByText(/Supporting: 1 \(2 pubs\)/i)).toBeInTheDocument();
    localStorage.removeItem(apiClient.AUTH_TOKEN_STORAGE_KEY);
  });

  it('displays claim verification coverage counts and partial verification notice when claims are skipped', async () => {
    const partialReport: FactCheckReportResponse = {
      ...SAMPLE_REPORT,
      overall_verdict: 'SUPPORTED',
      completeness_status: 'partial_support_incomplete',
      coverage: {
        submitted_count: 10,
        extracted_count: 8,
        evaluated_count: 8,
        skipped_count: 2,
        failed_count: 0,
        pending_count: 0,
        coverage_percentage: 80,
        completeness_status: 'partial_support_incomplete',
        provider_requests_used: 12,
        skipped_claims: [
          {
            claim_index: 9,
            original_text: 'Statement nine exceeded extraction cap.',
            reason: 'Skipped because unique submitted statements exceeded limit (8).',
            status: 'skipped_limit_exceeded',
          },
          {
            claim_index: 10,
            original_text: 'Duplicate statement.',
            reason: 'Duplicate of an earlier submitted statement.',
            status: 'skipped_duplicate',
          },
        ],
      },
    };
    vi.mocked(apiClient.analyzeFactCheck).mockResolvedValue(partialReport);

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <AuthProvider>
          <FactCheckPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    await user.type(screen.getByLabelText(/Claim or Article Excerpt/i), 'Multi-claim submission.');
    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));

    const covSection = await screen.findByLabelText('Claim extraction coverage');
    expect(covSection).toHaveTextContent(/Claim Evaluation Coverage: 8 of 10 submitted claim\(s\) evaluated \(80%\)/i);
    expect(covSection).toHaveTextContent(/Claims Submitted: 10/i);
    expect(covSection).toHaveTextContent(/Claims Extracted: 8/i);
    expect(covSection).toHaveTextContent(/Claims Evaluated: 8/i);
    expect(covSection).toHaveTextContent(/Claims Skipped: 2/i);
    expect(covSection).toHaveTextContent(/Partial Evidence Warning \(partial_support_incomplete\)/i);
    expect(covSection).toHaveTextContent(/Statement nine exceeded extraction cap\./i);
    expect(covSection).toHaveTextContent(/Provider requests: 12/i);
  });
});
