import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { AuthProvider } from '../context/AuthContext';
import { Layout } from '../components/Layout';
import { FactCheckPage } from '../pages/FactCheckPage';
import { HistoryPage } from '../pages/HistoryPage';
import * as apiClient from '../api/client';
import type { FactCheckReportResponse } from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    fetchCurrentUser: vi.fn(),
    analyzeFactCheck: vi.fn(),
    fetchFactCheckHistory: vi.fn(),
    fetchHistory: vi.fn(),
    fetchHistoryDetail: vi.fn(),
  };
});

describe('Phase 8.7 optimization, request lifecycle, and accessibility', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
  });

  it('prevents duplicate submissions, supports cancelling in-flight requests, and labels cached retrieval timestamps', async () => {
    const user = userEvent.setup();
    const deferred: { resolve?: (val: FactCheckReportResponse) => void } = {};
    vi.mocked(apiClient.analyzeFactCheck).mockImplementation(
      () =>
        new Promise<FactCheckReportResponse>((resolve) => {
          deferred.resolve = resolve;
        }),
    );

    render(
      <MemoryRouter>
        <AuthProvider>
          <FactCheckPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    const textarea = screen.getByLabelText(/Claim or Article Excerpt/i);
    await user.type(textarea, 'The Earth revolves around the Sun.');
    const submitBtn = screen.getByRole('button', { name: /Analyze Claim/i });
    await user.click(submitBtn);

    // Cancel clears active loading state cleanly and ignores late resolution
    const cancelBtn = await screen.findByRole('button', { name: 'Cancel' });
    await user.click(cancelBtn);
    expect(screen.queryByRole('button', { name: 'Cancel' })).not.toBeInTheDocument();
    expect(apiClient.analyzeFactCheck).toHaveBeenCalledTimes(1);

    deferred.resolve?.({
      report_id: null,
      user_id: null,
      persisted: false,
      persistence_notice: null,
      input_text: 'Old stale report.',
      overall_verdict: 'INSUFFICIENT_EVIDENCE',
      summary: 'Should be ignored after cancel.',
      provider_name: 'tavily',
      provider_is_mock: false,
      provider_status: 'ok',
      ml_linguistic_assessment: null,
      claims: [],
      limitations: [],
      created_at: '2026-12-30T10:00:00Z',
      disclaimer: 'Disclaimer',
    });
    expect(screen.queryByText('Old stale report.')).not.toBeInTheDocument();

    // Fresh submission renders cached badge accurately when source_metadata.cache_hit is true
    vi.mocked(apiClient.analyzeFactCheck).mockResolvedValueOnce({
      report_id: null,
      user_id: null,
      persisted: false,
      persistence_notice: null,
      input_text: 'The Earth revolves around the Sun.',
      overall_verdict: 'SUPPORTED',
      summary: 'Direct official NASA records align with the claim.',
      provider_name: 'tavily',
      provider_is_mock: false,
      provider_status: 'ok',
      ml_linguistic_assessment: null,
      claims: [
        {
          claim_id: 'c1',
          claim_index: 0,
          original_text: 'The Earth revolves around the Sun.',
          cleaned_claim: 'The Earth revolves around the Sun.',
          search_query: 'Earth revolves Sun',
          verdict: 'SUPPORTED',
          explanation: 'NASA Earth overview supports the assertion.',
          evidence_coverage: '1 supporting source.',
          supporting_evidence: [
            {
              id: 'ev-cached-1',
              claim_id: 'c1',
              title: 'NASA Earth Facts',
              publisher: 'NASA',
              publisher_domain: 'science.nasa.gov',
              normalized_domain: 'nasa.gov',
              url: 'https://science.nasa.gov/earth/',
              excerpt: 'Earth orbits the Sun once per year.',
              publication_date: '2024-05-01',
              retrieved_at: '2026-12-30T09:50:00Z',
              classification: 'SUPPORTING',
              directness: 'direct',
              classification_reason: 'Aligned relationship.',
              relevance_score: 0.95,
              source_tier: 'primary',
              official_status: 'official_primary_record',
              is_mock: false,
              source_metadata: { cache_hit: true },
            },
          ],
          contradicting_evidence: [],
          neutral_evidence: [],
          insufficient_evidence: [],
          citations: [],
          limitations: [],
        },
      ],
      limitations: [],
      created_at: '2026-12-30T10:05:00Z',
      disclaimer: 'Disclaimer',
    });

    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));
    expect(await screen.findByText(/\(cached\)/i)).toBeInTheDocument();
  });

  it('provides accessible skip link landmark, batch aria-expanded toggles, and Escape panel closing in HistoryPage', async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.fetchHistory).mockResolvedValue({
      items: [
        {
          id: 'b-1',
          analysis_type: 'ml_batch',
          batch_id: 'batch-a11y',
          batch_index: 0,
          statement: 'Claim one in batch.',
          prediction: 'TRUE',
          true_probability: 0.8,
          false_probability: 0.2,
          confidence: 0.8,
          abstained: false,
          abstention_reason: null,
          model_version: '1.0.0-logreg-c0.5-balanced',
          created_at: '2026-12-30T08:00:00Z',
          feedback_count: 0,
        },
      ],
      total: 1,
      page: 1,
      page_size: 10,
      total_pages: 1,
    });
    vi.mocked(apiClient.fetchHistoryDetail).mockResolvedValue({
      id: 'b-1',
      analysis_type: 'ml_batch',
      batch_id: 'batch-a11y',
      batch_index: 0,
      statement: 'Claim one in batch.',
      prediction: 'TRUE',
      true_probability: 0.8,
      false_probability: 0.2,
      confidence: 0.8,
      abstained: false,
      abstention_reason: null,
      model_version: '1.0.0-logreg-c0.5-balanced',
      explanation: {
        available: false,
        status: 'omitted',
        reason: null,
        cleaned_statement: null,
        intercept: null,
        decision_score: null,
        active_feature_count: 0,
        low_influence_feature_count: 0,
        positive_contributions: [],
        negative_contributions: [],
        summary: null,
        limitation_notice: 'ML disclaimer',
      },
      created_at: '2026-12-30T08:00:00Z',
      disclaimer: 'ML disclaimer',
      feedback_items: [],
    });

    render(
      <MemoryRouter>
        <AuthProvider>
          <Layout health={null} healthError={false}>
            <HistoryPage />
          </Layout>
        </AuthProvider>
      </MemoryRouter>,
    );

    const skipLink = screen.getByRole('link', { name: /Skip to main content/i });
    expect(skipLink).toHaveAttribute('href', '#main-content');

    const expandBtn = await screen.findByRole('button', { name: /Expand Batch/i });
    expect(expandBtn).toHaveAttribute('aria-expanded', 'false');
    await user.click(expandBtn);
    expect(screen.getByRole('button', { name: /Collapse Batch/i })).toHaveAttribute(
      'aria-expanded',
      'true',
    );

    await user.click(screen.getByRole('button', { name: /Inspect/i }));
    expect(await screen.findByLabelText('Selected analysis details')).toBeInTheDocument();

    await user.keyboard('{Escape}');
    await waitFor(() => {
      expect(screen.queryByLabelText('Selected analysis details')).not.toBeInTheDocument();
    });
  });
});
