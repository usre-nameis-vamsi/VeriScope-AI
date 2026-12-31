import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { AuthProvider } from '../context/AuthContext';
import { BatchPage } from '../pages/BatchPage';
import { FactCheckPage } from '../pages/FactCheckPage';
import { HistoryPage } from '../pages/HistoryPage';
import * as apiClient from '../api/client';
import type {
  EvidenceBatchResponse,
  FactCheckReportResponse,
} from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    fetchCurrentUser: vi.fn(),
    analyzeFactCheck: vi.fn(),
    analyzeFactCheckBatch: vi.fn(),
    fetchFactCheckHistory: vi.fn(),
    fetchFactCheckReport: vi.fn(),
    fetchHistory: vi.fn(),
  };
});

describe('Phase 8.8 security hardening & partial-evidence UI', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
  });

  it('blocks unsafe javascript: URLs and renders script payloads safely as inert text in BatchPage', async () => {
    const user = userEvent.setup();
    const xssPayload = '<script>alert("xss")</script> suspicious claim';
    const mockBatchResp: EvidenceBatchResponse = {
      batch_id: 'batch-1',
      total_requested: 1,
      completed_count: 1,
      failed_count: 0,
      invalid_count: 0,
      persisted_count: 0,
      provider_name: 'tavily',
      provider_is_mock: false,
      total_provider_requests_used: 1,
      verdict_counts: { CONTRADICTED: 1 },
      created_at: '2026-12-30T10:00:00Z',
      disclaimer: 'Evidence disclaimer',
      items: [
        {
          index: 0,
          input_text: xssPayload,
          status: 'completed',
          error: null,
          report: {
            report_id: null,
            user_id: null,
            persisted: false,
            persistence_notice: null,
            input_text: xssPayload,
            overall_verdict: 'CONTRADICTED',
            summary: 'Contradicted <img src=x onerror=alert(1)> summary.',
            provider_name: 'tavily',
            provider_is_mock: false,
            provider_status: 'ok',
            ml_linguistic_assessment: null,
            claims: [
              {
                claim_id: 'c-1',
                claim_index: 0,
                original_text: xssPayload,
                cleaned_claim: xssPayload,
                search_query: 'suspicious claim',
                verdict: 'CONTRADICTED',
                explanation: 'Contradicted.',
                evidence_coverage: '1 contradicting source.',
                supporting_evidence: [],
                contradicting_evidence: [],
                neutral_evidence: [],
                insufficient_evidence: [],
                citations: [
                  {
                    evidence_id: 'ev-bad',
                    title: 'Malicious Link',
                    publisher_domain: 'evil.example',
                    url: 'javascript:alert(1)',
                    publication_date: null,
                    classification: 'CONTRADICTING',
                  },
                  {
                    evidence_id: 'ev-good',
                    title: 'Safe Official Source',
                    publisher_domain: 'treasury.gov',
                    url: 'https://fiscaldata.treasury.gov/debt',
                    publication_date: '2025-12-01',
                    classification: 'CONTRADICTING',
                  },
                ],
                limitations: [],
              },
            ],
            limitations: [],
            created_at: '2026-12-30T10:00:00Z',
            disclaimer: 'Evidence disclaimer',
          },
        },
      ],
    };

    vi.mocked(apiClient.analyzeFactCheckBatch).mockResolvedValueOnce(mockBatchResp);

    render(
      <MemoryRouter>
        <AuthProvider>
          <BatchPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    const evidenceTab = screen.getByRole('tab', { name: /Mode B · Evidence-Based Verification/i });
    await user.click(evidenceTab);

    const input = screen.getByLabelText(/Batch statement 1/i);
    await user.type(input, 'The United States has zero national debt.');
    await user.click(screen.getByRole('button', { name: /Run Evidence Batch Verification/i }));

    const expandBtn = await screen.findByRole('button', { name: /Sources/i });
    await user.click(expandBtn);

    expect(screen.getByText(/Malicious Link \(evil\.example\) \[unsafe URL blocked\]/i)).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /Malicious Link/i })).not.toBeInTheDocument();
    const safeLink = screen.getByRole('link', { name: /Safe Official Source/i });
    expect(safeLink).toHaveAttribute('href', 'https://fiscaldata.treasury.gov/debt');
    // Script tags rendered as escaped text rather than executed DOM nodes
    expect(document.querySelector('script')).toBeNull();
  });

  it('displays SUPPORTED · PARTIAL COVERAGE badge and Retry-After 429 error clearly on FactCheckPage', async () => {
    const user = userEvent.setup();
    const partialReport: FactCheckReportResponse = {
      report_id: null,
      user_id: null,
      persisted: false,
      persistence_notice: null,
      input_text: 'Claim A. Claim B.',
      overall_verdict: 'SUPPORTED',
      completeness_status: 'partial_support_incomplete',
      coverage: {
        submitted_count: 2,
        extracted_count: 2,
        evaluated_count: 1,
        skipped_count: 1,
        failed_count: 0,
        pending_count: 0,
        coverage_percentage: 50,
        completeness_status: 'partial_support_incomplete',
        provider_requests_used: 1,
        skipped_claims: [],
      },
      summary: 'Partial support across evaluated claims.',
      provider_name: 'tavily',
      provider_is_mock: false,
      provider_status: 'ok',
      ml_linguistic_assessment: null,
      claims: [],
      limitations: [],
      created_at: '2026-12-30T10:00:00Z',
      disclaimer: 'Evidence disclaimer',
    };

    vi.mocked(apiClient.analyzeFactCheck)
      .mockResolvedValueOnce(partialReport)
      .mockRejectedValueOnce(
        new apiClient.ApiClientError('Rate limit exceeded. Please retry after 42 seconds.', {
          statusCode: 429,
          code: 'HTTP_429',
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
    await user.type(textarea, 'Claim A. Claim B.');
    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));

    expect(await screen.findByText('SUPPORTED · PARTIAL COVERAGE')).toBeInTheDocument();

    // Second submission surfaces 429 Retry-After notice cleanly
    await user.click(screen.getByRole('button', { name: /Analyze Claim/i }));
    expect(await screen.findByText(/retry after 42 seconds/i)).toBeInTheDocument();
  });

  it('blocks unsafe citation URLs in HistoryPage saved fact-check reports', async () => {
    const user = userEvent.setup();
    window.localStorage.setItem('veriscope_access_token', 'fake-token');
    vi.mocked(apiClient.fetchCurrentUser).mockResolvedValueOnce({
      id: 'u-1',
      full_name: 'History Tester',
      email: 'hist@example.com',
      is_active: true,
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });
    vi.mocked(apiClient.fetchHistory).mockResolvedValueOnce({
      items: [],
      total: 0,
      page: 1,
      page_size: 10,
      total_pages: 1,
    });
    vi.mocked(apiClient.fetchFactCheckHistory).mockResolvedValueOnce({
      items: [
        {
          id: 'rep-1',
          user_id: 'u-1',
          analysis_type: 'evidence_single',
          input_text: 'Saved claim test',
          overall_verdict: 'CONTRADICTED',
          summary: 'Refuted by official source.',
          claim_count: 1,
          provider_name: 'tavily',
          provider_is_mock: false,
          created_at: '2026-12-30T10:00:00Z',
        },
      ],
      total: 1,
      page: 1,
      page_size: 10,
      total_pages: 1,
    });

    const detailResp: FactCheckReportResponse = {
      report_id: 'rep-1',
      user_id: 'u-1',
      analysis_type: 'evidence_single',
      persisted: true,
      persistence_notice: null,
      input_text: 'Saved claim test',
      overall_verdict: 'CONTRADICTED',
      summary: 'Saved report summary.',
      provider_name: 'tavily',
      provider_is_mock: false,
      provider_status: 'ok',
      ml_linguistic_assessment: null,
      claims: [
        {
          claim_id: 'c-1',
          claim_index: 0,
          original_text: 'Saved claim test',
          cleaned_claim: 'Saved claim test',
          search_query: 'Saved claim test',
          verdict: 'CONTRADICTED',
          explanation: 'Refuted by official source.',
          evidence_coverage: '1 contradicting source.',
          supporting_evidence: [],
          contradicting_evidence: [],
          neutral_evidence: [],
          insufficient_evidence: [],
          citations: [
            {
              evidence_id: 'cit-unsafe',
              title: 'Unsafe Redirect',
              publisher_domain: 'bad.example',
              url: 'data:text/html,<script>alert(1)</script>',
              publication_date: null,
              classification: 'CONTRADICTING',
            },
          ],
          limitations: [],
        },
      ],
      limitations: [],
      created_at: '2026-12-30T10:00:00Z',
      disclaimer: 'Evidence disclaimer',
    };
    vi.mocked(apiClient.fetchFactCheckReport).mockResolvedValueOnce(detailResp);

    render(
      <MemoryRouter>
        <AuthProvider>
          <HistoryPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    const fcTab = await screen.findByRole('tab', { name: /Fact-Check Reports/i });
    await user.click(fcTab);

    const openBtn = await screen.findByRole('button', { name: /Open Report/i });
    await user.click(openBtn);

    await waitFor(() => {
      expect(screen.getByText(/Unsafe Redirect \[unsafe URL blocked\]/i)).toBeInTheDocument();
    });
    expect(screen.queryByRole('link', { name: /Unsafe Redirect/i })).not.toBeInTheDocument();
  });
});
