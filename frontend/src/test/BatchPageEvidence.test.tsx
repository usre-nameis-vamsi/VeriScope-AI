import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { BatchPage } from '../pages/BatchPage';
import * as apiClient from '../api/client';
import type { EvidenceBatchResponse } from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    predictBatch: vi.fn(),
    analyzeFactCheckBatch: vi.fn(),
  };
});

describe('BatchPage Mode B Evidence Verification', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('switches to Mode B, displays request budget estimate, submits evidence batch, and expands sources cleanly', async () => {
    const user = userEvent.setup();
    const mockBatchResponse: EvidenceBatchResponse = {
      batch_id: 'ev-batch-uuid-1234',
      total_requested: 2,
      completed_count: 2,
      failed_count: 0,
      invalid_count: 0,
      persisted_count: 2,
      provider_name: 'tavily',
      provider_is_mock: false,
      total_provider_requests_used: 3,
      verdict_counts: {
        SUPPORTED: 1,
        CONTRADICTED: 1,
        MIXED_EVIDENCE: 0,
        INSUFFICIENT_EVIDENCE: 0,
      },
      items: [
        {
          index: 0,
          input_text: 'Water boils at 100 degrees Celsius at standard atmospheric pressure.',
          status: 'completed',
          error: null,
          report: {
            report_id: 'r-1',
            user_id: null,
            analysis_type: 'evidence_batch',
            batch_id: 'ev-batch-uuid-1234',
            batch_index: 0,
            persisted: true,
            persistence_notice: null,
            input_text: 'Water boils at 100 degrees Celsius at standard atmospheric pressure.',
            overall_verdict: 'SUPPORTED',
            completeness_status: 'complete',
            coverage: {
              submitted_count: 1,
              extracted_count: 1,
              evaluated_count: 1,
              skipped_count: 0,
              failed_count: 0,
              pending_count: 0,
              coverage_percentage: 100,
              completeness_status: 'complete',
              provider_requests_used: 2,
              skipped_claims: [],
            },
            summary: 'Direct NIST record confirms boiling point at 100 degrees Celsius.',
            provider_name: 'tavily',
            provider_is_mock: false,
            provider_status: 'ok',
            ml_linguistic_assessment: null,
            claims: [
              {
                claim_id: 'c-1',
                claim_index: 0,
                original_text: 'Water boils at 100 degrees Celsius at standard atmospheric pressure.',
                cleaned_claim: 'Water boils at 100 degrees Celsius at standard atmospheric pressure.',
                search_query: 'Water boils 100 degrees Celsius',
                verdict: 'SUPPORTED',
                explanation: 'NIST confirms 100 C boiling point.',
                evidence_coverage: '1 supporting source.',
                supporting_evidence: [],
                contradicting_evidence: [],
                neutral_evidence: [],
                insufficient_evidence: [],
                citations: [
                  {
                    evidence_id: 'e-1',
                    title: 'NIST Water Phase Properties',
                    publisher_domain: 'nist.gov',
                    url: 'https://www.nist.gov/water-phase',
                    publication_date: '2024-01-01',
                    classification: 'SUPPORTING',
                  },
                ],
                limitations: [],
              },
            ],
            limitations: [],
            created_at: '2026-12-28T17:00:00Z',
            disclaimer: 'Evidence assessment disclaimer.',
          },
        },
        {
          index: 1,
          input_text: 'The Eiffel Tower is located in Berlin, Germany.',
          status: 'completed',
          error: null,
          report: {
            report_id: 'r-2',
            user_id: null,
            analysis_type: 'evidence_batch',
            batch_id: 'ev-batch-uuid-1234',
            batch_index: 1,
            persisted: true,
            persistence_notice: null,
            input_text: 'The Eiffel Tower is located in Berlin, Germany.',
            overall_verdict: 'CONTRADICTED',
            completeness_status: 'complete',
            coverage: {
              submitted_count: 1,
              extracted_count: 1,
              evaluated_count: 1,
              skipped_count: 0,
              failed_count: 0,
              pending_count: 0,
              coverage_percentage: 100,
              completeness_status: 'complete',
              provider_requests_used: 1,
              skipped_claims: [],
            },
            summary: 'Contradicted: Eiffel Tower is in Paris, France.',
            provider_name: 'tavily',
            provider_is_mock: false,
            provider_status: 'ok',
            ml_linguistic_assessment: null,
            claims: [],
            limitations: [],
            created_at: '2026-12-28T17:00:00Z',
            disclaimer: 'Evidence assessment disclaimer.',
          },
        },
      ],
      created_at: '2026-12-28T17:00:00Z',
      disclaimer: 'Evidence batch disclaimer.',
    };
    vi.mocked(apiClient.analyzeFactCheckBatch).mockResolvedValue(mockBatchResponse);

    render(
      <MemoryRouter>
        <BatchPage />
      </MemoryRouter>,
    );

    await user.click(screen.getByRole('tab', { name: /Mode B · Evidence-Based Verification/i }));
    await user.type(
      screen.getByLabelText('Batch statement 1'),
      'Water boils at 100 degrees Celsius at standard atmospheric pressure.',
    );
    await user.type(
      screen.getByLabelText('Batch statement 2'),
      'The Eiffel Tower is located in Berlin, Germany.',
    );

    expect(screen.getByText(/Estimated search budget for 2 active item\(s\)/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Run Evidence Batch Verification/i }));

    await waitFor(() => {
      expect(apiClient.analyzeFactCheckBatch).toHaveBeenCalledWith({
        items: [
          'Water boils at 100 degrees Celsius at standard atmospheric pressure.',
          'The Eiffel Tower is located in Berlin, Germany.',
        ],
        include_ml_comparison: false,
      });
    });

    const section = await screen.findByLabelText('Evidence batch results');
    expect(section).toHaveTextContent(/1\/1 claims evaluated/i);
    expect(section).not.toHaveTextContent(/claims verified/i);
    expect(section).toHaveTextContent(/Supported: 1/i);
    expect(section).toHaveTextContent(/Contradicted: 1/i);
    expect(section).toHaveTextContent(/3 requests/i);

    await user.click(screen.getAllByRole('button', { name: /Sources/i })[0]);
    expect(await screen.findByRole('link', { name: /NIST Water Phase Properties/i })).toBeInTheDocument();
  });
});
