import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { HistoryPage } from '../pages/HistoryPage';
import * as apiClient from '../api/client';
import type {
  DeleteAnalysisResponse,
  DeleteFactCheckReportResponse,
  FactCheckHistoryListResponse,
  FactCheckReportResponse,
  FeedbackResponse,
  HistoryDetailResponse,
  HistoryListResponse,
} from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    fetchHistory: vi.fn(),
    fetchHistoryDetail: vi.fn(),
    deleteHistoryItem: vi.fn(),
    submitHistoryFeedback: vi.fn(),
    fetchFactCheckHistory: vi.fn(),
    fetchFactCheckReport: vi.fn(),
    deleteFactCheckReport: vi.fn(),
  };
});

const SAMPLE_LIST: HistoryListResponse = {
  items: [
    {
      id: '11111111-1111-1111-1111-111111111111',
      statement: 'State revenue increased by four percent this fiscal year.',
      prediction: 'TRUE',
      true_probability: 0.72,
      false_probability: 0.28,
      confidence: 0.72,
      abstained: false,
      abstention_reason: null,
      model_version: 'phase1_4_logreg_v1',
      created_at: '2026-06-01T12:00:00Z',
      feedback_count: 1,
    },
    {
      id: '22222222-2222-2222-2222-222222222222',
      statement: 'An unverified viral claim circulates online without primary data.',
      prediction: 'UNCERTAIN',
      true_probability: 0.51,
      false_probability: 0.49,
      confidence: 0.51,
      abstained: true,
      abstention_reason: 'Confidence (0.5100) is below the abstention threshold (0.5500).',
      model_version: 'phase1_4_logreg_v1',
      created_at: '2026-06-01T11:30:00Z',
      feedback_count: 0,
    },
  ],
  total: 2,
  page: 1,
  page_size: 10,
  total_pages: 1,
};

const SAMPLE_DETAIL: HistoryDetailResponse = {
  id: '11111111-1111-1111-1111-111111111111',
  statement: 'State revenue increased by four percent this fiscal year.',
  prediction: 'TRUE',
  true_probability: 0.72,
  false_probability: 0.28,
  confidence: 0.72,
  abstained: false,
  abstention_reason: null,
  model_version: 'phase1_4_logreg_v1',
  explanation: {
    available: true,
    status: 'included',
    reason: null,
    cleaned_statement: 'state revenue increased by four percent this fiscal year',
    intercept: -0.05,
    decision_score: 0.94,
    active_feature_count: 3,
    low_influence_feature_count: 1,
    positive_contributions: [
      {
        term: 'percent',
        tfidf_weight: 0.42,
        coefficient: 1.5,
        contribution: 0.63,
        direction: 'TRUE',
      },
    ],
    negative_contributions: [],
    summary: 'Linguistic features pushed the score toward TRUE.',
    limitation_notice: 'Statistical associations only; not factual proof.',
  },
  created_at: '2026-06-01T12:00:00Z',
  feedback_items: [],
  disclaimer: 'Model outputs reflect statistical linguistic patterns and do NOT establish factual truth.',
};

describe('HistoryPage', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders persisted history records, filters by prediction, inspects details, submits feedback, and deletes an entry', async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.fetchHistory).mockResolvedValue(SAMPLE_LIST);
    vi.mocked(apiClient.fetchHistoryDetail).mockResolvedValue(SAMPLE_DETAIL);
    const feedbackRes: FeedbackResponse = {
      id: '33333333-3333-3333-3333-333333333333',
      analysis_id: SAMPLE_DETAIL.id,
      feedback_type: 'helpful',
      comment: 'Clear explanation.',
      created_at: '2026-06-01T12:05:00Z',
    };
    vi.mocked(apiClient.submitHistoryFeedback).mockResolvedValue(feedbackRes);
    const deleteRes: DeleteAnalysisResponse = {
      deleted: true,
      analysis_id: SAMPLE_LIST.items[1].id,
      deletion_policy: 'cascade_delete_feedback',
    };
    vi.mocked(apiClient.deleteHistoryItem).mockResolvedValue(deleteRes);

    render(
      <MemoryRouter>
        <HistoryPage />
      </MemoryRouter>,
    );

    expect(
      await screen.findByText('State revenue increased by four percent this fiscal year.'),
    ).toBeInTheDocument();
    expect(
      screen.getByText('An unverified viral claim circulates online without primary data.'),
    ).toBeInTheDocument();

    const filterGroup = screen.getByLabelText('History filters');
    await user.click(within(filterGroup).getByRole('button', { name: 'TRUE' }));
    await waitFor(() => {
      expect(apiClient.fetchHistory).toHaveBeenCalledWith({
        page: 1,
        pageSize: 10,
        prediction: 'TRUE',
      });
    });
    // UNCERTAIN entry is hidden while TRUE filter is active
    expect(
      screen.queryByText('An unverified viral claim circulates online without primary data.'),
    ).not.toBeInTheDocument();

    const inspectButtons = screen.getAllByRole('button', { name: /Inspect/i });
    await user.click(inspectButtons[0]);

    const detailPanel = await screen.findByLabelText('Selected analysis details');
    expect(within(detailPanel).getByText('Analysis Details')).toBeInTheDocument();
    expect(within(detailPanel).getByText(/Local Linguistic Feature Contributions/i)).toBeInTheDocument();

    await user.type(within(detailPanel).getByLabelText(/Optional Note/i), 'Clear explanation.');
    await user.click(within(detailPanel).getByRole('button', { name: /Submit Feedback/i }));

    await waitFor(() => {
      expect(apiClient.submitHistoryFeedback).toHaveBeenCalledWith(SAMPLE_DETAIL.id, {
        feedback_type: 'helpful',
        comment: 'Clear explanation.',
      });
    });
    expect(await screen.findByText('Feedback saved to PostgreSQL.')).toBeInTheDocument();

    // Switch back to All filter to restore all items and delete the UNCERTAIN record
    await user.click(within(filterGroup).getByRole('button', { name: 'All' }));
    expect(
      await screen.findByText('An unverified viral claim circulates online without primary data.'),
    ).toBeInTheDocument();

    await user.click(
      screen.getByRole('button', {
        name: `Delete analysis ${SAMPLE_LIST.items[1].id}`,
      }),
    );
    await user.click(
      screen.getByRole('button', {
        name: `Confirm delete analysis ${SAMPLE_LIST.items[1].id}`,
      }),
    );
    await waitFor(() => {
      expect(apiClient.deleteHistoryItem).toHaveBeenCalledWith(SAMPLE_LIST.items[1].id);
    });
  });

  it('renders empty state when no persisted records exist', async () => {
    vi.mocked(apiClient.fetchHistory).mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      page_size: 10,
      total_pages: 0,
    });

    render(
      <MemoryRouter>
        <HistoryPage />
      </MemoryRouter>,
    );

    expect(await screen.findByText('No Persisted Analyses Found')).toBeInTheDocument();
  });

  it('renders database error state gracefully when history API is unavailable', async () => {
    vi.mocked(apiClient.fetchHistory).mockRejectedValue({
      message: 'Database service is currently unavailable.',
      code: 'HTTP_503',
    });

    render(
      <MemoryRouter>
        <HistoryPage />
      </MemoryRouter>,
    );

    expect(await screen.findByText('History Unavailable')).toBeInTheDocument();
    expect(screen.getByText('Database service is currently unavailable.')).toBeInTheDocument();
  });

  it('switches to Fact-Check Reports tab, filters verdicts, opens a report, and deletes a report', async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.fetchHistory).mockResolvedValue(SAMPLE_LIST);
    const fcList: FactCheckHistoryListResponse = {
      items: [
        {
          id: 'fc-11111111-1111-1111-1111-111111111111',
          user_id: null,
          input_text: 'WHO characterized COVID-19 as a pandemic on March 11, 2020.',
          overall_verdict: 'SUPPORTED',
          summary: 'Direct official WHO records align with the claim.',
          provider_name: 'tavily',
          provider_is_mock: false,
          claim_count: 1,
          created_at: '2026-06-02T09:00:00Z',
        },
      ],
      total: 1,
      page: 1,
      page_size: 10,
      total_pages: 1,
    };
    const fcDetail: FactCheckReportResponse = {
      report_id: 'fc-11111111-1111-1111-1111-111111111111',
      user_id: null,
      persisted: true,
      persistence_notice: null,
      input_text: 'WHO characterized COVID-19 as a pandemic on March 11, 2020.',
      overall_verdict: 'SUPPORTED',
      summary: 'Direct official WHO records align with the claim.',
      provider_name: 'tavily',
      provider_is_mock: false,
      provider_status: 'persisted_snapshot',
      ml_linguistic_assessment: null,
      claims: [
        {
          claim_id: 'c1',
          claim_index: 0,
          original_text: 'WHO characterized COVID-19 as a pandemic on March 11, 2020.',
          cleaned_claim: 'WHO characterized COVID-19 as a pandemic on March 11, 2020.',
          search_query: 'WHO characterized COVID-19 pandemic March 11 2020',
          verdict: 'SUPPORTED',
          explanation: 'WHO archival record confirms the statement.',
          evidence_coverage: '1 supporting source.',
          supporting_evidence: [],
          contradicting_evidence: [],
          neutral_evidence: [],
          insufficient_evidence: [],
          total_source_count: 1,
          unique_publisher_count: 1,
          primary_source_count: 1,
          secondary_source_count: 0,
          syndicated_duplicate_count: 0,
          citations: [
            {
              evidence_id: 'ev1',
              title: 'WHO Director-General opening remarks',
              publisher_domain: 'who.int',
              url: 'https://www.who.int/director-general/speeches',
              publication_date: '2020-03-11',
              classification: 'SUPPORTING',
            },
          ],
          limitations: [],
        },
      ],
      limitations: [],
      created_at: '2026-06-02T09:00:00Z',
      disclaimer: 'Evidence assessment disclaimer.',
    };
    const deleteFcRes: DeleteFactCheckReportResponse = {
      deleted: true,
      report_id: fcDetail.report_id!,
      deletion_policy: 'cascade_delete_claims_evidence_assessments',
    };

    vi.mocked(apiClient.fetchFactCheckHistory).mockResolvedValue(fcList);
    vi.mocked(apiClient.fetchFactCheckReport).mockResolvedValue(fcDetail);
    vi.mocked(apiClient.deleteFactCheckReport).mockResolvedValue(deleteFcRes);

    render(
      <MemoryRouter>
        <HistoryPage />
      </MemoryRouter>,
    );

    await user.click(screen.getByRole('tab', { name: /Fact-Check Reports/i }));
    expect(
      await screen.findByText('WHO characterized COVID-19 as a pandemic on March 11, 2020.'),
    ).toBeInTheDocument();

    const fcFilters = screen.getByLabelText('Fact-check verdict filters');
    await user.click(within(fcFilters).getByRole('button', { name: 'SUPPORTED' }));
    await waitFor(() => {
      expect(apiClient.fetchFactCheckHistory).toHaveBeenCalledWith({
        page: 1,
        pageSize: 10,
        verdict: 'SUPPORTED',
      });
    });

    await user.click(screen.getByRole('button', { name: /Open Report/i }));
    const reportPanel = await screen.findByLabelText('Selected fact-check report');
    expect(within(reportPanel).getByText('WHO Director-General opening remarks')).toBeInTheDocument();

    await user.click(
      screen.getByRole('button', { name: `Delete fact-check report ${fcList.items[0].id}` }),
    );
    await user.click(
      screen.getByRole('button', {
        name: `Confirm delete fact-check report ${fcList.items[0].id}`,
      }),
    );
    await waitFor(() => {
      expect(apiClient.deleteFactCheckReport).toHaveBeenCalledWith(fcList.items[0].id);
    });
  });

  it('groups batch runs cleanly, labels legacy rows without fabrication, filters by type/search, and aborts delete on cancel', async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.fetchHistory).mockResolvedValue({
      items: [
        {
          id: 'b1-item-1',
          analysis_type: 'ml_batch',
          batch_id: 'batch-uuid-9999',
          batch_index: 0,
          statement: 'Batch claim one about tariffs.',
          prediction: 'TRUE',
          true_probability: 0.78,
          false_probability: 0.22,
          confidence: 0.78,
          abstained: false,
          abstention_reason: null,
          model_version: '1.0.0-logreg-c0.5-balanced',
          created_at: '2026-12-28T10:00:00Z',
          feedback_count: 0,
        },
        {
          id: 'b1-item-2',
          analysis_type: 'ml_batch',
          batch_id: 'batch-uuid-9999',
          batch_index: 1,
          statement: 'Batch claim two about Congress.',
          prediction: 'FALSE',
          true_probability: 0.2,
          false_probability: 0.8,
          confidence: 0.8,
          abstained: false,
          abstention_reason: null,
          model_version: '1.0.0-logreg-c0.5-balanced',
          created_at: '2026-12-28T10:00:00Z',
          feedback_count: 0,
        },
        {
          id: 'legacy-item-1',
          analysis_type: null,
          batch_id: null,
          batch_index: null,
          statement: 'Older pre-Phase 8.5 analysis without label.',
          prediction: 'UNCERTAIN',
          true_probability: 0.52,
          false_probability: 0.48,
          confidence: 0.52,
          abstained: true,
          abstention_reason: 'Below threshold',
          model_version: '1.0.0-logreg-c0.5-balanced',
          created_at: '2026-12-20T08:00:00Z',
          feedback_count: 0,
        },
      ],
      total: 3,
      page: 1,
      page_size: 10,
      total_pages: 1,
    });

    render(
      <MemoryRouter>
        <HistoryPage />
      </MemoryRouter>,
    );

    expect(await screen.findByText(/ML Batch Run \(2 items\)/i)).toBeInTheDocument();
    expect(screen.getAllByText('Legacy').length).toBeGreaterThanOrEqual(2);
    expect(screen.queryByText('Batch claim one about tariffs.')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Expand Batch/i }));
    expect(screen.getByText('Batch claim one about tariffs.')).toBeInTheDocument();

    // Cancel delete confirmation does NOT call API
    await user.click(screen.getByRole('button', { name: 'Delete analysis legacy-item-1' }));
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(apiClient.deleteHistoryItem).not.toHaveBeenCalled();

    // Filter by analysis_type = legacy
    await user.selectOptions(screen.getByLabelText('Filter ML analysis type'), 'legacy');
    await waitFor(() => {
      expect(apiClient.fetchHistory).toHaveBeenLastCalledWith({
        page: 1,
        pageSize: 10,
        prediction: '',
        analysisType: 'legacy',
      });
    });
  });
});
