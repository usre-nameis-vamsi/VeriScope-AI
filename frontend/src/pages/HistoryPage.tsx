import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Clock,
  ExternalLink,
  Eye,
  FileSearch,
  Filter,
  Layers,
  MessageSquarePlus,
  RefreshCw,
  Scale,
  Search,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X,
} from 'lucide-react';
import {
  deleteFactCheckReport,
  deleteHistoryItem,
  fetchFactCheckHistory,
  fetchFactCheckReport,
  fetchHistory,
  fetchHistoryDetail,
  submitHistoryFeedback,
} from '../api/client';
import { Disclaimer } from '../components/Disclaimer';
import { ErrorMessage } from '../components/ErrorMessage';
import { ExplanationChart } from '../components/ExplanationChart';
import { LoadingSkeleton } from '../components/LoadingSkeleton';
import { ProbabilityChart } from '../components/ProbabilityChart';
import { StatusBadge, type BadgeVariant } from '../components/StatusBadge';
import type {
  FactCheckHistoryItem,
  FactCheckHistoryListResponse,
  FactCheckReportResponse,
  FactCheckVerdict,
  FeedbackType,
  HistoryDetailResponse,
  HistoryListResponse,
  HistorySummaryItem,
  PredictionLabel,
} from '../types/api';

const PAGE_SIZE = 10;

type HistoryTab = 'ml' | 'fact-check';

function isSafeHttpUrl(url: string): boolean {
  return /^https?:\/\//i.test(url.trim());
}

function analysisTypeBadge(analysisType: string | null | undefined): {
  label: string;
  classes: string;
} {
  switch (analysisType) {
    case 'ml_single':
      return {
        label: 'ML Single',
        classes: 'border-violet-500/35 bg-violet-500/10 text-violet-300',
      };
    case 'ml_batch':
      return {
        label: 'ML Batch',
        classes: 'border-indigo-500/35 bg-indigo-500/10 text-indigo-300',
      };
    case 'evidence_single':
      return {
        label: 'Evidence Single',
        classes: 'border-sky-500/35 bg-sky-500/10 text-sky-300',
      };
    case 'evidence_batch':
      return {
        label: 'Evidence Batch',
        classes: 'border-cyan-500/35 bg-cyan-500/10 text-cyan-300',
      };
    default:
      return {
        label: 'Legacy',
        classes: 'border-slate-700 bg-slate-800/70 text-slate-400',
      };
  }
}

type GroupedEntry<T> =
  | { kind: 'single'; item: T }
  | { kind: 'batch'; batchId: string; items: T[]; createdAt: string };

function groupByBatchId<T extends { batch_id?: string | null; batch_index?: number | null; created_at: string }>(
  items: T[],
): GroupedEntry<T>[] {
  const groups = new Map<string, T[]>();
  const order: Array<{ kind: 'single'; item: T } | { kind: 'batch_ref'; batchId: string }> = [];
  for (const item of items) {
    if (item.batch_id) {
      if (!groups.has(item.batch_id)) {
        groups.set(item.batch_id, []);
        order.push({ kind: 'batch_ref', batchId: item.batch_id });
      }
      groups.get(item.batch_id)!.push(item);
    } else {
      order.push({ kind: 'single', item });
    }
  }
  return order.map((entry) => {
    if (entry.kind === 'single') {
      return entry;
    }
    const batchItems = [...(groups.get(entry.batchId) ?? [])].sort(
      (a, b) => (a.batch_index ?? 0) - (b.batch_index ?? 0),
    );
    return {
      kind: 'batch',
      batchId: entry.batchId,
      items: batchItems,
      createdAt: batchItems[0]?.created_at ?? '',
    };
  });
}

function predictionToVariant(prediction: PredictionLabel): BadgeVariant {
  if (prediction === 'TRUE') return 'true';
  if (prediction === 'FALSE') return 'false';
  return 'uncertain';
}

function verdictToBadge(verdict: FactCheckVerdict): { variant: BadgeVariant; label: string } {
  switch (verdict) {
    case 'SUPPORTED':
      return { variant: 'true', label: 'SUPPORTED' };
    case 'CONTRADICTED':
      return { variant: 'false', label: 'CONTRADICTED' };
    case 'MIXED_EVIDENCE':
      return { variant: 'uncertain', label: 'MIXED EVIDENCE' };
    default:
      return { variant: 'neutral', label: 'INSUFFICIENT EVIDENCE' };
  }
}

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString();
}

export const HistoryPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialTab: HistoryTab = searchParams.get('tab') === 'fact-check' ? 'fact-check' : 'ml';
  const [activeTab, setActiveTab] = useState<HistoryTab>(initialTab);

  // TAB A: ML Analysis History State
  const [page, setPage] = useState(1);
  const [predictionFilter, setPredictionFilter] = useState<PredictionLabel | ''>('');
  const [mlTypeFilter, setMlTypeFilter] = useState('');
  const [mlSearch, setMlSearch] = useState('');
  const [debouncedMlSearch, setDebouncedMlSearch] = useState('');
  const [mlDateFrom, setMlDateFrom] = useState('');
  const [mlDateTo, setMlDateTo] = useState('');
  const [expandedMlBatches, setExpandedMlBatches] = useState<Record<string, boolean>>({});
  const [pendingDeleteMlId, setPendingDeleteMlId] = useState<string | null>(null);
  const [historyData, setHistoryData] = useState<HistoryListResponse | null>(null);
  const [listLoading, setListLoading] = useState(true);
  const [listError, setListError] = useState<{ message: string; code?: string | null } | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<HistoryDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<{ message: string; code?: string | null } | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);

  const [feedbackType, setFeedbackType] = useState<FeedbackType>('helpful');
  const [feedbackComment, setFeedbackComment] = useState('');
  const [feedbackSubmitting, setFeedbackSubmitting] = useState(false);
  const [feedbackError, setFeedbackError] = useState<string | null>(null);

  // TAB B: Fact-Check Reports State
  const [fcPage, setFcPage] = useState(1);
  const [fcVerdictFilter, setFcVerdictFilter] = useState<FactCheckVerdict | ''>('');
  const [fcTypeFilter, setFcTypeFilter] = useState('');
  const [fcSearch, setFcSearch] = useState('');
  const [debouncedFcSearch, setDebouncedFcSearch] = useState('');
  const [fcDateFrom, setFcDateFrom] = useState('');
  const [fcDateTo, setFcDateTo] = useState('');
  const [expandedFcBatches, setExpandedFcBatches] = useState<Record<string, boolean>>({});
  const [pendingDeleteFcId, setPendingDeleteFcId] = useState<string | null>(null);
  const [fcHistoryData, setFcHistoryData] = useState<FactCheckHistoryListResponse | null>(null);
  const [fcLoading, setFcLoading] = useState(false);
  const [fcError, setFcError] = useState<{ message: string; code?: string | null } | null>(null);
  const [selectedReport, setSelectedReport] = useState<FactCheckReportResponse | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState<{ message: string; code?: string | null } | null>(null);
  const [fcDeletingId, setFcDeletingId] = useState<string | null>(null);
  const [fcActionMessage, setFcActionMessage] = useState<string | null>(null);
  const mlReqSeqRef = useRef(0);
  const fcReqSeqRef = useRef(0);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      mlReqSeqRef.current += 1;
      fcReqSeqRef.current += 1;
    };
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedMlSearch(mlSearch), 250);
    return () => window.clearTimeout(timer);
  }, [mlSearch]);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedFcSearch(fcSearch), 250);
    return () => window.clearTimeout(timer);
  }, [fcSearch]);

  useEffect(() => {
    if (!selectedDetail && !selectedReport) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setSelectedDetail(null);
        setSelectedReport(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedDetail, selectedReport]);

  useEffect(() => {
    const paramTab = searchParams.get('tab');
    if (paramTab === 'fact-check' && activeTab !== 'fact-check') {
      setActiveTab('fact-check');
    } else if (paramTab === 'ml' && activeTab !== 'ml') {
      setActiveTab('ml');
    }
  }, [searchParams, activeTab]);

  const switchTab = (nextTab: HistoryTab) => {
    setActiveTab(nextTab);
    setSearchParams({ tab: nextTab }, { replace: true });
  };

  const loadMlHistory = useCallback(async () => {
    const seq = ++mlReqSeqRef.current;
    setListLoading(true);
    setListError(null);
    try {
      const response = await fetchHistory({
        page,
        pageSize: PAGE_SIZE,
        prediction: predictionFilter,
        ...(mlTypeFilter ? { analysisType: mlTypeFilter } : {}),
        ...(debouncedMlSearch.trim() ? { search: debouncedMlSearch.trim() } : {}),
        ...(mlDateFrom ? { dateFrom: `${mlDateFrom}T00:00:00Z` } : {}),
        ...(mlDateTo ? { dateTo: `${mlDateTo}T23:59:59Z` } : {}),
      });
      if (!isMountedRef.current || seq !== mlReqSeqRef.current) return;
      setHistoryData(response);
    } catch (err: unknown) {
      if (!isMountedRef.current || seq !== mlReqSeqRef.current) return;
      const errObj = err as { message?: string; code?: string };
      setListError({
        message:
          errObj.message ??
          'Unable to load analysis history. Verify that PostgreSQL and the backend API are running.',
        code: errObj.code ?? null,
      });
      setHistoryData(null);
    } finally {
      if (isMountedRef.current && seq === mlReqSeqRef.current) {
        setListLoading(false);
      }
    }
  }, [page, predictionFilter, mlTypeFilter, debouncedMlSearch, mlDateFrom, mlDateTo]);

  const loadFactCheckHistory = useCallback(async () => {
    const seq = ++fcReqSeqRef.current;
    setFcLoading(true);
    setFcError(null);
    try {
      const response = await fetchFactCheckHistory({
        page: fcPage,
        pageSize: PAGE_SIZE,
        verdict: fcVerdictFilter,
        ...(fcTypeFilter ? { analysisType: fcTypeFilter } : {}),
        ...(debouncedFcSearch.trim() ? { search: debouncedFcSearch.trim() } : {}),
        ...(fcDateFrom ? { dateFrom: `${fcDateFrom}T00:00:00Z` } : {}),
        ...(fcDateTo ? { dateTo: `${fcDateTo}T23:59:59Z` } : {}),
      });
      if (!isMountedRef.current || seq !== fcReqSeqRef.current) return;
      setFcHistoryData(response);
    } catch (err: unknown) {
      if (!isMountedRef.current || seq !== fcReqSeqRef.current) return;
      const errObj = err as { message?: string; code?: string };
      setFcError({
        message:
          errObj.message ??
          'Unable to load saved fact-check reports. Verify PostgreSQL and API connectivity.',
        code: errObj.code ?? null,
      });
      setFcHistoryData(null);
    } finally {
      if (isMountedRef.current && seq === fcReqSeqRef.current) {
        setFcLoading(false);
      }
    }
  }, [fcPage, fcVerdictFilter, fcTypeFilter, debouncedFcSearch, fcDateFrom, fcDateTo]);

  useEffect(() => {
    if (activeTab === 'ml') {
      void loadMlHistory();
    } else {
      void loadFactCheckHistory();
    }
  }, [activeTab, loadMlHistory, loadFactCheckHistory]);

  const displayedMlItems = useMemo(() => {
    if (!historyData) return [];
    if (!predictionFilter) return historyData.items;
    return historyData.items.filter(
      (item) => item.prediction.toUpperCase() === predictionFilter,
    );
  }, [historyData, predictionFilter]);

  const groupedMlEntries = useMemo<GroupedEntry<HistorySummaryItem>[]>(
    () => groupByBatchId(displayedMlItems),
    [displayedMlItems],
  );

  const displayedFcItems = useMemo(() => {
    if (!fcHistoryData) return [];
    if (!fcVerdictFilter) return fcHistoryData.items;
    return fcHistoryData.items.filter((item) => item.overall_verdict === fcVerdictFilter);
  }, [fcHistoryData, fcVerdictFilter]);

  const groupedFcEntries = useMemo<GroupedEntry<FactCheckHistoryItem>[]>(
    () => groupByBatchId(displayedFcItems),
    [displayedFcItems],
  );

  const handleOpenDetail = async (analysisId: string) => {
    setDetailLoading(true);
    setDetailError(null);
    setFeedbackError(null);
    setActionMessage(null);
    try {
      const detail = await fetchHistoryDetail(analysisId);
      setSelectedDetail(detail);
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setDetailError({
        message: errObj.message ?? 'Failed to load analysis details.',
        code: errObj.code ?? null,
      });
    } finally {
      setDetailLoading(false);
    }
  };

  const handleDeleteMl = async (analysisId: string) => {
    setDeletingId(analysisId);
    setActionMessage(null);
    setListError(null);
    try {
      await deleteHistoryItem(analysisId);
      if (selectedDetail?.id === analysisId) {
        setSelectedDetail(null);
      }
      setActionMessage(`Analysis ${analysisId.slice(0, 8)} deleted along with its feedback.`);
      if (page > 1 && displayedMlItems.length === 1) {
        setPage((prev) => Math.max(1, prev - 1));
      } else {
        await loadMlHistory();
      }
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setListError({
        message: errObj.message ?? 'Failed to delete analysis record.',
        code: errObj.code ?? null,
      });
    } finally {
      setDeletingId(null);
    }
  };

  const handleSubmitFeedback = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!selectedDetail) return;

    setFeedbackSubmitting(true);
    setFeedbackError(null);
    setActionMessage(null);
    try {
      const created = await submitHistoryFeedback(selectedDetail.id, {
        feedback_type: feedbackType,
        comment: feedbackComment.trim() ? feedbackComment.trim() : null,
      });
      setSelectedDetail({
        ...selectedDetail,
        feedback_items: [created, ...selectedDetail.feedback_items],
      });
      setFeedbackComment('');
      setActionMessage('Feedback saved to PostgreSQL.');
      await loadMlHistory();
    } catch (err: unknown) {
      const errObj = err as { message?: string };
      setFeedbackError(errObj.message ?? 'Failed to submit feedback.');
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  const handleFilterChange = (nextFilter: PredictionLabel | '') => {
    setPredictionFilter(nextFilter);
    setPage(1);
    if (selectedDetail && nextFilter && selectedDetail.prediction !== nextFilter) {
      setSelectedDetail(null);
    }
  };

  const handleFcFilterChange = (nextVerdict: FactCheckVerdict | '') => {
    setFcVerdictFilter(nextVerdict);
    setFcPage(1);
    if (selectedReport && nextVerdict && selectedReport.overall_verdict !== nextVerdict) {
      setSelectedReport(null);
    }
  };

  const handleOpenFactReport = async (reportId: string) => {
    setReportLoading(true);
    setReportError(null);
    setFcActionMessage(null);
    try {
      const report = await fetchFactCheckReport(reportId);
      setSelectedReport(report);
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setReportError({
        message: errObj.message ?? 'Failed to load fact-check report.',
        code: errObj.code ?? null,
      });
    } finally {
      setReportLoading(false);
    }
  };

  const handleDeleteFactReport = async (reportId: string) => {
    setFcDeletingId(reportId);
    setFcError(null);
    setFcActionMessage(null);
    try {
      await deleteFactCheckReport(reportId);
      setPendingDeleteFcId(null);
      if (selectedReport?.report_id === reportId) {
        setSelectedReport(null);
      }
      setFcActionMessage(`Fact-check report ${reportId.slice(0, 8)} deleted.`);
      if (fcPage > 1 && displayedFcItems.length === 1) {
        setFcPage((prev) => Math.max(1, prev - 1));
      } else {
        await loadFactCheckHistory();
      }
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setFcError({
        message: errObj.message ?? 'Failed to delete fact-check report.',
        code: errObj.code ?? null,
      });
    } finally {
      setFcDeletingId(null);
    }
  };

  return (
    <div className="mx-auto w-full max-w-6xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-violet-500/30 bg-violet-500/10 px-3 py-1 text-xs font-medium text-violet-300">
            <Clock className="h-3.5 w-3.5" aria-hidden="true" />
            Persisted PostgreSQL History
          </span>
          <h1 className="mt-3 text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Analysis History
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Review your saved ML linguistic classifications and external evidence fact-check
            reports separately.
          </p>
        </div>

        <button
          type="button"
          onClick={() =>
            void (activeTab === 'ml' ? loadMlHistory() : loadFactCheckHistory())
          }
          disabled={activeTab === 'ml' ? listLoading : fcLoading}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-700/80 bg-slate-900/70 px-4 py-2.5 text-sm font-medium text-slate-200 transition hover:border-slate-600 hover:bg-slate-800 disabled:opacity-50"
        >
          <RefreshCw
            className={`h-4 w-4 ${
              (activeTab === 'ml' ? listLoading : fcLoading) ? 'animate-spin' : ''
            }`}
            aria-hidden="true"
          />
          Refresh
        </button>
      </div>

      {/* Separated Record-Type Tabs */}
      <div
        role="tablist"
        aria-label="History record types"
        className="flex flex-wrap gap-2 border-b border-slate-800/90 pb-3"
      >
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'ml'}
          onClick={() => switchTab('ml')}
          className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold transition ${
            activeTab === 'ml'
              ? 'bg-gradient-to-r from-violet-600 to-sky-600 text-white shadow-sm'
              : 'border border-slate-800 bg-slate-900/60 text-slate-300 hover:bg-slate-800 hover:text-white'
          }`}
        >
          <Scale className="h-4 w-4" aria-hidden="true" />
          <span>ML Analysis History</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'fact-check'}
          onClick={() => switchTab('fact-check')}
          className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold transition ${
            activeTab === 'fact-check'
              ? 'bg-gradient-to-r from-violet-600 to-sky-600 text-white shadow-sm'
              : 'border border-slate-800 bg-slate-900/60 text-slate-300 hover:bg-slate-800 hover:text-white'
          }`}
        >
          <FileSearch className="h-4 w-4" aria-hidden="true" />
          <span>Fact-Check Reports</span>
        </button>
      </div>

      {activeTab === 'ml' ? (
        <div role="tabpanel" aria-label="ML Analysis History" className="space-y-6">
          <section
            aria-label="History filters"
            className="glass-panel space-y-3 rounded-2xl p-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-2">
                <span className="mr-1 inline-flex items-center gap-1.5 text-xs font-medium text-slate-400">
                  <Filter className="h-3.5 w-3.5" aria-hidden="true" />
                  Filter Prediction:
                </span>
                {(['', 'TRUE', 'FALSE', 'UNCERTAIN'] as const).map((option) => {
                  const active = predictionFilter === option;
                  const label = option === '' ? 'All' : option;
                  return (
                    <button
                      key={label}
                      type="button"
                      aria-pressed={active}
                      onClick={() => handleFilterChange(option)}
                      className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                        active
                          ? 'bg-gradient-to-r from-violet-600 to-sky-600 text-white shadow-sm'
                          : 'border border-slate-700/80 bg-slate-900/60 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>

              {historyData ? (
                <div className="text-xs text-slate-400">
                  Showing{' '}
                  <span className="font-semibold text-slate-200">{displayedMlItems.length}</span> of{' '}
                  <span className="font-semibold text-slate-200">{historyData.total}</span> persisted
                  ML records
                </div>
              ) : null}
            </div>

            <div className="flex flex-wrap items-center gap-3 border-t border-slate-800/80 pt-3 text-xs">
              <label className="relative flex min-w-[200px] flex-1 items-center">
                <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                <input
                  type="search"
                  aria-label="Search ML history statements"
                  value={mlSearch}
                  onChange={(e) => {
                    setMlSearch(e.target.value);
                    setPage(1);
                  }}
                  placeholder="Search statements..."
                  className="w-full rounded-lg border border-slate-700/80 bg-slate-950/75 py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-violet-400 focus:outline-none"
                />
              </label>

              <select
                aria-label="Filter ML analysis type"
                value={mlTypeFilter}
                onChange={(e) => {
                  setMlTypeFilter(e.target.value);
                  setPage(1);
                }}
                className="rounded-lg border border-slate-700/80 bg-slate-950/75 px-2.5 py-1.5 text-xs text-slate-200"
              >
                <option value="">All ML Types</option>
                <option value="ml_single">ML Single</option>
                <option value="ml_batch">ML Batch</option>
                <option value="legacy">Legacy</option>
              </select>

              <input
                type="date"
                aria-label="ML history date from"
                value={mlDateFrom}
                onChange={(e) => {
                  setMlDateFrom(e.target.value);
                  setPage(1);
                }}
                className="rounded-lg border border-slate-700/80 bg-slate-950/75 px-2 py-1 text-xs text-slate-200"
              />
              <span className="text-slate-500">to</span>
              <input
                type="date"
                aria-label="ML history date to"
                value={mlDateTo}
                onChange={(e) => {
                  setMlDateTo(e.target.value);
                  setPage(1);
                }}
                className="rounded-lg border border-slate-700/80 bg-slate-950/75 px-2 py-1 text-xs text-slate-200"
              />
            </div>
          </section>

          {actionMessage ? (
            <div
              role="status"
              className="rounded-xl border border-emerald-500/35 bg-emerald-950/30 px-4 py-3 text-sm text-emerald-200"
            >
              {actionMessage}
            </div>
          ) : null}

          {listError ? (
            <ErrorMessage
              title="History Unavailable"
              message={listError.message}
              code={listError.code}
            />
          ) : null}

          {listLoading ? (
            <LoadingSkeleton rows={4} label="Loading persisted analysis history..." />
          ) : historyData && displayedMlItems.length === 0 ? (
            <div className="glass-panel rounded-2xl p-8 text-center">
              <h2 className="text-lg font-semibold text-white">No Persisted Analyses Found</h2>
              <p className="mx-auto mt-2 max-w-lg text-sm text-slate-400">
                {predictionFilter
                  ? `No stored ML analyses match prediction filter "${predictionFilter}".`
                  : 'Run an analysis in Detection Workspace or Batch Analysis to store results in PostgreSQL.'}
              </p>
            </div>
          ) : historyData ? (
            <div className="space-y-4">
              <div className="space-y-3">
                {groupedMlEntries.map((entry) => {
                  const renderMlRow = (item: HistorySummaryItem, compact = false) => {
                    const isSelected = selectedDetail?.id === item.id;
                    const typeInfo = analysisTypeBadge(item.analysis_type);
                    const isConfirming = pendingDeleteMlId === item.id;
                    return (
                      <article
                        key={item.id}
                        className={`${compact ? 'rounded-xl border border-slate-800/80 bg-slate-950/60 p-4' : 'glass-panel rounded-2xl p-5'} transition ${
                          isSelected ? 'border-violet-500/50 ring-1 ring-violet-500/30' : ''
                        }`}
                      >
                        <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
                          <div className="min-w-0 flex-1 space-y-2">
                            <div className="flex flex-wrap items-center gap-2.5">
                              {item.batch_index !== null && item.batch_index !== undefined ? (
                                <span className="font-mono text-xs text-slate-400">
                                  #{item.batch_index + 1}
                                </span>
                              ) : null}
                              <StatusBadge
                                variant={predictionToVariant(item.prediction)}
                                label={item.prediction}
                              />
                              <span className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${typeInfo.classes}`}>
                                {typeInfo.label}
                              </span>
                              <span className="rounded-md bg-slate-800/80 px-2 py-0.5 font-mono text-xs text-slate-300">
                                Confidence: {(item.confidence * 100).toFixed(1)}%
                              </span>
                              <span className="rounded-md bg-slate-800/60 px-2 py-0.5 font-mono text-xs text-slate-400">
                                {item.model_version}
                              </span>
                              <span className="text-xs text-slate-400">
                                {formatTimestamp(item.created_at)}
                              </span>
                              {item.feedback_count > 0 ? (
                                <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-xs text-sky-300">
                                  {item.feedback_count} feedback
                                </span>
                              ) : null}
                            </div>

                            <p className="break-words text-sm leading-relaxed text-slate-100">
                              {item.statement}
                            </p>
                          </div>

                          <div className="flex shrink-0 flex-wrap items-center gap-2">
                            <button
                              type="button"
                              onClick={() => void handleOpenDetail(item.id)}
                              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900/70 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:border-violet-500/50 hover:text-white"
                            >
                              <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                              Inspect
                            </button>
                            {isConfirming ? (
                              <>
                                <button
                                  type="button"
                                  disabled={deletingId === item.id}
                                  aria-label={`Confirm delete analysis ${item.id}`}
                                  onClick={() => {
                                    setPendingDeleteMlId(null);
                                    void handleDeleteMl(item.id);
                                  }}
                                  className="rounded-xl border border-rose-500/60 bg-rose-600/80 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
                                >
                                  {deletingId === item.id ? 'Deleting...' : 'Confirm Delete'}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setPendingDeleteMlId(null)}
                                  className="rounded-xl border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
                                >
                                  Cancel
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                onClick={() => setPendingDeleteMlId(item.id)}
                                disabled={deletingId === item.id}
                                aria-label={`Delete analysis ${item.id}`}
                                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/35 bg-rose-950/30 px-3 py-2 text-xs font-semibold text-rose-200 transition hover:bg-rose-900/40 disabled:opacity-50"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                                Delete
                              </button>
                            )}
                          </div>
                        </div>
                      </article>
                    );
                  };

                  if (entry.kind === 'single') {
                    return renderMlRow(entry.item);
                  }
                  const batchOpen = Boolean(expandedMlBatches[entry.batchId]);
                  const tCount = entry.items.filter((i) => i.prediction === 'TRUE').length;
                  const fCount = entry.items.filter((i) => i.prediction === 'FALSE').length;
                  const uCount = entry.items.filter((i) => i.prediction === 'UNCERTAIN').length;
                  return (
                    <section
                      key={entry.batchId}
                      aria-label={`ML batch group ${entry.batchId}`}
                      className="glass-panel space-y-3 rounded-2xl border border-indigo-500/35 p-5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="flex flex-wrap items-center gap-2.5 text-xs">
                          <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-0.5 font-semibold text-indigo-200">
                            <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                            ML Batch Run ({entry.items.length} items)
                          </span>
                          <span className="rounded bg-emerald-950/40 px-2 py-0.5 text-emerald-300">
                            TRUE: {tCount}
                          </span>
                          <span className="rounded bg-rose-950/40 px-2 py-0.5 text-rose-300">
                            FALSE: {fCount}
                          </span>
                          <span className="rounded bg-amber-950/40 px-2 py-0.5 text-amber-300">
                            UNCERTAIN: {uCount}
                          </span>
                          <span className="text-slate-400">{formatTimestamp(entry.createdAt)}</span>
                        </div>
                        <button
                          type="button"
                          aria-expanded={batchOpen}
                          onClick={() =>
                            setExpandedMlBatches((prev) => ({
                              ...prev,
                              [entry.batchId]: !prev[entry.batchId],
                            }))
                          }
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
                        >
                          <span>{batchOpen ? 'Collapse Batch' : 'Expand Batch'}</span>
                          {batchOpen ? (
                            <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                          ) : (
                            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                          )}
                        </button>
                      </div>
                      {batchOpen ? (
                        <div className="space-y-2.5 border-t border-slate-800/80 pt-3">
                          {entry.items.map((child) => renderMlRow(child, true))}
                        </div>
                      ) : null}
                    </section>
                  );
                })}
              </div>

              {historyData.total_pages > 1 ? (
                <div className="flex items-center justify-between rounded-2xl border border-slate-800/80 bg-slate-900/60 px-4 py-3 text-sm">
                  <span className="text-xs text-slate-400">
                    Page <span className="font-semibold text-slate-200">{historyData.page}</span> of{' '}
                    <span className="font-semibold text-slate-200">{historyData.total_pages}</span>
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setPage((p) => Math.max(1, p - 1))}
                      disabled={historyData.page <= 1}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-40"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                      Previous
                    </button>
                    <button
                      type="button"
                      onClick={() => setPage((p) => Math.min(historyData.total_pages, p + 1))}
                      disabled={historyData.page >= historyData.total_pages}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-40"
                    >
                      Next
                      <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}

          {detailLoading ? <LoadingSkeleton rows={3} label="Loading analysis details..." /> : null}

          {detailError ? (
            <ErrorMessage
              title="Could Not Load Analysis Detail"
              message={detailError.message}
              code={detailError.code}
            />
          ) : null}

          {selectedDetail ? (
            <section
              aria-label="Selected analysis details"
              className="glass-panel space-y-6 rounded-2xl border border-violet-500/40 p-6"
            >
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800/80 pb-4">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <h2 className="text-lg font-semibold text-white">Analysis Details</h2>
                    <StatusBadge
                      variant={predictionToVariant(selectedDetail.prediction)}
                      label={selectedDetail.prediction}
                    />
                    <span className="font-mono text-xs text-slate-400">
                      ID: {selectedDetail.id}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400">
                    Recorded {formatTimestamp(selectedDetail.created_at)} · Model{' '}
                    <span className="font-mono text-slate-300">{selectedDetail.model_version}</span>
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedDetail(null)}
                  aria-label="Close analysis details"
                  className="rounded-lg border border-slate-700 p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>

              <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-4">
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Analyzed Statement
                </p>
                <p className="mt-1.5 text-sm leading-relaxed text-slate-100">
                  {selectedDetail.statement}
                </p>
                {selectedDetail.abstained && selectedDetail.abstention_reason ? (
                  <p className="mt-2 rounded-lg border border-amber-500/30 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
                    Abstention Reason: {selectedDetail.abstention_reason}
                  </p>
                ) : null}
              </div>

              <ProbabilityChart
                probabilities={{
                  TRUE: selectedDetail.true_probability,
                  FALSE: selectedDetail.false_probability,
                }}
              />

              {selectedDetail.explanation ? (
                <ExplanationChart explanation={selectedDetail.explanation} />
              ) : null}

              <div className="space-y-4 border-t border-slate-800/80 pt-5">
                <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                  <MessageSquarePlus className="h-4 w-4 text-violet-400" aria-hidden="true" />
                  Submit Quality Feedback
                </h3>
                <form onSubmit={handleSubmitFeedback} className="space-y-3">
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => setFeedbackType('helpful')}
                      className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                        feedbackType === 'helpful'
                          ? 'border-emerald-500/60 bg-emerald-500/15 text-emerald-200'
                          : 'border-slate-700 bg-slate-900/60 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      <ThumbsUp className="h-3.5 w-3.5" aria-hidden="true" />
                      Helpful
                    </button>
                    <button
                      type="button"
                      onClick={() => setFeedbackType('not_helpful')}
                      className={`inline-flex items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                        feedbackType === 'not_helpful'
                          ? 'border-rose-500/60 bg-rose-500/15 text-rose-200'
                          : 'border-slate-700 bg-slate-900/60 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      <ThumbsDown className="h-3.5 w-3.5" aria-hidden="true" />
                      Not Helpful
                    </button>
                  </div>

                  <div>
                    <label
                      htmlFor="history-feedback-comment"
                      className="mb-1 block text-xs font-medium text-slate-400"
                    >
                      Optional Note (max 2000 characters)
                    </label>
                    <textarea
                      id="history-feedback-comment"
                      rows={2}
                      maxLength={2000}
                      value={feedbackComment}
                      onChange={(e) => setFeedbackComment(e.target.value)}
                      placeholder="Add feedback on prediction clarity or explanation quality..."
                      className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-violet-500 focus:outline-none"
                    />
                  </div>

                  {feedbackError ? (
                    <ErrorMessage title="Feedback Error" message={feedbackError} />
                  ) : null}

                  <button
                    type="submit"
                    disabled={feedbackSubmitting}
                    className="rounded-xl bg-gradient-to-r from-violet-600 to-sky-600 px-4 py-2 text-xs font-semibold text-white transition hover:from-violet-500 hover:to-sky-500 disabled:opacity-50"
                  >
                    {feedbackSubmitting ? 'Saving Feedback...' : 'Submit Feedback'}
                  </button>
                </form>

                {selectedDetail.feedback_items.length > 0 ? (
                  <div className="space-y-2 pt-2">
                    <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Recorded Feedback ({selectedDetail.feedback_items.length})
                    </p>
                    <div className="space-y-2">
                      {selectedDetail.feedback_items.map((fb) => (
                        <div
                          key={fb.id}
                          className="rounded-xl border border-slate-800/80 bg-slate-950/50 px-3.5 py-2.5 text-xs"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span
                              className={`font-semibold ${
                                fb.feedback_type === 'helpful'
                                  ? 'text-emerald-300'
                                  : 'text-rose-300'
                              }`}
                            >
                              {fb.feedback_type === 'helpful' ? 'Helpful' : 'Not Helpful'}
                            </span>
                            <span className="text-slate-500">{formatTimestamp(fb.created_at)}</span>
                          </div>
                          {fb.comment ? <p className="mt-1 text-slate-300">{fb.comment}</p> : null}
                        </div>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>

              <Disclaimer text={selectedDetail.disclaimer} />
            </section>
          ) : null}
        </div>
      ) : (
        <div role="tabpanel" aria-label="Fact-Check Reports" className="space-y-6">
          <section
            aria-label="Fact-check verdict filters"
            className="glass-panel space-y-3 rounded-2xl p-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-2">
                <span className="mr-1 inline-flex items-center gap-1.5 text-xs font-medium text-slate-400">
                  <Filter className="h-3.5 w-3.5" aria-hidden="true" />
                  Filter Verdict:
                </span>
                {(
                  [
                    { value: '', label: 'All' },
                    { value: 'SUPPORTED', label: 'SUPPORTED' },
                    { value: 'CONTRADICTED', label: 'CONTRADICTED' },
                    { value: 'MIXED_EVIDENCE', label: 'MIXED EVIDENCE' },
                    { value: 'INSUFFICIENT_EVIDENCE', label: 'INSUFFICIENT EVIDENCE' },
                  ] as const
                ).map((option) => {
                  const active = fcVerdictFilter === option.value;
                  return (
                    <button
                      key={option.label}
                      type="button"
                      aria-pressed={active}
                      onClick={() => handleFcFilterChange(option.value)}
                      className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                        active
                          ? 'bg-gradient-to-r from-violet-600 to-sky-600 text-white shadow-sm'
                          : 'border border-slate-700/80 bg-slate-900/60 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      {option.label}
                    </button>
                  );
                })}
              </div>

              {fcHistoryData ? (
                <div className="text-xs text-slate-400">
                  Showing{' '}
                  <span className="font-semibold text-slate-200">{displayedFcItems.length}</span> of{' '}
                  <span className="font-semibold text-slate-200">{fcHistoryData.total}</span> saved
                  fact-check reports
                </div>
              ) : null}
            </div>

            <div className="flex flex-wrap items-center gap-3 border-t border-slate-800/80 pt-3 text-xs">
              <label className="relative flex min-w-[200px] flex-1 items-center">
                <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                <input
                  type="search"
                  aria-label="Search fact-check history claims"
                  value={fcSearch}
                  onChange={(e) => {
                    setFcSearch(e.target.value);
                    setFcPage(1);
                  }}
                  placeholder="Search claims..."
                  className="w-full rounded-lg border border-slate-700/80 bg-slate-950/75 py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-sky-400 focus:outline-none"
                />
              </label>

              <select
                aria-label="Filter evidence analysis type"
                value={fcTypeFilter}
                onChange={(e) => {
                  setFcTypeFilter(e.target.value);
                  setFcPage(1);
                }}
                className="rounded-lg border border-slate-700/80 bg-slate-950/75 px-2.5 py-1.5 text-xs text-slate-200"
              >
                <option value="">All Evidence Types</option>
                <option value="evidence_single">Evidence Single</option>
                <option value="evidence_batch">Evidence Batch</option>
                <option value="legacy">Legacy</option>
              </select>

              <input
                type="date"
                aria-label="Fact-check history date from"
                value={fcDateFrom}
                onChange={(e) => {
                  setFcDateFrom(e.target.value);
                  setFcPage(1);
                }}
                className="rounded-lg border border-slate-700/80 bg-slate-950/75 px-2 py-1 text-xs text-slate-200"
              />
              <span className="text-slate-500">to</span>
              <input
                type="date"
                aria-label="Fact-check history date to"
                value={fcDateTo}
                onChange={(e) => {
                  setFcDateTo(e.target.value);
                  setFcPage(1);
                }}
                className="rounded-lg border border-slate-700/80 bg-slate-950/75 px-2 py-1 text-xs text-slate-200"
              />
            </div>
          </section>

          {fcActionMessage ? (
            <div
              role="status"
              className="rounded-xl border border-emerald-500/35 bg-emerald-950/30 px-4 py-3 text-sm text-emerald-200"
            >
              {fcActionMessage}
            </div>
          ) : null}

          {fcError ? (
            <ErrorMessage
              title="Fact-Check History Unavailable"
              message={fcError.message}
              code={fcError.code}
            />
          ) : null}

          {fcLoading ? (
            <LoadingSkeleton rows={4} label="Loading saved fact-check reports..." />
          ) : fcHistoryData && displayedFcItems.length === 0 ? (
            <div className="glass-panel rounded-2xl p-8 text-center">
              <h2 className="text-lg font-semibold text-white">No Fact-Check Reports Found</h2>
              <p className="mx-auto mt-2 max-w-lg text-sm text-slate-400">
                {fcVerdictFilter
                  ? `No saved fact-check reports match verdict "${fcVerdictFilter.replace(/_/g, ' ')}".`
                  : 'Run an investigation in the Fact Check workspace to save evidence reports here.'}
              </p>
            </div>
          ) : fcHistoryData ? (
            <div className="space-y-4">
              <div className="space-y-3">
                {groupedFcEntries.map((entry) => {
                  const renderFcRow = (item: FactCheckHistoryItem, compact = false) => {
                    const badge = verdictToBadge(item.overall_verdict);
                    const typeInfo = analysisTypeBadge(item.analysis_type);
                    const isSelected = selectedReport?.report_id === item.id;
                    const isConfirming = pendingDeleteFcId === item.id;
                    return (
                      <article
                        key={item.id}
                        className={`${compact ? 'rounded-xl border border-slate-800/80 bg-slate-950/60 p-4' : 'glass-panel rounded-2xl p-5'} transition ${
                          isSelected ? 'border-sky-500/50 ring-1 ring-sky-500/30' : ''
                        }`}
                      >
                        <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
                          <div className="min-w-0 flex-1 space-y-2">
                            <div className="flex flex-wrap items-center gap-2.5">
                              {item.batch_index !== null && item.batch_index !== undefined ? (
                                <span className="font-mono text-xs text-slate-400">
                                  #{item.batch_index + 1}
                                </span>
                              ) : null}
                              <StatusBadge variant={badge.variant} label={badge.label} />
                              <span className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${typeInfo.classes}`}>
                                {typeInfo.label}
                              </span>
                              <span className="rounded-md border border-slate-700 bg-slate-900/70 px-2 py-0.5 font-mono text-xs text-slate-300">
                                Provider: {item.provider_name}
                                {item.provider_is_mock ? ' (Mock)' : ''}
                              </span>
                              <span className="rounded-md bg-slate-800/70 px-2 py-0.5 text-xs text-slate-300">
                                {item.claim_count} {item.claim_count === 1 ? 'claim' : 'claims'}
                              </span>
                              <span className="text-xs text-slate-400">
                                {formatTimestamp(item.created_at)}
                              </span>
                            </div>

                            <p className="break-words text-sm leading-relaxed text-slate-100">
                              {item.input_text}
                            </p>
                            <p className="text-xs text-slate-400">{item.summary}</p>
                          </div>

                          <div className="flex shrink-0 flex-wrap items-center gap-2">
                            <button
                              type="button"
                              onClick={() => void handleOpenFactReport(item.id)}
                              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900/70 px-3 py-2 text-xs font-semibold text-slate-200 transition hover:border-sky-500/50 hover:text-white"
                            >
                              <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                              Open Report
                            </button>
                            {isConfirming ? (
                              <>
                                <button
                                  type="button"
                                  disabled={fcDeletingId === item.id}
                                  aria-label={`Confirm delete fact-check report ${item.id}`}
                                  onClick={() => {
                                    setPendingDeleteFcId(null);
                                    void handleDeleteFactReport(item.id);
                                  }}
                                  className="rounded-xl border border-rose-500/60 bg-rose-600/80 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
                                >
                                  {fcDeletingId === item.id ? 'Deleting...' : 'Confirm Delete'}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setPendingDeleteFcId(null)}
                                  className="rounded-xl border border-slate-700 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
                                >
                                  Cancel
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                onClick={() => setPendingDeleteFcId(item.id)}
                                disabled={fcDeletingId === item.id}
                                aria-label={`Delete fact-check report ${item.id}`}
                                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/35 bg-rose-950/30 px-3 py-2 text-xs font-semibold text-rose-200 transition hover:bg-rose-900/40 disabled:opacity-50"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                                Delete
                              </button>
                            )}
                          </div>
                        </div>
                      </article>
                    );
                  };

                  if (entry.kind === 'single') {
                    return renderFcRow(entry.item);
                  }
                  const batchOpen = Boolean(expandedFcBatches[entry.batchId]);
                  const supCount = entry.items.filter((i) => i.overall_verdict === 'SUPPORTED').length;
                  const conCount = entry.items.filter((i) => i.overall_verdict === 'CONTRADICTED').length;
                  const mixCount = entry.items.filter((i) => i.overall_verdict === 'MIXED_EVIDENCE').length;
                  const insCount = entry.items.filter((i) => i.overall_verdict === 'INSUFFICIENT_EVIDENCE').length;
                  return (
                    <section
                      key={entry.batchId}
                      aria-label={`Evidence batch group ${entry.batchId}`}
                      className="glass-panel space-y-3 rounded-2xl border border-cyan-500/35 p-5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="flex flex-wrap items-center gap-2.5 text-xs">
                          <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-0.5 font-semibold text-cyan-200">
                            <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                            Evidence Batch Run ({entry.items.length} items)
                          </span>
                          <span className="rounded bg-emerald-950/40 px-2 py-0.5 text-emerald-300">
                            Supported: {supCount}
                          </span>
                          <span className="rounded bg-rose-950/40 px-2 py-0.5 text-rose-300">
                            Contradicted: {conCount}
                          </span>
                          {mixCount > 0 ? (
                            <span className="rounded bg-amber-950/40 px-2 py-0.5 text-amber-300">
                              Mixed: {mixCount}
                            </span>
                          ) : null}
                          <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
                            Insufficient: {insCount}
                          </span>
                          <span className="text-slate-400">{formatTimestamp(entry.createdAt)}</span>
                        </div>
                        <button
                          type="button"
                          aria-expanded={batchOpen}
                          onClick={() =>
                            setExpandedFcBatches((prev) => ({
                              ...prev,
                              [entry.batchId]: !prev[entry.batchId],
                            }))
                          }
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
                        >
                          <span>{batchOpen ? 'Collapse Batch' : 'Expand Batch'}</span>
                          {batchOpen ? (
                            <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                          ) : (
                            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                          )}
                        </button>
                      </div>
                      {batchOpen ? (
                        <div className="space-y-2.5 border-t border-slate-800/80 pt-3">
                          {entry.items.map((child) => renderFcRow(child, true))}
                        </div>
                      ) : null}
                    </section>
                  );
                })}
              </div>

              {fcHistoryData.total_pages > 1 ? (
                <div className="flex items-center justify-between rounded-2xl border border-slate-800/80 bg-slate-900/60 px-4 py-3 text-sm">
                  <span className="text-xs text-slate-400">
                    Page <span className="font-semibold text-slate-200">{fcHistoryData.page}</span> of{' '}
                    <span className="font-semibold text-slate-200">
                      {fcHistoryData.total_pages}
                    </span>
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setFcPage((p) => Math.max(1, p - 1))}
                      disabled={fcHistoryData.page <= 1}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-40"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                      Previous
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setFcPage((p) => Math.min(fcHistoryData.total_pages, p + 1))
                      }
                      disabled={fcHistoryData.page >= fcHistoryData.total_pages}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-40"
                    >
                      Next
                      <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}

          {reportLoading ? <LoadingSkeleton rows={3} label="Loading fact-check report..." /> : null}

          {reportError ? (
            <ErrorMessage
              title="Could Not Load Fact-Check Report"
              message={reportError.message}
              code={reportError.code}
            />
          ) : null}

          {selectedReport ? (
            <section
              aria-label="Selected fact-check report"
              className="glass-panel space-y-5 rounded-2xl border border-sky-500/40 p-6"
            >
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800/80 pb-4">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <h2 className="text-lg font-semibold text-white">Fact-Check Report</h2>
                    <StatusBadge
                      variant={verdictToBadge(selectedReport.overall_verdict).variant}
                      label={verdictToBadge(selectedReport.overall_verdict).label}
                    />
                    <span className="font-mono text-xs text-slate-400">
                      Provider: {selectedReport.provider_name}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400">
                    Recorded {formatTimestamp(selectedReport.created_at)}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedReport(null)}
                  aria-label="Close fact-check report"
                  className="rounded-lg border border-slate-700 p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>

              <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-4">
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Submitted Claim / Text
                </p>
                <p className="mt-1.5 text-sm text-slate-100">{selectedReport.input_text}</p>
                <p className="mt-2 text-xs text-slate-300">{selectedReport.summary}</p>
              </div>

              <div className="space-y-4">
                {selectedReport.claims.map((claim) => {
                  const claimBadge = verdictToBadge(claim.verdict);
                  return (
                    <div
                      key={claim.claim_id}
                      className="space-y-3 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-300">
                          Claim #{claim.claim_index + 1}
                        </span>
                        <div className="flex flex-wrap items-center gap-2">
                          {claim.evidence_strength ? (
                            <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] font-medium capitalize text-slate-300">
                              {claim.evidence_strength} evidence
                            </span>
                          ) : null}
                          <StatusBadge variant={claimBadge.variant} label={claimBadge.label} />
                        </div>
                      </div>
                      <p className="text-sm font-medium text-white">{claim.original_text}</p>
                      <p className="text-xs text-slate-300">{claim.explanation}</p>
                      {claim.component_analysis_status === 'unavailable_persisted_snapshot' ? (
                        <p className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs text-slate-400">
                          {claim.component_analysis_note ||
                            'Component-level results are not available in the saved snapshot. Rerunning the fact-check can generate a fresh breakdown.'}
                        </p>
                      ) : null}
                      <div className="flex flex-wrap gap-2 text-[11px] text-slate-400">
                        <span>Sources: {claim.total_source_count ?? 0}</span>
                        <span>· Unique publishers: {claim.unique_publisher_count ?? 0}</span>
                        <span>· Primary: {claim.primary_source_count ?? 0}</span>
                        <span>· Secondary: {claim.secondary_source_count ?? 0}</span>
                      </div>

                      {claim.citations.length > 0 ? (
                        <div className="space-y-1.5 border-t border-slate-800/80 pt-2">
                          <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                            Source Citations
                          </p>
                          <ul className="space-y-1">
                            {claim.citations.map((cit) => (
                              <li
                                key={cit.evidence_id}
                                className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300"
                              >
                                {isSafeHttpUrl(cit.url) ? (
                                  <a
                                    href={cit.url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="inline-flex items-center gap-1 text-sky-300 hover:underline"
                                  >
                                    <span>{cit.title}</span>
                                    <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
                                  </a>
                                ) : (
                                  <span className="text-slate-300">
                                    {cit.title} [unsafe URL blocked]
                                  </span>
                                )}
                                <span className="font-mono text-[11px] text-slate-400">
                                  {cit.publisher_domain} · {cit.classification}
                                  {cit.publication_date ? ` · ${cit.publication_date}` : ''}
                                </span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      ) : null}
                    </div>
                  );
                })}
              </div>

              {selectedReport.ml_linguistic_assessment ? (
                <div className="rounded-xl border border-slate-800/80 bg-slate-900/50 p-4 text-xs text-slate-300">
                  <p className="font-semibold text-slate-200">
                    Separate ML Linguistic Snapshot (Non-Factual Pattern Signal)
                  </p>
                  <p className="mt-1">
                    Prediction: <span className="font-mono">{selectedReport.ml_linguistic_assessment.prediction ?? 'N/A'}</span>
                    {selectedReport.ml_linguistic_assessment.confidence !== null
                      ? ` · Confidence: ${(selectedReport.ml_linguistic_assessment.confidence * 100).toFixed(1)}%`
                      : ''}
                    {` · Model: ${selectedReport.ml_linguistic_assessment.model_version}`}
                  </p>
                </div>
              ) : null}

              <Disclaimer text={selectedReport.disclaimer} />
            </section>
          ) : null}
        </div>
      )}
    </div>
  );
};
