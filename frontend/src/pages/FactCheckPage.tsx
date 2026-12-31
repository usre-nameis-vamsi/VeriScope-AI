import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Brain,
  Building2,
  CheckCircle2,
  Clock,
  ExternalLink,
  FileSearch,
  HelpCircle,
  Info,
  Newspaper,
  RefreshCw,
  Scale,
  ShieldCheck,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import { Link, useLocation, useSearchParams } from 'react-router-dom';
import {
  analyzeFactCheck,
  deleteFactCheckReport,
  fetchFactCheckHistory,
  fetchFactCheckReport,
} from '../api/client';
import { Disclaimer } from '../components/Disclaimer';
import { ErrorMessage } from '../components/ErrorMessage';
import { LoadingSkeleton } from '../components/LoadingSkeleton';
import { StatusBadge, type BadgeVariant } from '../components/StatusBadge';
import { useAuth } from '../context/AuthContext';
import type {
  EvidenceItem,
  FactCheckHistoryListResponse,
  FactCheckReportResponse,
  FactCheckVerdict,
} from '../types/api';

const MAX_CHARS = 10000;

function verdictStyle(verdict: FactCheckVerdict): {
  label: string;
  badgeClass: string;
  Icon: React.FC<{ className?: string }>;
} {
  switch (verdict) {
    case 'SUPPORTED':
      return {
        label: 'SUPPORTED',
        badgeClass: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
        Icon: CheckCircle2,
      };
    case 'CONTRADICTED':
      return {
        label: 'CONTRADICTED',
        badgeClass: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
        Icon: XCircle,
      };
    case 'MIXED_EVIDENCE':
      return {
        label: 'MIXED EVIDENCE',
        badgeClass: 'border-amber-500/40 bg-amber-500/15 text-amber-300',
        Icon: AlertTriangle,
      };
    default:
      return {
        label: 'INSUFFICIENT EVIDENCE',
        badgeClass: 'border-slate-600/60 bg-slate-800/80 text-slate-300',
        Icon: HelpCircle,
      };
  }
}

function isSafeHttpUrl(url: string): boolean {
  return /^https?:\/\//i.test(url.trim());
}

function mlVariant(pred: string | null): BadgeVariant {
  if (pred === 'TRUE') return 'true';
  if (pred === 'FALSE') return 'false';
  if (pred === 'UNCERTAIN') return 'uncertain';
  return 'neutral';
}

function formatShortDate(iso: string): string {
  const dt = new Date(iso);
  return Number.isNaN(dt.getTime()) ? iso : dt.toLocaleDateString();
}

function classificationBadge(cls: EvidenceItem['classification']): {
  label: string;
  classes: string;
} {
  switch (cls) {
    case 'SUPPORTING':
      return {
        label: 'SUPPORTING',
        classes: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
      };
    case 'CONTRADICTING':
      return {
        label: 'CONTRADICTING',
        classes: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
      };
    case 'NEUTRAL':
      return {
        label: 'NEUTRAL',
        classes: 'border-sky-500/40 bg-sky-500/15 text-sky-300',
      };
    default:
      return {
        label: 'INSUFFICIENT INFORMATION',
        classes: 'border-slate-600/60 bg-slate-800/80 text-slate-300',
      };
  }
}

function qualityBadge(level?: string): { label: string; classes: string } {
  if (level === 'high_provenance') {
    return {
      label: 'High Provenance',
      classes: 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300',
    };
  }
  if (level === 'limited_provenance') {
    return {
      label: 'Limited Provenance',
      classes: 'border-amber-500/35 bg-amber-500/10 text-amber-300',
    };
  }
  return {
    label: 'Standard Provenance',
    classes: 'border-sky-500/35 bg-sky-500/10 text-sky-300',
  };
}

function formatOfficialStatus(status?: string): string | null {
  switch (status) {
    case 'official_primary_record':
      return 'Official Primary Record';
    case 'original_research_or_dataset':
      return 'Original Research / Dataset';
    case 'secondary_academic_literature':
      return 'Secondary Academic Literature';
    case 'recognized_secondary_reporting':
      return 'Secondary News / Reference';
    case 'simulated_mock':
      return 'Mock Fixture';
    case 'general_web':
      return 'General Web Source';
    default:
      return null;
  }
}

function stanceReasonLabel(cls: EvidenceItem['classification']): string {
  switch (cls) {
    case 'SUPPORTING':
      return 'Why Supporting: ';
    case 'CONTRADICTING':
      return 'Why Contradicting: ';
    case 'NEUTRAL':
      return 'Why Neutral / Uncertain: ';
    default:
      return 'Why Insufficient: ';
  }
}

function evidenceStrengthStyle(level?: string): { label: string; classes: string } {
  switch (level) {
    case 'strong':
      return {
        label: 'Strong Evidence',
        classes: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
      };
    case 'moderate':
      return {
        label: 'Moderate Evidence',
        classes: 'border-sky-500/40 bg-sky-500/15 text-sky-300',
      };
    case 'weak':
      return {
        label: 'Weak / Contested Evidence',
        classes: 'border-amber-500/40 bg-amber-500/15 text-amber-300',
      };
    default:
      return {
        label: 'Insufficient Evidence',
        classes: 'border-slate-600/60 bg-slate-800/80 text-slate-300',
      };
  }
}

function temporalBadge(tag?: EvidenceItem['temporal_relevance']): { label: string; classes: string } | null {
  if (tag === 'potentially_outdated') {
    return {
      label: 'Potentially Outdated',
      classes: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
    };
  }
  if (tag === 'historical_appropriate') {
    return {
      label: 'Historical Record',
      classes: 'border-sky-500/35 bg-sky-500/10 text-sky-300',
    };
  }
  return null;
}

interface EvidenceTierSectionProps {
  title: string;
  subtitle: string;
  items: EvidenceItem[];
  tierTone: 'primary' | 'secondary';
  Icon: React.FC<{ className?: string }>;
}

const EvidenceTierSection: React.FC<EvidenceTierSectionProps> = ({
  title,
  subtitle,
  items,
  tierTone,
  Icon,
}) => {
  if (items.length === 0) return null;
  const headerAccent =
    tierTone === 'primary'
      ? 'border-sky-500/30 bg-sky-950/20 text-sky-300'
      : 'border-slate-700/80 bg-slate-900/50 text-slate-200';

  return (
    <div className={`space-y-3 rounded-xl border p-4 ${headerAccent}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider">
            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{title}</span>
          </h4>
          <p className="mt-0.5 text-[11px] text-slate-400">{subtitle}</p>
        </div>
        <span className="rounded-full bg-slate-800/90 px-2.5 py-0.5 text-xs font-semibold text-slate-200">
          {items.length}
        </span>
      </div>

      <div className="space-y-2.5">
        {items.map((ev) => {
          const clsBadge = classificationBadge(ev.classification);
          const qBadge = qualityBadge(ev.source_quality_level);
          const displayDomain = ev.normalized_domain || ev.publisher_domain;
          const displayPublisher = ev.publisher || ev.publisher_domain;

          return (
            <article
              key={ev.id}
              className="space-y-2.5 rounded-xl border border-slate-800/90 bg-slate-950/75 p-4"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="min-w-0 flex-1 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${clsBadge.classes}`}
                    >
                      {clsBadge.label}
                    </span>
                    <span className="rounded-full border border-violet-500/30 bg-violet-500/10 px-2 py-0.5 text-[10px] font-semibold uppercase text-violet-200">
                      {ev.source_tier === 'primary' ? 'Primary Source' : 'Secondary Source'}
                    </span>
                    {formatOfficialStatus(ev.official_status) ? (
                      <span className="rounded-full border border-slate-700 bg-slate-900/90 px-2 py-0.5 text-[10px] text-slate-300">
                        {formatOfficialStatus(ev.official_status)}
                      </span>
                    ) : null}
                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${qBadge.classes}`}
                    >
                      <ShieldCheck className="h-3 w-3" aria-hidden="true" />
                      <span>{qBadge.label}</span>
                    </span>
                    {ev.is_mock ? (
                      <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[10px] text-amber-300">
                        Simulated Mock
                      </span>
                    ) : null}
                    {ev.is_syndicated_duplicate ? (
                      <span className="rounded-full border border-amber-500/40 bg-amber-950/40 px-2 py-0.5 text-[10px] text-amber-200">
                        Syndicated / Duplicate
                      </span>
                    ) : null}
                    {temporalBadge(ev.temporal_relevance) ? (
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${temporalBadge(ev.temporal_relevance)!.classes}`}
                      >
                        {temporalBadge(ev.temporal_relevance)!.label}
                      </span>
                    ) : null}
                  </div>

                  {isSafeHttpUrl(ev.url) ? (
                    <a
                      href={ev.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1.5 text-sm font-semibold text-sky-300 hover:text-sky-200 hover:underline"
                    >
                      <span>{ev.title}</span>
                      <ExternalLink className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    </a>
                  ) : (
                    <span className="text-sm font-semibold text-slate-200">{ev.title}</span>
                  )}

                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400">
                    <span>
                      Publisher:{' '}
                      <span className="font-medium text-slate-200">{displayPublisher}</span>
                    </span>
                    <span>
                      Domain: <span className="font-mono text-slate-300">{displayDomain}</span>
                    </span>
                    <span>
                      Published:{' '}
                      {ev.publication_date ? (
                        <span className="text-slate-200">{ev.publication_date}</span>
                      ) : (
                        <span className="italic text-slate-500">Unavailable</span>
                      )}
                    </span>
                    <span>
                      Retrieved:{' '}
                      <span className="text-slate-300">{formatShortDate(ev.retrieved_at)}</span>
                      {ev.source_metadata?.cache_hit === true ? (
                        <span className="ml-1 text-[10px] text-sky-400">(cached)</span>
                      ) : null}
                    </span>
                    <span>
                      Author:{' '}
                      {ev.author ? (
                        <span className="text-slate-200">{ev.author}</span>
                      ) : (
                        <span className="italic text-slate-500">Unavailable</span>
                      )}
                    </span>
                    <span className="rounded bg-slate-800/80 px-1.5 py-0.5 text-[11px] text-slate-300">
                      {ev.directness}
                    </span>
                  </div>
                </div>
              </div>

              {ev.excerpt ? (
                <p className="text-xs leading-relaxed text-slate-300">{ev.excerpt}</p>
              ) : null}

              <div className="space-y-1 rounded-lg bg-slate-900/80 px-3 py-2 text-xs text-slate-400">
                <p>
                  <span className="font-semibold text-slate-200">
                    {stanceReasonLabel(ev.classification)}
                  </span>
                  {ev.classification_reason}
                </p>
                {ev.source_quality_rationale ? (
                  <p>
                    <span className="font-semibold text-slate-300">Source Quality: </span>
                    {ev.source_quality_rationale}
                  </p>
                ) : null}
                {ev.independence_note ? (
                  <p className="text-amber-300/90">
                    <span className="font-semibold">Independence Note: </span>
                    {ev.independence_note}
                  </p>
                ) : null}
                {ev.shared_origin_source && ev.shared_origin_reason ? (
                  <p className="text-amber-200/85">
                    <span className="font-semibold">Shared Origin ({ev.shared_origin_source}): </span>
                    {ev.shared_origin_reason}
                  </p>
                ) : null}
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
};

export const FactCheckPage: React.FC = () => {
  const { isAuthenticated } = useAuth();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const navState = (location.state as { prefillText?: string; from?: string } | null) ?? null;
  const queryPrefill = searchParams.get('statement') ?? searchParams.get('text') ?? '';
  const routePrefill =
    typeof navState?.prefillText === 'string' && navState.prefillText.trim()
      ? navState.prefillText
      : queryPrefill;

  const [text, setText] = useState(routePrefill);
  const [prefillNotice, setPrefillNotice] = useState<string | null>(
    routePrefill
      ? 'Statement prefilled from Detection Workspace. Review the claim and click Analyze Claim to run evidence verification.'
      : null,
  );
  const [includeMlComparison, setIncludeMlComparison] = useState(true);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<{ message: string; code?: string | null } | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [report, setReport] = useState<FactCheckReportResponse | null>(null);
  const analyzeInFlightRef = useRef(false);
  const analyzeSeqRef = useRef(0);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      analyzeSeqRef.current += 1;
    };
  }, []);

  useEffect(() => {
    if (!routePrefill) {
      return;
    }
    setText(routePrefill);
    setReport(null);
    setValidationError(null);
    setApiError(null);
    setPrefillNotice(
      navState?.from === 'detection-workspace'
        ? 'Statement prefilled from Detection Workspace. Review the claim and click Analyze Claim to run evidence verification.'
        : 'Statement prefilled from link parameters. Review and click Analyze Claim when ready.',
    );
  }, [routePrefill, navState?.from, location.key]);

  const [historyData, setHistoryData] = useState<FactCheckHistoryListResponse | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [loadingReportId, setLoadingReportId] = useState<string | null>(null);

  const loadFactCheckHistory = useCallback(async () => {
    if (!isAuthenticated) {
      setHistoryData(null);
      return;
    }
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const data = await fetchFactCheckHistory({ page: 1, pageSize: 10 });
      setHistoryData(data);
    } catch (err: unknown) {
      const errObj = err as { message?: string };
      setHistoryError(errObj.message ?? 'Could not load saved fact-check history.');
    } finally {
      setHistoryLoading(false);
    }
  }, [isAuthenticated]);

  useEffect(() => {
    void loadFactCheckHistory();
  }, [loadFactCheckHistory]);

  const handleCancelAnalyze = () => {
    if (!analyzeInFlightRef.current) return;
    analyzeSeqRef.current += 1;
    analyzeInFlightRef.current = false;
    setAnalyzing(false);
    setApiError(null);
  };

  const handleAnalyze = async (event: React.FormEvent) => {
    event.preventDefault();
    if (analyzing || analyzeInFlightRef.current) {
      return;
    }
    setValidationError(null);
    setApiError(null);

    if (!text.trim()) {
      setValidationError('Please enter a statement or article excerpt to fact-check.');
      return;
    }
    if (text.length > MAX_CHARS) {
      setValidationError(`Text cannot exceed ${MAX_CHARS.toLocaleString()} characters.`);
      return;
    }

    analyzeInFlightRef.current = true;
    const reqId = ++analyzeSeqRef.current;
    setAnalyzing(true);
    try {
      const result = await analyzeFactCheck({
        text,
        include_ml_comparison: includeMlComparison,
      });
      if (!isMountedRef.current || reqId !== analyzeSeqRef.current) return;
      setReport(result);
      if (isAuthenticated && result.persisted) {
        void loadFactCheckHistory();
      }
    } catch (err: unknown) {
      if (!isMountedRef.current || reqId !== analyzeSeqRef.current) return;
      const errObj = err as { message?: string; code?: string };
      setApiError({
        message: errObj.message ?? 'Fact-checking request failed.',
        code: errObj.code ?? null,
      });
    } finally {
      if (isMountedRef.current && reqId === analyzeSeqRef.current) {
        analyzeInFlightRef.current = false;
        setAnalyzing(false);
      }
    }
  };

  const handleOpenSavedReport = async (reportId: string) => {
    setLoadingReportId(reportId);
    setApiError(null);
    try {
      const loaded = await fetchFactCheckReport(reportId);
      setReport(loaded);
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setApiError({
        message: errObj.message ?? 'Could not load saved fact-check report.',
        code: errObj.code ?? null,
      });
    } finally {
      setLoadingReportId(null);
    }
  };

  const handleDeleteSavedReport = async (reportId: string) => {
    setDeletingId(reportId);
    setHistoryError(null);
    try {
      await deleteFactCheckReport(reportId);
      setConfirmDeleteId(null);
      if (report?.report_id === reportId) {
        setReport(null);
      }
      await loadFactCheckHistory();
    } catch (err: unknown) {
      const errObj = err as { message?: string };
      setHistoryError(errObj.message ?? 'Failed to delete fact-check report.');
    } finally {
      setDeletingId(null);
    }
  };

  const overallMeta = report ? verdictStyle(report.overall_verdict) : null;

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-4 py-8 sm:px-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 text-xs font-medium text-sky-300">
            <Scale className="h-3.5 w-3.5" aria-hidden="true" />
            Phase 6 · Evidence Retrieval &amp; Claim Investigation
          </span>
          <h1 className="mt-3 text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Fact-Checking &amp; Evidence Workspace
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Evidence-based assessment using retrieved sources and claim-level analysis.
          </p>
        </div>
      </div>

      <section aria-label="Fact-check claim input" className="glass-panel rounded-2xl p-6">
        <form onSubmit={handleAnalyze} className="space-y-4">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor="fact-check-input" className="text-sm font-semibold text-white">
              Claim or Article Excerpt
            </label>
            <span className="font-mono text-xs text-slate-400">
              {text.length.toLocaleString()} / {MAX_CHARS.toLocaleString()}
            </span>
          </div>

          <textarea
            id="fact-check-input"
            rows={4}
            maxLength={MAX_CHARS}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste a political claim, news headline, or multi-sentence article excerpt to extract factual claims and compare against external sources..."
            className="w-full rounded-xl border border-slate-700/80 bg-slate-950/75 px-4 py-3 text-sm text-slate-100 placeholder-slate-500 focus:border-sky-400 focus:outline-none focus:ring-1 focus:ring-sky-400/40"
          />

          {prefillNotice ? (
            <div
              role="note"
              className="flex items-start gap-2 rounded-xl border border-sky-500/30 bg-sky-950/25 px-3.5 py-2.5 text-xs text-sky-200"
            >
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" aria-hidden="true" />
              <span>{prefillNotice}</span>
            </div>
          ) : null}

          <div className="flex flex-wrap items-center justify-between gap-4">
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={includeMlComparison}
                onChange={(e) => setIncludeMlComparison(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-violet-500 focus:ring-violet-500"
              />
              <span>Show separate ML linguistic baseline alongside evidence assessment</span>
            </label>

            <div className="flex items-center gap-2.5">
              <button
                type="button"
                disabled={analyzing}
                onClick={() => {
                  setText('');
                  setPrefillNotice(null);
                  setValidationError(null);
                  setApiError(null);
                  setReport(null);
                }}
                className="rounded-xl border border-slate-700 bg-slate-900/70 px-4 py-2 text-sm font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-50"
              >
                Clear
              </button>
              {analyzing ? (
                <button
                  type="button"
                  onClick={handleCancelAnalyze}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-950/30 px-4 py-2 text-sm font-medium text-rose-200 transition hover:bg-rose-900/40"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                  Cancel
                </button>
              ) : null}
              <button
                type="submit"
                disabled={analyzing}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 via-indigo-600 to-sky-600 px-5 py-2 text-sm font-semibold text-white shadow-lg shadow-indigo-600/20 transition hover:from-violet-500 hover:to-sky-500 disabled:opacity-50"
              >
                <FileSearch className="h-4 w-4" aria-hidden="true" />
                {analyzing ? 'Investigating Evidence...' : 'Analyze Claim'}
              </button>
            </div>
          </div>

          {validationError ? (
            <ErrorMessage title="Validation Error" message={validationError} />
          ) : null}

          {apiError ? (
            <ErrorMessage title="Fact-Check Request Failed" message={apiError.message} code={apiError.code} />
          ) : null}
        </form>
      </section>

      {analyzing ? (
        <div role="status" aria-label="Retrieving external evidence" className="space-y-3">
          <div className="rounded-xl border border-sky-500/30 bg-sky-950/25 px-4 py-3 text-xs text-sky-200">
            Extracting factual claims, querying evidence provider, normalizing URLs, and comparing
            source stances...
          </div>
          <LoadingSkeleton rows={4} label="Running claim extraction and evidence comparison..." />
        </div>
      ) : null}

      {report && overallMeta ? (
        <section aria-label="Fact-check investigation report" className="space-y-6">
          {report.provider_is_mock ? (
            <div
              role="note"
              className="flex items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-3 text-xs text-amber-200"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
              <div>
                <p className="font-semibold">Simulated Mock Evidence Provider Active</p>
                <p className="mt-0.5 text-amber-200/85">
                  No live external search API key is configured. Results marked &ldquo;Simulated
                  Mock&rdquo; come from deterministic local-development fixtures and do NOT
                  represent verified external research.
                </p>
              </div>
            </div>
          ) : null}

          <div className="grid gap-6 lg:grid-cols-3">
            <div className="glass-panel space-y-4 rounded-2xl p-6 lg:col-span-2">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <p className="text-xs font-semibold uppercase tracking-wider text-sky-300">
                    External Evidence Assessment
                  </p>
                  <p className="mt-1 text-xs text-slate-400">
                    Evidence-based assessment using retrieved sources and claim-level analysis.
                  </p>
                  <div className="mt-2 flex flex-wrap items-center gap-2.5">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-sm font-semibold ${overallMeta.badgeClass}`}
                    >
                      <overallMeta.Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                      <span>
                        {report.completeness_status === 'partial_support_incomplete' &&
                        report.overall_verdict === 'SUPPORTED'
                          ? 'SUPPORTED · PARTIAL COVERAGE'
                          : overallMeta.label}
                      </span>
                    </span>
                    <span className="rounded-md bg-slate-800/80 px-2 py-1 font-mono text-xs text-slate-300">
                      Provider: {report.provider_name}
                    </span>
                    {report.persisted && report.report_id ? (
                      <span className="rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-0.5 text-xs text-emerald-300">
                        Saved Report #{report.report_id.slice(0, 8)}
                      </span>
                    ) : null}
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-4">
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Submitted Claim / Text
                </p>
                <p className="mt-1 text-sm text-slate-100">{report.input_text}</p>
              </div>

              {report.coverage ? (
                <div
                  aria-label="Claim extraction coverage"
                  className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/50 p-3.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-semibold text-slate-200">
                      Claim Evaluation Coverage: {report.coverage.evaluated_count} of{' '}
                      {report.coverage.submitted_count} submitted claim(s) evaluated (
                      {report.coverage.coverage_percentage.toFixed(0)}%)
                    </span>
                    <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-300">
                      <span className="rounded bg-slate-800 px-2 py-0.5">
                        Claims Submitted: {report.coverage.submitted_count}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5">
                        Claims Extracted: {report.coverage.extracted_count}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5">
                        Claims Evaluated: {report.coverage.evaluated_count}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5">
                        Claims Skipped: {report.coverage.skipped_count}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5">
                        Claims with Direct Evidence:{' '}
                        {report.claims.filter((c) => c.verdict !== 'INSUFFICIENT_EVIDENCE').length}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5">
                        Claims with Insufficient Evidence:{' '}
                        {report.claims.filter((c) => c.verdict === 'INSUFFICIENT_EVIDENCE').length}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5">
                        Provider requests: {report.coverage.provider_requests_used}
                      </span>
                    </div>
                  </div>
                  {(report.completeness_status === 'partial_support_incomplete' ||
                    report.completeness_status === 'partial_contradiction_incomplete' ||
                    report.completeness_status === 'incomplete_coverage' ||
                    report.coverage.skipped_claims.length > 0) ? (
                    <div
                      role="note"
                      className="rounded-lg border border-amber-500/35 bg-amber-950/25 px-3 py-2 text-xs text-amber-200"
                    >
                      <p className="font-semibold">
                        Partial Evidence Warning ({report.completeness_status ?? 'incomplete'})
                      </p>
                      <p className="mt-0.5 text-amber-200/85">
                        Processing coverage does not mean every claim was factually verified. Some
                        claims remain unverified or skipped below.
                      </p>
                      {report.coverage.skipped_claims.length > 0 ? (
                        <ul className="mt-1.5 list-disc space-y-1 pl-4 text-[11px] text-amber-100/90">
                          {report.coverage.skipped_claims.map((sk, idx) => (
                            <li key={idx}>
                              <span className="font-mono uppercase">[{sk.status}]</span>{' '}
                              &ldquo;{sk.original_text}&rdquo; &mdash; {sk.reason}
                            </li>
                          ))}
                        </ul>
                      ) : null}
                    </div>
                  ) : null}
                </div>
              ) : null}

              <p className="text-sm leading-relaxed text-slate-200">{report.summary}</p>

              {report.persistence_notice ? (
                <p className="text-xs text-slate-400">{report.persistence_notice}</p>
              ) : null}

              {report.limitations.length > 0 ? (
                <div className="rounded-xl border border-slate-800/80 bg-slate-900/50 p-3.5">
                  <p className="text-xs font-semibold text-slate-300">Investigation Limitations</p>
                  <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-400">
                    {report.limitations.map((lim, idx) => (
                      <li key={idx}>{lim}</li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </div>

            {report.ml_linguistic_assessment ? (
              <aside
                aria-label="Separate ML linguistic assessment"
                className="glass-panel flex flex-col justify-between space-y-4 rounded-2xl border border-violet-500/30 p-6"
              >
                <div className="space-y-3">
                  <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-violet-300">
                    <Brain className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>Separate ML Linguistic Baseline</span>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <StatusBadge
                      variant={mlVariant(report.ml_linguistic_assessment.prediction)}
                      label={report.ml_linguistic_assessment.prediction ?? 'UNAVAILABLE'}
                      size="md"
                    />
                    {report.ml_linguistic_assessment.confidence !== null ? (
                      <span className="font-mono text-xs text-slate-300">
                        Confidence: {(report.ml_linguistic_assessment.confidence * 100).toFixed(1)}%
                      </span>
                    ) : null}
                  </div>
                  <p className="text-xs leading-relaxed text-slate-300">
                    {report.ml_linguistic_assessment.separation_notice}
                  </p>
                </div>
                <p className="border-t border-slate-800/80 pt-3 font-mono text-[11px] text-slate-500">
                  Model: {report.ml_linguistic_assessment.model_version}
                </p>
              </aside>
            ) : null}
          </div>

          {/* Extracted Claims & Categorized Evidence */}
          <div className="space-y-4">
            <h2 className="text-lg font-semibold text-white">
              Extracted Claims &amp; Source Evidence ({report.claims.length})
            </h2>

            {report.claims.map((claim) => {
              const claimMeta = verdictStyle(claim.verdict);
              const allItems = [
                ...claim.supporting_evidence,
                ...claim.contradicting_evidence,
                ...claim.neutral_evidence,
                ...claim.insufficient_evidence,
              ];
              const primaryList =
                claim.primary_sources && claim.primary_sources.length > 0
                  ? claim.primary_sources
                  : allItems.filter((ev) => ev.source_tier === 'primary');
              const secondaryList =
                claim.secondary_sources && claim.secondary_sources.length > 0
                  ? claim.secondary_sources
                  : allItems.filter((ev) => ev.source_tier !== 'primary');
              const totalCount = claim.total_source_count ?? allItems.length;
              const uniquePubs =
                claim.unique_publisher_count ??
                new Set(allItems.map((e) => e.normalized_domain || e.publisher_domain)).size;
              const relevantPrimaryCount =
                claim.relevant_primary_source_count ??
                primaryList.filter(
                  (e) => e.classification !== 'INSUFFICIENT_INFORMATION' && !e.is_syndicated_duplicate,
                ).length;
              const supPubCount =
                claim.supporting_unique_publisher_count ??
                new Set(
                  claim.supporting_evidence
                    .filter((e) => !e.is_syndicated_duplicate)
                    .map((e) => e.normalized_domain || e.publisher_domain),
                ).size;
              const conPubCount =
                claim.contradicting_unique_publisher_count ??
                new Set(
                  claim.contradicting_evidence
                    .filter((e) => !e.is_syndicated_duplicate)
                    .map((e) => e.normalized_domain || e.publisher_domain),
                ).size;

              return (
                <article
                  key={claim.claim_id}
                  className="glass-panel space-y-4 rounded-2xl p-6"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 pb-4">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
                          Claim #{claim.claim_index + 1}
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${claimMeta.badgeClass}`}
                        >
                          <claimMeta.Icon className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>{claimMeta.label}</span>
                        </span>
                        {claim.evidence_strength ? (
                          <span
                            className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${evidenceStrengthStyle(claim.evidence_strength).classes}`}
                          >
                            {evidenceStrengthStyle(claim.evidence_strength).label}
                          </span>
                        ) : null}
                      </div>
                      <p className="text-base font-medium text-white">{claim.original_text}</p>
                      <p className="text-xs text-slate-400">
                        Search Query:{' '}
                        <span className="font-mono text-slate-300">{claim.search_query}</span>
                      </p>
                    </div>
                  </div>

                  <div className="space-y-2 text-sm text-slate-200">
                    <p>{claim.explanation}</p>
                    {claim.evidence_strength_rationale ? (
                      <p className="text-xs text-slate-300">
                        <span className="font-semibold text-slate-200">Evidence Strength: </span>
                        {claim.evidence_strength_rationale}
                      </p>
                    ) : null}
                    <p className="text-xs text-slate-400">Coverage: {claim.evidence_coverage}</p>
                    {claim.independence_summary ? (
                      <p className="text-xs text-slate-400">
                        Independence: {claim.independence_summary}
                      </p>
                    ) : null}
                  </div>

                  {claim.verdict === 'INSUFFICIENT_EVIDENCE' ? (
                    <div className="rounded-xl border border-slate-700/80 bg-slate-900/60 px-3.5 py-2.5 text-xs text-slate-300">
                      <span className="font-semibold text-slate-100">
                        Insufficient Evidence (Distinct from Contradicted):{' '}
                      </span>
                      The retrieved evidence does not verify or refute this claim directly. Absence
                      of confirming evidence is not treated as proof of falsehood.
                    </div>
                  ) : null}

                  {claim.disagreement_summary?.has_conflict ? (
                    <div className="space-y-1.5 rounded-xl border border-amber-500/35 bg-amber-950/20 px-4 py-3 text-xs text-amber-100">
                      <p className="flex items-center gap-1.5 font-semibold text-amber-300">
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span>Source Disagreements Detected</span>
                      </p>
                      <p className="text-amber-100/90">{claim.disagreement_summary.summary}</p>
                      <p className="text-[11px] text-amber-200/80">
                        Independent publishers — Supporting:{' '}
                        {claim.disagreement_summary.supporting_independent_publishers} (
                        {claim.disagreement_summary.primary_supporting_count} primary) ·
                        Contradicting:{' '}
                        {claim.disagreement_summary.contradicting_independent_publishers} (
                        {claim.disagreement_summary.primary_contradicting_count} primary)
                      </p>
                    </div>
                  ) : null}

                  {claim.temporal_assessment &&
                  (claim.temporal_assessment.is_time_sensitive ||
                    claim.temporal_assessment.is_historical_fixed_event) ? (
                    <div
                      className={`rounded-xl border px-3.5 py-2.5 text-xs ${
                        claim.temporal_assessment.temporal_status === 'potentially_outdated_evidence' ||
                        claim.temporal_assessment.temporal_status === 'mixed_temporal_evidence'
                          ? 'border-amber-500/35 bg-amber-950/20 text-amber-200'
                          : 'border-sky-500/25 bg-sky-950/20 text-sky-200'
                      }`}
                    >
                      <span className="font-semibold">
                        {claim.temporal_assessment.is_historical_fixed_event
                          ? 'Historical Event Context: '
                          : 'Time-Sensitive Claim Context: '}
                      </span>
                      {claim.temporal_assessment.summary}
                    </div>
                  ) : null}

                  {claim.component_assessments && claim.component_assessments.length > 1 ? (
                    <div className="space-y-2.5 rounded-xl border border-slate-800/90 bg-slate-950/60 p-4">
                      <p className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                        Compound Claim Component Breakdown ({claim.component_assessments.length})
                      </p>
                      <div className="space-y-2">
                        {claim.component_assessments.map((comp) => {
                          const compMeta = verdictStyle(comp.verdict);
                          return (
                            <div
                              key={comp.component_index}
                              className="space-y-1 rounded-lg border border-slate-800 bg-slate-900/70 p-3 text-xs"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="font-semibold text-slate-200">
                                  Component #{comp.component_index + 1}
                                </span>
                                <span
                                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${compMeta.badgeClass}`}
                                >
                                  <compMeta.Icon className="h-3 w-3" aria-hidden="true" />
                                  <span>{compMeta.label}</span>
                                </span>
                              </div>
                              <p className="text-slate-100">{comp.component_text}</p>
                              <p className="text-slate-400">{comp.explanation}</p>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ) : claim.component_analysis_status === 'unavailable_persisted_snapshot' ? (
                    <div className="rounded-xl border border-slate-700/80 bg-slate-900/50 px-3.5 py-2.5 text-xs text-slate-300">
                      <span className="font-semibold text-slate-100">
                        Component Breakdown Unavailable in Saved Snapshot:{' '}
                      </span>
                      {claim.component_analysis_note ||
                        'Component-level results are not available in the saved snapshot. Rerunning the fact-check can generate a fresh breakdown.'}
                    </div>
                  ) : null}

                  {/* Provenance, Independence & Stance Summary Strip */}
                  <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-800/80 bg-slate-950/60 px-3.5 py-2.5 text-xs">
                    <span className="font-semibold text-slate-200">
                      Unique Publishers: {uniquePubs}
                    </span>
                    <span className="text-slate-600">·</span>
                    <span className="text-slate-300">Total Sources: {totalCount}</span>
                    <span className="text-slate-600">·</span>
                    <span className="text-sky-300">
                      Primary: {primaryList.length} ({relevantPrimaryCount} relevant)
                    </span>
                    <span className="text-slate-600">·</span>
                    <span className="text-slate-300">Secondary: {secondaryList.length}</span>
                    {(claim.syndicated_duplicate_count ?? 0) > 0 ? (
                      <>
                        <span className="text-slate-600">·</span>
                        <span className="text-amber-300">
                          Syndicated/Duplicate: {claim.syndicated_duplicate_count}
                        </span>
                      </>
                    ) : null}
                    <div className="ml-auto flex flex-wrap gap-2 text-[11px]">
                      {claim.supporting_evidence.length > 0 ? (
                        <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                          Supporting: {claim.supporting_evidence.length} ({supPubCount} pub
                          {supPubCount === 1 ? '' : 's'})
                        </span>
                      ) : null}
                      {claim.contradicting_evidence.length > 0 ? (
                        <span className="rounded-full bg-rose-500/15 px-2 py-0.5 text-rose-300">
                          Contradicting: {claim.contradicting_evidence.length} ({conPubCount} pub
                          {conPubCount === 1 ? '' : 's'})
                        </span>
                      ) : null}
                      {claim.neutral_evidence.length > 0 ? (
                        <span className="rounded-full bg-sky-500/15 px-2 py-0.5 text-sky-300">
                          Neutral: {claim.neutral_evidence.length}
                        </span>
                      ) : null}
                    </div>
                  </div>

                  {claim.primary_source_coverage_note ? (
                    <div
                      className={`rounded-xl border px-3.5 py-2.5 text-xs ${
                        relevantPrimaryCount > 0
                          ? 'border-sky-500/25 bg-sky-950/20 text-sky-200'
                          : 'border-amber-500/30 bg-amber-950/20 text-amber-200'
                      }`}
                    >
                      <span className="font-semibold">Primary-Source Coverage: </span>
                      {claim.primary_source_coverage_note}
                    </div>
                  ) : null}

                  <div className="space-y-3">
                    <EvidenceTierSection
                      title="Primary Sources"
                      subtitle="Official primary records, official announcements, and original empirical research (separated from stance)"
                      items={primaryList}
                      tierTone="primary"
                      Icon={Building2}
                    />
                    <EvidenceTierSection
                      title="Secondary Sources"
                      subtitle="News reporting, literature reviews, summaries, and commentary (including secondary pages on official domains)"
                      items={secondaryList}
                      tierTone="secondary"
                      Icon={Newspaper}
                    />
                  </div>

                  {claim.limitations.length > 0 ? (
                    <div className="rounded-xl border border-slate-800/80 bg-slate-900/40 px-3.5 py-2.5">
                      <p className="flex items-center gap-1.5 text-xs font-semibold text-slate-300">
                        <Info className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                        <span>Claim Evidence Limitations</span>
                      </p>
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs text-slate-400">
                        {claim.limitations.map((lim, idx) => (
                          <li key={idx}>{lim}</li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                </article>
              );
            })}
          </div>

          <Disclaimer text={report.disclaimer} compact />
        </section>
      ) : null}

      {/* Fact-Check History Section */}
      <section aria-label="Saved fact-check reports" className="glass-panel space-y-4 rounded-2xl p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Clock className="h-4 w-4 text-sky-400" aria-hidden="true" />
            <h2 className="text-base font-semibold text-white">Saved Fact-Check History</h2>
          </div>
          {isAuthenticated ? (
            <button
              type="button"
              onClick={() => void loadFactCheckHistory()}
              disabled={historyLoading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${historyLoading ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              Refresh
            </button>
          ) : null}
        </div>

        {!isAuthenticated ? (
          <p className="text-sm text-slate-400">
            <Link to="/login" className="font-semibold text-sky-300 hover:text-sky-200">
              Sign in
            </Link>{' '}
            to save fact-check investigation reports and access your private report archive.
          </p>
        ) : historyError ? (
          <ErrorMessage title="Fact-Check History Unavailable" message={historyError} />
        ) : historyLoading ? (
          <LoadingSkeleton rows={2} label="Loading saved fact-check reports..." />
        ) : !historyData || historyData.items.length === 0 ? (
          <p className="text-sm text-slate-400">
            No saved fact-check reports yet. Run an investigation above to store one.
          </p>
        ) : (
          <div className="space-y-2.5">
            {historyData.items.map((item) => {
              const itemMeta = verdictStyle(item.overall_verdict);
              return (
                <div
                  key={item.id}
                  className="flex flex-col gap-3 rounded-xl border border-slate-800/80 bg-slate-950/60 p-4 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${itemMeta.badgeClass}`}
                      >
                        <itemMeta.Icon className="h-3 w-3" aria-hidden="true" />
                        <span>{itemMeta.label}</span>
                      </span>
                      <span className="font-mono text-[11px] text-slate-400">
                        #{item.id.slice(0, 8)}
                      </span>
                      <span className="text-xs text-slate-400">
                        {item.claim_count} claim{item.claim_count === 1 ? '' : 's'}
                      </span>
                      <span className="font-mono text-[11px] text-slate-500">
                        {item.provider_name}
                      </span>
                      <span className="text-[11px] text-slate-500">
                        {new Date(item.created_at).toLocaleString()}
                      </span>
                    </div>
                    <p className="truncate text-sm text-slate-100">{item.input_text}</p>
                  </div>

                  <div className="flex shrink-0 items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void handleOpenSavedReport(item.id)}
                      disabled={loadingReportId === item.id}
                      className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-200 hover:border-sky-500/50 disabled:opacity-50"
                    >
                      {loadingReportId === item.id ? 'Opening...' : 'Open Report'}
                    </button>

                    {confirmDeleteId === item.id ? (
                      <>
                        <button
                          type="button"
                          onClick={() => void handleDeleteSavedReport(item.id)}
                          disabled={deletingId === item.id}
                          className="rounded-lg bg-rose-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
                        >
                          {deletingId === item.id ? 'Deleting...' : 'Confirm'}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(null)}
                          className="rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
                        >
                          Cancel
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(item.id)}
                        aria-label={`Delete report ${item.id}`}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-500/35 bg-rose-950/30 px-2.5 py-1.5 text-xs font-semibold text-rose-200 hover:bg-rose-900/40"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        Delete
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
};
