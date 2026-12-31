import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Brain,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Plus,
  Scale,
  Send,
  Trash2,
  X,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { ApiClientError, analyzeFactCheckBatch, predictBatch } from '../api/client';
import { Disclaimer } from '../components/Disclaimer';
import { ErrorMessage } from '../components/ErrorMessage';
import { LoadingSkeleton } from '../components/LoadingSkeleton';
import { StatusBadge, type BadgeVariant } from '../components/StatusBadge';
import type {
  BatchPredictResponse,
  EvidenceBatchResponse,
  FactCheckVerdict,
  PredictionResponse,
} from '../types/api';

const MAX_BATCH_SIZE = 20;
type BatchMode = 'ml' | 'evidence';

function isSafeHttpUrl(url: string): boolean {
  return /^https?:\/\//i.test(url.trim());
}

function itemBadge(res: PredictionResponse): { variant: BadgeVariant; label: string } {
  if (res.status === 'invalid_input') {
    return { variant: 'invalid', label: 'Invalid Item' };
  }
  if (res.status === 'abstained' || res.prediction === 'UNCERTAIN') {
    return { variant: 'uncertain', label: 'UNCERTAIN' };
  }
  if (res.prediction === 'TRUE') {
    return { variant: 'true', label: 'TRUE' };
  }
  return { variant: 'false', label: 'FALSE' };
}

function evidenceVerdictBadge(verdict: FactCheckVerdict): {
  variant: BadgeVariant;
  label: string;
} {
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

export const BatchPage: React.FC = () => {
  const [mode, setMode] = useState<BatchMode>('ml');
  const [statements, setStatements] = useState<string[]>(['', '']);
  const [includeExplanation, setIncludeExplanation] = useState(false);
  const [includeMlComparison, setIncludeMlComparison] = useState(false);
  const [abstentionThreshold, setAbstentionThreshold] = useState(0.6);
  const [loading, setLoading] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<{ code: string | null; message: string } | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictResponse | null>(null);
  const [evidenceBatchResult, setEvidenceBatchResult] = useState<EvidenceBatchResponse | null>(null);
  const [expandedEvidenceIndices, setExpandedEvidenceIndices] = useState<Record<number, boolean>>({});
  const inFlightRef = useRef(false);
  const requestSeqRef = useRef(0);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      requestSeqRef.current += 1;
    };
  }, []);

  const handleCancelBatch = () => {
    if (!inFlightRef.current) return;
    requestSeqRef.current += 1;
    inFlightRef.current = false;
    setLoading(false);
    setApiError(null);
  };

  const handleAddRow = () => {
    if (statements.length >= MAX_BATCH_SIZE) {
      setValidationError(`Maximum batch size is ${MAX_BATCH_SIZE} statements.`);
      return;
    }
    setValidationError(null);
    setStatements((prev) => [...prev, '']);
  };

  const handleRemoveRow = (idx: number) => {
    if (statements.length <= 1) {
      setValidationError('At least 1 statement input row is required.');
      return;
    }
    setValidationError(null);
    setStatements((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleChangeRow = (idx: number, val: string) => {
    setStatements((prev) => prev.map((item, i) => (i === idx ? val : item)));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (loading || inFlightRef.current) {
      return;
    }
    setValidationError(null);
    setApiError(null);

    if (statements.length === 0) {
      setValidationError('Add at least one statement before running batch analysis.');
      return;
    }
    if (statements.length > MAX_BATCH_SIZE) {
      setValidationError(`Batch size cannot exceed ${MAX_BATCH_SIZE} statements.`);
      return;
    }
    if (!statements.some((s) => s.trim().length > 0)) {
      setValidationError('Enter at least one non-empty statement in the batch.');
      return;
    }

    inFlightRef.current = true;
    const reqId = ++requestSeqRef.current;
    setLoading(true);
    try {
      if (mode === 'ml') {
        setEvidenceBatchResult(null);
        const response = await predictBatch({
          statements,
          include_explanation: includeExplanation,
          abstention_threshold: abstentionThreshold,
        });
        if (!isMountedRef.current || reqId !== requestSeqRef.current) return;
        setBatchResult(response);
      } else {
        setBatchResult(null);
        const response = await analyzeFactCheckBatch({
          items: statements,
          include_ml_comparison: includeMlComparison,
        });
        if (!isMountedRef.current || reqId !== requestSeqRef.current) return;
        setEvidenceBatchResult(response);
        setExpandedEvidenceIndices({});
      }
    } catch (err) {
      if (!isMountedRef.current || reqId !== requestSeqRef.current) return;
      setBatchResult(null);
      setEvidenceBatchResult(null);
      if (err instanceof ApiClientError) {
        setApiError({ code: err.code, message: err.message });
      } else {
        setApiError({ code: 'UNKNOWN_ERROR', message: 'Batch request failed.' });
      }
    } finally {
      if (isMountedRef.current && reqId === requestSeqRef.current) {
        inFlightRef.current = false;
        setLoading(false);
      }
    }
  };

  const nonEmptyCount = statements.filter((s) => s.trim().length > 0).length;

  return (
    <div className="mx-auto max-w-5xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Batch Analysis</h1>
          <p className="mt-1 text-sm text-slate-400">
            Analyze up to 20 statements in one request. Choose between ML Linguistic Pattern
            Analysis (Mode A) or Evidence-Based Verification (Mode B).
          </p>
        </div>
        <span className="rounded-lg border border-slate-700 bg-slate-900/80 px-3 py-1.5 font-mono text-xs text-slate-300">
          {statements.length} / {MAX_BATCH_SIZE} statements
        </span>
      </div>

      <div
        role="tablist"
        aria-label="Batch analysis mode"
        className="grid gap-3 sm:grid-cols-2"
      >
        <button
          type="button"
          role="tab"
          aria-selected={mode === 'ml'}
          onClick={() => {
            setMode('ml');
            setValidationError(null);
            setApiError(null);
          }}
          className={`flex items-start gap-3 rounded-2xl border p-4 text-left transition ${
            mode === 'ml'
              ? 'border-violet-500/60 bg-violet-950/35 text-white shadow-lg shadow-violet-600/10'
              : 'border-slate-800 bg-slate-950/50 text-slate-300 hover:border-slate-700'
          }`}
        >
          <Brain className="mt-0.5 h-5 w-5 shrink-0 text-violet-400" aria-hidden="true" />
          <div>
            <p className="text-sm font-semibold">Mode A · ML Linguistic Analysis</p>
            <p className="mt-0.5 text-xs text-slate-400">
              Fast frozen TF-IDF + Logistic Regression classification across up to 20 items.
              Evaluates linguistic patterns only (no external web search).
            </p>
          </div>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={mode === 'evidence'}
          onClick={() => {
            setMode('evidence');
            setValidationError(null);
            setApiError(null);
          }}
          className={`flex items-start gap-3 rounded-2xl border p-4 text-left transition ${
            mode === 'evidence'
              ? 'border-sky-500/60 bg-sky-950/35 text-white shadow-lg shadow-sky-600/10'
              : 'border-slate-800 bg-slate-950/50 text-slate-300 hover:border-slate-700'
          }`}
        >
          <Scale className="mt-0.5 h-5 w-5 shrink-0 text-sky-400" aria-hidden="true" />
          <div>
            <p className="text-sm font-semibold">Mode B · Evidence-Based Verification</p>
            <p className="mt-0.5 text-xs text-slate-400">
              Retrieves external sources, checks provenance &amp; claim stance for up to 20 items
              with bounded concurrency.
            </p>
          </div>
        </button>
      </div>

      <form onSubmit={handleSubmit} className="glass-panel space-y-4 rounded-2xl p-6">
        <div className="space-y-3">
          {statements.map((value, idx) => (
            <div key={idx} className="flex items-start gap-3">
              <span className="mt-2.5 w-7 shrink-0 font-mono text-xs text-slate-400">
                #{idx + 1}
              </span>
              <input
                type="text"
                aria-label={`Batch statement ${idx + 1}`}
                value={value}
                onChange={(e) => handleChangeRow(idx, e.target.value)}
                placeholder={`Enter statement #${idx + 1}...`}
                className="flex-1 rounded-xl border border-slate-700/80 bg-navy-950/90 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-violet-500 focus:outline-none focus:ring-2 focus:ring-violet-500/25"
              />
              <button
                type="button"
                aria-label={`Remove statement ${idx + 1}`}
                onClick={() => handleRemoveRow(idx)}
                className="mt-1 rounded-lg border border-slate-700/80 p-2 text-slate-400 transition hover:border-rose-500/40 hover:text-rose-300"
              >
                <Trash2 className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          ))}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800/80 pt-4">
          <div className="flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={handleAddRow}
              disabled={statements.length >= MAX_BATCH_SIZE}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Plus className="h-4 w-4" aria-hidden="true" />
              <span>Add Statement</span>
            </button>

            {mode === 'ml' ? (
              <>
                <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={includeExplanation}
                    onChange={(e) => setIncludeExplanation(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-600 bg-navy-950 text-violet-500"
                  />
                  <span>Include explanations</span>
                </label>

                <label className="inline-flex items-center gap-2 text-xs text-slate-300">
                  <span>Threshold:</span>
                  <select
                    aria-label="Batch abstention threshold"
                    value={abstentionThreshold}
                    onChange={(e) => setAbstentionThreshold(Number(e.target.value))}
                    className="rounded-lg border border-slate-700 bg-navy-950 px-2 py-1 font-mono text-xs text-slate-100"
                  >
                    <option value={0.5}>0.50</option>
                    <option value={0.55}>0.55</option>
                    <option value={0.6}>0.60 (Default)</option>
                    <option value={0.7}>0.70</option>
                  </select>
                </label>
              </>
            ) : (
              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={includeMlComparison}
                  onChange={(e) => setIncludeMlComparison(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-600 bg-navy-950 text-violet-500"
                />
                <span>Attach separate ML linguistic baseline</span>
              </label>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {loading ? (
              <button
                type="button"
                onClick={handleCancelBatch}
                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-950/30 px-4 py-2.5 text-sm font-medium text-rose-200 transition hover:bg-rose-900/40"
              >
                <X className="h-4 w-4" aria-hidden="true" />
                <span>Cancel</span>
              </button>
            ) : null}
            <button
              type="submit"
              disabled={loading}
              className={`inline-flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold text-white shadow-md transition disabled:opacity-60 ${
                mode === 'ml'
                  ? 'bg-gradient-to-r from-violet-600 to-sky-600 shadow-violet-600/20 hover:from-violet-500 hover:to-sky-500'
                  : 'bg-gradient-to-r from-sky-600 to-indigo-600 shadow-sky-600/20 hover:from-sky-500 hover:to-indigo-500'
              }`}
            >
              <Send className="h-4 w-4" aria-hidden="true" />
              <span>
                {loading
                  ? mode === 'ml'
                    ? 'Running Batch...'
                    : 'Verifying Batch Evidence...'
                  : mode === 'ml'
                    ? 'Run Batch Analysis'
                    : 'Run Evidence Batch Verification'}
              </span>
            </button>
          </div>
        </div>

        {mode === 'evidence' ? (
          <div className="rounded-xl border border-sky-500/25 bg-sky-950/20 px-3.5 py-2.5 text-xs text-sky-200">
            Estimated search budget for {nonEmptyCount} active item(s): ~{nonEmptyCount}–
            {nonEmptyCount * 2} provider queries (varies with primary-source topic routing).
          </div>
        ) : null}
      </form>

      {validationError ? (
        <ErrorMessage title="Batch Validation Error" code="BATCH_VALIDATION" message={validationError} />
      ) : null}

      {apiError ? (
        <ErrorMessage title="Batch API Error" code={apiError.code} message={apiError.message} />
      ) : null}

      {loading ? (
        <LoadingSkeleton
          rows={4}
          label={
            mode === 'ml'
              ? 'Running batch classification...'
              : 'Verifying statements against external evidence...'
          }
        />
      ) : null}

      {!loading && mode === 'ml' && batchResult ? (
        <section aria-label="Batch results" className="space-y-4">
          <div className="glass-panel flex flex-wrap items-center justify-between gap-4 rounded-2xl p-4 text-xs">
            <div className="flex flex-wrap gap-3">
              <span className="rounded-lg bg-slate-900 px-3 py-1.5 text-slate-300">
                Total: <strong className="text-white">{batchResult.total_requested}</strong>
              </span>
              <span className="rounded-lg bg-emerald-950/40 px-3 py-1.5 text-emerald-300">
                Classified: <strong>{batchResult.classified_count}</strong>
              </span>
              <span className="rounded-lg bg-amber-950/40 px-3 py-1.5 text-amber-300">
                Abstained: <strong>{batchResult.abstained_count}</strong>
              </span>
              <span className="rounded-lg bg-rose-950/40 px-3 py-1.5 text-rose-300">
                Invalid: <strong>{batchResult.invalid_count}</strong>
              </span>
            </div>
            <span className="font-mono text-slate-400">{batchResult.model_version}</span>
          </div>

          <div className="space-y-3">
            {batchResult.results.map(({ index, result }) => {
              const badge = itemBadge(result);
              return (
                <div
                  key={index}
                  className="glass-panel flex flex-col gap-3 rounded-xl p-4 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2.5">
                      <span className="font-mono text-xs text-slate-400">#{index + 1}</span>
                      <StatusBadge variant={badge.variant} label={badge.label} />
                      <span className="font-mono text-xs text-slate-400">
                        status: {result.status}
                      </span>
                    </div>
                    <p className="text-sm text-slate-200">
                      {statements[index]?.trim() ? statements[index] : '(empty / blank statement)'}
                    </p>
                    {result.error ? (
                      <p className="text-xs text-rose-300">
                        {result.error.code}: {result.error.message}
                      </p>
                    ) : null}
                    {result.abstained && result.abstention_reason ? (
                      <p className="text-xs text-amber-300">{result.abstention_reason}</p>
                    ) : null}
                  </div>

                  {result.probabilities && result.confidence !== null ? (
                    <div className="shrink-0 space-y-1 text-right font-mono text-xs">
                      <p className="text-sm font-semibold text-white">
                        Conf: {(result.confidence * 100).toFixed(1)}%
                      </p>
                      <p className="text-emerald-300">
                        P(TRUE): {(result.probabilities.TRUE * 100).toFixed(1)}%
                      </p>
                      <p className="text-rose-300">
                        P(FALSE): {(result.probabilities.FALSE * 100).toFixed(1)}%
                      </p>
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>

          <Disclaimer text={batchResult.disclaimer} compact />
        </section>
      ) : null}

      {!loading && mode === 'evidence' && evidenceBatchResult ? (
        <section aria-label="Evidence batch results" className="space-y-4">
          {evidenceBatchResult.provider_is_mock ? (
            <div
              role="note"
              className="flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-3 text-xs text-amber-200"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
              <span>
                Simulated mock search provider active ({evidenceBatchResult.provider_name}).
                Mock results are fixtures and do not represent live external verification.
              </span>
            </div>
          ) : null}

          <div className="glass-panel flex flex-wrap items-center justify-between gap-4 rounded-2xl p-4 text-xs">
            <div className="flex flex-wrap gap-2.5">
              <span className="rounded-lg bg-slate-900 px-3 py-1.5 text-slate-300">
                Total: <strong className="text-white">{evidenceBatchResult.total_requested}</strong>
              </span>
              <span className="rounded-lg bg-emerald-950/40 px-3 py-1.5 text-emerald-300">
                Supported: <strong>{evidenceBatchResult.verdict_counts.SUPPORTED ?? 0}</strong>
              </span>
              <span className="rounded-lg bg-rose-950/40 px-3 py-1.5 text-rose-300">
                Contradicted: <strong>{evidenceBatchResult.verdict_counts.CONTRADICTED ?? 0}</strong>
              </span>
              <span className="rounded-lg bg-amber-950/40 px-3 py-1.5 text-amber-300">
                Mixed: <strong>{evidenceBatchResult.verdict_counts.MIXED_EVIDENCE ?? 0}</strong>
              </span>
              <span className="rounded-lg bg-slate-800 px-3 py-1.5 text-slate-300">
                Insufficient:{' '}
                <strong>{evidenceBatchResult.verdict_counts.INSUFFICIENT_EVIDENCE ?? 0}</strong>
              </span>
              {evidenceBatchResult.failed_count > 0 ? (
                <span className="rounded-lg bg-rose-950/50 px-3 py-1.5 text-rose-200">
                  Failed: <strong>{evidenceBatchResult.failed_count}</strong>
                </span>
              ) : null}
              {evidenceBatchResult.invalid_count > 0 ? (
                <span className="rounded-lg bg-slate-800 px-3 py-1.5 text-slate-300">
                  Invalid: <strong>{evidenceBatchResult.invalid_count}</strong>
                </span>
              ) : null}
            </div>
            <span className="font-mono text-slate-400">
              {evidenceBatchResult.provider_name} · {evidenceBatchResult.total_provider_requests_used}{' '}
              requests
            </span>
          </div>

          <div className="space-y-3">
            {evidenceBatchResult.items.map((item) => {
              const rep = item.report;
              const isExpanded = Boolean(expandedEvidenceIndices[item.index]);
              const vBadge = rep ? evidenceVerdictBadge(rep.overall_verdict) : null;
              return (
                <div key={item.index} className="glass-panel space-y-3 rounded-xl p-4">
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs text-slate-400">#{item.index + 1}</span>
                        {vBadge ? (
                          <StatusBadge variant={vBadge.variant} label={vBadge.label} />
                        ) : (
                          <StatusBadge
                            variant={item.status === 'invalid_input' ? 'invalid' : 'false'}
                            label={item.status === 'invalid_input' ? 'Invalid Item' : 'Failed'}
                          />
                        )}
                        {rep?.coverage ? (
                          <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                            {rep.coverage.evaluated_count}/{rep.coverage.submitted_count} claims
                            evaluated
                          </span>
                        ) : null}
                        {rep?.completeness_status &&
                        rep.completeness_status !== 'complete' &&
                        rep.completeness_status !== 'unverified' ? (
                          <span className="rounded border border-amber-500/35 bg-amber-950/30 px-2 py-0.5 text-[11px] text-amber-200">
                            Partial Evidence ({rep.completeness_status})
                          </span>
                        ) : null}
                        {rep?.ml_linguistic_assessment?.prediction ? (
                          <span className="rounded border border-violet-500/35 bg-violet-950/30 px-2 py-0.5 text-[11px] text-violet-200">
                            ML Linguistic Pattern: {rep.ml_linguistic_assessment.prediction}
                          </span>
                        ) : null}
                      </div>

                      <p className="text-sm font-medium text-slate-100">
                        {item.input_text.trim() ? item.input_text : '(empty / blank statement)'}
                      </p>

                      {item.error ? (
                        <p className="text-xs text-rose-300">{item.error}</p>
                      ) : null}
                      {rep ? (
                        <p className="text-xs text-slate-300">{rep.summary}</p>
                      ) : null}
                    </div>

                    {rep ? (
                      <div className="flex shrink-0 items-center gap-2">
                        <Link
                          to="/fact-check"
                          state={{ prefillText: item.input_text, from: 'batch' }}
                          className="inline-flex items-center gap-1 rounded-lg border border-sky-500/40 bg-sky-500/10 px-2.5 py-1.5 text-xs font-medium text-sky-300 hover:bg-sky-500/20"
                        >
                          <span>Full Report</span>
                          <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                        </Link>
                        <button
                          type="button"
                          aria-expanded={isExpanded}
                          onClick={() =>
                            setExpandedEvidenceIndices((prev) => ({
                              ...prev,
                              [item.index]: !prev[item.index],
                            }))
                          }
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
                        >
                          <span>{isExpanded ? 'Hide Sources' : 'Sources'}</span>
                          {isExpanded ? (
                            <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                          ) : (
                            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                          )}
                        </button>
                      </div>
                    ) : null}
                  </div>

                  {rep && isExpanded ? (
                    <div className="space-y-2 border-t border-slate-800 pt-3 text-xs">
                      {rep.claims.map((claim) => (
                        <div
                          key={claim.claim_id}
                          className="space-y-1.5 rounded-lg border border-slate-800/80 bg-slate-950/60 p-3"
                        >
                          <p className="font-medium text-slate-200">{claim.cleaned_claim}</p>
                          <p className="text-slate-400">{claim.explanation}</p>
                          {claim.citations.length > 0 ? (
                            <ul className="space-y-1 pt-1">
                              {claim.citations.slice(0, 4).map((cit) => (
                                <li key={cit.evidence_id} className="flex flex-wrap items-center gap-2">
                                  <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                                    {cit.classification}
                                  </span>
                                  {isSafeHttpUrl(cit.url) ? (
                                    <a
                                      href={cit.url}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="text-sky-300 hover:underline"
                                    >
                                      {cit.title} ({cit.publisher_domain})
                                    </a>
                                  ) : (
                                    <span className="text-slate-300">
                                      {cit.title} ({cit.publisher_domain}) [unsafe URL blocked]
                                    </span>
                                  )}
                                </li>
                              ))}
                            </ul>
                          ) : null}
                        </div>
                      ))}
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>

          <Disclaimer text={evidenceBatchResult.disclaimer} compact />
        </section>
      ) : null}
    </div>
  );
};
