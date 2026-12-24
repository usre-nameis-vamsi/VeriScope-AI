import React, { useState } from 'react';
import { Plus, Send, Trash2 } from 'lucide-react';
import { ApiClientError, predictBatch } from '../api/client';
import { Disclaimer } from '../components/Disclaimer';
import { ErrorMessage } from '../components/ErrorMessage';
import { LoadingSkeleton } from '../components/LoadingSkeleton';
import { StatusBadge, type BadgeVariant } from '../components/StatusBadge';
import type { BatchPredictResponse, PredictionResponse } from '../types/api';

const MAX_BATCH_SIZE = 20;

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

export const BatchPage: React.FC = () => {
  const [statements, setStatements] = useState<string[]>(['', '']);
  const [includeExplanation, setIncludeExplanation] = useState(false);
  const [abstentionThreshold, setAbstentionThreshold] = useState(0.55);
  const [loading, setLoading] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<{ code: string | null; message: string } | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictResponse | null>(null);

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

    setLoading(true);
    try {
      const response = await predictBatch({
        statements,
        include_explanation: includeExplanation,
        abstention_threshold: abstentionThreshold,
      });
      setBatchResult(response);
    } catch (err) {
      setBatchResult(null);
      if (err instanceof ApiClientError) {
        setApiError({ code: err.code, message: err.message });
      } else {
        setApiError({ code: 'UNKNOWN_ERROR', message: 'Batch request failed.' });
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-5xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Batch Analysis</h1>
          <p className="mt-1 text-sm text-slate-400">
            Analyze up to 20 statements in one request. Every row receives an indexed outcome,
            preserving invalid items explicitly without silently dropping them.
          </p>
        </div>
        <span className="rounded-lg border border-slate-700 bg-slate-900/80 px-3 py-1.5 font-mono text-xs text-slate-300">
          {statements.length} / {MAX_BATCH_SIZE} statements
        </span>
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
                <option value={0.6}>0.60</option>
                <option value={0.7}>0.70</option>
              </select>
            </label>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-sky-600 px-5 py-2.5 text-sm font-semibold text-white shadow-md shadow-violet-600/20 transition hover:from-violet-500 hover:to-sky-500 disabled:opacity-60"
          >
            <Send className="h-4 w-4" aria-hidden="true" />
            <span>{loading ? 'Running Batch...' : 'Run Batch Analysis'}</span>
          </button>
        </div>
      </form>

      {validationError ? (
        <ErrorMessage title="Batch Validation Error" code="BATCH_VALIDATION" message={validationError} />
      ) : null}

      {apiError ? (
        <ErrorMessage title="Batch API Error" code={apiError.code} message={apiError.message} />
      ) : null}

      {loading ? <LoadingSkeleton rows={4} label="Running batch classification..." /> : null}

      {!loading && batchResult ? (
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
    </div>
  );
};
