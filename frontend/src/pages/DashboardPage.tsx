import React, { useState } from 'react';
import { RotateCcw, Send } from 'lucide-react';
import { ApiClientError, predictStatement } from '../api/client';
import { Disclaimer } from '../components/Disclaimer';
import { ErrorMessage } from '../components/ErrorMessage';
import { ExplanationChart } from '../components/ExplanationChart';
import { LoadingSkeleton } from '../components/LoadingSkeleton';
import { PredictionResultCard } from '../components/PredictionResultCard';
import { StatusBadge } from '../components/StatusBadge';
import type { HealthResponse, PredictionResponse } from '../types/api';

interface DashboardPageProps {
  health: HealthResponse | null;
  healthError: boolean;
}

const MAX_LENGTH = 10000;

const SAMPLE_CLAIMS = [
  'Barack Obama is only the second Democrat in the last 75 years to win Ohio twice with more than 50 percent of the vote.',
  'The new health care law will cut $500 billion from Medicare. That will hurt the quality of our care.',
  'The government announced a new economic policy',
];

export const DashboardPage: React.FC<DashboardPageProps> = ({
  health,
  healthError,
}) => {
  const [statement, setStatement] = useState('');
  const [includeExplanation, setIncludeExplanation] = useState(true);
  const [abstentionThreshold, setAbstentionThreshold] = useState(0.55);
  const [loading, setLoading] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<{ code: string | null; message: string } | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    setValidationError(null);
    setApiError(null);

    if (!statement.trim()) {
      setResult(null);
      setValidationError('Please enter a non-empty statement or claim before analyzing.');
      return;
    }
    if (statement.length > MAX_LENGTH) {
      setResult(null);
      setValidationError(`Statement exceeds the maximum allowed length of ${MAX_LENGTH.toLocaleString()} characters.`);
      return;
    }

    setLoading(true);
    try {
      const response = await predictStatement({
        statement,
        include_explanation: includeExplanation,
        abstention_threshold: abstentionThreshold,
      });
      setResult(response);
    } catch (err) {
      setResult(null);
      if (err instanceof ApiClientError) {
        setApiError({ code: err.code, message: err.message });
      } else {
        setApiError({ code: 'UNKNOWN_ERROR', message: 'Failed to analyze statement.' });
      }
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setStatement('');
    setValidationError(null);
    setApiError(null);
    setResult(null);
  };

  return (
    <div className="mx-auto max-w-5xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">
            Detection Workspace
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Submit a claim to the FastAPI inference service for classification, uncertainty
            checking, and local n-gram attribution.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {healthError ? (
            <StatusBadge variant="offline" label="Backend Unreachable" />
          ) : health?.model_loaded ? (
            <StatusBadge
              variant="online"
              label={`Model Ready (${health.model_version ?? 'baseline'})`}
            />
          ) : (
            <StatusBadge variant="neutral" label="Connecting..." />
          )}
        </div>
      </div>

      <form onSubmit={handleAnalyze} className="glass-panel space-y-5 rounded-2xl p-6">
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <label
              htmlFor="statement-input"
              className="text-sm font-medium text-slate-200"
            >
              Statement or Claim
            </label>
            <span
              className={`font-mono text-xs ${
                statement.length > MAX_LENGTH ? 'text-rose-400' : 'text-slate-400'
              }`}
            >
              {statement.length.toLocaleString()} / {MAX_LENGTH.toLocaleString()}
            </span>
          </div>

          <textarea
            id="statement-input"
            rows={5}
            value={statement}
            onChange={(e) => setStatement(e.target.value)}
            placeholder="Paste or type a political claim or news headline to analyze..."
            className="w-full rounded-xl border border-slate-700/80 bg-navy-950/90 px-4 py-3 text-sm text-slate-100 placeholder-slate-500 focus:border-violet-500 focus:outline-none focus:ring-2 focus:ring-violet-500/25"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800/80 pt-4">
          <div className="flex flex-wrap items-center gap-6">
            <label className="inline-flex cursor-pointer items-center gap-2.5 text-sm text-slate-300">
              <input
                type="checkbox"
                checked={includeExplanation}
                onChange={(e) => setIncludeExplanation(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600 bg-navy-950 text-violet-500 focus:ring-violet-500"
              />
              <span>Include local explanation</span>
            </label>

            <label className="inline-flex items-center gap-2 text-sm text-slate-300">
              <span>Abstention cutoff:</span>
              <select
                aria-label="Abstention cutoff"
                value={abstentionThreshold}
                onChange={(e) => setAbstentionThreshold(Number(e.target.value))}
                className="rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1 font-mono text-xs text-slate-100 focus:border-violet-500 focus:outline-none"
              >
                <option value={0.5}>0.50 (Disabled)</option>
                <option value={0.55}>0.55 (Default)</option>
                <option value={0.6}>0.60 (Strict)</option>
                <option value={0.7}>0.70 (High Confidence)</option>
              </select>
            </label>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleClear}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 px-4 py-2.5 text-sm font-medium text-slate-300 transition hover:bg-slate-800 hover:text-white"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
              <span>Clear</span>
            </button>
            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-sky-600 px-5 py-2.5 text-sm font-semibold text-white shadow-md shadow-violet-600/20 transition hover:from-violet-500 hover:to-sky-500 disabled:cursor-not-allowed disabled:opacity-60"
            >
              <Send className="h-4 w-4" aria-hidden="true" />
              <span>{loading ? 'Analyzing...' : 'Analyze Statement'}</span>
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 pt-1 text-xs text-slate-400">
          <span>Try sample claims:</span>
          {SAMPLE_CLAIMS.map((sample, idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => {
                setStatement(sample);
                setValidationError(null);
              }}
              className="rounded-lg border border-slate-700/80 bg-slate-900/70 px-2.5 py-1 text-slate-300 transition hover:border-violet-500/40 hover:text-white"
            >
              Sample {idx + 1}
            </button>
          ))}
        </div>
      </form>

      {validationError ? (
        <ErrorMessage title="Validation Error" code="CLIENT_VALIDATION" message={validationError} />
      ) : null}

      {apiError ? (
        <ErrorMessage title="API Request Failed" code={apiError.code} message={apiError.message} />
      ) : null}

      {loading ? <LoadingSkeleton rows={4} label="Analyzing statement via FastAPI..." /> : null}

      {!loading && result ? (
        <div className="space-y-6">
          <PredictionResultCard result={result} abstentionThreshold={abstentionThreshold} />
          {result.status !== 'invalid_input' ? (
            <ExplanationChart explanation={result.explanation} />
          ) : null}
        </div>
      ) : null}

      {!loading && !result && !validationError && !apiError ? <Disclaimer compact /> : null}
    </div>
  );
};
