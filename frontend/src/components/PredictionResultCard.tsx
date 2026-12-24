import React from 'react';
import type { PredictionResponse } from '../types/api';
import { ConfidenceIndicator } from './ConfidenceIndicator';
import { Disclaimer } from './Disclaimer';
import { ErrorMessage } from './ErrorMessage';
import { ProbabilityChart } from './ProbabilityChart';
import { StatusBadge, type BadgeVariant } from './StatusBadge';

interface PredictionResultCardProps {
  result: PredictionResponse;
  abstentionThreshold?: number;
}

function resolveBadge(result: PredictionResponse): {
  variant: BadgeVariant;
  label: string;
} {
  if (result.status === 'invalid_input') {
    return { variant: 'invalid', label: 'Invalid Input' };
  }
  if (result.status === 'abstained' || result.prediction === 'UNCERTAIN') {
    return { variant: 'uncertain', label: 'UNCERTAIN (Abstained)' };
  }
  if (result.prediction === 'TRUE') {
    return { variant: 'true', label: 'TRUE (Model Pattern)' };
  }
  return { variant: 'false', label: 'FALSE (Model Pattern)' };
}

export const PredictionResultCard: React.FC<PredictionResultCardProps> = ({
  result,
  abstentionThreshold = 0.55,
}) => {
  if (result.status === 'invalid_input') {
    return (
      <div className="space-y-4">
        <ErrorMessage
          title="Statement Rejected"
          code={result.error?.code ?? 'INVALID_INPUT'}
          message={result.error?.message ?? 'Input failed validation.'}
        />
        <Disclaimer text={result.disclaimer} compact />
      </div>
    );
  }

  const badge = resolveBadge(result);

  return (
    <section
      aria-label="Prediction result"
      className="glass-panel space-y-6 rounded-2xl p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="space-y-1">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Model Classification Output
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="text-2xl font-bold tracking-tight text-white">
              {result.prediction ?? 'UNCERTAIN'}
            </h2>
            <StatusBadge variant={badge.variant} label={badge.label} size="md" />
          </div>
        </div>

        <div className="flex flex-wrap gap-2 text-xs">
          <span className="rounded-lg border border-slate-700/80 bg-slate-900/80 px-2.5 py-1 text-slate-300">
            Abstention: <strong className="text-white">{result.abstained ? 'Abstained' : 'Classified'}</strong>
          </span>
          <span className="rounded-lg border border-slate-700/80 bg-slate-900/80 px-2.5 py-1 text-slate-300">
            Explanation: <strong className="text-white">{result.explanation.status}</strong>
          </span>
          <span className="rounded-lg border border-slate-700/80 bg-slate-900/80 px-2.5 py-1 font-mono text-slate-300">
            {result.model_version}
          </span>
          {result.persisted && result.analysis_id ? (
            <span className="rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-2.5 py-1 font-mono text-emerald-300">
              Saved #{result.analysis_id.slice(0, 8)}
            </span>
          ) : result.persistence_error ? (
            <span
              title={result.persistence_error}
              className="rounded-lg border border-amber-500/30 bg-amber-950/30 px-2.5 py-1 text-amber-300"
            >
              Not Saved
            </span>
          ) : null}
        </div>
      </div>

      {result.abstained && result.abstention_reason ? (
        <div className="rounded-xl border border-amber-500/35 bg-amber-950/25 px-4 py-3 text-sm text-amber-200">
          <span className="font-semibold">Abstention Notice: </span>
          {result.abstention_reason}
        </div>
      ) : null}

      {result.confidence !== null ? (
        <ConfidenceIndicator
          confidence={result.confidence}
          abstained={result.abstained}
          threshold={abstentionThreshold}
        />
      ) : null}

      {result.probabilities ? (
        <ProbabilityChart probabilities={result.probabilities} />
      ) : null}

      <Disclaimer text={result.disclaimer} compact />
    </section>
  );
};
