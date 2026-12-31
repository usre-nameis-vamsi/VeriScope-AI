import React from 'react';
import { ArrowRight, Scale } from 'lucide-react';
import type { PredictionResponse } from '../types/api';
import { ConfidenceIndicator } from './ConfidenceIndicator';
import { Disclaimer } from './Disclaimer';
import { ErrorMessage } from './ErrorMessage';
import { ProbabilityChart } from './ProbabilityChart';
import { StatusBadge, type BadgeVariant } from './StatusBadge';

interface PredictionResultCardProps {
  result: PredictionResponse;
  abstentionThreshold?: number;
  onVerifyWithEvidence?: () => void;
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
  abstentionThreshold = 0.6,
  onVerifyWithEvidence,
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
  const vocabCoverage = result.explanation?.vocabulary_coverage ?? null;
  const isUncertain = result.status === 'abstained' || result.prediction === 'UNCERTAIN';
  const isLowConfidence = result.confidence !== null && result.confidence < 0.65;
  const hasOovLimitation = Boolean(vocabCoverage?.is_low_coverage);

  const verifyReasons: string[] = [];
  if (isUncertain) {
    verifyReasons.push('prediction is UNCERTAIN');
  } else if (isLowConfidence && result.confidence !== null) {
    verifyReasons.push(`confidence (${(result.confidence * 100).toFixed(1)}%) is below 65%`);
  }
  if (hasOovLimitation && vocabCoverage) {
    verifyReasons.push(
      `${vocabCoverage.oov_count} term(s) fall outside the LIAR vocabulary (${(vocabCoverage.coverage_ratio * 100).toFixed(0)}% meaningful coverage)`,
    );
  }
  const showVerifyWithEvidence = Boolean(
    onVerifyWithEvidence && (isUncertain || isLowConfidence || hasOovLimitation),
  );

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
          <p className="text-xs text-slate-400">
            ML-based linguistic pattern prediction using the trained LIAR dataset. This prediction
            is not independent factual verification.
          </p>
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

      {showVerifyWithEvidence ? (
        <div
          role="region"
          aria-label="Evidence verification recommendation"
          className="flex flex-col gap-3 rounded-xl border border-sky-500/35 bg-sky-950/25 p-4 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="space-y-1">
            <p className="flex items-center gap-2 text-sm font-semibold text-sky-200">
              <Scale className="h-4 w-4 shrink-0 text-sky-400" aria-hidden="true" />
              <span>Verify with Evidence</span>
            </p>
            <p className="text-xs leading-relaxed text-slate-300">
              Recommended because {verifyReasons.join(' and ')}. Open Fact Check with this
              statement prefilled to inspect retrieved external sources before deciding.
            </p>
          </div>
          <button
            type="button"
            onClick={onVerifyWithEvidence}
            className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-sky-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-sky-500"
          >
            <span>Verify with Evidence</span>
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      ) : null}

      <Disclaimer text={result.disclaimer} compact />
    </section>
  );
};
