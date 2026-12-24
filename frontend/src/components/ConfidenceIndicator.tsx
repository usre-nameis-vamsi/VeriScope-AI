import React from 'react';

interface ConfidenceIndicatorProps {
  confidence: number;
  abstained: boolean;
  threshold?: number;
}

export const ConfidenceIndicator: React.FC<ConfidenceIndicatorProps> = ({
  confidence,
  abstained,
  threshold = 0.55,
}) => {
  const pct = Math.max(0, Math.min(100, confidence * 100));
  const barColor = abstained
    ? 'bg-amber-400'
    : pct >= 70
      ? 'bg-emerald-400'
      : 'bg-sky-400';

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-sm">
        <span className="font-medium text-slate-300">Model Confidence</span>
        <span className="font-mono text-base font-semibold text-white">
          {pct.toFixed(1)}%
        </span>
      </div>
      <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full rounded-full transition-all duration-300 ${barColor}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>50.0% (coin flip)</span>
        <span>Abstention cutoff: {(threshold * 100).toFixed(0)}%</span>
        <span>100%</span>
      </div>
    </div>
  );
};
