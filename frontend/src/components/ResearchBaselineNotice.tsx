import React, { useState } from 'react';
import { ChevronDown, Info } from 'lucide-react';
import { StatusBadge } from './StatusBadge';

interface ResearchBaselineNoticeProps {
  productionValidated: boolean;
}

export const ResearchBaselineNotice: React.FC<ResearchBaselineNoticeProps> = ({
  productionValidated,
}) => {
  const [expanded, setExpanded] = useState(false);

  if (productionValidated) {
    return <StatusBadge variant="online" label="Production Validated" size="md" />;
  }

  return (
    <div className="relative flex flex-col items-start sm:items-end">
      <div className="inline-flex items-center gap-1.5">
        <StatusBadge
          variant="uncertain"
          label="Research Baseline (Not Production-Validated)"
          size="md"
        />
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
          aria-label="About Research Baseline notice"
          title="Explain Research Baseline limitations"
          className="inline-flex h-7 items-center gap-1 rounded-full border border-slate-700/80 bg-slate-900/80 px-2 text-xs text-slate-300 transition hover:border-amber-500/40 hover:text-amber-200 focus:outline-none focus:ring-2 focus:ring-violet-500/50"
        >
          <Info className="h-3.5 w-3.5" aria-hidden="true" />
          <ChevronDown
            className={`h-3 w-3 transition-transform ${expanded ? 'rotate-180' : ''}`}
            aria-hidden="true"
          />
        </button>
      </div>

      {expanded ? (
        <div
          role="region"
          aria-label="Research Baseline explanation"
          className="mt-2 w-full max-w-md rounded-xl border border-amber-500/30 bg-[#0B1224] p-3.5 text-left text-xs leading-relaxed text-slate-300 shadow-xl"
        >
          <p className="font-semibold text-amber-200">
            What &ldquo;Research Baseline&rdquo; Means
          </p>
          <p className="mt-1">
            This TF-IDF + Logistic Regression model was trained on the 2007–2016 PolitiFact LIAR
            political-claim dataset for reproducible benchmarking. It scores statistical linguistic
            patterns and is <strong>not</strong> a definitive factual verification system or
            production-validated truth oracle.
          </p>
        </div>
      ) : null}
    </div>
  );
};
