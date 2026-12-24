import React from 'react';
import { ShieldAlert } from 'lucide-react';

interface DisclaimerProps {
  text?: string;
  compact?: boolean;
}

const DEFAULT_TEXT =
  'Model outputs reflect statistical linguistic patterns learned from the 2007–2016 PolitiFact LIAR dataset. Predictions and feature weights do NOT establish factual truth or consult external evidence.';

export const Disclaimer: React.FC<DisclaimerProps> = ({ text, compact = false }) => {
  return (
    <div
      role="note"
      aria-label="Responsible AI disclaimer"
      className={`flex items-start gap-3 rounded-xl border border-violet-500/25 bg-violet-950/25 text-slate-300 ${
        compact ? 'px-3.5 py-2.5 text-xs' : 'px-4 py-3.5 text-sm'
      }`}
    >
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-violet-400" aria-hidden="true" />
      <p className="leading-relaxed">
        <span className="font-semibold text-violet-200">Responsible AI Notice: </span>
        {text ?? DEFAULT_TEXT}
      </p>
    </div>
  );
};
