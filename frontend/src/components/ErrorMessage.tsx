import React from 'react';
import { AlertCircle } from 'lucide-react';

interface ErrorMessageProps {
  title?: string;
  message: string;
  code?: string | null;
}

export const ErrorMessage: React.FC<ErrorMessageProps> = ({
  title = 'Request Error',
  message,
  code,
}) => {
  return (
    <div
      role="alert"
      className="flex items-start gap-3 rounded-xl border border-rose-500/40 bg-rose-950/35 px-4 py-3.5 text-rose-100"
    >
      <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" aria-hidden="true" />
      <div className="space-y-1 text-sm">
        <div className="flex flex-wrap items-center gap-2 font-semibold text-rose-200">
          <span>{title}</span>
          {code ? (
            <span className="rounded bg-rose-900/60 px-1.5 py-0.5 font-mono text-xs text-rose-300">
              {code}
            </span>
          ) : null}
        </div>
        <p className="text-rose-100/90">{message}</p>
      </div>
    </div>
  );
};
