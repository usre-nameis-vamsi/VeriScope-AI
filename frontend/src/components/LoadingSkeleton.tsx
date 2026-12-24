import React from 'react';

interface LoadingSkeletonProps {
  rows?: number;
  label?: string;
}

export const LoadingSkeleton: React.FC<LoadingSkeletonProps> = ({
  rows = 3,
  label = 'Loading analysis...',
}) => {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-label={label}
      className="glass-panel space-y-4 rounded-2xl p-6"
    >
      <div className="flex items-center justify-between">
        <div className="h-5 w-44 animate-pulse rounded-md bg-slate-700/70" />
        <div className="h-6 w-24 animate-pulse rounded-full bg-slate-700/60" />
      </div>
      <div className="space-y-2.5">
        {Array.from({ length: rows }).map((_, idx) => (
          <div
            key={idx}
            className="h-4 animate-pulse rounded bg-slate-800/90"
            style={{ width: `${92 - idx * 12}%` }}
          />
        ))}
      </div>
      <span className="sr-only">{label}</span>
    </div>
  );
};
