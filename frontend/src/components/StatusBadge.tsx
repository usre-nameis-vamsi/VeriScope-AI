import React from 'react';
import { AlertTriangle, CheckCircle2, HelpCircle, XCircle } from 'lucide-react';

export type BadgeVariant =
  | 'true'
  | 'false'
  | 'uncertain'
  | 'invalid'
  | 'online'
  | 'offline'
  | 'neutral';

interface StatusBadgeProps {
  variant: BadgeVariant;
  label: string;
  size?: 'sm' | 'md';
}

const VARIANT_STYLES: Record<BadgeVariant, string> = {
  true: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300',
  false: 'border-rose-500/35 bg-rose-500/15 text-rose-300',
  uncertain: 'border-amber-500/40 bg-amber-500/15 text-amber-300',
  invalid: 'border-red-500/40 bg-red-500/15 text-red-300',
  online: 'border-sky-500/35 bg-sky-500/15 text-sky-300',
  offline: 'border-rose-500/35 bg-rose-500/15 text-rose-300',
  neutral: 'border-slate-600/50 bg-slate-800/70 text-slate-300',
};

export const StatusBadge: React.FC<StatusBadgeProps> = ({
  variant,
  label,
  size = 'sm',
}) => {
  const padding = size === 'md' ? 'px-3 py-1 text-sm' : 'px-2.5 py-0.5 text-xs';
  const Icon =
    variant === 'true' || variant === 'online'
      ? CheckCircle2
      : variant === 'false' || variant === 'invalid' || variant === 'offline'
        ? XCircle
        : variant === 'uncertain'
          ? AlertTriangle
          : HelpCircle;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-medium ${padding} ${VARIANT_STYLES[variant]}`}
    >
      <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
};
