import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, BookOpen, Info } from 'lucide-react';
import type { ExplanationPayload, VocabularyCoverage } from '../types/api';

interface ExplanationChartProps {
  explanation: ExplanationPayload;
}

const COVERAGE_STYLES: Record<
  VocabularyCoverage['coverage_level'],
  { label: string; badgeClass: string; barClass: string }
> = {
  high: {
    label: 'High Coverage',
    badgeClass: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300',
    barClass: 'bg-emerald-400',
  },
  limited: {
    label: 'Limited Coverage',
    badgeClass: 'border-amber-500/40 bg-amber-500/15 text-amber-300',
    barClass: 'bg-amber-400',
  },
  low: {
    label: 'Low Coverage',
    badgeClass: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
    barClass: 'bg-rose-400',
  },
};

const VocabularyCoverageSection: React.FC<{ coverage: VocabularyCoverage }> = ({ coverage }) => {
  const pct = Math.max(0, Math.min(100, coverage.coverage_ratio * 100));
  const style = COVERAGE_STYLES[coverage.coverage_level] ?? COVERAGE_STYLES.limited;

  return (
    <div
      aria-label="Vocabulary coverage analysis"
      className="space-y-3 rounded-xl border border-slate-800/90 bg-slate-950/60 p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-sky-400" aria-hidden="true" />
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            LIAR Vocabulary Coverage
          </h4>
        </div>
        <div className="flex items-center gap-2.5">
          <span className="font-mono text-xs text-slate-300">
            {pct.toFixed(1)}% ({coverage.in_vocabulary_tokens}/{coverage.meaningful_tokens}{' '}
            meaningful tokens)
          </span>
          <span
            className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${style.badgeClass}`}
          >
            {style.label}
          </span>
        </div>
      </div>

      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full rounded-full transition-all duration-300 ${style.barClass}`}
          style={{ width: `${pct}%` }}
        />
      </div>

      {coverage.oov_count > 0 ? (
        <div className="space-y-1.5">
          <p className="text-xs text-slate-400">
            Out-of-vocabulary terms ({coverage.oov_count}):
          </p>
          <div className="flex flex-wrap gap-1.5">
            {coverage.oov_terms.map((term) => (
              <span
                key={term}
                className="rounded-md border border-amber-500/30 bg-amber-950/30 px-2 py-0.5 font-mono text-xs text-amber-200"
              >
                {term}
              </span>
            ))}
            {coverage.oov_count > coverage.oov_terms.length ? (
              <span className="px-1.5 py-0.5 text-xs text-slate-400">
                +{coverage.oov_count - coverage.oov_terms.length} more
              </span>
            ) : null}
          </div>
        </div>
      ) : null}

      {coverage.is_low_coverage ? (
        <div
          role="note"
          className="flex items-start gap-2.5 rounded-lg border border-amber-500/35 bg-amber-950/25 px-3 py-2.5 text-xs text-amber-200"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
          <p className="leading-relaxed">
            <span className="font-semibold">Vocabulary Coverage Warning: </span>
            {coverage.notice}
          </p>
        </div>
      ) : (
        <p className="text-xs leading-relaxed text-slate-400">{coverage.notice}</p>
      )}
    </div>
  );
};

export const ExplanationChart: React.FC<ExplanationChartProps> = ({ explanation }) => {
  if (!explanation.available || explanation.status !== 'included') {
    return (
      <div className="glass-panel space-y-4 rounded-2xl p-6">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-base font-semibold text-white">Local Linguistic Explanation</h3>
          <span className="rounded-full border border-slate-700 bg-slate-800/70 px-2.5 py-0.5 text-xs text-slate-300">
            {explanation.status === 'omitted' ? 'Omitted' : 'Unavailable'}
          </span>
        </div>
        <p className="mt-2 text-sm text-slate-400">
          {explanation.reason ??
            'Local feature contributions were not included for this request.'}
        </p>
        {explanation.vocabulary_coverage ? (
          <VocabularyCoverageSection coverage={explanation.vocabulary_coverage} />
        ) : null}
      </div>
    );
  }

  const combined = [
    ...explanation.negative_contributions,
    ...explanation.positive_contributions,
  ].sort((a, b) => a.contribution - b.contribution);

  const chartData = combined.map((item) => ({
    term: item.term,
    contribution: Number(item.contribution.toFixed(4)),
    direction: item.direction,
  }));

  return (
    <section
      aria-label="Local model explanation"
      className="glass-panel space-y-5 rounded-2xl p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold text-white">
            Local Linguistic Feature Contributions
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            Additive log-odds contributions (TF-IDF weight × Logistic Regression coefficient)
          </p>
        </div>
        <div className="flex flex-wrap gap-2 font-mono text-xs">
          <span className="rounded-lg border border-slate-700/80 bg-slate-900/80 px-2.5 py-1 text-slate-300">
            Decision Score: {explanation.decision_score?.toFixed(4) ?? '—'}
          </span>
          <span className="rounded-lg border border-slate-700/80 bg-slate-900/80 px-2.5 py-1 text-slate-400">
            Intercept: {explanation.intercept?.toFixed(4) ?? '—'}
          </span>
          <span className="rounded-lg border border-slate-700/80 bg-slate-900/80 px-2.5 py-1 text-slate-400">
            Active Terms: {explanation.active_feature_count}
          </span>
        </div>
      </div>

      {chartData.length > 0 ? (
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 6, right: 24, left: 20, bottom: 6 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
              <XAxis
                type="number"
                stroke="#94A3B8"
                fontSize={12}
                tickFormatter={(v) => Number(v).toFixed(2)}
              />
              <YAxis
                type="category"
                dataKey="term"
                stroke="#E2E8F0"
                fontSize={12}
                width={110}
              />
              <ReferenceLine x={0} stroke="#64748B" strokeDasharray="3 3" />
              <Tooltip
                formatter={(value) => [Number(value).toFixed(4), 'Log-odds contribution']}
                contentStyle={{
                  backgroundColor: '#0B1224',
                  border: '1px solid rgba(148,163,184,0.25)',
                  borderRadius: '0.5rem',
                  color: '#F1F5F9',
                }}
              />
              <Bar dataKey="contribution" radius={[4, 4, 4, 4]} barSize={16}>
                {chartData.map((entry) => (
                  <Cell
                    key={entry.term}
                    fill={entry.contribution >= 0 ? '#10B981' : '#F43F5E'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <p className="rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-sm text-slate-400">
          No matched TF-IDF vocabulary terms contributed to this prediction.
        </p>
      )}

      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-emerald-500/20 bg-emerald-950/15 p-4">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-emerald-300">
            Features Supporting TRUE
          </h4>
          {explanation.positive_contributions.length > 0 ? (
            <ul className="mt-2.5 space-y-1.5 text-sm">
              {explanation.positive_contributions.map((item) => (
                <li
                  key={item.term}
                  className="flex items-center justify-between text-slate-200"
                >
                  <span className="font-mono text-xs">{item.term}</span>
                  <span className="font-mono text-xs font-semibold text-emerald-300">
                    +{item.contribution.toFixed(4)}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-2 text-xs text-slate-400">None in this statement.</p>
          )}
        </div>

        <div className="rounded-xl border border-rose-500/20 bg-rose-950/15 p-4">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-rose-300">
            Features Supporting FALSE
          </h4>
          {explanation.negative_contributions.length > 0 ? (
            <ul className="mt-2.5 space-y-1.5 text-sm">
              {explanation.negative_contributions.map((item) => (
                <li
                  key={item.term}
                  className="flex items-center justify-between text-slate-200"
                >
                  <span className="font-mono text-xs">{item.term}</span>
                  <span className="font-mono text-xs font-semibold text-rose-300">
                    {item.contribution.toFixed(4)}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-2 text-xs text-slate-400">None in this statement.</p>
          )}
        </div>
      </div>

      {explanation.vocabulary_coverage ? (
        <VocabularyCoverageSection coverage={explanation.vocabulary_coverage} />
      ) : null}

      {explanation.summary ? (
        <p className="text-sm leading-relaxed text-slate-300">{explanation.summary}</p>
      ) : null}

      <div className="flex items-start gap-2.5 rounded-lg border border-sky-500/20 bg-sky-950/20 px-3.5 py-2.5 text-xs text-slate-300">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" aria-hidden="true" />
        <p>
          {explanation.limitation_notice ??
            'These features represent statistical n-gram associations learned by the model, not factual verification or external evidence.'}
        </p>
      </div>
    </section>
  );
};
