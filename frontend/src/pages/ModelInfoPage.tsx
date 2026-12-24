import React, { useEffect, useState } from 'react';
import { ApiClientError, fetchModelInfo } from '../api/client';
import { Disclaimer } from '../components/Disclaimer';
import { ErrorMessage } from '../components/ErrorMessage';
import { LoadingSkeleton } from '../components/LoadingSkeleton';
import { ResearchBaselineNotice } from '../components/ResearchBaselineNotice';
import type { ModelInfoResponse } from '../types/api';

function pct(val: number | null | undefined): string {
  if (val === null || val === undefined) {
    return '—';
  }
  return `${(val * 100).toFixed(2)}%`;
}

export const ModelInfoPage: React.FC = () => {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<{ code: string | null; message: string } | null>(null);

  useEffect(() => {
    let active = true;
    fetchModelInfo()
      .then((data) => {
        if (active) {
          setInfo(data);
        }
      })
      .catch((err) => {
        if (!active) {
          return;
        }
        if (err instanceof ApiClientError) {
          setError({ code: err.code, message: err.message });
        } else {
          setError({ code: 'FETCH_ERROR', message: 'Unable to load model metadata.' });
        }
      })
      .finally(() => {
        if (active) {
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="mx-auto max-w-6xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
        <h1 className="text-2xl font-bold text-white">Model Card &amp; Evaluation Metrics</h1>
        <LoadingSkeleton rows={6} label="Loading model metadata..." />
      </div>
    );
  }

  if (error || !info) {
    return (
      <div className="mx-auto max-w-6xl space-y-6 px-4 py-8 sm:px-6 lg:px-8">
        <h1 className="text-2xl font-bold text-white">Model Card &amp; Evaluation Metrics</h1>
        <ErrorMessage
          title="Could Not Load Model Info"
          code={error?.code ?? 'LOAD_ERROR'}
          message={error?.message ?? 'Model metadata is unavailable.'}
        />
      </div>
    );
  }

  const valLr = info.validation_metrics.selected_logistic_regression.metrics;
  const valSvm = info.validation_metrics.comparison_linear_svm.metrics;
  const testMetrics = info.frozen_test_metrics;
  const cm = testMetrics.confusion_matrix;

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">
            Model Card &amp; Benchmark Metrics
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Live metadata served from <code className="font-mono text-sky-300">GET /api/v1/model/info</code>.
          </p>
        </div>

        <ResearchBaselineNotice productionValidated={info.production_validated} />
      </div>

      {/* Overview Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="glass-panel rounded-2xl p-4">
          <p className="text-xs text-slate-400">Model Name</p>
          <p className="mt-1 font-mono text-sm font-semibold text-white">{info.model_name}</p>
        </div>
        <div className="glass-panel rounded-2xl p-4">
          <p className="text-xs text-slate-400">Model Version</p>
          <p className="mt-1 font-mono text-sm font-semibold text-violet-300">{info.model_version}</p>
        </div>
        <div className="glass-panel rounded-2xl p-4">
          <p className="text-xs text-slate-400">Algorithm</p>
          <p className="mt-1 text-sm font-semibold text-white">{info.algorithm}</p>
        </div>
        <div className="glass-panel rounded-2xl p-4">
          <p className="text-xs text-slate-400">Dataset</p>
          <p className="mt-1 text-sm font-semibold text-white">{info.dataset_name}</p>
        </div>
      </div>

      {/* Validation vs Frozen Test Metrics (Strictly Separated) */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="glass-panel space-y-4 rounded-2xl p-6">
          <div>
            <h2 className="text-lg font-semibold text-white">
              Validation Metrics (Model Selection Split)
            </h2>
            <p className="text-xs text-slate-400">{info.validation_metrics.selection_split}</p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 text-xs text-slate-400">
                <tr>
                  <th className="py-2">Model</th>
                  <th className="py-2">Accuracy</th>
                  <th className="py-2">Macro F1</th>
                  <th className="py-2">ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono text-xs">
                <tr className="text-emerald-300">
                  <td className="py-2.5 font-sans font-semibold">
                    Logistic Regression (Selected)
                  </td>
                  <td>{pct(valLr.accuracy)}</td>
                  <td>{pct(valLr.macro_f1)}</td>
                  <td>{valLr.roc_auc?.toFixed(4) ?? '—'}</td>
                </tr>
                <tr className="text-slate-300">
                  <td className="py-2.5 font-sans">LinearSVC (Comparison)</td>
                  <td>{pct(valSvm.accuracy)}</td>
                  <td>{pct(valSvm.macro_f1)}</td>
                  <td>{valSvm.roc_auc?.toFixed(4) ?? '—'}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="glass-panel space-y-4 rounded-2xl border-sky-500/25 p-6">
          <div>
            <h2 className="text-lg font-semibold text-white">
              Frozen Held-Out Test Metrics (Single Evaluation)
            </h2>
            <p className="text-xs text-slate-400">{testMetrics.evaluation_note}</p>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            <div className="rounded-xl bg-navy-950/80 p-3">
              <p className="text-xs text-slate-400">Accuracy</p>
              <p className="mt-1 font-mono text-lg font-bold text-white">
                {pct(testMetrics.accuracy)}
              </p>
            </div>
            <div className="rounded-xl bg-navy-950/80 p-3">
              <p className="text-xs text-slate-400">Macro F1</p>
              <p className="mt-1 font-mono text-lg font-bold text-sky-300">
                {pct(testMetrics.macro_f1)}
              </p>
            </div>
            <div className="rounded-xl bg-navy-950/80 p-3">
              <p className="text-xs text-slate-400">Weighted F1</p>
              <p className="mt-1 font-mono text-lg font-bold text-white">
                {pct(testMetrics.weighted_f1)}
              </p>
            </div>
            <div className="rounded-xl bg-navy-950/80 p-3">
              <p className="text-xs text-slate-400">ROC-AUC</p>
              <p className="mt-1 font-mono text-lg font-bold text-violet-300">
                {testMetrics.roc_auc?.toFixed(4) ?? '—'}
              </p>
            </div>
            <div className="rounded-xl bg-navy-950/80 p-3">
              <p className="text-xs text-slate-400">Precision (TRUE)</p>
              <p className="mt-1 font-mono text-lg font-bold text-emerald-300">
                {pct(testMetrics.precision)}
              </p>
            </div>
            <div className="rounded-xl bg-navy-950/80 p-3">
              <p className="text-xs text-slate-400">Recall (TRUE)</p>
              <p className="mt-1 font-mono text-lg font-bold text-emerald-300">
                {pct(testMetrics.recall)}
              </p>
            </div>
          </div>

          {cm && cm.length === 2 ? (
            <div className="rounded-xl border border-slate-800 bg-navy-950/60 p-3 text-xs">
              <p className="mb-2 font-semibold text-slate-300">
                Confusion Matrix (n = {testMetrics.n_samples})
              </p>
              <div className="grid grid-cols-3 gap-2 text-center font-mono">
                <div />
                <div className="text-slate-400">Pred FALSE</div>
                <div className="text-slate-400">Pred TRUE</div>
                <div className="text-left text-slate-400">Actual FALSE</div>
                <div className="rounded bg-slate-800/80 py-1 text-white">{cm[0][0]}</div>
                <div className="rounded bg-rose-950/40 py-1 text-rose-300">{cm[0][1]}</div>
                <div className="text-left text-slate-400">Actual TRUE</div>
                <div className="rounded bg-amber-950/40 py-1 text-amber-300">{cm[1][0]}</div>
                <div className="rounded bg-emerald-950/40 py-1 text-emerald-300">{cm[1][1]}</div>
              </div>
            </div>
          ) : null}
        </section>
      </div>

      {/* TF-IDF, Splits & Binary Mapping */}
      <div className="grid gap-6 md:grid-cols-3">
        <section className="glass-panel space-y-3 rounded-2xl p-5">
          <h3 className="text-sm font-semibold text-white">TF-IDF Configuration</h3>
          <dl className="space-y-1.5 text-xs">
            <div className="flex justify-between">
              <dt className="text-slate-400">N-gram range</dt>
              <dd className="font-mono text-slate-200">
                ({info.tfidf_configuration.ngram_range.join(', ')})
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">Max features</dt>
              <dd className="font-mono text-slate-200">
                {info.tfidf_configuration.max_features.toLocaleString()}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">min_df / max_df</dt>
              <dd className="font-mono text-slate-200">
                {info.tfidf_configuration.min_df} / {info.tfidf_configuration.max_df}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">sublinear_tf</dt>
              <dd className="font-mono text-slate-200">
                {String(info.tfidf_configuration.sublinear_tf)}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">stop_words_mode</dt>
              <dd className="font-mono text-slate-200">
                {info.tfidf_configuration.stop_words_mode}
              </dd>
            </div>
          </dl>
        </section>

        <section className="glass-panel space-y-3 rounded-2xl p-5">
          <h3 className="text-sm font-semibold text-white">Reconstructed Splits</h3>
          <dl className="space-y-2 text-xs">
            {Object.entries(info.dataset_splits).map(([split, stats]) => (
              <div key={split} className="flex justify-between">
                <dt className="capitalize text-slate-400">{split}</dt>
                <dd className="font-mono text-slate-200">
                  {stats.n_samples.toLocaleString()} ({stats.class_counts.TRUE}T /{' '}
                  {stats.class_counts.FALSE}F)
                </dd>
              </div>
            ))}
          </dl>
        </section>

        <section className="glass-panel space-y-3 rounded-2xl p-5">
          <h3 className="text-sm font-semibold text-white">Binary Label Mapping</h3>
          <div className="space-y-2 text-xs">
            <div>
              <span className="font-semibold text-emerald-300">TRUE: </span>
              <span className="font-mono text-slate-300">
                {info.binary_classification_mapping.TRUE.join(', ')}
              </span>
            </div>
            <div>
              <span className="font-semibold text-rose-300">FALSE: </span>
              <span className="font-mono text-slate-300">
                {info.binary_classification_mapping.FALSE.join(', ')}
              </span>
            </div>
          </div>
        </section>
      </div>

      {/* Limitations */}
      <section className="glass-panel space-y-3 rounded-2xl p-6">
        <h2 className="text-base font-semibold text-white">Known Limitations &amp; Readiness</h2>
        <p className="text-xs text-amber-300">{info.readiness_status.note}</p>
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-300">
          {info.known_limitations.map((limitation, idx) => (
            <li key={idx}>{limitation}</li>
          ))}
        </ul>
      </section>

      <Disclaimer text={info.disclaimer} />
    </div>
  );
};
