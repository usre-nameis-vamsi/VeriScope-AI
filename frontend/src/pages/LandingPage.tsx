import React from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  BarChart3,
  Cpu,
  Layers,
  Scale,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { Disclaimer } from '../components/Disclaimer';

const FEATURES = [
  {
    icon: Sparkles,
    title: 'Leak-Free Linear NLP Pipeline',
    description:
      'Deterministic Unicode and negation-preserving preprocessing paired with TF-IDF unigrams/bigrams and Logistic Regression.',
  },
  {
    icon: Scale,
    title: 'Uncertainty & Abstention Guardrails',
    description:
      'Flags low-confidence predictions as UNCERTAIN below configurable thresholds instead of forcing unreliable binary labels.',
  },
  {
    icon: BarChart3,
    title: 'Exact Log-Odds Explainability',
    description:
      'Decomposes every prediction into exact positive and negative TF-IDF feature contributions with zero surrogate error.',
  },
  {
    icon: Layers,
    title: 'Controlled Batch Evaluation',
    description:
      'Processes up to 20 claims per batch with indexed results and explicit validation feedback for malformed inputs.',
  },
];

const STEPS = [
  {
    step: '01',
    title: 'Normalize & Tokenize',
    body: 'TextPreprocessor applies NFKC normalization, cleans control characters, normalizes URLs, and retains negation cues.',
  },
  {
    step: '02',
    title: 'Score & Calibrate',
    body: 'TF-IDF weighted n-grams feed the frozen Logistic Regression classifier to estimate P(TRUE), P(FALSE), and confidence.',
  },
  {
    step: '03',
    title: 'Explain or Abstain',
    body: 'Predictions above the confidence threshold show exact token attributions; borderline claims trigger an explicit UNCERTAIN abstention.',
  },
];

const STACK = [
  { name: 'React + TypeScript', role: 'Type-safe SaaS interface & Recharts analytics' },
  { name: 'FastAPI + Pydantic', role: 'Versioned REST API & strict request/response contracts' },
  { name: 'Scikit-learn', role: 'Frozen TF-IDF (25k features) + Logistic Regression pipeline' },
  { name: 'LIAR Benchmark', role: 'Reconstructed, leak-free train/val/test political claim splits' },
];

export const LandingPage: React.FC = () => {
  return (
    <div className="mx-auto max-w-7xl space-y-20 px-4 py-12 sm:px-6 lg:px-8">
      {/* Hero */}
      <section className="relative overflow-hidden rounded-3xl border border-slate-800/80 bg-gradient-to-br from-[#0E1730] via-[#0B1224] to-[#13112B] px-6 py-16 sm:px-12 lg:py-20">
        <div className="max-w-3xl space-y-6">
          <div className="inline-flex items-center gap-2 rounded-full border border-violet-500/30 bg-violet-500/10 px-3.5 py-1 text-xs font-medium text-violet-200">
            <ShieldCheck className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
            <span>VeriScope AI — Research Baseline Platform</span>
          </div>

          <h1 className="text-3xl font-extrabold tracking-tight text-white sm:text-5xl">
            Intelligent Fake News &amp; Misinformation Detection Platform
          </h1>

          <p className="text-base leading-relaxed text-slate-300 sm:text-lg">
            Analyze political claims and news statements with transparent TF-IDF log-odds
            explanations, calibrated probability breakdowns, and principled abstention when
            model confidence is low.
          </p>

          <div className="flex flex-wrap gap-4 pt-2">
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-sky-600 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-violet-600/25 transition hover:from-violet-500 hover:to-sky-500"
            >
              <span>Analyze a Statement</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Link>
            <Link
              to="/model"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/70 px-6 py-3 text-sm font-semibold text-slate-200 transition hover:border-slate-500 hover:bg-slate-800"
            >
              <Cpu className="h-4 w-4 text-sky-400" aria-hidden="true" />
              <span>Explore the Technology</span>
            </Link>
          </div>
        </div>
      </section>

      {/* Product Features */}
      <section aria-labelledby="features-heading" className="space-y-8">
        <div className="space-y-2">
          <h2 id="features-heading" className="text-2xl font-bold text-white">
            Built for Transparency &amp; Rigor
          </h2>
          <p className="text-sm text-slate-400">
            Every prediction exposes its confidence bounds, abstention policy, and exact lexical drivers.
          </p>
        </div>

        <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map(({ icon: Icon, title, description }) => (
            <div key={title} className="glass-panel rounded-2xl p-6 transition hover:border-violet-500/35">
              <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl bg-violet-500/15 text-violet-300">
                <Icon className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="mt-4 text-base font-semibold text-white">{title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">{description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* How It Works */}
      <section id="how-it-works" aria-labelledby="how-heading" className="space-y-8">
        <div className="space-y-2">
          <h2 id="how-heading" className="text-2xl font-bold text-white">
            How VeriScope AI Works
          </h2>
          <p className="text-sm text-slate-400">
            A deterministic end-to-end pipeline from raw claim text to explainable scoring.
          </p>
        </div>

        <div className="grid gap-6 md:grid-cols-3">
          {STEPS.map((item) => (
            <div key={item.step} className="glass-panel rounded-2xl p-6">
              <span className="font-mono text-xs font-semibold text-sky-400">STEP {item.step}</span>
              <h3 className="mt-2 text-lg font-semibold text-white">{item.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-400">{item.body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Technology Stack */}
      <section id="technology" aria-labelledby="tech-heading" className="space-y-8">
        <div className="space-y-2">
          <h2 id="tech-heading" className="text-2xl font-bold text-white">
            Technology Stack
          </h2>
          <p className="text-sm text-slate-400">
            Modular architecture connecting reproducible ML artifacts to a typed FastAPI &amp; React stack.
          </p>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {STACK.map((item) => (
            <div key={item.name} className="rounded-2xl border border-slate-800 bg-navy-900/70 p-5">
              <p className="font-semibold text-violet-200">{item.name}</p>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{item.role}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Disclaimer */}
      <section aria-label="Responsible AI statement">
        <Disclaimer />
      </section>
    </div>
  );
};
