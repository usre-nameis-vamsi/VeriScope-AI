import React from 'react';
import { BrainCircuit, Radar, SearchCheck } from 'lucide-react';
import authAiNeuralImg from '../assets/auth-ai-neural.jpg';
import authFakeNewsImg from '../assets/auth-fake-news.jpg';

interface AuthSplitLayoutProps {
  badgeLabel: string;
  children: React.ReactNode;
}

export const AuthSplitLayout: React.FC<AuthSplitLayoutProps> = ({ badgeLabel, children }) => {
  return (
    <div className="relative flex min-h-[calc(100vh-8.5rem)] w-full items-center justify-center overflow-hidden px-4 py-6 sm:px-6 lg:px-8">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_22%_25%,rgba(56,189,248,0.12),transparent_45%),radial-gradient(circle_at_80%_75%,rgba(139,92,246,0.14),transparent_45%)]"
      />

      <div className="relative w-full max-w-5xl overflow-hidden rounded-3xl border border-slate-700/60 bg-[#0A1124]/95 shadow-2xl shadow-black/60 ring-1 ring-violet-500/20 backdrop-blur-xl">
        <div className="grid md:grid-cols-12">
          {/* Left Visual Showcase Section */}
          <aside
            aria-label="VeriScope AI visual showcase"
            className="relative flex flex-col justify-between border-b border-slate-800/80 bg-gradient-to-b from-[#070E21] via-[#091229] to-[#0B1530] p-5 sm:p-6 md:col-span-5 md:border-b-0 md:border-r lg:col-span-6 lg:p-8"
          >
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-violet-500 to-sky-500 shadow-md shadow-sky-500/20">
                  <Radar className="h-5 w-5 text-white" aria-hidden="true" />
                </span>
                <div>
                  <p className="text-sm font-bold tracking-tight text-white">VeriScope AI</p>
                  <p className="text-xs font-medium text-sky-300">See Beyond the Headlines.</p>
                </div>
              </div>
              <span className="hidden rounded-full border border-violet-500/30 bg-violet-500/10 px-2.5 py-0.5 text-[11px] font-medium text-violet-200 sm:inline-flex">
                {badgeLabel}
              </span>
            </div>

            {/* Dual Visual Concept Grid (Stacked on Desktop/Tablet, Compact 2-Column Strip on Mobile) */}
            <div className="mt-4 grid grid-cols-2 gap-3 md:mt-6 md:grid-cols-1 md:gap-4">
              {/* Visual 1: Fake News Detection */}
              <figure className="group relative overflow-hidden rounded-2xl border border-slate-700/70 bg-slate-950 transition-colors duration-300 hover:border-sky-400/50">
                <img
                  src={authFakeNewsImg}
                  alt="Magnifying glass inspecting printed newsprint headline reading Fact or Fiction"
                  className="h-28 w-full object-cover brightness-90 transition-transform duration-500 group-hover:scale-[1.03] sm:h-32 md:h-40 lg:h-44"
                />
                <div
                  aria-hidden="true"
                  className="absolute inset-0 bg-gradient-to-t from-[#060B18] via-[#060B18]/45 to-transparent"
                />
                <figcaption className="absolute inset-x-0 bottom-0 flex items-center justify-between gap-2 p-2.5 sm:p-3.5">
                  <div className="min-w-0">
                    <p className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-sky-300 sm:text-[11px]">
                      <SearchCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span>Claim Forensics</span>
                    </p>
                    <p className="truncate text-xs font-medium text-slate-100 sm:text-sm">
                      Headline &amp; Misinformation Analysis
                    </p>
                  </div>
                </figcaption>
              </figure>

              {/* Visual 2: Artificial Intelligence */}
              <figure className="group relative overflow-hidden rounded-2xl border border-slate-700/70 bg-slate-950 transition-colors duration-300 hover:border-violet-400/50">
                <img
                  src={authAiNeuralImg}
                  alt="Digital human profile illuminated by electric blue neural network circuits"
                  className="h-28 w-full object-cover brightness-95 transition-transform duration-500 group-hover:scale-[1.03] sm:h-32 md:h-40 lg:h-44"
                />
                <div
                  aria-hidden="true"
                  className="absolute inset-0 bg-gradient-to-t from-[#060B18] via-[#060B18]/40 to-transparent"
                />
                <figcaption className="absolute inset-x-0 bottom-0 flex items-center justify-between gap-2 p-2.5 sm:p-3.5">
                  <div className="min-w-0">
                    <p className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-violet-300 sm:text-[11px]">
                      <BrainCircuit className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span>Neural Intelligence</span>
                    </p>
                    <p className="truncate text-xs font-medium text-slate-100 sm:text-sm">
                      Explainable ML &amp; Confidence Scoring
                    </p>
                  </div>
                </figcaption>
              </figure>
            </div>

            <p className="mt-4 hidden text-xs leading-relaxed text-slate-400 md:block">
              Inspect political claims and headlines with transparent TF-IDF log-odds attribution,
              abstention thresholds, and private PostgreSQL analysis history.
            </p>
          </aside>

          {/* Right Authentication Form Section */}
          <section className="flex flex-col justify-center bg-[#0A1124]/80 p-6 sm:p-8 md:col-span-7 lg:col-span-6 lg:p-10">
            {children}
          </section>
        </div>
      </div>
    </div>
  );
};
