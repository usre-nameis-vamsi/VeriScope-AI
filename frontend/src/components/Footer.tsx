import React from 'react';

export const Footer: React.FC = () => {
  return (
    <footer className="border-t border-slate-800/80 bg-[#060B18] py-8 text-xs text-slate-400">
      <div className="mx-auto flex max-w-7xl flex-col items-center justify-center gap-3 px-4 text-center sm:px-6 lg:px-8">
        <div>
          <p className="font-semibold text-slate-200">
            VeriScope AI — Intelligent Fake News &amp; Misinformation Detection Platform
          </p>
          <p className="mt-1">
            Phase 1 Baseline: TF-IDF + Logistic Regression trained on reconstructed LIAR dataset.
            Research prototype — not factual verification.
          </p>
        </div>

        <p className="pt-1 text-sm font-medium tracking-wide text-slate-300">
          Built with{' '}
          <span
            role="img"
            aria-label="love"
            className="inline-block text-rose-400 drop-shadow-[0_0_8px_rgba(251,113,133,0.45)]"
          >
            ❤️
          </span>{' '}
          by{' '}
          <span className="bg-gradient-to-r from-violet-400 via-indigo-300 to-sky-400 bg-clip-text font-semibold text-transparent">
            Vamsi Chanumolu
          </span>
        </p>
      </div>
    </footer>
  );
};
