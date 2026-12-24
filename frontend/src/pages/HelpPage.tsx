import React, { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  CheckCircle2,
  ChevronDown,
  FileSearch,
  HelpCircle,
  KeyRound,
  Layers,
  MessageSquare,
  RefreshCw,
  Scale,
  SearchCheck,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import {
  createSupportNote,
  deleteSupportNote,
  fetchSupportNotes,
} from '../api/client';
import { ErrorMessage } from '../components/ErrorMessage';
import { LoadingSkeleton } from '../components/LoadingSkeleton';
import { useAuth } from '../context/AuthContext';
import type { SupportNoteItem } from '../types/api';

const FAQS = [
  {
    q: 'Does a TRUE or FALSE prediction mean VeriScope AI verified factual truth?',
    a: 'No. The ML classifier detects statistical linguistic correlations learned from the 2007-2016 LIAR political-claim dataset. Only the Fact Check workspace retrieves external web sources, and even those summarize search excerpts rather than guaranteeing absolute truth.',
  },
  {
    q: 'Why are ML Analysis History and Fact-Check Reports separated in Analysis History?',
    a: 'ML predictions produce linguistic probability scores (TRUE, FALSE, UNCERTAIN), whereas Fact-Check investigations retrieve external claims and source citations (SUPPORTED, CONTRADICTED, MIXED EVIDENCE, INSUFFICIENT EVIDENCE). Keeping them in separate tabs avoids mixing incompatible metrics and filters.',
  },
  {
    q: 'What happens to my active sessions when I change my password?',
    a: 'Updating your password increments your account token version on PostgreSQL and revokes the current token ID, immediately invalidating older tokens across other browsers or sessions while refreshing your active session token.',
  },
  {
    q: 'Why does Google Sign-In show Setup Required?',
    a: 'Google OAuth requires a real GOOGLE_CLIENT_ID and authorized origin registered in Google Cloud Console and configured in backend/.env. Email and password sign-in remains fully functional in the meantime.',
  },
];

const MAX_NOTE_LENGTH = 2000;

function formatTimestamp(iso: string): string {
  const parsed = new Date(iso);
  return Number.isNaN(parsed.getTime()) ? iso : parsed.toLocaleString();
}

export const HelpPage: React.FC = () => {
  const { isAuthenticated, isLoading: authLoading } = useAuth();
  const [openFaq, setOpenFaq] = useState<number | null>(0);
  const [topic, setTopic] = useState('General Question');
  const [message, setMessage] = useState('');

  const [notes, setNotes] = useState<SupportNoteItem[]>([]);
  const [notesLoading, setNotesLoading] = useState(false);
  const [notesLoadedOnce, setNotesLoadedOnce] = useState(false);
  const [notesError, setNotesError] = useState<{ message: string; code?: string | null } | null>(
    null,
  );
  const [saving, setSaving] = useState(false);
  const [formValidationError, setFormValidationError] = useState<string | null>(null);
  const [actionBanner, setActionBanner] = useState<string | null>(null);
  const [actionError, setActionError] = useState<{ message: string; code?: string | null } | null>(
    null,
  );
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const loadNotes = useCallback(async () => {
    if (!isAuthenticated) {
      setNotes([]);
      setNotesError(null);
      setNotesLoadedOnce(false);
      return;
    }
    setNotesLoading(true);
    setNotesError(null);
    try {
      const response = await fetchSupportNotes();
      setNotes(response.items);
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setNotesError({
        message: errObj.message ?? 'Unable to load saved support notes.',
        code: errObj.code ?? null,
      });
    } finally {
      setNotesLoading(false);
      setNotesLoadedOnce(true);
    }
  }, [isAuthenticated]);

  useEffect(() => {
    if (!authLoading) {
      void loadNotes();
    }
  }, [authLoading, loadNotes]);

  const handleSubmitNote = async (event: React.FormEvent) => {
    event.preventDefault();
    setFormValidationError(null);
    setActionBanner(null);
    setActionError(null);

    if (!isAuthenticated) {
      setFormValidationError('Please sign in to save persistent support notes.');
      return;
    }

    const trimmed = message.trim();
    if (!trimmed) {
      setFormValidationError('Please enter a support note or question before saving.');
      return;
    }
    if (trimmed.length > MAX_NOTE_LENGTH) {
      setFormValidationError(
        `Support note cannot exceed ${MAX_NOTE_LENGTH.toLocaleString()} characters.`,
      );
      return;
    }

    setSaving(true);
    try {
      await createSupportNote({ topic, message: trimmed });
      setMessage('');
      setActionBanner(`Support note saved under "${topic}".`);
      await loadNotes();
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setActionError({
        message: errObj.message ?? 'Could not save support note.',
        code: errObj.code ?? null,
      });
    } finally {
      setSaving(false);
    }
  };

  const handleConfirmDelete = async (noteId: string) => {
    setDeletingId(noteId);
    setActionBanner(null);
    setActionError(null);
    try {
      await deleteSupportNote(noteId);
      setConfirmDeleteId(null);
      setActionBanner('Support note deleted.');
      await loadNotes();
    } catch (err: unknown) {
      const errObj = err as { message?: string; code?: string };
      setActionError({
        message: errObj.message ?? 'Failed to delete support note.',
        code: errObj.code ?? null,
      });
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="mx-auto w-full max-w-5xl space-y-8 px-4 py-8 sm:px-6 lg:px-8">
      <div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
          <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
          Help &amp; Support Center
        </span>
        <h1 className="mt-3 text-2xl font-bold tracking-tight text-white sm:text-3xl">
          VeriScope AI Guide &amp; Documentation
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Learn how to run linguistic scoring, batch evaluations, evidence-backed fact checks, and
          manage account security.
        </p>
      </div>

      {/* Workspace Feature Guides */}
      <section aria-label="Workspace workflows" className="grid gap-4 md:grid-cols-3">
        <div className="glass-panel space-y-2 rounded-2xl p-5">
          <SearchCheck className="h-5 w-5 text-violet-400" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-white">Detection Workspace</h2>
          <p className="text-xs leading-relaxed text-slate-400">
            Paste a single claim (up to 10,000 chars) to get P(TRUE), P(FALSE), confidence
            abstention guardrails, and exact TF-IDF log-odds token explanations.
          </p>
          <Link to="/dashboard" className="inline-block text-xs font-semibold text-sky-300 hover:underline">
            Open Detection Workspace
          </Link>
        </div>

        <div className="glass-panel space-y-2 rounded-2xl p-5">
          <Layers className="h-5 w-5 text-sky-400" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-white">Batch Analysis</h2>
          <p className="text-xs leading-relaxed text-slate-400">
            Evaluate up to 20 statements per submission with indexed results. Invalid rows return
            explicit per-item validation details without failing valid rows.
          </p>
          <Link to="/batch" className="inline-block text-xs font-semibold text-sky-300 hover:underline">
            Open Batch Analysis
          </Link>
        </div>

        <div className="glass-panel space-y-2 rounded-2xl p-5">
          <FileSearch className="h-5 w-5 text-emerald-400" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-white">Fact Check Engine</h2>
          <p className="text-xs leading-relaxed text-slate-400">
            Extracts checkable claims, retrieves external sources (via Tavily when configured),
            assesses primary vs secondary provenance, and compares stance against claims.
          </p>
          <Link to="/fact-check" className="inline-block text-xs font-semibold text-sky-300 hover:underline">
            Open Fact Check
          </Link>
        </div>
      </section>

      {/* Understanding Outputs & Credibility */}
      <section aria-label="Understanding results" className="grid gap-4 md:grid-cols-2">
        <div className="glass-panel space-y-3 rounded-2xl p-5">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Scale className="h-4 w-4 text-violet-400" aria-hidden="true" />
            Understanding ML Predictions vs Evidence Verdicts
          </h2>
          <ul className="space-y-2 text-xs leading-relaxed text-slate-300">
            <li>
              <strong className="text-white">TRUE / FALSE / UNCERTAIN:</strong> Statistical ML
              linguistic outputs. Claims with confidence below the abstention threshold (default
              55%) return <code className="font-mono text-amber-300">UNCERTAIN</code>.
            </li>
            <li>
              <strong className="text-white">SUPPORTED / CONTRADICTED / MIXED / INSUFFICIENT:</strong>{' '}
              Evidence verdicts derived from retrieved sources and explicit claim-context stance
              checks.
            </li>
          </ul>
        </div>

        <div className="glass-panel space-y-3 rounded-2xl p-5">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
            <ShieldAlert className="h-4 w-4 text-sky-400" aria-hidden="true" />
            Source Credibility &amp; Account Security
          </h2>
          <ul className="space-y-2 text-xs leading-relaxed text-slate-300">
            <li>
              <strong className="text-white">Primary vs Secondary Sources:</strong> Official
              institutional/government statements and original datasets rank separately from news
              reports or academic literature reviews, with duplicate publishers deduplicated.
            </li>
            <li>
              <strong className="text-white">Password &amp; Account Help:</strong> Update your
              display name, profile picture, or password anytime from{' '}
              <Link to="/profile?section=password" className="font-semibold text-sky-300 hover:underline">
                Profile &rarr; Change Password
              </Link>
              .
            </li>
          </ul>
        </div>
      </section>

      {/* FAQ Accordion */}
      <section aria-label="Frequently asked questions" className="glass-panel space-y-3 rounded-2xl p-6">
        <h2 className="flex items-center gap-2 text-base font-semibold text-white">
          <KeyRound className="h-4 w-4 text-amber-400" aria-hidden="true" />
          Frequently Asked Questions
        </h2>
        <div className="divide-y divide-slate-800/80">
          {FAQS.map((item, idx) => {
            const isOpen = openFaq === idx;
            return (
              <div key={item.q} className="py-3">
                <button
                  type="button"
                  onClick={() => setOpenFaq(isOpen ? null : idx)}
                  aria-expanded={isOpen}
                  className="flex w-full items-center justify-between gap-3 text-left text-sm font-medium text-slate-100 hover:text-white"
                >
                  <span>{item.q}</span>
                  <ChevronDown
                    className={`h-4 w-4 shrink-0 text-slate-400 transition-transform ${
                      isOpen ? 'rotate-180' : ''
                    }`}
                    aria-hidden="true"
                  />
                </button>
                {isOpen ? (
                  <p className="mt-2 text-xs leading-relaxed text-slate-400">{item.a}</p>
                ) : null}
              </div>
            );
          })}
        </div>
      </section>

      {/* Support Contact Notice + Persistent Support Notes */}
      <section aria-label="Support and contact" className="glass-panel space-y-5 rounded-2xl p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold text-white">
              <MessageSquare className="h-4 w-4 text-emerald-400" aria-hidden="true" />
              Support Contact Notice &amp; Saved Notes
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-400">
              External support email ticketing is not configured in this self-hosted workspace.
              Authenticated users can persist support notes below in PostgreSQL or review
              diagnostic endpoints at{' '}
              <code className="font-mono text-sky-300">/api/v1/health</code> and{' '}
              <code className="font-mono text-sky-300">/api/v1/ready</code>.
            </p>
          </div>
          {isAuthenticated ? (
            <button
              type="button"
              onClick={() => void loadNotes()}
              disabled={notesLoading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-slate-900/70 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${notesLoading ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              Refresh Notes
            </button>
          ) : null}
        </div>

        {isAuthenticated ? (
          <form onSubmit={handleSubmitNote} noValidate className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-3">
              <div>
                <label htmlFor="support-topic" className="mb-1 block text-xs font-medium text-slate-300">
                  Topic
                </label>
                <select
                  id="support-topic"
                  value={topic}
                  onChange={(e) => setTopic(e.target.value)}
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3 py-2 text-xs text-slate-100 focus:border-violet-500 focus:outline-none"
                >
                  <option value="General Question">General Question</option>
                  <option value="Fact-Check Evidence">Fact-Check Evidence</option>
                  <option value="Account & Authentication">Account &amp; Authentication</option>
                  <option value="Bug Report">Bug Report</option>
                </select>
              </div>
              <div className="sm:col-span-2">
                <div className="mb-1 flex items-center justify-between">
                  <label htmlFor="support-message" className="block text-xs font-medium text-slate-300">
                    Note / Question
                  </label>
                  <span className="text-[11px] text-slate-500">
                    {message.length} / {MAX_NOTE_LENGTH}
                  </span>
                </div>
                <input
                  id="support-message"
                  type="text"
                  value={message}
                  onChange={(e) => setMessage(e.target.value)}
                  placeholder="Describe your question or diagnostic observation..."
                  className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-violet-500 focus:outline-none"
                />
              </div>
            </div>

            {formValidationError ? (
              <ErrorMessage title="Invalid Support Note" message={formValidationError} />
            ) : null}

            {actionError ? (
              <ErrorMessage
                title="Support Note Error"
                message={actionError.message}
                code={actionError.code}
              />
            ) : null}

            {actionBanner ? (
              <div
                role="status"
                className="flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-950/25 px-3.5 py-2.5 text-xs text-emerald-200"
              >
                <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{actionBanner}</span>
              </div>
            ) : null}

            <button
              type="submit"
              disabled={saving}
              className="rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-4 py-2 text-xs font-semibold text-emerald-100 transition hover:bg-emerald-500/25 disabled:opacity-50"
            >
              {saving ? 'Saving Note...' : 'Record Support Note'}
            </button>
          </form>
        ) : (
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-xs text-slate-300">
            <p>
              <Link to="/login" className="font-semibold text-sky-300 hover:underline">
                Sign in to your account
              </Link>{' '}
              to save support notes in PostgreSQL and manage them across sessions.
            </p>
          </div>
        )}

        {/* Saved Support Notes List */}
        {isAuthenticated ? (
          <div className="space-y-3 border-t border-slate-800/80 pt-4">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Saved Support Notes ({notes.length})
              </h3>
            </div>

            {notesError ? (
              <ErrorMessage
                title="Could Not Load Support Notes"
                message={notesError.message}
                code={notesError.code}
              />
            ) : notesLoading || !notesLoadedOnce ? (
              <LoadingSkeleton rows={2} label="Loading saved support notes..." />
            ) : notes.length === 0 ? (
              <div className="rounded-xl border border-slate-800/80 bg-slate-950/40 p-5 text-center text-xs text-slate-400">
                No saved support notes yet. Record a note above to store it in your account.
              </div>
            ) : (
              <ul className="space-y-2.5" aria-label="Saved support notes">
                {notes.map((note) => {
                  const isConfirming = confirmDeleteId === note.id;
                  const isDeleting = deletingId === note.id;
                  return (
                    <li
                      key={note.id}
                      className="rounded-xl border border-slate-800/90 bg-slate-950/60 p-4"
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0 flex-1 space-y-1.5">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="rounded-md border border-violet-500/35 bg-violet-500/15 px-2 py-0.5 text-[11px] font-semibold text-violet-200">
                              {note.topic}
                            </span>
                            <span className="text-[11px] text-slate-500">
                              {formatTimestamp(note.created_at)}
                            </span>
                          </div>
                          <p className="break-words text-sm text-slate-200">{note.message}</p>
                        </div>

                        <div className="shrink-0">
                          {isConfirming ? (
                            <div className="flex items-center gap-1.5">
                              <button
                                type="button"
                                onClick={() => void handleConfirmDelete(note.id)}
                                disabled={isDeleting}
                                className="rounded-lg border border-rose-500/50 bg-rose-600/20 px-2.5 py-1 text-[11px] font-semibold text-rose-200 hover:bg-rose-600/35 disabled:opacity-50"
                              >
                                {isDeleting ? 'Deleting...' : 'Confirm'}
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                disabled={isDeleting}
                                className="rounded-lg border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(note.id)}
                              aria-label={`Delete support note ${note.id}`}
                              title="Delete support note"
                              className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-800 text-slate-400 transition hover:border-rose-500/40 hover:bg-rose-950/30 hover:text-rose-300"
                            >
                              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                            </button>
                          )}
                        </div>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        ) : null}
      </section>
    </div>
  );
};
