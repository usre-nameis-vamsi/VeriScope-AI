"""Claim-specific temporal relevance and publication-date assessment utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from .evidence_normalizer import NormalizedEvidence

TemporalStatus = Literal[
    "historical_event_claim",
    "current_evidence_available",
    "mixed_temporal_evidence",
    "potentially_outdated_evidence",
    "undated_current_claim",
    "general_timeless_or_unspecified",
]

ItemTemporalRelevance = Literal[
    "current",
    "historical_appropriate",
    "potentially_outdated",
    "undated",
]

_TIME_SENSITIVE_CUES = (
    "currently",
    "right now",
    "at present",
    "presently",
    "today",
    "nowadays",
    "these days",
    "this year",
    "this month",
    "latest",
    "most recent",
    "up to date",
    "still operates",
    "still holds",
    "still serves",
    "still is",
    "remains the",
    "current ceo",
    "current president",
    "current prime minister",
    "current chair",
    "current leader",
    "current rate",
    "current price",
    "current status",
    "serves as",
    "holds the office",
    "is the ceo of",
    "is the president of",
    "is the prime minister of",
    "unemployment rate is",
    "inflation rate is",
)

_AS_OF_RE = re.compile(r"\bas\s+of\s+(?:[a-z]+\s+)?(?P<year>(?:19|20)\d{2})\b", re.IGNORECASE)
_IN_YEAR_RE = re.compile(r"\b(?:in|on|during|since|from)\s+(?:[a-z]+\s+\d{1,2},?\s+)?(?P<year>(?:19|20)\d{2})\b", re.IGNORECASE)
_ANY_YEAR_RE = re.compile(r"\b(?P<year>(?:19|20)\d{2})\b")
_HISTORICAL_PAST_VERBS_RE = re.compile(
    r"\b(?:was|were|did|landed|launched|characterized|declared|enacted|signed|passed|"
    r"occurred|happened|founded|established|won|lost|died|resigned|ended|began|started)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TemporalClaimProfile:
    """Describes whether a claim asserts a fixed historical event or a mutable current state."""

    is_time_sensitive: bool
    is_historical_fixed_event: bool
    claim_year: int | None
    temporal_cues: tuple[str, ...]
    explanation: str


@dataclass(frozen=True)
class TemporalAssessmentResult:
    """Aggregated temporal assessment across evidence retrieved for a claim."""

    is_time_sensitive: bool
    is_historical_fixed_event: bool
    temporal_status: TemporalStatus
    reference_year: int
    newest_evidence_year: int | None
    oldest_evidence_year: int | None
    outdated_evidence_count: int
    undated_evidence_count: int
    summary: str
    item_tags: dict[str, ItemTemporalRelevance]


def parse_publication_year(pub_date: str | None) -> int | None:
    """Extract a 4-digit calendar year cleanly from ISO or natural-language publication dates."""
    if not pub_date or not isinstance(pub_date, str):
        return None
    m = _ANY_YEAR_RE.search(pub_date.strip())
    if not m:
        return None
    year = int(m.group("year"))
    if 1900 <= year <= 2100:
        return year
    return None


def analyze_claim_temporality(
    claim_text: str,
    *,
    reference_year: int | None = None,
) -> TemporalClaimProfile:
    """
    Distinguish fixed historical events (where historical records remain valid)
    from mutable/current-state claims (where outdated evidence must be flagged).
    """
    ref_year = reference_year or datetime.now(timezone.utc).year
    lowered = claim_text.lower()
    matched_cues: list[str] = [cue for cue in _TIME_SENSITIVE_CUES if cue in lowered]

    as_of_match = _AS_OF_RE.search(lowered)
    if as_of_match:
        matched_cues.append(as_of_match.group(0).strip())

    years = [int(m.group("year")) for m in _ANY_YEAR_RE.finditer(claim_text)]
    claim_year = years[0] if years else None
    has_past_event_cue = bool(_HISTORICAL_PAST_VERBS_RE.search(lowered))

    # Specific historical year in the past with past-tense event phrasing and no present override
    if years and max(years) < ref_year and has_past_event_cue and not [
        c for c in matched_cues if not c.startswith("as of")
    ]:
        return TemporalClaimProfile(
            is_time_sensitive=False,
            is_historical_fixed_event=True,
            claim_year=claim_year,
            temporal_cues=tuple(dict.fromkeys(matched_cues)),
            explanation=(
                f"Claim refers to a fixed historical event ({claim_year}); "
                "contemporary and retrospective records remain valid regardless of age."
            ),
        )

    if matched_cues:
        return TemporalClaimProfile(
            is_time_sensitive=True,
            is_historical_fixed_event=False,
            claim_year=claim_year,
            temporal_cues=tuple(dict.fromkeys(matched_cues)),
            explanation=(
                "Claim asserts a time-sensitive or mutable current state "
                f"({', '.join(dict.fromkeys(matched_cues))[:80]}); newer evidence takes priority over older snapshots."
            ),
        )

    # Fixed past event year without explicit past-tense marker (e.g., "1969 Apollo 11 moon landing")
    if years and max(years) < ref_year and not as_of_match:
        return TemporalClaimProfile(
            is_time_sensitive=False,
            is_historical_fixed_event=True,
            claim_year=claim_year,
            temporal_cues=(),
            explanation=(
                f"Claim specifies a past calendar reference ({claim_year}); "
                "historical records from that period are relevant."
            ),
        )

    return TemporalClaimProfile(
        is_time_sensitive=False,
        is_historical_fixed_event=False,
        claim_year=claim_year,
        temporal_cues=(),
        explanation="Claim does not express an explicit current-state or shifting-date constraint.",
    )


def assess_evidence_temporality(
    claim_profile: TemporalClaimProfile,
    evidence_items: list[NormalizedEvidence],
    *,
    reference_year: int | None = None,
) -> TemporalAssessmentResult:
    """Evaluate publication freshness relative to the claim's temporal nature."""
    base_ref_year = reference_year or datetime.now(timezone.utc).year
    parsed_years: dict[str, int | None] = {
        ev.evidence_id: parse_publication_year(ev.publication_date) for ev in evidence_items
    }
    available_years = [y for y in parsed_years.values() if y is not None]
    effective_ref_year = max([base_ref_year, *available_years]) if available_years else base_ref_year
    newest_year = max(available_years) if available_years else None
    oldest_year = min(available_years) if available_years else None

    item_tags: dict[str, ItemTemporalRelevance] = {}
    outdated_count = 0
    undated_count = 0

    if claim_profile.is_historical_fixed_event:
        for ev in evidence_items:
            yr = parsed_years[ev.evidence_id]
            if yr is None:
                item_tags[ev.evidence_id] = "undated"
                undated_count += 1
            else:
                item_tags[ev.evidence_id] = "historical_appropriate"
        return TemporalAssessmentResult(
            is_time_sensitive=False,
            is_historical_fixed_event=True,
            temporal_status="historical_event_claim",
            reference_year=effective_ref_year,
            newest_evidence_year=newest_year,
            oldest_evidence_year=oldest_year,
            outdated_evidence_count=0,
            undated_evidence_count=undated_count,
            summary=claim_profile.explanation,
            item_tags=item_tags,
        )

    if claim_profile.is_time_sensitive:
        stale_cutoff_year = (
            max(claim_profile.claim_year, effective_ref_year - 1)
            if claim_profile.claim_year
            else (effective_ref_year - 1)
        )
        current_count = 0
        for ev in evidence_items:
            yr = parsed_years[ev.evidence_id]
            if yr is None:
                # Check if excerpt itself anchors an old past snapshot for a current claim (e.g., "In 2019, ... served as")
                in_yr = _IN_YEAR_RE.search(ev.excerpt or "")
                if in_yr and int(in_yr.group("year")) < stale_cutoff_year:
                    item_tags[ev.evidence_id] = "potentially_outdated"
                    outdated_count += 1
                else:
                    item_tags[ev.evidence_id] = "undated"
                    undated_count += 1
            elif yr < stale_cutoff_year:
                item_tags[ev.evidence_id] = "potentially_outdated"
                outdated_count += 1
            else:
                item_tags[ev.evidence_id] = "current"
                current_count += 1

        if current_count > 0 and outdated_count > 0:
            t_status: TemporalStatus = "mixed_temporal_evidence"
            summary = (
                f"Time-sensitive claim: retrieved {current_count} recent source(s) (from {stale_cutoff_year}–{effective_ref_year}) "
                f"alongside {outdated_count} older source(s); prioritize recent records for current status."
            )
        elif current_count > 0:
            t_status = "current_evidence_available"
            summary = (
                f"Time-sensitive claim supported/evaluated with {current_count} recent source(s) "
                f"(newest year: {newest_year})."
            )
        elif outdated_count > 0:
            t_status = "potentially_outdated_evidence"
            summary = (
                f"Time-sensitive claim: all dated sources ({outdated_count}) precede {stale_cutoff_year} "
                f"(oldest: {oldest_year}, newest: {newest_year}); current status cannot be confirmed from older records alone."
            )
        else:
            t_status = "undated_current_claim"
            summary = (
                "Time-sensitive claim: retrieved sources lack publication dates, so currency cannot be verified."
            )

        return TemporalAssessmentResult(
            is_time_sensitive=True,
            is_historical_fixed_event=False,
            temporal_status=t_status,
            reference_year=effective_ref_year,
            newest_evidence_year=newest_year,
            oldest_evidence_year=oldest_year,
            outdated_evidence_count=outdated_count,
            undated_evidence_count=undated_count,
            summary=summary,
            item_tags=item_tags,
        )

    for ev in evidence_items:
        yr = parsed_years[ev.evidence_id]
        if yr is None:
            item_tags[ev.evidence_id] = "undated"
            undated_count += 1
        else:
            item_tags[ev.evidence_id] = "current"

    return TemporalAssessmentResult(
        is_time_sensitive=False,
        is_historical_fixed_event=False,
        temporal_status="general_timeless_or_unspecified",
        reference_year=effective_ref_year,
        newest_evidence_year=newest_year,
        oldest_evidence_year=oldest_year,
        outdated_evidence_count=0,
        undated_evidence_count=undated_count,
        summary=claim_profile.explanation,
        item_tags=item_tags,
    )
