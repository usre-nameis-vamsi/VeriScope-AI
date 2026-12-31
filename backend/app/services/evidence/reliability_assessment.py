"""Phase 8.3 holistic evidence strength, conflict explanation, and compound-component helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Sequence

EvidenceStrengthLevel = Literal["strong", "moderate", "weak", "insufficient"]

# Qualifying contexts that alter scope when omitted from an unqualified broad claim
_MISSING_SCOPE_QUALIFIERS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "animal_or_lab_only",
        ("in mice", "in rats", "in animal models", "in animals", "in vitro", "in petri dishes", "preclinical"),
        "source limits the finding to preclinical, animal, or laboratory models not stated in the claim",
    ),
    (
        "historical_or_superseded",
        ("before it was repealed", "prior to the repeal", "later reversed", "subsequently overturned", "no longer in effect", "previously before"),
        "source describes a superseded or reversed condition omitted from the claim",
    ),
    (
        "conditional_restriction",
        ("only under", "only if", "provided that", "excluding", "with the exception of", "rarely in"),
        "source imposes a narrow qualifying condition omitted from the claim",
    ),
    (
        "replica_or_copy",
        ("replica", "replicas", "reproduction", "reproductions", "miniature", "scale model", "imitating"),
        "source describes a replica, copy, or imitation rather than the primary landmark itself",
    ),
)

_HUMAN_OR_CLINICAL_TERMS = ("human", "humans", "patients", "people", "clinical")
_ARCHIVAL_DOCUMENT_TERMS = (
    "constitution",
    "declaration",
    "treaty",
    "charter",
    "manuscript",
    "statute",
    "amendment",
    "archives",
    "archival",
    "national archives",
    "library of congress",
)
_DOCUMENT_COPY_EXCLUSION_RE = re.compile(
    r"\b(?:original|certified|archival|engrossed|signed|printed|official|historical|authenticated)\s+cop(?:y|ies)\b",
    re.IGNORECASE,
)
_COPY_OF_RE = re.compile(r"\bcop(?:y|ies)\s+of\b", re.IGNORECASE)
_COUNTERFEIT_REPLICA_CUES = ("fake", "forged", "counterfeit", "modern replica", "scale model", "miniature")


@dataclass(frozen=True)
class DisagreementSummaryData:
    """Structured explanation of conflicting or temporally diverging evidence."""

    has_conflict: bool
    conflict_type: Literal["stance_conflict", "component_conflict", "temporal_conflict"]
    supporting_independent_publishers: int
    contradicting_independent_publishers: int
    primary_supporting_count: int
    primary_contradicting_count: int
    summary: str
    disagreement_points: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceStrengthResult:
    """Holistic strength rating combining relevance, provenance, directness, independence, temporality, and consistency."""

    level: EvidenceStrengthLevel
    rationale: str


def detect_missing_context_restriction(claim_text: str, excerpt_text: str) -> str | None:
    """
    Detect when a source excerpt restricts a finding with an essential scope/condition
    omitted from the submitted claim (e.g. animal-only study vs human claim).
    Returns a human-readable explanation if material missing context is found.
    """
    claim_lower = claim_text.lower()
    excerpt_lower = excerpt_text.lower()

    is_archival_doc_context = any(
        term in claim_lower or term in excerpt_lower for term in _ARCHIVAL_DOCUMENT_TERMS
    )
    has_counterfeit_cue = any(cue in excerpt_lower for cue in _COUNTERFEIT_REPLICA_CUES)

    for key, cues, description in _MISSING_SCOPE_QUALIFIERS:
        if key == "replica_or_copy":
            # Physical landmark copy/replica guard ("copy of the Eiffel Tower")
            if _COPY_OF_RE.search(excerpt_lower) and not _COPY_OF_RE.search(claim_lower):
                if (not is_archival_doc_context and not _DOCUMENT_COPY_EXCLUSION_RE.search(excerpt_lower)) or has_counterfeit_cue:
                    return description
        for cue in cues:
            if re.search(rf"\b{re.escape(cue)}\b", excerpt_lower) and cue not in claim_lower:
                if key == "replica_or_copy" and is_archival_doc_context and not has_counterfeit_cue:
                    if cue in ("reproduction", "reproductions"):
                        continue
                if key == "animal_or_lab_only":
                    if any(term in claim_lower for term in _HUMAN_OR_CLINICAL_TERMS) or (
                        "not tested in humans" in excerpt_lower or "not yet shown in humans" in excerpt_lower
                    ):
                        return description
                    # Even without explicit 'human', a broad cure/prevention claim omits animal-only restriction
                    if re.search(r"\b(?:cures?|prevents?|eliminates?|proven\s+to)\b", claim_lower):
                        return description
                else:
                    return description
    return None


@dataclass(frozen=True)
class _EvalSnapshot:
    classification: str
    directness: str
    source_tier: str
    official_status: str
    normalized_domain: str
    publisher: str
    is_syndicated_duplicate: bool
    temporal_relevance: str | None
    classification_reason: str


def compute_disagreement_summary(
    *,
    verdict: str,
    items: Sequence[_EvalSnapshot],
    component_verdicts: Sequence[str] = (),
    temporal_status: str = "general_timeless_or_unspecified",
) -> DisagreementSummaryData | None:
    """Summarize source disagreements accurately without naive majority vote-counting."""
    sup = [i for i in items if i.classification == "SUPPORTING"]
    con = [i for i in items if i.classification == "CONTRADICTING"]
    sup_indep = {
        i.normalized_domain
        for i in sup
        if not i.is_syndicated_duplicate and i.normalized_domain
    }
    con_indep = {
        i.normalized_domain
        for i in con
        if not i.is_syndicated_duplicate and i.normalized_domain
    }
    prim_sup = sum(1 for i in sup if i.source_tier == "primary" and not i.is_syndicated_duplicate)
    prim_con = sum(1 for i in con if i.source_tier == "primary" and not i.is_syndicated_duplicate)

    has_direct_stance_conflict = bool(sup and con)
    has_component_conflict = ("SUPPORTED" in component_verdicts and "CONTRADICTED" in component_verdicts)
    has_temporal_conflict = temporal_status == "mixed_temporal_evidence" and (len(sup) > 0 or len(con) > 0)

    if not (has_direct_stance_conflict or has_component_conflict or (has_temporal_conflict and verdict == "MIXED_EVIDENCE")):
        return None

    points: list[str] = []
    if has_direct_stance_conflict:
        points.append(
            f"Supporting side cites {len(sup)} item(s) across {len(sup_indep) or len(sup)} unique publisher(s) "
            f"({prim_sup} primary); contradicting side cites {len(con)} item(s) across {len(con_indep) or len(con)} unique publisher(s) "
            f"({prim_con} primary)."
        )
        if prim_con > prim_sup:
            points.append(
                "Primary-source authority leans toward the contradicting side; raw secondary/syndicated article counts do not override primary records."
            )
        elif prim_sup > prim_con:
            points.append(
                "Primary-source authority leans toward the supporting side; contradicting sources should still be inspected directly."
            )
        elif len(sup) != len(sup_indep) or len(con) != len(con_indep):
            points.append(
                "Syndicated or same-publisher copies were excluded from independent publisher totals so repeated reporting is not treated as independent consensus."
            )

    if has_component_conflict:
        sup_c = sum(1 for v in component_verdicts if v == "SUPPORTED")
        con_c = sum(1 for v in component_verdicts if v == "CONTRADICTED")
        unv_c = sum(1 for v in component_verdicts if v == "INSUFFICIENT_EVIDENCE")
        points.append(
            f"Compound claim is partially true: {sup_c} component(s) supported, {con_c} contradicted"
            + (f", and {unv_c} unverified." if unv_c else ".")
        )

    if temporal_status == "mixed_temporal_evidence":
        points.append(
            "Evidence spans older and newer publication dates on a time-sensitive claim; stale historical snapshots may explain divergence."
        )

    if has_component_conflict and not has_direct_stance_conflict:
        c_type: Literal["stance_conflict", "component_conflict", "temporal_conflict"] = "component_conflict"
    elif has_temporal_conflict and not has_direct_stance_conflict:
        c_type = "temporal_conflict"
    else:
        c_type = "stance_conflict"

    summary = " ".join(points) if points else "Sources provide conflicting findings on this claim."
    return DisagreementSummaryData(
        has_conflict=True,
        conflict_type=c_type,
        supporting_independent_publishers=len(sup_indep) if sup_indep else (1 if sup else 0),
        contradicting_independent_publishers=len(con_indep) if con_indep else (1 if con else 0),
        primary_supporting_count=prim_sup,
        primary_contradicting_count=prim_con,
        summary=summary,
        disagreement_points=tuple(points),
    )


def compute_evidence_strength(
    *,
    verdict: str,
    items: Sequence[_EvalSnapshot],
    temporal_status: str = "general_timeless_or_unspecified",
    has_component_conflict: bool = False,
) -> EvidenceStrengthResult:
    """
    Compute holistic evidence strength across relevance, provenance, directness,
    independence, temporal validity, and consistency (never relying on publisher count alone).
    """
    if verdict == "INSUFFICIENT_EVIDENCE":
        if temporal_status == "potentially_outdated_evidence":
            return EvidenceStrengthResult(
                level="insufficient",
                rationale=(
                    "Insufficient current evidence: only outdated sources were retrieved for a time-sensitive claim."
                ),
            )
        return EvidenceStrengthResult(
            level="insufficient",
            rationale=(
                "Insufficient direct evidence: retrieved sources are indirect, off-topic, or leave key claim components unverified."
            ),
        )

    aligned_side = (
        [i for i in items if i.classification == "CONTRADICTING"]
        if verdict == "CONTRADICTED"
        else [i for i in items if i.classification == "SUPPORTING"]
        if verdict == "SUPPORTED"
        else [i for i in items if i.classification in ("SUPPORTING", "CONTRADICTING")]
    )
    indep_direct = [
        i
        for i in aligned_side
        if i.directness == "direct" and not i.is_syndicated_duplicate
    ]
    indep_publishers = {i.normalized_domain for i in indep_direct if i.normalized_domain}
    relevant_primary = [
        i
        for i in indep_direct
        if i.source_tier == "primary"
        and i.official_status in ("official_primary_record", "original_research_or_dataset")
    ]
    all_outdated = bool(indep_direct) and all(
        i.temporal_relevance == "potentially_outdated" for i in indep_direct
    )

    if verdict == "MIXED_EVIDENCE" or has_component_conflict:
        if relevant_primary and len(indep_publishers) >= 2:
            return EvidenceStrengthResult(
                level="moderate",
                rationale=(
                    f"Mixed evidence across {len(indep_publishers)} independent publisher(s) including primary source(s); "
                    "conflict prevents a strong consensus rating."
                ),
            )
        return EvidenceStrengthResult(
            level="weak",
            rationale=(
                "Weak / contested evidence: retrieved sources or sub-components actively conflict."
            ),
        )

    if not indep_direct:
        return EvidenceStrengthResult(
            level="weak",
            rationale="Only syndicated/duplicate or indirect items support the verdict without independent direct verification.",
        )

    if all_outdated or temporal_status in ("potentially_outdated_evidence", "undated_current_claim"):
        return EvidenceStrengthResult(
            level="weak",
            rationale=(
                "Weak temporal validity: supporting/refuting sources are undated or predate current reference frame."
            ),
        )

    if len(relevant_primary) >= 1 and len(indep_publishers) >= 2:
        return EvidenceStrengthResult(
            level="strong",
            rationale=(
                f"Strong evidence: {len(relevant_primary)} relevant primary record(s) corroborated across "
                f"{len(indep_publishers)} independent publisher(s) with consistent stance and valid temporality."
            ),
        )

    if len(relevant_primary) >= 1 or len(indep_publishers) >= 2:
        basis = (
            "1 relevant primary record/dataset"
            if relevant_primary
            else f"{len(indep_publishers)} independent secondary publisher(s) without primary confirmation"
        )
        return EvidenceStrengthResult(
            level="moderate",
            rationale=f"Moderate evidence: direct consistent alignment from {basis}.",
        )

    return EvidenceStrengthResult(
        level="weak",
        rationale=(
            "Weak evidence: relies on a single secondary publisher without primary-source corroboration."
        ),
    )


def build_independence_summary(
    *,
    total_count: int,
    unique_publisher_count: int,
    syndicated_count: int,
    shared_origins: Sequence[str],
) -> str:
    """Create a concise human-readable independence note."""
    if total_count == 0:
        return "No external sources retrieved."
    indep_count = max(0, total_count - syndicated_count)
    parts = [
        f"{total_count} retrieved item(s) across {unique_publisher_count} unique domain(s) ({indep_count} non-syndicated)"
    ]
    if syndicated_count > 0:
        origin_str = ", ".join(dict.fromkeys(o for o in shared_origins if o))
        parts.append(
            f"{syndicated_count} flagged as syndicated/shared-origin"
            + (f" ({origin_str})" if origin_str else "")
        )
    return "; ".join(parts) + "."
