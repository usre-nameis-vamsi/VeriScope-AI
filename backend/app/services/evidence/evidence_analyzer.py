"""Evidence comparison engine classifying sources against claims with explicit traceability."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .claim_extractor import ExtractedClaimDraft, split_compound_claim_components
from .evidence_normalizer import NormalizedEvidence
from .reliability_assessment import (
    DisagreementSummaryData,
    EvidenceStrengthResult,
    _EvalSnapshot,
    build_independence_summary,
    compute_disagreement_summary,
    compute_evidence_strength,
    detect_missing_context_restriction,
)
from .temporal_relevance import (
    ItemTemporalRelevance,
    TemporalAssessmentResult,
    analyze_claim_temporality,
    assess_evidence_temporality,
)

EvidenceClass = Literal[
    "SUPPORTING",
    "CONTRADICTING",
    "NEUTRAL",
    "INSUFFICIENT_INFORMATION",
]
DirectnessLabel = Literal["direct", "indirect"]
AssessmentVerdict = Literal[
    "SUPPORTED",
    "CONTRADICTED",
    "MIXED_EVIDENCE",
    "INSUFFICIENT_EVIDENCE",
]

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "that",
        "this",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "have",
        "has",
        "had",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "it",
        "its",
        "they",
        "their",
        "than",
        "more",
        "less",
        "about",
        "into",
        "through",
        "via",
    }
)

_EXPLICIT_AGREEMENT_PHRASES = (
    "the statement is true",
    "this statement is true",
    "this claim is true",
    "claim is accurate",
    "statement is accurate",
    "fact check: true",
    "rated true",
    "confirmed that",
    "officially characterized",
    "officially declared",
    "this is true",
    "this is correct",
    "this is accurate",
    "that is true",
    "that is correct",
)

_EXPLICIT_DISAGREEMENT_PHRASES = (
    "the statement is false",
    "this statement is false",
    "this claim is false",
    "claim is false",
    "claims are false",
    "statement is false",
    "fact check: false",
    "verdict: false",
    "rated false",
    "short answer: false",
    "short answer: no",
    "false assertion",
    "contradicting false claims",
    "this is false",
    "that is false",
    "it is false",
    "both are false",
    "both claims are false",
    "these claims are false",
    "those claims are false",
    "such claims are false",
    "all are false",
    "neither is true",
    "none of these are true",
    "this is a myth",
    "that is a myth",
    "it is a myth",
    "is a myth",
    "is a popular myth",
    "is a common myth",
    "is an urban myth",
    "this is untrue",
    "that is untrue",
    "this is incorrect",
    "that is incorrect",
    "this is wrong",
    "that is wrong",
    "not true",
    "not accurate",
    "not correct",
    "debunked",
    "is a hoax",
    "contrary to fact",
    "legally frivolous",
    "frivolous argument",
    "frivolous tax argument",
    "has no legal basis",
    "no legal basis",
    "no legal effect",
    "uniformly rejected",
    "consistently rejected",
    "courts have rejected",
    "courts have uniformly rejected",
    "remains constitutional",
    "remains in effect",
    "remains subject to federal income tax",
)

_REFUTATION_CUES = (
    "false claim",
    "misleading",
    "refutes",
    "refute",
    "contradicts",
    "contradict",
    "conflicts with",
    "conflict with",
    "inconsistent with",
    "incompatible with",
    "disproves",
    "disprove",
    "debunks",
    "debunk",
    "falsifies",
    "falsify",
    "rules out",
    "ruled out",
    "rejects",
    "rejected by courts",
    "legally frivolous",
    "frivolous argument",
    "frivolous tax argument",
    "without merit",
    "deemed frivolous",
    "impossible to",
    "not possible to",
    "disputed",
    "inaccurate",
    "untrue",
    "incorrect",
    "contrary to",
    "no evidence that",
    "did not occur",
    "never happened",
    "common myth",
    "popular myth",
    "urban myth",
)

_CORROBORATION_PHRASES = (
    "confirmed",
    "official data shows",
    "official quarterly",
    "verified",
    "corroborated",
    "published data",
    "documents show",
    "data reported",
    "enacted",
    "official release",
    "officially",
    "successfully",
    "achieved",
    "demonstrated",
    "became the",
    "marked",
)

_HYPOTHETICAL_PREFIXES = (
    "if ",
    "suppose ",
    "hypothetically",
    "what if ",
    "assuming that ",
    "imagine if ",
    "would happen if ",
    "critics asked",
    "asked whether",
)

_ATTRIBUTION_PREFIXES = (
    "allegedly",
    "rumors claim",
    "rumours claim",
    "a viral post claims",
    "social media posts claim",
    "some people claim",
    "some people believe",
    "some people say",
    "many people believe",
    "many believe",
    "some believe",
    "widely believed",
    "popularly believed",
    "it is claimed",
    "it is often claimed",
    "critics claim",
    "contention:",
    "argument:",
    "taxpayer contention:",
    "taxpayer position:",
    "tax protesters",
    "taxpayers contend",
    "taxpayers argue",
    "petitioners argue",
    "petitioners contend",
    "plaintiffs argue",
    "plaintiffs contend",
    "proponents contend",
    "defendants argue",
    "some contend",
    "erroneously contend",
    "erroneously claim",
    "rumor has it",
    "according to popular belief",
    "according to legend",
    "popular myth claims",
    "legend says",
    "headline:",
    "claim:",
    "myth:",
    "rumor:",
    "rumour:",
    "the claim that ",
    "the statement that ",
    "the belief that ",
    "the myth that ",
    "the rumor that ",
    "the rumour that ",
)

_QUOTED_OR_HYPOTHETICAL_PREFIXES = _HYPOTHETICAL_PREFIXES + _ATTRIBUTION_PREFIXES

_SECTION_LABEL_RE = re.compile(
    r"^(?:at\s+a\s+glance|executive\s+summary|summary|bottom\s+line|"
    r"key\s+takeaways?|short\s+answer|fact\s+check)\s*:\s*",
    re.IGNORECASE,
)

_MID_CLAUSE_ATTRIBUTION_RE = re.compile(
    r"(?:\bunder\s+review\b.*\b(?:says|claims?|states?|alleges?)\b|"
    r"\b(?:one|this|that|the\s+strongest|a\s+viral\s+post|viral\s+posts?|social\s+media\s+posts?|"
    r"popular\s+(?:belief|myth|lore)|folklore|legend|rumor|rumour|the\s+claim|this\s+claim|that\s+claim)\b"
    r"[^.!?]{0,65}\b(?:says|say|claims|claim|alleges|allege|repeat|repeats|spread|spreads|suggests|holds|maintains|states)\s+(?:that\s+)?|"
    r"\b(?:popular|common|widely\s+held|historical|ancient|old|outdated|geocentric)\s+"
    r"(?:belief|notion|myth|legend|lore|model)\s+(?:that|of)\b|"
    r"\b(?:ancients|writers|historians|folklore|legends?)\s+"
    r"(?:repeated|believed|claimed|wrote|said|developed|proposed)\s+[^.!?]{0,40}\b|"
    r"^(?:headline|claim|myth|rumor|rumour)\s*:\s*|"
    r"\b(?:tax\s+protesters?|taxpayers?|petitioners?|plaintiffs?|defendants?|proponents?|challengers?)\s+"
    r"(?:often\s+|frequently\s+|erroneously\s+)?(?:argue|contend|assert|allege|claim|maintain)s?\s+(?:that\s+)?|"
    r"\b(?:frivolous\s+(?:tax\s+)?arguments?)\s+(?:contend|claim|assert|argue|hold)s?\s+(?:that\s+)?)",
    re.IGNORECASE,
)

_HISTORICAL_BELIEF_RE = re.compile(
    r"(?:\b(?:ancient|early|medieval|classical|pre-scientific|older|past|former|ptolemaic|geocentric|aristotelian)\s+"
    r"(?:observers|astronomers|scholars|scientists|philosophers|thinkers|writers|people|models?|theories?|views?|accounts?)\b"
    r"[^.!?]{0,35}\b(?:believed|thought|assumed|supposed|claimed|accepted|held|proposed|taught|argued|posited|imagined|stated|described)\b|"
    r"\b(?:once|formerly|previously|historically|originally|traditionally|centuries\s+ago|long\s+ago)\s+"
    r"(?:believed|thought|assumed|supposed|accepted|taught|argued|maintained|held|claimed|considered|viewed)\b|"
    r"\b(?:was|were)\s+(?:once|formerly|previously|historically|widely|commonly|popularly)\s+"
    r"(?:believed|thought|assumed|supposed|accepted|taught|held|considered|viewed)\b|"
    r"\b(?:under|in|according\s+to)\s+(?:the\s+)?(?:geocentric|ptolemaic|earth-centered|flat-earth|outdated|discredited|superseded|earlier|old)\s+"
    r"(?:model|theory|view|hypothesis|concept|belief)\b)",
    re.IGNORECASE,
)

_MODEL_REJECTION_RE = re.compile(
    r"\b(?:did\s+not\s+account\s+for|failed\s+to\s+(?:explain|account\s+for)|"
    r"was\s+(?:overturned|disproved|disproven|refuted|abandoned|replaced|superseded|rejected|discredited)|"
    r"were\s+(?:overturned|disproved|disproven|refuted|abandoned|replaced|superseded|rejected|discredited)|"
    r"gave\s+way\s+to|no\s+longer\s+(?:accepted|held|supported))\b",
    re.IGNORECASE,
)

_CONTRAST_DISCOURSE_RE = re.compile(
    r"^(?:but|however|yet|actually|in\s+fact|in\s+reality|on\s+the\s+contrary|"
    r"contrary\s+to\b|nonetheless|nevertheless|instead|though|although|while|whereas|meanwhile)\b[\s,:]*",
    re.IGNORECASE,
)

_BALANCING_CONTRAST_RE = re.compile(
    r"^(?:while|whereas|meanwhile|on\s+the\s+other\s+hand)\b",
    re.IGNORECASE,
)

_ANAPHORIC_VERDICT_RE = re.compile(
    r"^(?:both|neither|none|all\s+of\s+these|these|those|this|that|it|"
    r"the\s+claim|the\s+claims|the\s+statement|the\s+statements|the\s+assertion|"
    r"the\s+rumor|the\s+rumour|such\s+claims?|that\s+claim|verdict|short\s+answer)\b"
    r".*\b(?:is|are|was|were|has\s+been|have\s+been|conflict|conflicts|"
    r"contradict|contradicts|false|true|myth)\b",
    re.IGNORECASE,
)

_DEICTIC_CLAIM_VERDICT_RE = re.compile(
    r"\b(?:this|that|the)\s+(?:popular\s+|viral\s+|widely\s+held\s+|common\s+|famous\s+)?"
    r"(?:claim|statement|assertion|belief|myth|rumor|rumour|idea|notion)\s+"
    r"(?:is|are|was|were|has\s+been)\s+(?P<verdict>false|untrue|incorrect|wrong|"
    r"inaccurate|a\s+myth|debunked|true|correct|accurate|confirmed)\b",
    re.IGNORECASE,
)

_WRAPPER_VERDICT_RE = re.compile(
    r"^(?:the\s+)?(?:claims?|statements?|assertions?|beliefs?|ideas?|rumors?|rumours?|myths?|notions?)\s+that\s+.+?\b"
    r"(?:is|are|was|were|has\s+been|have\s+been)\s+(?P<neg>not\s+)?"
    r"(?P<verdict>correct|true|accurate|verified|confirmed|valid|false|untrue|"
    r"inaccurate|wrong|incorrect|a\s+myth|a\s+hoax|myths?|debunked|misleading|baseless)\b",
    re.IGNORECASE,
)

_SAFE_NEGATIVE_REF_GUARD = (
    "not misleading",
    "not false",
    "not untrue",
    "not incorrect",
    "not wrong",
    "not a myth",
    "not a hoax",
    "falsehoods",
    "debunking myths",
)

_BENIGN_NEGATION_IDIOMS = (
    "not only",
    "not just",
    "not merely",
    "no longer",
    "not yet",
    "whether or not",
    "no doubt",
    "no problem",
    "not uncommon",
    "no less than",
    "not surprisingly",
    "nothing less than",
)

_PREDICATE_NEGATION_RE = re.compile(
    r"\b(?:did not|didn't|does not|doesn't|do not|don't|was not|wasn't|were not|weren't|"
    r"is not|isn't|are not|aren't|has not|hasn't|have not|haven't|had not|hadn't|"
    r"cannot|can't|could not|couldn't|never|refused to|failed to)\s+(?:[a-z]+ly\s+)?[a-z]{2,}",
    re.IGNORECASE,
)

_IMPOSSIBILITY_TO_RE = re.compile(
    r"(?<!\bnot\s)\btoo\s+(?:[a-z0-9\-]+\s+){1,6}to\s+(?:be\s+)?[a-z]{2,}\b",
    re.IGNORECASE,
)

_UPWARD_VERBS = frozenset({"increased", "rose", "grew", "raised", "expanded", "higher", "above"})
_DOWNWARD_VERBS = frozenset({"decreased", "fell", "dropped", "declined", "cut", "lower", "below", "shrank"})

_MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sept": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_YEAR_TOKEN_PAT = r"(?:14|15|16|17|18|19|20)\d{2}"
_MONTH_PATTERN = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_MDY_DATE_RE = re.compile(
    rf"\b(?P<month>{_MONTH_PATTERN})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>{_YEAR_TOKEN_PAT})\b",
    re.IGNORECASE,
)
_DMY_DATE_RE = re.compile(
    rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<month>{_MONTH_PATTERN})\.?,?\s+(?P<year>{_YEAR_TOKEN_PAT})\b",
    re.IGNORECASE,
)
_MY_DATE_RE = re.compile(
    rf"\b(?P<month>{_MONTH_PATTERN})\.?,?\s+(?P<year>{_YEAR_TOKEN_PAT})\b",
    re.IGNORECASE,
)
_MD_NO_YEAR_RE = re.compile(
    rf"\b(?:{_MONTH_PATTERN})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_CITATION_BRACKET_RE = re.compile(r"\[(?:\\?\[)?\d+(?:\\?\])?\]")
_ISO_DATE_RE = re.compile(rf"\b(?P<year>{_YEAR_TOKEN_PAT})-(?P<month>0?[1-9]|1[0-2])-(?P<day>0?[1-9]|[12]\d|3[01])\b")
_YEAR_RE = re.compile(rf"(?<!\$)(?<![\d.,])\b(?P<year>{_YEAR_TOKEN_PAT})\b(?!\s*(?:dollars?|usd|euros?|gbp|million|billion|trillion|%|percent|employees|workers|people|residents|citizens|members|states|countries|km|miles|meters|feet|hours|days|years|months)\b)", re.IGNORECASE)
_PAREN_OR_META_YEAR_RE = re.compile(
    rf"(?:\(\s*{_YEAR_TOKEN_PAT}\s*\)|(?:©|copyright|updated|published|posted|retrieved|edition|review|news:?)\s*[:\-]?\s*{_YEAR_TOKEN_PAT})",
    re.IGNORECASE,
)

# Distinct event labels (prevents comparing a launch date against a landing date, writing vs ratification, etc.)
_EVENT_ROLE_GROUPS: dict[str, tuple[str, ...]] = {
    "creation_drafting": (
        "written",
        "wrote",
        "drafted",
        "drafting",
        "authored",
        "composed",
        "framed",
        "created",
    ),
    "signing_execution": (
        "signed",
        "signing",
        "executed",
    ),
    "ratification_enactment": (
        "ratified",
        "ratifying",
        "ratification",
        "adopted",
        "adoption",
        "enacted",
        "enactment",
        "passed",
        "chartered",
    ),
    "effective_operation": (
        "in operation",
        "went into operation",
        "came into force",
        "entered into force",
        "took effect",
        "effective since",
        "began operating",
    ),
    "founding": (
        "founded",
        "established",
    ),
    "incorporation": (
        "incorporated",
        "incorporation",
    ),
    "announcement": (
        "announced",
        "unveiled",
        "introduced",
    ),
    "release_launch": (
        "released",
        "shipped",
        "went on sale",
    ),
    "launch": ("launch date", "launched", "lift-off", "liftoff"),
    "landing": ("moon landing", "lunar landing", "soft landing", "soft-landed", "landed", "touchdown"),
    "public_health_emergency": (
        "public health emergency of international concern",
        "public health emergency",
        "pheic",
    ),
    "pandemic_declaration": (
        "characterized covid-19 as a pandemic",
        "characterized as a pandemic",
        "as a pandemic",
        "declared covid-19 a pandemic",
        "declared a pandemic",
        "pandemic on",
    ),
    "publication": ("published", "updated", "posted", "retrieved", "accessed", "edition"),
}

_HYPHENATED_OR_CODE_ID_RE = re.compile(r"\b[a-z]+(?:-\d+|\d+)\b", re.IGNORECASE)
_ORDINAL_TOKEN_RE = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedDate:
    """Normalized calendar reference extracted from claim or evidence text."""

    year: int
    month: int | None = None
    day: int | None = None
    event_roles: frozenset[str] = frozenset()

    def format_short(self) -> str:
        if self.month is not None and self.day is not None:
            return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"
        if self.month is not None:
            return f"{self.year:04d}-{self.month:02d}"
        return f"{self.year:04d}"

    def matches(self, other: "ParsedDate") -> bool:
        if self.year != other.year:
            return False
        if self.month is not None and other.month is not None and self.month != other.month:
            return False
        if self.day is not None and other.day is not None and self.day != other.day:
            return False
        return True


@dataclass(frozen=True)
class ClassifiedEvidence:
    """Evidence item annotated with comparison class, directness, and explanation."""

    evidence: NormalizedEvidence
    classification: EvidenceClass
    directness: DirectnessLabel
    classification_reason: str
    temporal_relevance: ItemTemporalRelevance | None = None


@dataclass(frozen=True)
class ComponentAssessmentResult:
    """Evaluation of one factual component extracted from a compound claim."""

    component_index: int
    component_text: str
    verdict: AssessmentVerdict
    explanation: str
    supporting_sources: list[str]
    contradicting_sources: list[str]


@dataclass(frozen=True)
class ClaimAssessmentResult:
    """Per-claim evidence comparison summary with separated evidence and provenance metrics."""

    claim: ExtractedClaimDraft
    verdict: AssessmentVerdict
    explanation: str
    evidence_coverage: str
    supporting_evidence: list[ClassifiedEvidence]
    contradicting_evidence: list[ClassifiedEvidence]
    neutral_evidence: list[ClassifiedEvidence]
    insufficient_evidence: list[ClassifiedEvidence]
    primary_sources: list[ClassifiedEvidence]
    secondary_sources: list[ClassifiedEvidence]
    total_source_count: int
    unique_publisher_count: int
    primary_source_count: int
    secondary_source_count: int
    syndicated_duplicate_count: int
    limitations: list[str]
    citations: list[dict[str, str | None]]
    relevant_primary_source_count: int = 0
    primary_source_status: str = "no_primary_found"
    primary_source_coverage_note: str = ""
    evidence_strength: Literal["strong", "moderate", "weak", "insufficient"] = "insufficient"
    evidence_strength_rationale: str = ""
    disagreement_summary: DisagreementSummaryData | None = None
    temporal_assessment: TemporalAssessmentResult | None = None
    component_assessments: list[ComponentAssessmentResult] = None  # type: ignore[assignment]
    independence_summary: str = ""
    supporting_unique_publisher_count: int = 0
    contradicting_unique_publisher_count: int = 0

    def __post_init__(self) -> None:
        if self.component_assessments is None:
            object.__setattr__(self, "component_assessments", [])


def _quote_snippet(text: str, max_len: int = 150) -> str:
    cleaned = " ".join(text.split()).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _normalize_scraped_text(text: str) -> str:
    """Separate glued years/labels from scraped markdown tables/headings before parsing."""
    if not text:
        return ""
    # Separate year glued directly to following word (e.g., "July 14, 2023Moon landing:")
    normalized = re.sub(r"\b((?:19|20)\d{2})(?=[A-Za-z])", r"\1; ", text)
    # Separate lowercase alt-text glued to sentence starters (e.g., "low tideThe earth revolves")
    normalized = re.sub(r"([a-z])((?:The|An|A)\s+[a-z])", r"\1; \2", normalized)
    # Separate lowercase/digit token glued to CamelCase field labels (e.g., "LVM3Lander:")
    normalized = re.sub(r"([a-z0-9])([A-Z][a-z]+\s*:)", r"\1; \2", normalized)
    return normalized


def _infer_event_roles(clause_lower: str) -> frozenset[str]:
    return frozenset(
        role
        for role, cues in _EVENT_ROLE_GROUPS.items()
        if any(cue in clause_lower for cue in cues)
    )


_TITLE_CASE_MINOR_WORDS = frozenset(
    {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "via", "with"}
)


def _split_flattened_heading(heading_chunk: str) -> tuple[str, str | None]:
    """
    When HTML/markdown whitespace normalization collapses a '# Heading\\nBody sentence.'
    into one line, split right before the prose sentence where non-title lowercase words
    or milestone verbs begin.
    """
    body = heading_chunk.lstrip("#").strip()
    m_milestone = re.search(
        r"\b(?:Written|Drafted|Authored|Composed|Framed|Signed|Ratified|Adopted|Enacted|Founded|Established|Incorporated|Published|Released|Launched|Announced)\s+(?:in|on|between|since)\b",
        body,
    )
    if m_milestone and m_milestone.start() >= 4:
        return body[: m_milestone.start()].strip(), body[m_milestone.start() :].strip()
    words = body.split()
    if len(words) < 5:
        return body, None
    for idx in range(2, len(words) - 1):
        w_cur = words[idx].strip(".,;:!?\"'()")
        w_next = words[idx + 1].strip(".,;:!?\"'()")
        if (
            w_cur
            and w_cur.islower()
            and w_cur.isalpha()
            and len(w_cur) >= 2
            and w_cur not in _TITLE_CASE_MINOR_WORDS
        ) and (
            w_next
            and w_next.islower()
            and w_next.isalpha()
        ):
            # Walk back to the capitalized sentence starter immediately before the lowercase verb/noun run
            sent_start = idx
            while sent_start > 1 and (
                words[sent_start - 1].lower().strip(".,;:!?\"'()") in _TITLE_CASE_MINOR_WORDS
                or words[sent_start - 1][:1].isupper()
            ):
                if words[sent_start - 1][:1].isupper() and (
                    sent_start - 2 < 1
                    or words[sent_start - 2][:1].isupper()
                    or words[sent_start - 2].lower() in _TITLE_CASE_MINOR_WORDS
                ):
                    sent_start -= 1
                    break
                sent_start -= 1
            if sent_start >= 2:
                return " ".join(words[:sent_start]), " ".join(words[sent_start:])
    return body, None


_CLAUSE_ABBREV_MAP = (
    ("U.S.", "US_ABBR"),
    ("U.K.", "UK_ABBR"),
    ("Art.", "ART_ABBR"),
    ("Sec.", "SEC_ABBR"),
    ("No.", "NO_ABBR"),
    ("Dr.", "DR_ABBR"),
    ("Pres.", "PRES_ABBR"),
    ("Sen.", "SEN_ABBR"),
    ("Rep.", "REP_ABBR"),
    ("Gov.", "GOV_ABBR"),
    ("v.", "VS_ABBR"),
)


def _split_evidence_clauses(text: str) -> tuple[list[str], list[str]]:
    """
    Split scraped excerpt into (heading_or_meta_clauses, declarative_clauses).

    Keeps pure markdown headings/author/metadata separate so title-only stubs never masquerade
    as factual assertions.
    """
    normalized = _normalize_scraped_text(text)
    protected = re.sub(r"(\d)\.(\d)", r"\1DECIMAL_DOT\2", normalized)
    for abbr, token in _CLAUSE_ABBREV_MAP:
        protected = protected.replace(abbr, token)
    protected = re.sub(r"(\.{2,})(?=[A-Za-z])", r"\1 ", protected)
    # Break on markdown heading transitions, bullets (including Unicode •/▪/◦/‣), quotes/breadcrumbs, newlines, semicolons, and sentence enders
    protected = re.sub(r"\s+(#{1,6}\s+)", r"\n\1", protected)
    protected = re.sub(r"(?:^|\s+)[*•▪◦‣]\s+", "\n", protected)
    protected = re.sub(r"\s*>\s*(?=[“\"])", "\n", protected)
    protected = re.sub(r"(?<=[”\"])\s+(?=(?:TL;DR\b|[A-Z][A-Za-z]))", "\n", protected)
    protected = re.sub(r"\bTL;DR\s*[·:\-–—]*\s*", "\n", protected, flags=re.IGNORECASE)
    # Split leading concessive subordinate clause ("Although X believed Y, Z is true.") cleanly
    protected = re.sub(
        r"(^|\n)\s*((?:Although|Even\s+though|Though|While)\s+[^,\n]{12,}),\s+(?=[A-Za-z])",
        r"\1\2\n",
        protected,
        flags=re.IGNORECASE,
    )
    # Split relative-clause structural definitions (", which shall consist of...") for antecedent binding
    protected = re.sub(
        r",\s+(?=which\s+(?:shall\s+|must\s+|will\s+|may\s+)?(?:consists?|comprises?|revolves?|orbits?|rotates?|is|are|was|were|has|have)\b)",
        "\n",
        protected,
        flags=re.IGNORECASE,
    )
    # Break on labeled key-value metadata fields (e.g. "Launch date: July 14, 2023")
    protected = re.sub(
        r"\s+(?=(?:launch date|moon landing|landing date|launch vehicle|lander|rover)\s*:)",
        "\n",
        protected,
        flags=re.IGNORECASE,
    )
    # Break on coordinated / participial physical predicates so each period stays bound to its own predicate
    protected = re.sub(
        r"(?:,\s*(?:and\s+)?|\s+and\s+)(?=(?:written|drafted|authored|composed|framed|signed|ratified|adopted|enacted|passed|founded|established|incorporated|announced|unveiled|released|launched|in\s+operation|took\s+effect|came\s+into\s+force|entered\s+into\s+force)\s+(?:in|on|since|after)\b)",
        "\n",
        protected,
        flags=re.IGNORECASE,
    )
    protected = re.sub(
        r",\s+(?=(?:making|completing)\s+(?:one|a|its)\s+(?:complete\s+|full\s+)?(?:rotation|orbit|revolution)\b)",
        "\n",
        protected,
        flags=re.IGNORECASE,
    )
    protected = re.sub(
        r"(?:,\s*|\s+)and(?:,\s+[A-Z]\))?\s+(?=(?:[A-Z][a-z]+\s+)?(?:revolving|revolves?|rotating|rotates?|orbiting|orbits?|circles?|spinning|completing)\b)",
        "\n",
        protected,
        flags=re.IGNORECASE,
    )
    raw_chunks = re.split(
        r"(?<=[.!?])\s+|\n+|;\s+|"
        r",\s+(?=(?:but|however|yet|whereas|while|meanwhile|although|though|instead|nonetheless|nevertheless)\b)|"
        r"\s+(?=(?:while|whereas)\s+(?:the|a|an|[A-Z][a-z]+)\b)|"
        r"\s+[—–]\s+(?=(?:false|true|myth|verdict|fact\s+check|not\s+[a-z]{3,})\b)",
        protected,
        flags=re.IGNORECASE,
    )

    headings: list[str] = []
    declaratives: list[str] = []
    for chunk in raw_chunks:
        clause = chunk.replace("DECIMAL_DOT", ".")
        for abbr, token in _CLAUSE_ABBREV_MAP:
            clause = clause.replace(token, abbr)
        clause = clause.strip(" *•▪◦‣-\t")
        if not clause:
            continue
        if clause.startswith("#"):
            heading_text, trailing_body = _split_flattened_heading(clause)
            if heading_text:
                headings.append(heading_text)
            if trailing_body:
                declaratives.append(trailing_body)
            continue
        # Detect author-line stub like "## Sujal Raina¹"
        if re.fullmatch(r"[A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+[¹²³⁴⁵⁶⁷⁸⁹⁰\d]*", clause):
            headings.append(clause)
            continue
        # Detect interrogative title stubs repeated from breadcrumbs (e.g. "How the Earth Rotates and Revolves Around the Sun")
        if re.match(r"^(?:how|why|what|when|where)\s+(?:the|does|do|is|are)\b", clause, re.IGNORECASE) and not re.search(
            r"\b(?:is|are|was|were|causes|means|shows|confirms)\s+(?:because|due|true|false|caused|not)\b",
            clause,
            re.IGNORECASE,
        ):
            headings.append(clause)
            continue
        # Detect media/diagram/map captions (e.g. "A map showing the United States", "Figure 1: Congress")
        if re.match(
            r"^(?:(?:a|an|the)\s+)?(?:map|photo|photograph|image|picture|figure|fig\.?|diagram|chart|graph|illustration|infographic|caption|source)\s+(?:showing|of|depicting|illustrating|titled|from|:)\b",
            clause,
            re.IGNORECASE,
        ) and len(clause.split()) <= 18:
            headings.append(clause)
            continue
        declaratives.append(clause)
    return headings, declaratives


def _content_tokens(text: str) -> set[str]:
    normalized = _normalize_scraped_text(text)
    tokens = re.findall(r"[a-z0-9]{3,}", normalized.lower())
    return {tok for tok in tokens if tok not in _STOPWORDS}


def _content_tokens_raw(text: str) -> set[str]:
    normalized = _normalize_scraped_text(text)
    return set(re.findall(r"[a-z0-9']+", normalized.lower()))


def _extract_dates(text: str, *, include_standalone_years: bool = True) -> list[ParsedDate]:
    """Extract structured calendar dates and event-scoped years from a clause."""
    normalized = _normalize_scraped_text(text)
    clause_roles = _infer_event_roles(normalized.lower())
    dates: list[ParsedDate] = []
    covered_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in covered_spans)

    def _local_roles(start: int, end: int) -> frozenset[str]:
        win = normalized[max(0, start - 48) : min(len(normalized), end + 16)].lower()
        local = _infer_event_roles(win)
        if local:
            return local
        return clause_roles

    for match in _ISO_DATE_RE.finditer(normalized):
        dates.append(
            ParsedDate(
                year=int(match.group("year")),
                month=int(match.group("month")),
                day=int(match.group("day")),
                event_roles=_local_roles(match.start(), match.end()),
            )
        )
        covered_spans.append((match.start(), match.end()))

    for pattern in (_MDY_DATE_RE, _DMY_DATE_RE):
        for match in pattern.finditer(normalized):
            if _overlaps(match.start(), match.end()):
                continue
            month_num = _MONTH_MAP.get(match.group("month").lower())
            day_num = int(match.group("day"))
            year_num = int(match.group("year"))
            if month_num and 1 <= day_num <= 31:
                dates.append(
                    ParsedDate(
                        year=year_num,
                        month=month_num,
                        day=day_num,
                        event_roles=_local_roles(match.start(), match.end()),
                    )
                )
                covered_spans.append((match.start(), match.end()))

    for match in _MY_DATE_RE.finditer(normalized):
        if _overlaps(match.start(), match.end()):
            continue
        month_num = _MONTH_MAP.get(match.group("month").lower())
        year_num = int(match.group("year"))
        if month_num:
            dates.append(
                ParsedDate(
                    year=year_num,
                    month=month_num,
                    day=None,
                    event_roles=_local_roles(match.start(), match.end()),
                )
            )
            covered_spans.append((match.start(), match.end()))

    if include_standalone_years:
        # Ignore parenthetical review/header years like "(2026)" or "Published 2026"
        meta_spans = [(m.start(), m.end()) for m in _PAREN_OR_META_YEAR_RE.finditer(normalized)]
        for match in _YEAR_RE.finditer(normalized):
            if _overlaps(match.start(), match.end()):
                continue
            if any(s <= match.start() and match.end() <= e for s, e in meta_spans):
                continue
            dates.append(
                ParsedDate(
                    year=int(match.group("year")),
                    event_roles=_local_roles(match.start(), match.end()),
                )
            )

    return dates


def _extract_quantitative_metrics(text: str) -> set[str]:
    """
    Extract quantitative metrics (e.g. '4%', '500', '14') while excluding calendar dates,
    years, ordinals, and alphanumeric/hyphenated entity IDs (e.g. 'Chandrayaan-3', 'COVID-19').
    """
    scrubbed = _normalize_scraped_text(text)
    scrubbed = _CITATION_BRACKET_RE.sub(" ", scrubbed)
    scrubbed = _ISO_DATE_RE.sub(" ", scrubbed)
    scrubbed = _MDY_DATE_RE.sub(" ", scrubbed)
    scrubbed = _DMY_DATE_RE.sub(" ", scrubbed)
    scrubbed = _MY_DATE_RE.sub(" ", scrubbed)
    scrubbed = _MD_NO_YEAR_RE.sub(" ", scrubbed)
    scrubbed = _YEAR_RE.sub(" ", scrubbed)
    scrubbed = _HYPHENATED_OR_CODE_ID_RE.sub(" ", scrubbed)
    scrubbed = _ORDINAL_TOKEN_RE.sub(" ", scrubbed)
    return set(re.findall(r"\b\d+(?:\.\d+)?%?", scrubbed.lower()))


_WRITTEN_CARDINAL_NUMBERS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-four": 24,
    "thirty": 30,
    "thirty-five": 35,
    "thirty five": 35,
    "forty": 40,
    "forty-eight": 48,
    "forty eight": 48,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "seventy-five": 75,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
}

_WRITTEN_ORDINAL_NUMBERS: dict[str, int] = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
    "fortieth": 40,
    "fiftieth": 50,
    "forty-fourth": 44,
    "forty-fifth": 45,
    "forty-sixth": 46,
    "forty-seventh": 47,
}

_EXCEPTION_RATE_SCOPE_CUES = (
    "tipped",
    "cash wage",
    "subminimum",
    "youth",
    "training wage",
    "student worker",
    "state minimum",
    "local minimum",
    "city minimum",
    "overtime",
    "proposed",
    "would raise",
)

_SUBGROUP_ORDINAL_CUES = (
    "african-american",
    "african american",
    "black",
    "female",
    "woman",
    "women",
    "hispanic",
    "latino",
    "asian",
    "native",
    "youngest",
    "oldest",
    "catholic",
    "jewish",
    "muslim",
    "married",
    "openly",
    "second term",
    "third term",
    "consecutive",
    "non-consecutive",
)

_COUNTABLE_STOP_UNITS = frozenset(
    {
        "year",
        "years",
        "day",
        "days",
        "hour",
        "hours",
        "minute",
        "minutes",
        "second",
        "seconds",
        "month",
        "months",
        "week",
        "weeks",
        "dollar",
        "dollars",
        "percent",
        "time",
        "times",
        "way",
        "ways",
        "page",
        "pages",
        "source",
        "sources",
        "term",
        "terms",
    }
)


@dataclass(frozen=True)
class BoundQuantity:
    """Typed numerical value bound to its category, unit/noun, dimension/scope, operator, and metric identity."""

    value: float
    category: Literal["currency", "percentage", "ordinal", "temperature", "duration", "count"]
    unit: str
    is_exception_scope: bool
    raw_text: str
    dimension: str = "general"
    operator: Literal["eq", "gt", "lt", "gte", "lte", "between", "approx"] = "eq"
    upper_value: float | None = None
    metric_scope: str = "general"
    measurement_year: int | None = None
    is_projection: bool = False


_CURRENCY_RE = re.compile(
    r"(?:(?P<sym>\$)\s*(?P<num1>\d+(?:,\d{3})*(?:\.\d+)?)|(?P<num2>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?P<word>dollars?|usd)\b)"
    r"(?:\s*(?P<scale>million|billion|trillion))?",
    re.IGNORECASE,
)
_BETWEEN_CURRENCY_RE = re.compile(
    r"\bbetween\s+\$?\s*(?P<low>\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(?P<low_scale>million|billion|trillion))?\s+"
    r"(?:and|to)\s+\$?\s*(?P<high>\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(?P<high_scale>million|billion|trillion))?(?:\s*(?:dollars?|usd))?",
    re.IGNORECASE,
)
_BETWEEN_NUMBER_RE = re.compile(
    r"\bbetween\s+(?P<low>\d+(?:\.\d+)?)\s*(?:%|percent)?\s+(?:and|to)\s+(?P<high>\d+(?:\.\d+)?)\s*(?P<unit>%|percent\b|years?|months?)?",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(?P<num>\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
_TEMP_RE = re.compile(
    r"(?P<num>-?\d+(?:\.\d+)?)\s*(?:°|degrees?\s*)(?P<scale>celsius|fahrenheit|c\b|f\b)",
    re.IGNORECASE,
)
_DURATION_WORDS_RE = "|".join(sorted(_WRITTEN_CARDINAL_NUMBERS.keys(), key=len, reverse=True))
_HYPHEN_DURATION_RE = re.compile(
    rf"\b(?P<num>\d+(?:\.\d+)?|{_DURATION_WORDS_RE})\s*-\s*(?P<unit>year|yr|month|week|day)s?"
    rf"(?:\s+(?P<noun>term|tenure|period|office|mandate|sentence|limit|contract))?\b",
    re.IGNORECASE,
)
_PHRASE_DURATION_RE = re.compile(
    rf"(?:\b(?:term|tenure|office|period)\s+(?:of\s+)?(?P<num1>\d+(?:\.\d+)?|{_DURATION_WORDS_RE})\s+(?P<unit1>years?|yrs?|months?)\b|"
    rf"\b(?P<num2>\d+(?:\.\d+)?|{_DURATION_WORDS_RE})\s+(?P<unit2>years?|yrs?|months?)\s+(?:term|tenure)\b)",
    re.IGNORECASE,
)
_ORDINAL_ENTITY_RE = re.compile(
    r"\b(?P<ord>\d+(?:st|nd|rd|th)|"
    + "|".join(sorted(_WRITTEN_ORDINAL_NUMBERS.keys(), key=len, reverse=True))
    + r")\s+(?:(?P<qual>(?:U\.?S\.?|American|African-American|African\s+American|Black|female|woman|youngest|oldest|only|elected|sitting|former)\s+){0,3})(?P<noun>[a-z][a-z\-]{2,24})\b",
    re.IGNORECASE,
)
_COUNT_ENTITY_RE = re.compile(
    r"\b(?P<num>\d+(?:,\d{3})*(?:\.\d+)?|"
    + "|".join(sorted(_WRITTEN_CARDINAL_NUMBERS.keys(), key=len, reverse=True))
    + r")\s+(?:(?:federally\s+recognized|sovereign|constituent|official|total|small|large|major|minor|known|natural|tiny|populated|primary|active|distinct|separate|independent)\s+){0,2}"
    r"(?P<noun>[a-z][a-z\-]{2,24})\b",
    re.IGNORECASE,
)


def _singularize_unit(noun: str) -> str:
    n = noun.lower().strip("-")
    if n in {"congresses"}:
        return "congress"
    if len(n) > 4 and n.endswith("ies"):
        return n[:-3] + "y"
    if len(n) > 3 and n.endswith("s") and not n.endswith(("ss", "us")):
        return n[:-1]
    return n


def _parse_number_token(tok: str) -> float:
    cleaned = tok.lower().replace(",", "").strip()
    if cleaned in _WRITTEN_CARDINAL_NUMBERS:
        return float(_WRITTEN_CARDINAL_NUMBERS[cleaned])
    return float(cleaned)


_FINANCIAL_METRIC_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("debt_to_gdp_ratio", ("debt-to-gdp", "debt to gdp", "percent of gdp", "percentage of gdp", "% of gdp")),
    ("domestic_nonfinancial_debt", ("domestic nonfinancial debt", "nonfinancial debt outstanding", "nonfinancial debt")),
    ("household_debt", ("household debt", "consumer debt", "mortgage debt")),
    ("corporate_debt", ("corporate debt", "nonfinancial corporate debt", "business debt")),
    ("debt_held_by_the_public", ("debt held by the public", "publicly held debt", "publicly held federal debt", "federal debt held by the public")),
    ("gross_federal_debt", ("gross federal debt", "gross national debt", "total public debt", "total federal debt")),
    ("budget_deficit", ("budget deficit", "fiscal deficit", "federal deficit", "annual deficit")),
    ("government_expenditure", ("government expenditure", "federal expenditure", "government spending", "federal spending", "federal outlays")),
    ("government_revenue", ("government revenue", "federal revenue", "tax revenue", "federal receipts")),
    ("outstanding_loans", ("outstanding loans", "loan balance", "unpaid loans", "student loans", "corporate loans", "loans")),
    ("federal_national_debt", ("national debt", "u.s. national debt", "united states national debt", "federal debt", "public debt")),
)

_MEASURABLE_ZERO_TARGET_RE = re.compile(
    r"\b(?:debt|national\s+debt|public\s+debt|federal\s+debt|gross\s+federal\s+debt|"
    r"loans?|outstanding\s+loans?|liabilit(?:y|ies)|balance|balances|deficit|"
    r"emissions?|reserves?|inventory|debt\s+burden)\b",
    re.IGNORECASE,
)
_EXPLICIT_ZERO_PHRASE_RE = re.compile(
    r"\b(?:completely\s+eliminated|fully\s+eliminated|entirely\s+eliminated|"
    r"totally\s+eliminated|completely\s+abolished|entirely\s+abolished|"
    r"fully\s+repaid|completely\s+repaid|paid\s+off\s+(?:in\s+full|completely|all|its)|"
    r"reduced\s+to\s+zero|zero\s+outstanding|zero\s+remaining|no\s+remaining|"
    r"(?:has|have|had|holds?|carries?|reports?|reported)\s+zero|"
    r"zero\s+(?:national|public|federal|gross\s+federal|government|sovereign|household|corporate|outstanding|total)?\s*"
    r"(?:debt|loans?|liabilit(?:y|ies)|balances?|deficit|emissions?|reserves?|inventory)|"
    r"has\s+no\s+(?:national|public|federal|outstanding)?\s*(?:debt|loans?|liabilit(?:y|ies)|deficit)|"
    r"debt[-\s]free|"
    r"no\s+longer\s+(?:exists?|carries?|holds?|owes?|has\s+any))\b",
    re.IGNORECASE,
)
_FOREIGN_SOVEREIGN_COUNTRIES = (
    "united kingdom",
    "u.k.",
    "britain",
    "british",
    "canada",
    "canadian",
    "japan",
    "japanese",
    "germany",
    "german",
    "france",
    "french",
    "india",
    "indian",
    "china",
    "chinese",
    "australia",
    "australian",
)


@dataclass(frozen=True)
class ZeroQuantityClaim:
    """Structured claim asserting an outstanding measurable quantity is zero or eliminated."""

    bound_quantity: BoundQuantity
    requires_us_scope: bool
    subject_tokens: frozenset[str]


def _extract_zero_quantity_claim(claim_text: str) -> ZeroQuantityClaim | None:
    """
    Detect claims asserting that a measurable financial/numeric quantity has been reduced
    to zero or eliminated, without misclassifying non-numeric policy abolitions.
    """
    lower = claim_text.lower()
    m_zero = _EXPLICIT_ZERO_PHRASE_RE.search(lower)
    if not m_zero:
        return None
    has_numeric_zero = any(
        cue in lower for cue in ("reduced to zero", "zero outstanding", "zero remaining", "no remaining")
    )
    if not has_numeric_zero and not _MEASURABLE_ZERO_TARGET_RE.search(lower):
        return None

    scope, is_proj, meas_year = _extract_financial_metric_scope(lower)
    category: Literal["currency", "count"] = "currency" if scope in _FISCAL_SCOPES or "debt" in lower or "loan" in lower else "count"
    unit = "usd" if category == "currency" else "unit"
    bq = BoundQuantity(
        value=0.0,
        category=category,
        unit=unit,
        is_exception_scope=False,
        raw_text=m_zero.group(0),
        operator="eq",
        metric_scope=scope,
        measurement_year=meas_year,
        is_projection=is_proj,
    )
    us_scope = any(
        k in lower for k in ("united states", "u.s.", "us government", "federal government", "federal debt", "national debt")
    ) and not any(fc in lower for fc in _FOREIGN_SOVEREIGN_COUNTRIES)
    subj_toks = frozenset(_content_tokens(claim_text))
    return ZeroQuantityClaim(
        bound_quantity=bq,
        requires_us_scope=us_scope,
        subject_tokens=subj_toks,
    )

_FISCAL_SCOPES = frozenset(scope for scope, _ in _FINANCIAL_METRIC_RULES)

_PROJECTION_CUES = (
    "projected",
    "projection",
    "forecast",
    "expected to reach",
    "estimated to reach",
    "will reach",
    "cbo projects",
    "by 203",
    "by 204",
    "by 205",
)


def _extract_financial_metric_scope(clause_lower: str) -> tuple[str, bool, int | None]:
    scope = "general"
    for candidate_scope, cues in _FINANCIAL_METRIC_RULES:
        if any(cue in clause_lower for cue in cues):
            scope = candidate_scope
            break
    is_proj = scope in _FISCAL_SCOPES and any(cue in clause_lower for cue in _PROJECTION_CUES)
    years = [int(y) for y in re.findall(rf"\b({_YEAR_TOKEN_PAT})\b", clause_lower)]
    meas_year = max(years) if years else None
    if scope in _FISCAL_SCOPES and meas_year is not None and meas_year < 2000 and "historical" not in scope:
        is_proj = is_proj  # keep meas_year < 2000 for historical separation
    return scope, is_proj, meas_year


def _extract_quantity_operator(prefix_lower: str) -> Literal["eq", "gt", "lt", "gte", "lte", "between", "approx"]:
    tail = prefix_lower[-32:]
    if re.search(r"\b(?:at\s+least|minimum\s+of|not\s+less\s+than|no\s+less\s+than)\s*$|(?:\>=)\s*$", tail):
        return "gte"
    if re.search(r"\b(?:at\s+most|no\s+more\s+than|not\s+more\s+than|up\s+to|maximum\s+of)\s*$|(?:\<=)\s*$", tail):
        return "lte"
    if re.search(r"\b(?:exceeds?|exceeded|exceeding|greater\s+than|more\s+than|over|above|higher\s+than|surpasses?|surpassed)\s*$|(?:\>)\s*$", tail):
        return "gt"
    if re.search(r"\b(?:less\s+than|fewer\s+than|under|below|lower\s+than|falls?\s+below|fell\s+below)\s*$|(?:\<)\s*$", tail):
        return "lt"
    if re.search(r"\b(?:approximately|about|roughly|around|nearly|almost|circa)\s*$|~\s*$", tail):
        return "approx"
    return "eq"


def _metric_scopes_compatible(cq: BoundQuantity, eq: BoundQuantity) -> bool:
    if cq.metric_scope != "general" or eq.metric_scope != "general":
        if cq.metric_scope == "general" or eq.metric_scope == "general":
            return cq.metric_scope == eq.metric_scope
        if cq.is_projection != eq.is_projection:
            return False
        # Gross federal debt vs debt held by the public must never be treated as interchangeable
        if cq.metric_scope != eq.metric_scope:
            if not (cq.metric_scope == "federal_national_debt" and eq.metric_scope == "gross_federal_debt"):
                if not (eq.metric_scope == "federal_national_debt" and cq.metric_scope == "gross_federal_debt"):
                    return False
    # Check temporal compatibility for dated fiscal quantities (pre-2000 or incompatible distant years)
    if (cq.metric_scope in _FISCAL_SCOPES or eq.metric_scope in _FISCAL_SCOPES) and eq.measurement_year is not None:
        if cq.measurement_year is None and eq.measurement_year < 2020:
            return False
        if cq.measurement_year is not None and abs(cq.measurement_year - eq.measurement_year) > 1:
            return False
    return True


def _extract_bound_quantities(text: str) -> list[BoundQuantity]:
    """
    Extract structured numerical values bound to categories, units, operators, and metric/scopes,
    while scrubbing citation brackets, calendar dates, and alphanumeric entity identifiers.
    """
    normalized = _normalize_scraped_text(text)
    normalized = _CITATION_BRACKET_RE.sub(" ", normalized)

    quantities: list[BoundQuantity] = []
    occupied_spans: list[tuple[int, int]] = []

    def _is_free(start: int, end: int) -> bool:
        return all(end <= s or start >= e for s, e in occupied_spans)

    lower_norm = normalized.lower()
    metric_scope, is_proj, meas_year = _extract_financial_metric_scope(lower_norm)

    def _infer_duration_dimension(start: int, end: int) -> str:
        window = lower_norm[max(0, start - 50) : min(len(lower_norm), end + 50)]
        if re.search(r"\b(?:years?\s+old|attained\s+to\s+the\s+age|minimum\s+age|at\s+least\s+.*\s+of\s+age)\b", window):
            return "age_requirement"
        if re.search(r"\b(?:resident|residency)\b", window):
            return "residency"
        if re.search(r"\b(?:more\s+than\s+twice|two\s+terms?|term\s+limit|re-?election)\b", window):
            return "term_limit"
        if re.search(r"\b(?:term|office|elected|serve|serves|served|tenure|hold\s+(?:his|her|the)?\s*office)\b", window):
            return "term_duration"
        return "general"

    # Extract duration expressions BEFORE _HYPHENATED_OR_CODE_ID_RE strips hyphens ("four-year term")
    for m in _HYPHEN_DURATION_RE.finditer(normalized):
        val = _parse_number_token(m.group("num"))
        unit_raw = _singularize_unit(m.group("unit"))
        if unit_raw == "yr":
            unit_raw = "year"
        if unit_raw == "month":
            val = round(val / 12.0, 4)
            unit_raw = "year"
        quantities.append(
            BoundQuantity(
                value=val,
                category="duration",
                unit=unit_raw,
                is_exception_scope=False,
                raw_text=m.group(0).strip(),
                dimension=_infer_duration_dimension(m.start(), m.end()),
                operator=_extract_quantity_operator(lower_norm[: m.start()]),
                measurement_year=meas_year,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    for m in _PHRASE_DURATION_RE.finditer(normalized):
        if not _is_free(m.start(), m.end()):
            continue
        num_tok = m.group("num1") or m.group("num2") or "0"
        unit_tok = _singularize_unit(m.group("unit1") or m.group("unit2") or "year")
        val = _parse_number_token(num_tok)
        if unit_tok == "yr":
            unit_tok = "year"
        if unit_tok == "month":
            val = round(val / 12.0, 4)
            unit_tok = "year"
        quantities.append(
            BoundQuantity(
                value=val,
                category="duration",
                unit=unit_tok,
                is_exception_scope=False,
                raw_text=m.group(0).strip(),
                dimension="term_duration",
                operator=_extract_quantity_operator(lower_norm[: m.start()]),
                measurement_year=meas_year,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    scrubbed = normalized
    scrubbed = _ISO_DATE_RE.sub(" ", scrubbed)
    scrubbed = _MDY_DATE_RE.sub(" ", scrubbed)
    scrubbed = _DMY_DATE_RE.sub(" ", scrubbed)
    scrubbed = _MY_DATE_RE.sub(" ", scrubbed)
    scrubbed = _MD_NO_YEAR_RE.sub(" ", scrubbed)
    scrubbed = _YEAR_RE.sub(" ", scrubbed)
    scrubbed = _HYPHENATED_OR_CODE_ID_RE.sub(" ", scrubbed)
    lower_scrubbed = scrubbed.lower()
    # Reset occupied_spans for scrubbed coordinate space while excluding already matched duration ranges
    occupied_spans = []

    def _has_exception_scope(start: int, end: int) -> bool:
        window = lower_scrubbed[max(0, start - 55) : min(len(lower_scrubbed), end + 55)]
        return any(cue in window for cue in _EXCEPTION_RATE_SCOPE_CUES)

    scale_mult = {"million": 1e6, "billion": 1e9, "trillion": 1e12}

    for m in _BETWEEN_CURRENCY_RE.finditer(scrubbed):
        low = float(m.group("low").replace(",", ""))
        high = float(m.group("high").replace(",", ""))
        low_s = (m.group("low_scale") or "").lower()
        high_s = (m.group("high_scale") or low_s).lower()
        if not low_s and high_s:
            low_s = high_s
        if low_s:
            low *= scale_mult[low_s]
        if high_s:
            high *= scale_mult[high_s]
        quantities.append(
            BoundQuantity(
                value=min(low, high),
                upper_value=max(low, high),
                category="currency",
                unit="usd",
                is_exception_scope=_has_exception_scope(m.start(), m.end()),
                raw_text=m.group(0).strip(),
                operator="between",
                metric_scope=metric_scope,
                measurement_year=meas_year,
                is_projection=is_proj,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    for m in _CURRENCY_RE.finditer(scrubbed):
        if not _is_free(m.start(), m.end()):
            continue
        num_str = (m.group("num1") or m.group("num2") or "0").replace(",", "")
        val = float(num_str)
        scale = (m.group("scale") or "").lower()
        if scale:
            val *= scale_mult[scale]
        quantities.append(
            BoundQuantity(
                value=val,
                category="currency",
                unit="usd",
                is_exception_scope=_has_exception_scope(m.start(), m.end()),
                raw_text=m.group(0).strip(),
                operator=_extract_quantity_operator(lower_scrubbed[: m.start()]),
                metric_scope=metric_scope,
                measurement_year=meas_year,
                is_projection=is_proj,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    for m in _BETWEEN_NUMBER_RE.finditer(scrubbed):
        if not _is_free(m.start(), m.end()):
            continue
        unit_tok = (m.group("unit") or "").lower()
        cat: Literal["currency", "percentage", "ordinal", "temperature", "duration", "count"] = (
            "percentage"
            if unit_tok in {"%", "percent"}
            else "duration"
            if unit_tok.startswith(("year", "month"))
            else "count"
        )
        low = float(m.group("low"))
        high = float(m.group("high"))
        if unit_tok.startswith("month"):
            low = round(low / 12.0, 4)
            high = round(high / 12.0, 4)
            unit_norm = "year"
        else:
            unit_norm = "percent" if cat == "percentage" else (_singularize_unit(unit_tok) or "value")
        quantities.append(
            BoundQuantity(
                value=min(low, high),
                upper_value=max(low, high),
                category=cat,
                unit=unit_norm,
                is_exception_scope=_has_exception_scope(m.start(), m.end()),
                raw_text=m.group(0).strip(),
                operator="between",
                metric_scope=metric_scope if cat == "percentage" else "general",
                measurement_year=meas_year,
                is_projection=is_proj,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    for m in _PERCENT_RE.finditer(scrubbed):
        if not _is_free(m.start(), m.end()):
            continue
        quantities.append(
            BoundQuantity(
                value=float(m.group("num")),
                category="percentage",
                unit="percent",
                is_exception_scope=_has_exception_scope(m.start(), m.end()),
                raw_text=m.group(0).strip(),
                operator=_extract_quantity_operator(lower_scrubbed[: m.start()]),
                metric_scope=metric_scope,
                measurement_year=meas_year,
                is_projection=is_proj,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    for m in _TEMP_RE.finditer(scrubbed):
        if not _is_free(m.start(), m.end()):
            continue
        val = float(m.group("num"))
        scale = m.group("scale").lower()
        if scale.startswith("f"):
            val = (val - 32.0) * (5.0 / 9.0)
        quantities.append(
            BoundQuantity(
                value=round(val, 2),
                category="temperature",
                unit="celsius",
                is_exception_scope=False,
                raw_text=m.group(0).strip(),
                operator=_extract_quantity_operator(lower_scrubbed[: m.start()]),
            )
        )
        occupied_spans.append((m.start(), m.end()))

    for m in _ORDINAL_ENTITY_RE.finditer(scrubbed):
        if not _is_free(m.start(), m.end()):
            continue
        ord_tok = m.group("ord").lower()
        noun = _singularize_unit(m.group("noun"))
        if noun in {"century", "centurie", "day", "month", "year"}:
            continue
        if ord_tok in _WRITTEN_ORDINAL_NUMBERS:
            val = float(_WRITTEN_ORDINAL_NUMBERS[ord_tok])
        else:
            digits = re.sub(r"(?:st|nd|rd|th)$", "", ord_tok)
            val = float(digits)
        qual_window = lower_scrubbed[max(0, m.start() - 10) : min(len(lower_scrubbed), m.end() + 25)]
        if noun == "term" or "term" in (m.group("qual") or "").lower():
            ord_dim = "term_count"
        elif any(cue in qual_window for cue in _SUBGROUP_ORDINAL_CUES):
            ord_dim = "subgroup_milestone"
        else:
            ord_dim = "overall_succession"
        quantities.append(
            BoundQuantity(
                value=val,
                category="ordinal",
                unit=noun,
                is_exception_scope=False,
                raw_text=m.group(0).strip(),
                dimension=ord_dim,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    for m in _COUNT_ENTITY_RE.finditer(scrubbed):
        if not _is_free(m.start(), m.end()):
            continue
        raw_num = m.group("num").lower().replace(",", "")
        raw_noun = m.group("noun").lower()
        if raw_noun in _COUNTABLE_STOP_UNITS:
            continue
        val = float(_WRITTEN_CARDINAL_NUMBERS[raw_num]) if raw_num in _WRITTEN_CARDINAL_NUMBERS else float(raw_num)
        unit = _singularize_unit(raw_noun)
        count_dim = "state_count" if unit == "state" else "general"
        quantities.append(
            BoundQuantity(
                value=val,
                category="count",
                unit=unit,
                is_exception_scope=_has_exception_scope(m.start(), m.end()),
                raw_text=m.group(0).strip(),
                dimension=count_dim,
                operator=_extract_quantity_operator(lower_scrubbed[: m.start()]),
                measurement_year=meas_year,
            )
        )
        occupied_spans.append((m.start(), m.end()))

    return quantities


def _evaluate_bound_pair(
    cq: BoundQuantity,
    eq: BoundQuantity,
) -> Literal["match", "conflict", "neutral"]:
    """Compare one claim BoundQuantity against one evidence BoundQuantity respecting inequality bounds."""
    eps = max(0.01, abs(cq.value) * 0.002)
    cv = cq.value
    ev = eq.value

    if cq.operator == "between" and cq.upper_value is not None:
        lo, hi = cq.value, cq.upper_value
        if eq.operator in {"eq", "approx"}:
            return "match" if (lo - eps) <= ev <= (hi + eps) else "conflict"
        if eq.operator == "between" and eq.upper_value is not None:
            if eq.upper_value < lo - eps or eq.value > hi + eps:
                return "conflict"
            if eq.value >= lo - eps and eq.upper_value <= hi + eps:
                return "match"
            return "neutral"
        if eq.operator == "lt" and ev <= lo - eps:
            return "conflict"
        if eq.operator == "gt" and ev >= hi + eps:
            return "conflict"
        return "neutral"

    if cq.operator == "approx":
        tol = max(0.05, abs(cv) * 0.05)
        if eq.operator in {"eq", "approx"}:
            return "match" if abs(ev - cv) <= tol else "conflict"
        return "neutral"

    if cq.operator == "gt":
        # Claim: X > cv
        if ev > cv + eps and eq.operator in {"eq", "gt", "gte", "approx"}:
            return "match"
        if abs(ev - cv) <= eps:
            if eq.operator == "gt":
                return "match"
            if eq.operator in {"eq", "lt", "lte"}:
                return "conflict"
            return "neutral"
        if ev < cv - eps and eq.operator in {"eq", "lt", "lte"}:
            return "conflict"
        if eq.operator == "lt" and ev <= cv + eps:
            return "conflict"
        return "neutral"

    if cq.operator == "gte":
        # Claim: X >= cv
        if ev >= cv - eps and eq.operator in {"eq", "gt", "gte", "approx"}:
            return "match"
        if ev < cv - eps and eq.operator in {"eq", "lt", "lte"}:
            return "conflict"
        if eq.operator in {"lt", "lte"} and ev < cv - eps:
            return "conflict"
        if eq.operator == "lt" and abs(ev - cv) <= eps:
            return "conflict"
        return "neutral"

    if cq.operator == "lt":
        # Claim: X < cv
        if ev < cv - eps and eq.operator in {"eq", "lt", "lte", "approx"}:
            return "match"
        if abs(ev - cv) <= eps:
            if eq.operator == "lt":
                return "match"
            if eq.operator in {"eq", "gt", "gte"}:
                return "conflict"
            return "neutral"
        if ev > cv + eps and eq.operator in {"eq", "gt", "gte"}:
            return "conflict"
        if eq.operator == "gt" and ev >= cv - eps:
            return "conflict"
        return "neutral"

    if cq.operator == "lte":
        # Claim: X <= cv
        if ev <= cv + eps and eq.operator in {"eq", "lt", "lte", "approx"}:
            return "match"
        if ev > cv + eps and eq.operator in {"eq", "gt", "gte"}:
            return "conflict"
        if eq.operator == "gt" and abs(ev - cv) <= eps:
            return "conflict"
        return "neutral"

    # cq.operator == "eq"
    if eq.operator == "eq":
        close_tol = max(0.01, abs(cv) * 0.02)
        return "match" if abs(ev - cv) <= close_tol else "conflict"
    if eq.operator == "approx":
        approx_tol = max(0.05, abs(cv) * 0.05)
        return "match" if abs(ev - cv) <= approx_tol else "conflict"
    if eq.operator == "between" and eq.upper_value is not None:
        return "conflict" if (cv < eq.value - eps or cv > eq.upper_value + eps) else "neutral"
    if eq.operator == "gt" and cv <= ev + eps:
        return "conflict"
    if eq.operator == "gte" and cv < ev - eps:
        return "conflict"
    if eq.operator == "lt" and cv >= ev - eps:
        return "conflict"
    if eq.operator == "lte" and cv > ev + eps:
        return "conflict"
    return "neutral"


def _compare_bound_quantities(
    claim_quantities: list[BoundQuantity],
    clause_quantities: list[BoundQuantity],
    *,
    claim_lower: str,
) -> tuple[bool, tuple[BoundQuantity, BoundQuantity] | None]:
    """
    Compare bound quantities across same category, unit, financial/metric scope, and comparison
    operators while keeping different metrics (e.g. nonfinancial debt vs national debt) neutral.
    Returns (has_compatible_match, conflicting_pair_if_any).
    """
    if not claim_quantities or not clause_quantities:
        return False, None

    claim_mentions_exception = any(cue in claim_lower for cue in _EXCEPTION_RATE_SCOPE_CUES)
    eligible_ev = [
        eq for eq in clause_quantities if claim_mentions_exception or not eq.is_exception_scope
    ]

    matched = False
    conflict: tuple[BoundQuantity, BoundQuantity] | None = None

    for cq in claim_quantities:
        same_bucket = [
            eq for eq in eligible_ev
            if eq.category == cq.category
            and (cq.unit == eq.unit or cq.category in {"currency", "percentage", "temperature"})
            and (
                cq.dimension == eq.dimension
                or cq.category not in {"ordinal", "duration"}
            )
            and _metric_scopes_compatible(cq, eq)
        ]
        if not same_bucket:
            continue
        for eq in same_bucket:
            verdict_pair = _evaluate_bound_pair(cq, eq)
            if verdict_pair == "match":
                matched = True
            elif verdict_pair == "conflict" and conflict is None:
                conflict = (eq, cq)

    return matched, (None if matched else conflict)


def _strip_benign_negation_idioms(text_lower: str) -> str:
    cleaned = text_lower
    for idiom in _BENIGN_NEGATION_IDIOMS:
        cleaned = cleaned.replace(idiom, " ")
    return cleaned


def _has_direct_predicate_negation(sentence_lower: str) -> bool:
    scrubbed = _strip_benign_negation_idioms(sentence_lower)
    return bool(
        _PREDICATE_NEGATION_RE.search(scrubbed) or _IMPOSSIBILITY_TO_RE.search(scrubbed)
    )


def _is_question_or_hypothetical(sentence: str) -> bool:
    s = sentence.strip()
    if s.endswith("?"):
        return True
    lower = s.lower()
    if any(lower.startswith(prefix) for prefix in _QUOTED_OR_HYPOTHETICAL_PREFIXES):
        return True
    if ('"' in s or "'" in s) and any(
        cue in lower for cue in ("asked whether", "rumor", "viral post", "critics said", "some users")
    ):
        return True
    return False


def _roles_compatible(claim_roles: frozenset[str], clause_roles: frozenset[str]) -> bool:
    if clause_roles == frozenset({"publication"}):
        return False
    non_pub_clause = clause_roles - {"publication"}
    non_pub_claim = claim_roles - {"publication"}
    if non_pub_claim and non_pub_clause:
        return bool(non_pub_claim & non_pub_clause)
    if non_pub_claim and not non_pub_clause:
        # Claim asks about a specific milestone (e.g. written/ratified/founded/incorporated/released);
        # avoid treating an untagged neighbor sentence date as that milestone unless empty.
        distinct_milestones = {
            "creation_drafting",
            "signing_execution",
            "ratification_enactment",
            "effective_operation",
            "founding",
            "incorporation",
            "announcement",
            "release_launch",
            "launch",
            "landing",
        }
        if non_pub_claim & distinct_milestones:
            return False
    return True


_PROPERTY_GROUP_MAP: dict[str, str] = {
    "size": "size",
    "diameter": "size",
    "radius": "size",
    "width": "size",
    "length": "size",
    "height": "size",
    "area": "size",
    "volume": "size",
    "circumference": "size",
    "mass": "mass",
    "weight": "mass",
    "density": "mass",
    "temperature": "temperature",
    "temp": "temperature",
    "heat": "temperature",
    "number": "count",
    "count": "count",
    "cases": "count",
    "population": "count",
    "residents": "count",
    "people": "count",
    "deaths": "count",
    "jobs": "count",
    "age": "age",
    "amount": "amount",
    "level": "amount",
    "rate": "amount",
    "share": "amount",
    "proportion": "amount",
    "percentage": "amount",
    "price": "amount",
    "cost": "amount",
    "revenue": "amount",
    "budget": "amount",
    "spending": "amount",
    "funding": "amount",
}

_ENTITY_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "was",
        "are",
        "were",
        "be",
        "been",
        "has",
        "have",
        "had",
        "of",
        "in",
        "on",
        "at",
        "to",
        "by",
        "for",
        "with",
        "from",
        "as",
        "than",
        "about",
        "roughly",
        "approximately",
        "around",
        "only",
        "just",
        "nearly",
        "almost",
        "much",
        "far",
        "very",
        "even",
        "still",
        "significantly",
        "slightly",
        "considerably",
        "into",
        "over",
        "under",
        "and",
        "or",
        "its",
        "their",
        "our",
        "your",
        "this",
        "that",
        "these",
        "those",
        "it",
        "they",
        "some",
        "many",
        "more",
        "less",
        "fewer",
    }
)

_BASELINE_TARGET_RE = re.compile(
    r"\b(?:previously\s+recorded|previously|last\s+year|last\s+month|prior\s+year|"
    r"previous\s+year|earlier\s+estimates?|earlier|before|average|normal|expected|"
    r"historical|baseline|compared\s+with)\b",
    re.IGNORECASE,
)

_INTRO_REPORT_STRIP_RE = re.compile(
    r"^(?:(?:some|many|several|laboratory|clinical|scientific|independent|official|archival|nasa)?\s*"
    r"(?:people|critics|users|experts|scientists|researchers|measurements|data|studies|tests|"
    r"experiments|observations|logs|reports|officials|records|figures|evidence|sources)\s+"
    r"(?:claim|believe|say|argue|show|shows|showed|indicate|indicates|indicated|"
    r"confirm|confirms|confirmed|suggest|suggests|report|reports|reported|found)\s+(?:that\s+)?)",
    re.IGNORECASE,
)

_SIZE_COMP_POS = frozenset(
    {"larger", "bigger", "wider", "broader", "taller", "longer", "greater", "higher", "more"}
)
_SIZE_COMP_NEG = frozenset(
    {"smaller", "tinier", "narrower", "shorter", "less", "fewer", "lower"}
)
_TEMP_COMP_POS = frozenset({"older", "earlier"})
_TEMP_COMP_NEG = frozenset({"newer", "later"})

_PCT_OF_TARGET_RE = re.compile(
    r"(?P<subj>[^.,;!?]+?)\b(?:is|was|are|were|has|have|had|equals|measures|represents|accounts\s+for)\s+"
    r"(?P<neg>(?:not|never)\s+)?(?:about|roughly|approximately|around|only|just|nearly|almost)?\s*"
    r"(?P<pct>\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(?P<target>[^.,;!?]+)",
    re.IGNORECASE,
)
_FRACTION_OF_TARGET_RE = re.compile(
    r"(?P<subj>[^.,;!?]+?)\b(?:is|was|are|were|has|have|had)\s+"
    r"(?P<neg>(?:not|never)\s+)?(?:about|roughly|approximately|only|just|nearly)?\s*"
    r"(?P<frac>half|a\s+third|one-third|a\s+quarter|one-quarter|a\s+fraction)\s+of\s+(?P<target>[^.,;!?]+)",
    re.IGNORECASE,
)
_NOT_AS_ADJ_AS_RE = re.compile(
    r"(?P<subj>[^.,;!?]+?)\b(?:is|was|are|were)\s+not\s+(?:nearly\s+)?as\s+"
    r"(?P<adj>large|big|wide|broad|tall|long|great|high|old|heavy|massive)\s+as\s+(?P<target>[^.,;!?]+)",
    re.IGNORECASE,
)
_HAS_COMP_PROP_THAN_RE = re.compile(
    r"(?P<subj>[^.,;!?]+?)\b(?P<verb>has|have|had|shows|showed|contains|holds|recorded|reports|reported)\s+"
    r"(?P<neg>(?:not|never|no)\s+)?(?:a|an)?\s*(?:much|far|significantly|slightly|considerably)?\s*"
    r"(?P<comp>larger|bigger|wider|broader|taller|longer|greater|higher|more|older|earlier|"
    r"smaller|tinier|narrower|shorter|less|fewer|lower|newer|later)\s+"
    r"(?P<prop>[a-z]+(?:\s+[a-z]+)?)\s+than\s+(?P<target>[^.,;!?]+)",
    re.IGNORECASE,
)
_COPULA_COMP_THAN_RE = re.compile(
    r"(?P<subj>[^.,;!?]+?)\b(?P<cop>is|was|are|were|remains|became|appears|seems|measured|measures)\s+"
    r"(?P<neg>(?:not|never|no)\s+)?(?:much|far|significantly|slightly|considerably|even|about|roughly|still|\d+(?:\.\d+)?\s*(?:%|percent))?\s*"
    r"(?P<comp>larger|bigger|wider|broader|taller|longer|greater|higher|more|older|earlier|"
    r"smaller|tinier|narrower|shorter|less|fewer|lower|newer|later)\s+than\s+(?P<target>[^.,;!?]+)",
    re.IGNORECASE,
)
_COMP_VERB_RE = re.compile(
    r"(?P<subj>[^.,;!?]+?)\b(?P<neg>(?:did\s+not|does\s+not|do\s+not|was\s+not|is\s+not|cannot|can't|never|not)\s+)?"
    r"(?P<verb>exceeds|exceed|exceeded|exceeding|surpasses|surpassed|outnumbers|outnumbered|"
    r"falls\s+below|fall\s+below|fell\s+below|is\s+below|was\s+below|is\s+under|was\s+under)\s+"
    r"(?P<target>[^.,;!?]+)",
    re.IGNORECASE,
)
_TEMPORAL_PREP_RE = re.compile(
    r"(?P<subj>[A-Za-z0-9\s'\-]+?)\b(?:occurred|happened|took\s+place|landed|started|began|ended|was\s+built|was\s+founded|appeared|existed)?\s*"
    r"(?P<neg>(?:did\s+not|was\s+not|not|never)\s+)?(?P<prep>before|after|preceded|precedes|followed|follows)\s+"
    r"(?P<target>[^.,;!?]+)",
    re.IGNORECASE,
)
_ANAPHORIC_ELLIPTICAL_COMP_RE = re.compile(
    r"(?:^|\b)(?:it|this|that|they)\s+(?:is|was|are|were)\s+(?P<neg>(?:not|never)\s+)?"
    r"(?:much|far|significantly|slightly|considerably|even)?\s*"
    r"(?P<comp>larger|bigger|wider|broader|taller|longer|greater|higher|more|older|earlier|"
    r"smaller|tinier|narrower|shorter|less|fewer|lower|newer|later)\b",
    re.IGNORECASE,
)
_TREND_CLAUSE_RE = re.compile(
    r"(?P<subj>[^.,;!?]*?)\b(?P<neg>(?:did\s+not|didn't|does\s+not|doesn't|has\s+not|hasn't|have\s+not|not|never)\s+)?"
    r"(?P<verb>increased|rose|grew|raised|expanded|surged|jumped|decreased|fell|dropped|declined|shrank|reduced|lowered)\b"
    r"(?P<tail>[^.,;!?]*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ComparativeRelation:
    """Directional comparative or trend relation extracted from a claim or clause."""

    axis: Literal["size_magnitude", "trend_change", "temporal_order"]
    subject_tokens: frozenset[str]
    target_tokens: frozenset[str]
    direction: Literal[1, -1]
    property_group: str
    is_unary_baseline: bool
    raw_clause: str


@dataclass(frozen=True)
class _AnnotatedClause:
    """Clause tagged with discourse provenance and claim-rebuttal state."""

    index: int
    text: str
    stripped_text: str
    attribution_status: Literal[
        "author_assertion",
        "author_conclusion_rebuttal",
        "author_endorsement",
        "quoted_or_attributed",
        "question_or_hypothetical",
    ]
    provenance_label: str
    is_contrast: bool
    matches_claim_topic: bool
    superseded: bool = False


def _detect_property_group(text: str) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    for w in words:
        if w in _PROPERTY_GROUP_MAP:
            return _PROPERTY_GROUP_MAP[w]
    return "general"


def _properties_compatible(prop_a: str, prop_b: str) -> bool:
    if prop_a == "general" or prop_b == "general":
        return True
    return prop_a == prop_b


def _clean_entity_side(raw: str, *, strip_intro: bool = False) -> tuple[frozenset[str], str]:
    text = raw.strip()
    if strip_intro:
        text = _CONTRAST_DISCOURSE_RE.sub("", text).strip()
        text = _INTRO_REPORT_STRIP_RE.sub("", text).strip()
    prop = _detect_property_group(text)
    cleaned = re.sub(r"'s\b|’s\b", "", text.lower())
    tokens = re.findall(r"[a-z0-9]{2,}", cleaned)
    entity_toks = frozenset(
        tok
        for tok in tokens
        if tok not in _ENTITY_STOPWORDS and tok not in _PROPERTY_GROUP_MAP
    )
    return entity_toks, prop


def _comp_word_axis_dir(comp_word: str) -> tuple[Literal["size_magnitude", "temporal_order"], Literal[1, -1]]:
    w = comp_word.lower()
    if w in _TEMP_COMP_POS:
        return "temporal_order", 1
    if w in _TEMP_COMP_NEG:
        return "temporal_order", -1
    if w in _SIZE_COMP_POS:
        return "size_magnitude", 1
    return "size_magnitude", -1


def _is_baseline_or_threshold_target(target_raw: str, target_tokens: frozenset[str]) -> bool:
    t = target_raw.strip()
    if not t:
        return True
    if _BASELINE_TARGET_RE.search(t):
        return True
    if re.match(r"^\d", t):
        return True
    if not target_tokens:
        return True
    return False


def _extract_comparative_relations(
    clause_text: str,
    *,
    anchor: ComparativeRelation | None = None,
) -> list[ComparativeRelation]:
    """Extract directional comparative relations from a clause while preserving subject, property, direction, and target."""
    cleaned_clause = _CONTRAST_DISCOURSE_RE.sub("", clause_text).strip()
    cleaned_clause = _INTRO_REPORT_STRIP_RE.sub("", cleaned_clause).strip()
    if not cleaned_clause:
        return []

    relations: list[ComparativeRelation] = []

    # 1. Proportion / percentage of target (e.g. "The Moon is about 27% of Earth's diameter")
    m_pct = _PCT_OF_TARGET_RE.search(cleaned_clause)
    if m_pct:
        pct = float(m_pct.group("pct"))
        if pct != 100.0:
            subj_toks, subj_prop = _clean_entity_side(m_pct.group("subj"), strip_intro=True)
            targ_toks, targ_prop = _clean_entity_side(m_pct.group("target"))
            prop = targ_prop if targ_prop != "general" else subj_prop
            raw_dir: Literal[1, -1] = -1 if pct < 100.0 else 1
            if m_pct.group("neg"):
                raw_dir = -1 if raw_dir == 1 else 1
            if subj_toks and targ_toks and subj_toks != targ_toks:
                relations.append(
                    ComparativeRelation(
                        axis="size_magnitude",
                        subject_tokens=subj_toks,
                        target_tokens=targ_toks,
                        direction=raw_dir,
                        property_group=prop,
                        is_unary_baseline=False,
                        raw_clause=clause_text,
                    )
                )
                return relations

    # 2. Verbal fraction of target (e.g. "a quarter of Earth's diameter")
    m_frac = _FRACTION_OF_TARGET_RE.search(cleaned_clause)
    if m_frac:
        subj_toks, subj_prop = _clean_entity_side(m_frac.group("subj"), strip_intro=True)
        targ_toks, targ_prop = _clean_entity_side(m_frac.group("target"))
        prop = targ_prop if targ_prop != "general" else subj_prop
        raw_dir = 1 if m_frac.group("neg") else -1
        if subj_toks and targ_toks and subj_toks != targ_toks:
            relations.append(
                ComparativeRelation(
                    axis="size_magnitude",
                    subject_tokens=subj_toks,
                    target_tokens=targ_toks,
                    direction=raw_dir,
                    property_group=prop,
                    is_unary_baseline=False,
                    raw_clause=clause_text,
                )
            )
            return relations

    # 3. "is not as <adj> as <target>"
    m_not_as = _NOT_AS_ADJ_AS_RE.search(cleaned_clause)
    if m_not_as:
        adj = m_not_as.group("adj").lower()
        axis: Literal["size_magnitude", "temporal_order"] = (
            "temporal_order" if adj == "old" else "size_magnitude"
        )
        prop = "mass" if adj in {"heavy", "massive"} else ("age" if adj == "old" else "general")
        subj_toks, _ = _clean_entity_side(m_not_as.group("subj"), strip_intro=True)
        targ_toks, targ_prop = _clean_entity_side(m_not_as.group("target"))
        if targ_prop != "general":
            prop = targ_prop
        if subj_toks and targ_toks:
            relations.append(
                ComparativeRelation(
                    axis=axis,
                    subject_tokens=subj_toks,
                    target_tokens=targ_toks,
                    direction=-1,
                    property_group=prop,
                    is_unary_baseline=False,
                    raw_clause=clause_text,
                )
            )
            return relations

    # 4. "has a <comp> <prop> than <target>"
    m_has_comp = _HAS_COMP_PROP_THAN_RE.search(cleaned_clause)
    if m_has_comp:
        axis, comp_dir = _comp_word_axis_dir(m_has_comp.group("comp"))
        if m_has_comp.group("neg"):
            comp_dir = -1 if comp_dir == 1 else 1
        subj_toks, _ = _clean_entity_side(m_has_comp.group("subj"), strip_intro=True)
        prop = _detect_property_group(m_has_comp.group("prop"))
        targ_raw = m_has_comp.group("target")
        targ_toks, targ_prop = _clean_entity_side(targ_raw)
        if prop == "general" and targ_prop != "general":
            prop = targ_prop
        is_unary = _is_baseline_or_threshold_target(targ_raw, targ_toks)
        if subj_toks:
            relations.append(
                ComparativeRelation(
                    axis="trend_change" if is_unary and axis == "size_magnitude" else axis,
                    subject_tokens=subj_toks,
                    target_tokens=frozenset() if is_unary else targ_toks,
                    direction=comp_dir,
                    property_group=prop,
                    is_unary_baseline=is_unary,
                    raw_clause=clause_text,
                )
            )
            return relations

    # 5. Copula comparative "<subj> is <comp> than <target>"
    m_cop = _COPULA_COMP_THAN_RE.search(cleaned_clause)
    if m_cop:
        axis, comp_dir = _comp_word_axis_dir(m_cop.group("comp"))
        if m_cop.group("neg"):
            comp_dir = -1 if comp_dir == 1 else 1
        subj_toks, subj_prop = _clean_entity_side(m_cop.group("subj"), strip_intro=True)
        targ_raw = m_cop.group("target")
        targ_toks, targ_prop = _clean_entity_side(targ_raw)
        prop = subj_prop if subj_prop != "general" else targ_prop
        is_unary = _is_baseline_or_threshold_target(targ_raw, targ_toks)
        if subj_toks:
            relations.append(
                ComparativeRelation(
                    axis="trend_change" if is_unary and axis == "size_magnitude" else axis,
                    subject_tokens=subj_toks,
                    target_tokens=frozenset() if is_unary else targ_toks,
                    direction=comp_dir,
                    property_group=prop,
                    is_unary_baseline=is_unary,
                    raw_clause=clause_text,
                )
            )
            return relations

    # 6. Direct comparative verbs ("exceeds", "falls below")
    m_verb = _COMP_VERB_RE.search(cleaned_clause)
    if m_verb:
        v = m_verb.group("verb").lower()
        comp_dir = 1 if v.startswith(("exceed", "surpass", "outnumber")) else -1
        if m_verb.group("neg"):
            comp_dir = -1 if comp_dir == 1 else 1
        subj_toks, subj_prop = _clean_entity_side(m_verb.group("subj"), strip_intro=True)
        targ_raw = m_verb.group("target")
        targ_toks, targ_prop = _clean_entity_side(targ_raw)
        prop = subj_prop if subj_prop != "general" else targ_prop
        is_unary = _is_baseline_or_threshold_target(targ_raw, targ_toks)
        if subj_toks:
            relations.append(
                ComparativeRelation(
                    axis="trend_change" if is_unary else "size_magnitude",
                    subject_tokens=subj_toks,
                    target_tokens=frozenset() if is_unary else targ_toks,
                    direction=comp_dir,
                    property_group=prop,
                    is_unary_baseline=is_unary,
                    raw_clause=clause_text,
                )
            )
            return relations

    # 7. Unary trend change ("The number of cases decreased compared with last year")
    m_trend = _TREND_CLAUSE_RE.search(cleaned_clause)
    if m_trend:
        v = m_trend.group("verb").lower()
        t_dir: Literal[1, -1] = 1 if v in {"increased", "rose", "grew", "raised", "expanded", "surged", "jumped"} else -1
        if m_trend.group("neg"):
            t_dir = -1 if t_dir == 1 else 1
        subj_toks, subj_prop = _clean_entity_side(m_trend.group("subj"), strip_intro=True)
        tail_toks, tail_prop = _clean_entity_side(m_trend.group("tail"))
        combined_subj = subj_toks or tail_toks
        prop = subj_prop if subj_prop != "general" else tail_prop
        if combined_subj:
            relations.append(
                ComparativeRelation(
                    axis="trend_change",
                    subject_tokens=combined_subj,
                    target_tokens=frozenset(),
                    direction=t_dir,
                    property_group=prop,
                    is_unary_baseline=True,
                    raw_clause=clause_text,
                )
            )
            return relations

    # 8. Temporal ordering ("A happened before/after B")
    m_temp = _TEMPORAL_PREP_RE.search(cleaned_clause)
    if m_temp:
        prep = m_temp.group("prep").lower()
        t_dir = 1 if prep in {"before", "preceded", "precedes"} else -1
        if m_temp.group("neg"):
            t_dir = -1 if t_dir == 1 else 1
        subj_toks, _ = _clean_entity_side(m_temp.group("subj"), strip_intro=True)
        targ_raw = m_temp.group("target")
        targ_toks, _ = _clean_entity_side(targ_raw)
        if subj_toks and targ_toks and not _is_baseline_or_threshold_target(targ_raw, targ_toks):
            relations.append(
                ComparativeRelation(
                    axis="temporal_order",
                    subject_tokens=subj_toks,
                    target_tokens=targ_toks,
                    direction=t_dir,
                    property_group="age",
                    is_unary_baseline=False,
                    raw_clause=clause_text,
                )
            )
            return relations

    # 9. Anaphoric elliptical comparative ("measurements show it is much smaller")
    if anchor is not None and not anchor.is_unary_baseline:
        m_ell = _ANAPHORIC_ELLIPTICAL_COMP_RE.search(cleaned_clause)
        if m_ell:
            axis, comp_dir = _comp_word_axis_dir(m_ell.group("comp"))
            if m_ell.group("neg"):
                comp_dir = -1 if comp_dir == 1 else 1
            if axis == anchor.axis:
                relations.append(
                    ComparativeRelation(
                        axis=axis,
                        subject_tokens=anchor.subject_tokens,
                        target_tokens=anchor.target_tokens,
                        direction=comp_dir,
                        property_group=anchor.property_group,
                        is_unary_baseline=False,
                        raw_clause=clause_text,
                    )
                )

    return relations


def _tokens_match_entity(a: frozenset[str], b: frozenset[str]) -> bool:
    if not a or not b:
        return False
    shared = a & b
    if not shared:
        return False
    # Every token of the smaller entity phrase must appear in the other entity phrase
    smaller_len = min(len(a), len(b))
    return len(shared) >= smaller_len


def _compare_comparative_relations(
    claim_rel: ComparativeRelation,
    ev_rel: ComparativeRelation,
) -> tuple[Literal["ALIGNED", "CONFLICTING"], str] | None:
    """Compare claim vs evidence directional relations without falsely swapping unmatched targets."""
    if not _properties_compatible(claim_rel.property_group, ev_rel.property_group):
        return None

    # Unary baseline / trend comparisons (same topic, no second swapped entity)
    if claim_rel.is_unary_baseline or ev_rel.is_unary_baseline:
        if not (claim_rel.is_unary_baseline and ev_rel.is_unary_baseline):
            return None
        shared_subj = claim_rel.subject_tokens & ev_rel.subject_tokens
        if not shared_subj:
            return None
        if claim_rel.axis != ev_rel.axis and not (
            {claim_rel.axis, ev_rel.axis} <= {"size_magnitude", "trend_change"}
        ):
            return None
        if claim_rel.direction == ev_rel.direction:
            return "ALIGNED", "comparative direction matches claimed baseline trend"
        return "CONFLICTING", "comparative direction opposes claimed baseline trend"

    # Two-entity comparisons must share the exact same axis
    if claim_rel.axis != ev_rel.axis:
        return None

    same_order = (
        _tokens_match_entity(claim_rel.subject_tokens, ev_rel.subject_tokens)
        and _tokens_match_entity(claim_rel.target_tokens, ev_rel.target_tokens)
    )
    swapped_order = (
        not same_order
        and _tokens_match_entity(claim_rel.subject_tokens, ev_rel.target_tokens)
        and _tokens_match_entity(claim_rel.target_tokens, ev_rel.subject_tokens)
    )

    if same_order:
        if claim_rel.direction == ev_rel.direction:
            return "ALIGNED", "comparative direction and subject/target match the claim"
        return "CONFLICTING", "comparative direction conflicts with the claim for the same subject and target"

    if swapped_order:
        # A < B  <==>  B > A
        if claim_rel.direction == -ev_rel.direction:
            return (
                "ALIGNED",
                "inverse comparative with swapped subject and reference target is equivalent to the claim",
            )
        return (
            "CONFLICTING",
            "comparative with swapped subject and reference target maintains the same inequality, contradicting the claim",
        )

    return None


def _is_quoted_clause(clause: str) -> bool:
    s = re.sub(r"^(?:[A-Za-z0-9\s._/-]{0,30}>\s*)+", "", clause.strip()).strip()
    if (s.startswith(('"', "“", "'")) and s.endswith(('"', "”", "'"))):
        return True
    lower = s.lower()
    if ('"' in s or "“" in s or "'" in s) and any(
        cue in lower for cue in ("claimed", "said", "wrote", "rumor", "rumour", "viral post", "some people")
    ):
        return True
    return False


def _has_clause_explicit_disagreement(clause_lower: str) -> bool:
    if any(guard in clause_lower for guard in _SAFE_NEGATIVE_REF_GUARD):
        return False
    m_deictic = _DEICTIC_CLAIM_VERDICT_RE.search(clause_lower)
    if m_deictic and m_deictic.group("verdict").lower() in {
        "false",
        "untrue",
        "incorrect",
        "wrong",
        "inaccurate",
        "a myth",
        "debunked",
    }:
        return True
    return any(p in clause_lower for p in _EXPLICIT_DISAGREEMENT_PHRASES) or any(
        c in clause_lower for c in _REFUTATION_CUES
    )


def _has_clause_explicit_agreement(clause_lower: str) -> bool:
    if _has_direct_predicate_negation(clause_lower):
        return False
    m_deictic = _DEICTIC_CLAIM_VERDICT_RE.search(clause_lower)
    if m_deictic and m_deictic.group("verdict").lower() in {
        "true",
        "correct",
        "accurate",
        "confirmed",
    }:
        return True
    return any(p in clause_lower for p in _EXPLICIT_AGREEMENT_PHRASES)


def _annotate_declarative_clauses(
    declarative_clauses: list[str],
    claim_tokens: set[str],
    claim_dates: list[ParsedDate],
    claim_comparatives: list[ComparativeRelation],
    *,
    heading_or_title_matches_claim: bool = False,
) -> list[_AnnotatedClause]:
    """Annotate clauses with attribution status, resolving contrast rebuttals over quoted/initial premises."""
    clauses: list[_AnnotatedClause] = []
    for idx, raw_text in enumerate(declarative_clauses):
        is_contrast = bool(_CONTRAST_DISCOURSE_RE.match(raw_text))
        stripped = _CONTRAST_DISCOURSE_RE.sub("", raw_text).strip()
        stripped = _SECTION_LABEL_RE.sub("", stripped).strip()
        stripped_lower = stripped.lower()
        c_tokens = _content_tokens(raw_text)
        c_shared = claim_tokens & c_tokens
        matches_topic = len(c_shared) >= 2 or (
            bool(claim_dates)
            and any(d.matches(cd) for d in _extract_dates(raw_text) for cd in claim_dates)
        )
        # Anaphoric contrast clause ("but it is far too narrow ... to be seen") inherits subject tokens from prev clause
        if not matches_topic and is_contrast and idx > 0 and re.match(r"^(?:it|they|this|that)\b", stripped_lower):
            prev_shared = claim_tokens & _content_tokens(declarative_clauses[idx - 1])
            combined_shared = prev_shared | c_shared
            if len(combined_shared) >= 2:
                matches_topic = True
        if not matches_topic and claim_comparatives:
            clause_rels = _extract_comparative_relations(raw_text)
            if clause_rels:
                matches_topic = True

        status: Literal[
            "author_assertion",
            "author_conclusion_rebuttal",
            "author_endorsement",
            "quoted_or_attributed",
            "question_or_hypothetical",
        ] = "author_assertion"
        prov_label = "author assertion"

        if raw_text.strip().endswith("?") or any(
            stripped_lower.startswith(prefix) for prefix in _HYPOTHETICAL_PREFIXES
        ):
            status = "question_or_hypothetical"
            prov_label = "question/hypothetical framing"
        else:
            m_wrap = _WRAPPER_VERDICT_RE.match(stripped)
            if m_wrap:
                neg = bool(m_wrap.group("neg"))
                verdict_tok = m_wrap.group("verdict").lower()
                positive_verdicts = {"correct", "true", "accurate", "verified", "confirmed", "valid"}
                if verdict_tok in positive_verdicts:
                    if not neg:
                        status = "author_endorsement"
                        prov_label = "author endorsement"
                    else:
                        status = "author_conclusion_rebuttal"
                        prov_label = "author conclusion/rebuttal"
                else:
                    if not neg:
                        status = "author_conclusion_rebuttal"
                        prov_label = "author conclusion/rebuttal"
                    else:
                        status = "author_assertion"
                        prov_label = "author assertion"
            elif _HISTORICAL_BELIEF_RE.search(stripped):
                status = "quoted_or_attributed"
                prov_label = "historical/attributed belief"
            elif (
                any(stripped_lower.startswith(prefix) for prefix in _ATTRIBUTION_PREFIXES)
                or _is_quoted_clause(stripped)
                or bool(_MID_CLAUSE_ATTRIBUTION_RE.search(stripped))
            ):
                status = "quoted_or_attributed"
                prov_label = "quoted/attributed framing"
            elif is_contrast and (
                _has_clause_explicit_disagreement(stripped_lower)
                or _has_direct_predicate_negation(stripped_lower)
            ):
                if not _BALANCING_CONTRAST_RE.match(raw_text):
                    status = "author_conclusion_rebuttal"
                    prov_label = "author conclusion/rebuttal"

        clauses.append(
            _AnnotatedClause(
                index=idx,
                text=raw_text,
                stripped_text=stripped,
                attribution_status=status,
                provenance_label=prov_label,
                is_contrast=is_contrast,
                matches_claim_topic=matches_topic,
                superseded=False,
            )
        )

    # Pass 2: link anaphoric/contrast rebuttals or endorsements to immediately preceding premises
    mutable = list(clauses)
    for i, cur in enumerate(mutable):
        cur_lower = cur.stripped_text.lower()
        is_balancing = bool(_BALANCING_CONTRAST_RE.match(cur.text))
        is_short_neg_verdict = bool(
            re.fullmatch(
                r"(?:false|myth|a\s+myth|untrue|incorrect|wrong|no|verdict:\s*false|"
                r"short\s+answer:\s*(?:no|false))[.!]?",
                cur_lower,
            )
        )
        is_short_pos_verdict = bool(
            re.fullmatch(
                r"(?:true|correct|accurate|yes|verdict:\s*true|short\s+answer:\s*(?:yes|true))[.!]?",
                cur_lower,
            )
        )
        is_explicit_disagree = _has_clause_explicit_disagreement(cur_lower) or _has_clause_explicit_disagreement(cur.text.lower()) or is_short_neg_verdict
        is_anaphoric_verdict = bool(
            _ANAPHORIC_VERDICT_RE.match(cur.stripped_text)
            or _DEICTIC_CLAIM_VERDICT_RE.search(cur.stripped_text)
        )
        is_short_verdict = is_short_neg_verdict or is_short_pos_verdict

        is_rebuttal_link = is_explicit_disagree and (
            cur.is_contrast or is_anaphoric_verdict or cur.matches_claim_topic or is_short_neg_verdict
        )
        is_contrast_neg = cur.is_contrast and not is_balancing and (
            _has_direct_predicate_negation(cur_lower)
            or bool(_ANAPHORIC_ELLIPTICAL_COMP_RE.search(cur.stripped_text))
        )
        is_endorse_link = (_has_clause_explicit_agreement(cur_lower) or is_short_pos_verdict) and (
            cur.is_contrast or is_anaphoric_verdict or is_short_pos_verdict
        )

        if is_rebuttal_link or is_contrast_neg or _MODEL_REJECTION_RE.search(cur_lower):
            # Verify referent: either cur overlaps claim OR precedes/follows a claim-matching premise/title
            preceding_indices: list[int] = []
            for j in range(i - 1, max(-1, i - 5), -1):
                prev = mutable[j]
                if prev.matches_claim_topic or prev.attribution_status == "quoted_or_attributed":
                    preceding_indices.append(j)
            following_matches = any(
                mutable[k].matches_claim_topic for k in range(i + 1, min(len(mutable), i + 3))
            )
            has_referent = (
                cur.matches_claim_topic
                or bool(preceding_indices)
                or (i <= 1 and heading_or_title_matches_claim and (is_anaphoric_verdict or is_short_verdict))
                or (following_matches and is_anaphoric_verdict)
            )
            if not has_referent:
                continue

            if _MODEL_REJECTION_RE.search(cur_lower) and not cur.matches_claim_topic and not _has_clause_explicit_disagreement(cur_lower):
                for j in preceding_indices:
                    prev = mutable[j]
                    if prev.attribution_status == "quoted_or_attributed":
                        mutable[j] = _AnnotatedClause(
                            index=prev.index,
                            text=prev.text,
                            stripped_text=prev.stripped_text,
                            attribution_status=prev.attribution_status,
                            provenance_label=prev.provenance_label,
                            is_contrast=prev.is_contrast,
                            matches_claim_topic=prev.matches_claim_topic,
                            superseded=True,
                        )
                continue

            if not is_balancing or is_explicit_disagree:
                for j in preceding_indices:
                    prev = mutable[j]
                    prev_overlap = len(claim_tokens & _content_tokens(prev.text)) / max(1, len(claim_tokens))
                    if (
                        prev.attribution_status == "quoted_or_attributed"
                        or prev_overlap < 0.45
                        or is_anaphoric_verdict
                        or is_short_verdict
                        or (cur.is_contrast and is_explicit_disagree)
                    ):
                        mutable[j] = _AnnotatedClause(
                            index=prev.index,
                            text=prev.text,
                            stripped_text=prev.stripped_text,
                            attribution_status=prev.attribution_status,
                            provenance_label=prev.provenance_label,
                            is_contrast=prev.is_contrast,
                            matches_claim_topic=prev.matches_claim_topic,
                            superseded=True,
                        )

            mutable[i] = _AnnotatedClause(
                index=cur.index,
                text=cur.text,
                stripped_text=cur.stripped_text,
                attribution_status="author_conclusion_rebuttal",
                provenance_label="author conclusion/rebuttal",
                is_contrast=cur.is_contrast,
                matches_claim_topic=True,
                superseded=False,
            )
            if i + 1 < len(mutable):
                nxt = mutable[i + 1]
                nxt_lower = nxt.stripped_text.lower()
                if re.match(r"^(?:it|they|this|that)\b", nxt_lower) and _has_direct_predicate_negation(nxt_lower):
                    mutable[i + 1] = _AnnotatedClause(
                        index=nxt.index,
                        text=nxt.text,
                        stripped_text=nxt.stripped_text,
                        attribution_status="author_conclusion_rebuttal",
                        provenance_label="author conclusion/rebuttal",
                        is_contrast=nxt.is_contrast,
                        matches_claim_topic=True,
                        superseded=False,
                    )
        elif is_endorse_link:
            for j in range(i - 1, max(-1, i - 3), -1):
                prev = mutable[j]
                if prev.matches_claim_topic or prev.attribution_status == "quoted_or_attributed":
                    mutable[j] = _AnnotatedClause(
                        index=prev.index,
                        text=prev.text,
                        stripped_text=prev.stripped_text,
                        attribution_status=prev.attribution_status,
                        provenance_label=prev.provenance_label,
                        is_contrast=prev.is_contrast,
                        matches_claim_topic=prev.matches_claim_topic,
                        superseded=True,
                    )
            mutable[i] = _AnnotatedClause(
                index=cur.index,
                text=cur.text,
                stripped_text=cur.stripped_text,
                attribution_status="author_endorsement",
                provenance_label="author endorsement",
                is_contrast=cur.is_contrast,
                matches_claim_topic=True,
                superseded=False,
            )

    return mutable


_PROP_ENTITY_NOISE = frozenset(
    _ENTITY_STOPWORDS
    | {
        "once",
        "every",
        "per",
        "each",
        "own",
        "itself",
        "himself",
        "herself",
        "hour",
        "hours",
        "hr",
        "hrs",
        "day",
        "days",
        "minute",
        "minutes",
        "min",
        "mins",
        "second",
        "seconds",
        "sec",
        "secs",
        "year",
        "years",
        "yr",
        "yrs",
        "month",
        "months",
        "week",
        "weeks",
        "daily",
        "annually",
        "yearly",
        "monthly",
        "weekly",
        "hourly",
        "complete",
        "full",
        "rotation",
        "orbit",
        "revolution",
        "elliptical",
        "tilted",
        "axis",
        "one",
        "two",
        "three",
        "apparent",
        "movement",
        "motion",
        "path",
        "sky",
        "across",
        "around",
        "cause",
        "causes",
        "caused",
        "place",
        "actually",
    }
)

_TIME_UNIT_TO_HOURS: dict[str, float] = {
    "second": 1.0 / 3600.0,
    "seconds": 1.0 / 3600.0,
    "sec": 1.0 / 3600.0,
    "secs": 1.0 / 3600.0,
    "minute": 1.0 / 60.0,
    "minutes": 1.0 / 60.0,
    "min": 1.0 / 60.0,
    "mins": 1.0 / 60.0,
    "hour": 1.0,
    "hours": 1.0,
    "hr": 1.0,
    "hrs": 1.0,
    "hourly": 1.0,
    "day": 24.0,
    "days": 24.0,
    "daily": 24.0,
    "week": 168.0,
    "weeks": 168.0,
    "weekly": 168.0,
    "month": 730.0,
    "months": 730.0,
    "monthly": 730.0,
    "year": 8766.0,
    "years": 8766.0,
    "yr": 8766.0,
    "yrs": 8766.0,
    "annually": 8766.0,
    "yearly": 8766.0,
}

_TIME_NUM_UNIT_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>hours?|hrs?|days?|minutes?|mins?|seconds?|secs?|years?|yrs?|months?|weeks?)\b",
    re.IGNORECASE,
)
_WORD_PERIOD_RE = re.compile(r"\b(?P<period>daily|annually|yearly|monthly|weekly|hourly)\b", re.IGNORECASE)
_GEN_MEASUREMENT_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>%|percent|kilometers?|km|miles?|meters?|degrees?|times)\b",
    re.IGNORECASE,
)

_APPARENT_MOTION_OF_RE = re.compile(
    r"\bapparent\s+(?:daily\s+|annual\s+|orbital\s+)?(?:movement|motion|path|orbit)\s+of\s+(?:the\s+)?(?P<subj>[A-Za-z0-9\s'\-]+?)(?:[.,;!?]|$)",
    re.IGNORECASE,
)
_APPEARS_TO_MOVE_RE = re.compile(
    r"(?P<subj>[A-Za-z0-9\s'\-]+?)\b(?:appears?|seem(?:s|ed)?)\s+to\s+(?:move|revolve|orbit|travel|rise|set|circle)\b",
    re.IGNORECASE,
)
_STATIONARY_BODY_RE = re.compile(
    r"(?P<subj>[A-Za-z0-9\s'\-]+?)\b(?:stays?\s+in\s+one\s+place|remains?\s+stationary|is\s+stationary|"
    r"isn['’]t\s+(?:actually\s+)?moving|is\s+not\s+(?:actually\s+)?moving|does\s+not\s+actually\s+move)\b",
    re.IGNORECASE,
)
_REVOLUTION_VERB_RE = re.compile(
    r"(?P<subj>[^.,;!?]*?)\b(?P<neg>(?:did\s+not|didn't|does\s+not|doesn't|do\s+not|don't|is\s+not|isn't|never)\s+)?"
    r"(?P<verb>revolves?|revolving|revolved|orbits?|orbiting|orbited|circles?|circling|"
    r"rotates?\s+around|rotating\s+around)\s+(?:[^.,;!?]{0,75}?\b(?:around|about)\s+)?"
    r"(?:the\s+)?(?P<obj>[A-Za-z0-9\s'\-]+)",
    re.IGNORECASE,
)
_REVOLUTION_NOMINAL_RE = re.compile(
    r"(?P<subj>[^.,;!?]*?)\b(?P<neg>(?:did\s+not|didn't|does\s+not|doesn't|do\s+not|don't|cannot|never)\s+)?"
    r"(?:completes?|completed|complete|takes?|took|take|makes?|made)\s+[^.,;!?]{0,75}?\b"
    r"(?:one\s+|an\s+|a\s+)?(?:orbit|revolution)\s+(?:around|about)\s+(?:the\s+)?(?P<obj>[A-Za-z0-9\s'\-]+)",
    re.IGNORECASE,
)
_ROTATION_VERB_RE = re.compile(
    r"(?P<subj>[^.,;!?]*?)\b(?P<neg>(?:did\s+not|does\s+not|doesn't|is\s+not|isn't|never)\s+)?"
    r"(?:rotates?|rotating|rotated|spins?|spinning|spun|"
    r"(?:goes?|going|went|turns?|turning)\s+(?:around|on)\s+(?:its|an|own)?\s*axis|"
    r"(?:completes?|completed|making|makes?|made|takes?)\s+(?:one\s+|a\s+|its\s+)?(?:full\s+|complete\s+)?rotation|"
    r"axial\s+rotation|rotation\s+(?:around|on)\s+(?:its|an|own)?\s*axis)\b",
    re.IGNORECASE,
)
_LOCATED_IN_RE = re.compile(
    r"(?P<subj>[A-Za-z0-9\s'\-.]{2,70}?)\s+"
    r"(?P<neg>(?:is\s+not|isn't|are\s+not|aren't|was\s+not|wasn't|were\s+not|weren't)\s+)?"
    r"(?:"
    r"(?:(?:is|are|was|were)\s+(?:a\s+[A-Za-z\s-]{2,35}\s+)?)?(?:located|situated|headquartered|based|stands?|standing|positioned|erected|built)\s+(?:(?:on|along|near|at)\s+[^.,;!?]{2,45}\s+)?in\s+|"
    r"(?:is|was)\s+(?:a|an|the)\s+(?:[A-Za-z0-9\s-]{2,45}?\s+)?(?:tower|monument|landmark|palace|museum|building|capital|city|bridge|temple|cathedral|statue|memorial|structure)\s+(?:(?:on|along|near|at)\s+[^.,;!?]{2,45}\s+)?in\s+"
    r")"
    r"(?:the\s+)?(?P<obj>[A-Za-z][A-Za-z0-9\s,'-]{2,55})",
    re.IGNORECASE,
)
_CONTRASTIVE_NOT_TARGET_RE = re.compile(
    r"(?:^|(?:,|–|—|\band)\s*)not\s+(?:only\s+|just\s+|merely\s+)?"
    r"(?:in\s+|for\s+|on\s+|at\s+|against\s+|to\s+)?(?P<negated>[A-Za-z][A-Za-z0-9\s,'-]{2,50})",
    re.IGNORECASE,
)
_GENERIC_SVO_RE = re.compile(
    r"^(?P<subj>[A-Za-z0-9\s'\-]{2,60}?)\s+"
    r"(?P<neg>(?:did\s+not|didn't|does\s+not|doesn't|do\s+not|don't|"
    r"was\s+not|wasn't|were\s+not|weren't|is\s+not|isn't|are\s+not|aren't|"
    r"has\s+not|hasn't|have\s+not|haven't|cannot|can't|never)\s+)?"
    r"(?:(?:can|could|may|might|will|would|should|must)\s+)?"
    r"(?P<verb>[a-z]{3,20})\s+"
    r"(?:(?:the|a|an|all|every|most|some|in|on|at|to|for|with|by|from|around|into|across|about)\s+)*"
    r"(?P<obj>[A-Za-z0-9\s'\-]{2,80})",
    re.IGNORECASE,
)

_COMPOSITION_RE = re.compile(
    r"(?P<subj>[A-Za-z0-9\s'\-.]{2,90}?)\s+"
    r"(?P<neg>(?:does\s+not|doesn't|is\s+not|isn't|are\s+not|aren't|shall\s+not|never)\s+)?"
    r"(?:(?:is|are|shall\s+be)\s+(?:a\s+)?(?:bicameral|unicameral)(?:\s+(?:legislature|body|congress|parliament))?[,\s]*)?"
    r"(?:(?:shall|must|will|may)\s+)?"
    r"(?:consists?\s+of|comprises?|composed\s+of|made\s+up\s+of|divided\s+into|consisting\s+of)\s+"
    r"(?P<obj>[A-Za-z0-9\s,'\-]{2,100})",
    re.IGNORECASE,
)
_ABOLITION_STATE_RE = re.compile(
    r"(?P<subj>[A-Za-z0-9\s'\-.]{2,70}?)\s+"
    r"(?P<neg>(?:has\s+not|hasn't|have\s+not|haven't|did\s+not|didn't|never)\s+)?"
    r"(?:(?:has|have|had|was|were)\s+(?:completely\s+|entirely\s+|totally\s+|effectively\s+)?)?"
    r"(?P<verb>abolished|eliminated|repealed|terminated|disbanded|ended|banned|paid\s+off)\s+"
    r"(?:(?:all|every|any|the|its)\s+)?(?P<obj>[A-Za-z0-9\s,'\-]{2,80})",
    re.IGNORECASE,
)
_ACTIVE_COLLECTION_RE = re.compile(
    r"(?P<subj>[A-Za-z0-9\s'\-.]{2,60}?)\s+"
    r"(?P<neg>(?:does\s+not|doesn't|do\s+not|don't|no\s+longer)\s+)?"
    r"(?:still\s+|currently\s+|annually\s+)?(?:collects?|levies|enforces?|imposes?|assesses?|pays?|remains?\s+in\s+effect|"
    r"(?:is|are)\s+(?:still\s+)?(?:collected|enforced|levied|imposed|in\s+effect|required))\b"
    r"(?:\s+(?:trillions?|billions?|millions?|\$[\d.,]+)?\s*(?:in|of|from)?\s*(?P<obj>[A-Za-z0-9\s,'\-]{2,80}))?",
    re.IGNORECASE,
)
_FINANCIAL_ACTIVE_DEBT_RE = re.compile(
    r"(?<!nonfinancial\s)(?<!household\s)(?<!corporate\s)"
    r"(?P<target>(?:federal\s+)?(?:national|public|gross\s+federal)\s+debt(?:\s+(?:held\s+by\s+the\s+public|outstanding|of\s+the\s+united\s+states))?)\s+"
    r"(?P<neg>(?:is\s+not|does\s+not|no\s+longer)\s+)?"
    r"(?:(?:currently|now|today)\s+)?(?:stands?\s+at|is\s+(?:currently\s+|over\s+|more\s+than\s+|above\s+|approximately\s+)?|exceeds?|total(?:s|ed)?|reached|remains?(?:\s+at)?)\s+"
    r"(?P<amt>\$[\d.,]+(?:\s*(?:trillion|billion|million))?)",
    re.IGNORECASE,
)
_ORDINAL_ROLE_RE = re.compile(
    r"(?P<subj>[A-Za-z][A-Za-z.\s'\-]{2,45}?)\s+"
    r"(?P<neg>(?:was\s+not|wasn't|is\s+not|isn't|never)\s+)?"
    r"(?:is|was|became|served\s+as|elected\s+(?:as\s+)?|inaugurated\s+(?:as\s+)?|sworn\s+in\s+(?:as\s+)?|took\s+office\s+as)\s+the\s+"
    r"(?P<ord>\d+(?:st|nd|rd|th)|"
    + "|".join(sorted(_WRITTEN_ORDINAL_NUMBERS.keys(), key=len, reverse=True))
    + r")\s+(?P<role>[A-Za-z0-9\s'\-]{2,60})",
    re.IGNORECASE,
)
_TERM_DURATION_RE = re.compile(
    r"(?P<subj>[A-Za-z0-9\s'\-.]{2,70}?)\s+"
    r"(?P<neg>(?:is\s+not|was\s+not|shall\s+not)\s+)?"
    r"(?:(?:is|are)\s+elected\s+(?:for|to)\s+(?:a|an)\s+|"
    r"serves?\s+(?:a|for)\s+|"
    r"(?:shall\s+)?hold(?:s|ing)?\s+(?:his|her|the)?\s*office\s+(?:during|for)\s+(?:the\s+)?)"
    rf"(?P<dur>(?:term|tenure)\s+of\s+(?:\d+|{_DURATION_WORDS_RE})\s+(?:years?|months?)|"
    rf"(?:\d+|{_DURATION_WORDS_RE})\s*[-\s]\s*(?:year|yr|month)s?(?:\s+term)?)",
    re.IGNORECASE,
)

_TRIVIAL_GENERIC_VERBS = frozenset(
    {"is", "are", "was", "were", "be", "been", "has", "have", "had", "say", "says", "said", "can", "may", "will", "would"}
)
_ASYMMETRIC_GENERIC_VERBS = frozenset(
    {"cause", "prevent", "kill", "produce", "emit", "absorb", "orbit", "revolve", "pump", "contain", "precede", "follow", "create", "destroy"}
)


@dataclass(frozen=True)
class BoundMeasurement:
    """Numeric measurement bound to its canonical physical unit or time period."""

    value: float
    unit: str
    normalized_hours: float | None
    raw_text: str


@dataclass(frozen=True)
class ClauseProposition:
    """Structured subject-predicate-object proposition with polarity and bound measurement."""

    subject_tokens: frozenset[str]
    predicate_type: Literal[
        "revolution_orbit",
        "axial_rotation",
        "apparent_motion",
        "located_in",
        "composition",
        "abolished_state",
        "active_state",
        "ordinal_role",
        "term_duration",
        "generic_transitive",
    ]
    predicate_tokens: frozenset[str]
    object_tokens: frozenset[str]
    is_negated: bool
    is_apparent: bool
    measurement: BoundMeasurement | None
    raw_clause: str
    ordinal_value: int | None = None
    ordinal_dimension: str = "overall_succession"
    duration_years: float | None = None


_PRONOUN_OR_RELATIVE_TOKENS = frozenset(
    {"which", "who", "whom", "whose", "it", "he", "she", "they", "them", "all", "every", "both", "each"}
)
_GENERIC_ORG_NOUNS = frozenset(
    {
        "organization",
        "organisation",
        "council",
        "institute",
        "society",
        "association",
        "committee",
        "agency",
        "foundation",
        "center",
        "centre",
        "group",
        "company",
        "corporation",
        "department",
        "ministry",
        "board",
        "commission",
        "scientific",
        "research",
        "national",
        "international",
        "federal",
        "government",
        "united",
        "states",
        "president",
        "congress",
    }
)
_NAMED_SPAN_CUE_RE = re.compile(
    r"\b(?:named|called|titled|known\s+as)\s+(?P<ent>[A-Z][A-Za-z0-9'&.-]+(?:\s+[A-Z][A-Za-z0-9'&.-]+){0,5})"
)
_MULTI_WORD_PROPER_RE = re.compile(
    r"\b(?!(?:The|An|A|In|On|At|By|For|From|As|Of|All|Every|Some|Many|Most|No|None|If|While|Although)\b)"
    r"(?P<ent>[A-Z][A-Za-z0-9'-]{2,}(?:\s+(?:of|the|and|for|in)?\s*[A-Z][A-Za-z0-9'-]{2,}){1,4})"
)
_NON_DISTINCT_PROPER_STARTERS = frozenset(
    {
        "the",
        "earth",
        "sun",
        "moon",
        "mars",
        "pacific",
        "ocean",
        "atlantic",
        "indian",
        "antibiotics",
        "water",
        "united",
        "states",
        "congress",
        "senate",
        "house",
        "representatives",
        "constitution",
        "president",
        "federal",
        "minimum",
        "wage",
        "income",
        "tax",
        "national",
        "debt",
        "british",
        "rule",
        "india",
        "germany",
        "berlin",
        "paris",
        "france",
    }
)


@dataclass(frozen=True)
class NamedSubjectAnchor:
    """Distinguishes specific named entities from generic topic keywords for D01 alignment."""

    raw_name: str
    all_tokens: frozenset[str]
    distinct_tokens: frozenset[str]


def _expand_entity_aliases(tokens: set[str] | frozenset[str]) -> set[str]:
    expanded = set(tokens)
    if {"us", "u.s.", "usa"} & expanded:
        expanded.update({"united", "states", "us", "usa"})
    if {"united", "states"} <= expanded:
        expanded.update({"us", "usa"})
    if {"uk", "u.k."} & expanded:
        expanded.update({"united", "kingdom", "uk"})
    return expanded


def _extract_named_subject_anchors(claim_text: str) -> list[NamedSubjectAnchor]:
    """Identify specific named organizations, people, or landmarks in a claim."""
    anchors: list[NamedSubjectAnchor] = []
    seen: set[str] = set()

    for m in _NAMED_SPAN_CUE_RE.finditer(claim_text):
        ent = m.group("ent").strip(" .,;:\"'")
        toks = frozenset(re.findall(r"[a-z0-9]{2,}", ent.lower())) - _ENTITY_STOPWORDS
        if not toks:
            continue
        distinct = frozenset(t for t in toks if t not in _GENERIC_ORG_NOUNS)
        key = " ".join(sorted(toks))
        if key not in seen:
            seen.add(key)
            anchors.append(
                NamedSubjectAnchor(raw_name=ent, all_tokens=toks, distinct_tokens=distinct or toks)
            )

    if anchors:
        return anchors

    # Detect multi-word proper-noun subject entities before the main verb (e.g. "Zorvex Scientific Council", "Eiffel Tower", "Barack Obama")
    for m in _MULTI_WORD_PROPER_RE.finditer(claim_text):
        ent = m.group("ent").strip(" .,;:\"'")
        toks = frozenset(re.findall(r"[a-z0-9]{2,}", ent.lower())) - _ENTITY_STOPWORDS
        if len(toks) < 2:
            continue
        if toks <= _NON_DISTINCT_PROPER_STARTERS and not ({"eiffel", "tower"} <= toks or {"barack", "obama"} <= toks):
            continue
        distinct = frozenset(t for t in toks if t not in _GENERIC_ORG_NOUNS)
        if not distinct:
            continue
        key = " ".join(sorted(toks))
        if key not in seen:
            seen.add(key)
            anchors.append(
                NamedSubjectAnchor(raw_name=ent, all_tokens=toks, distinct_tokens=distinct)
            )
    return anchors


def _evidence_matches_named_anchors(
    anchors: list[NamedSubjectAnchor],
    evidence_text: str,
) -> bool:
    """Return True if evidence mentions the specific named entity (or clear surname/distinct core token)."""
    if not anchors:
        return True
    ev_tokens = _expand_entity_aliases(re.findall(r"[a-z0-9]{2,}", evidence_text.lower()))
    for anchor in anchors:
        # Require at least one distinguishing core token (e.g. 'zorvex' or 'obama' or 'eiffel')
        core_hits = anchor.distinct_tokens & ev_tokens
        if not core_hits:
            return False
        if len(anchor.distinct_tokens) >= 2 and len(core_hits) < 1:
            return False
    return True


def _prop_entity_tokens(raw: str) -> frozenset[str]:
    text = raw.strip()
    text = _CONTRAST_DISCOURSE_RE.sub("", text).strip()
    text = _SECTION_LABEL_RE.sub("", text).strip()
    text = _INTRO_REPORT_STRIP_RE.sub("", text).strip()
    # Strip appositive parenthetical phrases ("Earth is one of the planets" -> "Earth")
    text = re.sub(
        r"\b(?:is|are|was|were)\s+(?:one\s+of\s+the\s+planets|the\s+\w+\s+planet(?:\s+from\s+the\s+\w+)?)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Strip leading prepositional time phrases like "In 365 days, 5 hours, the Earth"
    text = re.sub(
        r"^(?:in|after|during|every|approximately|about)\s+[^,]{1,45},\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"'s\b|’s\b", "", text.lower())
    tokens = re.findall(r"[a-z0-9]{2,}", cleaned)
    return frozenset(
        tok
        for tok in tokens
        if tok not in _PROP_ENTITY_NOISE and tok not in _PRONOUN_OR_RELATIVE_TOKENS
    )


def _normalize_verb_stem(verb: str) -> str:
    v = verb.lower()
    if len(v) > 4 and v.endswith("ies"):
        return v[:-3] + "y"
    if len(v) > 4 and v.endswith("es") and not v.endswith(("ses", "xes", "zes", "ches", "shes")):
        return v[:-1] if v[:-1] in _ASYMMETRIC_GENERIC_VERBS else v[:-2]
    if len(v) > 4 and v.endswith("s") and not v.endswith("ss"):
        return v[:-1]
    if len(v) > 5 and v.endswith("ed"):
        return v[:-1] if (v[:-1].endswith("e") and v[:-1] in _ASYMMETRIC_GENERIC_VERBS) else v[:-2]
    if len(v) > 5 and v.endswith("ing"):
        return v[:-3]
    return v


def _extract_bound_measurement(text: str) -> BoundMeasurement | None:
    """Extract bound time-period or physical unit measurement while excluding dates and IDs."""
    scrubbed = _normalize_scraped_text(text)
    scrubbed = _ISO_DATE_RE.sub(" ", scrubbed)
    scrubbed = _MDY_DATE_RE.sub(" ", scrubbed)
    scrubbed = _DMY_DATE_RE.sub(" ", scrubbed)
    scrubbed = _MY_DATE_RE.sub(" ", scrubbed)
    scrubbed = _YEAR_RE.sub(" ", scrubbed)
    scrubbed = _HYPHENATED_OR_CODE_ID_RE.sub(" ", scrubbed)
    scrubbed = _ORDINAL_TOKEN_RE.sub(" ", scrubbed)

    time_matches = list(_TIME_NUM_UNIT_RE.finditer(scrubbed))
    if time_matches:
        # Sum only contiguous compound time parts (e.g. "365 days, 6 hours and 9 minutes"),
        # never summing across alternative restatements like ", or 365.25 days".
        grouped: list[re.Match[str]] = [time_matches[0]]
        for nxt in time_matches[1:]:
            gap = scrubbed[grouped[-1].end() : nxt.start()].strip().lower()
            if gap in {"", ",", "and", ", and"}:
                grouped.append(nxt)
            else:
                break
        total_hours = 0.0
        for m in grouped:
            val = float(m.group("num"))
            unit_key = m.group("unit").lower()
            total_hours += val * _TIME_UNIT_TO_HOURS.get(unit_key, 1.0)
        return BoundMeasurement(
            value=total_hours,
            unit="time",
            normalized_hours=total_hours,
            raw_text=", ".join(m.group(0) for m in grouped),
        )

    m_word = _WORD_PERIOD_RE.search(scrubbed)
    if m_word:
        word_u = m_word.group("period").lower()
        hrs = _TIME_UNIT_TO_HOURS[word_u]
        return BoundMeasurement(
            value=hrs,
            unit="time",
            normalized_hours=hrs,
            raw_text=m_word.group(0),
        )

    m_gen = _GEN_MEASUREMENT_RE.search(scrubbed)
    if m_gen:
        u = m_gen.group("unit").lower()
        norm_u = "percent" if u in {"%", "percent"} else u.rstrip("s")
        return BoundMeasurement(
            value=float(m_gen.group("num")),
            unit=norm_u,
            normalized_hours=None,
            raw_text=m_gen.group(0),
        )
    return None


def _measurements_compatible(m1: BoundMeasurement, m2: BoundMeasurement, tolerance: float = 0.05) -> bool:
    if m1.normalized_hours is not None and m2.normalized_hours is not None:
        denom = max(m1.normalized_hours, m2.normalized_hours, 1e-9)
        return abs(m1.normalized_hours - m2.normalized_hours) / denom <= tolerance
    if m1.unit != m2.unit:
        return False
    denom = max(abs(m1.value), abs(m2.value), 1e-9)
    return abs(m1.value - m2.value) / denom <= tolerance


def _clean_object_tail(raw_obj: str) -> frozenset[str]:
    # Stop object phrase before trailing frequency/time/adverbial/contrastive phrases
    cut = re.split(
        r"\b(?:once|every|approximately|roughly|about|around|in\s+an|in\s+a|leading|each|for|with|when|while|whereas)\b",
        raw_obj,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return _prop_entity_tokens(cut)


def _extract_clause_propositions(
    clause_text: str,
    *,
    anchor_subject: frozenset[str] = frozenset(),
    anchor_object: frozenset[str] = frozenset(),
) -> list[ClauseProposition]:
    """Extract structured subject-predicate-object relations and bound measurements from a clause."""
    cleaned = _CONTRAST_DISCOURSE_RE.sub("", clause_text).strip()
    cleaned = _SECTION_LABEL_RE.sub("", cleaned).strip()
    cleaned = _INTRO_REPORT_STRIP_RE.sub("", cleaned).strip()
    if not cleaned:
        return []

    meas = _extract_bound_measurement(cleaned)
    # Protect decimal points (e.g. '365.25') so sentence-boundary [^.,;!?] spans cross decimals cleanly
    cleaned = re.sub(r"(\d)\.(\d)", r"\1DECIMAL_DOT\2", cleaned)
    clause_neg = _has_direct_predicate_negation(cleaned.lower())
    props: list[ClauseProposition] = []

    # 1. Apparent motion expressions ("apparent daily movement of the Sun", "Sun appears to move")
    m_app_of = _APPARENT_MOTION_OF_RE.search(cleaned)
    m_app_verb = _APPEARS_TO_MOVE_RE.search(cleaned)
    if m_app_of or m_app_verb:
        raw_subj = m_app_of.group("subj") if m_app_of else m_app_verb.group("subj")
        # Separate embedded apparent-motion clause from causal wrapper ("... is not why the Sun appears to move")
        sub_clause_split = re.split(
            r"\b(?:is\s+not\s+(?:why|how)|not\s+(?:why|how)|why|how|that|because)\b",
            raw_subj,
            flags=re.IGNORECASE,
        )
        local_subj_str = sub_clause_split[-1] if len(sub_clause_split) > 1 else raw_subj
        subj_toks = _prop_entity_tokens(local_subj_str)
        # Only negate apparent motion if negation directly modifies the apparent clause itself,
        # not an outer causal denial ("is not why the Sun appears to move").
        app_span_start = m_app_of.start() if m_app_of else max(0, m_app_verb.start() + len(raw_subj) - len(local_subj_str))
        app_neg = _has_direct_predicate_negation(cleaned[app_span_start:].lower())
        if subj_toks:
            props.append(
                ClauseProposition(
                    subject_tokens=subj_toks,
                    predicate_type="apparent_motion",
                    predicate_tokens=frozenset({"apparent", "move"}),
                    object_tokens=frozenset(),
                    is_negated=app_neg,
                    is_apparent=True,
                    measurement=meas,
                    raw_clause=clause_text,
                )
            )
            return props

    # 2. Stationary / explicit non-motion assertions ("the sun stays in one place", "Sun isn't actually moving")
    m_stat = _STATIONARY_BODY_RE.search(cleaned)
    if m_stat:
        subj_toks = _prop_entity_tokens(m_stat.group("subj")) or anchor_subject
        if subj_toks:
            props.append(
                ClauseProposition(
                    subject_tokens=subj_toks,
                    predicate_type="revolution_orbit",
                    predicate_tokens=frozenset({"move", "stationary"}),
                    object_tokens=frozenset(),
                    is_negated=True,
                    is_apparent=False,
                    measurement=None,
                    raw_clause=clause_text,
                )
            )
            return props

    # 3. Revolution / orbital predicates ("X revolves around Y", "X completes one orbit around Y")
    m_rev = _REVOLUTION_NOMINAL_RE.search(cleaned) or _REVOLUTION_VERB_RE.search(cleaned)
    if m_rev:
        raw_subj = m_rev.group("subj")
        raw_obj = m_rev.group("obj")
        core_obj_lower = re.split(
            r"\b(?:once|every|approximately|roughly|about|in\s+an|in\s+a|leading|each|for|with|when)\b",
            raw_obj,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].lower()
        if "axis" not in core_obj_lower and "itself" not in core_obj_lower:
            subj_toks = _prop_entity_tokens(raw_subj) or anchor_subject
            obj_toks = _clean_object_tail(raw_obj) or anchor_object
            if subj_toks and obj_toks and subj_toks != obj_toks:
                props.append(
                    ClauseProposition(
                        subject_tokens=subj_toks,
                        predicate_type="revolution_orbit",
                        predicate_tokens=frozenset({"revolve", "orbit"}),
                        object_tokens=obj_toks,
                        is_negated=bool(m_rev.group("neg")) or clause_neg,
                        is_apparent=False,
                        measurement=meas,
                        raw_clause=clause_text,
                    )
                )
                return props

    # 4. Axial rotation predicates ("X rotates on its axis", "completes one rotation every 24h")
    m_rot = _ROTATION_VERB_RE.search(cleaned)
    if m_rot:
        subj_toks = _prop_entity_tokens(m_rot.group("subj")) or anchor_subject
        # Handle nominalization "Earth's rotation occurs..." when subj before verb was empty/pronoun
        if not subj_toks:
            m_poss = re.search(r"\b([A-Za-z0-9]+)(?:'s|’s)?\s+(?:axial\s+)?rotation\b", cleaned, re.IGNORECASE)
            if m_poss:
                subj_toks = _prop_entity_tokens(m_poss.group(1))
        if subj_toks:
            props.append(
                ClauseProposition(
                    subject_tokens=subj_toks,
                    predicate_type="axial_rotation",
                    predicate_tokens=frozenset({"rotate", "spin"}),
                    object_tokens=frozenset(),
                    is_negated=bool(m_rot.group("neg")) or clause_neg,
                    is_apparent=False,
                    measurement=meas,
                    raw_clause=clause_text,
                )
            )
            return props

    # 4.5 Location predicates ("X is located in Y" or appositive "Eiffel Tower in Paris, France")
    m_loc = _LOCATED_IN_RE.search(cleaned)
    if m_loc:
        subj_toks = _prop_entity_tokens(m_loc.group("subj")) or anchor_subject
        # Keep geographic tokens without cutting at commas
        loc_raw = re.split(
            r"\b(?:not|rather|instead|but|while|although|which|that|for|with)\b",
            m_loc.group("obj"),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        obj_toks = _prop_entity_tokens(loc_raw)
        if subj_toks and obj_toks and subj_toks != obj_toks:
            props.append(
                ClauseProposition(
                    subject_tokens=subj_toks,
                    predicate_type="located_in",
                    predicate_tokens=frozenset({"located"}),
                    object_tokens=obj_toks,
                    is_negated=bool(m_loc.group("neg")) or clause_neg,
                    is_apparent=False,
                    measurement=None,
                    raw_clause=clause_text,
                )
            )
            return props
    else:
        for m_app_loc in re.finditer(
            r"\b(?P<subj>[A-Z][A-Za-z0-9'\-]+(?:\s+(?:of|the|[A-Z][A-Za-z0-9'\-]+)){0,3})\s+in\s+(?:the\s+)?(?P<obj>[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)?(?:\s*,\s*[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)?)?)",
            cleaned,
        ):
            subj_toks = _prop_entity_tokens(m_app_loc.group("subj"))
            loc_raw = re.split(
                r"\b(?:and|not|rather|instead|but|while|although|which|that|for|with)\b",
                m_app_loc.group("obj"),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            obj_toks = _prop_entity_tokens(loc_raw)
            if subj_toks and obj_toks and subj_toks != obj_toks:
                props.append(
                    ClauseProposition(
                        subject_tokens=subj_toks,
                        predicate_type="located_in",
                        predicate_tokens=frozenset({"located"}),
                        object_tokens=obj_toks,
                        is_negated=clause_neg,
                        is_apparent=False,
                        measurement=None,
                        raw_clause=clause_text,
                    )
                )
        if props:
            return props

    # 4.6 Composition / structural membership ("X consists of Y", "bicameral ... consisting of Senate and House")
    m_comp = _COMPOSITION_RE.search(cleaned)
    if m_comp:
        subj_toks = _prop_entity_tokens(m_comp.group("subj")) or anchor_subject
        comp_obj = re.split(
            r"\b(?:which|that|where|while|although|established)\b",
            m_comp.group("obj"),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        obj_toks = _prop_entity_tokens(comp_obj)
        if subj_toks and obj_toks:
            props.append(
                ClauseProposition(
                    subject_tokens=subj_toks,
                    predicate_type="composition",
                    predicate_tokens=frozenset({"consist", "comprise"}),
                    object_tokens=obj_toks,
                    is_negated=bool(m_comp.group("neg")) or clause_neg,
                    is_apparent=False,
                    measurement=None,
                    raw_clause=clause_text,
                )
            )
            return props

    # 4.7 Abolition / elimination vs active ongoing collection/debt/enforcement
    m_debt = _FINANCIAL_ACTIVE_DEBT_RE.search(cleaned)
    if m_debt:
        target_toks = _clean_object_tail(m_debt.group("target"))
        # Skip pre-2000 historical debt references ("In 1835, national debt stood at...")
        hist_years = [int(y) for y in re.findall(r"\b(?:17|18|19)\d{2}\b", cleaned)]
        if target_toks and not (hist_years and max(hist_years) < 2000):
            props.append(
                ClauseProposition(
                    subject_tokens=anchor_subject or frozenset({"united", "states"}),
                    predicate_type="active_state",
                    predicate_tokens=frozenset({"active", "debt"}),
                    object_tokens=target_toks,
                    is_negated=bool(m_debt.group("neg")) or clause_neg,
                    is_apparent=False,
                    measurement=None,
                    raw_clause=clause_text,
                )
            )
            return props

    m_abol = _ABOLITION_STATE_RE.search(cleaned)
    if m_abol:
        subj_toks = _prop_entity_tokens(m_abol.group("subj")) or anchor_subject
        obj_toks = _clean_object_tail(m_abol.group("obj"))
        # Guard: historical pre-2000 elimination events ("In 1835 Andrew Jackson paid off national debt")
        hist_years = [int(y) for y in re.findall(r"\b(?:17|18|19)\d{2}\b", cleaned)]
        if obj_toks:
            props.append(
                ClauseProposition(
                    subject_tokens=subj_toks,
                    predicate_type="abolished_state",
                    predicate_tokens=frozenset({"abolished"}) if not (hist_years and max(hist_years) < 2000 and "debt" in obj_toks) else frozenset({"historical_abolished"}),
                    object_tokens=obj_toks,
                    is_negated=bool(m_abol.group("neg")) or clause_neg,
                    is_apparent=False,
                    measurement=None,
                    raw_clause=clause_text,
                )
            )
            return props

    m_act = _ACTIVE_COLLECTION_RE.search(cleaned)
    if m_act:
        subj_toks = _prop_entity_tokens(m_act.group("subj")) or anchor_subject
        obj_raw = m_act.group("obj") or m_act.group("subj")
        obj_toks = _clean_object_tail(obj_raw)
        if obj_toks:
            props.append(
                ClauseProposition(
                    subject_tokens=subj_toks,
                    predicate_type="active_state",
                    predicate_tokens=frozenset({"active"}),
                    object_tokens=obj_toks,
                    is_negated=bool(m_act.group("neg")) or clause_neg,
                    is_apparent=False,
                    measurement=None,
                    raw_clause=clause_text,
                )
            )
            return props

    # 4.75 Term duration ("President is elected for a four-year term" / "He shall hold his Office during the Term of four Years")
    m_dur = _TERM_DURATION_RE.search(cleaned)
    if m_dur:
        subj_toks = _prop_entity_tokens(m_dur.group("subj")) or anchor_subject
        dur_qs = _extract_bound_quantities(m_dur.group("dur"))
        dur_years = next((q.value for q in dur_qs if q.category == "duration"), None)
        if subj_toks and dur_years is not None:
            props.append(
                ClauseProposition(
                    subject_tokens=subj_toks,
                    predicate_type="term_duration",
                    predicate_tokens=frozenset({"term", "duration"}),
                    object_tokens=frozenset({"term"}),
                    is_negated=bool(m_dur.group("neg")) or clause_neg,
                    is_apparent=False,
                    measurement=None,
                    raw_clause=clause_text,
                    duration_years=dur_years,
                )
            )
            return props

    # 4.8 Ordinal role assertions ("Barack Obama was the 44th President of the United States")
    m_ord = _ORDINAL_ROLE_RE.search(cleaned)
    if m_ord:
        subj_toks = _prop_entity_tokens(m_ord.group("subj")) or anchor_subject
        ord_str = m_ord.group("ord").lower()
        ord_num = (
            _WRITTEN_ORDINAL_NUMBERS[ord_str]
            if ord_str in _WRITTEN_ORDINAL_NUMBERS
            else int(re.sub(r"(?:st|nd|rd|th)$", "", ord_str))
        )
        role_raw = m_ord.group("role")
        role_toks = _clean_object_tail(role_raw)
        ord_dim = (
            "subgroup_milestone"
            if any(cue in role_raw.lower() for cue in _SUBGROUP_ORDINAL_CUES)
            else "overall_succession"
        )
        if subj_toks and role_toks:
            props.append(
                ClauseProposition(
                    subject_tokens=subj_toks,
                    predicate_type="ordinal_role",
                    predicate_tokens=frozenset({"ordinal_role"}),
                    object_tokens=role_toks,
                    is_negated=bool(m_ord.group("neg")) or clause_neg,
                    is_apparent=False,
                    measurement=None,
                    raw_clause=clause_text,
                    ordinal_value=ord_num,
                    ordinal_dimension=ord_dim,
                )
            )
            return props

    # 5. General transitive SVO proposition fallback
    m_svo = _GENERIC_SVO_RE.match(cleaned)
    if m_svo:
        verb_raw = m_svo.group("verb").lower()
        if verb_raw not in _TRIVIAL_GENERIC_VERBS:
            subj_toks = _prop_entity_tokens(m_svo.group("subj"))
            obj_toks = _clean_object_tail(m_svo.group("obj"))
            if subj_toks and obj_toks and subj_toks != obj_toks:
                props.append(
                    ClauseProposition(
                        subject_tokens=subj_toks,
                        predicate_type="generic_transitive",
                        predicate_tokens=frozenset({_normalize_verb_stem(verb_raw)}),
                        object_tokens=obj_toks,
                        is_negated=bool(m_svo.group("neg")) or clause_neg,
                        is_apparent=False,
                        measurement=meas,
                        raw_clause=clause_text,
                    )
                )
    return props


def _compare_propositions(
    claim_p: ClauseProposition,
    ev_p: ClauseProposition,
) -> tuple[
    Literal["ALIGNED", "CONFLICTING", "UNRELATED_PREDICATE", "UNSPECIFIED_MEASUREMENT"],
    str,
] | None:
    """Compare structured subject-predicate-object relations and bound physical quantities."""
    # 1. Apparent motion claim vs apparent motion evidence
    if claim_p.predicate_type == "apparent_motion" and ev_p.predicate_type == "apparent_motion":
        if not _tokens_match_entity(claim_p.subject_tokens, ev_p.subject_tokens):
            return None
        if claim_p.is_negated != ev_p.is_negated:
            return "CONFLICTING", "evidence reverses polarity on the same apparent-motion relation"
        if claim_p.measurement and ev_p.measurement and not _measurements_compatible(claim_p.measurement, ev_p.measurement):
            return (
                "CONFLICTING",
                f"conflicting apparent-motion period ({ev_p.measurement.raw_text} vs claimed {claim_p.measurement.raw_text})",
            )
        return "ALIGNED", "subject and apparent-motion explanation match the claim"

    # 2. Physical orbital claim vs apparent-motion explanation ("Earth's rotation causes apparent daily movement of the Sun")
    if claim_p.predicate_type == "revolution_orbit" and ev_p.predicate_type == "apparent_motion":
        if not _tokens_match_entity(claim_p.subject_tokens, ev_p.subject_tokens):
            return None
        if not claim_p.is_negated and not ev_p.is_negated:
            return (
                "CONFLICTING",
                "evidence explains the body's movement as apparent motion caused by rotation rather than physical orbital revolution",
            )
        if claim_p.is_negated and not ev_p.is_negated:
            return (
                "ALIGNED",
                "apparent-motion explanation aligns with the claim that the body does not physically orbit",
            )
        return None

    # 3. Rotation vs Revolution mismatch (never conflate rotation period with orbital period)
    if {claim_p.predicate_type, ev_p.predicate_type} == {"axial_rotation", "revolution_orbit"}:
        return (
            "UNRELATED_PREDICATE",
            "evidence describes axial rotation rather than orbital revolution"
            if ev_p.predicate_type == "axial_rotation"
            else "evidence describes orbital revolution rather than axial rotation",
        )

    # 4. Same orbital or rotational relation
    if claim_p.predicate_type in {"axial_rotation", "revolution_orbit"} and ev_p.predicate_type == claim_p.predicate_type:
        # Stationary non-motion refutation ("the sun stays in one place")
        if ev_p.is_negated and not ev_p.object_tokens and _tokens_match_entity(claim_p.subject_tokens, ev_p.subject_tokens):
            if not claim_p.is_negated:
                return "CONFLICTING", "evidence states the claimed body remains stationary rather than revolving"
            return "ALIGNED", "stationary evidence aligns with negated motion claim"

        same_subj = _tokens_match_entity(claim_p.subject_tokens, ev_p.subject_tokens)
        same_obj = (
            True
            if claim_p.predicate_type == "axial_rotation"
            else _tokens_match_entity(claim_p.object_tokens, ev_p.object_tokens)
        )
        swapped_orbital = (
            claim_p.predicate_type == "revolution_orbit"
            and not same_subj
            and bool(ev_p.object_tokens)
            and _tokens_match_entity(claim_p.subject_tokens, ev_p.object_tokens)
            and _tokens_match_entity(claim_p.object_tokens, ev_p.subject_tokens)
        )

        if same_subj and same_obj:
            if claim_p.is_negated != ev_p.is_negated:
                # Guard: "does not orbit every 24 hours" must NOT contradict "orbits every 365.25 days"
                if (
                    ev_p.is_negated
                    and ev_p.measurement is not None
                    and claim_p.measurement is not None
                    and not _measurements_compatible(claim_p.measurement, ev_p.measurement)
                ):
                    return (
                        "UNRELATED_PREDICATE",
                        "negation applies to a different measurement/period than the claim",
                    )
                return "CONFLICTING", "evidence reverses polarity on the same subject-predicate relationship"

            if claim_p.measurement is not None and ev_p.measurement is not None:
                if _measurements_compatible(claim_p.measurement, ev_p.measurement):
                    return (
                        "ALIGNED",
                        f"matching subject, predicate, and compatible period ({ev_p.measurement.raw_text})",
                    )
                return (
                    "CONFLICTING",
                    f"conflicting measurement for the same physical relation ({ev_p.measurement.raw_text} vs claimed {claim_p.measurement.raw_text})",
                )
            if claim_p.measurement is None:
                return "ALIGNED", "matching subject, predicate, and object"
            return "UNSPECIFIED_MEASUREMENT", "matching subject/predicate without verifying the claimed period"

        if swapped_orbital:
            if not ev_p.is_negated and not claim_p.is_negated:
                return (
                    "CONFLICTING",
                    "evidence establishes the inverse orbital relationship (reversed subject and object)",
                )
            if not ev_p.is_negated and claim_p.is_negated:
                return (
                    "ALIGNED",
                    "inverse orbital relationship supports the negated orbital claim",
                )
            return "UNRELATED_PREDICATE", "negated inverse orbital clause does not establish the claimed orbit"

        return "UNRELATED_PREDICATE", "evidence addresses a different subject or target"

    # 4.5 Geographic location relation checks
    if claim_p.predicate_type == "located_in" and ev_p.predicate_type == "located_in":
        same_subj = _tokens_match_entity(claim_p.subject_tokens, ev_p.subject_tokens)
        if same_subj:
            overlap_loc = bool(claim_p.object_tokens & ev_p.object_tokens)
            if not overlap_loc and not ev_p.is_negated and not claim_p.is_negated:
                return "CONFLICTING", "evidence establishes a different geographic location than the claim"
            if overlap_loc:
                if claim_p.is_negated != ev_p.is_negated:
                    return "CONFLICTING", "evidence reverses polarity on the same location relationship"
                return "ALIGNED", "matching subject and geographic location"
        return "UNRELATED_PREDICATE", "location assertion applies to a different subject"

    # 4.6 Composition relation checks ("X consists of Y")
    if claim_p.predicate_type == "composition" and ev_p.predicate_type == "composition":
        same_subj = _tokens_match_entity(claim_p.subject_tokens, ev_p.subject_tokens)
        if same_subj:
            shared_parts = claim_p.object_tokens & ev_p.object_tokens
            missing_parts = claim_p.object_tokens - ev_p.object_tokens
            if len(shared_parts) >= max(1, len(claim_p.object_tokens) // 2) and len(missing_parts) <= 1:
                if claim_p.is_negated != ev_p.is_negated:
                    return "CONFLICTING", "evidence reverses polarity on the structural composition"
                return "ALIGNED", "matching subject and structural composition components"
            if not shared_parts and not ev_p.is_negated and not claim_p.is_negated:
                return "UNRELATED_PREDICATE", "composition description refers to different parts"
        return "UNRELATED_PREDICATE", "composition assertion applies to a different subject"

    # 4.7 Abolition vs ongoing active collection/existence (debt vs deficit & present vs historical guarded)
    if claim_p.predicate_type == "abolished_state" and ev_p.predicate_type == "active_state":
        # Never equate annual budget deficit with national/public debt
        if ("debt" in claim_p.object_tokens and "deficit" in ev_p.object_tokens and "debt" not in ev_p.object_tokens):
            return "UNRELATED_PREDICATE", "evidence discusses budget deficit rather than total debt"
        shared_target = claim_p.object_tokens & ev_p.object_tokens
        if len(shared_target) >= min(2, len(claim_p.object_tokens)) and not ev_p.is_negated and not claim_p.is_negated:
            return (
                "CONFLICTING",
                "evidence confirms the claimed program/debt/tax remains active or outstanding rather than eliminated",
            )
        return None
    if claim_p.predicate_type == "abolished_state" and ev_p.predicate_type == "abolished_state":
        if "historical_abolished" in ev_p.predicate_tokens and "historical_abolished" not in claim_p.predicate_tokens:
            return "UNRELATED_PREDICATE", "historical debt payoff event does not verify present-day elimination"
        shared_target = claim_p.object_tokens & ev_p.object_tokens
        if len(shared_target) >= min(2, len(claim_p.object_tokens)):
            if claim_p.is_negated != ev_p.is_negated:
                return "CONFLICTING", "evidence reverses polarity on whether the subject was abolished"
            return "ALIGNED", "matching abolition assertion"

    # 4.75 Term duration equivalence ("four-year term" == "Term of four Years" == "48 months")
    if claim_p.predicate_type == "term_duration" and ev_p.predicate_type == "term_duration":
        same_subj = _tokens_match_entity(claim_p.subject_tokens, ev_p.subject_tokens)
        if same_subj and claim_p.duration_years is not None and ev_p.duration_years is not None:
            if abs(claim_p.duration_years - ev_p.duration_years) <= 0.05 and claim_p.is_negated == ev_p.is_negated:
                return "ALIGNED", f"matching officeholder subject and equivalent term duration ({ev_p.duration_years:g} years)"
            if abs(claim_p.duration_years - ev_p.duration_years) > 0.05 and not ev_p.is_negated and not claim_p.is_negated:
                return (
                    "CONFLICTING",
                    f"conflicting term duration ({ev_p.duration_years:g} years vs claimed {claim_p.duration_years:g} years)",
                )
        return "UNRELATED_PREDICATE", "term duration refers to a different office or condition"

    # 4.8 Ordinal role assertions ("Barack Obama was the 44th president")
    if claim_p.predicate_type == "ordinal_role" and ev_p.predicate_type == "ordinal_role":
        if claim_p.ordinal_dimension != ev_p.ordinal_dimension:
            return "UNRELATED_PREDICATE", "ordinal describes a subgroup/demographic milestone rather than overall succession"
        same_role = bool(claim_p.object_tokens & ev_p.object_tokens)
        same_subj = _tokens_match_entity(claim_p.subject_tokens, ev_p.subject_tokens)
        if same_role and same_subj:
            if claim_p.ordinal_value == ev_p.ordinal_value and claim_p.is_negated == ev_p.is_negated:
                return "ALIGNED", f"matching subject, role, and ordinal position (#{claim_p.ordinal_value})"
            return (
                "CONFLICTING",
                f"conflicting ordinal position (#{ev_p.ordinal_value} vs claimed #{claim_p.ordinal_value}) or polarity for the same person and role",
            )
        if same_role and not same_subj and claim_p.ordinal_value == ev_p.ordinal_value and not ev_p.is_negated and not claim_p.is_negated:
            return (
                "CONFLICTING",
                f"evidence attributes ordinal role #{claim_p.ordinal_value} to a different person/entity",
            )
        return "UNRELATED_PREDICATE", "ordinal assertion addresses a different role or position"

    # 5. General transitive SVO relation checks
    if claim_p.predicate_type == "generic_transitive" and ev_p.predicate_type == "generic_transitive":
        pred_match = bool(claim_p.predicate_tokens & ev_p.predicate_tokens)
        same_subj = _tokens_match_entity(claim_p.subject_tokens, ev_p.subject_tokens)
        same_obj = _tokens_match_entity(claim_p.object_tokens, ev_p.object_tokens)
        swapped = (
            not same_subj
            and _tokens_match_entity(claim_p.subject_tokens, ev_p.object_tokens)
            and _tokens_match_entity(claim_p.object_tokens, ev_p.subject_tokens)
        )
        if pred_match and same_subj and same_obj:
            if claim_p.is_negated != ev_p.is_negated:
                return "CONFLICTING", "evidence reverses polarity for the same subject-predicate-object relationship"
            if claim_p.measurement and ev_p.measurement:
                if _measurements_compatible(claim_p.measurement, ev_p.measurement):
                    return "ALIGNED", f"matching relation and compatible measurement ({ev_p.measurement.raw_text})"
                return (
                    "CONFLICTING",
                    f"conflicting measurement ({ev_p.measurement.raw_text} vs claimed {claim_p.measurement.raw_text})",
                )
        if pred_match and same_subj and not same_obj and not (claim_p.object_tokens <= ev_p.object_tokens):
            return "UNRELATED_PREDICATE", "evidence discusses a different target object than the claim"
        if pred_match and swapped and (claim_p.predicate_tokens & _ASYMMETRIC_GENERIC_VERBS) and not ev_p.is_negated:
            if not claim_p.is_negated:
                return "CONFLICTING", "evidence reverses the subject and object roles for an asymmetric predicate"
            return "UNRELATED_PREDICATE", "reversed subject-object clause"

    return None


class EvidenceAnalyzer:
    """
    Compares normalized evidence excerpts against extracted claims using
    sentence-level stance alignment, event-scoped date/numeric consistency,
    negation context, and explicit agreement/disagreement detection.
    """

    def classify_item(
        self,
        claim: ExtractedClaimDraft,
        evidence: NormalizedEvidence,
    ) -> ClassifiedEvidence:
        claim_text = claim.cleaned_claim
        claim_lower = claim_text.lower()
        claim_tokens = _content_tokens(claim_text)
        claim_subject_anchors = _extract_named_subject_anchors(claim_text)
        claim_roles = _infer_event_roles(claim_lower)
        claim_dates = _extract_dates(claim_text)
        claim_quantities = _extract_bound_quantities(claim_text)
        claim_metrics = _extract_quantitative_metrics(claim_text)
        claim_comparatives = _extract_comparative_relations(claim_text)
        claim_propositions = _extract_clause_propositions(claim_text)
        physical_motion_claim = any(
            p.predicate_type in {"axial_rotation", "revolution_orbit", "apparent_motion"}
            for p in claim_propositions
        )

        excerpt_text = (evidence.excerpt or "").strip()
        title_text = (evidence.title or "").strip()
        combined_text = f"{title_text}. {excerpt_text}".strip() if excerpt_text else title_text
        ev_tokens = _content_tokens(combined_text)
        shared_tokens = claim_tokens & ev_tokens
        overlap_ratio = len(shared_tokens) / max(1, len(claim_tokens))

        if len(shared_tokens) < 2 or overlap_ratio < 0.2:
            return ClassifiedEvidence(
                evidence=evidence,
                classification="INSUFFICIENT_INFORMATION",
                directness="indirect",
                classification_reason=(
                    f"Low topical alignment with claim ({len(shared_tokens)} shared terms); "
                    "does not directly address the assertion."
                ),
            )

        heading_clauses, declarative_clauses = _split_evidence_clauses(excerpt_text)
        # If the excerpt itself only has headings/author attribution and no declarative assertion,
        # never treat title keywords alone as supporting or contradicting evidence.
        if not declarative_clauses:
            return ClassifiedEvidence(
                evidence=evidence,
                classification="NEUTRAL",
                directness="indirect",
                classification_reason=(
                    "Excerpt contains only a title/heading or attribution without a declarative "
                    "assertion establishing or refuting the claim."
                ),
            )

        heading_or_title_text = " ".join(heading_clauses + ([title_text] if title_text else []))
        heading_or_title_matches = len(claim_tokens & _content_tokens(heading_or_title_text)) >= 2
        annotated_clauses = _annotate_declarative_clauses(
            declarative_clauses,
            claim_tokens,
            claim_dates,
            claim_comparatives,
            heading_or_title_matches_claim=heading_or_title_matches,
        )

        # Extract per-clause comparative & subject-predicate propositions in reading order.
        clause_rels: dict[int, list[ComparativeRelation]] = {}
        anchor_rel: ComparativeRelation | None = None
        clause_props: dict[int, list[ClauseProposition]] = {}
        anchor_subj: frozenset[str] = frozenset()
        anchor_obj: frozenset[str] = frozenset()
        for idx_ac, ac in enumerate(annotated_clauses):
            rels = _extract_comparative_relations(ac.text, anchor=anchor_rel)
            clause_rels[ac.index] = rels
            if rels and not rels[0].is_unary_baseline:
                anchor_rel = rels[0]

            eff_anchor_subj = anchor_subj
            if idx_ac > 0 and re.match(
                r"^(?:which|who|whom|whose|he|she|it|they)\b",
                ac.text.strip(),
                re.IGNORECASE,
            ):
                prev_text = annotated_clauses[idx_ac - 1].text.strip().rstrip(".!?")
                m_tail = re.search(
                    r"\b(?:in|by|into|on|to)\s+(?:a|an|the)?\s*(?P<np>[A-Z][A-Za-z0-9\s,'\-]{2,70})$",
                    prev_text,
                )
                tail_str = m_tail.group("np") if m_tail else " ".join(prev_text.split()[-7:])
                tail_toks = _prop_entity_tokens(tail_str)
                if tail_toks:
                    eff_anchor_subj = tail_toks

            props = _extract_clause_propositions(
                ac.text,
                anchor_subject=eff_anchor_subj,
                anchor_object=anchor_obj,
            )
            clause_props[ac.index] = props
            if props:
                if props[0].subject_tokens:
                    anchor_subj = props[0].subject_tokens
                if props[0].object_tokens:
                    anchor_obj = props[0].object_tokens

        author_clauses = [
            ac
            for ac in annotated_clauses
            if not ac.superseded
            and ac.attribution_status
            in ("author_assertion", "author_conclusion_rebuttal", "author_endorsement")
        ]

        if not author_clauses:
            only_quoted = any(
                ac.attribution_status == "quoted_or_attributed" for ac in annotated_clauses
            )
            frame_desc = "quoted/attributed framing" if only_quoted else "question/hypothetical framing"
            sample_clause = annotated_clauses[0].text
            return ClassifiedEvidence(
                evidence=evidence,
                classification="NEUTRAL",
                directness="indirect",
                classification_reason=(
                    f"Source presents the topic only as {frame_desc} without stating an author conclusion: "
                    f"\"{_quote_snippet(sample_clause)}\" [Frame: {frame_desc}]."
                ),
            )

        # D01 Mandatory Named-Entity & Event Alignment Gate:
        # Generic keyword overlap must never support or refute a claim targeting an unmentioned organization/person/event.
        if claim_subject_anchors and not _evidence_matches_named_anchors(
            claim_subject_anchors, combined_text
        ):
            missing_names = ", ".join(a.raw_name for a in claim_subject_anchors[:2])
            return ClassifiedEvidence(
                evidence=evidence,
                classification="NEUTRAL",
                directness="indirect",
                classification_reason=(
                    f"Retrieved source discusses other entities or events and does not mention claimed subject "
                    f"({missing_names}): \"{_quote_snippet(author_clauses[0].text)}\"."
                ),
            )

        # Precompute shared entity context for coordinated milestone participle clauses
        # (e.g. "## The Constitution" + "Written in 1787", "ratified in 1788", "in operation since 1789, the U.S. Constitution...")
        milestone_head_re = re.compile(
            r"^(?:written|drafted|authored|composed|framed|signed|ratified|adopted|enacted|passed|"
            r"founded|established|incorporated|announced|unveiled|released|launched|"
            r"in\s+operation|took\s+effect|came\s+into\s+force|entered\s+into\s+force)\b",
            re.IGNORECASE,
        )
        milestone_context_tokens: dict[int, set[str]] = {}
        heading_toks = _content_tokens(heading_or_title_text)
        for pos, ac in enumerate(annotated_clauses):
            if milestone_head_re.match(ac.stripped_text):
                ctx_toks = set(heading_toks)
                if pos > 0:
                    ctx_toks |= _content_tokens(annotated_clauses[pos - 1].text)
                for nxt_pos in range(pos + 1, min(len(annotated_clauses), pos + 3)):
                    ctx_toks |= _content_tokens(annotated_clauses[nxt_pos].text)
                milestone_context_tokens[ac.index] = ctx_toks

        # Prioritize author conclusions/endorsements and high-overlap topic clauses without assuming last sentence wins
        scored_author: list[tuple[int, float, _AnnotatedClause]] = []
        for ac in author_clauses:
            eff_tokens = _content_tokens(ac.text) | milestone_context_tokens.get(ac.index, set())
            c_ratio = len(claim_tokens & eff_tokens) / max(1, len(claim_tokens))
            matches_with_ctx = ac.matches_claim_topic or (
                ac.index in milestone_context_tokens and len(claim_tokens & eff_tokens) >= 2
            )
            if matches_with_ctx or ac.attribution_status in (
                "author_conclusion_rebuttal",
                "author_endorsement",
            ) or clause_rels.get(ac.index):
                priority = 1 if ac.attribution_status in ("author_conclusion_rebuttal", "author_endorsement") else 0
                scored_author.append((priority, c_ratio, ac))

        scored_author.sort(key=lambda item: (item[0], item[1]), reverse=True)
        conclusive_annotated = [item[2] for item in scored_author] if scored_author else author_clauses
        conclusive_focus = [ac.text for ac in conclusive_annotated]

        conclusive_text = " ".join(conclusive_focus)
        conclusive_lower = conclusive_text.lower()
        shared_label = ", ".join(sorted(shared_tokens)[:5])
        primary_ac = conclusive_annotated[0]
        primary_sentence = primary_ac.text

        # 1. Directional comparative reasoning (subject, property, polarity, target)
        if claim_comparatives:
            aligned_comps: list[tuple[_AnnotatedClause, str]] = []
            conflicting_comps: list[tuple[_AnnotatedClause, str]] = []
            for ac in conclusive_annotated:
                for ev_rel in clause_rels.get(ac.index, []):
                    for cl_rel in claim_comparatives:
                        cmp_res = _compare_comparative_relations(cl_rel, ev_rel)
                        if cmp_res is None:
                            continue
                        status, detail = cmp_res
                        if status == "ALIGNED":
                            aligned_comps.append((ac, detail))
                        else:
                            conflicting_comps.append((ac, detail))

            if aligned_comps and conflicting_comps:
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="NEUTRAL",
                    directness="indirect",
                    classification_reason=(
                        f"Excerpt contains conflicting comparative statements without a single decisive stance ({shared_label}): "
                        f"\"{_quote_snippet(primary_sentence)}\" [Frame: {primary_ac.provenance_label}]."
                    ),
                )

            if conflicting_comps:
                dec_ac, dec_detail = conflicting_comps[0]
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="CONTRADICTING",
                    directness="direct",
                    classification_reason=(
                        f"Decisive clause contradicts via {dec_detail} ({shared_label}): "
                        f"\"{_quote_snippet(dec_ac.text)}\" [Frame: {dec_ac.provenance_label}]."
                    ),
                )

            if aligned_comps:
                dec_ac, dec_detail = aligned_comps[0]
                has_unmatched_date = bool(claim_dates) and not any(
                    cd.matches(evd)
                    for clause in conclusive_focus
                    for evd in _extract_dates(clause)
                    for cd in claim_dates
                )
                focus_nums = _extract_quantitative_metrics(conclusive_text)
                has_metric_conflict = bool(
                    claim_metrics and focus_nums and not (claim_metrics & focus_nums)
                )
                if not has_unmatched_date and not has_metric_conflict:
                    return ClassifiedEvidence(
                        evidence=evidence,
                        classification="SUPPORTING",
                        directness="direct",
                        classification_reason=(
                            f"Decisive clause supports via {dec_detail} ({shared_label}): "
                            f"\"{_quote_snippet(dec_ac.text)}\" [Frame: {dec_ac.provenance_label}]."
                        ),
                    )

        # Pre-compute proposition alignment across conclusive author clauses
        prop_aligned: list[tuple[_AnnotatedClause, str]] = []
        prop_conflicting: list[tuple[_AnnotatedClause, str]] = []
        prop_unrelated: list[tuple[_AnnotatedClause, str]] = []
        if claim_propositions:
            for ac in conclusive_annotated:
                for ev_p in clause_props.get(ac.index, []):
                    for cl_p in claim_propositions:
                        p_res = _compare_propositions(cl_p, ev_p)
                        if p_res is None:
                            continue
                        p_status, p_detail = p_res
                        if p_status == "ALIGNED":
                            prop_aligned.append((ac, p_detail))
                        elif p_status == "CONFLICTING":
                            prop_conflicting.append((ac, p_detail))
                        else:
                            prop_unrelated.append((ac, p_detail))

        prop_aligned_ids = {ac.index for ac, _ in prop_aligned}
        prop_unrelated_ids = {ac.index for ac, _ in prop_unrelated}
        prop_mismatched_ids = {ac.index for ac, _ in prop_conflicting + prop_unrelated}

        # 2. Explicit source agreement / disagreement / rebuttal verdicts on conclusive clauses
        claim_has_pred_neg = _has_direct_predicate_negation(claim_lower)
        agree_clauses = [
            ac
            for ac in conclusive_annotated
            if ac.attribution_status == "author_endorsement"
            or _has_clause_explicit_agreement(ac.stripped_text.lower())
        ]
        # Only treat disagreement cues as contradicting if they refer to the claim (via Pass 2 or topical overlap)
        disagree_clauses = [
            ac
            for ac in conclusive_annotated
            if ac.attribution_status == "author_conclusion_rebuttal"
            or (_has_clause_explicit_disagreement(ac.stripped_text.lower()) and ac.matches_claim_topic)
        ]

        # Check for genuine unresolved balancing conflict between affirmative author assertions and refuting assertions
        affirmative_assertions = [
            ac
            for ac in conclusive_annotated
            if ac not in disagree_clauses
            and not _has_clause_explicit_disagreement(ac.stripped_text.lower())
            and _has_direct_predicate_negation(ac.stripped_text.lower()) == claim_has_pred_neg
            and (
                (ac.index in prop_aligned_ids)
                if physical_motion_claim
                else (ac.index not in prop_mismatched_ids)
            )
            and (
                (len(claim_tokens & _content_tokens(ac.text)) / max(1, len(claim_tokens))) >= 0.55
                or (
                    (len(claim_tokens & _content_tokens(ac.text)) / max(1, len(claim_tokens))) >= 0.4
                    and any(p in ac.stripped_text.lower() for p in _CORROBORATION_PHRASES)
                )
            )
        ]
        negating_assertions = [
            ac
            for ac in conclusive_annotated
            if ac.matches_claim_topic
            and _has_direct_predicate_negation(ac.stripped_text.lower()) != claim_has_pred_neg
            and not (claim_propositions and ac.index in (prop_unrelated_ids | prop_aligned_ids))
        ]

        all_supporting_signals = list(dict.fromkeys(agree_clauses + affirmative_assertions))
        all_contradicting_signals = list(dict.fromkeys(disagree_clauses + negating_assertions))

        if all_supporting_signals and all_contradicting_signals:
            return ClassifiedEvidence(
                evidence=evidence,
                classification="NEUTRAL",
                directness="indirect",
                classification_reason=(
                    f"Excerpt contains genuinely conflicting author assertions without a resolved conclusion ({shared_label}): "
                    f"\"{_quote_snippet(primary_sentence)}\" [Frame: {primary_ac.provenance_label}]."
                ),
            )

        if agree_clauses and not all_contradicting_signals and not prop_conflicting:
            dec_ac = agree_clauses[0]
            if not _has_direct_predicate_negation(dec_ac.stripped_text.lower()):
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="SUPPORTING",
                    directness="direct",
                    classification_reason=(
                        f"Source explicitly affirms the claim ({shared_label}): "
                        f"\"{_quote_snippet(dec_ac.text)}\" [Frame: {dec_ac.provenance_label}]."
                    ),
                )

        if disagree_clauses and not all_supporting_signals and not prop_aligned:
            # Order explicit verdict/rebuttal phrases first in the quoted explanation
            ordered_disagree = sorted(
                disagree_clauses,
                key=lambda ac: (
                    1 if _has_clause_explicit_disagreement(ac.stripped_text.lower()) else 0,
                    len(claim_tokens & _content_tokens(ac.text)),
                ),
                reverse=True,
            )
            dec_ac = ordered_disagree[0]
            rebuttal_quote = "; ".join(_quote_snippet(ac.text, 105) for ac in ordered_disagree[:2])
            return ClassifiedEvidence(
                evidence=evidence,
                classification="CONTRADICTING",
                directness="direct",
                classification_reason=(
                    f"Author conclusion refutes the claim ({shared_label}): "
                    f"\"{rebuttal_quote}\" [Frame: {dec_ac.provenance_label}]."
                ),
            )

        # 2.5 Structured subject-predicate and physical relation alignment
        if claim_propositions:
            if prop_aligned and prop_conflicting:
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="NEUTRAL",
                    directness="indirect",
                    classification_reason=(
                        f"Excerpt contains conflicting relationship assertions without a single resolved conclusion ({shared_label}): "
                        f"\"{_quote_snippet(primary_sentence)}\" [Frame: {primary_ac.provenance_label}]."
                    ),
                )
            if prop_conflicting and not prop_aligned:
                dec_ac, dec_detail = prop_conflicting[0]
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="CONTRADICTING",
                    directness="direct",
                    classification_reason=(
                        f"Evidence contradicts claim via {dec_detail} ({shared_label}): "
                        f"\"{_quote_snippet(dec_ac.text)}\" [Frame: {dec_ac.provenance_label}]."
                    ),
                )
            if prop_aligned and not prop_conflicting and not claim_dates:
                step25_quantities = _extract_bound_quantities(conclusive_text)
                step25_qmatch, step25_qconflict = _compare_bound_quantities(
                    claim_quantities,
                    step25_quantities,
                    claim_lower=claim_lower,
                )
                if step25_qconflict is not None:
                    ev_q, cl_q = step25_qconflict
                    return ClassifiedEvidence(
                        evidence=evidence,
                        classification="CONTRADICTING",
                        directness="direct",
                        classification_reason=(
                            f"Matching sentence reports conflicting bound quantity ({ev_q.raw_text} vs claimed {cl_q.raw_text}): "
                            f"\"{_quote_snippet(primary_sentence)}\" [Frame: {primary_ac.provenance_label}]."
                        ),
                    )
                if not claim_quantities or step25_qmatch:
                    dec_ac, dec_detail = prop_aligned[0]
                    return ClassifiedEvidence(
                        evidence=evidence,
                        classification="SUPPORTING",
                        directness="direct",
                        classification_reason=(
                            f"Evidence aligns with claim via {dec_detail} ({shared_label}): "
                            f"\"{_quote_snippet(dec_ac.text)}\" [Frame: {dec_ac.provenance_label}]."
                        ),
                    )
            if physical_motion_claim:
                if prop_unrelated:
                    rel_ac, rel_detail = prop_unrelated[0]
                    return ClassifiedEvidence(
                        evidence=evidence,
                        classification="NEUTRAL",
                        directness="indirect",
                        classification_reason=(
                            f"Source {rel_detail} without establishing or refuting the exact claimed relationship ({shared_label}): "
                            f"\"{_quote_snippet(rel_ac.text)}\" [Frame: {rel_ac.provenance_label}]."
                        ),
                    )
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="NEUTRAL",
                    directness="indirect",
                    classification_reason=(
                        f"Related topic context ({shared_label}) does not directly establish or refute the claimed physical relationship: "
                        f"\"{_quote_snippet(primary_sentence)}\" [Frame: {primary_ac.provenance_label}]."
                    ),
                )

        # 3. Legacy directional trend fallback for clauses without explicit relation object
        claim_tokens_raw = _content_tokens_raw(claim_lower)
        for ac in conclusive_annotated:
            sent = ac.text
            s_ratio = len(claim_tokens & _content_tokens(sent)) / max(1, len(claim_tokens))
            if s_ratio < 0.25:
                continue
            sent_raw = _content_tokens_raw(sent.lower())
            if (
                ((claim_tokens_raw & _UPWARD_VERBS) and (sent_raw & _DOWNWARD_VERBS))
                or ((claim_tokens_raw & _DOWNWARD_VERBS) and (sent_raw & _UPWARD_VERBS))
            ):
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="CONTRADICTING",
                    directness="direct",
                    classification_reason=(
                        f"Matching sentence reports an opposing directional trend ({shared_label}): "
                        f"\"{_quote_snippet(sent)}\" [Frame: {ac.provenance_label}]."
                    ),
                )

        # 4. Event-scoped date consistency (prioritize matching event dates over unrelated dates)
        matched_date_ac: _AnnotatedClause | None = None
        matched_date_str: str | None = None
        conflicting_date_candidate: tuple[str, str, _AnnotatedClause] | None = None

        if claim_dates:
            for ac in conclusive_annotated:
                clause = ac.text
                clause_dates = _extract_dates(clause)
                if not clause_dates:
                    continue
                clause_roles = _infer_event_roles(clause.lower())
                clause_eff_tokens = _content_tokens(clause) | milestone_context_tokens.get(ac.index, set())
                c_ratio = len(claim_tokens & clause_eff_tokens) / max(1, len(claim_tokens))

                for cd in claim_dates:
                    eff_claim_roles = cd.event_roles or claim_roles
                    for ev_date in clause_dates:
                        eff_ev_roles = ev_date.event_roles or clause_roles
                        if cd.matches(ev_date) and _roles_compatible(eff_claim_roles, eff_ev_roles):
                            matched_date_ac = ac
                            matched_date_str = ev_date.format_short()
                            break
                    if matched_date_ac is not None:
                        break
                if matched_date_ac is not None:
                    break

                # Candidate date conflict ONLY if compatible event role and substantial topical overlap
                if (
                    conflicting_date_candidate is None
                    and c_ratio >= 0.45
                ):
                    for cd in claim_dates:
                        eff_claim_roles = cd.event_roles or claim_roles
                        for ev_date in clause_dates:
                            eff_ev_roles = ev_date.event_roles or clause_roles
                            if not _roles_compatible(eff_claim_roles, eff_ev_roles):
                                continue
                            if not cd.matches(ev_date):
                                conflicting_date_candidate = (
                                    ev_date.format_short(),
                                    cd.format_short(),
                                    ac,
                                )
                                break
                        if conflicting_date_candidate:
                            break

            if matched_date_ac is None and conflicting_date_candidate is not None:
                found_dt, expected_dt, conflict_ac = conflicting_date_candidate
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="CONTRADICTING",
                    directness="direct",
                    classification_reason=(
                        f"Matching sentence states a conflicting event date ({found_dt} vs claimed {expected_dt}): "
                        f"\"{_quote_snippet(conflict_ac.text)}\" [Frame: {conflict_ac.provenance_label}]."
                    ),
                )

        # Scope Steps 4/5/6 fallback checks to topic-matching clauses so unrelated snippet sentences
        # cannot override a directly aligned assertion (D07/D10).
        topic_scoped_clauses = [ac for ac in conclusive_annotated if ac.matches_claim_topic] or conclusive_annotated
        scoped_focus_text = " ".join(ac.text for ac in topic_scoped_clauses)

        # 5. Quantitative numeric & bound-quantity consistency (non-date, non-identifier figures)
        focus_quantities = _extract_bound_quantities(scoped_focus_text)
        zero_claim = _extract_zero_quantity_claim(claim_text)
        if zero_claim is not None:
            for ac in conclusive_annotated:
                clause_low = ac.stripped_text.lower()
                # Never contradict using negated clauses ("has not eliminated", "does not hold")
                if _has_direct_predicate_negation(clause_low):
                    continue
                # Respect geographic entity boundary (e.g., U.S. claim vs foreign sovereign debt)
                if zero_claim.requires_us_scope:
                    has_foreign = any(fc in clause_low for fc in _FOREIGN_SOVEREIGN_COUNTRIES)
                    has_us = any(k in clause_low for k in ("united states", "u.s.", "u.s ", "us ", "federal", "treasury", "american"))
                    if has_foreign and not has_us:
                        continue
                clause_qs = _extract_bound_quantities(ac.text)
                for eq in clause_qs:
                    if eq.value <= 0 or eq.is_exception_scope:
                        continue
                    if zero_claim.bound_quantity.category != eq.category:
                        continue
                    if not _metric_scopes_compatible(zero_claim.bound_quantity, eq):
                        continue
                    if not zero_claim.bound_quantity.is_projection and eq.is_projection:
                        continue
                    # Reject stale historical evidence (< 2020) when claim asserts current elimination without specifying historical year
                    if zero_claim.bound_quantity.measurement_year is None and eq.measurement_year is not None and eq.measurement_year < 2020:
                        continue
                    return ClassifiedEvidence(
                        evidence=evidence,
                        classification="CONTRADICTING",
                        directness="direct",
                        classification_reason=(
                            f"Aligned current source reports a positive {eq.metric_scope.replace('_', ' ')} quantity "
                            f"({eq.raw_text}) contradicting the claimed elimination/zero state: "
                            f"\"{_quote_snippet(ac.text)}\" [Frame: {ac.provenance_label}]."
                        ),
                    )

        bound_match, bound_conflict = _compare_bound_quantities(
            claim_quantities,
            focus_quantities,
            claim_lower=claim_lower,
        )
        if bound_conflict is not None and overlap_ratio >= 0.35:
            ev_q, cl_q = bound_conflict
            return ClassifiedEvidence(
                evidence=evidence,
                classification="CONTRADICTING",
                directness="direct",
                classification_reason=(
                    f"Matching sentence reports conflicting bound quantity ({ev_q.raw_text} vs claimed {cl_q.raw_text}): "
                    f"\"{_quote_snippet(topic_scoped_clauses[0].text)}\" [Frame: {topic_scoped_clauses[0].provenance_label}]."
                ),
            )

        focus_metrics = _extract_quantitative_metrics(scoped_focus_text)
        numeric_match = bound_match or bool(claim_metrics and (claim_metrics & focus_metrics))
        if (
            not claim_quantities
            and claim_metrics
            and focus_metrics
            and not numeric_match
            and overlap_ratio >= 0.35
        ):
            claim_m_str = ", ".join(sorted(claim_metrics)[:3])
            focus_m_str = ", ".join(sorted(focus_metrics)[:3])
            return ClassifiedEvidence(
                evidence=evidence,
                classification="CONTRADICTING",
                directness="direct",
                classification_reason=(
                    f"Matching sentence reports conflicting quantitative figures ({focus_m_str} vs claimed {claim_m_str}): "
                    f"\"{_quote_snippet(topic_scoped_clauses[0].text)}\" [Frame: {topic_scoped_clauses[0].provenance_label}]."
                ),
            )

        # 6. Sentence-scoped predicate negation & contrastive ", not Y" exclusion check
        claim_has_pred_neg = _has_direct_predicate_negation(claim_lower)
        for ac in conclusive_annotated:
            m_cnot = _CONTRASTIVE_NOT_TARGET_RE.search(ac.text.strip())
            if m_cnot and not claim_has_pred_neg:
                neg_phrase = m_cnot.group("negated").lower()
                if not any(b in ac.text.lower() for b in _BENIGN_NEGATION_IDIOMS):
                    neg_shared = claim_tokens & _content_tokens(neg_phrase)
                    if len(neg_shared) >= 2 or (len(neg_shared) == 1 and len(claim_tokens) <= 3):
                        return ClassifiedEvidence(
                            evidence=evidence,
                            classification="CONTRADICTING",
                            directness="direct",
                            classification_reason=(
                                f"Source explicitly excludes the claimed target via contrastive negation ({', '.join(sorted(neg_shared))}): "
                                f"\"{_quote_snippet(ac.text)}\" [Frame: {ac.provenance_label}]."
                            ),
                        )

        negating_ac: _AnnotatedClause | None = None
        for ac in conclusive_annotated:
            sent = ac.text
            s_ratio = len(claim_tokens & _content_tokens(sent)) / max(1, len(claim_tokens))
            if s_ratio >= 0.4 and _has_direct_predicate_negation(sent.lower()) != claim_has_pred_neg:
                negating_ac = ac
                break
        if negating_ac is not None and overlap_ratio >= 0.4:
            return ClassifiedEvidence(
                evidence=evidence,
                classification="CONTRADICTING",
                directness="direct",
                classification_reason=(
                    f"Matching sentence reverses the claim's predicate polarity ({shared_label}): "
                    f"\"{_quote_snippet(negating_ac.text)}\" [Frame: {negating_ac.provenance_label}]."
                ),
            )

        # Check for critical qualifying scope omitted from claim (missing-context / replica / conditional trap)
        missing_ctx = detect_missing_context_restriction(claim_text, combined_text)
        if missing_ctx:
            excerpt_low = combined_text.lower()
            negates_scope = any(
                phrase in excerpt_low
                for phrase in (
                    "not tested in humans",
                    "not yet shown in humans",
                    "no longer in effect",
                    "later reversed",
                    "subsequently overturned",
                    "before it was repealed",
                )
            )
            if negates_scope:
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="CONTRADICTING",
                    directness="direct",
                    classification_reason=(
                        f"Missing qualifying context conflicts with unqualified claim ({missing_ctx}): "
                        f"\"{_quote_snippet(primary_sentence)}\" [Frame: {primary_ac.provenance_label}]."
                    ),
                )
            return ClassifiedEvidence(
                evidence=evidence,
                classification="NEUTRAL",
                directness="indirect",
                classification_reason=(
                    f"Missing qualifying context ({missing_ctx}) prevents direct endorsement of the unqualified claim: "
                    f"\"{_quote_snippet(primary_sentence)}\" [Frame: {primary_ac.provenance_label}]."
                ),
            )

        # 7. Direct assertion requirement for SUPPORTING classification
        has_corroboration = any(p in conclusive_lower for p in _CORROBORATION_PHRASES)
        decl_overlap = len(claim_tokens & _content_tokens(conclusive_text)) / max(1, len(claim_tokens))
        primary_clause_overlap = len(claim_tokens & _content_tokens(primary_sentence)) / max(
            1, len(claim_tokens)
        )
        decisive_ac = matched_date_ac if matched_date_ac is not None else primary_ac
        decisive_quote = decisive_ac.text
        decisive_eff_tokens = _content_tokens(decisive_quote) | milestone_context_tokens.get(decisive_ac.index, set())
        decisive_shared_count = len(claim_tokens & decisive_eff_tokens)
        min_clause_shared = min(3, len(claim_tokens))

        if decisive_ac.index in prop_mismatched_ids:
            return ClassifiedEvidence(
                evidence=evidence,
                classification="NEUTRAL",
                directness="indirect",
                classification_reason=(
                    f"Source addresses a different target or relationship ({shared_label}) without verifying the claim: "
                    f"\"{_quote_snippet(decisive_quote)}\" [Frame: {decisive_ac.provenance_label}]."
                ),
            )

        if claim_dates:
            if (
                matched_date_ac is not None
                and (has_corroboration or decl_overlap >= 0.4)
                and decisive_shared_count >= min_clause_shared
            ):
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="SUPPORTING",
                    directness="direct",
                    classification_reason=(
                        f"Declarative excerpt aligns with the claim and event date ({matched_date_str}): "
                        f"\"{_quote_snippet(decisive_quote)}\" [Frame: {decisive_ac.provenance_label}]."
                    ),
                )
            if decl_overlap >= 0.35:
                expected_dates = ", ".join(d.format_short() for d in claim_dates[:2])
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="NEUTRAL",
                    directness="indirect",
                    classification_reason=(
                        f"Source discusses the topic ({shared_label}) as background/indirect context without "
                        f"establishing the claimed event date ({expected_dates}): "
                        f"\"{_quote_snippet(primary_sentence)}\" [Frame: {primary_ac.provenance_label}]."
                    ),
                )
        else:
            requires_quantity_match = bool(claim_quantities)
            requires_structured_relation = any(
                p.predicate_type in {"located_in", "abolished_state", "term_duration", "composition"}
                for p in claim_propositions
            )
            if requires_quantity_match and not bound_match:
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="NEUTRAL",
                    directness="indirect",
                    classification_reason=(
                        f"Source discusses the subject ({shared_label}) without stating or verifying the claimed quantity: "
                        f"\"{_quote_snippet(decisive_quote)}\" [Frame: {decisive_ac.provenance_label}]."
                    ),
                )
            if (
                (not requires_structured_relation or bool(prop_aligned))
                and (has_corroboration or numeric_match)
                and primary_clause_overlap >= 0.45
                and decisive_shared_count >= min_clause_shared
            ):
                basis = "matching figures and aligned terms" if numeric_match else "corroborating assertion terms"
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="SUPPORTING",
                    directness="direct",
                    classification_reason=(
                        f"Declarative excerpt provides {basis} ({shared_label}): "
                        f"\"{_quote_snippet(decisive_quote)}\" [Frame: {decisive_ac.provenance_label}]."
                    ),
                )
            is_search_url = bool(
                re.search(r"(?:\?search=|\?q=|/search(?:[/?]|$))", (evidence.url or "").lower())
            )
            if (
                not is_search_url
                and not requires_quantity_match
                and not requires_structured_relation
                and primary_clause_overlap >= 0.65
                and decisive_shared_count >= min_clause_shared
            ):
                return ClassifiedEvidence(
                    evidence=evidence,
                    classification="SUPPORTING",
                    directness="direct",
                    classification_reason=(
                        f"High declarative alignment across core claim terms ({shared_label}): "
                        f"\"{_quote_snippet(decisive_quote)}\" [Frame: {decisive_ac.provenance_label}]."
                    ),
                )

        return ClassifiedEvidence(
            evidence=evidence,
            classification="NEUTRAL",
            directness="indirect",
            classification_reason=(
                f"Related background context ({shared_label}) with indirect or incomplete alignment: "
                f"\"{_quote_snippet(primary_sentence)}\" [Frame: {primary_ac.provenance_label}]."
            ),
        )

    def assess_claim(
        self,
        claim: ExtractedClaimDraft,
        evidence_list: list[NormalizedEvidence],
        *,
        provider_status: str,
        provider_name: str,
        is_mock: bool,
        provider_error: str | None = None,
        reference_year: int | None = None,
    ) -> ClaimAssessmentResult:
        claim_temporality = analyze_claim_temporality(
            claim.cleaned_claim, reference_year=reference_year
        )
        temporal_res = assess_evidence_temporality(
            claim_temporality, evidence_list, reference_year=reference_year
        )

        # Evaluate compound factual components conservatively when >1 verifiable clause exists
        components_text = split_compound_claim_components(claim.cleaned_claim)
        component_results: list[ComponentAssessmentResult] = []
        raw_classified = [self.classify_item(claim, item) for item in evidence_list]

        if len(components_text) >= 2 and evidence_list:
            per_item_component_hits: dict[str, list[tuple[int, str, ClassifiedEvidence]]] = {}
            for idx, comp_text in enumerate(components_text):
                comp_draft = ExtractedClaimDraft(
                    claim_id=f"{claim.claim_id}-c{idx}",
                    claim_index=idx,
                    original_text=comp_text,
                    cleaned_claim=comp_text,
                    search_query=claim.search_query,
                )
                comp_items = [self.classify_item(comp_draft, item) for item in evidence_list]
                comp_sup = [c for c in comp_items if c.classification == "SUPPORTING"]
                comp_con = [c for c in comp_items if c.classification == "CONTRADICTING"]

                for ci in comp_items:
                    if ci.classification in ("SUPPORTING", "CONTRADICTING"):
                        per_item_component_hits.setdefault(ci.evidence.evidence_id, []).append(
                            (idx + 1, comp_text, ci)
                        )

                if comp_sup and comp_con:
                    c_verdict: AssessmentVerdict = "MIXED_EVIDENCE"
                    c_expl = (
                        f"Component {idx + 1} has conflicting evidence ({len(comp_sup)} supporting, {len(comp_con)} contradicting)."
                    )
                elif comp_con:
                    c_verdict = "CONTRADICTED"
                    c_expl = f"Component {idx + 1} contradicted by {len(comp_con)} source(s)."
                elif comp_sup:
                    c_verdict = "SUPPORTED"
                    c_expl = f"Component {idx + 1} supported by {len(comp_sup)} source(s)."
                else:
                    c_verdict = "INSUFFICIENT_EVIDENCE"
                    c_expl = f"Component {idx + 1} lacks direct supporting or contradicting evidence."

                component_results.append(
                    ComponentAssessmentResult(
                        component_index=idx,
                        component_text=comp_text,
                        verdict=c_verdict,
                        explanation=c_expl,
                        supporting_sources=[
                            f"{c.evidence.publisher} ({c.evidence.normalized_domain})" for c in comp_sup
                        ],
                        contradicting_sources=[
                            f"{c.evidence.publisher} ({c.evidence.normalized_domain})" for c in comp_con
                        ],
                    )
                )

            # Reconcile item-level stance when a compound sentence split clarifies component evidence
            reconciled: list[ClassifiedEvidence] = []
            for base_item in raw_classified:
                hits = per_item_component_hits.get(base_item.evidence.evidence_id, [])
                if base_item.classification in ("NEUTRAL", "INSUFFICIENT_INFORMATION") and hits:
                    con_hits = [h for h in hits if h[2].classification == "CONTRADICTING"]
                    sup_hits = [h for h in hits if h[2].classification == "SUPPORTING"]
                    chosen_idx, _, chosen_ci = con_hits[0] if con_hits else sup_hits[0]
                    reconciled.append(
                        ClassifiedEvidence(
                            evidence=base_item.evidence,
                            classification=chosen_ci.classification,
                            directness=chosen_ci.directness,
                            classification_reason=f"[Component #{chosen_idx}] {chosen_ci.classification_reason}",
                            temporal_relevance=temporal_res.item_tags.get(base_item.evidence.evidence_id),
                        )
                    )
                else:
                    reconciled.append(base_item)
            raw_classified = reconciled
        elif len(components_text) >= 2:
            for idx, comp_text in enumerate(components_text):
                component_results.append(
                    ComponentAssessmentResult(
                        component_index=idx,
                        component_text=comp_text,
                        verdict="INSUFFICIENT_EVIDENCE",
                        explanation=f"Component {idx + 1} could not be verified (no evidence retrieved).",
                        supporting_sources=[],
                        contradicting_sources=[],
                    )
                )

        # Annotate every ClassifiedEvidence with temporal_relevance and persist inside source_metadata
        classified: list[ClassifiedEvidence] = []
        for c in raw_classified:
            t_tag = temporal_res.item_tags.get(c.evidence.evidence_id)
            if isinstance(c.evidence.source_metadata, dict):
                c.evidence.source_metadata["temporal_relevance"] = t_tag
            classified.append(
                ClassifiedEvidence(
                    evidence=c.evidence,
                    classification=c.classification,
                    directness=c.directness,
                    classification_reason=c.classification_reason,
                    temporal_relevance=t_tag,
                )
            )

        supporting = [c for c in classified if c.classification == "SUPPORTING"]
        contradicting = [c for c in classified if c.classification == "CONTRADICTING"]
        neutral = [c for c in classified if c.classification == "NEUTRAL"]
        insufficient = [c for c in classified if c.classification == "INSUFFICIENT_INFORMATION"]

        primary_sources = [c for c in classified if c.evidence.source_tier == "primary"]
        secondary_sources = [c for c in classified if c.evidence.source_tier == "secondary"]

        total_count = len(classified)
        unique_publishers = {
            c.evidence.normalized_domain for c in classified if c.evidence.normalized_domain
        }
        unique_publisher_count = len(unique_publishers)
        syndicated_count = sum(1 for c in classified if c.evidence.is_syndicated_duplicate)
        shared_origins = [
            c.evidence.shared_origin_source
            for c in classified
            if c.evidence.is_syndicated_duplicate and c.evidence.shared_origin_source
        ]

        sup_publishers = {
            c.evidence.normalized_domain
            for c in supporting
            if not c.evidence.is_syndicated_duplicate and c.evidence.normalized_domain
        }
        con_publishers = {
            c.evidence.normalized_domain
            for c in contradicting
            if not c.evidence.is_syndicated_duplicate and c.evidence.normalized_domain
        }
        unique_sup_pub = len(sup_publishers) if sup_publishers else (1 if supporting else 0)
        unique_con_pub = len(con_publishers) if con_publishers else (1 if contradicting else 0)

        limitations: list[str] = [
            "Automated snippet comparison evaluates sentence-level stance, event-scoped date/numeric consistency, and polarity on retrieved excerpts; inspect linked sources directly."
        ]
        if is_mock:
            limitations.insert(
                0,
                "Mock search provider active: displayed items are synthetic local-development fixtures, NOT live external research.",
            )
        if provider_status != "ok":
            limitations.append(
                f"Search provider '{provider_name}' reported status '{provider_status}'"
                + (f": {provider_error}" if provider_error else ".")
            )
        relevant_primary_sources = [
            c
            for c in primary_sources
            if c.classification != "INSUFFICIENT_INFORMATION"
            and not c.evidence.is_syndicated_duplicate
        ]
        relevant_primary_pubs = {
            c.evidence.normalized_domain
            for c in relevant_primary_sources
            if c.evidence.normalized_domain
        }
        relevant_primary_count = len(relevant_primary_sources)
        if relevant_primary_count > 0:
            primary_status = "relevant_primary_found"
            pub_count_disp = len(relevant_primary_pubs) or relevant_primary_count
            primary_coverage_note = (
                f"Found {relevant_primary_count} relevant primary source(s) (official records or original research) "
                f"across {pub_count_disp} unique publisher(s)."
            )
        elif len(primary_sources) > 0:
            primary_status = "irrelevant_primary_only"
            primary_coverage_note = (
                f"Retrieved {len(primary_sources)} page(s) on official/research domains, but none directly addressed "
                "this claim; verdict reflects secondary sources without fabricating primary confirmation."
            )
        else:
            primary_status = "no_primary_found"
            primary_coverage_note = (
                "No relevant primary source (official record or original research) was found for this claim; "
                "assessment relies on secondary reporting only without altering the verdict."
            )

        if any(item.publication_date is None for item in evidence_list):
            limitations.append(
                "One or more retrieved sources lack verified publication dates."
            )
        if temporal_res.is_time_sensitive and temporal_res.temporal_status in (
            "potentially_outdated_evidence",
            "mixed_temporal_evidence",
            "undated_current_claim",
        ):
            limitations.append(temporal_res.summary)
        if total_count > 0 and relevant_primary_count == 0:
            limitations.append(primary_coverage_note)
        if total_count > unique_publisher_count and unique_publisher_count > 0:
            limitations.append(
                f"Retrieved {total_count} source item(s) across {unique_publisher_count} unique publisher domain(s); multiple items from the same publisher are not independent confirmations."
            )
        if syndicated_count > 0:
            limitations.append(
                f"Detected {syndicated_count} likely syndicated or shared-origin source(s); excluded from independent publisher counts."
            )

        n_sup = len(supporting)
        n_con = len(contradicting)
        n_neu = len(neutral)
        comp_verdicts = [comp.verdict for comp in component_results]
        has_comp_mixed = (
            ("SUPPORTED" in comp_verdicts and "CONTRADICTED" in comp_verdicts)
            or ("MIXED_EVIDENCE" in comp_verdicts)
        )
        has_comp_unverified_only = (
            len(component_results) >= 2
            and "SUPPORTED" in comp_verdicts
            and "CONTRADICTED" not in comp_verdicts
            and "MIXED_EVIDENCE" not in comp_verdicts
            and "INSUFFICIENT_EVIDENCE" in comp_verdicts
        )

        # Keep MIXED_EVIDENCE (active conflict / mixed components) strictly distinct from INSUFFICIENT_EVIDENCE
        if has_comp_mixed or (n_sup > 0 and n_con > 0):
            verdict: AssessmentVerdict = "MIXED_EVIDENCE"
            if has_comp_mixed:
                sup_c = sum(1 for v in comp_verdicts if v == "SUPPORTED")
                con_c = sum(1 for v in comp_verdicts if v == "CONTRADICTED")
                unv_c = sum(1 for v in comp_verdicts if v == "INSUFFICIENT_EVIDENCE")
                explanation = (
                    f"Compound claim is partially true: {sup_c} component(s) supported and {con_c} contradicted"
                    + (f" ({unv_c} unverified)." if unv_c else ".")
                )
                coverage = f"Partially true compound claim ({sup_c} supported, {con_c} contradicted, {unv_c} unverified)"
            else:
                explanation = (
                    f"Retrieved {n_sup} supporting ({unique_sup_pub} unique publisher(s)) and "
                    f"{n_con} contradicting ({unique_con_pub} unique publisher(s)) direct source(s); "
                    f"sources genuinely conflict on this claim"
                    + (f" ({n_neu} neutral/uncertain)." if n_neu > 0 else ".")
                )
                coverage = (
                    f"Conflicting evidence ({n_sup} supporting / {unique_sup_pub} publisher(s), "
                    f"{n_con} contradicting / {unique_con_pub} publisher(s), {n_neu} neutral)"
                )
        elif has_comp_unverified_only:
            verdict = "INSUFFICIENT_EVIDENCE"
            sup_c = sum(1 for v in comp_verdicts if v == "SUPPORTED")
            unv_c = sum(1 for v in comp_verdicts if v == "INSUFFICIENT_EVIDENCE")
            explanation = (
                f"Partially supported only: {sup_c} factual component(s) matched supporting evidence, "
                f"but {unv_c} component(s) lack verifiable direct evidence; full claim cannot be confirmed."
            )
            coverage = f"Incomplete component verification ({sup_c} supported, {unv_c} unverified)"
        elif (
            temporal_res.is_time_sensitive
            and temporal_res.temporal_status == "potentially_outdated_evidence"
            and n_sup > 0
            and n_con == 0
        ):
            verdict = "INSUFFICIENT_EVIDENCE"
            explanation = (
                f"Only outdated sources (prior to {temporal_res.reference_year - 1}) matched this time-sensitive "
                "current-state claim; current status remains unverified without recent confirmation."
            )
            coverage = f"Outdated evidence only ({n_sup} historical supporting item(s), no current confirmation)"
        elif n_sup > 0:
            verdict = "SUPPORTED"
            uncertain_suffix = (
                f" ({n_neu} additional source(s) had neutral/indirect stance.)"
                if n_neu > 0
                else ""
            )
            has_date_or_num = bool(
                _extract_dates(claim.cleaned_claim) or _extract_quantitative_metrics(claim.cleaned_claim)
            )
            if unique_sup_pub > 1:
                explanation = (
                    f"Retrieved {n_sup} direct supporting source(s) across {unique_sup_pub} independent publishers "
                    "aligned with the claim's key terms"
                    + (" and event dates/figures." if has_date_or_num else ".")
                    + uncertain_suffix
                )
                coverage = f"Multi-publisher supporting evidence ({n_sup} sources across {unique_sup_pub} unique publishers, {n_neu} neutral)"
            elif n_sup > 1:
                only_domain = next(iter(sup_publishers), supporting[0].evidence.normalized_domain)
                explanation = (
                    f"Retrieved {n_sup} supporting articles from a single publisher ({only_domain}); "
                    "this represents single-publisher corroboration rather than independent multi-source confirmation."
                    + uncertain_suffix
                )
                coverage = f"Single-publisher corroboration ({n_sup} articles from {only_domain}; 1 unique publisher)"
            else:
                explanation = (
                    "Retrieved 1 direct supporting source aligned with the claim's key terms"
                    + (" and event dates/figures." if has_date_or_num else ".")
                    + uncertain_suffix
                )
                coverage = f"Single-source supporting evidence (1 supporting, {n_neu} neutral)"
        elif n_con > 0:
            verdict = "CONTRADICTED"
            uncertain_suffix = (
                f" ({n_neu} additional source(s) had neutral/indirect stance.)"
                if n_neu > 0
                else ""
            )
            if unique_con_pub > 1:
                explanation = (
                    f"Retrieved {n_con} direct contradicting source(s) across {unique_con_pub} independent publishers "
                    "refuting or conflicting with the claim."
                    + uncertain_suffix
                )
                coverage = f"Multi-publisher contradicting evidence ({n_con} sources across {unique_con_pub} unique publishers, {n_neu} neutral)"
            elif n_con > 1:
                only_domain = next(iter(con_publishers), contradicting[0].evidence.normalized_domain)
                explanation = (
                    f"Retrieved {n_con} contradicting articles from a single publisher ({only_domain}); "
                    "counts as 1 independent publisher."
                    + uncertain_suffix
                )
                coverage = f"Single-publisher contradiction ({n_con} articles from {only_domain}; 1 unique publisher)"
            else:
                explanation = (
                    "Retrieved 1 direct contradicting source refuting or conflicting with the claim."
                    + uncertain_suffix
                )
                coverage = f"Single-source contradicting evidence (1 contradicting, {n_neu} neutral)"
        else:
            verdict = "INSUFFICIENT_EVIDENCE"
            if not evidence_list:
                explanation = (
                    "No verifiable direct evidence was retrieved for this claim; verdict remains INSUFFICIENT_EVIDENCE."
                )
                coverage = "No relevant evidence retrieved"
            else:
                explanation = (
                    f"Retrieved {len(evidence_list)} contextual or indirect-stance source(s) across {unique_publisher_count} publisher(s), "
                    "none directly confirming or refuting the specific claim."
                )
                coverage = f"Uncertain/indirect evidence only ({n_neu} neutral, {len(insufficient)} insufficient)"

        eval_snapshots = [
            _EvalSnapshot(
                classification=c.classification,
                directness=c.directness,
                source_tier=c.evidence.source_tier,
                official_status=c.evidence.official_status,
                normalized_domain=c.evidence.normalized_domain,
                publisher=c.evidence.publisher,
                is_syndicated_duplicate=c.evidence.is_syndicated_duplicate,
                temporal_relevance=c.temporal_relevance,
                classification_reason=c.classification_reason,
            )
            for c in classified
        ]
        disagreement_summary = compute_disagreement_summary(
            verdict=verdict,
            items=eval_snapshots,
            component_verdicts=comp_verdicts,
            temporal_status=temporal_res.temporal_status,
        )
        strength_res = compute_evidence_strength(
            verdict=verdict,
            items=eval_snapshots,
            temporal_status=temporal_res.temporal_status,
            has_component_conflict=has_comp_mixed,
        )
        independence_summary = build_independence_summary(
            total_count=total_count,
            unique_publisher_count=unique_publisher_count,
            syndicated_count=syndicated_count,
            shared_origins=[o for o in shared_origins if o],
        )

        citations = [
            {
                "evidence_id": c.evidence.evidence_id,
                "title": c.evidence.title,
                "publisher_domain": c.evidence.publisher_domain,
                "url": c.evidence.url,
                "publication_date": c.evidence.publication_date,
                "classification": c.classification,
            }
            for c in classified
        ]

        return ClaimAssessmentResult(
            claim=claim,
            verdict=verdict,
            explanation=explanation,
            evidence_coverage=coverage,
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            neutral_evidence=neutral,
            insufficient_evidence=insufficient,
            primary_sources=primary_sources,
            secondary_sources=secondary_sources,
            total_source_count=total_count,
            unique_publisher_count=unique_publisher_count,
            primary_source_count=len(primary_sources),
            secondary_source_count=len(secondary_sources),
            syndicated_duplicate_count=syndicated_count,
            limitations=limitations,
            citations=citations,
            relevant_primary_source_count=relevant_primary_count,
            primary_source_status=primary_status,
            primary_source_coverage_note=primary_coverage_note,
            evidence_strength=strength_res.level,
            evidence_strength_rationale=strength_res.rationale,
            disagreement_summary=disagreement_summary,
            temporal_assessment=temporal_res,
            component_assessments=component_results,
            independence_summary=independence_summary,
            supporting_unique_publisher_count=unique_sup_pub,
            contradicting_unique_publisher_count=unique_con_pub,
        )
