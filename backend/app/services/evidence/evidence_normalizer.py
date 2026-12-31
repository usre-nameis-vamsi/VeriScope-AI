"""Evidence normalization, HTML sanitization, syndication detection, and source ranking."""

from __future__ import annotations

import html
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .search_provider import RawSearchResult, validate_external_url_with_reason
from .source_credibility import (
    MetadataCompleteness,
    OfficialStatus,
    SourceQualityLevel,
    SourceTier,
    assess_source_credibility,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_WIRE_DATELINE_RE = re.compile(
    r"^(?:[A-Z][A-Z\s,.-]{1,35}\s+)?\(\s*(?P<outlet>Reuters|AP|Associated Press|AFP|PTI|ANI|IANS|Bloomberg)\s*\)\s*[-—:]",
    re.IGNORECASE,
)
_EXPLICIT_SYNDICATION_RE = re.compile(
    r"\b(?:reprinted\s+from|republished\s+(?:from|by)|syndicated\s+(?:from|by)|"
    r"originally\s+(?:published|appeared)\s+(?:in|by|on)|courtesy\s+of|"
    r"wire\s+report\s+from|via)\s+(?P<outlet>[A-Z][A-Za-z0-9&\s.-]{1,40}?)(?=[.,;:\)]|$)",
)
_OUTLET_DOMAIN_ALIASES: dict[str, tuple[str, str]] = {
    "reuters": ("Reuters", "reuters.com"),
    "ap": ("Associated Press (AP)", "apnews.com"),
    "associated press": ("Associated Press (AP)", "apnews.com"),
    "afp": ("AFP", "afp.com"),
    "pti": ("Press Trust of India (PTI)", "ptinews.com"),
    "ani": ("ANI", "aninews.in"),
    "ians": ("IANS", "ians.in"),
    "bloomberg": ("Bloomberg", "bloomberg.com"),
}
_TRACKING_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "ref",
        "ref_src",
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
    }
)


@dataclass(frozen=True)
class NormalizedEvidence:
    """Cleaned, SSRF-validated, deduplicated, credibility-annotated evidence record."""

    evidence_id: str
    claim_id: str
    title: str
    publisher_domain: str
    normalized_domain: str
    publisher: str
    url: str
    excerpt: str
    publication_date: str | None
    author: str | None
    retrieved_at: datetime
    relevance_score: float
    rank_score: float
    source_tier: SourceTier
    official_status: OfficialStatus
    source_quality_level: SourceQualityLevel
    source_quality_rationale: str
    metadata_completeness: MetadataCompleteness
    is_syndicated_duplicate: bool
    independence_note: str | None
    is_mock: bool
    shared_origin_source: str | None = None
    shared_origin_reason: str | None = None
    source_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizationStats:
    """Tracks filtered invalid URLs (with sanitized diagnostic categories), duplicates, and syndication."""

    invalid_urls_filtered: int = 0
    duplicate_urls_removed: int = 0
    syndicated_duplicates_flagged: int = 0
    url_rejection_breakdown: dict[str, int] = field(default_factory=dict)


def _categorize_url_rejection(reason: str | None) -> str:
    if reason in {
        "non_string_url",
        "empty_or_oversized_url",
        "url_parse_error",
        "single_label_hostname",
    }:
        return "invalid_url_syntax"
    if reason == "unsupported_scheme":
        return "unsupported_scheme"
    if reason in {
        "disallowed_hostname_or_empty",
        "disallowed_hostname_or_suffix",
        "embedded_credentials",
    }:
        return "blocked_hostname"
    if reason in {"disallowed_ip_address", "dns_resolved_disallowed_ip"}:
        return "private_or_reserved_ip"
    if reason == "dns_resolution_failed":
        return "dns_resolution_failed"
    if reason == "redirect_blocked":
        return "redirect_blocked"
    return "other_blocked"


def _sanitize_text(raw: str, max_len: int) -> str:
    unescaped = html.unescape(raw)
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    no_ctrl = _CONTROL_RE.sub(" ", no_tags)
    collapsed = " ".join(no_ctrl.split()).strip()
    return collapsed[:max_len]


def _canonicalize_url_for_dedupe(url: str) -> str:
    parsed = urlparse(url)
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    netloc = parsed.netloc.lower()
    for prefix in ("www.", "m.", "amp.", "mobile."):
        if netloc.startswith(prefix):
            netloc = netloc[len(prefix) :]
            break
    path = parsed.path.rstrip("/") or "/"
    # Deduplicate http vs https and fragments identically
    return urlunparse(("https", netloc, path, "", urlencode(filtered_query), ""))


def _content_shingles(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]{4,}", text.lower())}


def _extract_explicit_syndication_origin(title: str, excerpt: str) -> tuple[str, str] | None:
    """
    Detect explicit wire-dateline or reprint/syndication attribution without flagging
    ordinary mentions like 'Reuters reported' or 'NASA announced'.
    Returns (canonical_outlet_label, reason) when explicit syndication framing is present.
    """
    combined = f"{title} {excerpt}".strip()
    m_wire = _WIRE_DATELINE_RE.search(excerpt.strip())
    if m_wire:
        raw_outlet = m_wire.group("outlet").strip()
        label, _ = _OUTLET_DOMAIN_ALIASES.get(raw_outlet.lower(), (raw_outlet, ""))
        return label, f"Explicit wire-service dateline attributing dispatch to {label}"

    m_rep = _EXPLICIT_SYNDICATION_RE.search(combined)
    if m_rep:
        raw_outlet = " ".join(m_rep.group("outlet").split()).strip(" .,-")
        if raw_outlet:
            label, _ = _OUTLET_DOMAIN_ALIASES.get(raw_outlet.lower(), (raw_outlet, ""))
            return label, f"Explicit reprint/syndication attribution citing {label}"
    return None


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


_STOP_RANK_TOKENS = frozenset(
    {"a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "than"}
)


def _is_topically_aligned(claim_text: str | None, title: str, excerpt: str) -> bool:
    if not claim_text:
        return True
    claim_toks = {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", claim_text.lower())
        if tok not in _STOP_RANK_TOKENS
    }
    if not claim_toks:
        return True
    ev_toks = {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", f"{title} {excerpt}".lower())
        if tok not in _STOP_RANK_TOKENS
    }
    shared = claim_toks & ev_toks
    return len(shared) >= 2 and (len(shared) / max(1, len(claim_toks))) >= 0.2


class EvidenceNormalizer:
    """Sanitizes untrusted search hits, detects duplicates/syndication, and ranks primary sources."""

    def normalize_results(
        self,
        *,
        claim_id: str,
        raw_results: list[RawSearchResult],
        provider_name: str,
        is_mock: bool,
        resolve_dns: bool = False,
        is_space_claim: bool = False,
        claim_text: str | None = None,
    ) -> tuple[list[NormalizedEvidence], NormalizationStats]:
        now_utc = datetime.now(timezone.utc)
        by_canonical: dict[str, NormalizedEvidence] = {}
        invalid_count = 0
        duplicate_count = 0
        rejection_breakdown: dict[str, int] = {}

        for item in raw_results:
            is_safe, clean_url, domain, rejection_reason = validate_external_url_with_reason(
                item.url, resolve_dns=resolve_dns
            )
            if not is_safe or clean_url is None or domain is None:
                invalid_count += 1
                cat = _categorize_url_rejection(rejection_reason)
                rejection_breakdown[cat] = rejection_breakdown.get(cat, 0) + 1
                continue

            canonical_key = _canonicalize_url_for_dedupe(clean_url)
            title = _sanitize_text(item.title, 480) or "Untitled external source"
            excerpt = _sanitize_text(item.snippet, 1200)
            pub_date = (
                _sanitize_text(item.published_date, 64)
                if isinstance(item.published_date, str) and item.published_date.strip()
                else None
            )
            author_clean = (
                _sanitize_text(item.author, 150)
                if isinstance(item.author, str) and item.author.strip()
                else None
            )
            relevance = max(0.0, min(1.0, float(item.score)))

            cred = assess_source_credibility(
                raw_domain=domain,
                url=clean_url,
                title=title,
                excerpt=excerpt,
                publication_date=pub_date,
                author=author_clean,
                is_mock=is_mock,
                raw_metadata=item.raw_metadata,
            )

            space_bonus = 0.25 if (is_space_claim and cred.is_official_space_agency) else 0.0
            rank_score = round(relevance + cred.priority_boost + space_bonus, 4)

            raw_meta = dict(item.raw_metadata) if isinstance(item.raw_metadata, dict) else {}
            item_retrieved_at = raw_meta.pop("_retrieved_at", None)
            item_cache_hit = bool(raw_meta.pop("_cache_hit", False))
            effective_retrieved_at = (
                item_retrieved_at if isinstance(item_retrieved_at, datetime) else now_utc
            )

            metadata_status = "verified_fields" if pub_date else "partial_or_unavailable"
            source_metadata: dict[str, Any] = {
                "provider": provider_name,
                "is_mock": is_mock,
                "cache_hit": item_cache_hit,
                "metadata_status": metadata_status,
                "publication_date_available": pub_date is not None,
                "author": cred.author,
                "author_available": cred.author is not None,
                "publisher": cred.publisher,
                "normalized_domain": cred.normalized_domain,
                "source_tier": cred.source_tier,
                "official_status": cred.official_status,
                "source_quality_level": cred.source_quality_level,
                "source_quality_rationale": cred.source_quality_rationale,
                "metadata_completeness": cred.metadata_completeness,
                "is_syndicated_duplicate": False,
                "independence_note": None,
                "rank_score": rank_score,
                "untrusted_external_snippet": True,
                "raw": raw_meta,
            }

            normalized = NormalizedEvidence(
                evidence_id=str(uuid.uuid4()),
                claim_id=claim_id,
                title=title,
                publisher_domain=domain,
                normalized_domain=cred.normalized_domain,
                publisher=cred.publisher,
                url=clean_url,
                excerpt=excerpt,
                publication_date=pub_date,
                author=cred.author,
                retrieved_at=effective_retrieved_at,
                relevance_score=round(relevance, 4),
                rank_score=rank_score,
                source_tier=cred.source_tier,
                official_status=cred.official_status,
                source_quality_level=cred.source_quality_level,
                source_quality_rationale=cred.source_quality_rationale,
                metadata_completeness=cred.metadata_completeness,
                is_syndicated_duplicate=False,
                independence_note=None,
                is_mock=is_mock,
                source_metadata=source_metadata,
            )

            existing = by_canonical.get(canonical_key)
            if existing is not None:
                duplicate_count += 1
                prefer_new = normalized.rank_score > existing.rank_score or (
                    normalized.rank_score == existing.rank_score
                    and normalized.url.startswith("https://")
                    and not existing.url.startswith("https://")
                )
                if prefer_new:
                    by_canonical[canonical_key] = normalized
            else:
                by_canonical[canonical_key] = normalized

        # Sort highest priority (relevant sources first, then primary records, then rank_score)
        ranked = sorted(
            by_canonical.values(),
            key=lambda ev: (
                _is_topically_aligned(claim_text, ev.title, ev.excerpt),
                ev.source_tier == "primary",
                ev.rank_score,
                ev.relevance_score,
            ),
            reverse=True,
        )

        # Cross-URL syndication / near-duplicate + attribution-aware shared-origin detection
        seen_signatures: list[tuple[str, str, set[str], set[str], str, str | None]] = []
        seen_wire_origins: dict[str, str] = {}
        domain_counts: dict[str, int] = {}
        for ev in ranked:
            domain_counts[ev.normalized_domain] = domain_counts.get(ev.normalized_domain, 0) + 1
            for _, (label, dom) in _OUTLET_DOMAIN_ALIASES.items():
                if ev.normalized_domain == dom and label not in seen_wire_origins:
                    seen_wire_origins[label] = f"{ev.publisher} ({ev.normalized_domain})"

        syndicated_count = 0
        annotated: list[NormalizedEvidence] = []
        for ev in ranked:
            norm_title = re.sub(r"[^a-z0-9]+", " ", ev.title.lower()).strip()
            body_sig = _content_shingles(f"{ev.title} {ev.excerpt}")
            excerpt_sig = _content_shingles(ev.excerpt)
            explicit_origin = _extract_explicit_syndication_origin(ev.title, ev.excerpt)
            explicit_origin_label = explicit_origin[0] if explicit_origin else None

            matched_origin: str | None = None
            shared_reason: str | None = None
            for prev_title, prev_pub, prev_sig, prev_excerpt_sig, prev_domain, prev_wire in seen_signatures:
                same_headline = bool(norm_title and len(norm_title) >= 20 and norm_title == prev_title)
                high_overlap = (
                    len(body_sig) >= 8
                    and len(prev_sig) >= 8
                    and _jaccard_similarity(body_sig, prev_sig) >= 0.72
                )
                excerpt_overlap = (
                    len(excerpt_sig) >= 12
                    and len(prev_excerpt_sig) >= 12
                    and _jaccard_similarity(excerpt_sig, prev_excerpt_sig) >= 0.80
                )
                same_explicit_wire = bool(
                    explicit_origin_label
                    and prev_wire
                    and explicit_origin_label.lower() == prev_wire.lower()
                )
                if same_headline:
                    matched_origin = f"{prev_pub} ({prev_domain})"
                    shared_reason = f"Identical normalized headline matching {matched_origin}."
                    break
                if high_overlap or excerpt_overlap:
                    matched_origin = f"{prev_pub} ({prev_domain})"
                    shared_reason = f"High content similarity with {matched_origin}."
                    break
                if same_explicit_wire:
                    matched_origin = explicit_origin_label
                    shared_reason = (
                        f"{explicit_origin[1]}; matches another retrieved article from the same {explicit_origin_label} dispatch."
                        if explicit_origin
                        else f"Shared explicit wire attribution to {explicit_origin_label}."
                    )
                    break

            if not matched_origin and explicit_origin_label and explicit_origin_label in seen_wire_origins:
                origin_dom_label = seen_wire_origins[explicit_origin_label]
                if not origin_dom_label.endswith(f"({ev.normalized_domain})"):
                    matched_origin = origin_dom_label
                    shared_reason = f"{explicit_origin[1]} alongside primary wire item {origin_dom_label}."

            is_syndicated = matched_origin is not None
            note: str | None = None
            if is_syndicated:
                syndicated_count += 1
                note = (
                    f"Shared origin / syndicated coverage ({matched_origin}): {shared_reason} "
                    "Not counted as an independent confirmation."
                )
            elif explicit_origin is not None:
                note = f"{explicit_origin[1]}; treated as standalone here since no duplicate copy was retrieved."
                shared_reason = explicit_origin[1]
            elif domain_counts.get(ev.normalized_domain, 0) > 1:
                note = (
                    f"One of {domain_counts[ev.normalized_domain]} retrieved items from "
                    f"{ev.normalized_domain}; share the same publisher identity."
                )

            if is_syndicated or note is not None or explicit_origin is not None:
                updated_meta = dict(ev.source_metadata)
                updated_meta["is_syndicated_duplicate"] = is_syndicated
                updated_meta["independence_note"] = note
                updated_meta["shared_origin_source"] = matched_origin or explicit_origin_label
                updated_meta["shared_origin_reason"] = shared_reason
                new_rank = round(ev.rank_score - (0.2 if is_syndicated else 0.0), 4)
                updated_meta["rank_score"] = new_rank
                ev = NormalizedEvidence(
                    evidence_id=ev.evidence_id,
                    claim_id=ev.claim_id,
                    title=ev.title,
                    publisher_domain=ev.publisher_domain,
                    normalized_domain=ev.normalized_domain,
                    publisher=ev.publisher,
                    url=ev.url,
                    excerpt=ev.excerpt,
                    publication_date=ev.publication_date,
                    author=ev.author,
                    retrieved_at=ev.retrieved_at,
                    relevance_score=ev.relevance_score,
                    rank_score=new_rank,
                    source_tier=ev.source_tier,
                    official_status=ev.official_status,
                    source_quality_level=ev.source_quality_level,
                    source_quality_rationale=ev.source_quality_rationale,
                    metadata_completeness=ev.metadata_completeness,
                    is_syndicated_duplicate=is_syndicated,
                    independence_note=note,
                    is_mock=ev.is_mock,
                    shared_origin_source=matched_origin or explicit_origin_label,
                    shared_origin_reason=shared_reason,
                    source_metadata=updated_meta,
                )

            seen_signatures.append(
                (norm_title, ev.publisher, body_sig, excerpt_sig, ev.normalized_domain, explicit_origin_label)
            )
            annotated.append(ev)

        final_sorted = sorted(
            annotated,
            key=lambda ev: (
                not ev.is_syndicated_duplicate,
                _is_topically_aligned(claim_text, ev.title, ev.excerpt),
                ev.source_tier == "primary",
                ev.rank_score,
                ev.relevance_score,
            ),
            reverse=True,
        )

        return final_sorted, NormalizationStats(
            invalid_urls_filtered=invalid_count,
            duplicate_urls_removed=duplicate_count,
            syndicated_duplicates_flagged=syndicated_count,
            url_rejection_breakdown=rejection_breakdown,
        )


def finalize_domain_independence(items: Sequence[NormalizedEvidence]) -> list[NormalizedEvidence]:
    """
    Reconcile same-publisher independence notes with the final returned item list
    so reported item counts per publisher domain always match the displayed results.
    """
    domain_counts: dict[str, int] = {}
    for ev in items:
        if ev.normalized_domain:
            domain_counts[ev.normalized_domain] = domain_counts.get(ev.normalized_domain, 0) + 1

    updated: list[NormalizedEvidence] = []
    for ev in items:
        if ev.is_syndicated_duplicate or ev.shared_origin_source:
            updated.append(ev)
            continue

        cnt = domain_counts.get(ev.normalized_domain, 1)
        expected_note = (
            f"One of {cnt} retrieved items from {ev.normalized_domain}; share the same publisher identity."
            if cnt > 1
            else None
        )
        if ev.independence_note == expected_note:
            updated.append(ev)
            continue

        updated_meta = dict(ev.source_metadata)
        updated_meta["independence_note"] = expected_note
        updated.append(
            NormalizedEvidence(
                evidence_id=ev.evidence_id,
                claim_id=ev.claim_id,
                title=ev.title,
                publisher_domain=ev.publisher_domain,
                normalized_domain=ev.normalized_domain,
                publisher=ev.publisher,
                url=ev.url,
                excerpt=ev.excerpt,
                publication_date=ev.publication_date,
                author=ev.author,
                retrieved_at=ev.retrieved_at,
                relevance_score=ev.relevance_score,
                rank_score=ev.rank_score,
                source_tier=ev.source_tier,
                official_status=ev.official_status,
                source_quality_level=ev.source_quality_level,
                source_quality_rationale=ev.source_quality_rationale,
                metadata_completeness=ev.metadata_completeness,
                is_syndicated_duplicate=ev.is_syndicated_duplicate,
                independence_note=expected_note,
                is_mock=ev.is_mock,
                shared_origin_source=ev.shared_origin_source,
                shared_origin_reason=ev.shared_origin_reason,
                source_metadata=updated_meta,
            )
        )
    return updated
