"""Evidence normalization, HTML sanitization, syndication detection, and source ranking."""

from __future__ import annotations

import html
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .search_provider import RawSearchResult, validate_external_url
from .source_credibility import (
    MetadataCompleteness,
    OfficialStatus,
    SourceQualityLevel,
    SourceTier,
    assess_source_credibility,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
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
    source_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizationStats:
    """Tracks filtered invalid URLs, duplicate removals, and syndicated detections."""

    invalid_urls_filtered: int = 0
    duplicate_urls_removed: int = 0
    syndicated_duplicates_flagged: int = 0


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

        for item in raw_results:
            is_safe, clean_url, domain = validate_external_url(
                item.url, resolve_dns=resolve_dns
            )
            if not is_safe or clean_url is None or domain is None:
                invalid_count += 1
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

            metadata_status = "verified_fields" if pub_date else "partial_or_unavailable"
            source_metadata: dict[str, Any] = {
                "provider": provider_name,
                "is_mock": is_mock,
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
                "raw": dict(item.raw_metadata),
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
                retrieved_at=now_utc,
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

        # Cross-URL syndication / near-duplicate detection + same-publisher independence notes
        seen_signatures: list[tuple[str, str, set[str], set[str], str]] = []
        domain_counts: dict[str, int] = {}
        for ev in ranked:
            domain_counts[ev.normalized_domain] = domain_counts.get(ev.normalized_domain, 0) + 1

        syndicated_count = 0
        annotated: list[NormalizedEvidence] = []
        for ev in ranked:
            norm_title = re.sub(r"[^a-z0-9]+", " ", ev.title.lower()).strip()
            body_sig = _content_shingles(f"{ev.title} {ev.excerpt}")
            excerpt_sig = _content_shingles(ev.excerpt)

            matched_origin: str | None = None
            for prev_title, prev_pub, prev_sig, prev_excerpt_sig, prev_domain in seen_signatures:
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
                if same_headline or high_overlap or excerpt_overlap:
                    matched_origin = f"{prev_pub} ({prev_domain})"
                    break

            is_syndicated = matched_origin is not None
            note: str | None = None
            if is_syndicated:
                syndicated_count += 1
                note = f"Likely syndicated or duplicate coverage matching {matched_origin}; not counted as an independent confirmation."
            elif domain_counts.get(ev.normalized_domain, 0) > 1:
                note = (
                    f"One of {domain_counts[ev.normalized_domain]} retrieved items from "
                    f"{ev.normalized_domain}; share the same publisher identity."
                )

            if is_syndicated or note is not None:
                updated_meta = dict(ev.source_metadata)
                updated_meta["is_syndicated_duplicate"] = is_syndicated
                updated_meta["independence_note"] = note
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
                    source_metadata=updated_meta,
                )

            seen_signatures.append((norm_title, ev.publisher, body_sig, excerpt_sig, ev.normalized_domain))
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
        )
