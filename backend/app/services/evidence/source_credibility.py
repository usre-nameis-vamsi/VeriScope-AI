"""Transparent source credibility, domain normalization, and document-aware classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SourceTier = Literal["primary", "secondary"]
MetadataCompleteness = Literal["complete", "partial", "minimal"]
OfficialStatus = Literal[
    "official_primary_record",
    "original_research_or_dataset",
    "secondary_academic_literature",
    "recognized_secondary_reporting",
    "general_web",
    "simulated_mock",
]
SourceQualityLevel = Literal[
    "high_provenance",
    "standard_provenance",
    "limited_provenance",
]

_DELIVERY_SUBDOMAINS = frozenset(
    {"www", "m", "amp", "mobile", "news", "en", "edition", "web", "portal", "link"}
)

_MULTI_PART_PUBLIC_SUFFIXES = frozenset(
    {
        "gov.in",
        "nic.in",
        "ac.in",
        "edu.in",
        "co.in",
        "org.in",
        "gov.uk",
        "ac.uk",
        "co.uk",
        "org.uk",
        "gov.au",
        "edu.au",
        "com.au",
        "gc.ca",
        "go.jp",
        "or.jp",
        "ac.jp",
        "gov.cn",
        "edu.cn",
    }
)

_KNOWN_PUBLISHERS: dict[str, str] = {
    "isro.gov.in": "ISRO (Indian Space Research Organisation)",
    "nasa.gov": "NASA",
    "esa.int": "European Space Agency (ESA)",
    "jaxa.jp": "JAXA (Japan Aerospace Exploration Agency)",
    "pib.gov.in": "Press Information Bureau (Govt. of India)",
    "who.int": "World Health Organization (WHO)",
    "cdc.gov": "U.S. Centers for Disease Control and Prevention (CDC)",
    "nih.gov": "U.S. National Institutes of Health (NIH)",
    "fda.gov": "U.S. Food and Drug Administration (FDA)",
    "data.gov": "U.S. Government Open Data",
    "noaa.gov": "NOAA",
    "usgs.gov": "USGS",
    "bls.gov": "U.S. Bureau of Labor Statistics (BLS)",
    "census.gov": "U.S. Census Bureau",
    "sec.gov": "U.S. SEC",
    "congress.gov": "U.S. Congress",
    "whitehouse.gov": "The White House",
    "archives.gov": "U.S. National Archives (NARA)",
    "loc.gov": "Library of Congress",
    "dol.gov": "U.S. Department of Labor",
    "irs.gov": "Internal Revenue Service (IRS)",
    "treasury.gov": "U.S. Department of the Treasury",
    "fiscaldata.treasury.gov": "U.S. Treasury Fiscal Data",
    "gao.gov": "U.S. Government Accountability Office (GAO)",
    "cbo.gov": "Congressional Budget Office (CBO)",
    "federalreserve.gov": "Federal Reserve",
    "nist.gov": "NIST",
    "usa.gov": "USA.gov",
    "supremecourt.gov": "Supreme Court of the United States",
    "britannica.com": "Encyclopaedia Britannica",
    "nationalgeographic.com": "National Geographic",
    "rbi.org.in": "Reserve Bank of India (RBI)",
    "un.org": "United Nations",
    "ipcc.ch": "IPCC",
    "cern.ch": "CERN",
    "nature.com": "Nature",
    "science.org": "Science (AAAS)",
    "nejm.org": "New England Journal of Medicine",
    "thelancet.com": "The Lancet",
    "arxiv.org": "arXiv",
    "springer.com": "Springer",
    "sciencedirect.com": "ScienceDirect",
    "reuters.com": "Reuters",
    "apnews.com": "Associated Press (AP)",
    "bbc.com": "BBC News",
    "bbc.co.uk": "BBC News",
    "npr.org": "NPR",
    "pbs.org": "PBS",
    "nytimes.com": "The New York Times",
    "washingtonpost.com": "The Washington Post",
    "thehindu.com": "The Hindu",
    "indianexpress.com": "The Indian Express",
    "wikipedia.org": "Wikipedia",
    "snopes.com": "Snopes",
    "politifact.com": "PolitiFact",
    "factcheck.org": "FactCheck.org",
    "mock.veriscope.example": "VeriScope Mock Fixture",
}

_OFFICIAL_SPACE_DOMAINS = frozenset({"isro.gov.in", "nasa.gov", "esa.int", "jaxa.jp"})

_PRIMARY_OFFICIAL_DOMAINS = frozenset(
    {
        "isro.gov.in",
        "nasa.gov",
        "esa.int",
        "jaxa.jp",
        "pib.gov.in",
        "who.int",
        "cdc.gov",
        "nih.gov",
        "fda.gov",
        "data.gov",
        "noaa.gov",
        "usgs.gov",
        "bls.gov",
        "census.gov",
        "sec.gov",
        "congress.gov",
        "whitehouse.gov",
        "archives.gov",
        "loc.gov",
        "dol.gov",
        "irs.gov",
        "treasury.gov",
        "fiscaldata.treasury.gov",
        "gao.gov",
        "cbo.gov",
        "federalreserve.gov",
        "nist.gov",
        "usa.gov",
        "supremecourt.gov",
        "rbi.org.in",
        "un.org",
        "ipcc.ch",
        "cern.ch",
    }
)

# Academic & scientific platforms requiring document-level checks (never blanket primary)
_SECONDARY_ACADEMIC_PUBLISHERS = frozenset(
    {
        "springer.com",
        "sciencedirect.com",
        "wiley.com",
        "tandfonline.com",
        "oup.com",
        "sagepub.com",
        "frontiersin.org",
        "mdpi.com",
        "researchgate.net",
    }
)

_RESEARCH_JOURNAL_OR_DATASET_DOMAINS = frozenset(
    {
        "nature.com",
        "science.org",
        "nejm.org",
        "thelancet.com",
        "arxiv.org",
        "doi.org",
        "ieee.org",
        "zenodo.org",
    }
)

_RECOGNIZED_SECONDARY_DOMAINS = frozenset(
    {
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
        "npr.org",
        "pbs.org",
        "nytimes.com",
        "washingtonpost.com",
        "thehindu.com",
        "indianexpress.com",
        "snopes.com",
        "politifact.com",
        "factcheck.org",
        "wikipedia.org",
        "space.com",
        "scientificamerican.com",
        "britannica.com",
        "nationalgeographic.com",
    }
)

_LOW_PROVENANCE_SOCIAL_DOMAINS = frozenset(
    {
        "instagram.com",
        "facebook.com",
        "threads.com",
        "threads.net",
        "tiktok.com",
        "x.com",
        "twitter.com",
        "youtube.com",
        "youtu.be",
        "reddit.com",
        "quora.com",
        "pinterest.com",
    }
)

_GOVERNMENT_SUFFIXES = (
    ".gov",
    ".gov.in",
    ".nic.in",
    ".gov.uk",
    ".gov.au",
    ".gc.ca",
    ".europa.eu",
    ".mil",
)

_ACADEMIC_SUFFIXES = (
    ".edu",
    ".ac.uk",
    ".ac.in",
    ".edu.au",
    ".ac.jp",
)

_SECONDARY_ACADEMIC_CUES = (
    "literature review",
    "systematic review",
    "scoping review",
    "meta-analysis",
    "review article",
    "book chapter",
    "encyclopedia",
    "textbook",
    "/chapter/",
    "/referenceworkentry/",
    "/book/",
)

_SECONDARY_LITERATURE_CUES = _SECONDARY_ACADEMIC_CUES + (
    "commentary",
    "editorial",
    "perspective",
    "opinion",
    "newsletter",
    "/news/",
    "/blog/",
)

_OFFICIAL_SECONDARY_PAGE_CUES = (
    "/blog/",
    "/blogs/",
    "/opinion/",
    "/editorial/",
    "/commentary/",
    "/feature-stories/",
    "/feature-story/",
    "/image-article/apod",
    "astronomy picture of the day",
    "?search=",
    "?q=",
    "/search",
    "/audience/forstudents",
    "/for-kids",
    "/kids/",
    "/edu/",
    "/education/",
    "/learning-resources/",
    "/stem/",
    "/lesson",
    "/faq",
    "/glossary",
    "/podcast",
    "spaceplace.nasa.gov",
    "starchild.gsfc.nasa.gov",
    "climatekids.nasa.gov",
    "for kids",
    "for students",
    "for educators",
    "educational material",
    "educational materials",
    "educational resource",
    "educational resources",
    "teachers guide",
    "classroom",
    "lesson plan",
    "unit plan",
    "unitplan",
    "workbook",
    "study guide",
    "frequently asked questions",
    "/catdir/",
    "/exhibits/",
    "/item/",
    "book description",
    "publisher description",
    "bibliographic",
    "table of contents",
    "catalog record",
    "about this item",
    "national geographic",
    "exhibition guide",
    "commentary:",
    "editorial:",
    "opinion:",
    "blog post",
    "feature story",
    "news roundup",
    "newsletter",
    "summary of third-party",
    "summary of media",
)

_PRIMARY_OFFICIAL_DOC_CUES = (
    "official statement",
    "official release",
    "press release",
    "mission release",
    "official data",
    "official report",
    "official overview",
    "situation report",
    "statistical release",
    "executive order",
    "proclamation",
    "bulletin",
    "/press-release",
    "/situation-reports/",
    "/datasets/",
    "/data/",
    "/speeches/",
)

_ORIGINAL_RESEARCH_CUES = (
    "randomized controlled trial",
    "clinical trial",
    "cohort study",
    "primary dataset",
    "raw data",
    "we measured",
    "we conducted",
    "experimental results",
    "observational data",
    "survey data",
    "clinicaltrials.gov",
)


@dataclass(frozen=True)
class SourceCredibilityAssessment:
    """Transparent provenance and source-quality profile for a single evidence item."""

    raw_domain: str
    normalized_domain: str
    publisher: str
    source_tier: SourceTier
    official_status: OfficialStatus
    source_quality_level: SourceQualityLevel
    source_quality_rationale: str
    metadata_completeness: MetadataCompleteness
    author: str | None
    is_official_space_agency: bool
    priority_boost: float


def normalize_publisher_domain(raw_domain: str) -> str:
    """
    Normalize a domain to its canonical publisher identity.

    Preserves multi-part public suffixes such as `isro.gov.in` and `bbc.co.uk`
    and collapses subdomains such as `www.nasa.gov`, `science.nasa.gov`, or `link.springer.com`.
    """
    host = raw_domain.strip().lower().rstrip(".")
    if not host:
        return ""

    parts = [p for p in host.split(".") if p]
    while len(parts) > 2 and parts[0] in _DELIVERY_SUBDOMAINS:
        candidate_rest = ".".join(parts[1:])
        if candidate_rest in _MULTI_PART_PUBLIC_SUFFIXES:
            break
        parts = parts[1:]

    if len(parts) >= 3 and ".".join(parts[-2:]) in _MULTI_PART_PUBLIC_SUFFIXES:
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host


def resolve_publisher_name(normalized_domain: str) -> str:
    """Return known institutional name or clean domain fallback without fabricating."""
    if normalized_domain in _KNOWN_PUBLISHERS:
        return _KNOWN_PUBLISHERS[normalized_domain]
    if not normalized_domain:
        return "Unknown Publisher"
    return normalized_domain


def assess_source_credibility(
    *,
    raw_domain: str,
    url: str,
    title: str,
    excerpt: str,
    publication_date: str | None,
    author: str | None,
    is_mock: bool,
    raw_metadata: dict | None = None,
) -> SourceCredibilityAssessment:
    """Assess transparent source provenance, document tier, and metadata completeness."""
    norm_domain = normalize_publisher_domain(raw_domain)
    publisher = resolve_publisher_name(norm_domain)
    clean_author = author.strip() if isinstance(author, str) and author.strip() else None
    has_date = bool(publication_date and publication_date.strip())
    has_author = clean_author is not None
    has_body = len(excerpt.strip()) >= 30

    if has_date and has_author and has_body:
        completeness: MetadataCompleteness = "complete"
    elif has_date or has_author or has_body:
        completeness = "partial"
    else:
        completeness = "minimal"

    raw_meta = raw_metadata or {}
    lower_url = url.lower()
    lower_raw_domain = raw_domain.lower()
    combined_text = f"{title} {excerpt} {lower_url}".lower()

    is_gov_suffix = any(norm_domain.endswith(sfx) for sfx in _GOVERNMENT_SUFFIXES)
    is_acad_suffix = any(norm_domain.endswith(sfx) for sfx in _ACADEMIC_SUFFIXES)
    is_official_press = any(
        lower_raw_domain.startswith(prefix)
        for prefix in ("ir.", "investor.", "press.", "official.")
    ) or "/press-release" in lower_url

    has_secondary_lit_cue = any(cue in combined_text for cue in _SECONDARY_LITERATURE_CUES)
    has_secondary_acad_cue = any(cue in combined_text for cue in _SECONDARY_ACADEMIC_CUES)
    has_official_secondary_cue = any(
        cue in combined_text for cue in _OFFICIAL_SECONDARY_PAGE_CUES
    ) or has_secondary_acad_cue
    has_primary_official_cue = any(cue in combined_text for cue in _PRIMARY_OFFICIAL_DOC_CUES)
    has_original_research_cue = any(cue in combined_text for cue in _ORIGINAL_RESEARCH_CUES)

    if is_mock:
        fixture_type = str(raw_meta.get("fixture_type", ""))
        is_primary_fixture = (
            "office" in title.lower() or "nasa" in title.lower() or "isro" in title.lower()
        )
        tier: SourceTier = "primary" if is_primary_fixture else "secondary"
        official_status: OfficialStatus = "simulated_mock"
        quality_level: SourceQualityLevel = "limited_provenance"
        boost = 0.25 if tier == "primary" else 0.0
        rationale = (
            f"Simulated mock fixture ({fixture_type or 'test'}); not a verified external publisher. "
            f"Classified as {tier} fixture; publication date "
            + ("present." if has_date else "unavailable.")
        )
        return SourceCredibilityAssessment(
            raw_domain=raw_domain,
            normalized_domain=norm_domain,
            publisher=publisher,
            source_tier=tier,
            official_status=official_status,
            source_quality_level=quality_level,
            source_quality_rationale=rationale,
            metadata_completeness=completeness,
            author=clean_author,
            is_official_space_agency=False,
            priority_boost=boost,
        )

    is_space_agency = norm_domain in _OFFICIAL_SPACE_DOMAINS
    official_downgraded_note: str | None = None
    is_search_result_url = (
        "?search=" in lower_url
        or "?q=" in lower_url
        or lower_url.rstrip("/").endswith("/search")
        or "/search?" in lower_url
    )
    if is_search_result_url:
        tier = "secondary"
        official_status = "general_web"
        quality_level = "limited_provenance"
        boost = -0.35
        official_downgraded_note = (
            f"Site-search results URL ({norm_domain}) is not a standalone primary record or article"
        )
    elif norm_domain in _PRIMARY_OFFICIAL_DOMAINS or is_gov_suffix:
        # Classify the specific document, not solely its domain: secondary reviews, blogs,
        # student guides, FAQs, and commentary hosted on official domains stay secondary.
        if (has_official_secondary_cue and not has_primary_official_cue and not has_original_research_cue) or (
            has_secondary_acad_cue and not has_original_research_cue
        ):
            tier = "secondary"
            official_status = (
                "secondary_academic_literature"
                if has_secondary_acad_cue
                else "recognized_secondary_reporting"
            )
            quality_level = "standard_provenance" if has_date else "limited_provenance"
            boost = 0.10
            official_downgraded_note = (
                f"Document hosted on official domain ({norm_domain}) reflects a secondary summary, "
                "review, commentary, or educational page rather than an original primary record or study"
            )
        elif has_original_research_cue and not has_primary_official_cue:
            tier = "primary"
            official_status = "original_research_or_dataset"
            quality_level = "high_provenance" if has_date else "standard_provenance"
            boost = 0.40
        else:
            tier = "primary"
            official_status = "official_primary_record"
            quality_level = "high_provenance" if has_date else "standard_provenance"
            boost = 0.45 if is_space_agency else 0.35
    elif norm_domain in _SECONDARY_ACADEMIC_PUBLISHERS:
        # Academic publishers such as Springer host secondary reviews/chapters; do not auto-mark primary.
        tier = "secondary"
        official_status = "secondary_academic_literature"
        quality_level = "high_provenance" if (has_date and has_author) else "standard_provenance"
        boost = 0.14
    elif (norm_domain in _RESEARCH_JOURNAL_OR_DATASET_DOMAINS or is_acad_suffix) and (
        has_original_research_cue and not has_secondary_lit_cue
    ):
        tier = "primary"
        official_status = "original_research_or_dataset"
        quality_level = "high_provenance" if has_date else "standard_provenance"
        boost = 0.28
    elif norm_domain in _RESEARCH_JOURNAL_OR_DATASET_DOMAINS or is_acad_suffix:
        # Academic/university pages lacking primary dataset cues (or tagged as reviews/news) stay secondary.
        tier = "secondary"
        official_status = "secondary_academic_literature"
        quality_level = "standard_provenance" if has_date else "limited_provenance"
        boost = 0.10
    elif is_official_press:
        tier = "primary"
        official_status = "official_primary_record"
        quality_level = "standard_provenance"
        boost = 0.18
    elif norm_domain in _LOW_PROVENANCE_SOCIAL_DOMAINS:
        tier = "secondary"
        official_status = "general_web"
        quality_level = "limited_provenance"
        boost = -0.35
        official_downgraded_note = (
            f"Social media or user-generated platform ({norm_domain}) downranked below institutional and reference sources"
        )
    elif norm_domain in _RECOGNIZED_SECONDARY_DOMAINS:
        tier = "secondary"
        official_status = "recognized_secondary_reporting"
        quality_level = "high_provenance" if has_date else "standard_provenance"
        boost = 0.12
    else:
        tier = "secondary"
        official_status = "general_web"
        quality_level = "standard_provenance" if has_date else "limited_provenance"
        boost = 0.0

    if has_date:
        boost += 0.06
    if has_author:
        boost += 0.03

    status_text = {
        "official_primary_record": "Official government or institutional primary record",
        "original_research_or_dataset": "Original empirical study or primary research dataset",
        "secondary_academic_literature": "Secondary academic literature, review, or university publication (not auto-promoted to primary)",
        "recognized_secondary_reporting": "Recognized secondary news reporting or reference material",
        "general_web": "General web source (unverified institutional status)",
        "simulated_mock": "Simulated mock source",
    }[official_status]

    date_note = (
        f"publication date present ({publication_date})"
        if has_date
        else "publication date unavailable"
    )
    author_note = f"author: {clean_author}" if has_author else "author unavailable"
    rationale = (
        (
            f"{official_downgraded_note}; "
            if official_downgraded_note is not None
            else f"{status_text} ({norm_domain}); "
        )
        + f"categorized as {tier} source; {date_note}; {author_note}. "
        + "Provenance reflects document metadata only, not factual truth."
    )

    return SourceCredibilityAssessment(
        raw_domain=raw_domain,
        normalized_domain=norm_domain,
        publisher=publisher,
        source_tier=tier,
        official_status=official_status,
        source_quality_level=quality_level,
        source_quality_rationale=rationale,
        metadata_completeness=completeness,
        author=clean_author,
        is_official_space_agency=is_space_agency,
        priority_boost=round(boost, 4),
    )
