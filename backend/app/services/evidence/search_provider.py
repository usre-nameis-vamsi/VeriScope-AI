"""Configurable external search provider architecture with SSRF guard and honest mock fallback."""

from __future__ import annotations

import ipaddress
import logging
import socket
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

import requests

logger = logging.getLogger("veriscope.evidence.search")

ProviderStatus = Literal["ok", "rate_limited", "timeout", "unavailable", "error"]

_DISALLOWED_HOSTNAMES = frozenset(
    {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback", "0.0.0.0"}
)
_DISALLOWED_SUFFIXES = (".local", ".internal", ".localhost", ".arpa", ".home")


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_external_url(
    raw_url: str,
    *,
    resolve_dns: bool = False,
) -> tuple[bool, str | None, str | None]:
    """
    Validate an external URL against scheme, credential, length, and SSRF rules.

    Returns (is_safe, sanitized_url, publisher_domain).
    """
    if not isinstance(raw_url, str):
        return False, None, None

    candidate = raw_url.strip()
    if not candidate or len(candidate) > 2048:
        return False, None, None

    try:
        parsed = urlparse(candidate)
    except Exception:
        return False, None, None

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return False, None, None
    if parsed.username or parsed.password:
        return False, None, None

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname or "." not in hostname and hostname in _DISALLOWED_HOSTNAMES:
        return False, None, None
    if hostname in _DISALLOWED_HOSTNAMES or any(
        hostname.endswith(sfx) for sfx in _DISALLOWED_SUFFIXES
    ):
        return False, None, None

    # Direct IP literal check
    try:
        ip_val = ipaddress.ip_address(hostname)
        if _is_disallowed_ip(ip_val):
            return False, None, None
    except ValueError:
        if "." not in hostname:
            return False, None, None

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or (443 if scheme == "https" else 80))
            for _, _, _, _, sockaddr in infos:
                ip_str = sockaddr[0]
                if _is_disallowed_ip(ipaddress.ip_address(ip_str)):
                    return False, None, None
        except (OSError, ValueError):
            return False, None, None

    return True, candidate, hostname


@dataclass(frozen=True)
class RawSearchResult:
    """Raw search hit returned by a search provider before normalization."""

    title: str
    url: str
    snippet: str
    published_date: str | None = None
    author: str | None = None
    score: float = 0.5
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchProviderResponse:
    """Result envelope returned by a SearchProvider implementation."""

    provider_name: str
    is_mock: bool
    status: ProviderStatus
    results: list[RawSearchResult] = field(default_factory=list)
    error_message: str | None = None


class SearchProvider(ABC):
    """Abstract base class for pluggable evidence retrieval providers."""

    name: str
    is_mock: bool

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
        """Execute a search query and return normalized-ready hits or status."""

    def search_domains(
        self,
        query: str,
        *,
        include_domains: list[str],
        max_results: int = 5,
    ) -> SearchProviderResponse | None:
        """
        Optional domain-scoped search for claim-aware primary retrieval.
        Returns None when the active provider does not support domain filtering.
        """
        return None


class UnavailableSearchProvider(SearchProvider):
    """Graceful fallback when search is disabled or required credentials are missing."""

    def __init__(self, provider_name: str, reason: str) -> None:
        self.name = provider_name
        self.is_mock = False
        self.reason = reason

    def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
        return SearchProviderResponse(
            provider_name=self.name,
            is_mock=False,
            status="unavailable",
            results=[],
            error_message=self.reason,
        )


class MockSearchProvider(SearchProvider):
    """
    Clearly labelled local-development and test fixture provider.

    Never presents simulated fixture entries as verified live external research.
    """

    name = "mock"
    is_mock = True

    _FIXTURES: list[tuple[tuple[str, ...], list[RawSearchResult]]] = [
        (
            ("earth", "flat"),
            [
                RawSearchResult(
                    title="[MOCK FIXTURE] NASA Geodesy & Planetary Shape Overview",
                    url="https://mock.veriscope.example/records/earth-oblate-spheroid",
                    snippet=(
                        "Satellite measurements and geodesy confirm Earth is an oblate spheroid, "
                        "contradicting false claims that the planet is flat."
                    ),
                    published_date="2024-03-14",
                    score=0.94,
                    raw_metadata={"fixture_type": "contradicting_reference"},
                ),
                RawSearchResult(
                    title="[MOCK FIXTURE] Physics FAQ: Horizon Curvature Observations",
                    url="https://mock.veriscope.example/records/horizon-curvature",
                    snippet=(
                        "Direct orbital imagery and eclipse geometry refute flat-earth assertions "
                        "and confirm planetary curvature."
                    ),
                    published_date="2023-11-02",
                    score=0.89,
                    raw_metadata={"fixture_type": "contradicting_reference"},
                ),
            ],
        ),
        (
            ("unemployment", "percent"),
            [
                RawSearchResult(
                    title="[MOCK FIXTURE] Labor Statistics Quarterly Employment Release",
                    url="https://mock.veriscope.example/records/labor-quarterly-summary",
                    snippet=(
                        "Official quarterly labor bureau data reported unemployment fell below 5 percent "
                        "during the fourth quarter following steady payroll growth."
                    ),
                    published_date="2025-01-18",
                    score=0.91,
                    raw_metadata={"fixture_type": "supporting_reference"},
                ),
                RawSearchResult(
                    title="[MOCK FIXTURE] Economic Policy Brief: Workforce Participation Context",
                    url="https://mock.veriscope.example/records/workforce-context",
                    snippet=(
                        "Economists noted regional seasonal hiring variations in quarterly labor markets."
                    ),
                    published_date=None,
                    score=0.61,
                    raw_metadata={"fixture_type": "contextual_neutral"},
                ),
            ],
        ),
        (
            ("budget", "education"),
            [
                RawSearchResult(
                    title="[MOCK FIXTURE] State Fiscal Office Appropriations Summary",
                    url="https://mock.veriscope.example/records/state-education-budget-supporting",
                    snippet=(
                        "Confirmed budget documents show the state education budget increased by "
                        "4 percent this fiscal year."
                    ),
                    published_date="2025-07-01",
                    score=0.88,
                    raw_metadata={"fixture_type": "supporting_reference"},
                ),
                RawSearchResult(
                    title="[MOCK FIXTURE] Independent Fiscal Watchdog Analysis",
                    url="https://mock.veriscope.example/records/state-education-budget-contradicting",
                    snippet=(
                        "Inflation-adjusted analysis disputed the claim, noting real state education "
                        "funding actually decreased by 2 percent after adjustments."
                    ),
                    published_date="2025-07-12",
                    score=0.86,
                    raw_metadata={"fixture_type": "contradicting_reference"},
                ),
            ],
        ),
        (
            ("chandrayaan", "isro"),
            [
                RawSearchResult(
                    title="[MOCK FIXTURE] ISRO Chandrayaan-3 Mission Official Overview",
                    url="https://isro.gov.in/Chandrayaan3_New.html",
                    snippet=(
                        "Official ISRO release confirms Chandrayaan-3 achieved a soft landing near "
                        "the lunar south pole on August 23, 2023."
                    ),
                    published_date="2023-08-23",
                    author=None,
                    score=0.95,
                    raw_metadata={"fixture_type": "official_space_primary"},
                ),
            ],
        ),
    ]

    def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
        lowered = query.lower()
        if "no-evidence-fixture" in lowered or "unindexed obscure event" in lowered:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=True,
                status="ok",
                results=[],
            )

        for keywords, items in self._FIXTURES:
            if all(kw in lowered for kw in keywords):
                return SearchProviderResponse(
                    provider_name=self.name,
                    is_mock=True,
                    status="ok",
                    results=items[:max_results],
                )

        # Generic non-matching query returns empty evidence cleanly instead of inventing facts.
        return SearchProviderResponse(
            provider_name=self.name,
            is_mock=True,
            status="ok",
            results=[],
            error_message=(
                "Mock search provider is active (no live external search API key configured) "
                "and has no fixture matching this query."
            ),
        )


class TavilySearchProvider(SearchProvider):
    """Live Tavily Web Search API provider (requires TAVILY_API_KEY)."""

    name = "tavily"
    is_mock = False
    ENDPOINT = "https://api.tavily.com/search"

    def __init__(self, api_key: str, timeout_seconds: float = 8.0) -> None:
        self._api_key = api_key
        self._timeout = timeout_seconds

    def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
        return self._run_tavily_search(query=query, max_results=max_results, include_domains=None)

    def search_domains(
        self,
        query: str,
        *,
        include_domains: list[str],
        max_results: int = 5,
    ) -> SearchProviderResponse | None:
        clean_domains = [d.strip().lower() for d in include_domains if d and d.strip()]
        if not clean_domains:
            return None
        return self._run_tavily_search(
            query=query,
            max_results=max_results,
            include_domains=clean_domains,
        )

    def _run_tavily_search(
        self,
        *,
        query: str,
        max_results: int,
        include_domains: list[str] | None,
    ) -> SearchProviderResponse:
        ok, _, _ = validate_external_url(self.ENDPOINT, resolve_dns=False)
        if not ok:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="error",
                error_message="Provider endpoint failed URL validation.",
            )
        fetch_count = min(10, max(max_results, max_results + 3))
        request_body: dict[str, Any] = {
            "api_key": self._api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": fetch_count,
            "include_answer": False,
        }
        if include_domains:
            request_body["include_domains"] = include_domains
        try:
            resp = requests.post(
                self.ENDPOINT,
                json=request_body,
                timeout=self._timeout,
                allow_redirects=False,
            )
        except requests.Timeout:
            logger.warning("Tavily search request timed out.")
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="timeout",
                error_message="External search request timed out.",
            )
        except requests.RequestException as exc:
            logger.warning("Tavily search request failed: %s", exc.__class__.__name__)
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="error",
                error_message="External search request failed.",
            )

        if resp.status_code == 429:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="rate_limited",
                error_message="External search provider rate limit exceeded.",
            )
        if resp.status_code >= 400:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="error",
                error_message=f"External search provider returned HTTP {resp.status_code}.",
            )

        payload = resp.json()
        raw_items = payload.get("results", [])
        results: list[RawSearchResult] = []
        for item in raw_items[:fetch_count]:
            author_val = item.get("author")
            results.append(
                RawSearchResult(
                    title=str(item.get("title") or "Untitled source"),
                    url=str(item.get("url") or ""),
                    snippet=str(item.get("content") or ""),
                    published_date=(
                        str(item["published_date"]) if item.get("published_date") else None
                    ),
                    author=str(author_val).strip() if isinstance(author_val, str) and author_val.strip() else None,
                    score=float(item.get("score") or 0.5),
                    raw_metadata={
                        "provider": "tavily",
                        "targeted_domain_query": bool(include_domains),
                    },
                )
            )
        return SearchProviderResponse(
            provider_name=self.name,
            is_mock=False,
            status="ok",
            results=results,
        )


class SerperSearchProvider(SearchProvider):
    """Live Serper Google Search API provider (requires SERPER_API_KEY)."""

    name = "serper"
    is_mock = False
    ENDPOINT = "https://google.serper.dev/search"

    def __init__(self, api_key: str, timeout_seconds: float = 8.0) -> None:
        self._api_key = api_key
        self._timeout = timeout_seconds

    def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
        return self._run_serper_search(query=query, max_results=max_results, targeted=False)

    def search_domains(
        self,
        query: str,
        *,
        include_domains: list[str],
        max_results: int = 5,
    ) -> SearchProviderResponse | None:
        clean_domains = [d.strip().lower() for d in include_domains if d and d.strip()]
        if not clean_domains:
            return None
        site_filter = " OR ".join(f"site:{dom}" for dom in clean_domains[:6])
        return self._run_serper_search(
            query=f"({site_filter}) {query}",
            max_results=max_results,
            targeted=True,
        )

    def _run_serper_search(
        self, *, query: str, max_results: int, targeted: bool
    ) -> SearchProviderResponse:
        try:
            resp = requests.post(
                self.ENDPOINT,
                headers={"X-API-KEY": self._api_key, "Content-Type": "application/json"},
                json={"q": query, "num": max_results},
                timeout=self._timeout,
                allow_redirects=False,
            )
        except requests.Timeout:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="timeout",
                error_message="External search request timed out.",
            )
        except requests.RequestException:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="error",
                error_message="External search request failed.",
            )

        if resp.status_code == 429:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="rate_limited",
                error_message="External search provider rate limit exceeded.",
            )
        if resp.status_code >= 400:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="error",
                error_message=f"External search provider returned HTTP {resp.status_code}.",
            )

        payload = resp.json()
        organic = payload.get("organic", [])
        results: list[RawSearchResult] = []
        for idx, item in enumerate(organic[:max_results]):
            results.append(
                RawSearchResult(
                    title=str(item.get("title") or "Untitled source"),
                    url=str(item.get("link") or ""),
                    snippet=str(item.get("snippet") or ""),
                    published_date=str(item["date"]) if item.get("date") else None,
                    score=max(0.1, round(1.0 - idx * 0.1, 2)),
                    raw_metadata={"provider": "serper", "targeted_domain_query": targeted},
                )
            )
        return SearchProviderResponse(
            provider_name=self.name,
            is_mock=False,
            status="ok",
            results=results,
        )


class WikipediaSearchProvider(SearchProvider):
    """Public MediaWiki search API provider (read-only encyclopedic context, no key required)."""

    name = "wikipedia"
    is_mock = False
    ENDPOINT = "https://en.wikipedia.org/w/api.php"

    def __init__(self, timeout_seconds: float = 8.0) -> None:
        self._timeout = timeout_seconds

    def search(self, query: str, max_results: int = 5) -> SearchProviderResponse:
        try:
            resp = requests.get(
                self.ENDPOINT,
                headers={"User-Agent": "VeriScopeAI/1.0 (Research Prototype)"},
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": max_results,
                    "format": "json",
                    "utf8": 1,
                },
                timeout=self._timeout,
                allow_redirects=False,
            )
        except requests.Timeout:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="timeout",
                error_message="Wikipedia search timed out.",
            )
        except requests.RequestException:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="error",
                error_message="Wikipedia search request failed.",
            )

        if resp.status_code == 429:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="rate_limited",
                error_message="Wikipedia API rate limit exceeded.",
            )
        if resp.status_code >= 400:
            return SearchProviderResponse(
                provider_name=self.name,
                is_mock=False,
                status="error",
                error_message=f"Wikipedia API returned HTTP {resp.status_code}.",
            )

        data = resp.json()
        hits = data.get("query", {}).get("search", [])
        results: list[RawSearchResult] = []
        for idx, item in enumerate(hits[:max_results]):
            title = str(item.get("title") or "").strip()
            slug = title.replace(" ", "_")
            url = f"https://en.wikipedia.org/wiki/{slug}" if slug else ""
            results.append(
                RawSearchResult(
                    title=title or "Wikipedia Article",
                    url=url,
                    snippet=str(item.get("snippet") or ""),
                    published_date=(
                        str(item["timestamp"])[:10] if item.get("timestamp") else None
                    ),
                    score=max(0.2, round(0.9 - idx * 0.1, 2)),
                    raw_metadata={"provider": "wikipedia", "pageid": item.get("pageid")},
                )
            )
        return SearchProviderResponse(
            provider_name=self.name,
            is_mock=False,
            status="ok",
            results=results,
        )


def create_search_provider(
    *,
    provider_mode: str = "auto",
    tavily_api_key: str | None = None,
    serper_api_key: str | None = None,
    timeout_seconds: float = 8.0,
) -> SearchProvider:
    """Instantiate configured search provider without inventing missing credentials."""
    mode = provider_mode.strip().lower()
    if mode == "disabled":
        return UnavailableSearchProvider("disabled", "External evidence search is disabled.")
    if mode == "mock":
        return MockSearchProvider()
    if mode == "wikipedia":
        return WikipediaSearchProvider(timeout_seconds=timeout_seconds)
    if mode == "tavily":
        if not tavily_api_key:
            return UnavailableSearchProvider(
                "tavily",
                "EVIDENCE_SEARCH_PROVIDER=tavily requires TAVILY_API_KEY.",
            )
        return TavilySearchProvider(tavily_api_key, timeout_seconds=timeout_seconds)
    if mode == "serper":
        if not serper_api_key:
            return UnavailableSearchProvider(
                "serper",
                "EVIDENCE_SEARCH_PROVIDER=serper requires SERPER_API_KEY.",
            )
        return SerperSearchProvider(serper_api_key, timeout_seconds=timeout_seconds)

    # Auto mode: prefer configured live API keys; otherwise clearly labelled mock provider.
    if tavily_api_key:
        return TavilySearchProvider(tavily_api_key, timeout_seconds=timeout_seconds)
    if serper_api_key:
        return SerperSearchProvider(serper_api_key, timeout_seconds=timeout_seconds)
    return MockSearchProvider()
