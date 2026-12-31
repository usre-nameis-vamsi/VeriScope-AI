"""Lightweight process-local bounded rate limiting and trusted reverse-proxy IP resolution."""

from __future__ import annotations

import ipaddress
import math
import threading
import time
from collections import OrderedDict, deque
from typing import Iterable

from fastapi import Request

from backend.app.core.security import TokenError, decode_access_token


class RateLimitExceededError(Exception):
    """Raised when a client exceeds a configured sliding-window limit."""

    def __init__(self, message: str, *, retry_after_seconds: int = 60, bucket: str = "api") -> None:
        super().__init__(message)
        self.message = message
        self.retry_after_seconds = max(1, int(retry_after_seconds))
        self.bucket = bucket


class BoundedRateLimiter:
    """
    Thread-safe, memory-bounded sliding-window rate limiter for single-instance deployment.

    Tracks at most `max_keys` active buckets in LRU order and prunes expired timestamps.
    Note: Process-local state is not shared across multiple independent worker processes.
    """

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: int = 60,
        max_keys: int = 4096,
        bucket: str = "api",
    ) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self.max_keys = max(64, int(max_keys))
        self.bucket = bucket
        self._lock = threading.Lock()
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits.get(key)
            if dq is None:
                dq = deque()
                self._hits[key] = dq
            else:
                self._hits.move_to_end(key)

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= self.max_requests:
                oldest = dq[0]
                retry_after = max(1, int(math.ceil((oldest + self.window_seconds) - now)))
                raise RateLimitExceededError(
                    f"Rate limit exceeded for '{self.bucket}' ({self.max_requests} requests per {self.window_seconds}s). Retry in {retry_after}s.",
                    retry_after_seconds=retry_after,
                    bucket=self.bucket,
                )

            dq.append(now)

            # Evict oldest idle buckets when exceeding bounded capacity
            while len(self._hits) > self.max_keys:
                self._hits.popitem(last=False)

    def is_exhausted(self, key: str) -> bool:
        """Return True if `key` has already consumed its full window budget without recording a hit."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits.get(key)
            if not dq:
                return False
            while dq and dq[0] <= cutoff:
                dq.popleft()
            return len(dq) >= self.max_requests


def _ip_in_trusted_nets(
    ip_str: str,
    trusted_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    return any(ip_obj in net for net in trusted_networks)


def parse_trusted_proxy_networks(
    entries: Iterable[str],
) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for raw in entries:
        item = raw.strip()
        if not item:
            continue
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return nets


def resolve_client_ip(
    request: Request,
    trusted_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> str:
    """
    Resolve caller IP safely without trusting spoofed X-Forwarded-For headers from
    untrusted sources. Only parses X-Forwarded-For when direct peer is a trusted proxy.
    """
    direct_host = request.client.host if request.client and request.client.host else "unknown"
    if not trusted_networks or not _ip_in_trusted_nets(direct_host, trusted_networks):
        return direct_host

    xff = request.headers.get("x-forwarded-for")
    if not xff:
        return direct_host

    hops = [part.strip() for part in xff.split(",") if part.strip()]
    # Walk right-to-left skipping trusted reverse proxies until the outermost client IP
    for hop in reversed(hops):
        if not _ip_in_trusted_nets(hop, trusted_networks):
            try:
                ipaddress.ip_address(hop)
                return hop
            except ValueError:
                return direct_host
    return hops[0] if hops else direct_host


def resolve_rate_limit_identity(
    request: Request,
    *,
    trusted_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
    jwt_secret_key: str,
    jwt_algorithm: str,
) -> str:
    """Use authenticated JWT subject when valid; otherwise resolved client IP."""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            try:
                payload = decode_access_token(
                    token,
                    secret_key=jwt_secret_key,
                    algorithm=jwt_algorithm,
                )
                sub = payload.get("sub")
                if isinstance(sub, str) and sub:
                    return f"user:{sub}"
            except TokenError:
                pass
    return f"ip:{resolve_client_ip(request, trusted_networks)}"
