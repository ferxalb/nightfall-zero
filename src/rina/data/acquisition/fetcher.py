"""Bounded, polite, SSRF-aware HTTPS acquisition.

Network access is behind the ``Transport`` protocol so the policy logic is
unit-testable without network. The real transport (``UrllibTransport``) never
follows redirects itself, requests ``Accept-Encoding: identity`` (so no
decompression bomb is possible), enforces a hard byte cap while streaming, and
applies a timeout. Downloaded bytes are never executed or interpreted.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

from rina.data.acquisition.sources import SourceRegistration
from rina.data.acquisition.store import AcquisitionRecord, RawStore
from rina.data.acquisition.urlguard import Resolver, UnsafeURLError, system_resolver, validate_url

USER_AGENT = "nightfall-zero-research-acquirer/0.1 (non-commercial research)"
MAX_REDIRECTS = 3
MAX_RETRIES = 3
MAX_RETRY_AFTER_S = 60.0
TIMEOUT_S = 30.0
_REDIRECTS = {301, 302, 303, 307, 308}
_RETRYABLE = {429, 500, 502, 503, 504}

# Magic prefixes of content that must never be archived as a "document".
_FORBIDDEN_MAGIC = (
    (b"MZ", "windows executable"),
    (b"\x7fELF", "ELF executable"),
    (b"\xcf\xfa\xed\xfe", "mach-o executable"),
    (b"\xca\xfe\xba\xbe", "mach-o/java class"),
    (b"PK\x03\x04", "zip archive"),
    (b"\x1f\x8b", "gzip archive"),
    (b"BZh", "bzip2 archive"),
    (b"7z\xbc\xaf", "7z archive"),
    (b"\xd0\xcf\x11\xe0", "OLE office document (macros)"),
)


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict[str, str]  # lower-cased names
    body: bytes


class Transport(Protocol):
    def get(self, url: str, pinned_ip: str, max_bytes: int, timeout: float) -> Response: ...


class SizeLimitExceeded(Exception):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return None


class UrllibTransport:
    """Stdlib transport. Redirects surface as HTTP errors for the caller to vet."""

    def get(self, url: str, pinned_ip: str, max_bytes: int, timeout: float) -> Response:
        # url is https + allowlisted + public-IP checked by validate_url before this call
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})  # noqa: S310
        opener = urllib.request.build_opener(_NoRedirect)
        try:
            resp = opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as err:
            return Response(err.code, {k.lower(): v for k, v in err.headers.items()}, b"")
        with resp:
            declared = resp.headers.get("Content-Length")
            if declared is not None and declared.isdigit() and int(declared) > max_bytes:
                raise SizeLimitExceeded(f"declared length {declared} > {max_bytes}")
            body = resp.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise SizeLimitExceeded(f"body exceeds {max_bytes} bytes")
            return Response(resp.status, {k.lower(): v for k, v in resp.headers.items()}, body)


def sniff_problem(data: bytes, content_type: str) -> str | None:
    """Return a reason if the payload looks unsafe/mismatched, else None."""
    for magic, name in _FORBIDDEN_MAGIC:
        if data.startswith(magic):
            return f"forbidden payload: {name}"
    if content_type == "application/pdf":
        return None if data.startswith(b"%PDF-") else "declared PDF lacks %PDF- header"
    if content_type.startswith("text/") or content_type.endswith(("xml", "json")):
        if b"\x00" in data[:8192]:
            return "declared text contains NUL bytes"
    return None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Acquirer:
    def __init__(
        self,
        store: RawStore,
        source: SourceRegistration,
        transport: Transport | None = None,
        resolver: Resolver = system_resolver,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store, self.source = store, source
        self.transport = transport or UrllibTransport()
        self.resolver, self._sleep, self._clock = resolver, sleep, clock
        self._last_request: float | None = None
        self._robots: dict[str, RobotFileParser | None] = {}

    def _throttle(self) -> None:
        if self._last_request is not None:
            wait = self.source.min_interval_seconds - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def _request(self, url: str) -> Response:
        """One validated GET with bounded retries (no redirect following)."""
        _, ip = validate_url(url, self.source.allowed_hosts, self.resolver)
        last_exc: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            self._throttle()
            try:
                resp = self.transport.get(url, ip, self.source.max_bytes, TIMEOUT_S)
            except SizeLimitExceeded:
                raise
            except (OSError, TimeoutError) as exc:
                last_exc = exc
            else:
                if resp.status not in _RETRYABLE:
                    return resp
                last_exc = RuntimeError(f"HTTP {resp.status}")
                ra = resp.headers.get("retry-after", "")
                if ra.isdigit():
                    self._sleep(min(float(ra), MAX_RETRY_AFTER_S))
            if attempt < MAX_RETRIES:
                self._sleep(min(2.0**attempt, MAX_RETRY_AFTER_S))
        raise RuntimeError(f"giving up on {url} after {MAX_RETRIES + 1} attempts: {last_exc}")

    def _robots_allows(self, url: str) -> bool:
        """Fail closed: unreadable robots.txt (other than 404) denies access."""
        parts = urlsplit(url)
        origin = f"https://{parts.hostname}"
        if origin not in self._robots:
            try:
                resp = self._request(f"{origin}/robots.txt")
            except (UnsafeURLError, RuntimeError, SizeLimitExceeded):
                self._robots[origin] = None
            else:
                if resp.status == 404:
                    self._robots[origin] = RobotFileParser()
                    self._robots[origin].parse([])
                elif resp.status == 200:
                    rp = RobotFileParser()
                    rp.parse(resp.body.decode("utf-8", "replace").splitlines())
                    self._robots[origin] = rp
                else:
                    self._robots[origin] = None
        rp = self._robots[origin]
        return rp is not None and rp.can_fetch(USER_AGENT, url)

    def acquire(self, url: str) -> AcquisitionRecord:
        """Fetch ``url`` and archive it (or quarantine it). Never approves."""

        def quarantine(final: str, data: bytes, ctype: str, reason: str) -> AcquisitionRecord:
            return self.store.archive(
                source_id=self.source.source_id,
                url=url,
                final_url=final,
                data=data,
                content_type=ctype,
                retrieved_at=_now(),
                quarantine_reason=reason,
            )

        current = url
        for _ in range(MAX_REDIRECTS + 1):
            validate_url(current, self.source.allowed_hosts, self.resolver)  # every hop, before any I/O
            if not self._robots_allows(current):
                raise PermissionError(f"robots.txt disallows or is unreadable for {current}")
            resp = self._request(current)
            if resp.status in _REDIRECTS:
                location = resp.headers.get("location")
                if not location:
                    raise RuntimeError("redirect without Location")
                current = urljoin(current, location)  # re-validated by _request
                continue
            break
        else:
            raise RuntimeError(f"more than {MAX_REDIRECTS} redirects from {url}")

        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {current}")
        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype not in self.source.allowed_content_types:
            return quarantine(current, resp.body, ctype or "missing", f"content-type not allowed: {ctype!r}")
        problem = sniff_problem(resp.body, ctype)
        if problem:
            return quarantine(current, resp.body, ctype, problem)
        if not resp.body:
            return quarantine(current, resp.body, ctype, "empty body")
        return self.store.archive(
            source_id=self.source.source_id,
            url=url,
            final_url=current,
            data=resp.body,
            content_type=ctype,
            retrieved_at=_now(),
        )
