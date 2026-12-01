"""IP-pinned HTTPS transport (ADR-0005).

Why this exists: validating a hostname and then handing it to an HTTP stack that
resolves it again lets a hostile DNS server answer differently the second time
(DNS rebinding). Here the caller passes the *already vetted* addresses and this
module connects to exactly those, never calling the resolver:

* TCP connects to a vetted IP literal (each address re-classified at connect
  time, and the connected peer is compared to what was requested).
* TLS uses the original hostname for SNI and certificate/hostname verification
  (``ssl.create_default_context``: CERT_REQUIRED, check_hostname, TLS >= 1.2),
  so pinning the IP does not weaken authentication of the server.
* The ``Host`` header is the original hostname.
* No proxy variables are consulted (``http.client`` is used directly; an
  environment proxy would otherwise re-introduce independent resolution).
* Redirects are never followed; the caller re-validates every hop.
* ``Accept-Encoding: identity``, hard byte cap, per-operation timeout and an
  overall wall-clock deadline enforced by a watchdog (slow-drip defence).
"""

from __future__ import annotations

import http.client
import socket
import ssl
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

from rina.data.acquisition.urlguard import UnsafeURLError, ip_problem

USER_AGENT = "nightfall-zero-research-acquirer/0.1 (non-commercial research)"
DEFAULT_TOTAL_DEADLINE_S = 120.0
_CHUNK = 64 * 1024


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict[str, str]  # lower-cased names
    body: bytes


class SizeLimitExceeded(Exception):
    pass


class DeadlineExceeded(OSError):
    pass


class Transport(Protocol):
    def get(self, url: str, pinned_ips: Sequence[str], max_bytes: int, timeout: float) -> Response: ...


def default_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()  # CERT_REQUIRED + check_hostname
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def _same_ip(a: str, b: str) -> bool:
    import ipaddress

    return ipaddress.ip_address(a) == ipaddress.ip_address(b)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        host: str,
        pinned_ips: Sequence[str],
        timeout: float,
        context: ssl.SSLContext,
        ip_check: Callable[[str], str | None],
        port: int = 443,
    ) -> None:
        super().__init__(host, port, timeout=timeout, context=context)
        self._pinned_ips = list(pinned_ips)
        self._ip_check = ip_check

    def connect(self) -> None:
        last: Exception | None = None
        for ip in self._pinned_ips:
            problem = self._ip_check(ip)
            if problem:  # fail closed even if the caller passed a bad address
                raise UnsafeURLError(f"refusing to connect to {ip}: {problem}")
            family = socket.AF_INET6 if ":" in ip else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_STREAM)
            try:
                sock.settimeout(self.timeout)
                sock.connect((ip, self.port))
                peer = sock.getpeername()[0]
                if not _same_ip(peer, ip):
                    raise OSError(f"connected peer {peer} differs from pinned {ip}")
                # SNI + certificate hostname check use the ORIGINAL hostname, not the IP.
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)  # type: ignore[attr-defined]
                return
            except (OSError, ssl.SSLError) as exc:
                sock.close()
                if isinstance(exc, ssl.SSLCertVerificationError):
                    raise  # an identity failure is never retried against another address
                last = exc
        raise OSError(f"could not connect to any pinned address: {last}")


class PinnedHTTPSTransport:
    """HTTPS GET to pre-vetted addresses. See module docstring for guarantees."""

    def __init__(
        self,
        ssl_context: ssl.SSLContext | None = None,
        total_deadline_s: float = DEFAULT_TOTAL_DEADLINE_S,
        ip_check: Callable[[str], str | None] = ip_problem,
        port: int = 443,  # tests only; Acquirer URLs are restricted to 443 by check_url
    ) -> None:
        self._port = port
        self._ctx = ssl_context or default_ssl_context()
        self._deadline = total_deadline_s
        self._ip_check = ip_check  # tests may relax this for loopback; Acquirer never does

    def get(self, url: str, pinned_ips: Sequence[str], max_bytes: int, timeout: float) -> Response:
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            raise UnsafeURLError("transport accepts only https URLs with a host")
        if not pinned_ips:
            raise UnsafeURLError("transport requires pinned addresses")
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        conn = _PinnedHTTPSConnection(parts.hostname, pinned_ips, timeout, self._ctx, self._ip_check, self._port)
        expired = threading.Event()

        def abort() -> None:
            expired.set()
            sock = conn.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        watchdog = threading.Timer(self._deadline, abort)
        watchdog.daemon = True
        watchdog.start()
        started = time.monotonic()
        try:
            conn.request(
                "GET",
                target,
                headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity", "Connection": "close"},
            )
            resp = conn.getresponse()
            headers = {k.lower(): v for k, v in resp.getheaders()}
            if 300 <= resp.status < 400:
                return Response(resp.status, headers, b"")
            declared = headers.get("content-length")
            if declared is not None and declared.isdigit() and int(declared) > max_bytes:
                raise SizeLimitExceeded(f"declared length {declared} > {max_bytes}")
            chunks: list[bytes] = []
            total = 0
            while True:
                if time.monotonic() - started > self._deadline:
                    raise DeadlineExceeded("overall deadline exceeded")
                chunk = resp.read1(_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise SizeLimitExceeded(f"body exceeds {max_bytes} bytes")
                chunks.append(chunk)
            return Response(resp.status, headers, b"".join(chunks))
        except (http.client.HTTPException, OSError) as exc:
            if expired.is_set():
                raise DeadlineExceeded("overall deadline exceeded") from exc
            if isinstance(exc, http.client.HTTPException):
                raise OSError(f"HTTP protocol error: {exc}") from exc
            raise
        finally:
            watchdog.cancel()
            conn.close()
