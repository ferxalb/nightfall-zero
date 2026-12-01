"""SSRF-resistant URL and address policy (ADR-0003, revised by ADR-0005).

Two separable steps:

* ``check_url`` — pure syntax/host policy; performs **no** DNS.
* ``resolve_public`` — one DNS resolution whose answer set is classified; the
  *same* addresses are handed to ``PinnedHTTPSTransport``, which connects to
  them directly and never resolves the hostname itself. That closes the
  validate-then-resolve-again (DNS rebinding) window.

Address classification is an allowlist: IPv4 must be globally routable;
IPv6 must be global unicast (``2000::/3``) and outside transition/tunnel
ranges that can embed or relay to arbitrary IPv4 destinations. Anything
unparseable, scoped (``%zone``) or IPv4-mapped is rejected.
"""

from __future__ import annotations

import concurrent.futures
import ipaddress
import socket
from collections.abc import Callable
from urllib.parse import urlsplit

Resolver = Callable[[str], list[str]]

MAX_ADDRESSES = 16
DNS_TIMEOUT_S = 10.0

# IPv6 ranges inside 2000::/3 that must still be refused (embed/relay IPv4 or are non-production).
_V6_DENY = tuple(
    ipaddress.ip_network(n)
    for n in (
        "64:ff9b::/96",  # NAT64 well-known prefix: relays to an arbitrary IPv4 (incl. private)
        "64:ff9b:1::/48",  # local-use NAT64
        "2002::/16",  # 6to4: embeds an IPv4
        "2001::/32",  # Teredo: embeds IPv4
        "2001:db8::/32",  # documentation
        "3fff::/20",  # documentation (RFC 9637)
    )
)
_V6_GLOBAL_UNICAST = ipaddress.ip_network("2000::/3")


class UnsafeURLError(ValueError):
    pass


def ip_problem(ip: str) -> str | None:
    """Return why ``ip`` must not be connected to, or ``None`` if it is acceptable."""
    if "%" in ip:
        return "scoped address"
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return "unparseable address"
    if isinstance(addr, ipaddress.IPv4Address):
        if addr.is_multicast:  # ipaddress.is_global is True for 224.0.0.0/4
            return "IPv4 multicast"
        return None if addr.is_global else "non-global IPv4"
    if addr.ipv4_mapped is not None:
        return "IPv4-mapped IPv6 address"
    if addr not in _V6_GLOBAL_UNICAST:
        return "IPv6 outside global unicast 2000::/3"
    if any(addr in net for net in _V6_DENY):
        return "IPv6 transition/tunnel/documentation range"
    return None if addr.is_global else "non-global IPv6"


def system_resolver(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    return sorted({str(i[4][0]) for i in infos})


def check_url(url: str, allowed_hosts: tuple[str, ...]) -> str:
    """Validate scheme/host/port policy without any DNS; return the normalised host."""
    if len(url) > 2048 or any(ord(c) < 0x21 or ord(c) > 0x7E for c in url):
        raise UnsafeURLError("URL has control, space or non-ASCII characters or is too long")
    if "\\" in url:
        raise UnsafeURLError("backslash in URL is not permitted")
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise UnsafeURLError("only https is permitted")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise UnsafeURLError("userinfo in URL is not permitted")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise UnsafeURLError("missing host")
    try:
        port = parts.port
    except ValueError as exc:
        raise UnsafeURLError("invalid port") from exc
    if port not in (None, 443):
        raise UnsafeURLError("non-default port is not permitted")
    if host not in {h.lower() for h in allowed_hosts}:
        raise UnsafeURLError(f"host {host!r} is not in the source allowlist")
    return host


def resolve_public(host: str, resolver: Resolver = system_resolver) -> list[str]:
    """Resolve ``host`` once (bounded) and require every returned address to be acceptable."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        ips = pool.submit(resolver, host).result(timeout=DNS_TIMEOUT_S)
    except concurrent.futures.TimeoutError as exc:
        raise UnsafeURLError(f"DNS resolution timed out for {host!r}") from exc
    except OSError as exc:
        raise UnsafeURLError(f"DNS resolution failed for {host!r}: {exc}") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if not ips:
        raise UnsafeURLError("host resolved to no addresses")
    if len(ips) > MAX_ADDRESSES:
        raise UnsafeURLError(f"host resolved to more than {MAX_ADDRESSES} addresses")
    for ip in ips:
        problem = ip_problem(ip)
        if problem:
            raise UnsafeURLError(f"host resolves to unacceptable address {ip}: {problem}")
    return list(ips)


def validate_url(
    url: str, allowed_hosts: tuple[str, ...], resolver: Resolver = system_resolver
) -> tuple[str, list[str]]:
    """Validate ``url``; return ``(host, addresses_to_pin)``. Raises ``UnsafeURLError``."""
    host = check_url(url, allowed_hosts)
    return host, resolve_public(host, resolver)
