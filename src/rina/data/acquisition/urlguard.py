"""SSRF-resistant URL validation.

Known limitation (ADR-0003): DNS is resolved here and again by the HTTP stack
(the validated IP is returned but the stdlib transport does not pin it), so a
hostile DNS server could rebind between the two lookups. The host allowlist is
the primary control; this check is defence in depth.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from urllib.parse import urlsplit

Resolver = Callable[[str], list[str]]


class UnsafeURLError(ValueError):
    pass


def system_resolver(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    return sorted({str(i[4][0]) for i in infos})


def validate_url(url: str, allowed_hosts: tuple[str, ...], resolver: Resolver = system_resolver) -> tuple[str, str]:
    """Validate ``url``; return ``(host, pinned_ip)``. Raises ``UnsafeURLError``."""
    if len(url) > 2048 or any(ord(c) < 0x21 or ord(c) > 0x7E for c in url):
        raise UnsafeURLError("URL has control, space or non-ASCII characters or is too long")
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise UnsafeURLError("only https is permitted")
    if parts.username is not None or parts.password is not None:
        raise UnsafeURLError("userinfo in URL is not permitted")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise UnsafeURLError("missing host")
    if parts.port not in (None, 443):
        raise UnsafeURLError("non-default port is not permitted")
    if host not in {h.lower() for h in allowed_hosts}:
        raise UnsafeURLError(f"host {host!r} is not in the source allowlist")
    try:
        ips = resolver(host)
    except OSError as exc:
        raise UnsafeURLError(f"DNS resolution failed for {host!r}: {exc}") from exc
    if not ips:
        raise UnsafeURLError("host resolved to no addresses")
    for ip in ips:
        addr = ipaddress.ip_address(ip)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        if not addr.is_global:
            raise UnsafeURLError(f"host resolves to non-global address {ip}")
    return host, ips[0]
