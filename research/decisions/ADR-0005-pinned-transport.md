# ADR-0005: IP-pinned HTTPS transport (closes ADR-0003 limitation 1)

Status: accepted for local use, 2026-11-30. **Does not by itself make the engine "secure"; see Residual risks.**

## Defect

`validate_url` resolved the host, classified the answers, then `UrllibTransport` let `urllib` resolve the name *again*. A hostile
authoritative DNS server (or any resolver answering with low TTL) could return a public address to the check and `127.0.0.1`,
`169.254.169.254` or an RFC1918 address to the connection. The allowlist limits which names are tried but does not stop an allowlisted
name from being re-pointed (expired domain, compromised DNS, hostile record at a shared host).

## Design

1. `urlguard.check_url` — syntax/host policy with **no DNS** (https only, no userinfo/backslash/`@`, port 443 only, exact-host allowlist, ASCII only).
2. `urlguard.resolve_public` — **one** bounded (10 s) resolution per outbound request; every returned address must pass `ip_problem`
   (allowlist semantics: IPv4 globally routable and not multicast; IPv6 must be in `2000::/3` and outside NAT64 `64:ff9b::/96`, `64:ff9b:1::/48`,
   6to4 `2002::/16`, Teredo `2001::/32`, documentation ranges; IPv4-mapped, scoped (`%zone`), unparseable rejected; >16 answers rejected;
   one bad answer rejects the whole set).
3. `transport.PinnedHTTPSTransport` — connects to those vetted IP literals only (re-classified at connect time; connected peer compared
   with the request), never calls the resolver. TLS: `ssl.create_default_context` (CERT_REQUIRED, `check_hostname`, TLS >= 1.2) with
   `server_hostname` = original hostname, so certificate and SNI are bound to the *name*, not the IP. `Host` header = original name.
   No proxy env vars are read (`http.client` used directly). Redirects are never followed by the transport; `Acquirer` re-runs steps 1-3 for
   every hop (<=3) and for `robots.txt`. `Accept-Encoding: identity` and rejection of any other `Content-Encoding`; byte cap enforced while
   streaming (`read1`), declared-length precheck, per-operation timeout **and** an overall wall-clock watchdog (default 120 s) against slow-drip.
   Certificate failures, oversize and deadline overruns are never retried; other I/O errors retry <=3 with capped backoff (unchanged).
4. Fail-closed throughout: unreadable `robots.txt`, any unvetted address, any TLS identity failure => no archive.

## Alternatives considered (not adopted)

| Option | Why not |
| --- | --- |
| Keep `urllib`, rewrite URL to the IP | Breaks SNI/cert verification or forces disabling hostname checks. |
| `requests`/`urllib3` + custom resolver or adapter | Viable and widely used, but adds dependencies to an audit-critical path and the pinning hook is itself a custom subclass. Re-evaluate if features (HTTP/2, pooling) become necessary. `urllib3` was not benchmarked or audited in this milestone. |
| `httpx` custom transport / SSRF-guard libraries | Same; third-party SSRF filters (e.g. "advocate"-style) were not reviewed; maintenance status unverified. |
| Egress proxy / firewall as sole control | Correct as *defense in depth* but unavailable here (below). |
Choice: ~150 lines over stdlib `http.client`/`ssl`, whose TLS verification is the standard, widely deployed implementation.

## Evidence

`tests/unit/test_transport_security.py` (real TLS on loopback, not mocks): pinned connect with `getaddrinfo`/`gethostbyname*` patched to fail;
hostname-mismatch cert rejected; untrusted cert rejected; private/loopback/link-local/mapped IPs refused with **zero** TCP accepts; env proxy ignored;
redirect not followed; IPv6 literal; failover among vetted addresses; declared & streamed oversize; slow-drip hits the deadline; rebinding resolver
(public then loopback) -> second hop blocked, exactly one lookup per request; 40+ URL/redirect/address vectors. **Mutation check:** connecting by hostname
instead of the pinned IP, and verifying TLS against the IP instead of the name, each fail the suite (7-9 tests). A single live smoke test
(`example.com`, no archival) confirmed resolve -> vet -> pinned connect -> verified TLS on the real network (IPv4 answers only).
Defect found by these tests during this work: `ipaddress.is_global` is True for IPv4 multicast; now rejected.

## Residual risks (explicit; not exhaustively tested)

1. **No network-layer isolation.** Modal Functions expose `block_network` (all-or-nothing) but SDK 1.6.4 `App.function` has **no `cidr_allowlist`** (verified from the
   installed signature; Modal's networking doc URL returned 404). An acquisition job needs egress, so on Modal it cannot be restricted to the allowlisted IPs.
   Until an egress filter exists, acquisition should run only on a controlled host with an outbound firewall; the app-level controls are the only barrier.
2. **Allowlisted host compromise.** A legitimately allowlisted host serving malicious or misleading *content* is not an SSRF issue and is unaddressed here
   (mitigated only by content-type/magic checks, quarantine and human review). Public IP of a *shared* host (CDN) can front other tenants; TLS name binding is what protects us.
3. **Trust store.** Default CA bundle of the host OS/Python. A CA compromise or a corporate MITM CA defeats TLS identity. No certificate pinning/CT checking.
4. **DNS still trusted for *which* public IP.** An attacker controlling DNS can send us to any *public* address; TLS then must fail. Mitigation relies entirely on certificate validation. No DNSSEC.
5. **IPv6 only unit-tested** on loopback; not exercised live (test target returned A records only). Dual-stack failover ordering is simple (sorted), not Happy-Eyeballs.
6. **Resolver thread timeout** abandons the lookup thread rather than cancelling it (bounded by one thread per request; getaddrinfo may linger).
7. **Header handling:** `http.client` limits (65 536-byte lines, 100 headers) are inherited; header duplicates are collapsed (last wins); no cookies are stored.
8. **TOCTOU in the archive path/robots cache** are out of scope of this ADR; `robots.txt` cache is per-`Acquirer`.
9. Not reviewed: HTTP request smuggling is not applicable (single GET, `Connection: close`), but HTTP/1.1 parsing is `http.client`'s; a parser flaw there is inherited.
10. Tests passing demonstrates absence of the *tested* failure modes only. No external security review or fuzzing was done. Treat the engine as **not approved for unattended or Modal acquisition**.
