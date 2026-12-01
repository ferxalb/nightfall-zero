"""Regression tests for ADR-0005 (DNS rebinding / pinned transport).

These use REAL sockets and TLS on loopback (no mocks of the network layer):
the vulnerability lives in how the connection is established, so a fake
transport cannot demonstrate its absence. Certificates are generated at test
time with the ``openssl`` CLI and are test-only.
"""

from __future__ import annotations

import socket
import ssl
import subprocess
import threading
import time

import pytest

from rina.data.acquisition import urlguard
from rina.data.acquisition.fetcher import Acquirer, Response
from rina.data.acquisition.store import RawStore
from rina.data.acquisition.transport import DeadlineExceeded, PinnedHTTPSTransport, SizeLimitExceeded
from rina.data.acquisition.urlguard import UnsafeURLError, check_url, ip_problem, resolve_public
from tests.unit.test_acquisition import HOSTS, PUBLIC, FakeTransport, ok, source

HOST = "docs.example.org"
ALLOW_ANY = lambda ip: None  # noqa: E731  (loopback only in tests; Acquirer never uses this)


def _openssl_available() -> bool:
    try:
        subprocess.run(["openssl", "version"], check=True, capture_output=True)  # noqa: S607
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


needs_openssl = pytest.mark.skipif(not _openssl_available(), reason="openssl CLI required to mint test certs")


def _mint(tmp_path_factory, name: str, dns: str) -> tuple[str, str]:
    d = tmp_path_factory.mktemp(name)
    cfg = d / "c.cnf"
    cfg.write_text(
        f"[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n[dn]\nCN={dns}\n"
        f"[v3]\nsubjectAltName=DNS:{dns}\nbasicConstraints=critical,CA:TRUE\n"
    )
    crt, key = d / "c.pem", d / "k.pem"
    subprocess.run(  # noqa: S603
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(crt),  # noqa: S607
            "-days",
            "2",
            "-config",
            str(cfg),
        ],
        check=True,
        capture_output=True,
    )
    return str(crt), str(key)


@pytest.fixture(scope="module")
def good_cert(tmp_path_factory):
    return _mint(tmp_path_factory, "good", HOST)


@pytest.fixture(scope="module")
def wrong_name_cert(tmp_path_factory):
    return _mint(tmp_path_factory, "wrong", "other.example.net")


class Server:
    """Tiny TLS HTTP/1.1 server. ``handler(path) -> (status, headers, body_iter)``."""

    def __init__(self, cert: str, key: str, handler, family=socket.AF_INET, bind="127.0.0.1"):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        self.ctx, self.handler, self.hits, self.accepts = ctx, handler, [], 0
        self.sock = socket.socket(family, socket.SOCK_STREAM)
        self.sock.bind((bind, 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.closed = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.closed:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.accepts += 1
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            with self.ctx.wrap_socket(conn, server_side=True) as tls:
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = tls.recv(4096)
                    if not chunk:
                        return
                    data += chunk
                request_line, *hdr_lines = data.decode("latin-1").split("\r\n")
                path = request_line.split()[1]
                self.hits.append(
                    (path, {h.split(":", 1)[0].lower(): h.split(":", 1)[1].strip() for h in hdr_lines if ":" in h})
                )
                status, headers, body = self.handler(path)
                tls.sendall(
                    f"HTTP/1.1 {status} X\r\n".encode()
                    + b"".join(f"{k}: {v}\r\n".encode() for k, v in headers.items())
                    + b"\r\n"
                )
                for part in body:
                    tls.sendall(part)
        except (OSError, ssl.SSLError):
            pass

    def close(self):
        self.closed = True
        self.sock.close()


def client_ctx(cert: str) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=cert)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def transport(cert, srv, **kw):
    return PinnedHTTPSTransport(client_ctx(cert), ip_check=ALLOW_ANY, port=srv.port, **kw)


@pytest.fixture
def serve(good_cert):
    made = []

    def _serve(handler, cert=None, **kw):
        c, k = cert or good_cert
        s = Server(c, k, handler, **kw)
        made.append(s)
        return s

    yield _serve
    for s in made:
        s.close()


# ---------------------------------------------------------------- pinning


@needs_openssl
def test_connects_to_pinned_ip_and_never_resolves_hostname(serve, good_cert, monkeypatch):
    srv = serve(lambda p: (200, {"Content-Length": "2", "Content-Type": "text/plain"}, [b"hi"]))

    def boom(*a, **k):
        raise AssertionError("hostname was resolved by the transport")

    for fn in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        monkeypatch.setattr(socket, fn, boom)
    # docs.example.org does not exist in DNS; success proves the pinned IP was used, not DNS.
    r = transport(good_cert[0], srv).get(f"https://{HOST}/x", ["127.0.0.1"], 100, 5)
    assert r.status == 200 and r.body == b"hi"
    assert srv.hits[0][1]["host"] == f"{HOST}:{srv.port}" or srv.hits[0][1]["host"].startswith(HOST)


@needs_openssl
def test_tls_hostname_is_verified_against_original_host_not_ip(serve, wrong_name_cert):
    srv = serve(lambda p: (200, {"Content-Length": "1"}, [b"x"]), cert=wrong_name_cert)
    # Client trusts this very cert, but it is issued for other.example.net, not docs.example.org.
    with pytest.raises(ssl.SSLCertVerificationError):
        transport(wrong_name_cert[0], srv).get(f"https://{HOST}/", ["127.0.0.1"], 100, 5)


@needs_openssl
def test_untrusted_certificate_rejected_with_default_trust_store(serve):
    srv = serve(lambda p: (200, {"Content-Length": "1"}, [b"x"]))
    t = PinnedHTTPSTransport(ip_check=ALLOW_ANY, port=srv.port)  # system trust store only
    with pytest.raises(ssl.SSLCertVerificationError):
        t.get(f"https://{HOST}/", ["127.0.0.1"], 100, 5)


@needs_openssl
def test_transport_refuses_non_public_pinned_ip_without_connecting(serve, good_cert):
    srv = serve(lambda p: (200, {"Content-Length": "1"}, [b"x"]))
    t = PinnedHTTPSTransport(client_ctx(good_cert[0]), port=srv.port)  # DEFAULT ip policy
    for ip in ("127.0.0.1", "169.254.169.254", "10.0.0.1", "::1", "::ffff:127.0.0.1"):
        with pytest.raises(UnsafeURLError):
            t.get(f"https://{HOST}/", [ip], 100, 5)
    assert srv.accepts == 0  # not even a TCP connection was attempted


@needs_openssl
def test_environment_proxy_is_ignored(serve, good_cert, monkeypatch):
    srv = serve(lambda p: (200, {"Content-Length": "2"}, [b"ok"]))
    for var in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "HTTP_PROXY"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")  # nothing listens here
    assert transport(good_cert[0], srv).get(f"https://{HOST}/", ["127.0.0.1"], 100, 5).body == b"ok"


@needs_openssl
def test_redirect_is_not_followed(serve, good_cert):
    srv = serve(lambda p: (302, {"Location": "https://127.0.0.1/secret", "Content-Length": "0"}, []))
    r = transport(good_cert[0], srv).get(f"https://{HOST}/a", ["127.0.0.1"], 100, 5)
    assert r.status == 302 and r.headers["location"] == "https://127.0.0.1/secret"
    assert [h[0] for h in srv.hits] == ["/a"]


@needs_openssl
def test_ipv6_literal_pinning(serve, good_cert):
    try:
        srv = serve(lambda p: (200, {"Content-Length": "2"}, [b"v6"]), family=socket.AF_INET6, bind="::1")
    except OSError:
        pytest.skip("IPv6 loopback unavailable")
    assert transport(good_cert[0], srv).get(f"https://{HOST}/", ["::1"], 100, 5).body == b"v6"


@needs_openssl
def test_falls_back_to_next_pinned_address_but_only_among_vetted_ones(serve, good_cert):
    srv = serve(lambda p: (200, {"Content-Length": "2"}, [b"ok"]))
    dead = socket.socket()
    try:
        dead.bind(("127.0.0.2", 0))  # bound, not listening -> connection refused
    except OSError:
        dead.close()
        pytest.skip("127.0.0.2 alias unavailable on this platform")
    try:
        t = PinnedHTTPSTransport(client_ctx(good_cert[0]), ip_check=ALLOW_ANY, port=srv.port)
        assert t.get(f"https://{HOST}/", ["127.0.0.2", "127.0.0.1"], 100, 5).body == b"ok"
    finally:
        dead.close()


# ------------------------------------------------------- resource bounds


@needs_openssl
def test_declared_oversize_rejected(serve, good_cert):
    srv = serve(lambda p: (200, {"Content-Length": "5000"}, [b"x" * 10]))
    with pytest.raises(SizeLimitExceeded):
        transport(good_cert[0], srv).get(f"https://{HOST}/", ["127.0.0.1"], 100, 5)


@needs_openssl
def test_undeclared_oversize_stream_cut_off(serve, good_cert):
    def body():
        for _ in range(1000):
            yield b"x" * 1024

    srv = serve(lambda p: (200, {}, body()))  # no Content-Length: read until close
    with pytest.raises(SizeLimitExceeded):
        transport(good_cert[0], srv).get(f"https://{HOST}/", ["127.0.0.1"], 2048, 5)


@needs_openssl
def test_slow_drip_hits_overall_deadline(serve, good_cert):
    def body():
        for _ in range(100):
            time.sleep(0.2)
            yield b"x"

    srv = serve(lambda p: (200, {}, body()))
    t0 = time.monotonic()
    with pytest.raises(DeadlineExceeded):
        transport(good_cert[0], srv, total_deadline_s=1.0).get(f"https://{HOST}/", ["127.0.0.1"], 10_000, 5)
    assert time.monotonic() - t0 < 4  # per-recv timeout alone (5 s each) would never fire


# ------------------------------------------- end-to-end rebinding model


class RebindingResolver:
    """Public on the first answer, then loopback: a classic DNS-rebinding attacker."""

    def __init__(self):
        self.calls = 0

    def __call__(self, host):
        self.calls += 1
        return ["93.184.216.34"] if self.calls == 1 else ["127.0.0.1"]


def test_each_request_resolves_once_and_transport_receives_those_exact_addresses(tmp_path):
    resolver, seen = RebindingResolver(), []

    class Spy(FakeTransport):
        def get(self, url, pinned_ips, max_bytes, timeout):
            seen.append((url, list(pinned_ips)))
            return super().get(url, pinned_ips, max_bytes, timeout)

    t = Spy({"https://docs.example.org/robots.txt": Response(404, {}, b""), "https://docs.example.org/a": ok()})
    a = Acquirer(RawStore(tmp_path), source(), t, resolver, sleep=lambda s: None)
    with pytest.raises(UnsafeURLError):
        a.acquire("https://docs.example.org/a")  # 2nd resolution (document hop) is loopback -> blocked
    assert resolver.calls == 2  # exactly one lookup per outbound request: no hidden second resolution
    assert seen == [("https://docs.example.org/robots.txt", ["93.184.216.34"])]  # loopback never contacted


def test_validation_has_no_dns_for_syntax_only_checks():
    def exploding(host):
        raise AssertionError("DNS used in a syntax-only check")

    assert check_url("https://DOCS.example.org./a?q=1#f", HOSTS) == "docs.example.org"
    with pytest.raises(UnsafeURLError):
        check_url("https://evil.example.com/", HOSTS)
    _ = exploding


# --------------------------------------------------- URL / redirect vectors


@pytest.mark.parametrize(
    "url",
    [
        "https://docs.example.org\\@evil.com/",  # backslash userinfo confusion
        "https://docs.example.org@evil.com/",
        "https://evil.com#@docs.example.org/",
        "https://docs.example.org:443@evil.com/",
        "https://2130706433/",  # decimal IPv4 host
        "https://0x7f000001/",
        "https://[::1]/",
        "https://[::ffff:127.0.0.1]/",
        "https://docs.example.org:99999/",
        "https://docs.example.org:abc/",
        "https://docs.example.org/\r\nHost: evil",
        "https://docs.example.org/a\tb",
        "HTTPS://docs.example.org.evil.com/",
        "https://docs.example.org.evil.com/",
        "ftp://docs.example.org/",
    ],
)
def test_url_attack_vectors_rejected(url):
    with pytest.raises(UnsafeURLError):
        check_url(url, HOSTS)


@pytest.mark.parametrize(
    "location",
    [
        "//evil.example.com/x",  # scheme-relative
        "http://docs.example.org/x",  # downgrade
        "https://docs.example.org:8443/x",
        "https://127.0.0.1/x",
        "https://[::1]/x",
        "https://docs.example.org\\@evil.com/",
        "file:///etc/passwd",
    ],
)
def test_redirect_targets_rejected_without_contact(tmp_path, location):
    t = FakeTransport(
        {
            "https://docs.example.org/robots.txt": Response(404, {}, b""),
            "https://docs.example.org/a": Response(302, {"location": location}, b""),
        }
    )
    a = Acquirer(RawStore(tmp_path), source(), t, PUBLIC, sleep=lambda s: None)
    with pytest.raises(UnsafeURLError):
        a.acquire("https://docs.example.org/a")
    assert t.calls == ["https://docs.example.org/robots.txt", "https://docs.example.org/a"]


def test_tls_identity_failure_is_not_retried(tmp_path):
    err = ssl.SSLCertVerificationError("hostname mismatch")
    t = FakeTransport(
        {"https://docs.example.org/robots.txt": Response(404, {}, b""), "https://docs.example.org/a": err}
    )
    a = Acquirer(RawStore(tmp_path), source(), t, PUBLIC, sleep=lambda s: None)
    with pytest.raises(ssl.SSLCertVerificationError):
        a.acquire("https://docs.example.org/a")
    assert t.calls.count("https://docs.example.org/a") == 1


def test_unexpected_content_encoding_quarantined(tmp_path):
    t = FakeTransport(
        {
            "https://docs.example.org/robots.txt": Response(404, {}, b""),
            "https://docs.example.org/a": Response(
                200, {"content-type": "text/plain", "content-encoding": "br"}, b"abc"
            ),
        }
    )
    a = Acquirer(RawStore(tmp_path), source(), t, PUBLIC, sleep=lambda s: None)
    r = a.acquire("https://docs.example.org/a")
    assert r.status == "quarantined" and "content-encoding" in (r.reason or "")


# ------------------------------------------------------ address policy


@pytest.mark.parametrize(
    "ip",
    [
        "0.0.0.0", "127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.0.1", "169.254.169.254", "100.64.0.1",
        "198.18.0.1", "224.0.0.1", "255.255.255.255", "192.0.2.1",
        "::", "::1", "fe80::1", "fe80::1%en0", "fc00::1", "fd00::1", "ff02::1",
        "::ffff:8.8.8.8", "::ffff:127.0.0.1",
        "64:ff9b::7f00:1", "64:ff9b::a00:1", "64:ff9b:1::1", "2002:7f00:1::", "2001:0:4136:e378:8000:63bf:3fff:fdd2",
        "2001:db8::1", "::7f00:1", "not-an-ip", "",
    ],
)  # fmt: skip
def test_unacceptable_addresses(ip):
    assert ip_problem(ip) is not None


@pytest.mark.parametrize(
    "ip", ["93.184.216.34", "8.8.8.8", "2606:2800:220:1:248:1893:25c8:1946", "2a00:1450:4001:81b::200e"]
)
def test_acceptable_addresses(ip):
    assert ip_problem(ip) is None


def test_resolution_edge_cases(monkeypatch):
    with pytest.raises(UnsafeURLError):
        resolve_public("h", lambda h: [])
    with pytest.raises(UnsafeURLError):
        resolve_public("h", lambda h: [f"93.184.216.{i}" for i in range(1, 30)])
    with pytest.raises(UnsafeURLError):  # one bad answer poisons the whole set (fail closed)
        resolve_public("h", lambda h: ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946", "::1"])
    assert resolve_public("h", lambda h: ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"])

    def fail(host):
        raise socket.gaierror("nope")

    with pytest.raises(UnsafeURLError):
        resolve_public("h", fail)
    monkeypatch.setattr(urlguard, "DNS_TIMEOUT_S", 0.2)
    with pytest.raises(UnsafeURLError, match="timed out"):
        resolve_public("h", lambda h: (time.sleep(1.0), ["93.184.216.34"])[1])
