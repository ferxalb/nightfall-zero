from __future__ import annotations

import os
import stat

import pytest

from rina.data.acquisition.fetcher import Acquirer, Response, SizeLimitExceeded, sniff_problem
from rina.data.acquisition.sources import SourceRegistration, SourceRegistry
from rina.data.acquisition.store import RawStore
from rina.data.acquisition.urlguard import UnsafeURLError, validate_url

HOSTS = ("docs.example.org",)
PUBLIC = lambda host: ["93.184.216.34"]  # noqa: E731


@pytest.mark.parametrize(
    "url",
    [
        "http://docs.example.org/a",  # not https
        "https://evil.example.com/a",  # not allowlisted
        "https://user:pw@docs.example.org/a",  # userinfo
        "https://docs.example.org:8443/a",  # port
        "https://docs.example.org/a b",  # whitespace
        "https://docs.example.org/é",  # non-ascii
        "file:///etc/passwd",
        "https://127.0.0.1/a",
    ],
)
def test_url_rejections(url):
    with pytest.raises(UnsafeURLError):
        validate_url(url, HOSTS, PUBLIC)


@pytest.mark.parametrize(
    "ip", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "192.168.1.1", "::1", "::ffff:127.0.0.1", "fd00::1"]
)
def test_private_resolution_rejected(ip):
    with pytest.raises(UnsafeURLError):
        validate_url("https://docs.example.org/a", HOSTS, lambda h: [ip])


def test_mixed_resolution_rejected():
    with pytest.raises(UnsafeURLError):
        validate_url("https://docs.example.org/a", HOSTS, lambda h: ["93.184.216.34", "10.0.0.1"])


def test_valid_url_ok():
    assert validate_url("https://docs.example.org/a", HOSTS, PUBLIC) == ("docs.example.org", ["93.184.216.34"])


def source(**kw):
    base = dict(
        source_id="s1",
        description="t",
        allowed_hosts=HOSTS,
        allowed_content_types=("text/html", "text/plain"),
        rights_policy_url="https://docs.example.org/terms",
        robots_reviewed=True,
        max_bytes=1000,
        min_interval_seconds=1.0,
        registered_by="tester",
        registered_on="2026-01-01",
    )
    base.update(kw)
    return SourceRegistration(**base)


class FakeTransport:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, pinned_ip, max_bytes, timeout):
        self.calls.append(url)
        r = self.routes[url]
        if isinstance(r, Exception):
            raise r
        if isinstance(r, list):
            r = r.pop(0) if len(r) > 1 else r[0]
        return r


def acquirer(tmp_path, routes, **kw):
    routes.setdefault("https://docs.example.org/robots.txt", Response(404, {}, b""))
    t = FakeTransport(routes)
    sleeps = []
    a = Acquirer(RawStore(tmp_path), source(**kw), t, PUBLIC, sleep=sleeps.append)
    return a, t, sleeps


def ok(body=b"hello world", ctype="text/plain"):
    return Response(200, {"content-type": ctype}, body)


def assert_read_only_archive(p):
    """Immutability contract: the archived file's mode is exactly 0444. Root bypasses permission bits, so
    os.access(W_OK) is only meaningful (and only asserted) for unprivileged users."""
    assert stat.S_IMODE(p.stat().st_mode) == 0o444
    if os.geteuid() != 0:
        assert not os.access(p, os.W_OK)


def test_archive_and_idempotence(tmp_path):
    a, _, _ = acquirer(tmp_path, {"https://docs.example.org/a": ok()})
    r1 = a.acquire("https://docs.example.org/a")
    r2 = a.acquire("https://docs.example.org/a")
    assert r1.status == "archived" and r1.revision == 1 == r2.revision
    assert len(a.store.records()) == 1
    p = a.store.raw_path(r1.sha256)
    assert p.read_bytes() == b"hello world"
    assert_read_only_archive(p)
    assert a.store.verify() == []


def test_immutability_check_holds_under_privileged_execution(tmp_path, monkeypatch):
    """Regression (Modal CPU run 2026-12-02): root always passes os.access(W_OK); the exact mode is the contract."""
    a, _, _ = acquirer(tmp_path, {"https://docs.example.org/a": ok()})
    p = a.store.raw_path(a.acquire("https://docs.example.org/a").sha256)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "access", lambda *_a, **_k: True)  # root semantics
    assert_read_only_archive(p)  # passes: mode is exactly 0444


def test_immutability_check_detects_mode_drift_for_any_user(tmp_path, monkeypatch):
    a, _, _ = acquirer(tmp_path, {"https://docs.example.org/a": ok()})
    p = a.store.raw_path(a.acquire("https://docs.example.org/a").sha256)
    p.chmod(0o644)
    monkeypatch.setattr(os, "geteuid", lambda: 0)  # even as root the exact-mode assertion must fire
    with pytest.raises(AssertionError):
        assert_read_only_archive(p)
    p.chmod(0o444)


def test_new_revision_when_content_changes(tmp_path):
    routes = {"https://docs.example.org/a": [ok(b"v1"), ok(b"v2")]}
    a, _, _ = acquirer(tmp_path, routes)
    assert a.acquire("https://docs.example.org/a").revision == 1
    assert a.acquire("https://docs.example.org/a").revision == 2


def test_wrong_content_type_quarantined(tmp_path):
    a, _, _ = acquirer(tmp_path, {"https://docs.example.org/a": ok(b"x", "application/x-sh")})
    r = a.acquire("https://docs.example.org/a")
    assert r.status == "quarantined" and "content-type" in (r.reason or "")
    assert not a.store.raw_path(r.sha256).exists()


@pytest.mark.parametrize("payload", [b"MZ\x90\x00", b"\x7fELF....", b"PK\x03\x04zip", b"\x1f\x8b\x08gz"])
def test_executable_and_archive_payloads_quarantined(tmp_path, payload):
    a, _, _ = acquirer(tmp_path, {"https://docs.example.org/a": ok(payload, "text/plain")})
    assert a.acquire("https://docs.example.org/a").status == "quarantined"


def test_nul_in_text_quarantined():
    assert sniff_problem(b"abc\x00def", "text/plain")


def test_size_limit_propagates(tmp_path):
    a, _, _ = acquirer(tmp_path, {"https://docs.example.org/a": SizeLimitExceeded("big")})
    with pytest.raises(SizeLimitExceeded):
        a.acquire("https://docs.example.org/a")


def test_redirect_to_unlisted_host_blocked(tmp_path):
    routes = {"https://docs.example.org/a": Response(302, {"location": "https://evil.example.com/x"}, b"")}
    a, t, _ = acquirer(tmp_path, routes)
    with pytest.raises(UnsafeURLError):
        a.acquire("https://docs.example.org/a")
    assert "https://evil.example.com/x" not in t.calls


def test_redirect_loop_bounded(tmp_path):
    routes = {"https://docs.example.org/a": Response(302, {"location": "/a"}, b"")}
    a, t, _ = acquirer(tmp_path, routes)
    with pytest.raises(RuntimeError, match="redirects"):
        a.acquire("https://docs.example.org/a")
    assert len(t.calls) <= 6


def test_retries_bounded_with_backoff(tmp_path):
    routes = {"https://docs.example.org/a": Response(503, {}, b"")}
    a, t, sleeps = acquirer(tmp_path, routes)
    with pytest.raises(RuntimeError, match="giving up"):
        a.acquire("https://docs.example.org/a")
    assert t.calls.count("https://docs.example.org/a") == 4 and sleeps


def test_robots_disallow_and_unreadable_fail_closed(tmp_path):
    a, _, _ = acquirer(
        tmp_path,
        {
            "https://docs.example.org/robots.txt": Response(200, {}, b"User-agent: *\nDisallow: /private\n"),
            "https://docs.example.org/private/x": ok(),
        },
    )
    with pytest.raises(PermissionError):
        a.acquire("https://docs.example.org/private/x")
    b, _, _ = acquirer(
        tmp_path / "b",
        {
            "https://docs.example.org/robots.txt": Response(500, {}, b""),
            "https://docs.example.org/a": ok(),
        },
    )
    with pytest.raises(PermissionError):
        b.acquire("https://docs.example.org/a")


def test_rate_limit_enforced(tmp_path):
    a, _, sleeps = acquirer(tmp_path, {"https://docs.example.org/a": ok()})
    a._clock = lambda: 0.0  # frozen clock: every request after the first must wait
    a.acquire("https://docs.example.org/a")
    assert any(s >= 1.0 for s in sleeps)


def test_store_never_overwrites_and_detects_corruption(tmp_path):
    s = RawStore(tmp_path)
    rec = s.archive(source_id="s", url="u", final_url="u", data=b"abc", content_type="text/plain", retrieved_at="t")
    p = s.raw_path(rec.sha256)
    os.chmod(p, 0o644)
    p.write_bytes(b"tampered")
    assert any("mismatch" in x for x in s.verify())


def test_store_rejects_bad_digest_path(tmp_path):
    with pytest.raises(ValueError):
        RawStore(tmp_path).raw_path("../../etc/passwd")


def test_registry_requires_robots_review_and_unique_ids(tmp_path):
    reg = SourceRegistry([source(robots_reviewed=False)])
    with pytest.raises(PermissionError):
        reg.get("s1")
    with pytest.raises(KeyError):
        reg.get("nope")
    with pytest.raises(ValueError):
        SourceRegistry([source(), source()])
    with pytest.raises(ValueError):
        source(min_interval_seconds=0.0)


def test_repo_registry_is_exactly_the_reviewed_set():
    """Registration is a deliberate, reviewed change: adding a source must also change this test (ADR-0006)."""
    from pathlib import Path

    reg = SourceRegistry.load(Path("data/registry/sources.yaml"))
    reviewed = {  # F3 (ADR-0007) added four registrations on 2026-12-03; each permits acquisition into quarantine only
        "govinfo-bills", "govinfo-bills-118-scale", "pmc-oa-cloud", "cpython-docs-v3-10-0", "standard-ebooks-github",
        "python-peps-02d07ca", "python-devguide-7dcba58",  # F3-B directive 2026-12-03, pinned commits, acquisition into quarantine only
        "rust-book-72b2348", "rust-reference-b17be54", "django-docs-0db8bf3", "numpy-docs-557a752", "postgresql-docs-d74a366",  # F3-B1 2026-12-04
    }  # fmt: skip
    assert len(reg) == len(reviewed)
    assert {reg.get(s).source_id for s in reviewed} == reviewed
    src = reg.get("govinfo-bills")
    assert src.allowed_hosts == ("www.govinfo.gov",) and src.rights_policy_url.startswith("https://")
    for sid in reviewed:
        assert reg.get(sid).robots_reviewed and reg.get(sid).min_interval_seconds >= 1.0
