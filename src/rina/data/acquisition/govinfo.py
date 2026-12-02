"""GovInfo Congressional Bills (BILLS): sampling frame, stratified sample, per-document provenance checks.

Source-family protocol (ADR-0006). Nothing here approves anything: it selects which documents a pilot
acquires and returns *problems* that send a document to quarantine (fail-closed). A document that passes
these checks is only *eligible* for human review.

* Frame: package ids from GovInfo's published BILLS sitemaps (listed in govinfo.gov/robots.txt), filtered to
  one Congress and to the *introduced* version (``ih``/``is``) so each measure contributes one text.
* Sample: deterministic. Within each stratum (measure type) packages are ranked by
  SHA-256(f"{seed}:{package_id}") and the lowest ``n_h`` are taken. No PRNG, so it is reproducible across
  Python versions. Allocation is proportional with a per-stratum floor (largest-remainder rounding).
* Documents: the HTML rendering at /content/pkg/<id>/html/<id>.htm (a <pre> block). The bulk XML is not used
  because it carries a DOCTYPE, which the extractor rejects by design (ADR-0003).
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass, field

HOST = "www.govinfo.gov"
#: Internal rights-status identifier (not SPDX) for US Government works, 17 U.S.C. 105 (ADR-0006 D2).
US_GOV_RIGHTS_ID = "US-GOV-17-USC-105"
SITEMAP_URL = "https://www.govinfo.gov/sitemap/BILLS_{year}_sitemap.xml"
MEASURE_TYPES = ("hr", "s", "hjres", "sjres", "hconres", "sconres", "hres", "sres")
INTRODUCED = ("ih", "is")
_PKG = re.compile(r"^BILLS-(\d{2,3})(hr|s|hjres|sjres|hconres|sconres|hres|sres)(\d+)([a-z]+)$")
_SM_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
# Citation forms used in the bill header line, e.g. "[H.R. 1 Introduced in House (IH)]".
_CITE = {
    "hr": "H.R.",
    "s": "S.",
    "hjres": "H.J. Res.",
    "sjres": "S.J. Res.",
    "hconres": "H. Con. Res.",
    "sconres": "S. Con. Res.",
    "hres": "H. Res.",
    "sres": "S. Res.",
}
# Third-party-rights markers (GPO: "Government publications may contain copyrighted material which was used
# with permission"). Any hit quarantines the document for a human: false positives (e.g. a bill amending
# title 17) are accepted as the cost of failing closed.
RIGHTS_MARKERS = re.compile(
    r"copyright|©|\(c\)\s*\d{4}|all rights reserved|reprinted (?:by|with) permission|used (?:by|with) permission",
    re.IGNORECASE,
)
# Private bills name individuals ("For the relief of <person>"); quarantined by owner decision (ADR-0006 D3).
PRIVATE_BILL = re.compile(r"\bfor the relief of\b", re.IGNORECASE)


@dataclass(frozen=True)
class PackageId:
    congress: int
    measure_type: str
    number: int
    version: str

    @property
    def package_id(self) -> str:
        return f"BILLS-{self.congress}{self.measure_type}{self.number}{self.version}"

    @property
    def family_id(self) -> str:  # all versions of one measure form one family (split together)
        return f"BILLS-{self.congress}{self.measure_type}{self.number}"


def parse_package_id(pkg: str) -> PackageId | None:
    m = _PKG.match(pkg)
    return PackageId(int(m[1]), m[2], int(m[3]), m[4]) if m else None


def content_url(pkg: str) -> str:
    if parse_package_id(pkg) is None:
        raise ValueError(f"not a BILLS package id: {pkg!r}")
    return f"https://{HOST}/content/pkg/{pkg}/html/{pkg}.htm"


def parse_sitemap(data: bytes) -> list[str]:
    """Package ids from a sitemap urlset. DOCTYPE/ENTITY rejected (no entity expansion)."""
    if b"<!doctype" in data[:4096].lower() or b"<!entity" in data.lower():
        raise ValueError("sitemap with DOCTYPE/ENTITY rejected")
    root = ET.fromstring(data)  # noqa: S314 - DTD rejected above
    out = []
    for loc in root.iter(f"{_SM_NS}loc"):
        url = (loc.text or "").strip()
        if url.startswith(f"https://{HOST}/app/details/"):
            out.append(url.rsplit("/", 1)[-1])
    return out


def introduced_frame(package_ids: Iterable[str], congress: int) -> dict[str, list[str]]:
    """Stratum (measure type) -> sorted distinct introduced-version package ids of ``congress``."""
    frame: dict[str, set[str]] = {t: set() for t in MEASURE_TYPES}
    for pkg in package_ids:
        p = parse_package_id(pkg)
        if p and p.congress == congress and p.version in INTRODUCED:
            frame[p.measure_type].add(pkg)
    return {t: sorted(v) for t, v in frame.items()}


def allocate(sizes: dict[str, int], total: int, floor: int) -> dict[str, int]:
    """Proportional allocation with a per-stratum floor; largest remainder; never exceeds a stratum's size."""
    alloc = {k: min(floor, n) for k, n in sizes.items()}
    rest = total - sum(alloc.values())
    if rest < 0:
        raise ValueError("total smaller than the sum of floors")
    pool = {k: n - alloc[k] for k, n in sizes.items()}
    weight = sum(pool.values())
    if weight == 0 or rest == 0:
        return alloc
    quota = {k: rest * pool[k] / weight for k in pool}
    extra = {k: min(int(q), pool[k]) for k, q in quota.items()}
    left = min(rest, weight) - sum(extra.values())
    for k in sorted(quota, key=lambda k: (-(quota[k] - int(quota[k])), k)):
        if left <= 0:
            break
        if extra[k] < pool[k]:
            extra[k] += 1
            left -= 1
    return {k: alloc[k] + extra[k] for k in sizes}


def _rank(seed: int, pkg: str) -> str:
    return hashlib.sha256(f"{seed}:{pkg}".encode()).hexdigest()


def stratified_sample(frame: dict[str, list[str]], total: int, floor: int, seed: int) -> dict[str, list[str]]:
    alloc = allocate({k: len(v) for k, v in frame.items()}, total, floor)
    return {k: sorted(sorted(v, key=lambda p: _rank(seed, p))[: alloc[k]]) for k, v in frame.items()}


@dataclass(frozen=True)
class DocCheck:
    """Result of per-document provenance checks. ``problems`` non-empty => quarantine."""

    problems: tuple[str, ...]
    revision: str | None = None
    family_id: str | None = None
    notes: dict[str, str] = field(default_factory=dict)


def check_bill_document(url: str, final_url: str, text: str) -> DocCheck:
    problems: list[str] = []
    m = re.fullmatch(rf"https://{re.escape(HOST)}/content/pkg/([A-Za-z0-9-]+)/html/([A-Za-z0-9-]+)\.htm", url)
    pkg = parse_package_id(m[1]) if m and m[1] == m[2] else None
    if pkg is None:
        return DocCheck(("url_not_a_bills_html_rendering",))
    if final_url != url:
        problems.append("redirected")
    head = text[:2000]
    if f"[Congressional Bills {pkg.congress}th Congress]" not in head:
        problems.append("missing_collection_header")
    if "[From the U.S. Government Publishing Office]" not in head:
        problems.append("missing_gpo_header")
    cite = re.search(r"^\[([A-Z][A-Za-z. ]*?) (\d+) ([^\]]*)\((\w+)\)\]$", head, re.MULTILINE)
    if not cite or cite[1] != _CITE[pkg.measure_type] or int(cite[2]) != pkg.number:
        problems.append("header_citation_mismatch")
    elif cite[4].lower() != pkg.version:
        problems.append(f"header_version_mismatch({cite[4]})")
    hits = sorted({h.lower() for h in RIGHTS_MARKERS.findall(text)})
    if hits:
        problems.append(f"third_party_rights_marker({'|'.join(hits)})")
    if PRIVATE_BILL.search(text):
        problems.append("possible_private_bill_names_individuals")
    notes = {"package_id": pkg.package_id, "measure_type": pkg.measure_type, "version": pkg.version}
    sponsor = re.search(r"^ *((?:Mr|Ms|Mrs|Miss)\. [^\n(]+?)(?: \(for| introduced| submitted)", text, re.MULTILINE)
    if sponsor:  # a *candidate* for authorship evidence; asserting it is a human's job
        notes["sponsor_line_candidate"] = sponsor[1].strip()
    return DocCheck(tuple(problems), pkg.package_id, pkg.family_id, notes)
