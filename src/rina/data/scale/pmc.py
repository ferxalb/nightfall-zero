"""PMC Open Access (Cloud Service bucket) adapter.

Per-article JSON metadata is fetched first and the article is only downloaded when the license is CC BY or CC0, it is not
retracted / historical OCR / a manuscript and it was published on or before the generative-AI cutoff. After download the
XML's own license statement must agree with the JSON ``license_code``.
Frame: seeded windows over the lexicographic key space of the bucket (one list call each); inside each window packages are
ranked by SHA-256(seed:id) and the lowest ``per_window`` are inspected. This is a *deterministic function of the bucket
listing at retrieval time*; the listing bytes are archived and hashed.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote

from rina.data.scale.common import (
    EXTRACTOR_PREFIX,
    GENAI_CUTOFF,
    SEED,
    CachedFetcher,
    Candidate,
    CandidateLog,
    Quarantined,
    log,
    pii_problems,
    rank,
    rights_problems,
    write_text,
)

SOURCE_ID = "pmc-oa-cloud"
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
OK_LICENSES = {"CC BY": "CC-BY", "CC0": "CC0-1.0"}
EXTRACTOR = f"{EXTRACTOR_PREFIX}:jats"
_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_SKIP = {
    "table-wrap", "fig", "fig-group", "supplementary-material", "ref-list", "inline-formula", "disp-formula", "math",
    "tex-math", "graphic", "inline-graphic", "media", "fn-group", "ack", "app-group", "glossary", "label", "kwd-group",
    "contrib-group", "aff", "fn", "notes", "sig-block", "permissions", "alternatives", "object-id", "email", "uri",
    "boxed-text", "caption", "sec-meta", "custom-meta-group",
}  # fmt: skip


def window_starts(n: int, seed: int = SEED, first: int = 0) -> list[str]:
    """Windows ``first`` .. ``first + n - 1`` of the seeded sequence (window i never depends on n or first)."""
    return [f"PMC{1_000_000 + int(rank(seed, f'pmcwin:{i}')[:8], 16) % 12_000_000}" for i in range(first, first + n)]


def list_url(start_after: str, max_keys: int = 1000) -> str:
    return f"{BUCKET}/?list-type=2&delimiter=/&max-keys={max_keys}&start-after={quote(start_after)}"


def parse_listing(data: bytes) -> list[str]:
    if b"<!doctype" in data[:2048].lower() or b"<!entity" in data.lower():
        raise ValueError("listing with DOCTYPE/ENTITY rejected")
    root = ET.fromstring(data)  # noqa: S314 - DTD/entities rejected above
    return [p.findtext(f"{_S3}Prefix", "").rstrip("/") for p in root.iter(f"{_S3}CommonPrefixes")]


def prefetch_problems(meta: dict) -> list[str]:
    out = []
    if not meta.get("is_pmc_openaccess"):
        out.append("not_pmc_open_access")
    if meta.get("license_code") not in OK_LICENSES:
        out.append(f"license_not_cc_by_or_cc0({meta.get('license_code')})")
    for flag, name in (
        ("is_retracted", "retracted"),
        ("is_historical_ocr", "historical_ocr"),
        ("is_manuscript", "manuscript"),
    ):
        if meta.get(flag):
            out.append(name)
    m = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", meta.get("citation") or "")
    if not m:
        out.append("publication_year_unparsed")
    elif int(m[1]) > int(GENAI_CUTOFF[:4]):
        out.append(f"published_after_genai_cutoff({m[1]})")
    return out


def _ln(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _inline(el: ET.Element) -> str:
    parts = [el.text or ""]
    for ch in el:
        t = _ln(ch.tag)
        if t not in _SKIP and not (t == "xref" and ch.get("ref-type") in ("bibr", "fn", "table-fn", "aff", "corresp")):
            parts.append(_inline(ch))
        parts.append(ch.tail or "")
    return "".join(parts)


def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\(\s*[,;\s–-]*\)|\[\s*[,;\s–-]*\]", "", s)
    return re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", s)).strip()


def _blocks(el: ET.Element, out: list[str]) -> None:
    for ch in el:
        t = _ln(ch.tag)
        if t in _SKIP:
            continue
        if t in ("p", "title"):
            s = _clean(_inline(ch))
            if s:
                out.append(s)
        elif t == "list-item":
            s = _clean(_inline(ch))
            if s:
                out.append(f"- {s}")
        else:
            _blocks(ch, out)


def strip_doctype(data: bytes) -> bytes:
    if b"<!entity" in data.lower():
        raise ValueError("ENTITY declarations rejected")
    out = re.sub(rb"<!DOCTYPE[^>\[]*>", b"", data, count=1, flags=re.IGNORECASE)
    if b"<!doctype" in out.lower():
        raise ValueError("DOCTYPE with internal subset rejected")
    return out


def parse_jats(data: bytes) -> dict:
    root = ET.fromstring(strip_doctype(data))  # noqa: S314 - DOCTYPE stripped, ENTITY rejected
    front = next((c for c in root if _ln(c.tag) == "front"), None)
    body = next((c for c in root if _ln(c.tag) == "body"), None)
    if front is None or body is None:
        raise ValueError("JATS without front/body")
    title = _clean(_inline(next(front.iter("article-title"), ET.Element("x"))))
    authors = []
    for c in front.iter("contrib"):
        if c.get("contrib-type") == "author":
            n = c.find("name")
            if n is not None:
                authors.append(f"{n.findtext('given-names', '').strip()} {n.findtext('surname', '').strip()}".strip())
            elif c.find("collab") is not None:
                authors.append(_clean(_inline(c.find("collab"))))  # type: ignore[arg-type]
    years = sorted(
        (int(p.findtext("year") or 0), p.get("pub-type") or p.get("date-type") or "") for p in front.iter("pub-date")
    )
    licenses = [
        (le.get("{http://www.w3.org/1999/xlink}href") or "") + " " + (le.text or "") for le in front.iter("license")
    ]
    licenses += [(r.text or "") for r in front.iter() if _ln(r.tag) == "license_ref"]
    stmt = " ".join(_clean(_inline(s)) for s in front.iter("copyright-statement"))
    abstract: list[str] = []
    for ab in front.iter("abstract"):
        if not ab.get("abstract-type"):
            _blocks(ab, abstract)
            break
    paras: list[str] = []
    _blocks(body, paras)
    text = "\n\n".join([title, *abstract, *paras]).strip() + "\n" if title or paras else ""
    return {
        "title": title, "authors": authors, "pub_years": [y for y, _ in years if y], "licenses": licenses,
        "copyright_statement": stmt, "article_type": root.get("article-type", ""),
        "lang": root.get("{http://www.w3.org/XML/1998/namespace}lang", ""), "text": text,
        "journal": _clean(_inline(next(front.iter("journal-title"), ET.Element("x")))),
    }  # fmt: skip


def spdx_from_license(licenses: list[str]) -> str | None:
    blob = " ".join(licenses).lower()
    if "publicdomain/zero" in blob:
        return "CC0-1.0"
    m = re.search(r"creativecommons\.org/licenses/by/(\d\.\d)", blob)
    return f"CC-BY-{m[1]}" if m else None


def run(
    fetcher: CachedFetcher,
    cands: CandidateLog,
    extracted,
    *,
    windows: int,
    per_window: int,
    target_chars: int,
    first_window: int = 0,
) -> dict:
    """Inspect windows until ``target_chars`` of eligible article text were acquired (or windows are exhausted)."""
    got_chars = 0
    stats = {"listed": 0, "inspected": 0, "prefetch_rejected": 0, "acquired": 0}
    for c in cands.read():
        if c["stage"] == "acquired":
            got_chars += c["text_chars"]
    for w, start in enumerate(window_starts(windows, first=first_window), first_window):
        if got_chars >= target_chars:
            break
        try:
            listing, _ = fetcher.get(list_url(start))
        except Quarantined as q:
            log(f"pmc window {w} quarantined: {q}")
            continue
        ids = sorted(parse_listing(listing), key=lambda p: rank(SEED, p))
        stats["listed"] += len(ids)
        for pid in ids[:per_window]:
            if pid in cands.done:
                continue
            stats["inspected"] += 1
            jurl, xurl = f"{BUCKET}/{pid}/{pid}.json", f"{BUCKET}/{pid}/{pid}.xml"
            common = dict(source_id=SOURCE_ID, domain="natural_sciences", canonical_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pid.split('.')[0]}/",
                          family_key=f"pmc:{pid.split('.')[0]}", unit_id=pid, acquisition_method="PMC Cloud Service (S3 bucket pmc-oa-opendata), per-article JSON then XML",
                          revision=pid, title=pid)  # fmt: skip
            try:
                jbytes, jrec = fetcher.get(jurl)
                meta = json.loads(jbytes)
            except (Quarantined, ValueError, RuntimeError) as exc:
                cands.append(
                    Candidate(
                        **common, problems=(f"metadata_unavailable({type(exc).__name__})",), stage="prefetch_rejected"
                    ).to_json()
                )
                continue
            common["title"] = meta.get("title") or pid
            common["retrieval_date"] = jrec.retrieved_at
            probs = prefetch_problems(meta)
            if probs:
                stats["prefetch_rejected"] += 1
                cands.append(Candidate(**common, license_id=str(meta.get("license_code")), problems=tuple(probs), raw={jurl: jrec.sha256},
                                       raw_bytes=jrec.size, stage="prefetch_rejected", notes={"citation": meta.get("citation")}).to_json())  # fmt: skip
                continue
            try:
                xbytes, xrec = fetcher.get(xurl)
                art = parse_jats(xbytes)
            except (Quarantined, ValueError, ET.ParseError, RuntimeError) as exc:
                cands.append(Candidate(**common, license_id=OK_LICENSES[meta["license_code"]], problems=(f"article_unavailable_or_unparsable({type(exc).__name__})",),
                                       raw={jurl: jrec.sha256}, raw_bytes=jrec.size, stage="prefetch_rejected").to_json())  # fmt: skip
                continue
            problems: list[str] = []
            spdx = spdx_from_license(art["licenses"])
            if spdx is None or (spdx == "CC0-1.0") != (meta["license_code"] == "CC0"):
                problems.append(f"xml_license_disagrees_or_missing(json={meta['license_code']},xml={spdx})")
            if art["lang"] and not art["lang"].lower().startswith("en"):
                problems.append(f"language_not_english({art['lang']})")
            if not art["pub_years"] or min(art["pub_years"]) > int(GENAI_CUTOFF[:4]):
                problems.append(f"xml_pub_year_after_cutoff_or_missing({art['pub_years'][:2]})")
            if not art["authors"]:
                problems.append("no_named_authors")
            problems += rights_problems(art["text"]) + pii_problems(art["text"])
            sha = write_text(extracted, art["text"])
            authors = art["authors"]
            attribution = f"{', '.join(authors[:6])}{' et al.' if len(authors) > 6 else ''}. {art['title']}. {art['journal']} ({min(art['pub_years'] or [0])}). {pid.split('.')[0]}. {spdx or 'license unverified'}"  # fmt: skip
            cands.append(
                Candidate(
                    **{**common, "title": art["title"] or common["title"], "retrieval_date": xrec.retrieved_at},
                    publication_date=str(min(art["pub_years"])) if art["pub_years"] else "unknown",
                    author="; ".join(authors[:3]) + (" et al." if len(authors) > 3 else "") if authors else "unknown",
                    license_id=spdx or "unknown",
                    language="en" if (art["lang"] or "en").lower().startswith("en") else art["lang"],
                    attribution=attribution,
                    rights_evidence=(
                        f"pmc_json_license_code:{meta['license_code']}",
                        f"article_xml_license:{' | '.join(x.strip() for x in art['licenses'])[:300]}",
                        f"copyright_statement:{art['copyright_statement'][:300]}",
                        f"raw_json_sha256:{jrec.sha256}",
                        f"raw_xml_sha256:{xrec.sha256}",
                    ),  # fmt: skip
                    authorship_evidence=(
                        f"article_xml_contrib_authors:{'; '.join(authors)[:600]}",
                        f"journal:{art['journal']}",
                        f"pmc_citation:{meta.get('citation')}",
                        f"pub_years_in_xml:{art['pub_years'][:3]}",
                        f"pre_genai_basis:publication year <= {GENAI_CUTOFF[:4]}",
                    ),  # fmt: skip
                    problems=tuple(problems),
                    raw={jurl: jrec.sha256, xurl: xrec.sha256},
                    raw_bytes=jrec.size + xrec.size,
                    text_sha256=sha,
                    text_chars=len(art["text"]),
                    extraction_version=EXTRACTOR,
                    notes={
                        "article_type": art["article_type"],
                        "journal": art["journal"],
                        "pmid": meta.get("pmid"),
                        "doi": meta.get("doi"),
                    },
                ).to_json()
            )
            stats["acquired"] += 1
            got_chars += len(art["text"])
            if got_chars >= target_chars:
                break
        log(f"pmc window {w}: {stats} chars={got_chars}")
    stats["text_chars"] = got_chars
    return stats
