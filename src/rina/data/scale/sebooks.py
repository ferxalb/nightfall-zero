"""Standard Ebooks (public-domain editions on GitHub) adapter for narrative prose and essays.

Frame: ``/ebooks/<author>/<title>[/<translator>]`` URLs in the project sitemap; repository slug = path with ``/`` -> ``_``.
Prefetch per work (content.opf + colophon): language, no translator (needs translator-rights review => problem), the
edition's ``dcterms:modified`` on/before the generative-AI cutoff, and the original publication year parsed from the colophon
<= 1930 (US public domain by term). Rights evidence is US-only; other jurisdictions stay UNKNOWN by design.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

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

SOURCE_ID = "standard-ebooks-github"
SITEMAP = "https://standardebooks.org/sitemap"
RAW = "https://raw.githubusercontent.com/standardebooks"
EXTRACTOR = f"{EXTRACTOR_PREFIX}:xhtml"
US_PD_MAX_YEAR = 1930  # works first published before 1931 are in the US public domain (term expired by 2026)
EXCLUDE_PARTS = {
    "titlepage",
    "imprint",
    "colophon",
    "uncopyright",
    "halftitlepage",
    "loi",
    "toc",
    "endnotes",
    "dedication",
}
_DC = "{http://purl.org/dc/elements/1.1/}"
_OPF = "{http://www.idpf.org/2007/opf}"
_XH = "{http://www.w3.org/1999/xhtml}"
_EPUB = "{http://www.idpf.org/2007/ops}"
_BLOCK = {"p", "li", "dt", "dd", "h1", "h2", "h3", "h4", "h5", "h6", "td", "th", "figcaption", "caption"}


def slugs_from_sitemap(data: bytes) -> list[str]:
    if b"<!doctype" in data[:2048].lower() or b"<!entity" in data.lower():
        raise ValueError("sitemap with DOCTYPE/ENTITY rejected")
    root = ET.fromstring(data)  # noqa: S314 - rejected above
    out = set()
    for loc in root.iter():
        m = re.fullmatch(
            r"https://standardebooks\.org/ebooks/([a-z0-9-]+(?:/[a-z0-9-]+){1,2})", (loc.text or "").strip()
        )
        if m:
            out.add(m[1].replace("/", "_"))
    return sorted(out)


def parse_opf(data: bytes) -> dict:
    root = ET.fromstring(data)  # noqa: S314 - OPF from a registered source; no DOCTYPE in practice, checked below
    if b"<!doctype" in data[:2048].lower() or b"<!entity" in data.lower():
        raise ValueError("OPF with DOCTYPE/ENTITY rejected")
    md = root.find(f"{_OPF}metadata")
    if md is None:
        raise ValueError("OPF without metadata")
    meta = {m.get("property"): (m.text or "").strip() for m in md.findall(f"{_OPF}meta") if not m.get("refines")}
    creators = [(c.text or "").strip() for c in md.findall(f"{_DC}creator")]
    translators = [
        (c.text or "").strip() for c in md.findall(f"{_DC}contributor") if (c.get("id") or "").startswith("translator")
    ]
    manifest = {i.get("id"): i.get("href") for i in root.iter(f"{_OPF}item")}
    spine = [manifest[r.get("idref")] for r in root.iter(f"{_OPF}itemref") if r.get("idref") in manifest]
    return {
        "title": (md.findtext(f"{_DC}title") or "").strip(),
        "creators": creators,
        "translators": translators,
        "language": (md.findtext(f"{_DC}language") or "").strip(),
        "rights": (md.findtext(f"{_DC}rights") or "").strip(),
        "modified": meta.get("dcterms:modified", ""),
        "sources": [(s.text or "").strip() for s in md.findall(f"{_DC}source")],
        "spine": [
            h for h in spine if h.startswith("text/") and h.rsplit("/", 1)[-1].split(".")[0] not in EXCLUDE_PARTS
        ],
    }


def colophon_year(xhtml: bytes) -> int | None:
    text = re.sub(r"<[^>]+>", " ", xhtml.decode("utf-8", "replace"))
    m = re.search(r"\bwas published in (\d{4})\b", re.sub(r"\s+", " ", text))
    return int(m[1]) if m else None


def _inline(el: ET.Element) -> str:
    if el.tag == f"{_XH}br":
        return "\n" + (el.tail or "")
    if el.get(f"{_EPUB}type", "").split()[:1] == ["noteref"]:
        return el.tail or ""  # footnote markers carry no prose
    return (el.text or "") + "".join(_inline(c) for c in el) + (el.tail or "")


def _walk(el: ET.Element, out: list[str]) -> None:
    for ch in el:
        if ch.tag in {f"{_XH}{t}" for t in _BLOCK}:
            s = re.sub(r"[ \t\r\f\v]+", " ", (ch.text or "") + "".join(_inline(c) for c in ch))
            s = "\n".join(x.strip() for x in s.split("\n")).strip()
            if s:
                out.append(s)
        else:
            _walk(ch, out)


def xhtml_text(data: bytes) -> str:
    if b"<!doctype" in data[:2048].lower() or b"<!entity" in data.lower():
        raise ValueError("XHTML with DOCTYPE/ENTITY rejected")
    root = ET.fromstring(data)  # noqa: S314 - rejected above
    body = root.find(f"{_XH}body")
    out: list[str] = []
    if body is not None:
        _walk(body, out)
    return "\n\n".join(out)


def run(fetcher: CachedFetcher, cands: CandidateLog, extracted, *, works: int, inspect_max: int) -> dict:
    sm, _ = fetcher.get(SITEMAP)
    slugs = sorted(slugs_from_sitemap(sm), key=lambda s: rank(SEED, f"se:{s}"))
    stats = {"frame_works": len(slugs), "inspected": 0, "prefetch_rejected": 0, "acquired": 0}
    have = sum(1 for c in cands.read() if c["stage"] == "acquired")
    for slug in slugs:
        if have >= works or stats["inspected"] >= inspect_max:
            break
        if slug in cands.done:
            continue
        stats["inspected"] += 1
        base = f"{RAW}/{slug}/master/src/epub"
        common = dict(
            source_id=SOURCE_ID,
            domain="english_foundations",
            canonical_url=f"https://standardebooks.org/ebooks/{slug.replace('_', '/')}",
            family_key=f"se:{slug}",
            unit_id=slug,
            title=slug,
            acquisition_method="raw.githubusercontent.com standardebooks/<repo> master (content.opf, colophon, spine text files)",
        )
        try:
            ob, orec = fetcher.get(f"{base}/content.opf")
            opf = parse_opf(ob)
            cb, crec = fetcher.get(f"{base}/text/colophon.xhtml")
        except (Quarantined, ET.ParseError, ValueError, RuntimeError) as exc:
            cands.append(
                Candidate(
                    **common, problems=(f"metadata_unavailable({type(exc).__name__})",), stage="prefetch_rejected"
                ).to_json()
            )
            stats["prefetch_rejected"] += 1
            continue
        year = colophon_year(cb)
        probs: list[str] = []
        if not opf["language"].lower().startswith("en"):
            probs.append(f"language_not_english({opf['language']})")
        if opf["translators"]:
            probs.append("translation_requires_translator_rights_review")
        if not opf["modified"] or opf["modified"][:10] > GENAI_CUTOFF:
            probs.append(f"edition_modified_after_genai_cutoff({opf['modified'][:10]})")
        if year is None or year > US_PD_MAX_YEAR:
            probs.append(f"original_publication_year_unverified_or_after_{US_PD_MAX_YEAR}({year})")
        if len(opf["creators"]) != 1:
            probs.append(f"creator_count_{len(opf['creators'])}")
        meta = dict(common, title=opf["title"] or slug, retrieval_date=orec.retrieved_at, revision=f"master@{opf['modified'][:10]}",
                    author="; ".join(opf["creators"]) or "unknown", publication_date=str(year or "unknown"))  # fmt: skip
        if probs:  # any prefetch problem: do not download the text (translations/ambiguous creators need an individual rights review)
            stats["prefetch_rejected"] += 1
            cands.append(
                Candidate(
                    **meta,
                    language=opf["language"],
                    problems=tuple(probs),
                    raw={f"{base}/content.opf": orec.sha256},
                    raw_bytes=orec.size,
                    stage="prefetch_rejected",
                ).to_json()
            )
            continue
        parts, raw, size = (
            [],
            {f"{base}/content.opf": orec.sha256, f"{base}/text/colophon.xhtml": crec.sha256},
            orec.size + crec.size,
        )
        try:
            for href in opf["spine"]:
                b, r = fetcher.get(f"{base}/{href}")
                raw[f"{base}/{href}"], size = r.sha256, size + r.size
                parts.append(xhtml_text(b))
        except (Quarantined, ET.ParseError, ValueError, RuntimeError) as exc:
            cands.append(
                Candidate(
                    **meta,
                    language=opf["language"],
                    problems=(*probs, f"text_unavailable({type(exc).__name__})"),
                    raw=raw,
                    raw_bytes=size,
                    stage="prefetch_rejected",
                ).to_json()
            )
            continue
        text = "\n\n".join(p for p in parts if p).strip() + "\n"
        probs += rights_problems(text) + pii_problems(text)
        sha = write_text(extracted, text)
        cands.append(
            Candidate(
                **meta,
                language="en",
                license_id="US-PD-pre-1931-publication" if year and year <= US_PD_MAX_YEAR else "unknown",
                attribution=f"{opf['title']} by {'; '.join(opf['creators'])} ({year}); edition produced by Standard Ebooks (CC0 1.0); {common['canonical_url']}",
                rights_evidence=(
                    f"dc:rights:{opf['rights'][:400]}",
                    f"colophon_original_publication_year:{year}",
                    f"US term basis: first publication {year} <= {US_PD_MAX_YEAR}; non-US status NOT established",
                    f"source_scans:{'; '.join(opf['sources'])[:300]}",
                    f"raw_opf_sha256:{orec.sha256}",
                    f"raw_colophon_sha256:{crec.sha256}",
                ),  # fmt: skip
                authorship_evidence=(
                    f"dc:creator:{'; '.join(opf['creators'])}",
                    f"edition_dcterms_modified:{opf['modified']}",
                    f"pre_genai_basis:edition modified <= {GENAI_CUTOFF}; original text {year}",
                ),  # fmt: skip
                problems=tuple(probs),
                raw=raw,
                raw_bytes=size,
                text_sha256=sha,
                text_chars=len(text),
                extraction_version=EXTRACTOR,
                notes={"spine_files": len(opf["spine"]), "translators": opf["translators"]},
            ).to_json()
        )
        stats["acquired"] += 1
        have += 1
        log(f"se {slug}: {len(text)} chars problems={probs} {stats}")
    return stats
