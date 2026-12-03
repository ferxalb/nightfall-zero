"""GovInfo BILLS adapter for F3: the ADR-0006 frame with a larger bounded sample; reuses the verified per-document checks."""

from __future__ import annotations

from rina.data.acquisition.govinfo import (
    MEASURE_TYPES,
    SITEMAP_URL,
    US_GOV_RIGHTS_ID,
    check_bill_document,
    content_url,
    introduced_frame,
    parse_sitemap,
    stratified_sample,
)
from rina.data.extraction.extract import ExtractionStatus, extract
from rina.data.scale.common import CachedFetcher, Candidate, CandidateLog, Quarantined, log, pii_problems, write_text

SOURCE_ID = "govinfo-bills-118-scale"
CONGRESS, FRAME_YEARS, FLOOR = 118, (2023, 2024), 5
FRAME_SEED = 20261201  # same ranking seed as the F2 pilot, so the F2 sample is a prefix of each stratum's ranking


def run(fetcher: CachedFetcher, cands: CandidateLog, extracted, *, total: int) -> dict:
    ids: list[str] = []
    for y in FRAME_YEARS:
        data, _ = fetcher.get(SITEMAP_URL.format(year=y))
        ids += parse_sitemap(data)
    sample = stratified_sample(introduced_frame(ids, CONGRESS), total, FLOOR, FRAME_SEED)
    pkgs = [p for t in MEASURE_TYPES for p in sample[t]]
    stats = {"frame_packages": len(set(ids)), "sampled": len(pkgs), "acquired": 0, "failed": 0}
    for pkg in pkgs:
        if pkg in cands.done:
            continue
        url = content_url(pkg)
        common = dict(source_id=SOURCE_ID, domain="legal", unit_id=pkg, title=pkg, canonical_url=url, family_key=f"gov:{pkg}",
                      acquisition_method="www.govinfo.gov /content/pkg/<id>/html/<id>.htm; ADR-0006 stratified frame")  # fmt: skip
        try:
            data, rec = fetcher.get(url)
        except (Quarantined, RuntimeError, PermissionError) as exc:
            stats["failed"] += 1
            cands.append(
                Candidate(
                    **common, problems=(f"fetch_failed({type(exc).__name__})",), stage="prefetch_rejected"
                ).to_json()
            )
            continue
        res = extract(data, rec.content_type)
        if res.status is not ExtractionStatus.OK:
            stats["failed"] += 1
            cands.append(
                Candidate(
                    **common,
                    problems=(f"extraction_{res.status.value}",),
                    raw={url: rec.sha256},
                    raw_bytes=rec.size,
                    stage="prefetch_rejected",
                ).to_json()
            )
            continue
        chk = check_bill_document(url, rec.final_url, res.text)
        sha = write_text(extracted, res.text)
        sponsor = chk.notes.get("sponsor_line_candidate", "")
        cands.append(
            Candidate(
                **{**common, "family_key": f"gov:{chk.family_id or pkg}"},
                revision=chk.revision or "unknown",
                author="United States Congress",
                license_id=US_GOV_RIGHTS_ID,
                language="en",
                attribution="Public document of the U.S. Congress via the U.S. Government Publishing Office (govinfo.gov); 17 U.S.C. 105",
                rights_evidence=("govinfo policies https://www.govinfo.gov/about/policies; GPO Bills XML User Guide", f"raw_sha256:{rec.sha256}"),
                authorship_evidence=(f"govinfo_package:{chk.revision}", f"sponsor_line_candidate:{sponsor}" if sponsor else "sponsor_line_candidate:none"),
                problems=tuple(chk.problems) + tuple(pii_problems(res.text)),
                raw={url: rec.sha256}, raw_bytes=rec.size, text_sha256=sha, text_chars=len(res.text),
                extraction_version=f"{res.version}:{res.extractor}", retrieval_date=rec.retrieved_at, notes=dict(chk.notes),
            ).to_json()
        )  # fmt: skip
        stats["acquired"] += 1
        if stats["acquired"] % 25 == 0:
            log(f"gov: {stats}")
    return stats
