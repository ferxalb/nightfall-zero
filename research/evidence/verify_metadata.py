"""Registry lookups (Crossref for DOIs, arXiv API for arXiv ids). Writes metadata.json. Network required.
A hit proves only that the identifier exists and carries this title/authors/date; it does NOT prove that
the paper's claims were read or checked (see registry.md `read_level`)."""

import json, re, sys, time, urllib.request

DOIS = {
    "dohare2024": "10.1038/s41586-024-07711-7",
    "kirkpatrick2017": "10.1073/pnas.1611835114",
    "hochreiter1997": "10.1162/neco.1997.9.8.1735",
    "mcclelland1995": "10.1037/0033-295X.102.3.419",
    "fedus2022": None,
}
ARXIV = {
    "titans2025": "2501.00663",
    "ibrahim2024": "2403.08763",
    "hu2021lora": "2106.09685",
    "cho2014gru": "1406.1078",
    "rusu2016prognn": "1606.04671",
    "shazeer2017moe": "1701.06538",
    "dehghani2018ut": "1807.03819",
    "pascanu2013": "1211.5063",
    "gu2023mamba": "2312.00752",
    "sun2024ttt": "2407.04620",
    "ba2016fastweights": "1610.06258",
    "fedus2021switch": "2101.03961",
}
out = {}


def get(url):
    req = urllib.request.Request(
        url, headers={"User-Agent": "nightfall-zero-evidence-check/0.1 (research metadata lookup)"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
        return r.read().decode()


for k, d in DOIS.items():
    if not d:
        continue
    m = json.loads(get(f"https://api.crossref.org/works/{d}"))["message"]
    out[k] = {
        "doi": d,
        "title": m["title"][0],
        "venue": (m.get("container-title") or [""])[0],
        "published": m["issued"]["date-parts"][0],
        "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in m.get("author", [])],
        "url": m["URL"],
        "type": m["type"],
    }
ids = ",".join(ARXIV.values())
xml = get(f"https://export.arxiv.org/api/query?id_list={ids}&max_results=50")
for e in xml.split("<entry>")[1:]:
    g = lambda t: re.sub(r"\s+", " ", re.search(rf"<{t}[^>]*>(.*?)</{t}>", e, re.S).group(1)).strip()
    aid = re.search(r"arxiv.org/abs/([\d.]+)", g("id")).group(1)
    key = next(k for k, v in ARXIV.items() if v == aid)
    out[key] = {
        "arxiv": aid,
        "title": g("title"),
        "published_v1": g("published")[:10],
        "authors": re.findall(r"<name>(.*?)</name>", e),
        "doi": (re.findall(r"<arxiv:doi[^>]*>(.*?)<", e) or [None])[0],
        "journal_ref": (re.findall(r"<arxiv:journal_ref[^>]*>(.*?)<", e) or [None])[0],
        "comment": (re.findall(r"<arxiv:comment[^>]*>(.*?)<", e, re.S) or [None])[0],
    }
missing = [k for k in list(ARXIV) + [k for k, d in DOIS.items() if d] if k not in out]
out["_missing"] = missing
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print("verified", len(out) - 1, "missing", missing)
