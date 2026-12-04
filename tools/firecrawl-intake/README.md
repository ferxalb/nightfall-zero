# Firecrawl intake for Nightfall Zero

Use this Go module to acquire documentation pinned in Git, import saved
Firecrawl responses, and audit the local candidate inventory. It uses the Go
standard library. Run these commands from the repository root:

```sh
mkdir -p data/f3
(cd tools/firecrawl-intake && go build -o ../../data/f3/go-firecrawl .)
```

## Acquire pinned documentation

```sh
source_id=rust-book-72b2348
data/f3/go-firecrawl -source-id "$source_id" \
  -pinned-frame "research/f3b/frames/$source_id.json" -limit 25
```

Other supported frames are `rust-reference-b17be54`, `postgresql-docs-d74a366`,
`django-docs-0db8bf3`, and `numpy-docs-557a752`. Run one batch at a time to
honor the registered host interval. The module verifies the frame hash, license
files, and pinned Git blobs. It stores originals and evidence in
`data/f3/go-intake/`. Repeating the command resumes at the next document.

## Import a saved HTML capture

```sh
mkdir -p data/f3/firecrawl
data/f3/go-firecrawl -source-id "$SOURCE_ID" \
  < data/f3/firecrawl/capture.json > data/f3/firecrawl/intake.jsonl
```

Keep the independently archived original HTML alongside the saved Firecrawl
response. Verify the Markdown against that original during review. Intake
records carry response and text hashes and are marked as quarantined.

## Audit the candidates

```sh
data/f3/go-firecrawl -work data/f3 -inventory-reference data/f3/hf/data \
  > data/f3/go-corpus-audit.json
```

The audit verifies curated text against its recorded SHA-256 and checks every
candidate it evaluates against all reference splits and earlier retained
candidates. It reports exact and normalized duplicates and flags likely near
duplicates using sampled 13-word shingles. The report records the matched
document and its split. The similarity screen uses at least eight shared
samples and 80% candidate containment after removing frequent shingles.
Short matches and duplicates missed by sampling still require the full release
audit. Remaining volumes are in UTF-8 bytes.

The inventory reads candidate logs at `<work>/<source>/candidates.jsonl`.
Pinned acquisitions are archived separately until converted to reviewed
candidates. Release admission still requires family and leakage checks, signed
approval, and a frozen snapshot. Publish approved versions only to
[ferxalb/nightfall-zero-corpus](https://huggingface.co/datasets/ferxalb/nightfall-zero-corpus).
