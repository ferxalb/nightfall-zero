# Firecrawl intake prototype

Convert a saved `firecrawl-local scrape` JSON response into a research-only JSONL record:

```sh
cd tools/firecrawl-intake
go run . -source-id rust-book-72b2348 < /path/to/firecrawl.json > /path/to/quarantine.jsonl
```

Use an ignored quarantine location, never commit the response or extracted text. This tool does not fetch, validate the source registry, verify raw bytes, enforce robots or network policy, or implement the existing `Candidate` contract. It deliberately marks every record unverified and unreviewed. Its output is not accepted by the existing corpus pipeline and must not be used for training or published as an admitted dataset. Acquisition and integration remain to be implemented.
