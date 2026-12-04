package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestInventoryFindsNormalizedHeldOutDuplicate(t *testing.T) {
	root := t.TempDir()
	baseline := filepath.Join(root, "reference")
	work := filepath.Join(root, "source")
	for _, dir := range []string{baseline, filepath.Join(work, "extracted")} {
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
	}

	writeRow := func(file string, row inventoryRow) {
		t.Helper()
		data, err := json.Marshal(row)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, append(data, '\n'), 0600); err != nil {
			t.Fatal(err)
		}
	}

	text := "A sample document."
	hash := digest([]byte(text))
	writeRow(filepath.Join(baseline, "test-000.jsonl"), inventoryRow{
		ID: "reference", Split: "test", Domain: "narrative_essays", Text: text, CuratedSHA: hash, ExtractedSHA: hash,
	})

	variant := []byte("A  SAMPLE document.\n")
	hash = digest(variant)
	if err := os.WriteFile(filepath.Join(work, "extracted", hash+".txt"), variant, 0600); err != nil {
		t.Fatal(err)
	}
	writeRow(filepath.Join(work, "candidates.jsonl"), inventoryRow{
		Unit: "candidate", Source: "source", Domain: "narrative_essays", Stage: "acquired", TextSHA: hash,
	})

	var output bytes.Buffer
	if err := inventory(root, baseline, &output); err != nil {
		t.Fatal(err)
	}
	var result inventoryReport
	if err := json.Unmarshal(output.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Flags) != 1 || result.Flags[0].Reference.Split != "test" ||
		result.Excluded["normalized_duplicate"] != 1 || len(result.Remaining) != 0 {
		t.Fatalf("unexpected report: %s", output.String())
	}
	if normalizedDigest("programming", "if x:\n    call()") == normalizedDigest("programming", "if x:\ncall()") {
		t.Fatal("normalization discarded code indentation")
	}
}

func TestSampledShinglesMatchEditedCopy(t *testing.T) {
	var text strings.Builder
	for i := 0; i < 2_000; i++ {
		fmt.Fprintf(&text, "word%d ", i)
	}
	reference := referenceID{"reference", "validation"}
	index := make(similarityIndex)
	index.add(sampledShingles(text.String(), false), reference)
	edited := strings.Replace(text.String(), "word500", "changed", 1)
	if index.matches(sampledShingles(edited, false))[reference] == 0 {
		t.Fatal("similar text missed the sampled containment check")
	}
	if len(index.matches(sampledShingles("unrelated short document", false))) != 0 {
		t.Fatal("short unrelated text matched")
	}
}
