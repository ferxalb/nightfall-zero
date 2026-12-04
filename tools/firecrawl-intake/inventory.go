package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type inventoryRow struct {
	ID           string   `json:"document_id"`
	Unit         string   `json:"unit_id"`
	Split        string   `json:"split"`
	Text         string   `json:"text"`
	Domain       string   `json:"domain"`
	Source       string   `json:"source_id"`
	Stage        string   `json:"stage"`
	TextSHA      string   `json:"text_sha256"`
	ExtractedSHA string   `json:"extracted_sha256"`
	CuratedSHA   string   `json:"curated_sha256"`
	Problems     []string `json:"problems"`
}

type auditFlag struct {
	Document  referenceID `json:"document"`
	Reference referenceID `json:"reference"`
	Reason    string      `json:"reason"`
}

type inventoryReport struct {
	ReferenceDocuments int                       `json:"reference_documents"`
	Excluded           map[string]int            `json:"excluded"`
	Remaining          map[string]inventoryCount `json:"remaining_by_domain"`
	Flags              []auditFlag               `json:"flags"`
}

type inventoryCount struct {
	Documents int `json:"documents"`
	Bytes     int `json:"utf8_bytes"`
}

func visitJSONL(file string, visit func(inventoryRow) error) error {
	stream, err := os.Open(file)
	if err != nil {
		return err
	}
	defer stream.Close()
	scanner := bufio.NewScanner(stream)
	scanner.Buffer(make([]byte, 64*1024), 64*1024*1024)
	for i := 1; scanner.Scan(); i++ {
		if strings.TrimSpace(scanner.Text()) == "" {
			continue
		}
		var row inventoryRow
		err := json.Unmarshal(scanner.Bytes(), &row)
		if err == nil {
			err = visit(row)
		}
		if err != nil {
			return fmt.Errorf("%s:%d: %w", file, i, err)
		}
	}
	return scanner.Err()
}

func inventory(work, baseline string, output io.Writer) error {
	shards, err := filepath.Glob(filepath.Join(baseline, "*.jsonl"))
	if err != nil || len(shards) == 0 {
		return fmt.Errorf("admitted reference has no JSONL shards: %s", baseline)
	}
	exact := make(map[string]referenceID)
	normalized := make(map[string]referenceID)
	index := make(similarityIndex)
	report := inventoryReport{
		Excluded:  make(map[string]int),
		Remaining: make(map[string]inventoryCount),
		Flags:     []auditFlag{},
	}
	for _, shard := range shards {
		if err := visitJSONL(shard, func(row inventoryRow) error {
			if row.ID == "" || row.Domain == "" || row.Text == "" ||
				(row.Split != "train" && row.Split != "validation" && row.Split != "test") ||
				!sha256ID.MatchString(row.ExtractedSHA) || digest([]byte(row.Text)) != row.CuratedSHA {
				return fmt.Errorf("invalid admitted reference row or text digest")
			}
			ref := referenceID{row.ID, row.Split}
			exact[row.ExtractedSHA], exact[row.CuratedSHA] = ref, ref
			normalized[normalizedDigest(row.Domain, row.Text)] = ref
			index.add(sampledShingles(row.Text, row.Domain == "programming"), ref)
			report.ReferenceDocuments++
			return nil
		}); err != nil {
			return err
		}
	}
	logs, err := filepath.Glob(filepath.Join(work, "*", "candidates.jsonl"))
	if err != nil || len(logs) == 0 {
		return fmt.Errorf("local quarantine has no candidate logs: %s", work)
	}
	if report.ReferenceDocuments == 0 {
		return fmt.Errorf("admitted reference is empty")
	}
	for _, log := range logs {
		if err := visitJSONL(log, func(row inventoryRow) error {
			if row.Stage != "acquired" || len(row.Problems) > 0 {
				report.Excluded["existing_candidate_problem"]++
				return nil
			}
			if row.Source != filepath.Base(filepath.Dir(log)) || row.Domain == "" || row.Unit == "" ||
				!sha256ID.MatchString(row.TextSHA) {
				return fmt.Errorf("invalid candidate identity")
			}
			file := filepath.Join(filepath.Dir(log), "extracted", row.TextSHA+".txt")
			data, err := os.ReadFile(file)
			if err != nil {
				return err
			}
			if digest(data) != row.TextSHA {
				return fmt.Errorf("candidate text digest mismatch")
			}
			ref := referenceID{row.Source + ":" + row.Unit, "quarantine"}
			norm := normalizedDigest(row.Domain, string(data))
			flag := func(other referenceID, reason string) {
				report.Excluded[reason]++
				report.Flags = append(report.Flags, auditFlag{ref, other, reason})
			}
			if other, ok := exact[row.TextSHA]; ok {
				flag(other, "exact_duplicate")
				return nil
			}
			if other, ok := normalized[norm]; ok {
				flag(other, "normalized_duplicate")
				return nil
			}
			samples := sampledShingles(string(data), row.Domain == "programming")
			matches := index.matches(samples)
			if len(matches) > 0 {
				refs := make([]referenceID, 0, len(matches))
				for other := range matches {
					refs = append(refs, other)
				}
				sort.Slice(refs, func(i, j int) bool {
					if matches[refs[i]] != matches[refs[j]] {
						return matches[refs[i]] > matches[refs[j]]
					}
					return refs[i].ID < refs[j].ID
				})
				flag(refs[0], "sampled_near_duplicate")
				return nil
			}
			count := report.Remaining[row.Domain]
			count.Documents++
			count.Bytes += len(data)
			report.Remaining[row.Domain] = count
			exact[row.TextSHA], normalized[norm] = ref, ref
			index.add(samples, ref)
			return nil
		}); err != nil {
			return err
		}
	}
	encoder := json.NewEncoder(output)
	encoder.SetIndent("", "  ")
	return encoder.Encode(report)
}
