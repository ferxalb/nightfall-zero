// firecrawl-intake converts an already captured Firecrawl response into a
// quarantine-only research record. It does not fetch URLs or admit documents.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"time"
)

type response struct {
	Success bool `json:"success"`
	Data    struct {
		Markdown string `json:"markdown"`
		Metadata struct {
			SourceURL  string `json:"sourceURL"`
			URL        string `json:"url"`
			StatusCode int    `json:"statusCode"`
			Engine     string `json:"engine"`
		} `json:"metadata"`
	} `json:"data"`
}

func digest(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }
func run(input io.Reader, output io.Writer, source string) error {
	if source == "" {
		return errors.New("source-id is required")
	}
	b, err := io.ReadAll(io.LimitReader(input, 32000001))
	if err != nil {
		return err
	}
	if len(b) > 32000000 {
		return errors.New("response exceeds 32 MB")
	}
	var r response
	if err = json.Unmarshal(b, &r); err != nil {
		return err
	}
	if !r.Success || r.Data.Markdown == "" || r.Data.Metadata.StatusCode != 200 || r.Data.Metadata.SourceURL == "" {
		return errors.New("incomplete or unsuccessful Firecrawl response")
	}
	record := map[string]any{"source_id": source, "canonical_url": r.Data.Metadata.SourceURL, "final_url": r.Data.Metadata.URL, "retrieval_date": time.Now().UTC().Format(time.RFC3339), "extraction_version": "firecrawl-local/unknown", "engine": r.Data.Metadata.Engine, "response_sha256": digest(b), "text_sha256": digest([]byte(r.Data.Markdown)), "text": r.Data.Markdown, "stage": "quarantine", "problems": []string{"unverified_source_registration", "unverified_raw_source", "unverified_rights", "unverified_authorship", "unverified_revision", "unreviewed"}}
	return json.NewEncoder(output).Encode(record)
}
func main() {
	source := flag.String("source-id", "", "registered source identifier (not independently verified)")
	flag.Parse()
	if err := run(os.Stdin, os.Stdout, *source); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
