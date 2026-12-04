// firecrawl-intake imports Firecrawl captures and archives registered pinned files.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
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
	framePath := flag.String("pinned-frame", "", "registered pinned programming frame JSON")
	work := flag.String("work", "data/f3/go-intake", "quarantine directory")
	baseline := flag.String("inventory-reference", "", "admitted JSONL directory for a local quarantine inventory")
	limit := flag.Int("limit", 25, "maximum new pinned documents per run")
	flag.Parse()
	var err error
	switch {
	case *baseline != "" && *framePath != "":
		err = errors.New("inventory and pinned intake are separate commands")
	case *baseline != "":
		err = inventory(*work, *baseline, os.Stdout)
	case *framePath != "":
		err = runPinned(*framePath, *work, *source, *limit)
	default:
		err = run(os.Stdin, os.Stdout, *source)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func runPinned(framePath, work, source string, limit int) error {
	data, err := os.ReadFile(framePath)
	if err != nil {
		return err
	}
	if digest(data) != registeredFrames[source] {
		return errors.New("frame does not match the registered digest")
	}
	var frame pinnedFrame
	if err := json.Unmarshal(data, &frame); err != nil {
		return err
	}
	intake := pinnedIntake{client: &http.Client{
		Timeout:       30 * time.Second,
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error { return http.ErrUseLastResponse },
	}}
	count, err := intake.collect(work, source, frame, limit)
	fmt.Printf("%s: %d new documents in quarantine\n", source, count)
	return err
}
