package main

import (
	"crypto/sha1"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"
)

const rawOrigin = "https://raw.githubusercontent.com"
const maxBlob = 4_000_000

var registeredRepos = map[string]string{
	"rust-book-72b2348":       "rust-lang/book",
	"rust-reference-b17be54":  "rust-lang/reference",
	"django-docs-0db8bf3":     "django/django",
	"numpy-docs-557a752":      "numpy/numpy",
	"postgresql-docs-d74a366": "postgres/postgres",
}
var registeredFrames = map[string]string{
	"rust-book-72b2348":       "e13b0e0d4584e9b828e38e4f29da6548ce4978314980bc54ed9c28e6f3849c04",
	"rust-reference-b17be54":  "4e3be77863b6181f2c0337441d268af52425cdfe758e8db432948a5b4287f6d5",
	"postgresql-docs-d74a366": "f543d804b697fdc382cd83143b6dfc6cf91e7b559ac8b50572739847e8104359",
	"django-docs-0db8bf3":     "f370343b4fc6037ab892294c46d57227130c92daed8e90fbbf573253bc3004da",
	"numpy-docs-557a752":      "3efe3ca6dd56cf5d0e51f56153dd331cf4b84bfc1ee33ef3f22a64b4dbfe1fef",
}
var gitSHA = regexp.MustCompile(`^[0-9a-f]{40}$`)
var sha256ID = regexp.MustCompile(`^[0-9a-f]{64}$`)

type frameEntry struct {
	Path   string `json:"path"`
	Blob   string `json:"blob_sha1"`
	SHA256 string `json:"sha256"`
}

type pinnedFrame struct {
	Repo     string       `json:"repo"`
	Commit   string       `json:"commit"`
	Files    []frameEntry `json:"files"`
	Licenses []frameEntry `json:"license_files"`
	Notice   string       `json:"copyright_notice"`
}

type pinnedIntake struct {
	client        *http.Client
	lastRequest   time.Time
	robotsChecked bool
}

func (p *pinnedIntake) request(target string) (*http.Response, error) {
	if delay := time.Second - time.Since(p.lastRequest); delay > 0 {
		time.Sleep(delay)
	}
	p.lastRequest = time.Now()
	return p.client.Get(target)
}

func (p *pinnedIntake) fetch(target string) ([]byte, error) {
	if !p.robotsChecked {
		resp, err := p.request(rawOrigin + "/robots.txt")
		if err != nil {
			return nil, err
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			return nil, fmt.Errorf("robots.txt returned %d; registry assumption requires review", resp.StatusCode)
		}
		p.robotsChecked = true
	}
	resp, err := p.request(target)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("raw fetch returned %d for %s", resp.StatusCode, target)
	}
	if media, _, _ := strings.Cut(resp.Header.Get("Content-Type"), ";"); media != "text/plain" {
		return nil, fmt.Errorf("unexpected content type for %s", target)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxBlob+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxBlob {
		return nil, errors.New("raw blob exceeds registered size limit")
	}
	return data, nil
}

func gitBlob(data []byte) string {
	h := sha1.New() // Git object identity. SHA-256 is separately recorded for the archived bytes.
	fmt.Fprintf(h, "blob %d\x00", len(data))
	h.Write(data)
	return fmt.Sprintf("%x", h.Sum(nil))
}

func (p *pinnedIntake) collect(root, source string, frame pinnedFrame, limit int) (int, error) {
	if registeredRepos[source] == "" || frame.Repo != registeredRepos[source] || !gitSHA.MatchString(frame.Commit) ||
		len(frame.Licenses) == 0 || strings.TrimSpace(frame.Notice) == "" || limit < 1 {
		return 0, errors.New("registered frame, pinned commit, license evidence and positive limit required")
	}
	out := filepath.Join(root, source, frame.Commit)
	if err := os.MkdirAll(out, 0700); err != nil {
		return 0, err
	}
	licenses := make(map[string]string, len(frame.Licenses))
	for _, entry := range frame.Licenses {
		if !sha256ID.MatchString(entry.SHA256) {
			return 0, errors.New("license SHA-256 missing")
		}
		sha, err := p.archive(out, frame, entry)
		if err != nil {
			return 0, err
		}
		licenses[entry.Path] = sha
	}
	count := 0
	for _, entry := range frame.Files {
		if count == limit {
			break
		}
		recordPath := filepath.Join(out, digest([]byte(entry.Path))+".json")
		if _, err := os.Stat(recordPath); err == nil {
			continue
		} else if !os.IsNotExist(err) {
			return count, err
		}
		sha, err := p.archive(out, frame, entry)
		if err != nil {
			return count, err
		}
		record := map[string]any{
			"source_id": source, "unit_id": entry.Path, "domain": "programming",
			"revision": frame.Commit, "git_blob_sha1": entry.Blob, "raw_sha256": sha,
			"canonical_url": (&url.URL{Scheme: "https", Host: "github.com",
				Path: "/" + frame.Repo + "/blob/" + frame.Commit + "/" + entry.Path}).String(),
			"license_sha256": licenses, "copyright_notice": frame.Notice,
			"stage": "quarantine", "retrieval_date": time.Now().UTC().Format(time.RFC3339),
		}
		data, err := json.MarshalIndent(record, "", "  ")
		if err != nil {
			return count, err
		}
		if err := writeAtomic(recordPath, data); err != nil {
			return count, err
		}
		count++
	}
	return count, nil
}

func (p *pinnedIntake) archive(out string, frame pinnedFrame, entry frameEntry) (string, error) {
	if entry.Path == "" || path.IsAbs(entry.Path) || path.Clean(entry.Path) != entry.Path ||
		entry.Path == ".." || strings.HasPrefix(entry.Path, "../") || !gitSHA.MatchString(entry.Blob) {
		return "", errors.New("invalid pinned frame entry")
	}
	dir := filepath.Join(out, "raw")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return "", err
	}
	dest := filepath.Join(dir, entry.Blob)
	data, err := os.ReadFile(dest)
	if os.IsNotExist(err) {
		target := (&url.URL{Scheme: "https", Host: "raw.githubusercontent.com",
			Path: "/" + frame.Repo + "/" + frame.Commit + "/" + entry.Path}).String()
		data, err = p.fetch(target)
	}
	if err != nil {
		return "", err
	}
	sha := digest(data)
	if len(data) > maxBlob || !utf8.Valid(data) || gitBlob(data) != entry.Blob ||
		(entry.SHA256 != "" && sha != entry.SHA256) {
		return "", fmt.Errorf("pinned bytes validation failed: %s", entry.Path)
	}
	return sha, writeAtomic(dest, data)
}

func writeAtomic(dest string, data []byte) error {
	tmp, err := os.CreateTemp(filepath.Dir(dest), ".intake-")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(data)
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	return os.Rename(tmp.Name(), dest)
}
