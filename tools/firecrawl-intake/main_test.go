package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestQuarantineAndFailures(t *testing.T) {
	var out bytes.Buffer
	valid := `{"success":true,"data":{"markdown":"hello","metadata":{"sourceURL":"https://example.com","statusCode":200}}}`
	if err := run(strings.NewReader(valid), &out, "source"); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"stage":"quarantine"`) || !strings.Contains(out.String(), `"unverified_rights"`) {
		t.Fatal(out.String())
	}
	for _, s := range []string{`{}`, `{"success":false}`, `not json`} {
		if run(strings.NewReader(s), &out, "source") == nil {
			t.Fatalf("accepted %s", s)
		}
	}
	if run(strings.NewReader(valid), &out, "") == nil {
		t.Fatal("accepted empty source")
	}
}

func TestPinnedIntakeResumesFromVerifiedBytes(t *testing.T) {
	root := t.TempDir()
	source := "rust-book-72b2348"
	frame := pinnedFrame{
		Repo: registeredRepos[source], Commit: strings.Repeat("a", 40), Notice: "Fixture",
	}
	for _, name := range []string{"LICENSE", "book.md"} {
		data := []byte(name)
		entry := frameEntry{Path: name, Blob: gitBlob(data), SHA256: digest(data)}
		raw := filepath.Join(root, source, frame.Commit, "raw")
		if err := os.MkdirAll(raw, 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(raw, entry.Blob), data, 0600); err != nil {
			t.Fatal(err)
		}
		if name == "LICENSE" {
			frame.Licenses = append(frame.Licenses, entry)
		} else {
			frame.Files = append(frame.Files, entry)
		}
	}

	intake := pinnedIntake{}
	for _, want := range []int{1, 0} {
		got, err := intake.collect(root, source, frame, 1)
		if err != nil || got != want {
			t.Fatalf("collect = %d, %v; want %d", got, err, want)
		}
	}
	raw := filepath.Join(root, source, frame.Commit, "raw", frame.Licenses[0].Blob)
	if err := os.WriteFile(raw, []byte("corrupt"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := intake.collect(root, source, frame, 1); err == nil {
		t.Fatal("accepted corrupted license evidence")
	}
}
