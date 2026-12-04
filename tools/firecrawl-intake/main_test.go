package main

import (
	"bytes"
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
