package main

import (
	"math"
	"strings"
)

const (
	shingleWords        = 13
	minMatchingSamples  = 8
	maxShingleFrequency = 24
)

type referenceID struct {
	ID    string `json:"document_id"`
	Split string `json:"split"`
}

type similarityIndex map[uint64][]referenceID

// sampledShingles hashes 13-word windows and keeps approximately one in 32.
// Equal windows always have the same sample decision, including across edits.
func sampledShingles(text string, programming bool) map[uint64]struct{} {
	if !programming {
		text = strings.ToLower(text)
	}
	words := strings.Fields(text)
	samples := make(map[uint64]struct{})
	if len(words) < shingleWords {
		return samples
	}
	const base uint64 = 1099511628211
	var hashes [shingleWords]uint64
	var rolling uint64
	power := uint64(1)
	for i := 0; i < shingleWords; i++ {
		power *= base
	}
	for i, word := range words {
		hash := uint64(14695981039346656037)
		for j := range len(word) {
			hash = (hash ^ uint64(word[j])) * base
		}
		slot := i % shingleWords
		rolling = rolling*base + hash - hashes[slot]*power
		hashes[slot] = hash
		if i+1 >= shingleWords && (rolling^(rolling>>33)^(rolling>>17))&31 == 0 {
			samples[rolling] = struct{}{}
		}
	}
	return samples
}

func (index similarityIndex) add(samples map[uint64]struct{}, id referenceID) {
	for hash := range samples {
		if len(index[hash]) <= maxShingleFrequency {
			index[hash] = append(index[hash], id)
		}
	}
}

func (index similarityIndex) matches(samples map[uint64]struct{}) map[referenceID]int {
	counts := make(map[referenceID]int)
	usable := 0
	for hash := range samples {
		ids := index[hash]
		if len(ids) > maxShingleFrequency {
			continue
		}
		usable++
		for _, id := range ids {
			counts[id]++
		}
	}
	threshold := max(minMatchingSamples, int(math.Ceil(0.8*float64(usable))))
	for id, count := range counts {
		if count < threshold {
			delete(counts, id)
		}
	}
	return counts
}

func normalizedDigest(domain, text string) string {
	if domain == "programming" {
		return digest([]byte("code\x00" + strings.TrimRight(strings.ReplaceAll(text, "\r\n", "\n"), "\r\n")))
	}
	return digest([]byte("prose\x00" + strings.Join(strings.Fields(strings.ToLower(text)), " ")))
}
