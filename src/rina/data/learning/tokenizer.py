"""Optional SentencePiece adapter. Dependency installation requires owner approval.

Identity normalization, byte fallback and explicit whitespace preservation are
required; exact round-trip checks remain a gate rather than an assumption.
"""

import hashlib
import importlib.metadata
import json
import os
import shutil
from pathlib import Path

from rina.data.learning.packing import rows

MAX_TRAINING_SENTENCE_CHARS = 60_000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind_preserved_tokenizer(source, destination, snapshot) -> dict:
    """Bind the unchanged tokenizer model to a new frozen snapshot without refitting it.

    The model bytes and vocabulary are copied and hash-checked. Only the
    snapshot binding changes; provenance retains the source manifest digest.
    """
    source, destination, snapshot = Path(source), Path(destination), Path(snapshot)
    if destination.exists():
        raise FileExistsError(f"tokenizer destination is append-only: {destination}")
    source_manifest_path = source / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    model_path = source / "tokenizer.model"
    if digest(model_path) != source_manifest.get("model_sha256"):
        raise ValueError("source tokenizer model digest differs from its manifest")
    snapshot_manifest_path = snapshot / "manifest.json"
    if not snapshot_manifest_path.is_file():
        raise FileNotFoundError(f"snapshot manifest not found: {snapshot_manifest_path}")
    destination.mkdir(parents=True)
    shutil.copyfile(model_path, destination / "tokenizer.model")
    vocab = source / "tokenizer.vocab"
    if vocab.exists():
        shutil.copyfile(vocab, destination / "tokenizer.vocab")
    manifest = {
        **source_manifest,
        "snapshot": snapshot.name,
        "snapshot_manifest_sha256": digest(snapshot_manifest_path),
        "preserved_from_manifest_sha256": digest(source_manifest_path),
        "tokenizer_refit": False,
    }
    if digest(destination / "tokenizer.model") != manifest["model_sha256"]:
        raise ValueError("copied tokenizer model digest changed")
    (destination / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def _training_sentences(documents):
    """Yield every training character in deterministic, bounded SentencePiece sentences.

    SentencePiece's BPE trainer uses 16-bit sentence-piece positions. A long legal document can
    exceed that limit, so preserve its full text while splitting only the tokenizer's input stream
    at nearby line boundaries. This affects tokenizer fitting only; packed model documents remain
    intact and retain their original reset boundaries.
    """
    for document in documents:
        text = document["text"]
        start = 0
        while start < len(text):
            end = min(start + MAX_TRAINING_SENTENCE_CHARS, len(text))
            if end < len(text):
                floor = start + MAX_TRAINING_SENTENCE_CHARS * 4 // 5
                newline = text.rfind("\n", floor, end)
                if newline >= floor:
                    end = newline + 1
            yield text[start:end]
            start = end


class Tokenizer:
    def __init__(self, directory, snapshot):
        import sentencepiece as spm

        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text())
        if self.manifest["snapshot"] != Path(snapshot).name:
            raise ValueError("tokenizer belongs to another snapshot")
        if digest(directory / "tokenizer.model") != self.manifest["model_sha256"]:
            raise ValueError("tokenizer hash mismatch")
        if importlib.metadata.version("sentencepiece") != self.manifest["sentencepiece"]:
            raise ValueError("SentencePiece runtime version mismatch")
        self.sp = spm.SentencePieceProcessor(model_file=str(directory / "tokenizer.model"))
        self.pad_id = self.sp.pad_id()
        if self.sp.vocab_size() != 8192 or self.pad_id < 0:
            raise ValueError("canonical F2 requires 8192 pieces and a padding id")

    def encode(self, text):
        return self.sp.encode(text, out_type=int)

    def decode(self, ids):
        return self.sp.decode(ids)

    def token_bytes(self, text):
        proto = self.sp.encode(text, out_type="immutable_proto")
        # Surface strings are original text spans, including whitespace.
        return [len(p.surface.encode("utf-8")) for p in proto.pieces]


def fit(snapshot, out, algorithm):
    import sentencepiece as spm

    if algorithm not in {"bpe", "unigram"}:
        raise ValueError("choose bpe or unigram")
    documents = rows(snapshot, "train")
    if not documents or not rows(snapshot, "validation") or not rows(snapshot, "test"):
        raise ValueError("freeze nonempty train/validation/test before fitting")
    sentences = list(_training_sentences(documents))
    if any(len(sentence) > MAX_TRAINING_SENTENCE_CHARS for sentence in sentences):
        raise ValueError("internal error: SentencePiece training sentence exceeded the safe length")
    if "".join(sentences) != "".join(r["text"] for r in documents):
        raise ValueError("tokenizer input segmentation did not preserve training text")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    options = dict(
        model_type=algorithm,
        vocab_size=8192,
        character_coverage=1.0,
        byte_fallback=True,
        normalization_rule_name="identity",
        add_dummy_prefix=False,
        remove_extra_whitespaces=False,
        escape_whitespaces=True,
        split_by_whitespace=False,
        allow_whitespace_only_pieces=True,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        pad_id=1,
        num_threads=1,
        shuffle_input_sentence=False,
        input_sentence_size=0,
        hard_vocab_limit=True,
        max_sentence_length=MAX_TRAINING_SENTENCE_CHARS,
    )
    # Keep the embedded trainer_spec.model_prefix stable across fresh output directories so
    # independently fitted artifacts can be compared byte-for-byte.
    previous_cwd = Path.cwd()
    try:
        os.chdir(out)
        spm.SentencePieceTrainer.train(sentence_iterator=iter(sentences), model_prefix="tokenizer", **options)
    finally:
        os.chdir(previous_cwd)
    manifest = {
        "snapshot": Path(snapshot).name,
        "snapshot_manifest_sha256": digest(Path(snapshot) / "manifest.json"),
        "train_documents": [[r["document_id"], r["curated_sha256"]] for r in documents],
        "training_input": {
            "unit": "document text split at newline boundaries",
            "max_sentence_chars": MAX_TRAINING_SENTENCE_CHARS,
            "sentences": len(sentences),
            "characters": sum(len(sentence) for sentence in sentences),
        },
        "sentencepiece": importlib.metadata.version("sentencepiece"),
        "options": options,
        "model_sha256": digest(out / "tokenizer.model"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def measure(snapshot, directory, split):
    tok = Tokenizer(directory, snapshot)
    groups = {}
    for r in rows(snapshot, split):
        ids = tok.encode(r["text"])
        for key in ("all", "domain:" + r["domain"], "source:" + r["source_id"], "language:" + r["language"]):
            g = groups.setdefault(
                key,
                dict(
                    documents=0, bytes=0, characters=0, tokens=0, unknown=0, roundtrip_failures=0, covered_characters=0
                ),
            )
            g["documents"] += 1
            g["bytes"] += len(r["text"].encode())
            g["characters"] += len(r["text"])
            g["tokens"] += len(ids)
            g["unknown"] += ids.count(tok.sp.unk_id())
            g["roundtrip_failures"] += tok.decode(ids) != r["text"]
            g["covered_characters"] += sum(
                len(p.surface)
                for p in tok.sp.encode(r["text"], out_type="immutable_proto").pieces
                if p.id != tok.sp.unk_id()
            )
    for g in groups.values():
        g["bytes_per_token"] = g["bytes"] / max(1, g["tokens"])
        g["tokens_per_character"] = g["tokens"] / max(1, g["characters"])
        g["unknown_rate"] = g["unknown"] / max(1, g["tokens"])
        g["coverage"] = g["covered_characters"] / max(1, g["characters"])
        g["token_share"] = g["tokens"] / max(1, groups["all"]["tokens"])
        g["byte_share"] = g["bytes"] / max(1, groups["all"]["bytes"])
    return groups
