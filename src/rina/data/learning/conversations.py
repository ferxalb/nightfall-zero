"""Conversation records and deterministic turn-preserving token packing.

This module contains no acquisition or approval logic. Its inputs must already
be admitted into a pinned, verified snapshot. Source-specific adapters are
fail-closed and keep original message text unchanged; role and turn markers are
training structure, not generated rewrites.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rina.data.snapshots import load_snapshot

ROLE_TAG = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}
TURN_END = "<|end_turn|>"
EXCLUDED_OASST_LABELS = frozenset({"spam", "lang_mismatch", "pii", "not_appropriate", "hate_speech", "sexual_content"})
EMAIL_PATTERN = re.compile(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")


def contact_pattern_flags(text: str) -> tuple[str, ...]:
    """Conservative email/phone pattern flags; every hit still needs human review."""
    flags = []
    if EMAIL_PATTERN.search(text):
        flags.append("email_pattern")
    if PHONE_PATTERN.search(text):
        flags.append("phone_pattern")
    return tuple(flags)


@dataclass(frozen=True)
class ConversationMessage:
    role: str
    text: str
    source_message_id: str
    parent_id: str | None = None

    def __post_init__(self):
        if self.role not in ROLE_TAG:
            raise ValueError(f"unsupported conversation role: {self.role}")
        if not self.text.strip():
            raise ValueError("conversation messages must contain non-whitespace text")
        if not self.source_message_id:
            raise ValueError("source message id is required for provenance")


@dataclass(frozen=True)
class ConversationExample:
    conversation_id: str
    source_id: str
    source_revision: str
    license_id: str
    messages: tuple[ConversationMessage, ...]

    def __post_init__(self):
        if not all((self.conversation_id, self.source_id, self.source_revision, self.license_id)):
            raise ValueError("conversation provenance must be complete")
        if len(self.messages) < 2:
            raise ValueError("a conversation needs at least two messages")


@dataclass(frozen=True)
class EncodedConversation:
    conversation_id: str
    source_id: str
    ids: tuple[int, ...]
    assistant_targets: tuple[bool, ...]
    turn_end_positions: tuple[int, ...]


@dataclass(frozen=True)
class PackedConversationBatch:
    ids: tuple[tuple[int, ...], ...]
    valid: tuple[tuple[bool, ...], ...]
    reset: tuple[tuple[bool, ...], ...]
    target_allowed: tuple[tuple[bool, ...], ...]
    assistant_targets: tuple[tuple[bool, ...], ...]
    conversations: tuple[tuple[str, ...], ...]


def serialize_messages(messages: Iterable[ConversationMessage]) -> str:
    """Serialize the exact source strings in a stable role-and-turn format."""
    parts = []
    for message in messages:
        parts.append(f"{ROLE_TAG[message.role]}\n{message.text}\n{TURN_END}\n")
    return "".join(parts)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_snapshot_sidecar(snapshot: str | Path, examples: Iterable[ConversationExample]) -> dict[str, Any]:
    """Bind structured message spans to an already frozen conversation snapshot.

    The core snapshot remains the source of training text and provenance. This
    sidecar supplies roles and source message IDs for assistant-only masking.
    It is independently content-addressed and tied to the snapshot directory.
    """
    root = Path(snapshot)
    docs = load_snapshot(root).to_pylist()
    by_id = {d["document_id"]: d for d in docs}
    ordered = sorted(examples, key=lambda e: e.conversation_id)
    if len({e.conversation_id for e in ordered}) != len(ordered):
        raise ValueError("conversation sidecar ids must be unique")
    lines = []
    for example in ordered:
        doc_id = example.conversation_id
        if doc_id not in by_id:
            raise ValueError(f"conversation {doc_id} is absent from the frozen snapshot")
        if by_id[doc_id]["text"] != serialize_messages(example.messages):
            raise ValueError(f"conversation text differs from frozen snapshot for {doc_id}")
        if any(
            by_id[doc_id][key] != expected
            for key, expected in (
                ("source_id", example.source_id),
                ("license_id", example.license_id),
                ("revision", example.source_revision),
            )
        ):
            raise ValueError(f"conversation provenance differs from frozen snapshot for {doc_id}")
        record = {
            "document_id": doc_id,
            "source_id": example.source_id,
            "source_revision": example.source_revision,
            "license_id": example.license_id,
            "messages": [
                {
                    "role": m.role,
                    "text": m.text,
                    "source_message_id": m.source_message_id,
                    "parent_id": m.parent_id,
                }
                for m in example.messages
            ],
        }
        lines.append(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    data_path = root / "conversation-messages.jsonl"
    manifest_path = root / "conversation-manifest.json"
    if data_path.exists() or manifest_path.exists():
        raise FileExistsError("snapshot conversation sidecars are append-only")
    data_path.write_bytes(payload)
    manifest = {
        "format": "rina-conversation-sidecar-v1",
        "snapshot_id": root.name,
        "snapshot_manifest_sha256": _sha256((root / "manifest.json").read_bytes()),
        "conversation_count": len(ordered),
        "messages_sha256": _sha256(payload),
        "messages_file": data_path.name,
    }
    manifest["manifest_sha256"] = _sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_snapshot_conversations(snapshot: str | Path, split: str = "train") -> list[ConversationExample]:
    """Load admitted turns only through ``load_snapshot`` and verify the sidecar binding."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("explicit frozen split required")
    root = Path(snapshot)
    all_docs = {d["document_id"]: d for d in load_snapshot(root).to_pylist()}
    docs = {doc_id: d for doc_id, d in all_docs.items() if d["split"] == split}
    manifest = json.loads((root / "conversation-manifest.json").read_text(encoding="utf-8"))
    raw_manifest = dict(manifest)
    claimed = raw_manifest.pop("manifest_sha256", None)
    actual_manifest = _sha256(json.dumps(raw_manifest, sort_keys=True, separators=(",", ":")).encode())
    data_path = root / manifest["messages_file"]
    if data_path.parent != root or data_path.is_absolute():
        raise ValueError("conversation sidecar path must stay inside its snapshot")
    payload = data_path.read_bytes()
    if (
        manifest.get("format") != "rina-conversation-sidecar-v1"
        or manifest.get("snapshot_id") != root.name
        or manifest.get("snapshot_manifest_sha256") != _sha256((root / "manifest.json").read_bytes())
        or manifest.get("messages_sha256") != _sha256(payload)
        or claimed != actual_manifest
    ):
        raise ValueError("conversation sidecar digest or snapshot binding failed")
    out = []
    seen = set()
    lines = payload.decode("utf-8").splitlines()
    if manifest.get("conversation_count") != len(lines):
        raise ValueError("conversation sidecar count differs from its manifest")
    for line in lines:
        row = json.loads(line)
        doc_id = row["document_id"]
        if doc_id in seen:
            raise ValueError(f"duplicate conversation sidecar row {doc_id}")
        seen.add(doc_id)
        if doc_id not in all_docs:
            raise ValueError(f"conversation sidecar row {doc_id} is absent from the frozen snapshot")
        source_doc = all_docs[doc_id]
        if (
            any(row.get(key) != source_doc.get(key) for key in ("source_id", "license_id"))
            or row.get("source_revision") != source_doc.get("revision")
        ):
            raise ValueError(f"conversation sidecar provenance differs from frozen text for {doc_id}")
        if doc_id not in docs:
            continue
        messages = tuple(ConversationMessage(**m) for m in row["messages"])
        if serialize_messages(messages) != docs[doc_id]["text"]:
            raise ValueError(f"conversation sidecar text differs from frozen text for {doc_id}")
        out.append(
            ConversationExample(
                doc_id,
                row["source_id"],
                row["source_revision"],
                row["license_id"],
                messages,
            )
        )
    if not out:
        raise ValueError(f"no admitted conversations in split {split}")
    return out


def _label_map(labels: Any) -> dict[str, Any]:
    """Normalize OASST's columnar labels struct without retaining user identifiers."""
    if not isinstance(labels, Mapping):
        return {}
    names, values = labels.get("name", ()), labels.get("value", ())
    if not isinstance(names, (list, tuple)) or not isinstance(values, (list, tuple)):
        return {}
    return {str(k): v for k, v in zip(names, values, strict=False)}


def oasst1_branches(
    rows: Iterable[Mapping[str, Any]],
    *,
    revision: str,
    license_id: str,
    min_messages: int = 2,
    max_messages: int = 32,
) -> tuple[list[ConversationExample], dict[str, int]]:
    """Build root-to-leaf English OASST1 branches with strict human/privacy filters.

    Requirements intentionally fail closed: every retained node must be an
    exported, reviewed, non-synthetic, non-deleted English message and carry no
    positive PII/content-policy label. ``user_id`` is never copied.
    """
    if not revision or not license_id or min_messages < 2 or max_messages < min_messages:
        raise ValueError("pinned revision and consistent message limits are required")
    reasons: Counter[str] = Counter()
    accepted: dict[str, dict[str, Any]] = {}
    for row in rows:
        mid = row.get("message_id")
        if not mid:
            reasons["missing_message_id"] += 1
            continue
        if row.get("lang") != "en":
            reasons["non_english"] += 1
            continue
        if row.get("role") not in {"prompter", "assistant"}:
            reasons["unsupported_role"] += 1
            continue
        if row.get("synthetic") is not False:
            reasons["synthetic_or_unknown"] += 1
            continue
        if row.get("deleted") is not False:
            reasons["deleted_or_unknown"] += 1
            continue
        if row.get("review_result") is not True or row.get("tree_state") != "ready_for_export":
            reasons["not_approved_for_export"] += 1
            continue
        labels = _label_map(row.get("labels"))
        if "pii" not in labels:
            reasons["unknown_pii_label"] += 1
            continue
        if any(float(labels.get(name, 0) or 0) > 0 for name in EXCLUDED_OASST_LABELS):
            reasons["positive_privacy_or_content_label"] += 1
            continue
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            reasons["empty_text"] += 1
            continue
        if contact_pattern_flags(row["text"]):
            reasons["contact_pattern"] += 1
            continue
        if not row.get("message_tree_id"):
            reasons["missing_tree_id"] += 1
            continue
        accepted[str(mid)] = dict(row)

    children: dict[str, list[str]] = {}
    groups: dict[str, list[str]] = {}
    for mid, row in accepted.items():
        parent = row.get("parent_id")
        if parent in accepted:
            children.setdefault(str(parent), []).append(mid)
        tree = str(row["message_tree_id"])
        groups.setdefault(tree, []).append(mid)

    examples: list[ConversationExample] = []
    seen: set[tuple[str, ...]] = set()
    for tree, node_ids in sorted(groups.items()):
        leaves = sorted(mid for mid in node_ids if mid not in children)
        for leaf in leaves:
            chain: list[str] = []
            current: str | None = leaf
            visited: set[str] = set()
            while current is not None and current in accepted:
                if current in visited:
                    reasons["parent_cycle"] += 1
                    chain = []
                    break
                visited.add(current)
                node = accepted[current]
                if str(node["message_tree_id"]) != tree:
                    reasons["cross_tree_parent"] += 1
                    chain = []
                    break
                chain.append(current)
                parent = node.get("parent_id")
                current = str(parent) if parent in accepted else None
            chain.reverse()
            signature = tuple(chain)
            if len(signature) < min_messages or len(signature) > max_messages or signature in seen:
                reasons["branch_length_or_duplicate"] += 1
                continue
            if accepted[signature[-1]]["role"] != "assistant":
                reasons["branch_does_not_end_with_assistant"] += 1
                continue
            messages = tuple(
                ConversationMessage(
                    "user" if accepted[mid]["role"] == "prompter" else "assistant",
                    str(accepted[mid]["text"]),
                    mid,
                    str(accepted[mid]["parent_id"]) if accepted[mid].get("parent_id") else None,
                )
                for mid in signature
            )
            examples.append(
                ConversationExample(f"{tree}:{leaf}", "OpenAssistant/oasst1", revision, license_id, messages)
            )
            seen.add(signature)
            reasons["accepted_branches"] += 1
    return examples, dict(sorted(reasons.items()))


def dolly15k_examples(
    rows: Iterable[Mapping[str, Any]],
    *,
    revision: str,
    license_approved: bool,
    human_authorship_verified: bool,
    pii_screened: bool,
) -> tuple[list[ConversationExample], dict[str, int]]:
    """Convert Dolly prompts into human instruction conversations after signed source review."""
    if not (license_approved and human_authorship_verified and pii_screened):
        raise PermissionError(
            "Dolly requires approved CC BY-SA terms, verified human authorship, and a completed privacy screen"
        )
    if not revision:
        raise ValueError("Dolly source revision must be pinned")
    out = []
    skipped = Counter()
    for i, row in enumerate(rows):
        prompt, response = row.get("instruction"), row.get("response")
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(response, str) or not response.strip():
            skipped["missing_prompt_or_response"] += 1
            continue
        context = row.get("context")
        if contact_pattern_flags("\n".join((prompt, context if isinstance(context, str) else "", response))):
            skipped["contact_pattern"] += 1
            continue
        if isinstance(context, str) and context.strip():
            skipped["context_source_attribution_unresolved"] += 1
            continue
        messages = (
            ConversationMessage("user", prompt, f"dolly:{i}:prompt"),
            ConversationMessage("assistant", response, f"dolly:{i}:response", f"dolly:{i}:prompt"),
        )
        out.append(
            ConversationExample(f"dolly:{i}", "databricks/databricks-dolly-15k", revision, "CC-BY-SA-3.0", messages)
        )
    return out, dict(sorted(skipped.items()))


def encode_conversation(example: ConversationExample, tokenizer) -> EncodedConversation:
    """Encode one branch while preserving speaker, turn boundaries, and assistant spans."""
    ids: list[int] = []
    assistant: list[bool] = []
    ends: list[int] = []
    for message in example.messages:
        header = tokenizer.encode(f"{ROLE_TAG[message.role]}\n")
        body = tokenizer.encode(message.text)
        suffix = tokenizer.encode(f"\n{TURN_END}\n")
        ids.extend(header)
        assistant.extend([False] * len(header))
        ids.extend(body)
        assistant.extend([message.role == "assistant"] * len(body))
        ids.extend(suffix)
        assistant.extend([message.role == "assistant"] * len(suffix))
        ends.append(len(ids) - 1)
    if len(ids) < 2:
        raise ValueError("encoded conversation is too short to supervise")
    return EncodedConversation(example.conversation_id, example.source_id, tuple(ids), tuple(assistant), tuple(ends))


def pack_conversations(
    examples: Iterable[ConversationExample],
    tokenizer,
    *,
    seq_len: int = 512,
    seed: int = 0,
    overlap: int | None = None,
    pad_id: int | None = None,
) -> list[PackedConversationBatch]:
    """Pack deterministically with reset markers and no cross-conversation target."""
    overlap = min(64, max(0, seq_len // 4)) if overlap is None else overlap
    if seq_len < 2 or not 0 <= overlap < seq_len // 2:
        raise ValueError("require seq_len >= 2 and overlap smaller than half the sequence")
    pad_id = tokenizer.pad_id if pad_id is None else pad_id
    encoded = [encode_conversation(e, tokenizer) for e in examples]
    random.Random(seed).shuffle(encoded)  # noqa: S311 - deterministic data ordering, not a security boundary
    segments: list[tuple[EncodedConversation, int, int, int]] = []
    for example in encoded:
        n = len(example.ids)
        if n <= seq_len:
            segments.append((example, 0, n, 1))
            continue
        start = 0
        previous_end: int | None = None
        boundaries = set(example.turn_end_positions)
        while start < n:
            end = min(n, start + seq_len)
            first_target = start + 1 if previous_end is None else previous_end
            segments.append((example, start, end, first_target))
            if end == n:
                break
            proposed = max(start + 1, end - overlap)
            prior_turn_ends = [p + 1 for p in boundaries if start < p + 1 <= proposed and p + 1 < end]
            previous_end = end
            start = max(prior_turn_ends) if prior_turn_ends else proposed

    rows: list[PackedConversationBatch] = []
    row_ids: list[int] = []
    row_valid: list[bool] = []
    row_reset: list[bool] = []
    row_allowed: list[bool] = []
    row_assistant: list[bool] = []
    row_conversations: list[str] = []

    def flush():
        if not row_ids:
            return
        pad = seq_len - len(row_ids)
        rows.append(
            PackedConversationBatch(
                (tuple(row_ids + [pad_id] * pad),),
                (tuple(row_valid + [False] * pad),),
                (tuple(row_reset + [False] * pad),),
                (tuple(row_allowed + [False] * pad),),
                (tuple(row_assistant + [False] * pad),),
                (tuple(row_conversations),),
            )
        )
        row_ids.clear()
        row_valid.clear()
        row_reset.clear()
        row_allowed.clear()
        row_assistant.clear()
        row_conversations.clear()

    for example, start, end, first_target in segments:
        part = list(example.ids[start:end])
        if not part:
            continue
        if len(row_ids) + len(part) > seq_len:
            flush()
        # Every segment starts at a fresh recurrent sequence; for later windows,
        # inputs before the non-overlap point are context only and receive no loss.
        row_offset = len(row_ids)
        for local, token in enumerate(part):
            global_pos = start + local
            row_ids.append(token)
            row_valid.append(True)
            row_reset.append(local == 0)
            row_allowed.append(global_pos >= first_target)
            row_assistant.append(example.assistant_targets[global_pos])
        row_allowed[row_offset] = False
        row_conversations.append(example.conversation_id)
    flush()
    return rows
