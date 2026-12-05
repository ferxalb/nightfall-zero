from __future__ import annotations

from rina.data.learning.conversations import (
    ConversationExample,
    ConversationMessage,
    dolly15k_examples,
    encode_conversation,
    oasst1_branches,
    pack_conversations,
    serialize_messages,
)


class CharTokenizer:
    pad_id = 0

    def encode(self, text):
        return [ord(c) + 1 for c in text]

    def decode(self, ids):
        return "".join(chr(i - 1) for i in ids)


def example(name, user, assistant):
    return ConversationExample(
        name,
        "test-source",
        "r1",
        "CC0-1.0",
        (
            ConversationMessage("user", user, f"{name}-u"),
            ConversationMessage("assistant", assistant, f"{name}-a", f"{name}-u"),
        ),
    )


def test_encoding_keeps_turn_ends_and_assistant_only_targets():
    tokenizer = CharTokenizer()
    conversation = example("c1", "Why?", "Because.")
    encoded = encode_conversation(conversation, tokenizer)
    decoded = tokenizer.decode(encoded.ids)
    assert decoded == serialize_messages(conversation.messages)
    assert len(encoded.ids) == len(encoded.assistant_targets)
    assert len(encoded.turn_end_positions) == 2
    assert encoded.turn_end_positions[-1] == len(encoded.ids) - 1
    assistant_text_start = decoded.index("<|assistant|>\n") + len("<|assistant|>\n")
    assistant_end = decoded.index("<|end_turn|>", assistant_text_start) + len("<|end_turn|>\n")
    assert all(not encoded.assistant_targets[i] for i in range(assistant_text_start))
    assert all(encoded.assistant_targets[i] for i in range(assistant_text_start, assistant_end))
    assert not any(encoded.assistant_targets[i] for i in range(assistant_end, len(encoded.ids)))


def test_packing_resets_conversations_and_pads_without_cross_target():
    tokenizer = CharTokenizer()
    batches = pack_conversations([example("a", "hi", "hello"), example("b", "ok", "yes")], tokenizer, seq_len=128)
    assert batches
    row = batches[0]
    reset_positions = [i for i, value in enumerate(row.reset[0]) if value]
    assert len(reset_positions) == 2
    for pos in reset_positions:
        assert row.target_allowed[0][pos] is False
    assert all(not valid or token != tokenizer.pad_id for token, valid in zip(row.ids[0], row.valid[0], strict=True))
    assert all(not allowed for allowed, valid in zip(row.target_allowed[0], row.valid[0], strict=True) if not valid)


def test_oasst_adapter_filters_synthetic_deleted_unreviewed_and_pii_rows():
    rows = [
        {
            "message_id": "u",
            "parent_id": None,
            "message_tree_id": "tree",
            "user_id": "must-not-copy",
            "role": "prompter",
            "lang": "en",
            "text": "Question",
            "synthetic": False,
            "deleted": False,
            "review_result": True,
            "tree_state": "ready_for_export",
            "labels": {"name": ["pii"], "value": [0]},
        },
        {
            "message_id": "a",
            "parent_id": "u",
            "message_tree_id": "tree",
            "user_id": "must-not-copy",
            "role": "assistant",
            "lang": "en",
            "text": "Answer",
            "synthetic": False,
            "deleted": False,
            "review_result": True,
            "tree_state": "ready_for_export",
            "labels": {"name": ["pii"], "value": [0]},
        },
        {
            "message_id": "u2",
            "parent_id": None,
            "message_tree_id": "tree2",
            "role": "prompter",
            "lang": "en",
            "text": "Sensitive",
            "synthetic": False,
            "deleted": False,
            "review_result": True,
            "tree_state": "ready_for_export",
            "labels": {"name": ["pii"], "value": [1]},
        },
        {
            "message_id": "a2",
            "parent_id": "u2",
            "message_tree_id": "tree2",
            "role": "assistant",
            "lang": "en",
            "text": "Generated answer",
            "synthetic": True,
            "deleted": False,
            "review_result": True,
            "tree_state": "ready_for_export",
            "labels": {"name": ["pii"], "value": [0]},
        },
        {
            "message_id": "u3",
            "parent_id": None,
            "message_tree_id": "tree3",
            "role": "prompter",
            "lang": "en",
            "text": "Contact me at person@example.com",
            "synthetic": False,
            "deleted": False,
            "review_result": True,
            "tree_state": "ready_for_export",
            "labels": {"name": ["pii"], "value": [0]},
        },
        {
            "message_id": "a3",
            "parent_id": "u3",
            "message_tree_id": "tree3",
            "role": "assistant",
            "lang": "en",
            "text": "I'll keep that private.",
            "synthetic": False,
            "deleted": False,
            "review_result": True,
            "tree_state": "ready_for_export",
            "labels": {"name": ["pii"], "value": [0]},
        },
    ]
    examples, counts = oasst1_branches(rows, revision="a" * 40, license_id="Apache-2.0")
    assert len(examples) == 1
    assert [m.role for m in examples[0].messages] == ["user", "assistant"]
    assert all("user_id" not in m.__dict__ for m in examples[0].messages)
    assert counts["positive_privacy_or_content_label"] == 1
    assert counts["synthetic_or_unknown"] == 1
    assert counts["contact_pattern"] == 1


def test_dolly_adapter_requires_explicit_source_review_and_excludes_unattributed_context():
    rows = [{"instruction": "Explain this", "context": "A short paragraph", "response": "Here is an explanation."}]
    try:
        dolly15k_examples(
            rows, revision="b" * 40, license_approved=False, human_authorship_verified=True, pii_screened=True
        )
    except PermissionError:
        pass
    else:
        raise AssertionError("unapproved Dolly license must fail closed")
    examples, skipped = dolly15k_examples(
        rows, revision="b" * 40, license_approved=True, human_authorship_verified=True, pii_screened=True
    )
    assert examples == []
    assert skipped["context_source_attribution_unresolved"] == 1


def test_dolly_adapter_accepts_human_pair_without_copied_context_after_source_approval():
    rows = [{"instruction": "Explain this", "context": "", "response": "Here is an explanation."}]
    examples, _ = dolly15k_examples(
        rows, revision="b" * 40, license_approved=True, human_authorship_verified=True, pii_screened=True
    )
    assert examples[0].messages[0].text == "Explain this"
    assert examples[0].messages[1].text == "Here is an explanation."


def test_dolly_adapter_drops_contact_patterns_after_source_approval():
    rows = [{"instruction": "Call (555) 123-4567", "context": "", "response": "I will not."}]
    examples, skipped = dolly15k_examples(
        rows, revision="b" * 40, license_approved=True, human_authorship_verified=True, pii_screened=True
    )
    assert examples == []
    assert skipped["contact_pattern"] == 1


def test_stage_c_target_mask_only_selects_assistant_tokens_and_respects_reset():
    try:
        import torch
    except ImportError:
        import pytest

        pytest.skip("PyTorch is unavailable on this local runtime")
    from rina.training.communication import communication_target_mask

    ids = torch.tensor([[1, 2, 3, 4, 5]])
    valid = torch.ones_like(ids, dtype=torch.bool)
    reset = torch.tensor([[True, False, False, True, False]])
    allowed = torch.tensor([[False, True, True, False, True]])
    assistant = torch.tensor([[False, False, True, False, True]])
    mask = communication_target_mask(ids, valid, reset, allowed, assistant, assistant_only=True)
    assert mask.tolist() == [[False, True, False, True]]
