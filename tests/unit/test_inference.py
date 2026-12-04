"""rina.inference: loading (both checkpoint layouts), incremental generation, sampling rules, local-only server.

Tiny random-init models and a byte-level test tokenizer only; nothing here is or enters a corpus."""

import json
import math
import threading
import urllib.request

import pytest

torch = pytest.importorskip("torch")

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation  # noqa: E402
from rina.inference.runtime import (  # noqa: E402
    GenerationConfig,
    Rina,
    config_from_dict,
    load_model,
    next_token_probs,
    weights_sha256,
)
from rina.training.step import checkpoint_state  # noqa: E402

CFG = dict(vocab=260, width=32, heads=2, experts=3, hidden=48, rank=4)


class ByteTok:
    """Test tokenizer: id = byte + 4 (0 unk, 1 pad)."""

    pad_id = 1

    class sp:  # noqa: N801
        @staticmethod
        def unk_id():
            return 0

        @staticmethod
        def id_to_piece(i):
            return f"<{i}>"

    def encode(self, text):
        return [b + 4 for b in text.encode()]

    def decode(self, ids):
        return bytes(i - 4 for i in ids if i >= 4).decode("utf-8", errors="replace")

    def token_bytes(self, text):
        return [1] * len(text.encode())


def tiny(seed=0):
    torch.manual_seed(seed)
    return Foundation(FoundationConfig(**CFG)).eval()


def make_rina(seed=0):
    return Rina(tiny(seed), ByteTok(), {"checkpoint": "test", "step": 0, "parameters": 0, "architecture": {}})


def test_greedy_stream_equals_full_recompute():
    r = make_rina()
    out = r.generate("abc", GenerationConfig(max_new_tokens=12, temperature=0))
    ids = ByteTok().encode("abc")
    with torch.no_grad():
        for _ in range(12):
            logits, _, _, _ = r.model(torch.tensor([ids]))
            s = logits[0, -1].clone()
            s[0] = s[1] = -math.inf
            ids.append(int(s.argmax()))
    assert out["ids"] == ids[3:]


def test_sampling_reproducible_by_seed_and_varies_across_seeds():
    r = make_rina()
    a = r.generate("hello", GenerationConfig(max_new_tokens=20, temperature=1.0, top_p=1.0, seed=7))
    b = r.generate("hello", GenerationConfig(max_new_tokens=20, temperature=1.0, top_p=1.0, seed=7))
    c = r.generate("hello", GenerationConfig(max_new_tokens=20, temperature=1.0, top_p=1.0, seed=8))
    assert a["ids"] == b["ids"]
    assert a["ids"] != c["ids"]


def test_banned_ids_never_sampled():
    r = make_rina()
    with torch.no_grad():
        r.model.embedding.weight[0] *= 50  # make unk attractive
    out = r.generate("x", GenerationConfig(max_new_tokens=40, temperature=2.0, top_p=1.0, seed=1))
    assert 0 not in out["ids"] and 1 not in out["ids"]


def test_top_p_keeps_argmax_and_truncates():
    s = torch.tensor([3.0, 2.0, 0.0, -1.0])
    p = next_token_probs(s, GenerationConfig(temperature=1.0, top_p=0.5), [])
    assert p[0] == 1.0 and p[1:].sum() == 0
    p = next_token_probs(s, GenerationConfig(temperature=1.0, top_p=0.9), [])
    assert p[0] > 0 and p[1] > 0 and p[3] == 0
    assert math.isclose(float(p.sum()), 1.0)


def test_top_k_and_repetition_penalty():
    s = torch.tensor([3.0, 2.9, 1.0, 0.5])
    p = next_token_probs(s, GenerationConfig(temperature=1.0, top_p=1.0, top_k=2), [])
    assert p[2] == 0 and p[3] == 0
    greedy = GenerationConfig(temperature=0, repetition_penalty=2.0)
    assert int(next_token_probs(s, greedy, [0]).argmax()) == 1  # 3.0/2 = 1.5 < 2.9


def test_invalid_configs_rejected():
    for bad in ({"temperature": -1}, {"top_p": 0}, {"repetition_penalty": 0.5}, {"max_new_tokens": 0}):
        with pytest.raises(ValueError):
            GenerationConfig(**bad)
    assert config_from_dict({"stop": ["\n"], "unknown": 1}).stop == ("\n",)


class CycleModel(torch.nn.Module):
    """Stub with the Foundation call signature: always predicts the next letter of 'abcdefgh' (cyclic)."""

    def forward(self, ids, state=None):
        nxt = (ids[0, -1] - 4 - 97 + 1) % 8 + 97 + 4
        logits = torch.full((1, ids.shape[1], CFG["vocab"]), -10.0)
        logits[0, -1, nxt] = 10.0
        return logits, state, None, None


def test_stop_sequence_truncates_and_utf8_streams_whole():
    r = Rina(CycleModel(), ByteTok(), {"checkpoint": "stub", "step": 0, "parameters": 0, "architecture": {}})
    full = r.generate("a", GenerationConfig(max_new_tokens=10, temperature=0))
    assert full["text"] == "bcdefghabc" and full["stop_reason"] == "length"
    out = r.generate("a", GenerationConfig(max_new_tokens=10, temperature=0, stop=("ef",)))
    assert out["stop_reason"] == "stop" and out["text"] == "bcd"
    deltas = [e["text"] for e in r.stream("a", GenerationConfig(max_new_tokens=10, temperature=0)) if "done" not in e]
    assert "".join(deltas) == full["text"]


def test_load_f3a_layout_and_hash_check(tmp_path):
    model = tiny(3)
    opt = torch.optim.AdamW(model.parameters())
    path = tmp_path / "checkpoint.pt"
    torch.save({"run_id": "r", "training": checkpoint_state(model, opt, 5)}, path)
    loaded, info = load_model(path)
    assert info["step"] == 5 and info["weights_sha256"] == weights_sha256(model)
    assert not any(p.requires_grad for p in loaded.parameters())
    with pytest.raises(ValueError, match="sha256"):
        load_model(path, expected_sha256="0" * 64)


def test_load_branched_layout(tmp_path):
    from rina.architecture.growth import branch_expert
    from rina.architecture.topology import branched_checkpoint_state

    model = tiny(4)
    base_cfg = model.cfg
    branch_expert(model, 1, torch.randn(64, CFG["width"]), share=0.5, seed=1)
    opt = torch.optim.AdamW(model.parameters())
    path = tmp_path / "checkpoint.pt"
    torch.save(branched_checkpoint_state(model, opt, 9, base_cfg), path)
    loaded, info = load_model(path, execution={})
    assert info["topology"] is not None and info["step"] == 9
    x = torch.randint(4, CFG["vocab"], (1, 17))
    with torch.no_grad():
        assert torch.equal(loaded(x)[0], model.eval()(x)[0])


def test_score_and_top():
    r = make_rina()
    s = r.score("hello world")
    assert s["tokens"] == 11 and len(s["per_token"]) == 10 and s["bits_per_byte"] > 0
    top = r.top_next("hi", k=5)
    assert len(top) == 5 and top[0]["p"] >= top[-1]["p"]


def test_server_localhost_only_and_streams():
    from rina.inference.server import make_server

    r = make_rina()
    with pytest.raises(PermissionError):
        make_server(r, 0, host="0.0.0.0")
    srv = make_server(r, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        port = srv.server_address[1]
        body = json.dumps({"prompt": "ab", "max_new_tokens": 5, "temperature": 0}).encode()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/generate", data=body) as resp:  # noqa: S310
            events = [json.loads(x) for x in resp.read().decode().splitlines()]
        assert len(events) == 6 and events[-1]["done"] and events[-1]["new_tokens"] == 5
        bad = json.dumps({"prompt": "ab", "temperature": -1}).encode()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/generate", data=bad)  # noqa: S310
    finally:
        srv.shutdown()
        srv.server_close()
