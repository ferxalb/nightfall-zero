# ruff: noqa: E501
"""Checkpoint loading, streaming generation and scoring for RiNA Genesis (Foundation) checkpoints.

Two checkpoint layouts exist and both are supported:
  * F3-A pretraining (``{"run_id", "training": checkpoint_state(...), ...}``);
  * F4-01 adapted (``branched_checkpoint_state``: checkpoint_state + ``topology`` + ``topology_digest``), rebuilt on a
    base-architecture model by ``restore_branched_checkpoint`` (digest verified).

Generation is incremental: the prompt is prefilled once, then each new token is one forward of length 1 carrying the
recurrent state (architecture R6). Memory per sequence is the fixed state (128 KiB at F1 size), independent of length.
Sampling runs in float64 on the CPU with an explicit ``torch.Generator`` so a (prompt, config, seed) triple is reproducible.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from rina.architecture.config import FoundationConfig
from rina.architecture.foundation import Foundation

INFERENCE_EXECUTION = {"temporal_backend": "chunk", "expert_backend": "loop"}  # reference-grade backends on CPU


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def weights_sha256(model) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _training_state(blob: dict) -> dict:
    """The ``checkpoint_state`` dict inside either layout."""
    if "training" in blob:
        return blob["training"]
    if "model" in blob and "architecture" in blob:
        return blob
    raise ValueError("unrecognised checkpoint layout")


def load_model(checkpoint, device="cpu", expected_sha256: str | None = None, execution: dict | None = None):
    """Load a checkpoint for inference. Returns (model in eval mode, info dict). Verifies the file hash if given."""
    path = Path(checkpoint)
    actual = file_sha256(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"checkpoint sha256 mismatch: expected {expected_sha256}, got {actual}")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = _training_state(blob)
    # a grown/branched checkpoint records its grown architecture; it is rebuilt on its BASE architecture
    arch = state["topology"]["base_architecture"] if "topology" in state else state["architecture"]
    cfg = FoundationConfig(**{**arch, **(execution or INFERENCE_EXECUTION)})
    model = Foundation(cfg)
    topology = None
    if "topology" in state:
        from rina.architecture.topology import restore_branched_checkpoint, topology_summary

        model, _, _ = restore_branched_checkpoint(model, state)
        topology = topology_summary(state["topology"])
    else:
        model.load_state_dict(state["model"], strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    info = {
        "checkpoint": str(path),
        "sha256": actual,
        "step": int(state["step"]),
        "run_id": blob.get("run_id"),
        "architecture": state["architecture"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "topology": topology,
        "weights_sha256": weights_sha256(model),
    }
    return model, info


def find_binding(checkpoint) -> dict | None:
    """The snapshot/tokenizer binding recorded next to a checkpoint (manifest.json), if present."""
    checkpoint = Path(checkpoint)
    m = checkpoint.with_name("manifest.json")
    if not m.exists():
        return None
    raw = json.loads(m.read_text())
    return raw.get("binding") or raw.get("f3a_binding")


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 128
    temperature: float = 0.8  # 0 => greedy
    top_k: int = 0  # 0 => off
    top_p: float = 0.95  # 1 => off
    repetition_penalty: float = 1.0  # 1 => off (CTRL-style: divide positive / multiply negative logits of seen tokens)
    repetition_window: int = 256
    seed: int = 0
    stop: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if self.max_new_tokens < 1 or self.temperature < 0 or not 0 < self.top_p <= 1 or self.top_k < 0:
            raise ValueError("invalid generation config")
        if self.repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be >= 1")


def next_token_probs(scores: torch.Tensor, cfg: GenerationConfig, history: list[int]) -> torch.Tensor:
    """Sampling distribution (float64, CPU) from raw last-position scores. Greedy is a one-hot."""
    s = scores.detach().double().cpu().clone()
    if cfg.repetition_penalty > 1.0 and history:
        seen = torch.tensor(sorted(set(history[-cfg.repetition_window :])), dtype=torch.long)
        v = s[seen]
        s[seen] = torch.where(v > 0, v / cfg.repetition_penalty, v * cfg.repetition_penalty)
    if cfg.temperature == 0:
        out = torch.zeros_like(s)
        out[int(torch.argmax(s))] = 1.0  # first maximal index: deterministic tie-break
        return out
    s = s / cfg.temperature
    if cfg.top_k:
        kth = torch.topk(s, min(cfg.top_k, s.numel())).values[-1]
        s = torch.where(s < kth, torch.full_like(s, -math.inf), s)
    probs = torch.softmax(s, -1)
    if cfg.top_p < 1.0:
        order = torch.argsort(probs, descending=True, stable=True)
        sp = probs[order]
        keep = (torch.cumsum(sp, -1) - sp) < cfg.top_p  # the most probable token is always kept
        out = torch.zeros_like(probs)
        out[order[keep]] = sp[keep]
        probs = out
    return probs / probs.sum()


class Rina:
    """A loaded checkpoint + its tokenizer. Thread-unsafe; one instance per worker."""

    def __init__(self, model, tokenizer, info: dict, device="cpu"):
        self.model, self.tok, self.info, self.device = model, tokenizer, info, device
        self.banned = sorted({tokenizer.pad_id, tokenizer.sp.unk_id()})

    @classmethod
    def from_paths(cls, checkpoint, tokenizer_dir, snapshot_id: str, device="cpu", expected_sha256=None):
        from rina.data.learning.tokenizer import Tokenizer, digest

        model, info = load_model(checkpoint, device=device, expected_sha256=expected_sha256)
        tok = Tokenizer(tokenizer_dir, snapshot_id)
        binding = find_binding(checkpoint)
        tok_manifest = digest(Path(tokenizer_dir) / "manifest.json")
        if binding is not None:
            bound_snapshot = binding.get("snapshot", binding.get("snapshot_id"))
            tokenizer_manifest = json.loads((Path(tokenizer_dir) / "manifest.json").read_text())
            bound_tokenizer_manifest = binding.get("tokenizer_manifest_sha256")
            bound_tokenizer_model = binding.get("tokenizer_sha256")
            if bound_tokenizer_manifest is not None and bound_tokenizer_manifest != tok_manifest:
                raise ValueError("tokenizer/snapshot differ from those the checkpoint was trained with")
            if bound_tokenizer_model is not None and bound_tokenizer_model != tokenizer_manifest.get("model_sha256"):
                raise ValueError("tokenizer/snapshot differ from those the checkpoint was trained with")
            if bound_snapshot != snapshot_id:
                raise ValueError("tokenizer/snapshot differ from those the checkpoint was trained with")
        info = {
            **info,
            "tokenizer_manifest_sha256": tok_manifest,
            "snapshot": snapshot_id,
            "binding_checked": binding is not None,
        }
        return cls(model, tok, info, device)

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def _forward(self, ids: list[int], state):
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits, state, _, _ = self.model(x, state=state)
        return logits[0, -1].float(), state

    @torch.no_grad()
    def stream(self, prompt: str, cfg: GenerationConfig, prompt_ids: list[int] | None = None) -> Iterator[dict]:
        """Yield one event per generated token: {"id", "text" (new decoded text, may be ""), "logp"}; then a final
        {"done": True, ...} event with the full continuation and the stop reason."""
        ids = list(prompt_ids) if prompt_ids is not None else self.tok.encode(prompt)
        if not ids:
            raise ValueError("empty prompt: RiNA has no BOS token; give at least one character")
        gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        scores, state = self._forward(ids, None)
        out: list[int] = []
        emitted, reason, logp_sum = "", "length", 0.0
        for _ in range(cfg.max_new_tokens):
            for b in self.banned:
                scores[b] = -math.inf
            probs = next_token_probs(scores, cfg, ids + out)
            nxt = int(torch.multinomial(probs, 1, generator=gen)) if cfg.temperature > 0 else int(probs.argmax())
            logp = float(torch.log_softmax(scores.double(), -1)[nxt])  # under the untruncated T=1 model
            logp_sum += logp
            out.append(nxt)
            text = self.tok.decode(out)
            delta = "" if text.endswith("�") else text[len(emitted) :]  # wait for incomplete UTF-8 byte sequences
            emitted += delta
            yield {"id": nxt, "text": delta, "logp": logp}
            if any(s and s in emitted for s in cfg.stop):
                reason = "stop"
                break
            scores, state = self._forward([nxt], state)
        final = self.tok.decode(out)
        for s in cfg.stop:
            if s and s in final:
                final = final[: final.index(s)]
        yield {
            "done": True,
            "text": final,
            "ids": out,
            "prompt_tokens": len(ids),
            "new_tokens": len(out),
            "mean_logp": logp_sum / max(len(out), 1),
            "stop_reason": reason,
        }

    def generate(self, prompt: str, cfg: GenerationConfig | None = None) -> dict:
        last = None
        for ev in self.stream(prompt, cfg or GenerationConfig()):
            last = ev
        return last

    # ------------------------------------------------------------------ inspection
    @torch.no_grad()
    def score(self, text: str) -> dict:
        """Next-token NLL of ``text`` under the model (first token unsupervised: no BOS). Bits/byte uses the UTF-8 bytes of
        the supervised tokens' surface strings, as the validation metric does."""
        ids = self.tok.encode(text)
        if len(ids) < 2:
            raise ValueError("need at least two tokens to score")
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits, _, _, _ = self.model(x)
        nll = F.cross_entropy(logits[0, :-1].double(), x[0, 1:], reduction="none")
        nbytes = sum(self.tok.token_bytes(text)[1:])
        per_token = [
            {"piece": self.tok.sp.id_to_piece(int(t)), "nll": float(n)} for t, n in zip(ids[1:], nll, strict=True)
        ]
        return {
            "tokens": len(ids),
            "ce": float(nll.mean()),
            "bits_per_byte": float(nll.sum()) / (math.log(2) * max(nbytes, 1)),
            "per_token": per_token,
        }

    @torch.no_grad()
    def top_next(self, prompt: str, k: int = 10) -> list[dict]:
        scores, _ = self._forward(self.tok.encode(prompt), None)
        p = torch.softmax(scores.double(), -1)
        v, i = torch.topk(p, k)
        return [
            {"id": int(j), "piece": self.tok.sp.id_to_piece(int(j)), "p": float(q)} for q, j in zip(v, i, strict=True)
        ]

    @torch.no_grad()
    def routing(self, prompt: str) -> dict:
        """Per-loop expert load fractions for the prompt (inspection of the sparse expert bank)."""
        x = torch.tensor([self.tok.encode(prompt)], dtype=torch.long, device=self.device)
        _, _, _, load = self.model(x)
        return {"load_by_loop": [[round(float(v), 4) for v in row] for row in load]}

    def describe(self) -> dict:
        return {k: v for k, v in self.info.items() if k != "architecture"} | {"architecture": self.info["architecture"]}


def config_from_dict(raw: dict) -> GenerationConfig:
    known = {f for f in GenerationConfig.__dataclass_fields__}
    clean = {k: v for k, v in raw.items() if k in known}
    if "stop" in clean:
        clean["stop"] = tuple(clean["stop"])
    return GenerationConfig(**clean)


def config_to_dict(cfg: GenerationConfig) -> dict:
    d = asdict(cfg)
    d["stop"] = list(cfg.stop)
    return d
