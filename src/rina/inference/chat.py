"""Stateful multi-turn chat over RiNA's explicit recurrent state."""

from __future__ import annotations

from rina.inference.runtime import GenerationConfig, next_token_probs

USER_TAG = "<|user|>\n"
ASSISTANT_TAG = "<|assistant|>\n"
SYSTEM_TAG = "<|system|>\n"
TURN_END = "<|end_turn|>"
MAX_SESSION_TOKENS = 16_384


class ConversationSession:
    """One conversation, with explicit reset and state carried across user turns."""

    def __init__(self, rina, system_prompt: str | None = None):
        self.rina = rina
        self.system_prompt = system_prompt
        self.state = None
        self.history_ids: list[int] = []
        self.turn_count = 0
        if system_prompt:
            self._feed(self._message_ids(SYSTEM_TAG, system_prompt))

    def reset(self) -> None:
        self.state = None
        self.history_ids.clear()
        self.turn_count = 0
        if self.system_prompt:
            self._feed(self._message_ids(SYSTEM_TAG, self.system_prompt))

    def _message_ids(self, role_tag: str, text: str) -> list[int]:
        # Match the segment-wise tokenization used by the conversation training adapter.
        return self.rina.tok.encode(role_tag) + self.rina.tok.encode(text) + self.rina.tok.encode(f"\n{TURN_END}\n")

    def _feed(self, ids: list[int]):
        if ids:
            self.history_ids.extend(ids)
            scores, self.state = self.rina._forward(ids, self.state)
            return scores
        return None

    def respond(self, message: str, cfg: GenerationConfig | None = None) -> dict:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("a nonempty user message is required")
        cfg = cfg or GenerationConfig()
        prefix = self._message_ids(USER_TAG, message) + self.rina.tok.encode(ASSISTANT_TAG)
        if len(self.history_ids) + len(prefix) + cfg.max_new_tokens > MAX_SESSION_TOKENS:
            raise ValueError("conversation would exceed the 16,384-token session limit; reset to continue")
        scores = self._feed(prefix)
        if scores is None:
            raise RuntimeError("empty chat prefix")
        # Sampling is deliberately CPU/fp64, just like Rina.stream, for reproducibility.
        import torch

        rng = torch.Generator(device="cpu")
        rng.manual_seed(cfg.seed + self.turn_count)
        generated: list[int] = []
        logp_sum = 0.0
        stop_reason = "max_new_tokens"
        response = ""
        for _ in range(cfg.max_new_tokens):
            masked = scores.clone()
            if self.rina.banned:
                masked[self.rina.banned] = -torch.inf
            probs = next_token_probs(masked, cfg, self.history_ids + generated)
            token_id = (
                int(torch.argmax(probs)) if cfg.temperature == 0 else int(torch.multinomial(probs, 1, generator=rng))
            )
            logp_sum += float(torch.log(probs[token_id].clamp_min(torch.finfo(probs.dtype).tiny)))
            generated.append(token_id)
            # Include every generated token in recurrent state, including the explicit turn end.
            scores, self.state = self.rina._forward([token_id], self.state)
            text = self.rina.tok.decode(generated)
            end = text.find(TURN_END)
            stop = next((s for s in cfg.stop if s and s in text), None)
            if end >= 0:
                response = text[:end]
                stop_reason = "end_turn"
                break
            if stop is not None:
                response = text[: text.index(stop)]
                stop_reason = "stop"
                break
            response = text
        self.history_ids.extend(generated)
        self.turn_count += 1
        return {
            "response": response,
            "new_tokens": len(generated),
            "mean_logp": logp_sum / max(1, len(generated)),
            "stop_reason": stop_reason,
            "turn_count": self.turn_count,
        }
