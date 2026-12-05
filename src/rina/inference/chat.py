"""Stateful multi-turn chat over RiNA's explicit recurrent state."""

from __future__ import annotations

import copy

from rina.inference.runtime import GenerationConfig, next_token_probs

USER_TAG = "<|user|>\n"
ASSISTANT_TAG = "<|assistant|>\n"
SYSTEM_TAG = "<|system|>\n"
TURN_END = "<|end_turn|>"
MAX_SESSION_TOKENS = 16_384


def _partial_turn_end_suffix(text: str) -> int:
    """Length of the longest suffix that is only a prefix of the end marker."""
    return max((n for n in range(2, len(TURN_END)) if text.endswith(TURN_END[:n])), default=0)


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
        assistant_start_state = copy.deepcopy(self.state)
        # Sampling is deliberately CPU/fp64, just like Rina.stream, for reproducibility.
        import torch

        rng = torch.Generator(device="cpu")
        rng.manual_seed(cfg.seed + self.turn_count)
        generated: list[int] = []
        logp_sum = 0.0
        stop_reason = "max_new_tokens"
        response = ""
        sampled_text = ""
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
            sampled_text = self.rina.tok.decode(generated)
            end = sampled_text.find(TURN_END)
            stop = min(
                ((sampled_text.index(s), s) for s in cfg.stop if s and s in sampled_text),
                default=None,
            )
            if end >= 0 and (stop is None or end <= stop[0]):
                response = sampled_text[:end]
                if response.endswith("\n"):
                    response = response[:-1]  # the newline before TURN_END is structural
                stop_reason = "end_turn"
                break
            if stop is not None:
                response = sampled_text[: stop[0]]
                stop_reason = "stop"
                break
            response = sampled_text

        # Replay only the response the user will see, then append the exact
        # training suffix. This drops hidden custom-stop text and closes turns
        # that reached the length limit, keeping recurrent state and history in
        # sync with the displayed conversation.
        response = response[: len(response) - _partial_turn_end_suffix(response)]
        assistant_ids = self.rina.tok.encode(response) + self.rina.tok.encode(f"\n{TURN_END}\n")
        self.state = assistant_start_state
        self._feed(assistant_ids)
        self.turn_count += 1
        return {
            "response": response,
            "new_tokens": len(generated),
            "mean_logp": logp_sum / max(1, len(generated)),
            "stop_reason": stop_reason,
            "turn_terminated": True,
            "termination_generated": stop_reason == "end_turn",
            "turn_count": self.turn_count,
        }
