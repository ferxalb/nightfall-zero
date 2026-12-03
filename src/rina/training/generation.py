"""Bounded diagnostic generation, not evidence of reasoning or specialization."""
import torch


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=64):
    if not prompt or not 0 <= max_new_tokens <= 256:
        raise ValueError("nonempty prompt and 0..256 output tokens required")
    ids = tokenizer.encode(prompt)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = ids[-model.cfg.train_seq_len:]
            x = torch.tensor([context], device=next(model.parameters()).device)
            logits, _, _, _ = model(x)
            scores = logits[0, -1].clone()
            scores[tokenizer.pad_id] = -torch.inf
            scores[tokenizer.sp.unk_id()] = -torch.inf
            ids.append(int(scores.argmax()))
        return tokenizer.decode(ids)
    finally:
        model.train(was_training)
