"""Token-weighted sliding-window perplexity on a fixed stream of token IDs."""
import math
import torch

@torch.inference_mode()
def sliding_ppl(model, token_ids, context=1024, stride=512):
    if not (0 < stride < context):
        raise ValueError("Require 0 < stride < context to retain preceding context.")
    if len(token_ids) < 2:
        raise ValueError("Need at least two tokens.")
    device = next(model.parameters()).device
    nll_sum, n_scored, previous_end = 0.0, 0, 0
    for begin in range(0, len(token_ids), stride):
        end = min(begin + context, len(token_ids))
        newly_scored = end - previous_end
        ids = torch.tensor([token_ids[begin:end]], device=device)
        labels = ids.clone()
        labels[:, :-newly_scored] = -100
        # Causal LM shifts labels internally: count AFTER that shift.
        valid = int((labels[:, 1:] != -100).sum().item())
        if valid:
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss
            nll_sum += float(loss.float().item()) * valid
            n_scored += valid
        previous_end = end
        if end == len(token_ids):
            break
    if n_scored != len(token_ids) - 1:
        raise RuntimeError(f"Scored {n_scored}, expected {len(token_ids)-1}.")
    mean_nll = nll_sum / n_scored
    return {"nll": mean_nll, "ppl": math.exp(mean_nll),
            "n_scored_tokens": n_scored, "sum_nll": nll_sum}
