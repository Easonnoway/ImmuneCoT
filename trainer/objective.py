"""Base-adjusted fusion and conditional forward KL for ImmuneCoT."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def fuse_teacher(base, recognition, response, *, lambda_rec=0.5, lambda_res=0.7, floor=-20.0, mode="poe"):
    """Input tensors are log probabilities. Return unnormalized log scores."""
    if not 0 <= lambda_rec <= 1 or not 0 <= lambda_res <= 1:
        raise ValueError("Both mixing coefficients must be in [0, 1]")
    log_base = base.clamp_min(floor)
    anchor = log_base.exp()
    rec = lambda_rec * recognition.exp() + (1 - lambda_rec) * anchor
    res = lambda_res * response.exp() + (1 - lambda_res) * anchor
    if mode == "mean":
        return ((rec + res) / 2).clamp_min(1e-12).log()
    product = rec.clamp_min(1e-12).log() + res.clamp_min(1e-12).log()
    if mode == "poe":
        return product - log_base
    if mode == "poe_no_base":
        return product
    raise ValueError(f"Unknown fusion mode: {mode}")


def conditional_kl(student_logits, target_scores, valid, *, temperature=0.7, top_k=256, token_clip=1.0):
    """Compute KL(target || student) on the target's support, then clip each token."""
    if not 0 < top_k <= student_logits.size(-1) or temperature <= 0 or token_clip <= 0:
        raise ValueError("Invalid top_k, temperature or token_clip")
    if not valid.any():
        raise ValueError("No valid continuation tokens")
    scores, indices = target_scores.detach().topk(top_k, dim=-1)
    selected = student_logits.gather(-1, indices)
    student = F.log_softmax(selected[valid].float() / temperature, dim=-1)
    target = F.log_softmax(scores[valid].float(), dim=-1)
    kl = F.kl_div(student, target, reduction="none", log_target=True).sum(dim=-1)
    return kl.clamp(min=0, max=token_clip).mean()
