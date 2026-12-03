"""The course's own GRPO loss in PyTorch, written from the papers the way `trl` computes it
(GRPOTrainer, the original GRPO normalisation). The checkpoint compares yours to this.

Every array is per token: shape (answers, tokens), except advantages, one per answer.
"""

import torch


def grpo_loss(logp, old_logp, ref_logp, advantages, mask, beta, clip_eps=0.2):
    """GRPO (Shao et al., 2024, DeepSeekMath), as trl's GRPOTrainer computes it."""
    ratio = torch.exp(logp - old_logp)
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
    adv = advantages.unsqueeze(1)
    per_token = -torch.min(ratio * adv, clipped * adv)
    kl = torch.exp(ref_logp - logp) - (ref_logp - logp) - 1
    if beta != 0.0:
        per_token = per_token + beta * kl
    loss = ((per_token * mask).sum(dim=1) / mask.sum(dim=1)).mean()
    mean_kl = ((kl * mask).sum(dim=1) / mask.sum(dim=1)).mean()
    is_clipped = ((ratio < 1 - clip_eps) & (adv < 0)) | ((ratio > 1 + clip_eps) & (adv > 0))
    clip_fraction = (is_clipped.float() * mask).sum() / mask.sum()
    return loss, mean_kl.detach(), clip_fraction.detach()
