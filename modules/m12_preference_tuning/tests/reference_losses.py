"""The course's own DPO and ORPO losses in PyTorch, written from the papers the way `trl` computes
them (DPOTrainer with loss_type="sigmoid", ORPOTrainer). The checkpoint compares yours to these.

Every log-probability here is a whole reply's log-probability: the sum over its tokens.
"""

import torch
import torch.nn.functional as F


def dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta):
    """DPO (Rafailov et al., 2023), as trl's `dpo_loss` with loss_type="sigmoid"."""
    logits = (pol_chosen - pol_rejected) - (ref_chosen - ref_rejected)
    losses = -F.logsigmoid(beta * logits)
    chosen_rewards = beta * (pol_chosen - ref_chosen).detach()
    rejected_rewards = beta * (pol_rejected - ref_rejected).detach()
    return losses.mean(), chosen_rewards, rejected_rewards


def orpo_loss(logp_chosen, logp_rejected, len_chosen, len_rejected, lam):
    """ORPO (Hong et al., 2024), as trl's ORPOTrainer: log-probabilities averaged per token."""
    lc = logp_chosen / len_chosen
    lr = logp_rejected / len_rejected
    log_odds = (lc - lr) - (torch.log1p(-torch.exp(lc)) - torch.log1p(-torch.exp(lr)))
    return (-lc).mean() - lam * F.logsigmoid(log_odds).mean()
