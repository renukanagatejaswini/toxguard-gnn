"""
Objectives for ToxGuard-GNN.

Every loss here is *masked*: Tox21, SIDER and ToxCast have missing labels, and
a missing entry must contribute neither gradient nor metric. The mask comes
from `data.y_mask` built in data.py.

Two objectives:

  masked_bce            - used for every baseline and for the non-evidential
                          ablation; per-task pos_weight handles the 3-16%
                          active rate of the Tox21 endpoints.

  masked_evidential_loss - used for the proposed model. Bayes risk of the
                          Brier score under the Beta posterior, plus an
                          annealed KL term that drives the evidence of
                          misleading predictions towards the uniform prior.
                          This is the binary specialisation of the Dirichlet
                          formulation of Sensoy et al.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def masked_bce(
    logit: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Binary cross entropy over observed labels only.

    logit, target, mask : (B, T)
    pos_weight          : (T,) or None
    """
    if mask.sum() == 0:
        return logit.sum() * 0.0

    if pos_weight is not None:
        pw = pos_weight.to(logit.device).view(1, -1).expand_as(logit)
        w = torch.where(target > 0.5, pw, torch.ones_like(pw))
    else:
        w = torch.ones_like(logit)

    loss = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    loss = loss * w * mask.float()
    return loss.sum() / mask.float().sum().clamp(min=1.0)


def _kl_beta_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """KL( Beta(alpha) || Beta(1,1) ), elementwise over (B, T)."""
    a = alpha
    S = a.sum(dim=-1, keepdim=True)
    K = a.size(-1)
    term1 = torch.lgamma(S.squeeze(-1)) - torch.lgamma(torch.tensor(float(K),
                                                                    device=a.device))
    term2 = -torch.lgamma(a).sum(dim=-1)
    term3 = ((a - 1.0) * (torch.digamma(a) - torch.digamma(S))).sum(dim=-1)
    return term1 + term2 + term3


def masked_evidential_loss(
    alpha: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    anneal_coef: float = 1.0,
    pos_weight: Optional[torch.Tensor] = None,
    lambda_kl: float = 0.1,
) -> torch.Tensor:
    """Masked, class-weighted evidential loss for binary multi-task output.

    Parameters
    ----------
    alpha       : (B, T, 2) Beta parameters, alpha = evidence + 1
    target      : (B, T)    binary labels, 1 = active
    mask        : (B, T)    True where the label is observed
    anneal_coef : min(1, epoch / anneal_epochs); ramps the KL term in so the
                  model is allowed to be confident early and is only later
                  penalised for *misplaced* confidence
    pos_weight  : (T,) per-task weight applied to the active class
    lambda_kl   : weight of the KL regulariser at full anneal
    """
    if mask.sum() == 0:
        return alpha.sum() * 0.0

    B, T, _ = alpha.shape
    S = alpha.sum(dim=-1)                                   # (B, T)
    p = alpha / S.unsqueeze(-1)                             # (B, T, 2)

    y = torch.stack([1.0 - target, target], dim=-1)         # one-hot (B, T, 2)

    # Bayes risk of the Brier score under Beta: E[(y - p)^2] + Var[p]
    err = ((y - p) ** 2).sum(dim=-1)
    var = (p * (1.0 - p) / (S.unsqueeze(-1) + 1.0)).sum(dim=-1)
    data_term = err + var                                   # (B, T)

    # KL on the *misleading* evidence only: remove the evidence that supports
    # the true class before measuring divergence from the uniform prior.
    alpha_tilde = y + (1.0 - y) * alpha                     # (B, T, 2)
    kl_term = _kl_beta_uniform(alpha_tilde.reshape(B * T, 2)).reshape(B, T)

    per_item = data_term + lambda_kl * anneal_coef * kl_term

    if pos_weight is not None:
        pw = pos_weight.to(alpha.device).view(1, -1).expand(B, T)
        w = torch.where(target > 0.5, pw, torch.ones_like(pw))
        per_item = per_item * w

    per_item = per_item * mask.float()
    return per_item.sum() / mask.float().sum().clamp(min=1.0)


def compute_loss(
    out: dict,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
    anneal_coef: float = 1.0,
    lambda_kl: float = 0.1,
) -> torch.Tensor:
    """Dispatch on what the model returned: evidential alpha, or plain logits."""
    if out.get("alpha", None) is not None:
        return masked_evidential_loss(
            out["alpha"], target, mask,
            anneal_coef=anneal_coef, pos_weight=pos_weight, lambda_kl=lambda_kl,
        )
    return masked_bce(out["logit"], target, mask, pos_weight=pos_weight)


def cosine_lr(step: int, total_steps: int, base_lr: float,
              warmup_steps: int = 0, min_lr_ratio: float = 0.01) -> float:
    """Stateless cosine schedule with linear warmup.

    Stateless on purpose: it is a pure function of the global step, so a run
    that resumes from a checkpoint (or resumes with a *changed* epoch target)
    picks up the right learning rate without having to restore scheduler
    state, which torch's CosineAnnealingLR does not handle correctly across a
    changed T_max.
    """
    import math

    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
