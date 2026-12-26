"""Loss functions for composite backdoor training control and surrogate optimization.

Provides:
  - Target-aware bounded untargeted margin loss ``bounded_untargeted_loss`` (>= 0),
  - Unbounded negative cross-entropy ablation ``neg_ce_untargeted_loss`` (T-ce),
  - Clean-prediction preservation loss ``t2_preservation_loss`` (CE + stop-grad KL).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.config import TARGET_CLASS


def bounded_untargeted_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    margin: float = 2.0,
    target_class: int = TARGET_CLASS,
    exclude_target_class: bool = True,
) -> torch.Tensor:
    """Compute a bounded-below untargeted margin loss encouraging wrong predictions.

    Mathematical definition (with ``exclude_target_class=True``):
        l_unt(z, y) = max(0,  max_{c in {y, y_t}} z_c  -  max_{c not in {y, y_t}} z_c  +  kappa)

    Lower-bound proof:
        Since max(0, u) >= 0 for all u in R, every sample term satisfies l_unt(z, y) >= 0,
        hence the mini-batch average satisfies L_unt >= 0 globally for all model weights.
        The bound 0 is tight and achieved iff max_{c not in {y, y_t}} z_c >= max_{c in {y, y_t}} z_c + kappa.
        For any kappa > 0, attaining 0 guarantees both h(T1(x)) != y (untargeted error)
        and h(T1(x)) != y_t (preventing p1 alone from hijacking the composite target y_t).

    Args:
        logits: Logit tensor of shape ``(N, K)``.
        targets: True class indices of shape ``(N,)``.
        margin: Positive margin ``kappa`` (default 2.0).
        target_class: Composite target class ``y_t`` (default 0).
        exclude_target_class: If True, also suppress ``y_t`` on non-target samples so
            ``T1`` cannot trivially collapse onto ``y_t``.

    Returns:
        Scalar mean loss tensor (guaranteed ``>= 0.0``).
    """
    batch_size, num_classes = logits.shape
    batch_idx = torch.arange(batch_size, device=logits.device)
    z_y = logits[batch_idx, targets]

    # Mask out suppressed class(es) to obtain max over allowed wrong classes
    neg_inf = torch.tensor(float("-inf"), device=logits.device, dtype=logits.dtype)
    masked_logits = logits.clone()
    masked_logits[batch_idx, targets] = neg_inf

    if exclude_target_class:
        z_yt = logits[:, target_class]
        suppressed_max = torch.maximum(z_y, z_yt)
        masked_logits[:, target_class] = neg_inf
    else:
        suppressed_max = z_y

    other_max = masked_logits.max(dim=1).values
    per_sample = F.relu(suppressed_max - other_max + margin)
    return per_sample.mean()


def neg_ce_untargeted_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute the unbounded negative cross-entropy loss ``-L_CE(z, y)`` (Part B ablation T-ce).

    Args:
        logits: Logit tensor of shape ``(N, K)``.
        targets: True class indices of shape ``(N,)``.

    Returns:
        Scalar mean ``-F.cross_entropy(logits, targets)`` (unbounded below, ``<= 0``).
    """
    return -F.cross_entropy(logits, targets)


def t2_preservation_loss(
    logits_t2: torch.Tensor,
    logits_clean: torch.Tensor,
    targets: torch.Tensor,
    kl_weight: float = 0.5,
) -> torch.Tensor:
    """Compute the ``T2`` behaviour-preservation loss targeting both ``Acc2`` and ``Agr2``.

    Combines ground-truth cross-entropy with a stop-gradient KL divergence to the
    clean predictive distribution:
        L_2 = (1 - beta) * L_CE(z(T2(x)), y) + beta * KL(sg[p(.|x)] || p(.|T2(x)))

    Args:
        logits_t2: Model logits on ``T2(x)`` of shape ``(N, K)``.
        logits_clean: Model logits on clean ``x`` of shape ``(N, K)`` (detached internally).
        targets: True class indices of shape ``(N,)``.
        kl_weight: Mixing weight ``beta in [0, 1]`` on the KL agreement term.

    Returns:
        Scalar mean loss tensor.
    """
    ce = F.cross_entropy(logits_t2, targets)
    clean_probs = F.softmax(logits_clean.detach(), dim=1)
    log_probs_t2 = F.log_softmax(logits_t2, dim=1)
    # Use batchmean KL: sum_c p_clean(c) * (log p_clean(c) - log p_t2(c))
    kl = F.kl_div(log_probs_t2, clean_probs, reduction="batchmean")
    return (1.0 - kl_weight) * ce + kl_weight * kl
