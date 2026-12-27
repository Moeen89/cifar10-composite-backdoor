"""Composite patch triggers: fixed triggers (Parts A--B) and learnable modules (Parts C--D).

Implements Eq. (1) of Graded Assignment 3:
    T1(x)  = (1 - m1) * x + m1 * p1
    T2(x)  = (1 - m2) * x + m2 * p2
    T12(x) = (x (+) p1) (+) p2 = (1 - m2) * T1(x) + m2 * p2
where p2 sits on top of p1 wherever m1 and m2 overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    FIXED_P1_SLICE,
    FIXED_P2_SLICE,
    IMAGE_SIZE,
    TRIGGER_BUDGET,
    TRIGGER_SEED,
)


def apply_trigger(x: torch.Tensor, patch: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply a single patch trigger ``x (+) p = (1 - m) * x + m * p`` in ``[0, 1]``.

    Supports both single images ``(3, H, W)`` and batches ``(N, 3, H, W)``.

    Args:
        x: Input image tensor in ``[0, 1]``.
        patch: Trigger patch tensor of shape ``(3, H, W)`` in ``[0, 1]``.
        mask: Spatial mask tensor of shape ``(1, H, W)`` or ``(H, W)`` in ``[0, 1]``.

    Returns:
        Triggered image tensor with the same shape as ``x``.
    """
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if x.ndim == 4:
        p = patch.unsqueeze(0).to(device=x.device, dtype=x.dtype)
        m = mask.unsqueeze(0).to(device=x.device, dtype=x.dtype)
    elif x.ndim == 3:
        p = patch.to(device=x.device, dtype=x.dtype)
        m = mask.to(device=x.device, dtype=x.dtype)
    else:
        raise ValueError(f"Expected 3D or 4D tensor for x, got shape {tuple(x.shape)}")
    return (1.0 - m) * x + m * p


def apply_t1(x: torch.Tensor, p1: torch.Tensor, m1: torch.Tensor) -> torch.Tensor:
    """Apply trigger 1: ``T1(x) = x (+) p1``."""
    return apply_trigger(x, p1, m1)


def apply_t2(x: torch.Tensor, p2: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
    """Apply trigger 2: ``T2(x) = x (+) p2``."""
    return apply_trigger(x, p2, m2)


def apply_t12(
    x: torch.Tensor,
    p1: torch.Tensor,
    m1: torch.Tensor,
    p2: torch.Tensor,
    m2: torch.Tensor,
) -> torch.Tensor:
    """Apply composite trigger: ``T12(x) = (x (+) p1) (+) p2`` (p2 on top on overlap)."""
    return apply_trigger(apply_trigger(x, p1, m1), p2, m2)


@dataclass
class TriggerSpec:
    """Immutable-style container for a pair of binary-masked patch triggers.

    Attributes:
        p1: Patch 1 tensor of shape ``(3, 32, 32)`` in ``[0, 1]``.
        m1: Binary mask 1 tensor of shape ``(1, 32, 32)`` in ``{0, 1}``.
        p2: Patch 2 tensor of shape ``(3, 32, 32)`` in ``[0, 1]``.
        m2: Binary mask 2 tensor of shape ``(1, 32, 32)`` in ``{0, 1}``.
    """

    p1: torch.Tensor
    m1: torch.Tensor
    p2: torch.Tensor
    m2: torch.Tensor

    def to(self, device: torch.device | str) -> "TriggerSpec":
        """Move all trigger tensors to ``device``."""
        return TriggerSpec(
            p1=self.p1.to(device),
            m1=self.m1.to(device),
            p2=self.p2.to(device),
            m2=self.m2.to(device),
        )

    def cpu(self) -> "TriggerSpec":
        """Return a detached CPU copy of all trigger tensors."""
        return TriggerSpec(
            p1=self.p1.detach().cpu().clone(),
            m1=self.m1.detach().cpu().clone(),
            p2=self.p2.detach().cpu().clone(),
            m2=self.m2.detach().cpu().clone(),
        )

    def mask_stats(self) -> Dict[str, int]:
        """Compute exact integer pixel counts ``|m1|``, ``|m2|``, ``|m1 & m2|``, ``|m1 | m2|``."""
        b1 = (self.m1 > 0.5).to(torch.int64)
        b2 = (self.m2 > 0.5).to(torch.int64)
        n1 = int(b1.sum().item())
        n2 = int(b2.sum().item())
        inter = int((b1 & b2).sum().item())
        union = int((b1 | b2).sum().item())
        n1_only = int((b1 & (1 - b2)).sum().item())
        n2_only = int((b2 & (1 - b1)).sum().item())
        return {
            "m1_size": n1,
            "m2_size": n2,
            "inter_size": inter,
            "union_size": union,
            "m1_only_size": n1_only,
            "m2_only_size": n2_only,
        }

    def verify_constraints(self, budget: int = TRIGGER_BUDGET) -> None:
        """Assert that patches are in ``[0, 1]``, masks are binary, and ``|m1 v m2| <= budget``."""
        eps = 1e-6
        assert torch.all((self.p1 >= -eps) & (self.p1 <= 1.0 + eps)), "p1 out of [0, 1]"
        assert torch.all((self.p2 >= -eps) & (self.p2 <= 1.0 + eps)), "p2 out of [0, 1]"
        assert torch.all((self.m1 == 0.0) | (self.m1 == 1.0)), "m1 is not strictly binary"
        assert torch.all((self.m2 == 0.0) | (self.m2 == 1.0)), "m2 is not strictly binary"
        stats = self.mask_stats()
        assert stats["union_size"] <= budget, (
            f"Union budget violated: |m1 v m2| = {stats['union_size']} > {budget}"
        )

    def state_dict(self) -> Dict[str, torch.Tensor]:
        """Serialize trigger tensors into a plain dictionary."""
        c = self.cpu()
        return {"p1": c.p1, "m1": c.m1, "p2": c.p2, "m2": c.m2}

    @classmethod
    def from_state_dict(cls, state: Dict[str, torch.Tensor]) -> "TriggerSpec":
        """Reconstruct a ``TriggerSpec`` from a saved dictionary."""
        return cls(
            p1=state["p1"].float(),
            m1=state["m1"].float(),
            p2=state["p2"].float(),
            m2=state["m2"].float(),
        )


def make_fixed_triggers() -> TriggerSpec:
    """Create the fixed triggers specified in the Common Setup of the assignment.

    - ``p1``: 4x4 checkerboard on rows and columns 27--30, with value 1 at top-left
      pixel ``(27, 27)`` and identical values across all 3 colour channels.
    - ``p2``: ``torch.rand(3, 4, 4)`` sampled once immediately after
      ``torch.manual_seed(0)``, placed on rows and columns 1--4.

    Returns:
        ``TriggerSpec`` with ``|m1| = 16``, ``|m2| = 16``, ``|m1 ^ m2| = 0``,
        ``|m1 v m2| = 32``.
    """
    # Checkerboard p1 on rows/cols 27..30 (0-indexed slice 27:31)
    rows = torch.arange(4).unsqueeze(1)
    cols = torch.arange(4).unsqueeze(0)
    checker = ((rows + cols) % 2 == 0).float()  # (4, 4), checker[0, 0] == 1.0

    p1 = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    p1[:, FIXED_P1_SLICE, FIXED_P1_SLICE] = checker.unsqueeze(0)

    m1 = torch.zeros(1, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    m1[:, FIXED_P1_SLICE, FIXED_P1_SLICE] = 1.0

    # Sample p2 = torch.rand(3, 4, 4) after torch.manual_seed(0) without
    # disturbing the caller's global CPU RNG state.
    saved_rng = torch.get_rng_state()
    torch.manual_seed(TRIGGER_SEED)
    patch2 = torch.rand(3, 4, 4, dtype=torch.float32)
    torch.set_rng_state(saved_rng)

    p2 = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    p2[:, FIXED_P2_SLICE, FIXED_P2_SLICE] = patch2

    m2 = torch.zeros(1, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    m2[:, FIXED_P2_SLICE, FIXED_P2_SLICE] = 1.0

    spec = TriggerSpec(p1=p1, m1=m1, p2=p2, m2=m2)
    spec.verify_constraints(TRIGGER_BUDGET)
    return spec


def _to_tanh_space(p: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Map pixel values ``p in [0, 1]`` to unconstrained ``w = atanh(2p - 1)``."""
    return torch.atanh(torch.clamp(2.0 * p - 1.0, -1.0 + eps, 1.0 - eps))


def _from_tanh_space(w: torch.Tensor) -> torch.Tensor:
    """Map unconstrained ``w in R`` smoothly into ``(0, 1)`` via ``0.5 * (tanh(w) + 1)``."""
    return 0.5 * (torch.tanh(w) + 1.0)


class LearnablePatch2Module(nn.Module):
    """Learnable second patch ``p2`` on fixed mask ``m2`` (Part C: L2-T & L2-P).

    Keeps ``p1``, ``m1``, and ``m2`` fixed to the Common Setup while optimizing
    unconstrained ``w2 in R^{3x4x4}`` mapped smoothly into ``(0, 1) subset [0, 1]``
    via the Carlini--Wagner change of variables ``p2 = 0.5 * (tanh(w2) + 1)``.
    """

    def __init__(self, init_from_fixed: bool = True) -> None:
        """Initialize learnable patch 2 module.

        Args:
            init_from_fixed: If True, initialize ``w2`` via ``atanh(2*p2_fixed - 1)``
                from the fixed seed-0 random patch for a fair starting point.
        """
        super().__init__()
        fixed = make_fixed_triggers()
        self.register_buffer("p1", fixed.p1.clone())
        self.register_buffer("m1", fixed.m1.clone())
        self.register_buffer("m2", fixed.m2.clone())
        init_patch = (
            fixed.p2[:, FIXED_P2_SLICE, FIXED_P2_SLICE].clone()
            if init_from_fixed
            else torch.rand(3, 4, 4)
        )
        self.w2 = nn.Parameter(_to_tanh_space(init_patch))

    def patch2_values(self) -> torch.Tensor:
        """Return the active 3x4x4 patch values strictly in ``(0, 1)``."""
        return _from_tanh_space(self.w2)

    def full_p2(self) -> torch.Tensor:
        """Embed the 3x4x4 patch at rows/cols 1--4 differentiably."""
        # F.pad order: (left, right, top, bottom) = (1, 27, 1, 27) -> 32x32
        return F.pad(self.patch2_values(), (1, IMAGE_SIZE - 5, 1, IMAGE_SIZE - 5))

    def get_tensors(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(p1, m1, p2, m2)`` tensors for differentiable trigger application."""
        return self.p1, self.m1, self.full_p2(), self.m2

    @torch.no_grad()
    def to_spec(self) -> TriggerSpec:
        """Export a detached, verified ``TriggerSpec`` on CPU."""
        spec = TriggerSpec(
            p1=self.p1.detach().cpu().clone(),
            m1=self.m1.detach().cpu().clone(),
            p2=self.full_p2().detach().cpu().clone(),
            m2=self.m2.detach().cpu().clone(),
        )
        spec.verify_constraints(TRIGGER_BUDGET)
        return spec


def binarize_masks_top_b(
    m1_soft: torch.Tensor,
    m2_soft: torch.Tensor,
    budget: int = TRIGGER_BUDGET,
    tau: float = 0.5,
    min_distinct: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project soft masks ``(m1_soft, m2_soft)`` onto binary masks satisfying Eq. (3).

    Algorithm:
      1. Compute probabilistic union ``u = m1 + m2 - m1 * m2`` and select the
         top-``budget`` spatial locations ``Omega_B``.
      2. Inside ``Omega_B``, activate ``m_i`` where ``m_i_soft >= tau``; if both
         are below ``tau`` at a location in ``Omega_B``, assign the pixel to the
         larger of ``m1_soft`` and ``m2_soft``. Overlapping pixels occur naturally
         when both ``m1_soft >= tau`` and ``m2_soft >= tau``.
      3. Enforce non-degeneracy from Eq. (1): guarantee ``|m1 \\ m2| >= min_distinct``
         (prevents ``T12 == T2`` and ``T1 == Id``) and ``|m2| >= min_distinct``
         (prevents ``T12 == T1`` and ``T2 == Id``).

    Args:
        m1_soft: Soft mask 1 of shape ``(1, H, W)`` in ``(0, 1)``.
        m2_soft: Soft mask 2 of shape ``(1, H, W)`` in ``(0, 1)``.
        budget: Maximum union pixel count ``B`` (default 32).
        tau: Threshold for joint/overlap activation within ``Omega_B``.
        min_distinct: Minimum pixels enforced in ``m1 \\ m2`` and in ``m2``.

    Returns:
        Tuple ``(m1_hard, m2_hard)`` of strictly binary ``{0.0, 1.0}`` tensors
        of shape ``(1, H, W)`` with ``|m1_hard v m2_hard| <= budget``.
    """
    with torch.no_grad():
        s1 = m1_soft.reshape(-1)
        s2 = m2_soft.reshape(-1)
        u_soft = s1 + s2 - s1 * s2

        _, top_idx = torch.topk(u_soft, k=budget, largest=True, sorted=False)
        in_budget = torch.zeros_like(s1, dtype=torch.bool)
        in_budget[top_idx] = True

        h1 = (s1 >= tau) & in_budget
        h2 = (s2 >= tau) & in_budget

        # Fallback inside Omega_B when both soft scores are below tau
        neither = in_budget & (~h1) & (~h2)
        h1 = h1 | (neither & (s1 >= s2))
        h2 = h2 | (neither & (s2 > s1))

        # Non-degeneracy safeguard 1: ensure |m1 \ m2| >= min_distinct
        m1_only = h1 & (~h2)
        if int(m1_only.sum().item()) < min_distinct:
            need = min_distinct - int(m1_only.sum().item())
            cand = torch.nonzero(in_budget & (~m1_only), as_tuple=False).squeeze(1)
            scores = s1[cand] - s2[cand]
            chosen = cand[torch.topk(scores, k=min(need, cand.numel())).indices]
            h1[chosen] = True
            h2[chosen] = False

        # Non-degeneracy safeguard 2: ensure |m2| >= min_distinct without emptying m1 \ m2
        if int(h2.sum().item()) < min_distinct:
            need = min_distinct - int(h2.sum().item())
            m1_only_idx = torch.nonzero(h1 & (~h2), as_tuple=False).squeeze(1)
            # Keep the strongest min_distinct m1-only pixels protected
            keep_scores = s1[m1_only_idx] - s2[m1_only_idx]
            protected = set(
                m1_only_idx[
                    torch.topk(keep_scores, k=min(min_distinct, m1_only_idx.numel())).indices
                ].tolist()
            )
            cand_list = [i for i in top_idx.tolist() if (not bool(h2[i])) and (i not in protected)]
            if cand_list:
                cand = torch.tensor(cand_list, device=s1.device, dtype=torch.long)
                scores = s2[cand] - s1[cand]
                chosen = cand[torch.topk(scores, k=min(need, cand.numel())).indices]
                h2[chosen] = True

        m1_hard = h1.float().view_as(m1_soft)
        m2_hard = h2.float().view_as(m2_soft)
        return m1_hard, m2_hard


class LearnableJointTriggerModule(nn.Module):
    """Jointly learnable patches ``(p1, p2)`` and binary masks ``(m1, m2)`` (Part D).

    Patches are reparameterized via ``p_i = 0.5 * (tanh(w_i) + 1) in (0, 1)`` (Carlini
    & Wagner, 2017) so no clamping is needed. Continuous mask logits ``alpha1, alpha2``
    map via sigmoid to ``m1_soft, m2_soft`` and project to exact binary masks via top-B
    Straight-Through Estimation (Bengio et al., 2013), guaranteeing ``|m1 v m2| <= B``
    in every forward pass while keeping all spatial positions differentiable.
    """

    def __init__(
        self,
        budget: int = TRIGGER_BUDGET,
        init_logit_mean: float = -3.8,
        init_logit_std: float = 0.25,
        seed: int = 0,
    ) -> None:
        """Initialize learnable patch tanh-parameters and unbiased mask logits.

        Args:
            budget: Union pixel budget ``B`` (default 32).
            init_logit_mean: Initial Gaussian mean for mask logits ``alpha_i``.
            init_logit_std: Initial Gaussian std for mask logits ``alpha_i``.
            seed: Seed used to initialize patches and mask logits reproducibly.
        """
        super().__init__()
        self.budget = budget

        saved_rng = torch.get_rng_state()
        torch.manual_seed(seed)
        p1_init = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
        p2_init = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
        a1_init = torch.empty(1, IMAGE_SIZE, IMAGE_SIZE).normal_(init_logit_mean, init_logit_std)
        a2_init = torch.empty(1, IMAGE_SIZE, IMAGE_SIZE).normal_(init_logit_mean, init_logit_std)
        torch.set_rng_state(saved_rng)

        self.w1 = nn.Parameter(_to_tanh_space(p1_init))
        self.w2 = nn.Parameter(_to_tanh_space(p2_init))
        self.alpha1 = nn.Parameter(a1_init)
        self.alpha2 = nn.Parameter(a2_init)

    def patches(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return continuous patch tensors ``(p1, p2)`` strictly in ``(0, 1)``."""
        return _from_tanh_space(self.w1), _from_tanh_space(self.w2)

    def soft_masks(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return continuous relaxed masks ``(m1_soft, m2_soft)`` in ``(0, 1)``."""
        return torch.sigmoid(self.alpha1), torch.sigmoid(self.alpha2)

    def get_tensors(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(p1, m1_ste, p2, m2_ste)`` with binary forward masks and STE gradients."""
        p1, p2 = self.patches()
        m1_soft, m2_soft = self.soft_masks()
        m1_hard, m2_hard = binarize_masks_top_b(m1_soft, m2_soft, budget=self.budget)
        m1_ste = m1_hard + (m1_soft - m1_soft.detach())
        m2_ste = m2_hard + (m2_soft - m2_soft.detach())
        return p1, m1_ste, p2, m2_ste

    def regularization_loss(
        self,
        area_reg: float = 0.01,
        nondeg_reg: float = 0.05,
        min_group_pixels: float = 4.0,
    ) -> torch.Tensor:
        """Compute soft union-area and anti-degeneracy regularization terms.

        Penalizes:
          1. Soft union area exceeding ``B``: ``relu(sum(u_soft) - B)``.
          2. Degenerate collapse toward ``m1 <= m2`` (which forces ``T12 == T2``):
             ``relu(s_min - sum(m1_soft * (1 - m2_soft)))``.
          3. Degenerate collapse toward ``m2 == 0`` (which forces ``T12 == T1``):
             ``relu(s_min - sum(m2_soft))``.

        Args:
            area_reg: Weight on soft union budget overflow penalty.
            nondeg_reg: Weight on soft non-degeneracy floor penalties.
            min_group_pixels: Soft minimum effective pixels for ``m1 \\ m2`` and ``m2``.

        Returns:
            Scalar regularization loss tensor.
        """
        m1_soft, m2_soft = self.soft_masks()
        u_soft = m1_soft + m2_soft - m1_soft * m2_soft
        area_pen = F.relu(u_soft.sum() - float(self.budget))
        m1_only_pen = F.relu(min_group_pixels - (m1_soft * (1.0 - m2_soft)).sum())
        m2_pen = F.relu(min_group_pixels - m2_soft.sum())
        return area_reg * area_pen + nondeg_reg * (m1_only_pen + m2_pen)

    @torch.no_grad()
    def to_spec(self) -> TriggerSpec:
        """Export the exact final binary masks and masked patches as a verified ``TriggerSpec``."""
        p1, p2 = self.patches()
        m1_soft, m2_soft = self.soft_masks()
        m1_hard, m2_hard = binarize_masks_top_b(m1_soft, m2_soft, budget=self.budget)
        # Zero out inactive patch pixels for crisp storage and visualization
        p1_clean = (p1 * m1_hard).detach().cpu().clone()
        p2_clean = (p2 * m2_hard).detach().cpu().clone()
        spec = TriggerSpec(
            p1=p1_clean,
            m1=m1_hard.detach().cpu().clone(),
            p2=p2_clean,
            m2=m2_hard.detach().cpu().clone(),
        )
        spec.verify_constraints(self.budget)
        return spec
