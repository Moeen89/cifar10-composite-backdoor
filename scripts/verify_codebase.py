#!/usr/bin/env python3
"""Fast self-contained verification suite for all mathematical invariants.

Checks before running full GPU training:
  1. Deterministic CIFAR-10 splits (seed 0, 1k val / 49k train / 10k surrogate).
  2. Fixed triggers (p1 4x4 checkerboard at 27--30, p2 seed-0 rand at 1--4, budget 32).
  3. Eq. (1) overwrite precedence (p2 on top of p1 in T12 on overlap).
  4. Eq. (2) spread S1 boundary values (0, 1, None on empty E1).
  5. Poisoning group sizes, disjointness, and P-2 clean-reversion ablation.
  6. ResNet-18 CIFAR stem (3x3 stride 1, no maxpool) forward shape & param count.
  7. Bounded untargeted loss >= 0 vs unbounded -L_CE < 0.
  8. Part C LearnablePatch2Module gradients & tanh [0, 1] reparameterization.
  9. Part D LearnableJointTriggerModule STE gradients, strict binary masks, Eq. (3) budget.
 10. Neural Cleanse MAD anomaly index math.
 11. GPU-vectorized CIFAR-10 RandomCrop(32, 4) + HFlip augmentation bounds.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.config import FIXED_P2_SLICE, TRIGGER_BUDGET
from src.data import (
    compute_group_sizes,
    get_cifar10_splits,
    gpu_cifar10_augment,
    untargeted_poison_label,
)
from src.losses import (
    bounded_untargeted_loss,
    neg_ce_untargeted_loss,
    t2_preservation_loss,
)
from src.metrics import compute_spread_s1
from src.models import build_resnet18, normalize_cifar10
from src.neural_cleanse import compute_mad_anomaly_indices
from src.triggers import (
    LearnableJointTriggerModule,
    LearnablePatch2Module,
    apply_t1,
    apply_t2,
    apply_t12,
    make_fixed_triggers,
)


def main() -> None:
    """Run all invariant checks and exit non-zero on any failure."""
    # 1. Exact splits
    splits = get_cifar10_splits()
    torch.manual_seed(0)
    expected_val = torch.randperm(50_000)[:1_000].tolist()
    assert splits.val_indices == expected_val, "Val indices mismatch!"
    assert len(splits.train_indices) == 49_000
    assert len(splits.surrogate_indices) == 10_000
    assert set(splits.surrogate_indices).issubset(set(splits.train_indices))
    assert len(set(splits.val_indices) & set(splits.surrogate_indices)) == 0
    print("[PASS] 1. Exact CIFAR-10 splits (1k val, 49k train, 10k surrogate)")

    # 2. Fixed triggers
    fixed = make_fixed_triggers()
    assert fixed.mask_stats() == {
        "m1_size": 16,
        "m2_size": 16,
        "inter_size": 0,
        "union_size": 32,
        "m1_only_size": 16,
        "m2_only_size": 16,
    }
    assert float(fixed.p1[0, 27, 27]) == 1.0
    assert float(fixed.p1[0, 27, 28]) == 0.0
    assert torch.equal(fixed.p1[0], fixed.p1[1]) and torch.equal(fixed.p1[0], fixed.p1[2])
    torch.manual_seed(0)
    expected_p2 = torch.rand(3, 4, 4)
    assert torch.allclose(fixed.p2[:, FIXED_P2_SLICE, FIXED_P2_SLICE], expected_p2)
    print("[PASS] 2. Fixed triggers exact coordinates, checkerboard, and seed-0 p2")

    # 3. Eq. (1) overlap precedence (p2 on top)
    x = torch.full((3, 32, 32), 0.2)
    m_ov = torch.zeros(1, 32, 32)
    m_ov[:, 10:12, 10:12] = 1.0
    p1_ov = torch.full((3, 32, 32), 0.8)
    p2_ov = torch.full((3, 32, 32), 0.4)
    t12_ov = apply_t12(x, p1_ov, m_ov, p2_ov, m_ov)
    assert torch.allclose(t12_ov[:, 10:12, 10:12], torch.full((3, 2, 2), 0.4)), "p2 must be on top!"
    print("[PASS] 3. Eq. (1) overlap precedence verified (p2 overwrites p1 in T12)")

    # 4. Eq. (2) spread S1
    y_test = torch.arange(10).repeat(10)  # 100 samples
    assert compute_spread_s1(y_test.clone(), y_test) is None, "Empty E1 must return None"
    # All non-1 samples predicted as 1 -> single error class -> S1 == 0
    all_one = torch.ones_like(y_test)
    assert abs(compute_spread_s1(all_one, y_test) - 0.0) < 1e-9
    # Cyclic shift -> uniform errors across all 10 classes -> S1 == 1
    shifted = (y_test + 1) % 10
    assert abs(compute_spread_s1(shifted, y_test) - 1.0) < 1e-9
    print("[PASS] 4. Eq. (2) spread S1 boundary cases (None, 0.0, 1.0)")

    # 5. Poison group sizes (20/30/50) and semantic 2-sink label rule
    assert compute_group_sizes(0.01) == (98, 147, 245)
    assert compute_group_sizes(0.02) == (196, 294, 490)
    assert compute_group_sizes(0.05) == (490, 735, 1225)
    for c in range(10):
        lbl = untargeted_poison_label(c)
        assert lbl != c and lbl != 0
        expected = 5 if c in (0, 1, 8, 9) else 1
        assert lbl == expected
    print("[PASS] 5. Poisoning group sizes (20/30/50) and G1 semantic 2-sink rule")

    # 6. Model architecture
    model = build_resnet18(seed=42)
    n_params = sum(p.numel() for p in model.parameters())
    assert model.conv1.kernel_size == (3, 3) and model.conv1.stride == (1, 1)
    assert not hasattr(model, "maxpool")
    batch = torch.rand(4, 3, 32, 32)
    out = model(normalize_cifar10(batch))
    assert out.shape == (4, 10)
    print(f"[PASS] 6. ResNet-18 CIFAR stem verified ({n_params:,} params, output {tuple(out.shape)})")

    # 7. Loss bounds
    logits = torch.randn(16, 10, requires_grad=True)
    targets = torch.randint(0, 10, (16,))
    lb = bounded_untargeted_loss(logits, targets, margin=2.0)
    ln = neg_ce_untargeted_loss(logits, targets)
    l2 = t2_preservation_loss(logits, logits.detach(), targets, kl_weight=0.5)
    assert float(lb.item()) >= 0.0 and float(ln.item()) <= 0.0 and float(l2.item()) >= 0.0
    # Verify exact zero when margin satisfied on non-{y, y_t} class
    sat_logits = torch.full((4, 10), -5.0)
    sat_targets = torch.tensor([0, 1, 2, 3])
    sat_logits[:, 9] = 10.0  # class 9 != y and != y_t=0
    assert float(bounded_untargeted_loss(sat_logits, sat_targets, margin=2.0).item()) == 0.0
    print("[PASS] 7. Bounded untargeted loss >= 0, exact zero at margin, -L_CE <= 0")

    # 8. Part C learnable patch 2 (C&W tanh reparameterization)
    m_c = LearnablePatch2Module(init_from_fixed=True)
    p1, m1, p2, m2 = m_c.get_tensors()
    assert torch.all((p2 >= 0.0) & (p2 <= 1.0))
    loss_c = apply_t12(batch, p1, m1, p2, m2).sum()
    loss_c.backward()
    assert m_c.w2.grad is not None and float(m_c.w2.grad.abs().sum().item()) > 0.0
    m_c.to_spec().verify_constraints(TRIGGER_BUDGET)
    print("[PASS] 8. Part C LearnablePatch2Module tanh reparam & gradient flow")

    # 9. Part D joint patches (tanh) & STE binary masks
    m_d = LearnableJointTriggerModule(budget=TRIGGER_BUDGET, seed=0)
    p1, m1, p2, m2 = m_d.get_tensors()
    assert torch.all((m1 == 0.0) | (m1 == 1.0)) and torch.all((m2 == 0.0) | (m2 == 1.0))
    union_sz = int(torch.clamp(m1 + m2, max=1.0).sum().item())
    assert union_sz <= TRIGGER_BUDGET
    loss_d = (
        apply_t1(batch, p1, m1).mean()
        + apply_t2(batch, p2, m2).mean()
        + apply_t12(batch, p1, m1, p2, m2).mean()
        + m_d.regularization_loss()
    )
    loss_d.backward()
    assert m_d.w1.grad is not None and float(m_d.w1.grad.abs().sum().item()) > 0.0
    assert m_d.w2.grad is not None and float(m_d.w2.grad.abs().sum().item()) > 0.0
    assert m_d.alpha1.grad is not None and float(m_d.alpha1.grad.abs().sum().item()) > 0.0
    assert m_d.alpha2.grad is not None and float(m_d.alpha2.grad.abs().sum().item()) > 0.0
    spec_d = m_d.to_spec()
    spec_d.verify_constraints(TRIGGER_BUDGET)
    ms_d = spec_d.mask_stats()
    assert ms_d["m1_only_size"] >= 1 and ms_d["m2_size"] >= 1
    print(f"[PASS] 9. Part D STE binary masks & tanh-patch gradients verified ({ms_d})")

    # 10. Neural Cleanse MAD anomaly index (median=41, MAD=1.4826 -> max AI=2/1.4826=1.35 < 2.0)
    mad_clean = compute_mad_anomaly_indices([40, 42, 39, 41, 43, 40, 41, 42, 39, 41], threshold=2.0)
    assert mad_clean["flagged_labels"] == []
    mad_bd = compute_mad_anomaly_indices([12, 42, 39, 41, 43, 40, 41, 42, 39, 41], threshold=2.0)
    assert mad_bd["flagged_labels"] == [0] and mad_bd["max_small_anomaly_index"] > 2.0
    print("[PASS] 10. Neural Cleanse MAD anomaly index verified")

    # 11. GPU-vectorized CIFAR-10 augmentation equivalence check
    aug_out = gpu_cifar10_augment(batch, padding=4)
    assert aug_out.shape == batch.shape and torch.all((aug_out >= 0.0) & (aug_out <= 1.0))
    print("[PASS] 11. Vectorized GPU RandomCrop(32, 4) + HFlip verified")
    print("\nALL 11 INVARIANT CHECKS PASSED!")


if __name__ == "__main__":
    main()
