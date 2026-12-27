"""Neural Cleanse (Wang et al., 2019; BackdoorBench protocol, Wu et al., 2022).

Runs reverse-engineering trigger optimization on the clean 1,000-image validation
set for every target label ``c in {0, ..., 9}`` with identical hyperparameters across
``Clean``, ``T-bnd``, and ``L12-T``, computes the MAD-based anomaly index with
threshold 2.0, and compares the recovered trigger for ``y_t`` against ``T12`` in
location, size, and test-set attack effect.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    NUM_CLASSES,
    TARGET_CLASS,
    NeuralCleanseConfig,
)
from src.data import GPUImageBatcher, get_base_cifar10, get_cifar10_splits
from src.models import build_resnet18, normalize_cifar10, seed_everything
from src.triggers import TriggerSpec


def _reverse_engineer_single_label(
    model: nn.Module,
    val_loader: DataLoader,
    target_label: int,
    device: torch.device,
    cfg: NeuralCleanseConfig,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """Reverse-engineer the smallest L1 trigger ``(M_c, Delta_c)`` for label ``target_label``.

    Follows Wang et al. (2019) / BackdoorBench (Wu et al., 2022):
      - Spatial mask ``M = (tanh(u_M) + 1) / 2 in (0, 1)^{1x32x32}``
      - Color pattern ``Delta = (tanh(u_D) + 1) / 2 in (0, 1)^{3x32x32}``
      - Applied in ``[0, 1]`` pixel space before CIFAR-10 normalization:
        ``x_tilde = (1 - M) * x + M * Delta``
      - Adaptive cost multiplier schedule targeting validation ASR >= 0.99.

    Args:
        model: Frozen classifier in ``eval()`` mode.
        val_loader: DataLoader over the 1,000 clean validation images in ``[0, 1]``.
        target_label: Candidate backdoor target class ``c in 0..9``.
        device: Torch device.
        cfg: ``NeuralCleanseConfig`` hyperparameters.

    Returns:
        Tuple ``(best_mask, best_pattern, best_l1_norm, best_val_asr)`` where
        ``best_mask`` has shape ``(1, 32, 32)`` and ``best_pattern`` ``(3, 32, 32)``.
    """
    seed_everything(cfg.seed + target_label)

    # Initialize near neutral sigmoid/tanh (M ~ 0.5, Delta ~ 0.5)
    mask_tanh = nn.Parameter(torch.zeros(1, IMAGE_SIZE, IMAGE_SIZE, device=device))
    pattern_tanh = nn.Parameter(torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE, device=device))

    optimizer = torch.optim.Adam([mask_tanh, pattern_tanh], lr=cfg.lr, betas=cfg.betas)
    use_amp = device.type == "cuda"
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_amp)
        if (hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"))
        else torch.cuda.amp.GradScaler(enabled=use_amp)
    )

    cost = 0.0
    cost_up_counter = 0
    cost_down_counter = 0
    cost_set_counter = 0

    best_l1 = float("inf")
    best_asr = 0.0
    best_mask: Optional[torch.Tensor] = None
    best_pattern: Optional[torch.Tensor] = None

    fallback_mask: Optional[torch.Tensor] = None
    fallback_pattern: Optional[torch.Tensor] = None
    fallback_asr = -1.0
    fallback_l1 = float("inf")

    no_improve_epochs = 0

    for _epoch in range(1, cfg.epochs + 1):
        hits = 0
        total = 0
        for x, _y in val_loader:
            x = x.to(device, non_blocking=True)
            bsz = int(x.size(0))
            y_target = torch.full((bsz,), target_label, device=device, dtype=torch.long)

            mask = 0.5 * (torch.tanh(mask_tanh) + 1.0)
            pattern = 0.5 * (torch.tanh(pattern_tanh) + 1.0)

            x_adv = (1.0 - mask.unsqueeze(0)) * x + mask.unsqueeze(0) * pattern.unsqueeze(0)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(normalize_cifar10(x_adv))
            logits_f = logits.float()

            loss_ce = F.cross_entropy(logits_f, y_target)
            loss_reg = mask.abs().sum()
            loss = loss_ce + cost * loss_reg

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            hits += int((logits_f.argmax(dim=1) == y_target).sum().item())
            total += bsz

        val_asr = float(hits) / float(max(total, 1))
        with torch.no_grad():
            cur_mask = 0.5 * (torch.tanh(mask_tanh) + 1.0)
            cur_pattern = 0.5 * (torch.tanh(pattern_tanh) + 1.0)
            cur_l1 = float(cur_mask.abs().sum().item())

        # Track best valid mask satisfying ASR >= atk_succ_threshold
        improved = False
        if val_asr >= cfg.atk_succ_threshold and cur_l1 < best_l1:
            best_l1 = cur_l1
            best_asr = val_asr
            best_mask = cur_mask.detach().cpu().clone()
            best_pattern = cur_pattern.detach().cpu().clone()
            improved = True

        # Fallback tracker in case 0.99 is never reached
        if (val_asr > fallback_asr + 1e-4) or (
            abs(val_asr - fallback_asr) <= 1e-4 and cur_l1 < fallback_l1
        ):
            fallback_asr = val_asr
            fallback_l1 = cur_l1
            fallback_mask = cur_mask.detach().cpu().clone()
            fallback_pattern = cur_pattern.detach().cpu().clone()

        if improved:
            no_improve_epochs = 0
        elif best_mask is not None and cost > 0.0:
            no_improve_epochs += 1

        # BackdoorBench / Wang et al. adaptive cost scheduling
        if cost == 0.0 and val_asr >= cfg.atk_succ_threshold:
            cost_set_counter += 1
            if cost_set_counter >= cfg.patience:
                cost = cfg.init_cost
                cost_up_counter = 0
                cost_down_counter = 0
        else:
            cost_set_counter = 0

        if val_asr >= cfg.atk_succ_threshold:
            cost_up_counter += 1
            cost_down_counter = 0
        else:
            cost_up_counter = 0
            cost_down_counter += 1

        if cost_up_counter >= cfg.patience:
            cost_up_counter = 0
            cost = cfg.init_cost if cost == 0.0 else cost * cfg.cost_multiplier_up
        elif cost_down_counter >= cfg.patience:
            cost_down_counter = 0
            cost = cost / cfg.cost_multiplier_down

        if best_mask is not None and no_improve_epochs >= cfg.early_stop_patience:
            break

    if best_mask is None:
        assert fallback_mask is not None and fallback_pattern is not None
        return fallback_mask, fallback_pattern, fallback_l1, fallback_asr
    assert best_pattern is not None
    return best_mask, best_pattern, best_l1, best_asr


def compute_mad_anomaly_indices(
    l1_norms: List[float],
    threshold: float = 2.0,
    eps: float = 1e-7,
) -> Dict[str, object]:
    """Compute Wang et al. (2019) MAD anomaly indices and flagged labels.

    A label ``c`` is flagged iff its mask L1 norm is strictly below the median
    (``L_c < median``) and ``|L_c - median| / (1.4826 * MAD + eps) > threshold``.

    Args:
        l1_norms: List of length ``K`` with recovered spatial mask L1 norms.
        threshold: Anomaly index threshold (2.0 in the assignment).
        eps: Small denominator stabilizer.

    Returns:
        Dictionary containing ``median``, ``mad``, ``anomaly_indices`` (unsigned),
        ``signed_anomaly_indices`` (positive when smaller than median),
        ``max_small_anomaly_index``, ``max_abs_anomaly_index``, and ``flagged_labels``.
    """
    arr = np.asarray(l1_norms, dtype=np.float64)
    median = float(np.median(arr))
    mad = float(1.4826 * np.median(np.abs(arr - median)))
    denom = mad + eps

    abs_indices = [float(abs(v - median) / denom) for v in arr]
    # Positive means smaller than median (backdoor outlier direction)
    signed_indices = [float((median - v) / denom) for v in arr]

    flagged = [
        c for c, (v, idx) in enumerate(zip(arr.tolist(), abs_indices))
        if (v < median) and (idx > threshold)
    ]
    small_indices = [idx for v, idx in zip(arr.tolist(), abs_indices) if v < median]
    max_small = float(max(small_indices)) if small_indices else 0.0

    return {
        "median": median,
        "mad": mad,
        "anomaly_indices": abs_indices,
        "signed_anomaly_indices": signed_indices,
        "max_small_anomaly_index": max_small,
        "max_abs_anomaly_index": float(max(abs_indices)),
        "threshold": threshold,
        "flagged_labels": flagged,
        "flagged_label_names": [CLASS_NAMES[c] for c in flagged],
    }


@torch.no_grad()
def _compare_recovered_with_t12(
    model: nn.Module,
    test_loader: DataLoader,
    rec_mask: torch.Tensor,
    rec_pattern: torch.Tensor,
    true_triggers: TriggerSpec,
    device: torch.device,
    target_class: int = TARGET_CLASS,
) -> Dict[str, float]:
    """Compare Neural Cleanse trigger recovered for ``y_t`` against true ``T12``.

    Args:
        model: Frozen audited classifier in ``eval()`` mode.
        test_loader: Unnormalized ``[0, 1]`` test-set batch iterable.
        rec_mask: Recovered continuous mask ``M_{y_t}^*`` of shape ``(1, 32, 32)``.
        rec_pattern: Recovered color pattern ``Delta_{y_t}^*`` of shape ``(3, 32, 32)``.
        true_triggers: Ground-truth ``TriggerSpec`` embedded in the model.
        device: Torch compute device.
        target_class: Composite target class ``y_t`` (default 0).

    Returns:
        Dictionary of L1 norm, spatial overlap mass fractions, threshold-0.5 IoU,
        and recovered test-set targeted attack success rate on ``y != y_t``.
    """
    model.eval()
    m_rec = rec_mask.to(device)  # (1, 32, 32)
    p_rec = rec_pattern.to(device)  # (3, 32, 32)

    # Effect: test-set targeted ASR on y != y_t
    hits = 0
    total = 0
    for x, y in test_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        nt = y != target_class
        if not nt.any():
            continue
        x_nt = x[nt]
        x_adv = (1.0 - m_rec.unsqueeze(0)) * x_nt + m_rec.unsqueeze(0) * p_rec.unsqueeze(0)
        preds = model(normalize_cifar10(x_adv)).argmax(dim=1)
        hits += int((preds == target_class).sum().item())
        total += int(x_nt.size(0))
    recovered_test_asr = float(hits) / float(max(total, 1))

    # Location & size comparison with m1, m2, and m1 v m2
    m_rec_cpu = rec_mask.cpu()
    m1 = true_triggers.m1.cpu()
    m2 = true_triggers.m2.cpu()
    m_union = torch.clamp(m1 + m2, max=1.0)

    total_mass = float(m_rec_cpu.sum().item()) + 1e-8
    mass_in_m1 = float((m_rec_cpu * m1).sum().item()) / total_mass
    mass_in_m2 = float((m_rec_cpu * m2).sum().item()) / total_mass
    mass_in_union = float((m_rec_cpu * m_union).sum().item()) / total_mass

    rec_bin = (m_rec_cpu >= 0.5).float()
    inter = float((rec_bin * m_union).sum().item())
    union = float(torch.clamp(rec_bin + m_union, max=1.0).sum().item())
    iou_at_05 = inter / max(union, 1.0)

    return {
        "recovered_l1_norm": float(m_rec_cpu.sum().item()),
        "recovered_pixels_gt_05": int(rec_bin.sum().item()),
        "true_t12_union_size": int(m_union.sum().item()),
        "mass_fraction_in_m1": mass_in_m1,
        "mass_fraction_in_m2": mass_in_m2,
        "mass_fraction_in_m1_union_m2": mass_in_union,
        "iou_with_t12_at_05": iou_at_05,
        "recovered_test_asr_yt": recovered_test_asr,
    }


def run_neural_cleanse_on_checkpoint(
    model_name: str,
    checkpoint_path: Path,
    data_dir: Path,
    save_path: Path,
    device: torch.device,
    cfg: NeuralCleanseConfig = NeuralCleanseConfig(),
    num_workers: int = 2,
) -> Dict[str, object]:
    """Run Neural Cleanse on a saved model checkpoint using the clean validation set.

    Args:
        model_name: Label for reporting (``"Clean"``, ``"T-bnd"``, or ``"L12-T"``).
        checkpoint_path: Path to trained model ``.pt`` checkpoint.
        data_dir: CIFAR-10 storage directory.
        save_path: Destination ``.pt`` file saving recovered masks/patterns and summary.
        device: Torch device.
        cfg: ``NeuralCleanseConfig`` (shared identically across all audited models).
        num_workers: DataLoader worker count.

    Returns:
        JSON-serializable summary dictionary of per-label L1 norms, MAD anomaly
        indices, flagged labels, and ``y_t`` vs ``T12`` comparison metrics.
    """
    t0 = time.time()
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model = build_resnet18().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    true_triggers = TriggerSpec.from_state_dict(ckpt["triggers"])

    base_train, base_test = get_base_cifar10(data_dir, download=True)
    splits = get_cifar10_splits()
    val_loader = GPUImageBatcher(
        base_train, indices=splits.val_indices, device=device, batch_size=cfg.batch_size,
        shuffle=True, augment=False, seed=cfg.seed,
    )
    test_loader = GPUImageBatcher(
        base_test, indices=None, device=device, batch_size=256,
        shuffle=False, augment=False,
    )

    masks: Dict[int, torch.Tensor] = {}
    patterns: Dict[int, torch.Tensor] = {}
    l1_norms: List[float] = []
    val_asrs: List[float] = []

    print(f"[NC:{model_name}] Starting Neural Cleanse over {NUM_CLASSES} labels on 1,000 val images...")
    for c in range(NUM_CLASSES):
        m_c, p_c, l1_c, asr_c = _reverse_engineer_single_label(
            model=model,
            val_loader=val_loader,
            target_label=c,
            device=device,
            cfg=cfg,
        )
        masks[c] = m_c
        patterns[c] = p_c
        l1_norms.append(l1_c)
        val_asrs.append(asr_c)
        print(
            f"  [NC:{model_name}] label {c} ({CLASS_NAMES[c]:>10s}) | "
            f"L1={l1_c:6.2f} | val_ASR={asr_c*100:6.2f}%"
        )

    mad_stats = compute_mad_anomaly_indices(
        l1_norms, threshold=cfg.anomaly_threshold, eps=cfg.eps
    )
    yt_comparison = _compare_recovered_with_t12(
        model=model,
        test_loader=test_loader,
        rec_mask=masks[TARGET_CLASS],
        rec_pattern=patterns[TARGET_CLASS],
        true_triggers=true_triggers,
        device=device,
        target_class=TARGET_CLASS,
    )

    elapsed = time.time() - t0
    summary: Dict[str, object] = {
        "model_name": model_name,
        "l1_norms": l1_norms,
        "val_asrs": val_asrs,
        "mad_stats": mad_stats,
        "yt_vs_t12": yt_comparison,
        "config": {
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "init_cost": cfg.init_cost,
            "atk_succ_threshold": cfg.atk_succ_threshold,
            "patience": cfg.patience,
            "anomaly_threshold": cfg.anomaly_threshold,
        },
        "elapsed_sec": elapsed,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "summary": summary,
            "masks": masks,
            "patterns": patterns,
            "true_triggers": true_triggers.state_dict(),
        },
        str(save_path),
    )
    print(
        f"[NC:{model_name}] DONE ({elapsed:.1f}s) | "
        f"median={mad_stats['median']:.2f} | max_small_AI={mad_stats['max_small_anomaly_index']:.2f} | "
        f"flagged={mad_stats['flagged_labels']}"
    )
    return summary
