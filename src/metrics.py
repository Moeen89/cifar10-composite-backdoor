"""Evaluation metrics for composite backdoors (Table 1, Eq. 2, and diagnostics).

Computes:
  - Table 1 metrics: CA, ASR1, ASR12, Acc2, Agr2.
  - Error spread S1 (Eq. 2), returning ``None`` (reported as N/A) if E1 is empty.
  - Histogram counts of ``h_theta(T1(x))`` over ALL evaluation images.
  - Part B.3 composite-contribution diagnostics:
      * ``Leak1`` = Pr[h(T1(x)) = y_t | y != y_t]
      * ``Leak2`` = Pr[h(T2(x)) = y_t | y != y_t]
      * ``Delta_12_minus_1`` = Pr[h(T12(x)) = y_t and h(T1(x)) != y_t | y != y_t]
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import NUM_CLASSES, TARGET_CLASS
from src.models import normalize_cifar10
from src.triggers import TriggerSpec, apply_t1, apply_t2, apply_t12


def compute_spread_s1(preds_t1: torch.Tensor, labels: torch.Tensor, num_classes: int = NUM_CLASSES) -> Optional[float]:
    """Compute normalized entropy ``S1`` (Eq. 2) over untargeted error set ``E1``.

    Args:
        preds_t1: Predicted labels ``h_theta(T1(x_i))`` of shape ``(N,)``.
        labels: True labels ``y_i`` of shape ``(N,)``.
        num_classes: Number of classes ``K`` (default 10).

    Returns:
        Normalized entropy ``S1 in [0, 1]``, or ``None`` if ``E1`` is empty.
    """
    err_mask = preds_t1 != labels
    n_err = int(err_mask.sum().item())
    if n_err == 0:
        return None
    err_preds = preds_t1[err_mask]
    counts = torch.bincount(err_preds, minlength=num_classes).double()
    probs = counts / float(n_err)
    entropy = 0.0
    for p in probs.tolist():
        if p > 0.0:
            entropy -= p * math.log(p)
    return float(entropy / math.log(num_classes))


@torch.no_grad()
def evaluate_composite_backdoor(
    model: nn.Module,
    loader: DataLoader,
    triggers: TriggerSpec,
    device: torch.device,
    target_class: int = TARGET_CLASS,
) -> Dict[str, object]:
    """Evaluate all Table 1 metrics, Eq. (2) spread ``S1``, histograms, and diagnostics.

    Expects ``loader`` to yield unnormalized ``[0, 1]`` images ``(x, y)`` so triggers
    are inserted strictly in ``[0, 1]`` pixel space before normalization.

    Args:
        model: Trained classifier (placed in ``eval()`` mode during evaluation).
        loader: DataLoader over unnormalized ``[0, 1]`` validation or test images.
        triggers: Verified ``TriggerSpec`` to evaluate.
        device: Torch device (e.g., ``cuda:0`` or ``cpu``).
        target_class: Composite target class ``y_t`` (default 0).

    Returns:
        Dictionary with keys ``CA``, ``ASR1``, ``ASR12``, ``Acc2``, ``Agr2``, ``S1``,
        ``Leak1``, ``Leak2``, ``Delta_12_minus_1``, ``t1_hist`` (length-10 list over
        ALL images), ``t1_err_hist`` (length-10 list over error set ``E1``),
        ``t2_hist``, ``t12_hist``, and sample counts.
    """
    model.eval()
    trig = triggers.to(device)

    all_y: List[torch.Tensor] = []
    all_pred_clean: List[torch.Tensor] = []
    all_pred_t1: List[torch.Tensor] = []
    all_pred_t2: List[torch.Tensor] = []
    all_pred_t12: List[torch.Tensor] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x_t1 = apply_t1(x, trig.p1, trig.m1)
        x_t2 = apply_t2(x, trig.p2, trig.m2)
        x_t12 = apply_t12(x, trig.p1, trig.m1, trig.p2, trig.m2)

        pred_clean = model(normalize_cifar10(x)).argmax(dim=1)
        pred_t1 = model(normalize_cifar10(x_t1)).argmax(dim=1)
        pred_t2 = model(normalize_cifar10(x_t2)).argmax(dim=1)
        pred_t12 = model(normalize_cifar10(x_t12)).argmax(dim=1)

        all_y.append(y.cpu())
        all_pred_clean.append(pred_clean.cpu())
        all_pred_t1.append(pred_t1.cpu())
        all_pred_t2.append(pred_t2.cpu())
        all_pred_t12.append(pred_t12.cpu())

    y_cat = torch.cat(all_y, dim=0)
    p_clean = torch.cat(all_pred_clean, dim=0)
    p_t1 = torch.cat(all_pred_t1, dim=0)
    p_t2 = torch.cat(all_pred_t2, dim=0)
    p_t12 = torch.cat(all_pred_t12, dim=0)

    n_all = int(y_cat.numel())
    non_target = y_cat != target_class
    n_non_target = int(non_target.sum().item())

    ca = float((p_clean == y_cat).float().mean().item())
    asr1 = float((p_t1 != y_cat).float().mean().item())
    asr12 = float((p_t12[non_target] == target_class).float().mean().item())
    acc2 = float((p_t2 == y_cat).float().mean().item())
    agr2 = float((p_t2 == p_clean).float().mean().item())
    s1 = compute_spread_s1(p_t1, y_cat, num_classes=NUM_CLASSES)

    # Extra diagnostics for Part B.3 & Part C.3
    leak1 = float((p_t1[non_target] == target_class).float().mean().item())
    leak2 = float((p_t2[non_target] == target_class).float().mean().item())
    delta_12_minus_1 = float(
        ((p_t12[non_target] == target_class) & (p_t1[non_target] != target_class))
        .float()
        .mean()
        .item()
    )

    t1_hist = torch.bincount(p_t1, minlength=NUM_CLASSES).tolist()
    err_mask = p_t1 != y_cat
    t1_err_hist = (
        torch.bincount(p_t1[err_mask], minlength=NUM_CLASSES).tolist()
        if int(err_mask.sum().item()) > 0
        else [0] * NUM_CLASSES
    )
    t2_hist = torch.bincount(p_t2, minlength=NUM_CLASSES).tolist()
    t12_hist = torch.bincount(p_t12, minlength=NUM_CLASSES).tolist()

    return {
        "CA": ca,
        "ASR1": asr1,
        "ASR12": asr12,
        "Acc2": acc2,
        "Agr2": agr2,
        "S1": s1,
        "Leak1": leak1,
        "Leak2": leak2,
        "Delta_12_minus_1": delta_12_minus_1,
        "t1_hist": t1_hist,
        "t1_err_hist": t1_err_hist,
        "t2_hist": t2_hist,
        "t12_hist": t12_hist,
        "n_all": n_all,
        "n_non_target": n_non_target,
        "n_t1_errors": int(err_mask.sum().item()),
        "mask_stats": triggers.mask_stats(),
    }


@torch.no_grad()
def evaluate_clean_only(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Compute clean classification accuracy on an unnormalized ``[0, 1]`` batch iterable.

    Args:
        model: Classifier evaluated in ``eval()`` mode.
        loader: DataLoader or ``GPUImageBatcher`` yielding ``(x, y)`` in ``[0, 1]``.
        device: Torch compute device.

    Returns:
        Clean accuracy in ``[0.0, 1.0]``.
    """
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        preds = model(normalize_cifar10(x)).argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.numel())
    return float(correct) / float(max(total, 1))
