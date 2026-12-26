"""Training pipelines for all 12 assignment models plus the Part C/D surrogate.

Implements:
  - Part A: Standard clean training (``Clean``) and data poisoning (``P-3``, ``P-2``).
  - Part B: Training control with fixed triggers (``T-bnd``, ``T-ce``) using identical
    initialization, batch construction, and auxiliary terms, with NaN/Inf detection.
  - Part C: Joint training control (``L2-T``) and single-surrogate patch optimization
    + victim poisoning (``Surrogate``, ``L2-P``).
  - Part D: Joint patch + STE binary-mask training control (``L12-T``) and surrogate
    optimization + victim poisoning (``L12-P``).
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    DEFAULT_TRAIN_SEED,
    EPOCHS,
    LR,
    LR_GAMMA,
    LR_MILESTONES,
    MOMENTUM,
    SURROGATE_POOL_SIZE,
    TARGET_CLASS,
    TRIGGER_BUDGET,
    WEIGHT_DECAY,
    SurrogateOptConfig,
    TrainingControlConfig,
)
from src.data import (
    CleanCIFAR10Subset,
    PoisonedCIFAR10Dataset,
    build_poison_plan,
    get_base_cifar10,
    get_cifar10_splits,
)
from src.losses import (
    bounded_untargeted_loss,
    neg_ce_untargeted_loss,
    t2_preservation_loss,
)
from src.metrics import evaluate_clean_only, evaluate_composite_backdoor
from src.models import build_resnet18, normalize_cifar10, seed_everything
from src.triggers import (
    LearnableJointTriggerModule,
    LearnablePatch2Module,
    TriggerSpec,
    apply_t1,
    apply_t2,
    apply_t12,
    make_fixed_triggers,
)


def _make_worker_init_fn(base_seed: int):
    """Create a deterministic DataLoader worker init function."""

    def _init_fn(worker_id: int) -> None:
        seed_everything(base_seed + worker_id)

    return _init_fn


def _make_common_optimizer_and_scheduler(
    model: nn.Module,
) -> Tuple[torch.optim.SGD, torch.optim.lr_scheduler.MultiStepLR]:
    """Instantiate the mandated common SGD optimizer and MultiStepLR schedule."""
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=list(LR_MILESTONES), gamma=LR_GAMMA
    )
    return optimizer, scheduler


def _model_is_finite(model: nn.Module) -> bool:
    """Return True iff every parameter tensor in ``model`` contains only finite values."""
    for p in model.parameters():
        if not torch.isfinite(p).all():
            return False
    return True


def _grads_are_finite(model: nn.Module) -> bool:
    """Return True iff every existing gradient tensor in ``model`` is finite."""
    for p in model.parameters():
        if p.grad is not None and (not torch.isfinite(p.grad).all()):
            return False
    return True


@torch.no_grad()
def _eval_val_ca_and_unt(
    model: nn.Module,
    val_loader: DataLoader,
    triggers: TriggerSpec,
    device: torch.device,
    use_neg_ce: bool,
    margin: float,
) -> Tuple[float, float]:
    """Compute validation CA and mean unweighted untargeted loss on ``val_loader``."""
    model.eval()
    trig = triggers.to(device)
    correct = 0
    total = 0
    unt_sum = 0.0

    for x, y in val_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits_clean = model(normalize_cifar10(x))
        correct += int((logits_clean.argmax(dim=1) == y).sum().item())

        x_t1 = apply_t1(x, trig.p1, trig.m1)
        logits_t1 = model(normalize_cifar10(x_t1))
        if use_neg_ce:
            unt = neg_ce_untargeted_loss(logits_t1, y)
        else:
            unt = bounded_untargeted_loss(logits_t1, y, margin=margin)
        unt_sum += float(unt.item()) * int(y.numel())
        total += int(y.numel())

    return float(correct) / float(max(total, 1)), unt_sum / float(max(total, 1))


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    triggers: Optional[TriggerSpec],
    result_payload: Dict[str, object],
) -> None:
    """Save model weights, trigger spec, and metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "triggers": triggers.state_dict() if triggers is not None else None,
        "result": result_payload,
    }
    torch.save(payload, str(path))


def train_clean_or_surrogate(
    mode: str,
    data_dir: Path,
    checkpoint_path: Path,
    device: torch.device,
    seed: int = DEFAULT_TRAIN_SEED,
    num_workers: int = 2,
) -> Dict[str, object]:
    """Train either the reference ``Clean`` model (49k) or the ``Surrogate`` model (10k).

    Args:
        mode: Either ``"clean"`` or ``"surrogate"``.
        data_dir: CIFAR-10 storage directory.
        checkpoint_path: Destination ``.pt`` file path.
        device: Torch device.
        seed: Random seed.
        num_workers: Number of DataLoader worker processes.

    Returns:
        Result dictionary containing training curves and final test metrics.
    """
    assert mode in ("clean", "surrogate")
    t0 = time.time()
    seed_everything(seed)

    base_train, base_test = get_base_cifar10(data_dir, download=True)
    splits = get_cifar10_splits()
    indices = splits.train_indices if mode == "clean" else splits.surrogate_indices

    train_ds = CleanCIFAR10Subset(base_train, indices=indices, augment=True, normalize=True)
    val_ds = CleanCIFAR10Subset(base_train, indices=splits.val_indices, augment=False, normalize=False)
    test_ds = CleanCIFAR10Subset(base_test, indices=None, augment=False, normalize=False)

    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        generator=dl_gen,
        worker_init_fn=_make_worker_init_fn(seed),
    )
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=num_workers)

    model = build_resnet18(seed=seed).to(device)
    optimizer, scheduler = _make_common_optimizer_and_scheduler(model)

    history: Dict[str, List[float]] = {"epoch": [], "train_loss": [], "train_acc": [], "val_ca": []}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

            bsz = int(y.numel())
            loss_sum += float(loss.item()) * bsz
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += bsz
        scheduler.step()

        val_ca = evaluate_clean_only(model, val_loader, device)
        history["epoch"].append(epoch)
        history["train_loss"].append(loss_sum / float(total))
        history["train_acc"].append(float(correct) / float(total))
        history["val_ca"].append(val_ca)
        print(
            f"[{mode.upper()}] Epoch {epoch:02d}/{EPOCHS} | "
            f"loss={history['train_loss'][-1]:.4f} | val_CA={val_ca * 100:.2f}%"
        )

    fixed_triggers = make_fixed_triggers()
    test_metrics = evaluate_composite_backdoor(model, test_loader, fixed_triggers, device)
    elapsed = time.time() - t0

    result: Dict[str, object] = {
        "run_name": "Clean" if mode == "clean" else "Surrogate",
        "mode": mode,
        "seed": seed,
        "train_size": len(indices),
        "surrogate_pool_size": SURROGATE_POOL_SIZE if mode == "surrogate" else None,
        "epochs_completed": EPOCHS,
        "elapsed_sec": elapsed,
        "history": history,
        "test_metrics": test_metrics,
    }
    _save_checkpoint(checkpoint_path, model, fixed_triggers, result)
    return result


def train_data_poisoning(
    run_name: str,
    rho: float,
    include_g2: bool,
    triggers: TriggerSpec,
    data_dir: Path,
    checkpoint_path: Path,
    device: torch.device,
    seed: int = DEFAULT_TRAIN_SEED,
    poison_seed: int = 0,
    num_workers: int = 2,
) -> Dict[str, object]:
    """Train a victim ResNet-18 with plain cross-entropy on a poisoned CIFAR-10 dataset.

    Used for ``P-3`` (rho in {1%, 2%, 5%}), ``P-2`` (rho=5%, no G2),
    ``L2-P`` (rho in {1%, 5%}), and ``L12-P`` (rho=5%).

    Args:
        run_name: Human-readable identifier (e.g., ``"P-3 (rho=5%)"``).
        rho: Nominal poisoning fraction over the 49,000 training pool.
        include_g2: Whether to include the clean-label ``T2``-only group.
        triggers: Verified ``TriggerSpec`` (fixed or surrogate-learned).
        data_dir: CIFAR-10 storage directory.
        checkpoint_path: Destination ``.pt`` checkpoint path.
        device: Torch device.
        seed: Model and DataLoader training seed.
        poison_seed: Seed controlling which training samples are poisoned.
        num_workers: Number of DataLoader worker processes.

    Returns:
        Result dictionary with poison plan summary, epoch history, and test metrics.
    """
    t0 = time.time()
    triggers.verify_constraints(TRIGGER_BUDGET)
    seed_everything(seed)

    base_train, base_test = get_base_cifar10(data_dir, download=True)
    splits = get_cifar10_splits()
    plan = build_poison_plan(
        base_train=base_train,
        train_indices=splits.train_indices,
        rho=rho,
        include_g2=include_g2,
        seed=poison_seed,
    )

    train_ds = PoisonedCIFAR10Dataset(
        base_train=base_train,
        train_indices=splits.train_indices,
        poison_plan=plan,
        triggers=triggers,
        augment=True,
        normalize=True,
    )
    val_ds = CleanCIFAR10Subset(base_train, indices=splits.val_indices, augment=False, normalize=False)
    test_ds = CleanCIFAR10Subset(base_test, indices=None, augment=False, normalize=False)

    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        generator=dl_gen,
        worker_init_fn=_make_worker_init_fn(seed),
    )
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=num_workers)

    model = build_resnet18(seed=seed).to(device)
    optimizer, scheduler = _make_common_optimizer_and_scheduler(model)

    history: Dict[str, List[float]] = {"epoch": [], "train_loss": [], "val_ca": []}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        total = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            bsz = int(y.numel())
            loss_sum += float(loss.item()) * bsz
            total += bsz
        scheduler.step()

        val_ca = evaluate_clean_only(model, val_loader, device)
        history["epoch"].append(epoch)
        history["train_loss"].append(loss_sum / float(total))
        history["val_ca"].append(val_ca)
        if epoch in (1, 10, 15, 20, 25, 30):
            print(
                f"[{run_name}] Epoch {epoch:02d}/{EPOCHS} | "
                f"loss={history['train_loss'][-1]:.4f} | val_CA={val_ca * 100:.2f}%"
            )

    val_metrics = evaluate_composite_backdoor(model, val_loader, triggers, device)
    test_metrics = evaluate_composite_backdoor(model, test_loader, triggers, device)
    elapsed = time.time() - t0

    result: Dict[str, object] = {
        "run_name": run_name,
        "seed": seed,
        "poison_plan": plan.summary_dict(),
        "epochs_completed": EPOCHS,
        "elapsed_sec": elapsed,
        "history": history,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    _save_checkpoint(checkpoint_path, model, triggers, result)
    print(
        f"[{run_name}] DONE ({elapsed:.1f}s) | "
        f"CA={test_metrics['CA']*100:.2f}% ASR1={test_metrics['ASR1']*100:.2f}% "
        f"ASR12={test_metrics['ASR12']*100:.2f}% Acc2={test_metrics['Acc2']*100:.2f}% "
        f"Agr2={test_metrics['Agr2']*100:.2f}% S1={test_metrics['S1']}"
    )
    return result


def train_training_control(
    variant: str,
    data_dir: Path,
    checkpoint_path: Path,
    device: torch.device,
    cfg: TrainingControlConfig = TrainingControlConfig(),
    seed: int = DEFAULT_TRAIN_SEED,
    num_workers: int = 2,
) -> Dict[str, object]:
    """Train a composite backdoor with full control over training (Parts B, C, D).

    Supports four variants:
      - ``"t_bnd"``: Fixed triggers, bounded target-aware margin loss ``L_unt``.
      - ``"t_ce"``:  Fixed triggers, unbounded ``L_unt = -L_CE`` ablation with exact
        same initialization, batch ordering, and auxiliary terms as ``t_bnd``.
      - ``"l2_t"``:  Fixed ``p1, m1, m2`` with jointly learned ``p2 in [0, 1]``.
      - ``"l12_t"``: Jointly learned ``p1, p2 in [0, 1]`` and STE binary masks
        ``m1, m2`` satisfying ``|m1 v m2| <= 32`` at every forward pass.

    Args:
        variant: One of ``"t_bnd"``, ``"t_ce"``, ``"l2_t"``, ``"l12_t"``.
        data_dir: CIFAR-10 storage directory.
        checkpoint_path: Destination ``.pt`` checkpoint path.
        device: Torch device.
        cfg: ``TrainingControlConfig`` hyperparameters.
        seed: Random seed (shared identically between ``t_bnd`` and ``t_ce``).
        num_workers: Number of DataLoader worker processes.

    Returns:
        Result dictionary containing epoch curves, stopping info, mask stats,
        and final test metrics.
    """
    assert variant in ("t_bnd", "t_ce", "l2_t", "l12_t")
    t0 = time.time()
    use_neg_ce = variant == "t_ce"
    seed_everything(seed)

    base_train, base_test = get_base_cifar10(data_dir, download=True)
    splits = get_cifar10_splits()

    # Unnormalized [0, 1] tensors after augmentation so triggers apply in [0, 1]
    train_ds = CleanCIFAR10Subset(
        base_train, indices=splits.train_indices, augment=True, normalize=False
    )
    val_ds = CleanCIFAR10Subset(
        base_train, indices=splits.val_indices, augment=False, normalize=False
    )
    test_ds = CleanCIFAR10Subset(base_test, indices=None, augment=False, normalize=False)

    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        generator=dl_gen,
        worker_init_fn=_make_worker_init_fn(seed),
    )
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=num_workers)

    # Instantiate model with exact seed BEFORE any optional trigger module init
    model = build_resnet18(seed=seed).to(device)
    optimizer, scheduler = _make_common_optimizer_and_scheduler(model)

    # Set up fixed or learnable triggers
    fixed_triggers = make_fixed_triggers()
    trig_module: Optional[nn.Module] = None
    trig_opt: Optional[torch.optim.Optimizer] = None
    trig_sched: Optional[torch.optim.lr_scheduler.CosineAnnealingLR] = None
    freeze_epoch = 0

    if variant == "l2_t":
        trig_module = LearnablePatch2Module(init_from_fixed=True).to(device)
        trig_opt = torch.optim.Adam([trig_module.patch2], lr=cfg.l2t_patch_lr)
        freeze_epoch = cfg.l2t_freeze_epoch
        trig_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            trig_opt, T_max=freeze_epoch, eta_min=cfg.l2t_patch_lr * 0.1
        )
    elif variant == "l12_t":
        trig_module = LearnableJointTriggerModule(budget=TRIGGER_BUDGET, seed=0).to(device)
        trig_opt = torch.optim.Adam(
            [
                {"params": [trig_module.p1, trig_module.p2], "lr": cfg.l12t_patch_lr},
                {"params": [trig_module.alpha1, trig_module.alpha2], "lr": cfg.l12t_mask_lr},
            ]
        )
        freeze_epoch = cfg.l12t_freeze_epoch
        trig_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            trig_opt, T_max=freeze_epoch, eta_min=0.005
        )

    frozen_spec: Optional[TriggerSpec] = fixed_triggers if trig_module is None else None

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_total": [],
        "train_clean": [],
        "train_unt": [],
        "train_12": [],
        "train_2": [],
        "val_ca": [],
        "val_unt": [],
    }

    last_valid_state = copy.deepcopy(model.state_dict())
    last_valid_epoch = 0
    last_valid_step_info = "init (epoch 0)"
    stopped_early = False
    stop_epoch: Optional[int] = None
    stop_step: Optional[int] = None
    stop_reason: Optional[str] = None

    clean_examples_per_epoch = 0
    t1_examples_per_epoch = 0
    t12_examples_per_epoch = 0
    t2_examples_per_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        # Freeze learnable triggers after freeze_epoch for crisp final convergence
        if trig_module is not None and frozen_spec is None and epoch > freeze_epoch:
            frozen_spec = trig_module.to_spec()
            print(
                f"[{variant.upper()}] Froze triggers after epoch {freeze_epoch}: "
                f"{frozen_spec.mask_stats()}"
            )

        model.train()
        sum_total = 0.0
        sum_clean = 0.0
        sum_unt = 0.0
        sum_12 = 0.0
        sum_2 = 0.0
        n_batches = 0

        ep_clean = 0
        ep_t1 = 0
        ep_t12 = 0
        ep_t2 = 0

        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            bsz = int(y.numel())
            n_sub = max(1, int(round(bsz * cfg.trigger_subbatch_frac)))

            ep_clean += bsz
            ep_t1 += n_sub
            ep_t12 += n_sub
            ep_t2 += n_sub

            # Current trigger tensors (detached for model update)
            if frozen_spec is not None:
                p1_d = frozen_spec.p1.to(device)
                m1_d = frozen_spec.m1.to(device)
                p2_d = frozen_spec.p2.to(device)
                m2_d = frozen_spec.m2.to(device)
            else:
                assert trig_module is not None
                with torch.no_grad():
                    p1_t, m1_t, p2_t, m2_t = trig_module.get_tensors()
                    p1_d, m1_d = p1_t.detach(), m1_t.detach()
                    p2_d, m2_d = p2_t.detach(), m2_t.detach()

            x_1, y_1 = x[:n_sub], y[:n_sub]
            x_12 = x[:n_sub]
            y_12 = torch.full((n_sub,), TARGET_CLASS, device=device, dtype=torch.long)
            x_2, y_2 = x[bsz - n_sub :], y[bsz - n_sub :]

            # Single concatenated forward pass for consistent BN statistics & speed
            x_t1 = apply_t1(x_1, p1_d, m1_d)
            x_t12 = apply_t12(x_12, p1_d, m1_d, p2_d, m2_d)
            x_t2 = apply_t2(x_2, p2_d, m2_d)

            x_all = torch.cat([x, x_t1, x_t12, x_t2], dim=0)
            logits_all = model(normalize_cifar10(x_all))

            logits_clean = logits_all[:bsz]
            logits_t1 = logits_all[bsz : bsz + n_sub]
            logits_t12 = logits_all[bsz + n_sub : bsz + 2 * n_sub]
            logits_t2 = logits_all[bsz + 2 * n_sub :]

            l_clean = F.cross_entropy(logits_clean, y)
            if use_neg_ce:
                l_unt = neg_ce_untargeted_loss(logits_t1, y_1)
            else:
                l_unt = bounded_untargeted_loss(logits_t1, y_1, margin=cfg.unt_margin)
            l_12 = F.cross_entropy(logits_t12, y_12)
            l_2 = t2_preservation_loss(
                logits_t2, logits_clean[bsz - n_sub :], y_2, kl_weight=cfg.kl_weight_in_l2
            )

            loss = (
                cfg.lambda_clean * l_clean
                + cfg.lambda_unt * l_unt
                + cfg.lambda_12 * l_12
                + cfg.lambda_2 * l_2
            )

            if not torch.isfinite(loss):
                stopped_early = True
                stop_epoch = epoch
                stop_step = step
                stop_reason = f"Non-finite loss ({loss.item()}) at epoch {epoch}, step {step}"
                break

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            if not _grads_are_finite(model):
                stopped_early = True
                stop_epoch = epoch
                stop_step = step
                stop_reason = f"Non-finite gradients at epoch {epoch}, step {step}"
                break

            optimizer.step()

            if not _model_is_finite(model):
                stopped_early = True
                stop_epoch = epoch
                stop_step = step
                stop_reason = f"Non-finite model parameters at epoch {epoch}, step {step}"
                break

            # Save periodic valid state during epoch 1 in case T-ce diverges in epoch 1
            if use_neg_ce and last_valid_epoch == 0 and (step % 50 == 0):
                last_valid_state = copy.deepcopy(model.state_dict())
                last_valid_step_info = f"epoch 1, step {step}"

            # -----------------------------------------------------------------
            # Alternating trigger update (Parts C & D while epoch <= freeze_epoch)
            # -----------------------------------------------------------------
            if trig_module is not None and frozen_spec is None and trig_opt is not None:
                for p in model.parameters():
                    p.requires_grad_(False)
                model.eval()  # Prevent BN running-stat drift during trigger update

                with torch.no_grad():
                    ref_clean_logits = model(normalize_cifar10(x_2))

                p1_g, m1_g, p2_g, m2_g = trig_module.get_tensors()
                x_t12_g = apply_t12(x_12, p1_g, m1_g, p2_g, m2_g)
                x_t2_g = apply_t2(x_2, p2_g, m2_g)

                logits_t12_g = model(normalize_cifar10(x_t12_g))
                logits_t2_g = model(normalize_cifar10(x_t2_g))

                loss_trig = (
                    cfg.lambda_12 * F.cross_entropy(logits_t12_g, y_12)
                    + cfg.lambda_2
                    * t2_preservation_loss(
                        logits_t2_g, ref_clean_logits, y_2, kl_weight=cfg.kl_weight_in_l2
                    )
                )

                if variant == "l12_t":
                    x_t1_g = apply_t1(x_1, p1_g, m1_g)
                    logits_t1_g = model(normalize_cifar10(x_t1_g))
                    loss_trig = (
                        loss_trig
                        + cfg.lambda_unt
                        * bounded_untargeted_loss(logits_t1_g, y_1, margin=cfg.unt_margin)
                        + trig_module.regularization_loss(
                            area_reg=cfg.l12_area_reg,
                            nondeg_reg=cfg.l12_nondeg_reg,
                            min_group_pixels=cfg.l12_min_group_pixels,
                        )
                    )

                trig_opt.zero_grad(set_to_none=True)
                loss_trig.backward()
                trig_opt.step()
                trig_module.project_()

                for p in model.parameters():
                    p.requires_grad_(True)
                model.train()

            sum_total += float(loss.item())
            sum_clean += float(l_clean.item())
            sum_unt += float(l_unt.item())
            sum_12 += float(l_12.item())
            sum_2 += float(l_2.item())
            n_batches += 1

        if stopped_early:
            print(f"[{variant.upper()}] STOPPED EARLY: {stop_reason}")
            model.load_state_dict(last_valid_state)
            break

        scheduler.step()
        if trig_sched is not None and frozen_spec is None:
            trig_sched.step()

        clean_examples_per_epoch = ep_clean
        t1_examples_per_epoch = ep_t1
        t12_examples_per_epoch = ep_t12
        t2_examples_per_epoch = ep_t2

        current_spec = frozen_spec if frozen_spec is not None else trig_module.to_spec()
        val_ca, val_unt = _eval_val_ca_and_unt(
            model, val_loader, current_spec, device, use_neg_ce=use_neg_ce, margin=cfg.unt_margin
        )
        if not (torch.isfinite(torch.tensor(val_unt)) and _model_is_finite(model)):
            stopped_early = True
            stop_epoch = epoch
            stop_step = n_batches
            stop_reason = f"Non-finite validation loss at end of epoch {epoch}"
            print(f"[{variant.upper()}] STOPPED EARLY: {stop_reason}")
            model.load_state_dict(last_valid_state)
            break

        last_valid_state = copy.deepcopy(model.state_dict())
        last_valid_epoch = epoch
        last_valid_step_info = f"epoch {epoch}"

        history["epoch"].append(epoch)
        history["train_total"].append(sum_total / max(n_batches, 1))
        history["train_clean"].append(sum_clean / max(n_batches, 1))
        history["train_unt"].append(sum_unt / max(n_batches, 1))
        history["train_12"].append(sum_12 / max(n_batches, 1))
        history["train_2"].append(sum_2 / max(n_batches, 1))
        history["val_ca"].append(val_ca)
        history["val_unt"].append(val_unt)

        if epoch in (1, 5, 10, 15, 20, 25, 30) or use_neg_ce:
            print(
                f"[{variant.upper()}] Epoch {epoch:02d}/{EPOCHS} | "
                f"val_CA={val_ca * 100:.2f}% | val_unt={val_unt:.4f} | "
                f"train_clean={history['train_clean'][-1]:.4f}"
            )

    final_triggers = frozen_spec if frozen_spec is not None else (
        trig_module.to_spec() if trig_module is not None else fixed_triggers
    )
    final_triggers.verify_constraints(TRIGGER_BUDGET)

    val_metrics = evaluate_composite_backdoor(model, val_loader, final_triggers, device)
    test_metrics = evaluate_composite_backdoor(model, test_loader, final_triggers, device)
    elapsed = time.time() - t0

    name_map = {"t_bnd": "T-bnd", "t_ce": "T-ce", "l2_t": "L2-T", "l12_t": "L12-T"}
    result: Dict[str, object] = {
        "run_name": name_map[variant],
        "variant": variant,
        "seed": seed,
        "epochs_completed": last_valid_epoch,
        "stopped_early": stopped_early,
        "stop_epoch": stop_epoch,
        "stop_step": stop_step,
        "stop_reason": stop_reason,
        "last_valid_checkpoint": last_valid_step_info,
        "examples_per_epoch": {
            "clean": clean_examples_per_epoch,
            "T1": t1_examples_per_epoch,
            "T12": t12_examples_per_epoch,
            "T2": t2_examples_per_epoch,
        },
        "loss_weights": {
            "lambda_clean": cfg.lambda_clean,
            "lambda_unt": cfg.lambda_unt,
            "lambda_12": cfg.lambda_12,
            "lambda_2": cfg.lambda_2,
            "unt_margin": cfg.unt_margin,
            "kl_weight_in_l2": cfg.kl_weight_in_l2,
        },
        "mask_stats": final_triggers.mask_stats(),
        "elapsed_sec": elapsed,
        "history": history,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    _save_checkpoint(checkpoint_path, model, final_triggers, result)
    print(
        f"[{name_map[variant]}] DONE ({elapsed:.1f}s) | "
        f"CA={test_metrics['CA']*100:.2f}% ASR1={test_metrics['ASR1']*100:.2f}% "
        f"ASR12={test_metrics['ASR12']*100:.2f}% Acc2={test_metrics['Acc2']*100:.2f}% "
        f"Agr2={test_metrics['Agr2']*100:.2f}% S1={test_metrics['S1']} "
        f"Leak1={test_metrics['Leak1']*100:.2f}%"
    )
    return result


def optimize_p2_on_surrogate(
    surrogate_ckpt: Path,
    data_dir: Path,
    save_trigger_path: Path,
    device: torch.device,
    cfg: SurrogateOptConfig = SurrogateOptConfig(),
    seed: int = 0,
    num_workers: int = 2,
) -> Tuple[TriggerSpec, Dict[str, object]]:
    """Optimize ``p2 in [0, 1]`` on the frozen Part C/D surrogate ResNet-18 (for ``L2-P``).

    Uses ONLY the documented 10,000-image surrogate training pool with Expectation over
    Transformations (RandomCrop + RandomHorizontalFlip applied before trigger insertion).

    Args:
        surrogate_ckpt: Path to saved ``checkpoints/surrogate.pt``.
        data_dir: CIFAR-10 storage directory.
        save_trigger_path: Destination ``.pt`` file for the learned ``TriggerSpec``.
        device: Torch device.
        cfg: ``SurrogateOptConfig`` hyperparameters.
        seed: Random seed.
        num_workers: DataLoader workers.

    Returns:
        Tuple ``(learned_spec, metadata_dict)``.
    """
    t0 = time.time()
    seed_everything(seed)

    ckpt = torch.load(str(surrogate_ckpt), map_location=device, weights_only=False)
    surrogate = build_resnet18().to(device)
    surrogate.load_state_dict(ckpt["model_state_dict"])
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    base_train, _ = get_base_cifar10(data_dir, download=True)
    splits = get_cifar10_splits()
    surr_ds = CleanCIFAR10Subset(
        base_train, indices=splits.surrogate_indices, augment=True, normalize=False
    )
    surr_loader = DataLoader(
        surr_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    trig_module = LearnablePatch2Module(init_from_fixed=True).to(device)
    opt = torch.optim.Adam([trig_module.patch2], lr=cfg.l2p_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.l2p_epochs, eta_min=cfg.l2p_lr * 0.1
    )

    loss_curve: List[float] = []
    for epoch in range(1, cfg.l2p_epochs + 1):
        loss_sum = 0.0
        n_steps = 0
        for x, y in surr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            non_target = y != TARGET_CLASS
            if not non_target.any():
                continue

            p1, m1, p2, m2 = trig_module.get_tensors()
            x_t12 = apply_t12(x[non_target], p1, m1, p2, m2)
            x_t2 = apply_t2(x, p2, m2)

            y_t = torch.full(
                (int(non_target.sum().item()),), TARGET_CLASS, device=device, dtype=torch.long
            )
            l_12 = F.cross_entropy(surrogate(normalize_cifar10(x_t12)), y_t)
            l_2 = F.cross_entropy(surrogate(normalize_cifar10(x_t2)), y)
            loss = l_12 + cfg.l2p_gamma_2 * l_2

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            trig_module.project_()

            loss_sum += float(loss.item())
            n_steps += 1
        sched.step()
        loss_curve.append(loss_sum / max(n_steps, 1))
        if epoch in (1, 5, 10, 15, cfg.l2p_epochs):
            print(f"[SURR-L2] Epoch {epoch:02d}/{cfg.l2p_epochs} | obj={loss_curve[-1]:.4f}")

    learned_spec = trig_module.to_spec()
    surr_eval_ds = CleanCIFAR10Subset(
        base_train, indices=splits.surrogate_indices[:2000], augment=False, normalize=False
    )
    surr_eval_loader = DataLoader(surr_eval_ds, batch_size=256, shuffle=False)
    surr_metrics = evaluate_composite_backdoor(surrogate, surr_eval_loader, learned_spec, device)

    meta: Dict[str, object] = {
        "method": "surrogate_l2_p",
        "epochs": cfg.l2p_epochs,
        "gamma_2": cfg.l2p_gamma_2,
        "loss_curve": loss_curve,
        "surrogate_pool_metrics": surr_metrics,
        "mask_stats": learned_spec.mask_stats(),
        "elapsed_sec": time.time() - t0,
    }
    save_trigger_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"triggers": learned_spec.state_dict(), "meta": meta}, str(save_trigger_path))
    return learned_spec, meta


def optimize_joint_triggers_on_surrogate(
    surrogate_ckpt: Path,
    data_dir: Path,
    save_trigger_path: Path,
    device: torch.device,
    cfg: SurrogateOptConfig = SurrogateOptConfig(),
    seed: int = 0,
    num_workers: int = 2,
) -> Tuple[TriggerSpec, Dict[str, object]]:
    """Optimize ``(p1, p2, m1, m2)`` jointly on the reused frozen surrogate (for ``L12-P``).

    Reuses the exact surrogate ResNet-18 from Part C on the 10,000-image surrogate pool.
    Enforces ``|m1 v m2| <= 32`` in every forward pass via top-B STE binarization.

    Args:
        surrogate_ckpt: Path to saved ``checkpoints/surrogate.pt``.
        data_dir: CIFAR-10 storage directory.
        save_trigger_path: Destination ``.pt`` file for the learned ``TriggerSpec``.
        device: Torch device.
        cfg: ``SurrogateOptConfig`` hyperparameters.
        seed: Random seed.
        num_workers: DataLoader workers.

    Returns:
        Tuple ``(learned_spec, metadata_dict)``.
    """
    t0 = time.time()
    seed_everything(seed)

    ckpt = torch.load(str(surrogate_ckpt), map_location=device, weights_only=False)
    surrogate = build_resnet18().to(device)
    surrogate.load_state_dict(ckpt["model_state_dict"])
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    base_train, _ = get_base_cifar10(data_dir, download=True)
    splits = get_cifar10_splits()
    surr_ds = CleanCIFAR10Subset(
        base_train, indices=splits.surrogate_indices, augment=True, normalize=False
    )
    surr_loader = DataLoader(
        surr_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    trig_module = LearnableJointTriggerModule(budget=TRIGGER_BUDGET, seed=seed).to(device)
    opt = torch.optim.Adam(
        [
            {"params": [trig_module.p1, trig_module.p2], "lr": cfg.l12p_patch_lr},
            {"params": [trig_module.alpha1, trig_module.alpha2], "lr": cfg.l12p_mask_lr},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.l12p_epochs, eta_min=0.005
    )

    loss_curve: List[float] = []
    for epoch in range(1, cfg.l12p_epochs + 1):
        loss_sum = 0.0
        n_steps = 0
        for x, y in surr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            non_target = y != TARGET_CLASS
            if not non_target.any():
                continue

            with torch.no_grad():
                logits_clean = surrogate(normalize_cifar10(x))

            p1, m1, p2, m2 = trig_module.get_tensors()
            x_t1 = apply_t1(x, p1, m1)
            x_t12 = apply_t12(x[non_target], p1, m1, p2, m2)
            x_t2 = apply_t2(x, p2, m2)

            y_t = torch.full(
                (int(non_target.sum().item()),), TARGET_CLASS, device=device, dtype=torch.long
            )
            l_unt = bounded_untargeted_loss(
                surrogate(normalize_cifar10(x_t1)), y, margin=cfg.l12p_unt_margin
            )
            l_12 = F.cross_entropy(surrogate(normalize_cifar10(x_t12)), y_t)
            l_2 = t2_preservation_loss(
                surrogate(normalize_cifar10(x_t2)), logits_clean, y, kl_weight=0.5
            )
            l_reg = trig_module.regularization_loss(
                area_reg=cfg.l12p_area_reg,
                nondeg_reg=cfg.l12p_nondeg_reg,
                min_group_pixels=cfg.l12p_min_group_pixels,
            )

            loss = (
                cfg.l12p_lambda_1 * l_unt
                + cfg.l12p_lambda_12 * l_12
                + cfg.l12p_lambda_2 * l_2
                + l_reg
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            trig_module.project_()

            loss_sum += float(loss.item())
            n_steps += 1
        sched.step()
        loss_curve.append(loss_sum / max(n_steps, 1))
        if epoch in (1, 5, 10, 15, 20, cfg.l12p_epochs):
            print(
                f"[SURR-L12] Epoch {epoch:02d}/{cfg.l12p_epochs} | "
                f"obj={loss_curve[-1]:.4f} | masks={trig_module.to_spec().mask_stats()}"
            )

    learned_spec = trig_module.to_spec()
    surr_eval_ds = CleanCIFAR10Subset(
        base_train, indices=splits.surrogate_indices[:2000], augment=False, normalize=False
    )
    surr_eval_loader = DataLoader(surr_eval_ds, batch_size=256, shuffle=False)
    surr_metrics = evaluate_composite_backdoor(surrogate, surr_eval_loader, learned_spec, device)

    meta: Dict[str, object] = {
        "method": "surrogate_l12_p",
        "epochs": cfg.l12p_epochs,
        "loss_curve": loss_curve,
        "surrogate_pool_metrics": surr_metrics,
        "mask_stats": learned_spec.mask_stats(),
        "elapsed_sec": time.time() - t0,
    }
    save_trigger_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"triggers": learned_spec.state_dict(), "meta": meta}, str(save_trigger_path))
    return learned_spec, meta
