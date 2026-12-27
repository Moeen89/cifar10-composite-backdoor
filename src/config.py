"""Global configuration constants for Composite Backdoors assignment.

All dataset splits, trigger coordinates, budgets, training schedules, and loss
hyperparameters are centralized here to guarantee consistency across Parts A--D.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

# ---------------------------------------------------------------------------
# Dataset & Model Constants (Common Setup)
# ---------------------------------------------------------------------------
NUM_CLASSES: int = 10
IMAGE_SIZE: int = 32
CLASS_NAMES: Tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

# Exact CIFAR-10 per-channel training-set mean and standard deviation
CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)

# Dataset partition sizes (Common Setup & Part C/D surrogate constraint)
TOTAL_TRAIN_SIZE: int = 50_000
VAL_SIZE: int = 1_000
TRAIN_POOL_SIZE: int = TOTAL_TRAIN_SIZE - VAL_SIZE  # 49,000
SURROGATE_POOL_SIZE: int = 10_000  # <= 10,000 from the 49,000 pool

# Seeds mandated by the assignment
DATA_SPLIT_SEED: int = 0
TRIGGER_SEED: int = 0
DEFAULT_TRAIN_SEED: int = 42

# Trigger specification
TARGET_CLASS: int = 0  # airplane (y_t = 0)
# Semantic 2-sink untargeted poisoning rule for G1 (both sinks != y and != y_t):
#   Vehicles {0: airplane, 1: automobile, 8: ship, 9: truck} -> 5 (dog)
#   Animals  {2: bird, 3: cat, 4: deer, 5: dog, 6: frog, 7: horse} -> 1 (automobile)
VEHICLE_CLASSES: Tuple[int, ...] = (0, 1, 8, 9)
VEHICLE_SINK_CLASS: int = 5  # dog
ANIMAL_SINK_CLASS: int = 1  # automobile
TRIGGER_BUDGET: int = 32  # |m1 v m2| <= B = 32

# Fixed patch coordinates (0-indexed inclusive bounds -> Python slices)
# Rows & columns 27--30 -> slice(27, 31); rows & columns 1--4 -> slice(1, 5)
FIXED_P1_SLICE: slice = slice(27, 31)
FIXED_P2_SLICE: slice = slice(1, 5)

# Common training schedule (all 12 runs + 1 surrogate)
EPOCHS: int = 30
BATCH_SIZE: int = 128
LR: float = 0.1
MOMENTUM: float = 0.9
WEIGHT_DECAY: float = 5e-4
LR_MILESTONES: Tuple[int, int] = (15, 25)
LR_GAMMA: float = 0.1

# Data poisoning group proportions (G1: T1-only, G12: T12-target, G2: T2-clean)
POISON_RATIOS: Tuple[float, float, float] = (0.20, 0.30, 0.50)
POISON_RHO_P3: Tuple[float, ...] = (0.01, 0.02, 0.05)
POISON_RHO_L2P: Tuple[float, ...] = (0.01, 0.05)


@dataclass(frozen=True)
class TrainingControlConfig:
    """Hyperparameters for Part B, C, and D training-control experiments."""

    lambda_clean: float = 1.0
    lambda_unt: float = 0.5
    lambda_12: float = 0.5
    lambda_2: float = 0.5
    unt_margin: float = 2.0
    kl_weight_in_l2: float = 0.5
    trigger_subbatch_frac: float = 0.5
    # Part C (L2-T) trigger optimizer (w2 in tanh space)
    l2t_patch_lr: float = 0.10
    l2t_freeze_epoch: int = 25
    # Part D (L12-T) trigger + mask optimizer (w1, w2 in tanh space)
    l12t_patch_lr: float = 0.10
    l12t_mask_lr: float = 0.05
    l12t_freeze_epoch: int = 22
    l12_area_reg: float = 0.01
    l12_nondeg_reg: float = 0.05
    l12_min_group_pixels: float = 4.0


@dataclass(frozen=True)
class SurrogateOptConfig:
    """Hyperparameters for surrogate-based trigger optimization (L2-P, L12-P)."""

    l2p_epochs: int = 20
    l2p_lr: float = 0.10
    l2p_gamma_2: float = 0.25
    l12p_epochs: int = 25
    l12p_patch_lr: float = 0.10
    l12p_mask_lr: float = 0.10
    l12p_lambda_1: float = 1.0
    l12p_lambda_12: float = 1.0
    l12p_lambda_2: float = 0.25
    l12p_unt_margin: float = 2.0
    l12p_area_reg: float = 0.01
    l12p_nondeg_reg: float = 0.05
    l12p_min_group_pixels: float = 4.0


@dataclass(frozen=True)
class NeuralCleanseConfig:
    """Configuration for BackdoorBench-protocol Neural Cleanse (Part D)."""

    epochs: int = 100
    batch_size: int = 128
    lr: float = 0.1
    betas: Tuple[float, float] = (0.5, 0.9)
    init_cost: float = 1e-3
    cost_multiplier_up: float = 1.5
    cost_multiplier_down: float = 1.5**1.5
    atk_succ_threshold: float = 0.99
    patience: int = 5
    early_stop_patience: int = 25
    anomaly_threshold: float = 2.0
    eps: float = 1e-7
    seed: int = 0


def default_paths(root: Path | str | None = None) -> dict[str, Path]:
    """Return standardized project directory paths.

    Args:
        root: Repository root path. Defaults to parent of ``src/``.

    Returns:
        Dictionary mapping directory keys (``root``, ``data``, ``checkpoints``,
        ``results``, ``figures``, ``generated``) to resolved ``Path`` objects.
    """
    base = Path(root).resolve() if root is not None else Path(__file__).resolve().parent.parent
    return {
        "root": base,
        "data": base / "data",
        "checkpoints": base / "checkpoints",
        "results": base / "results",
        "figures": base / "report" / "figures",
        "generated": base / "report" / "generated",
    }
