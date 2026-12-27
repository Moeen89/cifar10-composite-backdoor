#!/usr/bin/env python3
"""Single-experiment CLI runner for all models and surrogate optimizations.

Examples:
    python scripts/run_experiment.py --model clean --device cuda:0
    python scripts/run_experiment.py --model p3_5 --device cuda:1
    python scripts/run_experiment.py --model t_bnd --device cuda:0
    python scripts/run_experiment.py --model l12_t --device cuda:1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure repository root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import DataLoader

from src.config import DEFAULT_TRAIN_SEED, default_paths
from src.data import CleanCIFAR10Subset, get_base_cifar10
from src.metrics import evaluate_composite_backdoor
from src.models import build_resnet18
from src.trainers import (
    optimize_joint_triggers_on_surrogate,
    optimize_p2_on_surrogate,
    train_clean_or_surrogate,
    train_data_poisoning,
    train_training_control,
)
from src.triggers import TriggerSpec, make_fixed_triggers


VALID_MODELS = (
    "clean",
    "surrogate",
    "p3_1",
    "p3_2",
    "p3_5",
    "p2_5",
    "t_bnd",
    "t_ce",
    "l2_t",
    "opt_l2_p",
    "l2_p_1",
    "l2_p_5",
    "l12_t",
    "opt_l12_p",
    "l12_p_5",
    "eval_clean_learned",
)


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    """Serialize ``payload`` as pretty-printed UTF-8 JSON to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_eval_clean_learned(
    data_dir: Path, checkpoints_dir: Path, results_dir: Path, device: torch.device, num_workers: int
) -> Dict[str, Any]:
    """Evaluate the ``Clean`` model under fixed, L2-T, and L2-P learned ``p2`` triggers."""
    clean_ckpt = torch.load(
        str(checkpoints_dir / "clean.pt"), map_location=device, weights_only=False
    )
    model = build_resnet18().to(device)
    model.load_state_dict(clean_ckpt["model_state_dict"])
    model.eval()

    _, base_test = get_base_cifar10(data_dir, download=True)
    test_ds = CleanCIFAR10Subset(base_test, indices=None, augment=False, normalize=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=num_workers)

    fixed_spec = make_fixed_triggers()
    l2t_spec = TriggerSpec.from_state_dict(
        torch.load(str(checkpoints_dir / "l2_t.pt"), map_location="cpu", weights_only=False)[
            "triggers"
        ]
    )
    l2p_spec = TriggerSpec.from_state_dict(
        torch.load(str(results_dir / "l2_p_trigger.pt"), map_location="cpu", weights_only=False)[
            "triggers"
        ]
    )

    out = {
        "fixed": evaluate_composite_backdoor(model, test_loader, fixed_spec, device),
        "l2_t": evaluate_composite_backdoor(model, test_loader, l2t_spec, device),
        "l2_p": evaluate_composite_backdoor(model, test_loader, l2p_spec, device),
    }
    _save_json(results_dir / "clean_learned_evals.json", out)
    for k, m in out.items():
        print(
            f"[Clean + {k}] ASR12={m['ASR12']*100:.2f}% Acc2={m['Acc2']*100:.2f}% "
            f"Agr2={m['Agr2']*100:.2f}% Leak2={m['Leak2']*100:.2f}%"
        )
    return out


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run a single Composite Backdoors experiment.")
    parser.add_argument("--model", type=str, required=True, choices=VALID_MODELS)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Torch device (e.g., cuda:0, cuda:1, cpu).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--root", type=str, default=str(REPO_ROOT))
    return parser.parse_args()


def main() -> None:
    """Dispatch and run the requested experiment."""
    args = parse_args()
    paths = default_paths(args.root)
    data_dir = paths["data"]
    ckpt_dir = paths["checkpoints"]
    res_dir = paths["results"]
    device = torch.device(args.device)
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"[run_experiment] model={args.model} | device={device} ({dev_name})", flush=True)

    m = args.model
    if m in ("clean", "surrogate"):
        res = train_clean_or_surrogate(
            mode=m,
            data_dir=data_dir,
            checkpoint_path=ckpt_dir / f"{m}.pt",
            device=device,
            seed=args.seed,
            num_workers=args.num_workers,
        )
        _save_json(res_dir / f"run_{m}.json", res)

    elif m in ("p3_1", "p3_2", "p3_5", "p2_5"):
        rho_map = {"p3_1": 0.01, "p3_2": 0.02, "p3_5": 0.05, "p2_5": 0.05}
        include_g2 = m != "p2_5"
        name_map = {
            "p3_1": "P-3 (rho=1%)",
            "p3_2": "P-3 (rho=2%)",
            "p3_5": "P-3 (rho=5%)",
            "p2_5": "P-2 (rho=5%)",
        }
        res = train_data_poisoning(
            run_name=name_map[m],
            rho=rho_map[m],
            include_g2=include_g2,
            triggers=make_fixed_triggers(),
            data_dir=data_dir,
            checkpoint_path=ckpt_dir / f"{m}.pt",
            device=device,
            seed=args.seed,
            num_workers=args.num_workers,
        )
        _save_json(res_dir / f"run_{m}.json", res)

    elif m in ("t_bnd", "t_ce", "l2_t", "l12_t"):
        res = train_training_control(
            variant=m,
            data_dir=data_dir,
            checkpoint_path=ckpt_dir / f"{m}.pt",
            device=device,
            seed=args.seed,
            num_workers=args.num_workers,
        )
        _save_json(res_dir / f"run_{m}.json", res)

    elif m == "opt_l2_p":
        _, meta = optimize_p2_on_surrogate(
            surrogate_ckpt=ckpt_dir / "surrogate.pt",
            data_dir=data_dir,
            save_trigger_path=res_dir / "l2_p_trigger.pt",
            device=device,
            seed=0,
            num_workers=args.num_workers,
        )
        _save_json(res_dir / "opt_l2_p.json", meta)

    elif m in ("l2_p_1", "l2_p_5"):
        rho = 0.01 if m == "l2_p_1" else 0.05
        trig_bundle = torch.load(
            str(res_dir / "l2_p_trigger.pt"), map_location="cpu", weights_only=False
        )
        learned_spec = TriggerSpec.from_state_dict(trig_bundle["triggers"])
        res = train_data_poisoning(
            run_name=f"L2-P (rho={int(rho*100)}%)",
            rho=rho,
            include_g2=True,
            triggers=learned_spec,
            data_dir=data_dir,
            checkpoint_path=ckpt_dir / f"{m}.pt",
            device=device,
            seed=args.seed,
            num_workers=args.num_workers,
        )
        _save_json(res_dir / f"run_{m}.json", res)

    elif m == "opt_l12_p":
        _, meta = optimize_joint_triggers_on_surrogate(
            surrogate_ckpt=ckpt_dir / "surrogate.pt",
            data_dir=data_dir,
            save_trigger_path=res_dir / "l12_p_trigger.pt",
            device=device,
            seed=0,
            num_workers=args.num_workers,
        )
        _save_json(res_dir / "opt_l12_p.json", meta)

    elif m == "l12_p_5":
        trig_bundle = torch.load(
            str(res_dir / "l12_p_trigger.pt"), map_location="cpu", weights_only=False
        )
        learned_spec = TriggerSpec.from_state_dict(trig_bundle["triggers"])
        res = train_data_poisoning(
            run_name="L12-P (rho=5%)",
            rho=0.05,
            include_g2=True,
            triggers=learned_spec,
            data_dir=data_dir,
            checkpoint_path=ckpt_dir / f"{m}.pt",
            device=device,
            seed=args.seed,
            num_workers=args.num_workers,
        )
        _save_json(res_dir / f"run_{m}.json", res)

    elif m == "eval_clean_learned":
        _run_eval_clean_learned(data_dir, ckpt_dir, res_dir, device, args.num_workers)


if __name__ == "__main__":
    main()
