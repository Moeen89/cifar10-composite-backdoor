#!/usr/bin/env python3
"""CLI runner for Neural Cleanse (Part D.2) on Clean, T-bnd, and L12-T.

Examples:
    python scripts/run_neural_cleanse.py --model clean --device cuda:0
    python scripts/run_neural_cleanse.py --model all --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.config import NeuralCleanseConfig, default_paths
from src.neural_cleanse import run_neural_cleanse_on_checkpoint


MODEL_LABELS = {
    "clean": "Clean",
    "t_bnd": "T-bnd",
    "l12_t": "L12-T",
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Neural Cleanse auditing."""
    parser = argparse.ArgumentParser(description="Run Neural Cleanse on audited checkpoints.")
    parser.add_argument(
        "--model", type=str, default="all", choices=("clean", "t_bnd", "l12_t", "all")
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--root", type=str, default=str(REPO_ROOT))
    return parser.parse_args()


def main() -> None:
    """Execute Neural Cleanse using the shared validation-set protocol."""
    args = parse_args()
    paths = default_paths(args.root)
    device = torch.device(args.device)
    cfg = NeuralCleanseConfig()

    targets = list(MODEL_LABELS.keys()) if args.model == "all" else [args.model]
    for key in targets:
        summary = run_neural_cleanse_on_checkpoint(
            model_name=MODEL_LABELS[key],
            checkpoint_path=paths["checkpoints"] / f"{key}.pt",
            data_dir=paths["data"],
            save_path=paths["results"] / f"nc_{key}.pt",
            device=device,
            cfg=cfg,
            num_workers=args.num_workers,
        )
        json_path = paths["results"] / f"nc_{key}.json"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
