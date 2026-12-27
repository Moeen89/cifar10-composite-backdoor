#!/usr/bin/env python3
"""Dual-GPU (2x T4) parallel orchestrator for the complete assignment pipeline.

Schedules all 12 training runs, 1 surrogate run, 2 surrogate trigger optimizations,
Clean learned-trigger evaluation, 3 Neural Cleanse audits, and figure/table export
in dependency-aware waves across multiple GPUs (e.g., Kaggle GPU T4 x2) using
isolated subprocesses with ``CUDA_VISIBLE_DEVICES`` for single-GPU determinism
and near-2x linear speedup.

Example:
    python scripts/run_all_parallel.py --gpus 0 1 --skip-existing
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.config import default_paths
from src.data import get_base_cifar10


JobSpec = Tuple[str, List[str], Path]


def _run_wave(
    wave_name: str,
    jobs: List[JobSpec],
    gpu_ids: List[Optional[int]],
    skip_existing: bool,
) -> None:
    """Execute a wave of independent CLI jobs concurrently across ``gpu_ids``.

    Args:
        wave_name: Human-readable label for progress logging.
        jobs: List of ``(label, argv, completion_marker_path)`` specifications.
        gpu_ids: Available CUDA device indices (or ``[None]`` for CPU fallback).
        skip_existing: If True, skip any job whose marker file already exists.
    """
    pending: List[JobSpec] = []
    for label, cmd, marker in jobs:
        if skip_existing and marker.exists():
            print(f"[{wave_name}] SKIP {label} (found {marker.name})")
            continue
        pending.append((label, cmd, marker))

    if not pending:
        print(f"[{wave_name}] All jobs already complete.")
        return

    print(
        f"\n{'='*72}\n[{wave_name}] Launching {len(pending)} job(s) across "
        f"{len(gpu_ids)} worker slot(s): {gpu_ids}\n{'='*72}"
    )

    queue = list(pending)
    running: Dict[int, Tuple[str, subprocess.Popen, float, Path]] = {}
    free_slots = list(range(len(gpu_ids)))

    def _launch_next(slot_idx: int) -> None:
        """Pop the next queued job and launch it pinned to ``gpu_ids[slot_idx]``."""
        label, cmd, _marker = queue.pop(0)
        gpu_id = gpu_ids[slot_idx]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        full_cmd = list(cmd)
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            full_cmd.extend(["--device", "cuda:0"])
            dev_tag = f"GPU {gpu_id}"
        else:
            full_cmd.extend(["--device", "cpu"])
            dev_tag = "CPU"

        log_path = REPO_ROOT / "results" / "logs" / f"{label.replace(':', '_')}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = open(log_path, "w", encoding="utf-8")
        print(f"  -> START {label:<20s} on {dev_tag} (log: {log_path.relative_to(REPO_ROOT)})")
        proc = subprocess.Popen(
            full_cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        running[slot_idx] = (label, proc, time.time(), log_path)
        # Keep file handle attached to proc so it closes cleanly when finished
        proc._log_handle = log_f  # type: ignore[attr-defined]

    last_heartbeat = time.time()
    while queue or running:
        while queue and free_slots:
            slot = free_slots.pop(0)
            _launch_next(slot)

        time.sleep(2.0)
        if time.time() - last_heartbeat >= 30.0 and running:
            status_parts = []
            for _, (lbl, _, ts, lp) in sorted(running.items()):
                last_line = ""
                if lp.exists():
                    lines = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                    if lines:
                        last_line = f" -> {lines[-1]}"
                status_parts.append(f"{lbl} ({time.time() - ts:.0f}s){last_line}")
            print(f"  .. running ({len(queue)} queued):\n     " + "\n     ".join(status_parts), flush=True)
            last_heartbeat = time.time()
        finished_slots: List[int] = []
        for slot, (label, proc, t_start, log_path) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                proc._log_handle.close()  # type: ignore[attr-defined]
                elapsed = time.time() - t_start
                if rc != 0:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                    # Terminate sibling jobs on failure
                    for _, (_, other_p, _, _) in running.items():
                        if other_p is not proc and other_p.poll() is None:
                            other_p.terminate()
                    raise RuntimeError(
                        f"Job '{label}' failed (exit {rc}) after {elapsed:.1f}s.\n"
                        f"--- Last log lines ({log_path}) ---\n{tail}"
                    )
                print(f"  <- DONE  {label:<20s} in {elapsed:.1f}s")
                finished_slots.append(slot)

        for slot in finished_slots:
            del running[slot]
            free_slots.append(slot)


def parse_args() -> argparse.Namespace:
    """Parse orchestrator arguments."""
    parser = argparse.ArgumentParser(description="Run all assignment experiments across 1--2 GPUs.")
    parser.add_argument(
        "--gpus",
        type=int,
        nargs="*",
        default=None,
        help="GPU IDs to use (e.g., --gpus 0 1). Auto-detects all CUDA devices if omitted.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip jobs whose output JSON marker already exists in results/.",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    """Run all waves and build figures/tables at the end."""
    t_all = time.time()
    args = parse_args()
    paths = default_paths(REPO_ROOT)
    res_dir = paths["results"]
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-download CIFAR-10 synchronously once to prevent parallel race conditions
    print("Ensuring CIFAR-10 dataset is downloaded...")
    get_base_cifar10(paths["data"], download=True)

    # 2. Detect GPU worker slots
    if args.gpus is not None and len(args.gpus) > 0:
        gpu_ids: List[Optional[int]] = list(args.gpus)
    else:
        n_cuda = torch.cuda.device_count()
        gpu_ids = list(range(n_cuda)) if n_cuda > 0 else [None]

    py = sys.executable
    exp_script = str(REPO_ROOT / "scripts" / "run_experiment.py")
    nc_script = str(REPO_ROOT / "scripts" / "run_neural_cleanse.py")
    nw = str(args.num_workers)

    def exp_job(model: str, marker_name: Optional[str] = None) -> JobSpec:
        """Build a ``JobSpec`` for ``scripts/run_experiment.py --model <model>``."""
        m_file = res_dir / (marker_name if marker_name else f"run_{model}.json")
        return (model, [py, exp_script, "--model", model, "--num-workers", nw], m_file)

    def nc_job(model: str) -> JobSpec:
        """Build a ``JobSpec`` for ``scripts/run_neural_cleanse.py --model <model>``."""
        return (
            f"nc:{model}",
            [py, nc_script, "--model", model, "--num-workers", nw],
            res_dir / f"nc_{model}.json",
        )

    # Wave 1: Part A runs + Surrogate (6 independent runs)
    wave1 = [
        exp_job("clean"),
        exp_job("surrogate"),
        exp_job("p3_1"),
        exp_job("p3_2"),
        exp_job("p3_5"),
        exp_job("p2_5"),
    ]
    _run_wave("Wave 1: Part A & Surrogate", wave1, gpu_ids, args.skip_existing)

    # Wave 2: Part B/C/D training-control runs + surrogate trigger optimizations
    wave2 = [
        exp_job("t_bnd"),
        exp_job("t_ce"),
        exp_job("l2_t"),
        exp_job("l12_t"),
        exp_job("opt_l2_p", "opt_l2_p.json"),
        exp_job("opt_l12_p", "opt_l12_p.json"),
    ]
    _run_wave("Wave 2: Training Control & Surrogate Trigger Opt", wave2, gpu_ids, args.skip_existing)

    # Wave 3: Surrogate-poisoned victim models + Clean evaluation on learned p2
    wave3 = [
        exp_job("l2_p_1"),
        exp_job("l2_p_5"),
        exp_job("l12_p_5"),
        exp_job("eval_clean_learned", "clean_learned_evals.json"),
    ]
    _run_wave("Wave 3: Surrogate-Poisoned Victims & Clean Eval", wave3, gpu_ids, args.skip_existing)

    # Wave 4: Neural Cleanse on Clean, T-bnd, L12-T (clean validation set)
    wave4 = [nc_job("clean"), nc_job("t_bnd"), nc_job("l12_t")]
    _run_wave("Wave 4: Neural Cleanse Auditing", wave4, gpu_ids, args.skip_existing)

    # Wave 5: Aggregate JSONs, generate all figures and LaTeX tables/macros
    print("\n[Wave 5] Generating all figures, LaTeX tables, and empirical summary...")
    subprocess.run(
        [py, str(REPO_ROOT / "scripts" / "generate_figures_and_tables.py"), "--target", "all"],
        cwd=str(REPO_ROOT),
        check=True,
    )
    print(f"\nALL EXPERIMENTS & ASSETS COMPLETED in {(time.time() - t_all)/60.0:.2f} minutes.")


if __name__ == "__main__":
    main()
