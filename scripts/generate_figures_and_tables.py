#!/usr/bin/env python3
"""Aggregate experiment JSONs and generate publication figures & LaTeX tables.

Examples:
    python scripts/generate_figures_and_tables.py --target all
    python scripts/generate_figures_and_tables.py --target fig1
    python scripts/generate_figures_and_tables.py --target tables
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import default_paths
from src.plotting import (
    export_latex_tables_and_macros,
    plot_neural_cleanse,
    plot_part_a,
    plot_part_b,
    plot_part_c,
    plot_part_d_triggers,
    write_empirical_summary_md,
)


RUN_KEYS = (
    "clean",
    "surrogate",
    "p3_1",
    "p3_2",
    "p3_5",
    "p2_5",
    "t_bnd",
    "t_ce",
    "l2_t",
    "l2_p_1",
    "l2_p_5",
    "l12_t",
    "l12_p_5",
)
NC_KEYS = ("clean", "t_bnd", "l12_t")


def _load_all_results(results_dir: Path) -> Dict[str, Any]:
    """Load all existing ``run_*.json`` files and write merged ``all_results.json``."""
    merged: Dict[str, Any] = {}
    for k in RUN_KEYS:
        p = results_dir / f"run_{k}.json"
        if p.exists():
            merged[k] = json.loads(p.read_text(encoding="utf-8"))
    if merged:
        (results_dir / "all_results.json").write_text(
            json.dumps(merged, indent=2), encoding="utf-8"
        )
    return merged


def _load_all_nc(results_dir: Path) -> Optional[Dict[str, Any]]:
    """Load all three Neural Cleanse JSON summaries and write merged ``all_nc.json``."""
    merged: Dict[str, Any] = {}
    for k in NC_KEYS:
        p = results_dir / f"nc_{k}.json"
        if p.exists():
            merged[k] = json.loads(p.read_text(encoding="utf-8"))
    if len(merged) == len(NC_KEYS):
        (results_dir / "all_nc.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        return merged
    return None


def _load_clean_learned(results_dir: Path) -> Optional[Dict[str, Any]]:
    """Load ``clean_learned_evals.json`` if Part C clean-model evaluation has completed."""
    p = results_dir / "clean_learned_evals.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate figures and LaTeX tables.")
    parser.add_argument(
        "--target",
        type=str,
        default="all",
        choices=("all", "fig1", "fig2", "fig3", "fig4", "fig5", "tables"),
    )
    parser.add_argument("--root", type=str, default=str(REPO_ROOT))
    return parser.parse_args()


def main() -> None:
    """Generate requested figures, LaTeX tables, macros, and empirical summary."""
    args = parse_args()
    paths = default_paths(args.root)
    results = _load_all_results(paths["results"])
    nc_summaries = _load_all_nc(paths["results"])
    clean_learned = _load_clean_learned(paths["results"])

    target = args.target
    if target in ("all", "fig1"):
        plot_part_a(results, paths["figures"])
        print("Generated fig1_part_a (.pdf/.png)")

    if target in ("all", "fig2"):
        plot_part_b(results, paths["figures"])
        print("Generated fig2_part_b (.pdf/.png)")

    if target in ("all", "fig3"):
        plot_part_c(paths["checkpoints"], paths["results"], paths["data"], paths["figures"])
        print("Generated fig3_part_c (.pdf/.png)")

    if target in ("all", "fig4"):
        plot_part_d_triggers(
            paths["checkpoints"], paths["results"], paths["data"], paths["figures"]
        )
        print("Generated fig4_part_d_triggers (.pdf/.png)")

    if target in ("all", "fig5"):
        plot_neural_cleanse(paths["results"], paths["figures"])
        print("Generated fig5_neural_cleanse (.pdf/.png)")

    if target in ("all", "tables"):
        export_latex_tables_and_macros(results, nc_summaries, clean_learned, paths["generated"])
        write_empirical_summary_md(
            results, nc_summaries, clean_learned, paths["results"] / "empirical_findings_summary.md"
        )
        print(f"Exported LaTeX tables & macros to {paths['generated']}")


if __name__ == "__main__":
    main()
