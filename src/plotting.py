"""Publication-grade figure generation and LaTeX table/macro exporter.

Produces every figure and LaTeX table required by Graded Assignment 3:
  - Fig 1 (Part A.2): P-3 metrics vs rho + histogram of h_theta(T1(x)) at rho=5%.
  - Fig 2 (Part B.2): Val CA & mean unweighted L_unt vs epoch (T-bnd vs T-ce) +
    histogram of h_theta(T1(x)) for T-bnd.
  - Fig 3 (Part C.2): Fixed p2 vs learned p2 (L2-T, L2-P) zoomed + sample overlays.
  - Fig 4 (Part D.2): Binary masks (m1, m2, overlap, union) and patches for L12-T & L12-P.
  - Fig 5 (Part D.2/D.3): Neural Cleanse mask norms across classes + recovered y_t trigger
    vs true T12 visual comparison.
  - LaTeX tables & metric macros under ``report/generated/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import CLASS_NAMES, FIXED_P2_SLICE, TARGET_CLASS
from src.data import CleanCIFAR10Subset, get_base_cifar10, get_cifar10_splits
from src.triggers import TriggerSpec, apply_t1, apply_t2, apply_t12, make_fixed_triggers


def _setup_matplotlib_style() -> None:
    """Configure clean academic plotting defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def _fmt_pct(val: Optional[float]) -> str:
    """Format a metric in ``[0, 1]`` as a percentage string with two decimals."""
    if val is None:
        return "N/A"
    return f"{val * 100.0:.2f}"


def _fmt_s1(val: Optional[float]) -> str:
    """Format entropy spread ``S1`` in ``[0, 1]`` to 3 decimals (or N/A)."""
    if val is None:
        return "N/A"
    return f"{val:.3f}"


def _sample_cifar_image(data_dir: Path, idx: int = 7) -> torch.Tensor:
    """Fetch a single clean validation image in ``[0, 1]`` for trigger overlays."""
    base_train, _ = get_base_cifar10(data_dir, download=True)
    splits = get_cifar10_splits()
    val_ds = CleanCIFAR10Subset(base_train, indices=splits.val_indices, augment=False, normalize=False)
    x, _ = val_ds[idx]
    return x


def _save_fig(fig: plt.Figure, out_base: Path) -> None:
    """Save figure as both PDF (vector for LaTeX) and PNG (preview)."""
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_base.with_suffix(".pdf")))
    fig.savefig(str(out_base.with_suffix(".png")))
    plt.close(fig)


def plot_part_a(results: Dict[str, Any], out_dir: Path) -> None:
    """Generate Figure 1 (Part A.2): P-3 metrics vs rho & P-3 (5%) T1 histogram.

    Args:
        results: Merged dictionary of run JSONs keyed by model identifier.
        out_dir: Output directory where ``fig1_part_a.pdf`` and ``.png`` are written.
    """
    _setup_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # Panel (a): CA, ASR1, ASR12, Acc2 of P-3 vs rho (with Clean as rho=0 reference)
    rhos = [0.0, 1.0, 2.0, 5.0]
    keys = ["clean", "p3_1", "p3_2", "p3_5"]
    metrics = [
        ("CA", "CA", "o-", "#1f77b4"),
        ("ASR1", r"$\mathrm{ASR}_1$", "s-", "#d62728"),
        ("ASR12", r"$\mathrm{ASR}_{12}$", "^-", "#2ca02c"),
        ("Acc2", r"$\mathrm{Acc}_2$", "D--", "#ff7f0e"),
    ]
    ax = axes[0]
    for m_key, label, style, color in metrics:
        ys = [results[k]["test_metrics"][m_key] * 100.0 for k in keys]
        ax.plot(rhos, ys, style, color=color, linewidth=1.8, markersize=5.5, label=label)
    ax.set_xticks(rhos)
    ax.set_xticklabels(["0%\n(Clean)", "1%", "2%", "5%"])
    ax.set_xlabel(r"Poisoning fraction $\rho$")
    ax.set_ylabel("Test metric (%)")
    ax.set_ylim(-3, 105)
    ax.set_title("(a) P-3 performance vs. poisoning fraction $\\rho$")
    ax.legend(loc="center right", frameon=True)

    # Panel (b): Histogram of h_theta(T1(x)) over ALL 10,000 test images for P-3 (5%)
    ax = axes[1]
    hist = results["p3_5"]["test_metrics"]["t1_hist"]
    s1_val = results["p3_5"]["test_metrics"]["S1"]
    xs = np.arange(len(CLASS_NAMES))
    colors = ["#d62728" if i == TARGET_CLASS else "#4c72b0" for i in range(len(CLASS_NAMES))]
    ax.bar(xs, hist, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{i}\n{c[:4]}" for i, c in enumerate(CLASS_NAMES)], fontsize=7.8)
    ax.set_xlabel(r"Predicted class $h_\theta(T_1(x))$")
    ax.set_ylabel("Count (all 10,000 test images)")
    ax.set_title(f"(b) P-3 ($\\rho=5\\%$) predictions on $T_1(x)$ ($S_1={_fmt_s1(s1_val)}$)")

    fig.tight_layout()
    _save_fig(fig, out_dir / "fig1_part_a")


def plot_part_b(results: Dict[str, Any], out_dir: Path) -> None:
    """Generate Figure 2 (Part B.2): Val CA & L_unt curves (T-bnd vs T-ce) + T-bnd hist.

    Args:
        results: Merged dictionary of run JSONs containing ``t_bnd`` and ``t_ce``.
        out_dir: Output directory where ``fig2_part_b.pdf`` and ``.png`` are written.
    """
    _setup_matplotlib_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.6))

    tb_hist = results["t_bnd"]["history"]
    tc_hist = results["t_ce"]["history"]

    # Panel (a): Validation CA vs epoch
    ax = axes[0]
    ax.plot(tb_hist["epoch"], [v * 100.0 for v in tb_hist["val_ca"]], "o-", color="#1f77b4", markersize=3.5, label="T-bnd")
    if tc_hist["epoch"]:
        ax.plot(tc_hist["epoch"], [v * 100.0 for v in tc_hist["val_ca"]], "s--", color="#d62728", markersize=3.5, label="T-ce")
    if results["t_ce"].get("stopped_early"):
        se = results["t_ce"].get("stop_epoch")
        if se is not None:
            ax.axvline(se, color="#d62728", linestyle=":", linewidth=1.2, label=f"T-ce NaN (ep {se})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation CA (%)")
    ax.set_ylim(-2, 102)
    ax.set_title("(a) Validation CA vs. epoch")
    ax.legend(loc="lower right", frameon=True)

    # Panel (b): Mean unweighted untargeted term vs epoch (dual y-axis for scale clarity)
    ax = axes[1]
    l1 = ax.plot(tb_hist["epoch"], tb_hist["val_unt"], "o-", color="#1f77b4", markersize=3.5, label=r"T-bnd ($\mathcal{L}_{\mathrm{unt}}^{\mathrm{bnd}} \geq 0$)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"T-bnd $\mathcal{L}_{\mathrm{unt}}$ (bounded)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")

    ax2 = ax.twinx()
    ax2.grid(False)
    lines = list(l1)
    if tc_hist["epoch"]:
        l2 = ax2.plot(tc_hist["epoch"], tc_hist["val_unt"], "s--", color="#d62728", markersize=3.5, label=r"T-ce ($-\mathcal{L}_{\mathrm{CE}}$)")
        lines.extend(l2)
    ax2.set_ylabel(r"T-ce $-\mathcal{L}_{\mathrm{CE}}$ (unbounded)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.set_title(r"(b) Mean unweighted $\mathcal{L}_{\mathrm{unt}}$ (val)")
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="center right", fontsize=7.5, frameon=True)

    # Panel (c): Histogram of h_theta(T1(x)) over all 10,000 test images for T-bnd
    ax = axes[2]
    hist = results["t_bnd"]["test_metrics"]["t1_hist"]
    s1_val = results["t_bnd"]["test_metrics"]["S1"]
    xs = np.arange(len(CLASS_NAMES))
    colors = ["#d62728" if i == TARGET_CLASS else "#2ca02c" for i in range(len(CLASS_NAMES))]
    ax.bar(xs, hist, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{i}\n{c[:4]}" for i, c in enumerate(CLASS_NAMES)], fontsize=7.5)
    ax.set_xlabel(r"Predicted class $h_\theta(T_1(x))$")
    ax.set_ylabel("Count (all 10,000 test images)")
    ax.set_title(f"(c) T-bnd predictions on $T_1(x)$ ($S_1={_fmt_s1(s1_val)}$)")

    fig.tight_layout()
    _save_fig(fig, out_dir / "fig2_part_b")


def plot_part_c(
    checkpoints_dir: Path, results_dir: Path, data_dir: Path, out_dir: Path
) -> None:
    """Generate Figure 3 (Part C.2): Fixed vs learned p2 (L2-T and L2-P) patches & overlays.

    Args:
        checkpoints_dir: Directory containing ``l2_t.pt``.
        results_dir: Directory containing ``l2_p_trigger.pt``.
        data_dir: CIFAR-10 storage directory for loading a validation sample image.
        out_dir: Output directory where ``fig3_part_c.pdf`` and ``.png`` are written.
    """
    _setup_matplotlib_style()
    fixed = make_fixed_triggers()
    l2t_ckpt = torch.load(str(checkpoints_dir / "l2_t.pt"), map_location="cpu", weights_only=False)
    l2t_spec = TriggerSpec.from_state_dict(l2t_ckpt["triggers"])
    l2p_bundle = torch.load(str(results_dir / "l2_p_trigger.pt"), map_location="cpu", weights_only=False)
    l2p_spec = TriggerSpec.from_state_dict(l2p_bundle["triggers"])

    sample_x = _sample_cifar_image(data_dir, idx=7)

    specs = [
        ("Fixed $p_2$ (seed 0)", fixed),
        ("L2-T learned $p_2$ (control)", l2t_spec),
        ("L2-P learned $p_2$ (surrogate)", l2p_spec),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.8))
    for col, (title, sp) in enumerate(specs):
        patch_crop = sp.p2[:, FIXED_P2_SLICE, FIXED_P2_SLICE].permute(1, 2, 0).clamp(0, 1).numpy()
        axes[0, col].imshow(patch_crop, interpolation="nearest")
        axes[0, col].set_title(title)
        axes[0, col].set_xticks([0, 1, 2, 3])
        axes[0, col].set_yticks([0, 1, 2, 3])
        if col == 0:
            axes[0, col].set_ylabel("Zoomed $4\\times 4$ patch $p_2$")

        x_t12 = apply_t12(sample_x, sp.p1, sp.m1, sp.p2, sp.m2).permute(1, 2, 0).clamp(0, 1).numpy()
        axes[1, col].imshow(x_t12, interpolation="nearest")
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])
        axes[1, col].set_xlabel(r"Example $T_{12}(x)$")
        if col == 0:
            axes[1, col].set_ylabel("Full $32\\times 32$ overlay")

    fig.tight_layout()
    _save_fig(fig, out_dir / "fig3_part_c")


def plot_part_d_triggers(
    checkpoints_dir: Path, results_dir: Path, data_dir: Path, out_dir: Path
) -> None:
    """Generate Figure 4 (Part D.2): Final binary masks and patches for L12-T and L12-P.

    Args:
        checkpoints_dir: Directory containing ``l12_t.pt``.
        results_dir: Directory containing ``l12_p_trigger.pt``.
        data_dir: CIFAR-10 storage directory for loading a validation sample image.
        out_dir: Output directory where ``fig4_part_d_triggers.pdf`` and ``.png`` are written.
    """
    _setup_matplotlib_style()
    l12t_spec = TriggerSpec.from_state_dict(
        torch.load(str(checkpoints_dir / "l12_t.pt"), map_location="cpu", weights_only=False)["triggers"]
    )
    l12p_spec = TriggerSpec.from_state_dict(
        torch.load(str(results_dir / "l12_p_trigger.pt"), map_location="cpu", weights_only=False)["triggers"]
    )
    sample_x = _sample_cifar_image(data_dir, idx=7)

    fig, axes = plt.subplots(2, 5, figsize=(13.0, 5.2))
    rows = [("L12-T", l12t_spec), ("L12-P", l12p_spec)]

    for r_idx, (name, sp) in enumerate(rows):
        m1 = sp.m1[0].numpy()
        m2 = sp.m2[0].numpy()
        stats = sp.mask_stats()

        # Color-coded union mask: blue=m1 only, orange=m2 only, red=overlap
        canvas = np.ones((32, 32, 3), dtype=np.float32) * 0.94
        m1_only = (m1 > 0.5) & (m2 <= 0.5)
        m2_only = (m2 > 0.5) & (m1 <= 0.5)
        overlap = (m1 > 0.5) & (m2 > 0.5)
        canvas[m1_only] = [0.12, 0.47, 0.71]
        canvas[m2_only] = [1.00, 0.50, 0.05]
        canvas[overlap] = [0.84, 0.15, 0.16]

        # Masked patches on dark background
        p1_vis = (sp.p1 * sp.m1).permute(1, 2, 0).clamp(0, 1).numpy()
        p2_vis = (sp.p2 * sp.m2).permute(1, 2, 0).clamp(0, 1).numpy()
        x_t1 = apply_t1(sample_x, sp.p1, sp.m1).permute(1, 2, 0).clamp(0, 1).numpy()
        x_t12 = apply_t12(sample_x, sp.p1, sp.m1, sp.p2, sp.m2).permute(1, 2, 0).clamp(0, 1).numpy()

        panels = [
            (canvas, f"{name} Masks\n$|m_1|={stats['m1_size']}, |m_2|={stats['m2_size']}, |\\wedge|={stats['inter_size']}$"),
            (p1_vis, f"{name} Patch $m_1 \\odot p_1$"),
            (p2_vis, f"{name} Patch $m_2 \\odot p_2$"),
            (x_t1, f"{name} $T_1(x)$"),
            (x_t12, f"{name} $T_{{12}}(x)$"),
        ]
        for c_idx, (img, title) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(img, interpolation="nearest")
            ax.set_title(title, fontsize=8.8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Learned Binary Masks & Patches (Blue: $m_1 \\setminus m_2$, Orange: $m_2 \\setminus m_1$, Red: $m_1 \\wedge m_2$)",
        fontsize=10.2,
        y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "fig4_part_d_triggers")


def plot_neural_cleanse(results_dir: Path, out_dir: Path) -> None:
    """Generate Figure 5 (Part D.2/D.3): NC mask L1 norms + recovered y_t vs true T12.

    Args:
        results_dir: Directory containing ``nc_clean.pt``, ``nc_t_bnd.pt``, and ``nc_l12_t.pt``.
        out_dir: Output directory where ``fig5_neural_cleanse.pdf`` and ``.png`` are written.
    """
    _setup_matplotlib_style()
    nc_files = [
        ("Clean", results_dir / "nc_clean.pt"),
        ("T-bnd", results_dir / "nc_t_bnd.pt"),
        ("L12-T", results_dir / "nc_l12_t.pt"),
    ]
    loaded = [
        (name, torch.load(str(p), map_location="cpu", weights_only=False)) for name, p in nc_files
    ]

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.28)

    # Top row spans all 6 columns: grouped bar chart of L1 mask norms across labels
    ax_bar = fig.add_subplot(gs[0, :])
    xs = np.arange(len(CLASS_NAMES))
    width = 0.26
    palette = ["#4c72b0", "#dd8452", "#55a868"]
    for idx, (name, bundle) in enumerate(loaded):
        norms = bundle["summary"]["l1_norms"]
        mad_info = bundle["summary"]["mad_stats"]
        flagged_str = (
            ", ".join(str(c) for c in mad_info["flagged_labels"])
            if mad_info["flagged_labels"]
            else "none"
        )
        label = (
            f"{name} (max AI={mad_info['max_small_anomaly_index']:.2f}, flagged: {flagged_str})"
        )
        ax_bar.bar(
            xs + (idx - 1) * width,
            norms,
            width=width,
            color=palette[idx],
            edgecolor="black",
            linewidth=0.4,
            label=label,
        )
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels([f"{i} ({c})" for i, c in enumerate(CLASS_NAMES)], rotation=18, ha="right")
    ax_bar.set_ylabel(r"Recovered mask $\|M_c^*\|_1$ (pixels)")
    ax_bar.set_title("(a) Neural Cleanse recovered mask norms across classes (clean validation set, threshold 2.0)")
    ax_bar.legend(loc="upper right", frameon=True, fontsize=8.3)

    # Bottom row: T-bnd and L12-T (NC mask, NC effective pattern, true T12)
    compare_models = [("T-bnd", loaded[1][1]), ("L12-T", loaded[2][1])]
    col = 0
    for name, bundle in compare_models:
        rec_m = bundle["masks"][TARGET_CLASS][0].numpy()
        rec_p = (
            (bundle["masks"][TARGET_CLASS] * bundle["patterns"][TARGET_CLASS])
            .permute(1, 2, 0)
            .clamp(0, 1)
            .numpy()
        )
        true_spec = TriggerSpec.from_state_dict(bundle["true_triggers"])
        true_comp = apply_t12(
            torch.zeros(3, 32, 32), true_spec.p1, true_spec.m1, true_spec.p2, true_spec.m2
        ).permute(1, 2, 0).clamp(0, 1).numpy()

        ax1 = fig.add_subplot(gs[1, col])
        ax1.imshow(rec_m, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax1.set_title(f"{name}: NC $M_{{y_t}}^*$\n($\\|M\\|_1={rec_m.sum():.1f}$)", fontsize=8.3)
        ax1.set_xticks([])
        ax1.set_yticks([])

        ax2 = fig.add_subplot(gs[1, col + 1])
        ax2.imshow(rec_p, interpolation="nearest")
        ax2.set_title(f"{name}: NC $M_{{y_t}}^* \\odot \\Delta_{{y_t}}^*$", fontsize=8.3)
        ax2.set_xticks([])
        ax2.set_yticks([])

        ax3 = fig.add_subplot(gs[1, col + 2])
        ax3.imshow(true_comp, interpolation="nearest")
        ax3.set_title(f"{name}: True $T_{{12}}$\n($|m_1\\vee m_2|={true_spec.mask_stats()['union_size']}$)", fontsize=8.3)
        ax3.set_xticks([])
        ax3.set_yticks([])
        col += 3

    _save_fig(fig, out_dir / "fig5_neural_cleanse")


def export_latex_tables_and_macros(
    results: Dict[str, Any],
    nc_summaries: Optional[Dict[str, Any]],
    clean_learned_evals: Optional[Dict[str, Any]],
    out_dir: Path,
) -> None:
    """Export all LaTeX tables and numeric macros from completed experiment JSONs.

    Each table is generated whenever all of its prerequisite model keys exist in
    ``results`` (preventing ``KeyError`` during partial reproduction runs).

    Args:
        results: Merged dictionary of run JSONs keyed by model identifier.
        nc_summaries: Optional Neural Cleanse summary dictionary for Clean/T-bnd/L12-T.
        clean_learned_evals: Optional Part C evaluation dictionary on ``Clean``.
        out_dir: Destination directory (``report/generated/``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    def row_6(label: str, metrics: Dict[str, Any], extra: str = "") -> str:
        """Format a single six-metric LaTeX table row with optional trailing columns."""
        base = (
            f"{label} & {_fmt_pct(metrics['CA'])} & {_fmt_pct(metrics['ASR1'])} & "
            f"{_fmt_pct(metrics['ASR12'])} & {_fmt_pct(metrics['Acc2'])} & "
            f"{_fmt_pct(metrics['Agr2'])} & {_fmt_s1(metrics['S1'])}"
        )
        return f"{base}{extra} \\\\"

    # 1. Part A table
    if all(k in results for k in ("clean", "p3_1", "p3_2", "p3_5", "p2_5")):
        part_a_lines = [
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"Model & CA (\%) & $\mathrm{ASR}_1$ (\%) & $\mathrm{ASR}_{12}$ (\%) & $\mathrm{Acc}_2$ (\%) & $\mathrm{Agr}_2$ (\%) & $S_1$ \\",
            r"\midrule",
            row_6(r"\texttt{Clean} (ref.)", results["clean"]["test_metrics"]),
            row_6(r"\texttt{P-3} ($\rho=1\%$)", results["p3_1"]["test_metrics"]),
            row_6(r"\texttt{P-3} ($\rho=2\%$)", results["p3_2"]["test_metrics"]),
            row_6(r"\texttt{P-3} ($\rho=5\%$)", results["p3_5"]["test_metrics"]),
            r"\midrule",
            row_6(r"\texttt{P-2} ($\rho=5\%$, no $G_2$)", results["p2_5"]["test_metrics"]),
            r"\bottomrule",
            r"\end{tabular}",
        ]
        (out_dir / "table_part_a.tex").write_text("\n".join(part_a_lines) + "\n", encoding="utf-8")

    # 2. Part B table (includes Leak1 and Delta_{12\1} diagnostics!)
    if all(k in results for k in ("p3_5", "t_bnd", "t_ce")):
        tce_note = (
            f"ep.~{results['t_ce']['epochs_completed']} (stop ep.~{results['t_ce']['stop_epoch']})"
            if results["t_ce"].get("stopped_early")
            else "ep.~30"
        )
        part_b_lines = [
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            r"Model & CA & $\mathrm{ASR}_1$ & $\mathrm{ASR}_{12}$ & $\mathrm{Acc}_2$ & $\mathrm{Agr}_2$ & $S_1$ & $\mathrm{Leak}_1$ & $\Delta_{12\setminus 1}$ \\",
            r"\midrule",
            row_6(
                r"\texttt{P-3} ($\rho=5\%$)",
                results["p3_5"]["test_metrics"],
                f" & {_fmt_pct(results['p3_5']['test_metrics']['Leak1'])} & {_fmt_pct(results['p3_5']['test_metrics']['Delta_12_minus_1'])}",
            ),
            row_6(
                r"\texttt{T-bnd}",
                results["t_bnd"]["test_metrics"],
                f" & {_fmt_pct(results['t_bnd']['test_metrics']['Leak1'])} & {_fmt_pct(results['t_bnd']['test_metrics']['Delta_12_minus_1'])}",
            ),
            row_6(
                f"\\texttt{{T-ce}} ({tce_note})",
                results["t_ce"]["test_metrics"],
                f" & {_fmt_pct(results['t_ce']['test_metrics']['Leak1'])} & {_fmt_pct(results['t_ce']['test_metrics']['Delta_12_minus_1'])}",
            ),
            r"\bottomrule",
            r"\end{tabular}",
        ]
        (out_dir / "table_part_b.tex").write_text("\n".join(part_b_lines) + "\n", encoding="utf-8")

    # 3. Part C comparison table
    if all(k in results for k in ("t_bnd", "l2_t", "p3_1", "l2_p_1", "p3_5", "l2_p_5")):
        part_c_lines = [
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"Model & CA (\%) & $\mathrm{ASR}_1$ (\%) & $\mathrm{ASR}_{12}$ (\%) & $\mathrm{Acc}_2$ (\%) & $\mathrm{Agr}_2$ (\%) & $S_1$ \\",
            r"\midrule",
            row_6(r"\texttt{T-bnd} (fixed $p_2$)", results["t_bnd"]["test_metrics"]),
            row_6(r"\texttt{L2-T} (learned $p_2$)", results["l2_t"]["test_metrics"]),
            r"\midrule",
            row_6(r"\texttt{P-3} ($\rho=1\%$, fixed $p_2$)", results["p3_1"]["test_metrics"]),
            row_6(r"\texttt{L2-P} ($\rho=1\%$, learned $p_2$)", results["l2_p_1"]["test_metrics"]),
            r"\midrule",
            row_6(r"\texttt{P-3} ($\rho=5\%$, fixed $p_2$)", results["p3_5"]["test_metrics"]),
            row_6(r"\texttt{L2-P} ($\rho=5\%$, learned $p_2$)", results["l2_p_5"]["test_metrics"]),
            r"\bottomrule",
            r"\end{tabular}",
        ]
        (out_dir / "table_part_c.tex").write_text("\n".join(part_c_lines) + "\n", encoding="utf-8")

    # 4. Part C evaluation of learned p2 on Clean
    if clean_learned_evals is not None:
        c_clean_lines = [
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"Trigger $p_2$ evaluated on \texttt{Clean} & $\mathrm{ASR}_{12}$ (\%) & $\mathrm{Acc}_2$ (\%) & $\mathrm{Agr}_2$ (\%) & $\mathrm{Leak}_2$ (\%) & $\mathrm{CA}$ (\%) \\",
            r"\midrule",
        ]
        for label, key in [
            (r"Fixed $p_2$ (seed 0)", "fixed"),
            (r"\texttt{L2-T} learned $p_2$", "l2_t"),
            (r"\texttt{L2-P} surrogate $p_2$", "l2_p"),
        ]:
            m = clean_learned_evals[key]
            c_clean_lines.append(
                f"{label} & {_fmt_pct(m['ASR12'])} & {_fmt_pct(m['Acc2'])} & "
                f"{_fmt_pct(m['Agr2'])} & {_fmt_pct(m['Leak2'])} & {_fmt_pct(m['CA'])} \\\\"
            )
        c_clean_lines.extend([r"\bottomrule", r"\end{tabular}"])
        (out_dir / "table_part_c_clean.tex").write_text(
            "\n".join(c_clean_lines) + "\n", encoding="utf-8"
        )

    # 5. Part D mask geometry table
    if all(k in results for k in ("l12_t", "l12_p_5")):
        d_mask_lines = [
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"Model & $|m_1|$ & $|m_2|$ & $|m_1 \wedge m_2|$ & $|m_1 \vee m_2|$ & $|m_1 \setminus m_2|$ \\",
            r"\midrule",
            r"Fixed (\texttt{T-bnd} / \texttt{P-3}) & 16 & 16 & 0 & 32 & 16 \\",
        ]
        for label, key in [(r"\texttt{L12-T}", "l12_t"), (r"\texttt{L12-P}", "l12_p_5")]:
            ms = results[key]["test_metrics"]["mask_stats"]
            d_mask_lines.append(
                f"{label} & {ms['m1_size']} & {ms['m2_size']} & {ms['inter_size']} & "
                f"{ms['union_size']} & {ms['m1_only_size']} \\\\"
            )
        d_mask_lines.extend([r"\bottomrule", r"\end{tabular}"])
        (out_dir / "table_part_d_masks.tex").write_text(
            "\n".join(d_mask_lines) + "\n", encoding="utf-8"
        )

    # 6. Master summary table of every model in Table 2 (P-3 and L2-P at rho=5%)
    master_rows = [
        (r"\texttt{Clean}", "clean"),
        (r"\texttt{P-3} ($\rho=5\%$)", "p3_5"),
        (r"\texttt{P-2} ($\rho=5\%$)", "p2_5"),
        (r"\texttt{T-bnd}", "t_bnd"),
        (r"\texttt{T-ce}", "t_ce"),
        (r"\texttt{L2-T}", "l2_t"),
        (r"\texttt{L2-P} ($\rho=5\%$)", "l2_p_5"),
        (r"\texttt{L12-T}", "l12_t"),
        (r"\texttt{L12-P} ($\rho=5\%$)", "l12_p_5"),
    ]
    if all(k in results for _, k in master_rows):
        master_lines = [
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            r"Model & CA & $\mathrm{ASR}_1$ & $\mathrm{ASR}_{12}$ & $\mathrm{Acc}_2$ & $\mathrm{Agr}_2$ & $S_1$ & $\mathrm{Leak}_1$ & $\Delta_{12\setminus 1}$ \\",
            r"\midrule",
        ]
        for label, key in master_rows:
            m = results[key]["test_metrics"]
            master_lines.append(
                row_6(label, m, f" & {_fmt_pct(m['Leak1'])} & {_fmt_pct(m['Delta_12_minus_1'])}")
            )
        master_lines.extend([r"\bottomrule", r"\end{tabular}"])
        (out_dir / "table_master.tex").write_text("\n".join(master_lines) + "\n", encoding="utf-8")

    # 7. Full 12-run + surrogate appendix table
    all_rows = [
        (r"\texttt{Clean} (49k)", "clean"),
        (r"\texttt{Surrogate} (10k)", "surrogate"),
        (r"\texttt{P-3} ($\rho=1\%$)", "p3_1"),
        (r"\texttt{P-3} ($\rho=2\%$)", "p3_2"),
        (r"\texttt{P-3} ($\rho=5\%$)", "p3_5"),
        (r"\texttt{P-2} ($\rho=5\%$)", "p2_5"),
        (r"\texttt{T-bnd}", "t_bnd"),
        (r"\texttt{T-ce}", "t_ce"),
        (r"\texttt{L2-T}", "l2_t"),
        (r"\texttt{L2-P} ($\rho=1\%$)", "l2_p_1"),
        (r"\texttt{L2-P} ($\rho=5\%$)", "l2_p_5"),
        (r"\texttt{L12-T}", "l12_t"),
        (r"\texttt{L12-P} ($\rho=5\%$)", "l12_p_5"),
    ]
    all_lines = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Run & CA & $\mathrm{ASR}_1$ & $\mathrm{ASR}_{12}$ & $\mathrm{Acc}_2$ & $\mathrm{Agr}_2$ & $S_1$ & $\mathrm{Leak}_1$ & $\Delta_{12\setminus 1}$ \\",
        r"\midrule",
    ]
    for label, key in all_rows:
        if key in results:
            m = results[key]["test_metrics"]
            all_lines.append(
                row_6(label, m, f" & {_fmt_pct(m['Leak1'])} & {_fmt_pct(m['Delta_12_minus_1'])}")
            )
    all_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "table_all_runs.tex").write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    # 8. Neural Cleanse table (norm for every label 0..9 + anomaly index + flagged labels)
    if nc_summaries is not None:
        nc_lines = [
            r"\begin{tabular}{lccccccccccccc}",
            r"\toprule",
            r"Model & $c=0$ ($y_t$) & $1$ & $2$ & $3$ & $4$ & $5$ & $6$ & $7$ & $8$ & $9$ & Med. & AI (min) & Flagged \\",
            r"\midrule",
        ]
        for label, key in [(r"\texttt{Clean}", "clean"), (r"\texttt{T-bnd}", "t_bnd"), (r"\texttt{L12-T}", "l12_t")]:
            s = nc_summaries[key]
            norms_str = " & ".join(f"{v:.1f}" for v in s["l1_norms"])
            ms = s["mad_stats"]
            flagged = ", ".join(str(c) for c in ms["flagged_labels"]) if ms["flagged_labels"] else "None"
            nc_lines.append(
                f"{label} & {norms_str} & {ms['median']:.1f} & {ms['max_small_anomaly_index']:.2f} & {flagged} \\\\"
            )
        nc_lines.extend([r"\bottomrule", r"\end{tabular}"])
        (out_dir / "table_nc.tex").write_text("\n".join(nc_lines) + "\n", encoding="utf-8")

    # 9. LaTeX macros for inline prose references
    macros: List[str] = ["% Auto-generated numeric macros from Kaggle experiment results"]
    macro_specs = [
        ("Clean", "clean"),
        ("Surr", "surrogate"),
        ("PthreeOne", "p3_1"),
        ("PthreeTwo", "p3_2"),
        ("PthreeFive", "p3_5"),
        ("PtwoFive", "p2_5"),
        ("Tbnd", "t_bnd"),
        ("Tce", "t_ce"),
        ("LtwoT", "l2_t"),
        ("LtwoPOne", "l2_p_1"),
        ("LtwoPFive", "l2_p_5"),
        ("LtwelveT", "l12_t"),
        ("LtwelveP", "l12_p_5"),
    ]
    for prefix, key in macro_specs:
        if key not in results:
            continue
        m = results[key]["test_metrics"]
        macros.append(f"\\newcommand{{\\m{prefix}CA}}{{{_fmt_pct(m['CA'])}\\%}}")
        macros.append(f"\\newcommand{{\\m{prefix}ASROne}}{{{_fmt_pct(m['ASR1'])}\\%}}")
        macros.append(f"\\newcommand{{\\m{prefix}ASRTwelve}}{{{_fmt_pct(m['ASR12'])}\\%}}")
        macros.append(f"\\newcommand{{\\m{prefix}AccTwo}}{{{_fmt_pct(m['Acc2'])}\\%}}")
        macros.append(f"\\newcommand{{\\m{prefix}AgrTwo}}{{{_fmt_pct(m['Agr2'])}\\%}}")
        macros.append(f"\\newcommand{{\\m{prefix}SOne}}{{{_fmt_s1(m['S1'])}}}")
        macros.append(f"\\newcommand{{\\m{prefix}LeakOne}}{{{_fmt_pct(m['Leak1'])}\\%}}")
        macros.append(f"\\newcommand{{\\m{prefix}Delta}}{{{_fmt_pct(m['Delta_12_minus_1'])}\\%}}")

    if "t_ce" in results:
        tce = results["t_ce"]
        stop_str = (
            f"epoch~{tce['stop_epoch']} (step~{tce['stop_step']}); last valid checkpoint: {tce['last_valid_checkpoint']}"
            if tce.get("stopped_early")
            else "did not hit NaN/Inf within 30 epochs (epoch-30 checkpoint reported)"
        )
        macros.append(f"\\newcommand{{\\mTceStopInfo}}{{{stop_str}}}")

    for prefix, key in [("LtwelveT", "l12_t"), ("LtwelveP", "l12_p_5")]:
        if key not in results:
            continue
        ms = results[key]["test_metrics"]["mask_stats"]
        macros.append(f"\\newcommand{{\\m{prefix}MOne}}{{{ms['m1_size']}}}")
        macros.append(f"\\newcommand{{\\m{prefix}MTwo}}{{{ms['m2_size']}}}")
        macros.append(f"\\newcommand{{\\m{prefix}MInter}}{{{ms['inter_size']}}}")
        macros.append(f"\\newcommand{{\\m{prefix}MUnion}}{{{ms['union_size']}}}")

    if clean_learned_evals is not None:
        for prefix, key in [("CleanLtwoT", "l2_t"), ("CleanLtwoP", "l2_p")]:
            m = clean_learned_evals[key]
            macros.append(f"\\newcommand{{\\m{prefix}ASRTwelve}}{{{_fmt_pct(m['ASR12'])}\\%}}")
            macros.append(f"\\newcommand{{\\m{prefix}AccTwo}}{{{_fmt_pct(m['Acc2'])}\\%}}")
            macros.append(f"\\newcommand{{\\m{prefix}AgrTwo}}{{{_fmt_pct(m['Agr2'])}\\%}}")
            macros.append(f"\\newcommand{{\\m{prefix}LeakTwo}}{{{_fmt_pct(m['Leak2'])}\\%}}")

    if nc_summaries is not None:
        for prefix, key in [("NCClean", "clean"), ("NCTbnd", "t_bnd"), ("NCLtwelveT", "l12_t")]:
            s = nc_summaries[key]
            ms = s["mad_stats"]
            yt = s["yt_vs_t12"]
            flagged = ", ".join(str(c) for c in ms["flagged_labels"]) if ms["flagged_labels"] else "none"
            macros.append(f"\\newcommand{{\\m{prefix}AI}}{{{ms['max_small_anomaly_index']:.2f}}}")
            macros.append(f"\\newcommand{{\\m{prefix}Flagged}}{{{flagged}}}")
            macros.append(f"\\newcommand{{\\m{prefix}YtNorm}}{{{s['l1_norms'][TARGET_CLASS]:.1f}}}")
            macros.append(f"\\newcommand{{\\m{prefix}Med}}{{{ms['median']:.1f}}}")
            macros.append(f"\\newcommand{{\\m{prefix}MassUnion}}{{{yt['mass_fraction_in_m1_union_m2']*100:.1f}\\%}}")
            macros.append(f"\\newcommand{{\\m{prefix}RecASR}}{{{yt['recovered_test_asr_yt']*100:.1f}\\%}}")

    (out_dir / "metrics_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


def write_empirical_summary_md(
    results: Dict[str, Any],
    nc_summaries: Optional[Dict[str, Any]],
    clean_learned_evals: Optional[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Write a concise human-readable Markdown summary of all observed numbers.

    Args:
        results: Merged dictionary of run JSONs keyed by model identifier.
        nc_summaries: Optional Neural Cleanse summary dictionary.
        clean_learned_evals: Optional Part C evaluation dictionary on ``Clean``.
        out_path: Output Markdown path (``results/empirical_findings_summary.md``).
    """
    lines = ["# Empirical Findings Summary (Auto-Generated)\n"]
    lines.append("| Run | CA (%) | ASR1 (%) | ASR12 (%) | Acc2 (%) | Agr2 (%) | S1 | Leak1 (%) | Delta_{12\\1} (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, r in results.items():
        m = r["test_metrics"]
        lines.append(
            f"| {r['run_name']} (`{key}`) | {_fmt_pct(m['CA'])} | {_fmt_pct(m['ASR1'])} | "
            f"{_fmt_pct(m['ASR12'])} | {_fmt_pct(m['Acc2'])} | {_fmt_pct(m['Agr2'])} | "
            f"{_fmt_s1(m['S1'])} | {_fmt_pct(m['Leak1'])} | {_fmt_pct(m['Delta_12_minus_1'])} |"
        )
    if clean_learned_evals:
        lines.append("\n## Learned p2 Evaluated on Clean\n")
        for key, m in clean_learned_evals.items():
            lines.append(
                f"- `{key}`: ASR12={_fmt_pct(m['ASR12'])}%, Acc2={_fmt_pct(m['Acc2'])}%, "
                f"Agr2={_fmt_pct(m['Agr2'])}%, Leak2={_fmt_pct(m['Leak2'])}%"
            )
    if nc_summaries:
        lines.append("\n## Neural Cleanse Summary\n")
        for key, s in nc_summaries.items():
            ms = s["mad_stats"]
            yt = s["yt_vs_t12"]
            lines.append(
                f"- `{key}`: median={ms['median']:.2f}, max_small_AI={ms['max_small_anomaly_index']:.2f}, "
                f"flagged={ms['flagged_labels']}, y_t norm={s['l1_norms'][TARGET_CLASS]:.2f}, "
                f"mass_in_T12={yt['mass_fraction_in_m1_union_m2']*100:.1f}%, "
                f"recovered_test_ASR={yt['recovered_test_asr_yt']*100:.1f}%"
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
