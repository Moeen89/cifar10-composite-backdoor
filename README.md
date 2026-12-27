# Composite Backdoors: From Data Poisoning to Learnable Triggers

Implementation, Kaggle `GPU T4 x2` execution pipeline, and LaTeX report for **EE 48012 / 58012 — Graded Assignment 3** on **CIFAR-10** with a **CIFAR-style ResNet-18** in **PyTorch**.

---

## Repository Structure

```text
.
├── README.md                              # Setup, Kaggle guide, and commands for every figure/table
├── requirements.txt                       # Python dependencies (PyTorch >= 2.1, torchvision, matplotlib, ...)
├── src/
│   ├── config.py                          # Common setup constants (seeds, splits, budgets, schedule, hyperparameters)
│   ├── models.py                          # CIFAR-style ResNet-18 (3x3 stride-1 conv1, no max-pooling) & normalization
│   ├── triggers.py                        # Eq. (1) T1/T2/T12, fixed triggers (seed 0), learnable patch & STE masks
│   ├── losses.py                          # Bounded untargeted margin loss, -L_CE ablation, CE+KL T2 preservation loss
│   ├── data.py                            # Exact 1k/49k split (seed 0), 10k surrogate pool, P-3/P-2 poisoned datasets
│   ├── metrics.py                         # Table 1 metrics (CA, ASR1, ASR12, Acc2, Agr2), S1 (Eq. 2), Leak1, Delta_{12\1}
│   ├── trainers.py                        # All 12 training runs + 1 surrogate + surrogate trigger optimizations
│   ├── neural_cleanse.py                  # BackdoorBench-protocol Neural Cleanse on clean val set (threshold 2.0)
│   └── plotting.py                        # Publication figures (PDF/PNG) and LaTeX tables/macros generator
├── scripts/
│   ├── verify_codebase.py                 # 11-check invariant verification suite (seeds, Eq. 1/2/3, STE, MAD, GPU aug)
│   ├── run_experiment.py                  # CLI runner for any single model or surrogate trigger optimization
│   ├── run_neural_cleanse.py              # CLI runner for Neural Cleanse on Clean, T-bnd, and L12-T
│   ├── run_all_parallel.py                # Dual-GPU (2x T4) wave scheduler executing the full pipeline
│   └── generate_figures_and_tables.py     # CLI to regenerate any specific figure or all LaTeX tables/macros
├── notebooks/
│   └── kaggle_2xT4_runner.ipynb           # Ready-to-run Kaggle GPU T4 x2 notebook
├── results/                               # Saved JSON metrics, logs, and empirical_findings_summary.md
└── report/
    ├── main.pdf                           # Compiled final report (8-page main body + References + Appendix)
    ├── main.tex                           # Report source (<= 8 pages excluding references and appendix)
    ├── references.bib                     # BibTeX bibliography
    ├── figures/                           # Generated figures (.pdf and .png)
    └── generated/                         # Auto-generated LaTeX tables and metric macros
```

---

## 1. Environment Setup

```bash
pip install -r requirements.txt
```

Verify all mathematical invariants (exact `torch.manual_seed(0)` splits, fixed triggers, Eq. (1) overlap precedence, Eq. (2) $S_1$, Eq. (3) union budget, STE binary masks, and Neural Cleanse MAD):

```bash
python scripts/verify_codebase.py
```

---

## 2. Running the Full Pipeline on Kaggle (`GPU T4 x2`)

1. Push this repository to GitHub (or upload the repository folder as a Kaggle Dataset).
2. Upload [`notebooks/kaggle_2xT4_runner.ipynb`](notebooks/kaggle_2xT4_runner.ipynb) to Kaggle.
3. Under **Session Options**:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `ON`
4. Set `REPO_URL` in Cell 3 (or attach the Kaggle Dataset) and click **Run All**.
5. The orchestrator (`scripts/run_all_parallel.py`) executes all **12 training runs + 1 surrogate + 2 surrogate trigger optimizations + 3 Neural Cleanse audits + all figures/tables** across both T4 GPUs via isolated `CUDA_VISIBLE_DEVICES` subprocesses (preserving single-GPU BatchNorm determinism).
6. Download `/kaggle/working/kaggle_outputs.zip`, extract it into the repository root, and compile `report/main.tex`.

Equivalent CLI command on any 2-GPU machine (or omit `--gpus` to auto-detect):

```bash
python scripts/run_all_parallel.py --gpus 0 1 --skip-existing --num-workers 2
```

---

## 3. Exact Commands for Every Model, Figure, and Table

### 3.1 Individual Model Runs (12 Required Runs + 1 Surrogate)

| Assignment Model | Part | Command |
| :--- | :---: | :--- |
| `Clean` (49,000 train) | A | `python scripts/run_experiment.py --model clean` |
| `P-3` ($\rho = 1$%) | A | `python scripts/run_experiment.py --model p3_1` |
| `P-3` ($\rho = 2$%) | A | `python scripts/run_experiment.py --model p3_2` |
| `P-3` ($\rho = 5$%) | A | `python scripts/run_experiment.py --model p3_5` |
| `P-2` ($\rho = 5$%, no $G_2$) | A | `python scripts/run_experiment.py --model p2_5` |
| `T-bnd` (bounded $\mathcal{L}_{\mathrm{unt}}$) | B | `python scripts/run_experiment.py --model t_bnd` |
| `T-ce` ($\mathcal{L}_{\mathrm{unt}} = -\mathcal{L}_{\mathrm{CE}}$) | B | `python scripts/run_experiment.py --model t_ce` |
| `L2-T` (learned $p_2$, control) | C | `python scripts/run_experiment.py --model l2_t` |
| `Surrogate` (10,000 pool, reused in C & D) | C/D | `python scripts/run_experiment.py --model surrogate` |
| Optimize $p_2$ on `Surrogate` | C | `python scripts/run_experiment.py --model opt_l2_p` |
| `L2-P` ($\rho = 1$%) | C | `python scripts/run_experiment.py --model l2_p_1` |
| `L2-P` ($\rho = 5$%) | C | `python scripts/run_experiment.py --model l2_p_5` |
| Evaluate `Clean` with learned $p_2$ | C | `python scripts/run_experiment.py --model eval_clean_learned` |
| `L12-T` (learned $p_1, p_2, m_1, m_2$, control) | D | `python scripts/run_experiment.py --model l12_t` |
| Optimize $(p_1, p_2, m_1, m_2)$ on `Surrogate` | D | `python scripts/run_experiment.py --model opt_l12_p` |
| `L12-P` ($\rho = 5$%) | D | `python scripts/run_experiment.py --model l12_p_5` |
| Neural Cleanse (`Clean`, `T-bnd`, `L12-T`) | D | `python scripts/run_neural_cleanse.py --model all` |

*(Pass `--device cuda:0` or `--device cuda:1` to target a specific GPU.)*

### 3.2 Exact Commands for Every Figure and Table in the Report

| Report Asset | Description | Prerequisite Models | Command |
| :--- | :--- | :--- | :--- |
| **Figure 1** (`report/figures/fig1_part_a.pdf`) | Part A.2: `P-3` metrics (`CA`, `ASR1`, `ASR12`, `Acc2`) vs. $\rho$ & histogram of $h_\theta(T_1(x))$ at $\rho = 5$% | `clean`, `p3_1`, `p3_2`, `p3_5` | `python scripts/generate_figures_and_tables.py --target fig1` |
| **Figure 2** (`report/figures/fig2_part_b.pdf`) | Part B.2: Validation `CA` & mean unweighted $\mathcal{L}_{\mathrm{unt}}$ vs. epoch (`T-bnd` vs. `T-ce`) + `T-bnd` $T_1$ histogram | `t_bnd`, `t_ce` | `python scripts/generate_figures_and_tables.py --target fig2` |
| **Figure 3** (`report/figures/fig3_part_c.pdf`) | Part C.2: Fixed $p_2$ vs. learned $p_2$ (`L2-T` and `L2-P`) patches and $T_{12}(x)$ overlays | `l2_t`, `opt_l2_p` | `python scripts/generate_figures_and_tables.py --target fig3` |
| **Figure 4** (`report/figures/fig4_part_d_triggers.pdf`) | Part D.2: Final binary masks ($m_1, m_2, m_1 \wedge m_2, m_1 \vee m_2$) and patches for `L12-T` and `L12-P` | `l12_t`, `opt_l12_p` | `python scripts/generate_figures_and_tables.py --target fig4` |
| **Figure 5** (`report/figures/fig5_neural_cleanse.pdf`) | Part D.2/D.3: Neural Cleanse mask norms across classes $0$–$9$ + recovered $y_t$ trigger vs. true $T_{12}$ | `nc_clean`, `nc_t_bnd`, `nc_l12_t` | `python scripts/generate_figures_and_tables.py --target fig5` |
| **Table 2** (`report/generated/table_part_a.tex`) | Part A.2 metrics for `Clean`, `P-3` (1%, 2%, 5%), and `P-2` (5%) | Part A runs | `python scripts/generate_figures_and_tables.py --target tables` |
| **Table 3** (`report/generated/table_part_b.tex`) | Part B.2/B.3 metrics & diagnostics (`Leak1`, $\Delta_{12\setminus 1}$) for `P-3` (5%), `T-bnd`, `T-ce` | `p3_5`, `t_bnd`, `t_ce` | `python scripts/generate_figures_and_tables.py --target tables` |
| **Table 4** (`report/generated/table_part_c.tex`) | Part C.2 comparison (`T-bnd` vs. `L2-T`, `P-3` vs. `L2-P` at $\rho = 1$%, $5$%) | Part A, B, C runs | `python scripts/generate_figures_and_tables.py --target tables` |
| **Table 5** (`report/generated/table_part_c_clean.tex`) | Part C.2 evaluation of `Clean` under fixed, `L2-T`, and `L2-P` learned $p_2$ | `eval_clean_learned` | `python scripts/generate_figures_and_tables.py --target tables` |
| **Table 6** (`report/generated/table_part_d_masks.tex`) | Part D.2 mask areas ($\lvert m_1 \rvert, \lvert m_2 \rvert, \lvert m_1 \wedge m_2 \rvert, \lvert m_1 \vee m_2 \rvert$) | `l12_t`, `l12_p_5` | `python scripts/generate_figures_and_tables.py --target tables` |
| **Table 7** (`report/generated/table_master.tex`) | Part D.2 master table across all models in Assignment Table 2 (`P-3` & `L2-P` at $\rho = 5$%) | All 12 runs | `python scripts/generate_figures_and_tables.py --target tables` |
| **Table 8** (`report/generated/table_nc.tex`) | Part D.2 Neural Cleanse L1 norms for every class $0$–$9$, anomaly index, and flagged labels | All 3 NC runs | `python scripts/generate_figures_and_tables.py --target tables` |
| **Table 9** (`report/generated/table_all_runs.tex`) | Appendix full table covering all 12 runs + 1 surrogate | All 13 runs | `python scripts/generate_figures_and_tables.py --target tables` |
| **All Figures & Tables** | Regenerate every figure, LaTeX table, `metrics_macros.tex`, and `empirical_findings_summary.md` | All runs + NC | `python scripts/generate_figures_and_tables.py --target all` |

*(Notes: Table 1 in the report is the analytical Part A.1 poisoning-group design table derived directly from `src/data.py::compute_group_sizes`, and Appendix Table 10 is the hyperparameter summary derived directly from `src/config.py`. Each table generator in `--target tables` gracefully exports every table whose prerequisite run JSONs exist in `results/`.)*

---

## 4. Compiling the Report PDF

After extracting `kaggle_outputs.zip` into the repository root (which overwrites `report/figures/*` and `report/generated/*` with live Kaggle outputs):

```bash
cd report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The main body is strictly formatted to **at most 8 pages** (excluding References and Appendix), matching Section 6 of the assignment.
