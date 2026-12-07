# Evaluating the Reliability of AI-Based Molecular Property Prediction Under Extremely Limited Data and Structural Shift

Official code, split catalogs, feature matrices, execution logs, and statistical verification scripts for:

> Fariha Islam and Farhan Islam, **"Evaluating the Reliability of AI-Based Molecular Property Prediction Under Extremely Limited Data and Structural Shift,"** *Proceedings of the International Conference on AI Across Disciplines (ICAAD 2026)*, pp. 691–696.  
> Paper PDF: [paper/ICAAD2026_Manuscript.pdf](paper/ICAAD2026_Manuscript.pdf)

---

## Overview

This repository evaluates how data scarcity ($N \le 100$) and Bemis–Murcko scaffold shift jointly affect aqueous solubility prediction (`logS`) on Delaney ESOL ($1,128$ records, $1,117$ unique 2D InChIKeys) across $11,250$ leakage-guarded runs ($450$ split/draw/size conditions $\times$ $25$ model–representation–tuning configurations; $0$ failures):

- **Leakage Controls:** Explicit exclusion of `'ESOL predicted log solubility in mols per litre'` (verified by unit test), co-partitioning of all $11$ duplicate 2D InChIKey pairs ($22$ records), $80/20$ stratification of $317$ acyclic compounds ($28.10\%$), and within-seed invariant test sets ($N_{\text{test}} = 226$ random; $N_{\text{test}} = 231$ size-controlled scaffold) across nested training subsets $S_{45} \subset S_{90} \subset S_{225} \subset S_{451} \subset S_{\text{full}}$.
- **Key Empirical Findings:**
  - **H1 (Supported):** Un-tuned non-Dummy defaults ($11$ configurations) degrade under full-scale scaffold shift by $+0.132\text{ logS}$ ($95\%$ CI $[0.102, 0.162]$, Phipson–Smyth $p = 0.0002$, Holm $p_{\text{adj}} = 0.0006$; $10/11$ individually significant).
  - **H2 (Null Pooled):** Seed-averaged REML LMM `split_type × log₂(N)` interaction is nonsignificant pooled ($\chi^2 = 9.79, \text{df} = 7$, Holm $p_{\text{adj}} = 0.4020$), masking opposing behavior between descriptors + Chemprop ($\chi^2 = 6.11, p = 0.4115$) and Morgan fingerprints ($\chi^2 = 195.75, p < 0.0001$).
  - **H3 (Inconclusive):** Rank stability across $N=45$ and $N_{\text{full}}$ is underpowered across $5\text{–}6$ models ($\rho = 0.3714$, Holm $p_{\text{adj}} = 0.4685$).
  - **H4 (Exploratory):** Across five tuned classical learners, $20$ solubility-aligned RDKit descriptors incur $+0.130\text{ logS}$ less shift degradation than $2048$-bit Morgan fingerprints ($95\%$ CI $[0.073, 0.192]$, $p = 0.0002$).

---

## Repository Structure

```text
molecular-solubility-reliability/
├── config.yaml                          # Experimental parameters & split specifications
├── requirements.txt                     # Minimal Python dependencies
├── src/
│   ├── features.py                      # 20 RDKit descriptors, 2048-bit Morgan FP, leak-free pipelines
│   ├── splits.py                        # InChIKey grouping, acyclic stratification, scaffold search, nested draws
│   ├── models.py                        # Dummy, Ridge, SVR, RandomForest, LightGBM, MLP, Chemprop v2 D-MPNN
│   ├── run_experiment.py                # Resume-safe runner for all 11,250 cells
│   ├── analysis.py                      # Prototype analysis & external AqSolDB zero-shot transfer check
│   └── plot_figures.py                  # Generator for the three paper figures (Figures 1–3)
├── scripts/
│   └── recompute_paper_stats.py         # Standalone statistical verifier for all published paper tables & CIs
├── tests/
│   └── test_splits_and_features.py      # 8 automated integrity & leakage-prevention tests
├── data/
│   ├── raw/                             # delaney-processed.csv & curated-solubility-dataset.csv (AqSolDB)
│   └── processed/
│       ├── esol_cleaned.csv             # Canonical SMILES, InChIKeys, scaffolds, ring flags
│       ├── aqsoldb_external_deduplicated.csv # 8,865 non-exact-InChIKey AqSolDB external test pool
│       ├── splits/split_catalog.json    # Complete deterministic split/subsample indices (30 seeds x 3 draws)
│       └── features/                    # Precomputed X_descriptors_20.npy, X_morgan_2048.npy, smiles.json, y_target.npy
├── results/
│   ├── raw_results.csv                  # Clean summary log of all 11,250 experimental runs
│   ├── results_summary.json             # Structured summary including AqSolDB external check
│   └── predictions/                     # Per-molecule test predictions for all 11,250 runs
├── figures/                             # Published paper figures (fig1, fig3, fig4 = Paper Figs 1–3, PNG & PDF)
├── paper/
│   └── ICAAD2026_Manuscript.pdf         # Camera-ready manuscript PDF (pp. 691–696)
└── Presentation/                        # Conference poster & slide deck
```

> **Note on Inference Scripts:** `src/analysis.py` computes `results/results_summary.json` (including `external_validation_aqsoldb` and the initial `B = 5,000` prototype H4 comparison noted in Section 2.4 of the paper). All final published paper statistics (`B = 10,000` two-sample cluster bootstrap, Phipson–Smyth p-values, seed-averaged REML LMM Wald tests, inclusive `[0.8, 1.0]` Tanimoto stratum MAE checks, and Holm adjustments) are self-contained inside `scripts/recompute_paper_stats.py`.

---

## Quick Verification & Usage

### 1. Run Leakage & Split Integrity Tests
```bash
PYTHONPATH=. pytest tests/
```
Verifies train-only scaler/imputer fitting, strictly nested training subsets, disjoint train/test partitions, invariant test indices across $N$, cyclic scaffold separation, atomic duplicate InChIKey grouping, exclusion of the predicted-ESOL column, and seed determinism (`8/8` tests).

### 2. Recompute All Published Paper Statistics
```bash
PYTHONPATH=. python scripts/recompute_paper_stats.py
```
Recomputes Table 1, Table 2, seed-level REML LMM Wald tests, nearest-neighbor Tanimoto comparisons, and the $120$-log similarity-bin MAE checks directly from `results/raw_results.csv`, `results/predictions/`, `data/processed/splits/split_catalog.json`, and `data/processed/features/X_morgan_2048.npy`.

### 3. Regenerate Paper Figures (Figures 1–3)
```bash
PYTHONPATH=. python src/plot_figures.py
```
Outputs vector PDFs and 300 DPI PNGs for `fig1_learning_curves`, `fig3_representation_divergence`, and `fig4_tanimoto_violins` to `figures/`.

### 4. Re-Run Full 11,250-Cell Benchmark from Scratch
*(Optional; precomputed results are already provided in `results/`)*
```bash
PYTHONPATH=. python -c "from src.splits import save_all_splits; save_all_splits()"
PYTHONPATH=. python -c "from src.features import load_or_compute_features; load_or_compute_features()"
PYTHONPATH=. python src/run_experiment.py
PYTHONPATH=. python src/analysis.py
```

---

## Citation

```bibtex
@inproceedings{islam2026molecular,
  title={Evaluating the Reliability of AI-Based Molecular Property Prediction Under Extremely Limited Data and Structural Shift},
  author={Islam, Fariha and Islam, Farhan},
  booktitle={Proceedings of the International Conference on AI Across Disciplines (ICAAD 2026)},
  pages={691--696},
  year={2026}
}
```
