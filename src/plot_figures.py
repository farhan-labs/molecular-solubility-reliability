"""
Script to programmatically generate publication figures (PNG and PDF) for the paper:
- fig1_learning_curves.(png/pdf)          -> Figure 1 in manuscript
- fig3_representation_divergence.(png/pdf) -> Figure 2 in manuscript
- fig4_tanimoto_violins.(png/pdf)          -> Figure 3 in manuscript
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RAW_RESULTS_FILE = "results/raw_results.csv"
SPLITS_CATALOG_FILE = "data/processed/splits/split_catalog.json"
FIGURES_DIR = "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

MODEL_COLORS = {
    "Dummy": "#95a5a6",
    "Ridge": "#3498db",
    "SVR": "#2ecc71",
    "RandomForest": "#e67e22",
    "LightGBM": "#9b59b6",
    "MLP": "#f1c40f",
    "Chemprop": "#e74c3c",
}


def load_data():
    if not os.path.exists(RAW_RESULTS_FILE):
        raise FileNotFoundError(f"Missing {RAW_RESULTS_FILE}")
    df_raw = pd.read_csv(RAW_RESULTS_FILE)
    df_success = df_raw[
        (df_raw["status"] == "SUCCESS") & (~df_raw["run_id"].astype(str).str.startswith("audit_"))
    ].copy()
    return df_success


def plot_learning_curves(df):
    """Paper Fig. 1: 2-panel learning curves (Random vs. Size-Controlled Scaffold)."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)

    split_configs = [
        ("random", "Random Split (I.I.D. Arm)", axes[0]),
        ("scaffold_controlled", "Size-Controlled Scaffold Split (Structural Shift)", axes[1]),
    ]
    models = ["Dummy", "Ridge", "SVR", "RandomForest", "LightGBM", "MLP", "Chemprop"]

    for stype, title, ax in split_configs:
        sub_split = df[df["split_type"] == stype]
        for m in models:
            if m == "Chemprop":
                sub_m = sub_split[(sub_split["model"] == m) & (sub_split["tuning_arm"] == "defaults")]
            else:
                sub_m = sub_split[
                    (sub_split["model"] == m)
                    & (sub_split["representation"] == "descriptors")
                    & (sub_split["tuning_arm"] == "tuned")
                ]
            if len(sub_m) == 0:
                continue

            seed_lvl = sub_m.groupby(["N", "split_seed"], as_index=False)["test_rmse"].mean()
            agg = seed_lvl.groupby("N")["test_rmse"].agg(["mean", "std", "count"]).reset_index()
            ci = 1.96 * agg["std"] / np.sqrt(agg["count"])

            color = MODEL_COLORS.get(m, "#333333")
            linestyle = ":" if m == "Dummy" else "-"
            marker = "o" if m != "Dummy" else "x"

            ax.plot(agg["N"], agg["mean"], label=m, color=color, linestyle=linestyle, marker=marker, linewidth=2, markersize=5)
            ax.fill_between(agg["N"], agg["mean"] - ci, agg["mean"] + ci, color=color, alpha=0.15)

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Training Subset Size ($N$)")
        ax.set_xscale("log")
        full_tick = 902 if stype == "random" else 897
        ax.set_xticks([45, 90, 225, 451, full_tick])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

    axes[0].set_ylabel("Test RMSE (logS)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, framealpha=0.95, bbox_to_anchor=(0.5, 0.995), fontsize=9.5)

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_learning_curves.png"), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_learning_curves.pdf"))
    plt.close(fig)
    print("Saved fig1_learning_curves.(png/pdf)")


def plot_representation_divergence(df):
    """Paper Fig. 2: Representation divergence at full scale across tuned classical models."""
    models = ["Ridge", "SVR", "RandomForest", "LightGBM", "MLP"]
    sub_tun = df[(df["model"].isin(models)) & (df["tuning_arm"] == "tuned")].copy()
    if len(sub_tun) == 0:
        return

    rng = np.random.RandomState(42)
    B = 10000
    s_seeds = sorted(sub_tun[sub_tun["split_type"] == "scaffold_controlled"]["split_seed"].unique())
    r_seeds = sorted(sub_tun[sub_tun["split_type"] == "random"]["split_seed"].unique())

    def seed_vec(st, m, rep, n_val, seeds):
        s_df = sub_tun[
            (sub_tun["split_type"] == st)
            & (sub_tun["model"] == m)
            & (sub_tun["representation"] == rep)
            & (sub_tun["N"] == n_val)
        ]
        return np.array([s_df[s_df["split_seed"] == sd]["test_rmse"].mean() for sd in seeds])

    y_desc_s, e_desc_s, y_morg_s, e_morg_s = [], [], [], []
    gap_desc, lo_desc, hi_desc, rel_desc = [], [], [], []
    gap_morg, lo_morg, hi_morg, rel_morg = [], [], [], []

    for m in models:
        sd = seed_vec("scaffold_controlled", m, "descriptors", 897, s_seeds)
        rd = seed_vec("random", m, "descriptors", 902, r_seeds)
        sm = seed_vec("scaffold_controlled", m, "morgan", 897, s_seeds)
        rm = seed_vec("random", m, "morgan", 902, r_seeds)

        y_desc_s.append(sd.mean())
        e_desc_s.append(1.96 * sd.std(ddof=1) / np.sqrt(len(sd)))
        y_morg_s.append(sm.mean())
        e_morg_s.append(1.96 * sm.std(ddof=1) / np.sqrt(len(sm)))

        gd = float(sd.mean() - rd.mean())
        gm = float(sm.mean() - rm.mean())
        ia = rng.choice(len(sd), size=(B, len(sd)), replace=True)
        ib = rng.choice(len(rd), size=(B, len(rd)), replace=True)
        bd = sd[ia].mean(axis=1) - rd[ib].mean(axis=1)
        bm = sm[ia].mean(axis=1) - rm[ib].mean(axis=1)

        gap_desc.append(gd)
        lo_desc.append(gd - float(np.percentile(bd, 2.5)))
        hi_desc.append(float(np.percentile(bd, 97.5)) - gd)
        rel_desc.append(100.0 * gd / float(rd.mean()))

        gap_morg.append(gm)
        lo_morg.append(gm - float(np.percentile(bm, 2.5)))
        hi_morg.append(float(np.percentile(bm, 97.5)) - gm)
        rel_morg.append(100.0 * gm / float(rm.mean()))

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    x = np.arange(len(models))
    width = 0.36

    axes[0].bar(x - width / 2, y_desc_s, width, yerr=e_desc_s, capsize=3,
                label="RDKit Descriptors (20)", color="#3498db", alpha=0.88, edgecolor="#1d6fa5")
    axes[0].bar(x + width / 2, y_morg_s, width, yerr=e_morg_s, capsize=3,
                label="Morgan FP (2048-bit)", color="#e67e22", alpha=0.88, edgecolor="#b85807")
    axes[0].set_title("(a) Scaffold Test RMSE at Full Scale ($N = 897$)", fontweight="bold", fontsize=11.5, pad=8)
    axes[0].set_ylabel("Test RMSE (logS) under Scaffold Shift", fontsize=10.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=12, fontsize=9.5)
    axes[0].set_xlabel("Model Architecture", fontsize=10.5)
    axes[0].set_ylim(0, 1.65)
    axes[0].grid(True, linestyle="--", alpha=0.4, axis="y")

    axes[1].bar(x - width / 2, gap_desc, width, yerr=[lo_desc, hi_desc], capsize=3,
                label="RDKit Descriptors (20)", color="#3498db", alpha=0.88, edgecolor="#1d6fa5")
    axes[1].bar(x + width / 2, gap_morg, width, yerr=[lo_morg, hi_morg], capsize=3,
                label="Morgan FP (2048-bit)", color="#e67e22", alpha=0.88, edgecolor="#b85807")
    axes[1].axhline(0, color="black", linewidth=0.9, linestyle="--", alpha=0.7)

    for i in range(len(models)):
        axes[1].text(x[i] - width / 2, gap_desc[i] + hi_desc[i] + 0.008, f"+{rel_desc[i]:.1f}%",
                     ha="center", va="bottom", fontsize=7.8, color="#1d6fa5", fontweight="bold")
        axes[1].text(x[i] + width / 2, gap_morg[i] + hi_morg[i] + 0.008, f"+{rel_morg[i]:.1f}%",
                     ha="center", va="bottom", fontsize=7.8, color="#b85807", fontweight="bold")

    axes[1].set_title("(b) Shift Degradation Gap $\\Delta$ & Relative Increase", fontweight="bold", fontsize=11.5, pad=8)
    axes[1].set_ylabel("Shift Gap $\\Delta$ (RMSE Scaf $-$ RMSE Rand, logS)", fontsize=10.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=12, fontsize=9.5)
    axes[1].set_xlabel("Model Architecture", fontsize=10.5)
    axes[1].set_ylim(-0.04, 0.35)
    axes[1].grid(True, linestyle="--", alpha=0.4, axis="y")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, framealpha=0.95, bbox_to_anchor=(0.5, 0.995), fontsize=10.0)

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(os.path.join(FIGURES_DIR, "fig3_representation_divergence.png"), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, "fig3_representation_divergence.pdf"))
    plt.close(fig)
    print("Saved fig3_representation_divergence.(png/pdf)")


def plot_tanimoto_violins():
    """Paper Fig. 3: Nearest-neighbor Tanimoto similarity distributions across split types."""
    morgan = np.load("data/processed/features/X_morgan_2048.npy").astype(np.float32)
    with open(SPLITS_CATALOG_FILE) as f:
        catalog = json.load(f)

    def nn_tan(tr_idx, te_idx):
        A = morgan[tr_idx]
        B = morgan[te_idx]
        inter = B @ A.T
        union = A.sum(axis=1)[None, :] + B.sum(axis=1)[:, None] - inter
        sim = np.where(union > 0, inter / union, 0.0)
        return sim.max(axis=1)

    rand_sims, scaff_sims = [], []
    for s_info in catalog["splits"].values():
        stype = s_info["type"]
        if stype not in ("random", "scaffold_controlled"):
            continue
        te_sims = nn_tan(s_info["train_indices"], s_info["test_indices"])
        if stype == "random":
            rand_sims.extend(te_sims.tolist())
        else:
            scaff_sims.extend(te_sims.tolist())

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    parts = ax.violinplot([rand_sims, scaff_sims], showmeans=True, showmedians=True)

    colors = ["#3498db", "#e74c3c"]
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[i])
        pc.set_edgecolor("black")
        pc.set_alpha(0.68)

    if "cmeans" in parts:
        parts["cmeans"].set_color("black")
        parts["cmeans"].set_linewidth(2.0)
        parts["cmeans"].set_linestyle("-")
    if "cmedians" in parts:
        parts["cmedians"].set_color("#f1c40f")
        parts["cmedians"].set_linewidth(2.0)
        parts["cmedians"].set_linestyle("--")

    handles = [
        Line2D([0], [0], color="black", lw=2.0, ls="-", label="Mean"),
        Line2D([0], [0], color="#d4ac0d", lw=2.0, ls="--", label="Median"),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=2, framealpha=0.95, fontsize=9.5)

    ax.set_xticks([1, 2])
    ax.set_xticklabels([
        f"Random Split\n(Mean: {np.mean(rand_sims):.3f}, Med: {np.median(rand_sims):.3f})",
        f"Size-Controlled Scaffold\n(Mean: {np.mean(scaff_sims):.3f}, Med: {np.median(scaff_sims):.3f})",
    ], fontsize=10.5)
    ax.set_ylabel("NN Tanimoto Similarity to Train", fontsize=11.5, labelpad=8)
    ax.set_title("Distribution of Test Set Structural Distance to Train (Full Scale)", fontweight="bold", fontsize=12.5, pad=10)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.subplots_adjust(left=0.15, right=0.95, top=0.88, bottom=0.19)
    fig.savefig(os.path.join(FIGURES_DIR, "fig4_tanimoto_violins.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, "fig4_tanimoto_violins.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_tanimoto_violins.(png/pdf)")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    df = load_data()
    plot_learning_curves(df)
    plot_representation_divergence(df)
    plot_tanimoto_violins()
    print("All 3 paper figures generated successfully in figures/.")


if __name__ == "__main__":
    main()
