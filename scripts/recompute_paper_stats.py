#!/usr/bin/env python3
"""
Standalone verification script for all empirical statistics reported in the ICAAD 2026 paper:
- Defaults-arm Table 1 (N=45, N=90, full N, cluster-bootstrap CIs B=10,000, Phipson-Smyth p, 12-row Holm p_adj)
- Aggregate H1 (11 non-Dummy defaults; 21 non-Dummy sensitivity; unrestricted sensitivity)
- H2 seed-averaged REML LMM omnibus Wald tests (pooled, descriptors+Chemprop, Morgan)
- H3 Spearman rank correlations (N=45 vs. full N)
- Exploratory H4 representation contrast (Morgan vs. descriptors)
- Full-scale nearest-neighbor Tanimoto comparisons and 120-log binned MAE checks
"""

import csv
import glob
import json
import os
import re
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, mannwhitneyu, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def fit_reml_lmm_wald(y_vec, X_mat, groups, inter_indices):
    """Exact REML LMM with single cluster random intercept (split_seed) and omnibus Wald test."""
    uniq, g_idx = np.unique(groups, return_inverse=True)
    n, p = X_mat.shape

    def neg_reml_ll(log_ratio):
        d = np.exp(log_ratio)
        XtViX = np.zeros((p, p))
        XtViy = np.zeros(p)
        yViy = 0.0
        log_det_V = 0.0
        for g in range(len(uniq)):
            m = (g_idx == g)
            ng = int(m.sum())
            Xg = X_mat[m]
            yg = y_vec[m]
            c = d / (1.0 + d * ng)
            sumX = Xg.sum(axis=0)
            sumy = float(yg.sum())
            XtViX += Xg.T @ Xg - c * np.outer(sumX, sumX)
            XtViy += Xg.T @ yg - c * sumX * sumy
            yViy += float(yg @ yg) - c * (sumy ** 2)
            log_det_V += np.log(1.0 + d * ng)
        beta = np.linalg.solve(XtViX, XtViy)
        sigma2 = (yViy - float(beta @ XtViy)) / (n - p)
        _, log_det_xvx = np.linalg.slogdet(XtViX)
        return (n - p) * np.log(sigma2) + log_det_V + log_det_xvx

    res = minimize_scalar(neg_reml_ll, bounds=(-20.0, 10.0), method="bounded")
    d = np.exp(res.x)
    XtViX = np.zeros((p, p))
    XtViy = np.zeros(p)
    yViy = 0.0
    for g in range(len(uniq)):
        m = (g_idx == g)
        ng = int(m.sum())
        Xg = X_mat[m]
        yg = y_vec[m]
        c = d / (1.0 + d * ng)
        sumX = Xg.sum(axis=0)
        sumy = float(yg.sum())
        XtViX += Xg.T @ Xg - c * np.outer(sumX, sumX)
        XtViy += Xg.T @ yg - c * sumX * sumy
        yViy += float(yg @ yg) - c * (sumy ** 2)
    beta = np.linalg.solve(XtViX, XtViy)
    sigma2 = (yViy - float(beta @ XtViy)) / (n - p)
    cov_beta = sigma2 * np.linalg.inv(XtViX)

    b_sub = beta[inter_indices]
    C_sub = cov_beta[np.ix_(inter_indices, inter_indices)]
    wald_chi2 = float(b_sub @ np.linalg.solve(C_sub, b_sub))
    p_wald = float(chi2.sf(wald_chi2, df=len(inter_indices)))
    return beta, wald_chi2, len(inter_indices), p_wald


def compute_empirical_metrics():
    """Compute exact seed-level Table 1, Table 2, LMM, Tanimoto, binned MAE, and text metrics."""
    with open("results/raw_results.csv") as f:
        rows = [
            r for r in csv.DictReader(f)
            if not str(r["run_id"]).startswith("audit_") and r["status"] == "SUCCESS"
        ]
    assert len(rows) == 11250, f"Expected 11250 design rows, found {len(rows)}"

    with open("results/results_summary.json") as f:
        rs = json.load(f)
    with open("data/processed/splits/split_catalog.json") as f:
        sc = json.load(f)
    morgan = np.load("data/processed/features/X_morgan_2048.npy").astype(np.float32)

    has_ring = []
    with open("data/processed/esol_cleaned.csv") as f:
        for row in csv.DictReader(f):
            has_ring.append(row["has_ring"] == "True")
    has_ring = np.array(has_ring, dtype=bool)

    s_seeds = sorted({int(r["split_seed"]) for r in rows if r["split_type"] == "scaffold_controlled"})
    r_seeds = sorted({int(r["split_seed"]) for r in rows if r["split_type"] == "random"})
    u_seeds = sorted({int(r["split_seed"]) for r in rows if r["split_type"] == "scaffold_unrestricted_sensitivity"})
    assert len(s_seeds) == 10 and len(r_seeds) == 10 and len(u_seeds) == 10

    def seed_means(stype, model, rep, arm, n_val, seeds):
        out = []
        for sd in seeds:
            vals = [
                float(r["test_rmse"]) for r in rows
                if r["split_type"] == stype and r["model"] == model
                and r["representation"] == rep and r["tuning_arm"] == arm
                and int(r["N"]) == n_val and int(r["split_seed"]) == sd
            ]
            out.append(float(np.mean(vals)))
        return np.array(out)

    def phipson_smyth_p(boots, B=10000):
        r_count = int(min(np.sum(boots <= 0), np.sum(boots >= 0)))
        return min(1.0, float(2.0 * (r_count + 1) / (B + 1)))

    rng = np.random.RandomState(42)
    B = 10000
    table1_configs = [
        ("Chemprop", "Chemprop D-MPNN", "graph", "Graph", "defaults"),
        ("RandomForest", "Random Forest", "descriptors", "Desc (20)", "defaults"),
        ("LightGBM", "LightGBM", "descriptors", "Desc (20)", "defaults"),
        ("SVR", "SVR (RBF)", "descriptors", "Desc (20)", "defaults"),
        ("Ridge", "Ridge", "descriptors", "Desc (20)", "defaults"),
        ("MLP", "MLP (2-layer)", "descriptors", "Desc (20)", "defaults"),
        ("RandomForest", "Random Forest", "morgan", "Morgan", "defaults"),
        ("LightGBM", "LightGBM", "morgan", "Morgan", "defaults"),
        ("SVR", "SVR (RBF)", "morgan", "Morgan", "defaults"),
        ("Ridge", "Ridge", "morgan", "Morgan", "defaults"),
        ("MLP", "MLP (2-layer)", "morgan", "Morgan", "defaults"),
        ("Dummy", "Dummy Baseline", "descriptors", "Prior Mean", "defaults"),
    ]

    t1_rows = []
    for m_key, m_disp, rep_key, rep_disp, arm in table1_configs:
        r45 = float(np.mean(seed_means("random", m_key, rep_key, arm, 45, r_seeds)))
        s45 = float(np.mean(seed_means("scaffold_controlled", m_key, rep_key, arm, 45, s_seeds)))
        r90 = float(np.mean(seed_means("random", m_key, rep_key, arm, 90, r_seeds)))
        s90 = float(np.mean(seed_means("scaffold_controlled", m_key, rep_key, arm, 90, s_seeds)))
        rv = seed_means("random", m_key, rep_key, arm, 902, r_seeds)
        sv = seed_means("scaffold_controlled", m_key, rep_key, arm, 897, s_seeds)
        r902, s897 = float(np.mean(rv)), float(np.mean(sv))
        gap = s897 - r902
        rel_pct = 100.0 * gap / r902
        ia = rng.choice(len(sv), size=(B, len(sv)), replace=True)
        ib = rng.choice(len(rv), size=(B, len(rv)), replace=True)
        boots = sv[ia].mean(axis=1) - rv[ib].mean(axis=1)
        t1_rows.append({
            "model_key": m_key,
            "model_disp": m_disp,
            "rep_disp": rep_disp,
            "r45": r45,
            "s45": s45,
            "r90": r90,
            "s90": s90,
            "r902": r902,
            "s897": s897,
            "gap": gap,
            "rel_pct": rel_pct,
            "ci_l": float(np.percentile(boots, 2.5)),
            "ci_u": float(np.percentile(boots, 97.5)),
            "p_raw": phipson_smyth_p(boots, B),
        })

    order = sorted(range(len(t1_rows)), key=lambda i: t1_rows[i]["p_raw"])
    running_max = 0.0
    for rank_idx, row_idx in enumerate(order):
        adj = min(1.0, t1_rows[row_idx]["p_raw"] * (len(t1_rows) - rank_idx))
        running_max = max(running_max, adj)
        t1_rows[row_idx]["p_adj"] = running_max

    sig_11_raw = sum(1 for r in t1_rows if r["model_key"] != "Dummy" and r["p_raw"] < 0.05)
    sig_11_adj = sum(1 for r in t1_rows if r["model_key"] != "Dummy" and r["p_adj"] < 0.05)

    all_configs = sorted({(r["model"], r["representation"], r["tuning_arm"]) for r in rows})
    non_dummy_21 = [c for c in all_configs if c[0] != "Dummy"]
    non_dummy_def_11 = [c for c in non_dummy_21 if c[2] == "defaults"]
    assert len(all_configs) == 25 and len(non_dummy_21) == 21 and len(non_dummy_def_11) == 11

    def agg_cluster_boot(cfg_list, st_a="scaffold_controlled", st_b="random",
                         seeds_a=s_seeds, seeds_b=r_seeds, n_a=897, n_b=902):
        va = np.zeros(len(seeds_a))
        vb = np.zeros(len(seeds_b))
        for m_k, rep_k, arm_k in cfg_list:
            va += seed_means(st_a, m_k, rep_k, arm_k, n_a, seeds_a)
            vb += seed_means(st_b, m_k, rep_k, arm_k, n_b, seeds_b)
        va /= len(cfg_list)
        vb /= len(cfg_list)
        obs = float(np.mean(va) - np.mean(vb))
        ia = rng.choice(len(va), size=(B, len(va)), replace=True)
        ib = rng.choice(len(vb), size=(B, len(vb)), replace=True)
        boots = va[ia].mean(axis=1) - vb[ib].mean(axis=1)
        return obs, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), phipson_smyth_p(boots, B)

    h1_def11 = agg_cluster_boot(non_dummy_def_11)
    h1_nd21 = agg_cluster_boot(non_dummy_21)
    h1_all25 = agg_cluster_boot(all_configs)
    unrestr_def11 = agg_cluster_boot(non_dummy_def_11, "scaffold_unrestricted_sensitivity", "random", u_seeds, r_seeds, 897, 902)
    unrestr_all25 = agg_cluster_boot(all_configs, "scaffold_unrestricted_sensitivity", "random", u_seeds, r_seeds, 897, 902)

    sig_21 = 0
    for m_k, rep_k, arm_k in non_dummy_21:
        sv = seed_means("scaffold_controlled", m_k, rep_k, arm_k, 897, s_seeds)
        rv = seed_means("random", m_k, rep_k, arm_k, 902, r_seeds)
        ia = rng.choice(len(sv), size=(B, len(sv)), replace=True)
        ib = rng.choice(len(rv), size=(B, len(rv)), replace=True)
        if phipson_smyth_p(sv[ia].mean(axis=1) - rv[ib].mean(axis=1), B) < 0.05:
            sig_21 += 1

    models5 = ["Ridge", "SVR", "RandomForest", "LightGBM", "MLP"]

    def rep_contrast_boot(arm_k):
        sv_m = np.mean([seed_means("scaffold_controlled", m, "morgan", arm_k, 897, s_seeds) for m in models5], axis=0)
        rv_m = np.mean([seed_means("random", m, "morgan", arm_k, 902, r_seeds) for m in models5], axis=0)
        sv_d = np.mean([seed_means("scaffold_controlled", m, "descriptors", arm_k, 897, s_seeds) for m in models5], axis=0)
        rv_d = np.mean([seed_means("random", m, "descriptors", arm_k, 902, r_seeds) for m in models5], axis=0)
        obs_morg = float(np.mean(sv_m) - np.mean(rv_m))
        obs_desc = float(np.mean(sv_d) - np.mean(rv_d))
        obs = obs_morg - obs_desc
        ia = rng.choice(len(s_seeds), size=(B, len(s_seeds)), replace=True)
        ib = rng.choice(len(r_seeds), size=(B, len(r_seeds)), replace=True)
        boots = (sv_m[ia].mean(axis=1) - rv_m[ib].mean(axis=1)) - (sv_d[ia].mean(axis=1) - rv_d[ib].mean(axis=1))
        rel_d = [100.0 * (seed_means("scaffold_controlled", m, "descriptors", arm_k, 897, s_seeds).mean() -
                          seed_means("random", m, "descriptors", arm_k, 902, r_seeds).mean()) /
                 seed_means("random", m, "descriptors", arm_k, 902, r_seeds).mean() for m in models5]
        rel_m = [100.0 * (seed_means("scaffold_controlled", m, "morgan", arm_k, 897, s_seeds).mean() -
                          seed_means("random", m, "morgan", arm_k, 902, r_seeds).mean()) /
                 seed_means("random", m, "morgan", arm_k, 902, r_seeds).mean() for m in models5]
        return (
            obs_morg, obs_desc, obs,
            float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)),
            phipson_smyth_p(boots, B),
            float(np.mean(sv_d)), float(np.mean(sv_m)),
            min(rel_d), max(rel_d), float(np.mean(rel_d)),
            min(rel_m), max(rel_m), float(np.mean(rel_m)),
        )

    h4_tuned = rep_contrast_boot("tuned")
    h4_defaults = rep_contrast_boot("defaults")

    agg_rows = {}
    for r in rows:
        if r["split_type"] not in ("random", "scaffold_controlled"):
            continue
        key = (r["split_type"], int(r["split_seed"]), int(r["N"]), r["model"], r["representation"], r["tuning_arm"])
        agg_rows.setdefault(key, []).append(float(r["test_rmse"]))

    def run_seed_lmm(filter_fn, models_ord):
        recs = [(k, float(np.mean(v))) for k, v in agg_rows.items() if filter_fn(k)]
        y_vec = np.array([val for _, val in recs])
        groups = np.array([k[1] for k, _ in recs])
        m_arr = np.array([k[3] for k, _ in recs])
        sc_arr = np.array([1.0 if k[0] == "scaffold_controlled" else 0.0 for k, _ in recs])
        l2_arr = np.log2(np.array([float(k[2]) for k, _ in recs]))

        cols = [("Intercept", np.ones(len(recs)))]
        for m in models_ord[1:]:
            cols.append((f"M_{m}", (m_arr == m).astype(float)))
        cols.append(("scaf", sc_arr))
        for m in models_ord[1:]:
            cols.append((f"M_{m}:scaf", (m_arr == m).astype(float) * sc_arr))
        cols.append(("log2_N", l2_arr))
        for m in models_ord[1:]:
            cols.append((f"M_{m}:log2_N", (m_arr == m).astype(float) * l2_arr))
        cols.append(("scaf:log2_N", sc_arr * l2_arr))
        for m in models_ord[1:]:
            cols.append((f"M_{m}:scaf:log2_N", (m_arr == m).astype(float) * sc_arr * l2_arr))
        names = [c[0] for c in cols]
        X_mat = np.column_stack([c[1] for c in cols])
        inter_idx = [i for i, nm in enumerate(names) if "scaf:log2_N" in nm]
        beta, chi2_v, df_v, p_v = fit_reml_lmm_wald(y_vec, X_mat, groups, inter_idx)
        return float(beta[names.index("scaf:log2_N")]), chi2_v, df_v, p_v

    lmm_pooled = run_seed_lmm(lambda k: True, ["Chemprop", "Dummy", "LightGBM", "MLP", "RandomForest", "Ridge", "SVR"])
    lmm_desc = run_seed_lmm(
        lambda k: k[3] != "Dummy" and k[4] in ("descriptors", "graph"),
        ["Chemprop", "LightGBM", "MLP", "RandomForest", "Ridge", "SVR"],
    )
    lmm_morg = run_seed_lmm(
        lambda k: k[3] != "Dummy" and k[4] == "morgan",
        ["LightGBM", "MLP", "RandomForest", "Ridge", "SVR"],
    )

    m_all6 = ["Dummy", "Ridge", "SVR", "RandomForest", "LightGBM", "MLP"]
    v45_a = [np.mean([float(r["test_rmse"]) for r in rows if r["split_type"] == "scaffold_controlled" and r["model"] == m and int(r["N"]) == 45]) for m in m_all6]
    vf_a = [np.mean([float(r["test_rmse"]) for r in rows if r["split_type"] == "scaffold_controlled" and r["model"] == m and int(r["N"]) >= 897]) for m in m_all6]
    rho_h3_proto, p_h3_proto = spearmanr(v45_a, vf_a)

    v45_no = [seed_means("scaffold_controlled", m, "descriptors", "tuned", 45, s_seeds).mean() for m in models5]
    vf_no = [seed_means("scaffold_controlled", m, "descriptors", "tuned", 897, s_seeds).mean() for m in models5]
    rho_h3_no_dummy, p_h3_no_dummy = spearmanr(v45_no, vf_no)

    v45_cp = [seed_means("scaffold_controlled", m, "descriptors", "defaults", 45, s_seeds).mean() for m in models5] + [
        seed_means("scaffold_controlled", "Chemprop", "graph", "defaults", 45, s_seeds).mean()
    ]
    vf_cp = [seed_means("scaffold_controlled", m, "descriptors", "defaults", 897, s_seeds).mean() for m in models5] + [
        seed_means("scaffold_controlled", "Chemprop", "graph", "defaults", 897, s_seeds).mean()
    ]
    rho_h3_cp, p_h3_cp = spearmanr(v45_cp, vf_cp)

    conf_raw = [h1_def11[3], lmm_pooled[3], float(p_h3_cp)]
    conf_order = sorted(range(3), key=lambda i: conf_raw[i])
    conf_adj = [0.0, 0.0, 0.0]
    run_max = 0.0
    for rk, idx in enumerate(conf_order):
        run_max = max(run_max, min(1.0, conf_raw[idx] * (3 - rk)))
        conf_adj[idx] = run_max

    def nn_tan(tr, te):
        A, B_mat = morgan[tr], morgan[te]
        inter = B_mat @ A.T
        union = A.sum(axis=1)[None, :] + B_mat.sum(axis=1)[:, None] - inter
        return np.where(union > 0, inter / union, 0.0).max(axis=1)

    r_tan_f, s_tan_f, r_tan_45, s_tan_45 = [], [], [], []
    s_cyc8, s_acyc8, s_all8, r_all8 = [], [], [], []
    for v in sc["splits"].values():
        if v["type"] in ("random", "scaffold_controlled"):
            te = np.array(v["test_indices"])
            sims_f = nn_tan(v["train_indices"], te)
            s45 = np.mean([nn_tan(v["subsamples"][d]["N_45"], te).mean() for d in ("draw_0", "draw_1", "draw_2")])
            if v["type"] == "random":
                r_tan_f.append(float(sims_f.mean()))
                r_tan_45.append(float(s45))
                r_all8.append(float((sims_f >= 0.8).mean()))
            else:
                s_tan_f.append(float(sims_f.mean()))
                s_tan_45.append(float(s45))
                s_all8.append(float((sims_f >= 0.8).mean()))
                s_cyc8.append(float((sims_f[has_ring[te]] >= 0.8).mean()))
                s_acyc8.append(float((sims_f[~has_ring[te]] >= 0.8).mean()))
    _, tan_mwu_p = mannwhitneyu(r_tan_f, s_tan_f, alternative="two-sided")

    bins = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)]
    bin_labels = ["[0.0, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)", "[0.8, 1.0]"]
    seed_bin = {lb: {"random": {}, "scaffold_controlled": {}} for lb in bin_labels}
    counts_tot = {"random": 0, "scaffold_controlled": 0}
    counts_low = {"random": 0, "scaffold_controlled": 0}
    for pf in sorted(glob.glob("results/predictions/*.csv")):
        fn = os.path.basename(pf)
        if ("N_897" in fn or "N_902" in fn) and ("Ridge_descriptors_tuned" in fn or "Chemprop_graph_defaults" in fn):
            mt = re.match(r"(random|scaffold_controlled)_s(\d+)_", fn)
            if not mt:
                continue
            sp, sd = mt.group(1), int(mt.group(2))
            sims = nn_tan(sc["splits"][f"{sp}_seed_{sd}"]["train_indices"], sc["splits"][f"{sp}_seed_{sd}"]["test_indices"])
            with open(pf) as fp_csv:
                abs_errs = np.array([float(r["abs_error"]) for r in csv.DictReader(fp_csv)])
            counts_tot[sp] += len(abs_errs)
            counts_low[sp] += int((sims < 0.4).sum())
            for (lo, hi), lb in zip(bins, bin_labels):
                mask = (sims >= lo) & (sims < hi)
                if mask.any():
                    seed_bin[lb][sp].setdefault(sd, []).extend(abs_errs[mask].tolist())

    bin_diffs = {}
    for lb in bin_labels:
        r_arr = np.array([np.mean(v) for v in seed_bin[lb]["random"].values()])
        s_arr = np.array([np.mean(v) for v in seed_bin[lb]["scaffold_controlled"].values()])
        diff = float(s_arr.mean() - r_arr.mean())
        ia = rng.choice(len(s_arr), size=(B, len(s_arr)), replace=True)
        ib = rng.choice(len(r_arr), size=(B, len(r_arr)), replace=True)
        boots = s_arr[ia].mean(axis=1) - r_arr[ib].mean(axis=1)
        bin_diffs[lb] = (float(r_arr.mean()), float(s_arr.mean()), diff, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))

    frac_low_rand = 100.0 * counts_low["random"] / counts_tot["random"]
    frac_low_scaf = 100.0 * counts_low["scaffold_controlled"] / counts_tot["scaffold_controlled"]

    return {
        "t1_rows": t1_rows,
        "sig_11": (sig_11_raw, sig_11_adj),
        "h1_def11": h1_def11,
        "h1_nd21": h1_nd21,
        "h1_all25": h1_all25,
        "sig_21": sig_21,
        "unrestr_def11": unrestr_def11,
        "unrestr_all25": unrestr_all25,
        "h4_tuned": h4_tuned,
        "h4_defaults": h4_defaults,
        "lmm_pooled": lmm_pooled,
        "lmm_desc": lmm_desc,
        "lmm_morg": lmm_morg,
        "h3": (float(rho_h3_proto), float(p_h3_proto), float(rho_h3_no_dummy), float(p_h3_no_dummy), float(rho_h3_cp), float(p_h3_cp)),
        "conf_adj": conf_adj,
        "tan": (
            float(np.mean(r_tan_f)), float(np.std(r_tan_f, ddof=1)),
            float(np.mean(s_tan_f)), float(np.std(s_tan_f, ddof=1)),
            float(np.mean(r_tan_45)), float(np.std(r_tan_45, ddof=1)),
            float(np.mean(s_tan_45)), float(np.std(s_tan_45, ddof=1)),
            float(tan_mwu_p),
            100.0 * float(np.mean(r_all8)), 100.0 * float(np.mean(s_all8)),
            100.0 * float(np.mean(s_cyc8)), 100.0 * float(np.mean(s_acyc8)),
        ),
        "bin_diffs": bin_diffs,
        "frac_low": (frac_low_rand, frac_low_scaf),
        "ext": rs["external_validation_aqsoldb"],
    }


def main():
    os.chdir(ROOT)
    m = compute_empirical_metrics()

    print("=" * 72)
    print("ICAAD 2026 Paper Verification Summary (Recomputed from Raw Logs)")
    print("=" * 72)

    h1 = m["h1_def11"]
    lmm_p = m["lmm_pooled"]
    lmm_d = m["lmm_desc"]
    lmm_m = m["lmm_morg"]
    h3 = m["h3"]
    adj = m["conf_adj"]
    h4_t = m["h4_tuned"]
    h4_d = m["h4_defaults"]
    tan = m["tan"]
    ext = m["ext"]

    print(
        f"H1 (11 non-Dummy defaults, N_full): Delta = +{h1[0]:.3f} logS "
        f"95% CI [{h1[1]:.3f}, {h1[2]:.3f}], raw p = {h1[3]:.4f}, Holm p_adj = {adj[0]:.4f} "
        f"({m['sig_11'][1]}/11 significant)"
    )
    print(
        f"H1 Sensitivity (21 non-Dummy all):  Delta = +{m['h1_nd21'][0]:.3f} logS "
        f"95% CI [{m['h1_nd21'][1]:.3f}, {m['h1_nd21'][2]:.3f}] ({m['sig_21']}/21 nominal p < 0.05)"
    )
    print(
        f"H2 (Seed-mean REML LMM pooled):     chi2 = {lmm_p[1]:.2f}, df = {lmm_p[2]}, "
        f"raw p = {lmm_p[3]:.4f}, Holm p_adj = {adj[1]:.4f}"
    )
    print(
        f"   Stratified Desc + Chemprop LMM:  chi2 = {lmm_d[1]:.2f}, df = {lmm_d[2]}, p = {lmm_d[3]:.4f}"
    )
    print(
        f"   Stratified Morgan FP LMM:        chi2 = {lmm_m[1]:.2f}, df = {lmm_m[2]}, p = {lmm_m[3]:.6f}, "
        f"slope = +{lmm_m[0]:.4f} logS/doubling"
    )
    print(
        f"H3 (Spearman N=45 vs N_full):       rho = {h3[4]:.4f} (5 desc + Chemprop), "
        f"raw p = {h3[5]:.4f}, Holm p_adj = {adj[2]:.4f}; 5 tuned desc rho = {h3[2]:.4f}"
    )
    print(
        f"H4 Exploratory (Morgan - Desc):     Delta_rep = +{h4_t[2]:.3f} logS "
        f"95% CI [{h4_t[3]:.3f}, {h4_t[4]:.3f}], p = {h4_t[5]:.4f} (defaults +{h4_d[2]:.3f})"
    )
    print(
        f"Full-scale NN Tanimoto:             Random {tan[0]:.3f} +- {tan[1]:.3f} vs. "
        f"Scaffold {tan[2]:.3f} +- {tan[3]:.3f} (MWU p = {tan[8]:.4f})"
    )
    print(
        f"Low-sim (< 0.4) share (120 logs):   Random {m['frac_low'][0]:.1f}% vs. Scaffold {m['frac_low'][1]:.1f}%"
    )
    for lb, vals in m["bin_diffs"].items():
        print(
            f"   Tanimoto bin {lb:10s}:       diff = {vals[2]:+.3f} "
            f"[{vals[3]:+.3f}, {vals[4]:+.3f}] (Rand {vals[0]:.3f}, Scaf {vals[1]:.3f})"
        )
    print(
        f"AqSolDB Single-Fit External Check:  Ridge RMSE = {ext['zero_shot_ridge_rmse']:.3f} "
        f"(rho = {ext['zero_shot_ridge_spearman']:.3f}), "
        f"SVR RMSE = {ext['zero_shot_svr_rmse']:.3f} (rho = {ext['zero_shot_svr_spearman']:.3f})"
    )

    print("\n--- Table 1 (Defaults Arm) ---")
    print(f"{'Model':<16} {'Rep':<10} {'R(45)':>6} {'S(45)':>6} {'R(902)':>6} {'S(897)':>6} {'Gap [95% CI]':>23} {'p_adj':>8}")
    for r in m["t1_rows"]:
        ci_s = f"{r['gap']:+.3f} [{r['ci_l']:+.3f}, {r['ci_u']:+.3f}]"
        star = "*" if r["p_adj"] < 0.05 else ""
        print(
            f"{r['model_disp']:<16} {r['rep_disp']:<10} {r['r45']:6.3f} {r['s45']:6.3f} "
            f"{r['r902']:6.3f} {r['s897']:6.3f} {ci_s:>23} {r['p_adj']:7.4f}{star}"
        )


if __name__ == "__main__":
    main()
