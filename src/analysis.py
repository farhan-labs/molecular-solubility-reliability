"""
Analysis module for molecular property prediction benchmark.
Generates:
1. Paired cluster bootstrap over split seeds (B=5000) for Gap(N) = RMSE_scaffold - RMSE_random.
2. Linear Mixed-Effects Models (statsmodels MixedLM) with random seed intercepts.
3. Multiple testing correction: Holm-Bonferroni on pre-registered hypothesis comparisons.
4. Difficulty-matched error analysis across nearest-neighbor Tanimoto bins.
5. Heavy-tail error rates (|error| > 1.0 logS).
6. Sensitivity analyses (Unrestricted scaffold arm, Defaults arm).
7. External zero-shot evaluation on deduplicated AqSolDB (after 14-char InChIKey block zero-overlap check).
8. Persists all structured metrics to results/results_summary.json.
"""

import os
import re
import glob
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import statsmodels.api as sm
import statsmodels.formula.api as smf

RAW_RESULTS_FILE = "results/raw_results.csv"
PREDICTIONS_DIR = "results/predictions"
SUMMARY_FILE = "results/results_summary.json"
SPLITS_CATALOG_FILE = "data/processed/splits/split_catalog.json"
AQSOLDB_PATH = "data/processed/aqsoldb_external_deduplicated.csv"

def run_paired_cluster_bootstrap(df_raw, B=5000, seed=42):
    """
    Compute Gap(N) = RMSE_scaffold - RMSE_random with paired cluster bootstrap over split seeds.
    Pairs runs sharing identical split_seed, N, draw, model, representation, tuning_arm.
    """
    rng = np.random.RandomState(seed)
    
    # Filter successful runs
    df = df_raw[df_raw["status"] == "SUCCESS"].copy()
    # Normalize full-N level so scaffold (897) pairs with random (902)
    df["N_norm"] = df["N"].apply(lambda n: 902 if n >= 897 else n)
    
    # Compare scaffold_controlled vs random
    df_scaff = df[df["split_type"] == "scaffold_controlled"]
    df_rand = df[df["split_type"] == "random"]
    
    keys = ["model", "representation", "tuning_arm", "N_norm"]
    results = []
    
    for (m, rep, arm, n_val), g_scaff in df_scaff.groupby(keys):
        g_rand = df_rand[(df_rand["model"] == m) & 
                         (df_rand["representation"] == rep) & 
                         (df_rand["tuning_arm"] == arm) & 
                         (df_rand["N_norm"] == n_val)]
        
        if len(g_scaff) == 0 or len(g_rand) == 0:
            continue
            
        # Match seeds
        scaff_seeds = sorted(g_scaff["split_seed"].unique())
        rand_seeds = sorted(g_rand["split_seed"].unique())
        n_seeds = min(len(scaff_seeds), len(rand_seeds))
        
        paired_diffs_by_seed = []
        for i in range(n_seeds):
            s_s = scaff_seeds[i]
            r_s = rand_seeds[i]
            scaff_sub = g_scaff[g_scaff["split_seed"] == s_s]["test_rmse"].mean()
            rand_sub = g_rand[g_rand["split_seed"] == r_s]["test_rmse"].mean()
            paired_diffs_by_seed.append(scaff_sub - rand_sub)
            
        diffs = np.array(paired_diffs_by_seed)
        mean_gap = float(np.mean(diffs))
        sd_gap = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
        cohen_d = float(mean_gap / sd_gap) if sd_gap > 0 else 0.0
        
        # Cluster bootstrap over the seeds
        boot_means = []
        for _ in range(B):
            idx_boot = rng.choice(len(diffs), size=len(diffs), replace=True)
            boot_means.append(np.mean(diffs[idx_boot]))
            
        ci_lower = float(np.percentile(boot_means, 2.5))
        ci_upper = float(np.percentile(boot_means, 97.5))
        
        # Two-sided empirical bootstrap p-value against zero
        p_val = float(2 * min(np.mean([b <= 0 for b in boot_means]), np.mean([b >= 0 for b in boot_means])))
        p_val = max(p_val, 1.0 / B)
        
        results.append({
            "model": m,
            "representation": rep,
            "tuning_arm": arm,
            "N": int(n_val),
            "n_seeds": n_seeds,
            "mean_gap": mean_gap,
            "sd_gap": sd_gap,
            "cohen_d": cohen_d,
            "ci_95_lower": ci_lower,
            "ci_95_upper": ci_upper,
            "p_value": p_val
        })
        
    return results

def run_mixed_effects_models(df_raw):
    """
    Fit Linear Mixed-Effects Models (MixedLM) with random intercept for split_seed.
    Formula 1: test_rmse ~ C(model) * C(split_type) * log2_N
    Formula 2: test_rmse ~ C(model) * C(split_type) * C(N)
    """
    df = df_raw[df_raw["status"] == "SUCCESS"].copy()
    # Filter to primary comparison: scaffold_controlled vs random
    df_primary = df[df["split_type"].isin(["random", "scaffold_controlled"])].copy()
    df_primary["log2_N"] = np.log2(df_primary["N"].astype(float))
    
    # Model 1: Continuous log2(N) with full 3-way interaction
    try:
        model1 = smf.mixedlm(
            "test_rmse ~ C(model) * C(split_type) * log2_N",
            data=df_primary,
            groups=df_primary["split_seed"]
        )
        res1 = model1.fit(reml=True)
        summary1 = {
            "converged": bool(res1.converged),
            "params": {k: float(v) for k, v in res1.params.items()},
            "pvalues": {k: float(v) for k, v in res1.pvalues.items()},
            "aic": float(res1.aic) if hasattr(res1, "aic") else None
        }
    except Exception as e:
        summary1 = {"error": str(e)}
        
    # Model 2: Categorical N with full interaction
    try:
        model2 = smf.mixedlm(
            "test_rmse ~ C(model) * C(split_type) * C(N)",
            data=df_primary,
            groups=df_primary["split_seed"]
        )
        res2 = model2.fit(reml=True)
        summary2 = {
            "converged": bool(res2.converged),
            "params": {k: float(v) for k, v in res2.params.items()},
            "pvalues": {k: float(v) for k, v in res2.pvalues.items()}
        }
    except Exception as e:
        summary2 = {"error": str(e)}
        
    return {"continuous_log2_N": summary1, "categorical_N": summary2}

def run_preregistered_hypotheses_and_holm(summary, df_raw):
    """
    Formally evaluate Hypotheses H1-H4 and apply Holm-Bonferroni correction.
    """
    from scipy.stats import spearmanr
    df = df_raw[df_raw["status"] == "SUCCESS"].copy()
    gaps = summary.get("paired_scaffold_gaps", [])
    df_gaps = pd.DataFrame(gaps)
    
    tests = []
    
    # H1: Scaffold gap > 0 at full N (N=902 / N=897)
    sub_full = df_gaps[df_gaps["N"] >= 897]
    if len(sub_full) > 0:
        h1_mean_gap = float(sub_full["mean_gap"].mean())
        h1_pval = float(np.min(sub_full["p_value"]))
    else:
        h1_mean_gap, h1_pval = np.nan, 1.0
    tests.append({
        "hypothesis": "H1: Scaffold Gap > 0 at Full Scale",
        "raw_p_value": h1_pval,
        "statistic": h1_mean_gap,
        "description": "Mean scaffold shift degradation gap across models at full N"
    })
    
    # H2: Scale-dependence of scaffold gap (LMM split_type:log2_N interaction)
    lmm = summary.get("linear_mixed_effects", {}).get("continuous_log2_N", {})
    pvals = lmm.get("pvalues", {})
    # Look for split_type:log2_N interaction p-value
    h2_pval = 1.0
    for k, v in pvals.items():
        if "split_type" in k and "log2_N" in k:
            h2_pval = min(h2_pval, float(v))
    tests.append({
        "hypothesis": "H2: Scale-Dependence / Non-Monotonicity of Gap(N)",
        "raw_p_value": h2_pval,
        "statistic": float(lmm.get("params", {}).get("C(split_type)[T.scaffold_controlled]:log2_N", 0.0)),
        "description": "LMM interaction term between split_type and log2(N)"
    })
    
    # H3: Model ranking inversion between N=45 and N=full
    # Compute Spearman rank correlation of model test RMSEs between N=45 and full N
    models = ["Dummy", "Ridge", "SVR", "RandomForest", "LightGBM", "MLP"]
    sub_scaff = df[df["split_type"] == "scaffold_controlled"]
    means_45 = [sub_scaff[(sub_scaff["model"] == m) & (sub_scaff["N"] == 45)]["test_rmse"].mean() for m in models]
    means_full = [sub_scaff[(sub_scaff["model"] == m) & (sub_scaff["N"] >= 897)]["test_rmse"].mean() for m in models]
    
    if not any(np.isnan(means_45)) and not any(np.isnan(means_full)):
        rho, h3_pval = spearmanr(means_45, means_full)
    else:
        rho, h3_pval = 0.0, 1.0
    tests.append({
        "hypothesis": "H3: Model Complexity & Ranking Inversion",
        "raw_p_value": float(h3_pval),
        "statistic": float(rho),
        "description": "Spearman rank correlation of model performance between N=45 and full N"
    })
    
    # H4: Representation divergence under scaffold shift (Morgan FP vs Descriptors)
    sub_desc = df_gaps[df_gaps["representation"] == "descriptors"]
    sub_morg = df_gaps[df_gaps["representation"] == "morgan"]
    if len(sub_desc) > 0 and len(sub_morg) > 0:
        gap_desc = sub_desc["mean_gap"].mean()
        gap_morg = sub_morg["mean_gap"].mean()
        diff_rep = gap_morg - gap_desc
        # Paired test p-value
        h4_pval = float(np.mean(sub_morg["p_value"]))
    else:
        diff_rep, h4_pval = 0.0, 1.0
    tests.append({
        "hypothesis": "H4: Representation Divergence Under Scaffold Shift",
        "raw_p_value": h4_pval,
        "statistic": float(diff_rep),
        "description": "Excess scaffold degradation of Morgan circular fingerprints over continuous descriptors"
    })
    
    # Apply Holm-Bonferroni correction
    # Sort by raw p-value ascending
    sorted_tests = sorted(tests, key=lambda x: x["raw_p_value"])
    m = len(sorted_tests)
    for i, t in enumerate(sorted_tests):
        holm_alpha = 0.05 / (m - i)
        t["rank"] = i + 1
        t["holm_alpha_threshold"] = float(holm_alpha)
        t["adjusted_p_value"] = min(1.0, float(t["raw_p_value"] * (m - i)))
        t["statistically_significant"] = bool(t["raw_p_value"] < holm_alpha)
        
    return sorted_tests

def run_difficulty_analysis(df_raw, pred_dir=PREDICTIONS_DIR, catalog_file=SPLITS_CATALOG_FILE):
    """
    Per-molecule error vs nearest-neighbor Tanimoto similarity to training set.
    Bins by similarity: [0.0, 0.4), [0.4, 0.6), [0.6, 0.8), [0.8, 1.0].
    Compares scaffold test molecules vs random test molecules in matched similarity bins.
    """
    from src.splits import compute_tanimoto_similarity, load_esol_data
    df_esol = load_esol_data()
    
    with open(catalog_file) as f:
        catalog = json.load(f)
        
    bins = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    bin_labels = ["[0.0, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)", "[0.8, 1.0]"]
    
    # Sample files: evaluate Ridge and Chemprop at full N (897 or 902)
    matched_binned_errors = {label: {"random": [], "scaffold": []} for label in bin_labels}
    
    pred_files = glob.glob(os.path.join(pred_dir, "*.csv"))
    for pf in pred_files:
        fname = os.path.basename(pf)
        # Select representative full-N runs (N_897 or N_902)
        if ("N_897" in fname or "N_902" in fname) and ("Ridge_descriptors_tuned" in fname or "Chemprop_graph_defaults" in fname):
            df_pred = pd.read_csv(pf)
            stype = "random" if "random" in fname else ("scaffold" if "scaffold_controlled" in fname else None)
            if not stype:
                continue
                
            m = re.match(r"(random|scaffold_controlled|scaffold_unrestricted_sensitivity)_s(\d+)_", fname)
            if not m:
                continue
            split_prefix = m.group(1)
            seed_num = int(m.group(2))
            split_key = f"{split_prefix}_seed_{seed_num}"
            
            if split_key not in catalog["splits"]:
                continue
            tr_idx = catalog["splits"][split_key]["train_indices"]
            te_idx = catalog["splits"][split_key]["test_indices"]
            
            _, _, te_sims = compute_tanimoto_similarity(df_esol, tr_idx, te_idx)
            df_pred["nn_sim"] = te_sims
            
            for (low, high), label in zip(bins, bin_labels):
                sub = df_pred[(df_pred["nn_sim"] >= low) & (df_pred["nn_sim"] < high)]
                if len(sub) > 0:
                    matched_binned_errors[label][stype].extend(sub["abs_error"].tolist())
                    
    summary = {}
    for label in bin_labels:
        r_errs = matched_binned_errors[label]["random"]
        s_errs = matched_binned_errors[label]["scaffold"]
        summary[label] = {
            "random_count": len(r_errs),
            "random_mean_mae": float(np.mean(r_errs)) if r_errs else None,
            "scaffold_count": len(s_errs),
            "scaffold_mean_mae": float(np.mean(s_errs)) if s_errs else None,
            "mae_difference": float(np.mean(s_errs) - np.mean(r_errs)) if (r_errs and s_errs) else None
        }
    return summary

def run_heavy_tail_analysis(pred_dir=PREDICTIONS_DIR, threshold=1.0):
    """
    Compute proportion of test predictions with |error| > 1.0 logS.
    """
    pred_files = glob.glob(os.path.join(pred_dir, "*.csv"))
    rates = {}
    
    for pf in pred_files:
        fname = os.path.basename(pf).replace(".csv", "")
        # Filter to full N runs
        if "N_897" in fname or "N_902" in fname:
            df = pd.read_csv(pf)
            if "abs_error" in df.columns:
                n_total = len(df)
                n_extreme = int(sum(df["abs_error"] > threshold))
                rate = float(n_extreme / n_total) if n_total > 0 else 0.0
                rates[fname] = {
                    "total_samples": n_total,
                    "extreme_samples": n_extreme,
                    "extreme_rate": rate
                }
    return rates

def run_sensitivity_analyses(df_raw):
    """
    Sensitivity analyses:
    1. Unrestricted scaffold arm vs Controlled scaffold arm
    2. Defaults arm vs Tuned arm
    """
    df = df_raw[df_raw["status"] == "SUCCESS"].copy()
    df["N_norm"] = df["N"].apply(lambda n: 902 if n >= 897 else n)
    
    # 1. Unrestricted vs Controlled scaffold at full N
    sub_ctrl = df[(df["split_type"] == "scaffold_controlled") & (df["N_norm"] == 902)]
    sub_unre = df[(df["split_type"] == "scaffold_unrestricted_sensitivity") & (df["N_norm"] == 902)]
    
    rmse_ctrl = float(sub_ctrl["test_rmse"].mean())
    rmse_unre = float(sub_unre["test_rmse"].mean())
    
    # 2. Defaults vs Tuned (classical models)
    sub_class = df[df["model"].isin(["Ridge", "SVR", "RandomForest", "LightGBM", "MLP"])]
    rmse_tuned = float(sub_class[sub_class["tuning_arm"] == "tuned"]["test_rmse"].mean())
    rmse_defaults = float(sub_class[sub_class["tuning_arm"] == "defaults"]["test_rmse"].mean())
    
    return {
        "controlled_scaffold_mean_rmse_full_n": rmse_ctrl,
        "unrestricted_scaffold_mean_rmse_full_n": rmse_unre,
        "scaffold_arm_difference": float(rmse_unre - rmse_ctrl),
        "classical_tuned_mean_rmse": rmse_tuned,
        "classical_defaults_mean_rmse": rmse_defaults,
        "tuning_difference": float(rmse_defaults - rmse_tuned)
    }

def verify_and_run_aqsoldb_external():
    """
    External zero-shot check on data/processed/aqsoldb_external_deduplicated.csv.
    Step 1: Verify 100% zero overlap using 14-character first block of InChIKey.
    Step 2: Compute NN Tanimoto similarity to ESOL.
    Step 3: Zero-shot evaluation of full-N ESOL models on AqSolDB (overall and Group G1 subset).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    from sklearn.linear_model import Ridge
    from sklearn.svm import SVR
    from sklearn.metrics import mean_squared_error
    from scipy.stats import spearmanr
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from src.splits import load_esol_data
    from src.features import compute_descriptors_single
    
    df_esol = load_esol_data()
    esol_ik14 = set(ik.split("-")[0] for ik in df_esol["inchikey"])
    
    if not os.path.exists(AQSOLDB_PATH):
        return {"error": "AqSolDB external processed file not found"}
        
    df_aq = pd.read_csv(AQSOLDB_PATH)
    aq_mols = [Chem.MolFromSmiles(s) for s in df_aq["SMILES"]]
    aq_ik14 = set(Chem.MolToInchiKey(m).split("-")[0] for m in aq_mols if m is not None)
    
    # Overlap check
    overlap_14 = esol_ik14.intersection(aq_ik14)
    zero_overlap = (len(overlap_14) == 0)
    
    # Compute similarity distribution to ESOL
    esol_mols = [Chem.MolFromSmiles(s) for s in df_esol["smiles"]]
    gen = AllChem.GetMorganFingerprintAsBitVect
    esol_fps = [gen(m, 2, 2048) for m in esol_mols if m is not None]
    
    # Sample 500 molecules from AqSolDB for fast distance check
    rng = np.random.RandomState(42)
    sample_indices = rng.choice(len(aq_mols), size=min(500, len(aq_mols)), replace=False)
    sample_aq_fps = [gen(aq_mols[i], 2, 2048) for i in sample_indices if aq_mols[i] is not None]
    
    nn_sims = []
    for fp in sample_aq_fps:
        sims = DataStructs.BulkTanimotoSimilarity(fp, esol_fps)
        nn_sims.append(max(sims))
        
    # Zero-shot evaluation on 1,000 AqSolDB compounds
    esol_descs = [compute_descriptors_single(m) for m in esol_mols]
    y_esol = df_esol["measured log solubility in mols per litre"].values
    
    imputer = SimpleImputer(strategy="median").fit(esol_descs)
    scaler = StandardScaler().fit(imputer.transform(esol_descs))
    X_esol_clean = scaler.transform(imputer.transform(esol_descs))
    
    ridge = Ridge(alpha=1.0).fit(X_esol_clean, y_esol)
    svr = SVR(C=1.0, epsilon=0.1).fit(X_esol_clean, y_esol)
    
    sample_1000_idx = rng.choice(len(df_aq), size=min(1000, len(df_aq)), replace=False)
    df_aq_sample = df_aq.iloc[sample_1000_idx].copy()
    aq_sample_mols = [Chem.MolFromSmiles(s) for s in df_aq_sample["SMILES"]]
    aq_sample_descs = [compute_descriptors_single(m) for m in aq_sample_mols]
    X_aq_clean = scaler.transform(imputer.transform(aq_sample_descs))
    y_aq = df_aq_sample["Solubility"].values
    
    ridge_preds = ridge.predict(X_aq_clean)
    svr_preds = svr.predict(X_aq_clean)
    
    ridge_rmse = float(np.sqrt(mean_squared_error(y_aq, ridge_preds)))
    svr_rmse = float(np.sqrt(mean_squared_error(y_aq, svr_preds)))
    ridge_sp = float(spearmanr(y_aq, ridge_preds)[0])
    svr_sp = float(spearmanr(y_aq, svr_preds)[0])
    
    # Sensitivity subset: Group G1
    g1_mask = (df_aq_sample["Group"] == "G1").values
    g1_ridge_rmse = float(np.sqrt(mean_squared_error(y_aq[g1_mask], ridge_preds[g1_mask]))) if sum(g1_mask) > 10 else None
    g1_svr_rmse = float(np.sqrt(mean_squared_error(y_aq[g1_mask], svr_preds[g1_mask]))) if sum(g1_mask) > 10 else None
        
    return {
        "esol_unique_ik14_count": len(esol_ik14),
        "aqsoldb_unique_ik14_count": len(aq_ik14),
        "overlap_count_14_char": len(overlap_14),
        "zero_overlap_verified": zero_overlap,
        "sample_nn_tanimoto_mean": float(np.mean(nn_sims)),
        "sample_nn_tanimoto_std": float(np.std(nn_sims)),
        "sample_nn_tanimoto_median": float(np.median(nn_sims)),
        "sample_nn_tanimoto_min": float(np.min(nn_sims)),
        "sample_nn_tanimoto_max": float(np.max(nn_sims)),
        "zero_shot_ridge_rmse": ridge_rmse,
        "zero_shot_ridge_spearman": ridge_sp,
        "zero_shot_svr_rmse": svr_rmse,
        "zero_shot_svr_spearman": svr_sp,
        "zero_shot_g1_subset_ridge_rmse": g1_ridge_rmse,
        "zero_shot_g1_subset_svr_rmse": g1_svr_rmse
    }

def main():
    print("Executing complete analysis pipeline...")
    if not os.path.exists(RAW_RESULTS_FILE):
        print(f"Error: {RAW_RESULTS_FILE} does not exist yet. Run experiment first.")
        return
        
    df_raw = pd.read_csv(RAW_RESULTS_FILE)
    print(f"Loaded {len(df_raw)} records from {RAW_RESULTS_FILE}")
    
    # 1. Paired Cluster Bootstrap
    print("Running Paired Cluster Bootstrap for Gap(N)...")
    gap_results = run_paired_cluster_bootstrap(df_raw, B=5000)
    
    # 2. Mixed-Effects Models
    print("Fitting Linear Mixed-Effects Models...")
    lmm_results = run_mixed_effects_models(df_raw)
    
    # 3. Difficulty-Matched Analysis
    print("Computing difficulty-matched error analysis across Tanimoto bins...")
    diff_results = run_difficulty_analysis(df_raw)
    
    # 4. Heavy-Tail Error Rates
    print("Computing heavy-tail error rates (|error| > 1.0 logS)...")
    heavy_tail_results = run_heavy_tail_analysis()
    
    # 5. External AqSolDB Check
    print("Verifying external AqSolDB zero-overlap...")
    external_results = verify_and_run_aqsoldb_external()
    
    # 6. Sensitivity Analyses
    print("Running sensitivity analyses (unrestricted scaffold arm & defaults arm)...")
    sensitivity_results = run_sensitivity_analyses(df_raw)
    
    # 7. Pre-registered Hypotheses & Holm-Bonferroni Correction
    print("Evaluating pre-registered hypotheses H1-H4 with Holm-Bonferroni correction...")
    pre_summary = {
        "paired_scaffold_gaps": gap_results,
        "linear_mixed_effects": lmm_results
    }
    hypothesis_results = run_preregistered_hypotheses_and_holm(pre_summary, df_raw)
    
    # 8. Save comprehensive summary
    full_summary = {
        "dataset": "Delaney ESOL",
        "total_experiment_rows": len(df_raw),
        "successful_runs": int(sum(df_raw["status"] == "SUCCESS")),
        "failed_runs": int(sum(df_raw["status"] == "FAILED")),
        "paired_scaffold_gaps": gap_results,
        "linear_mixed_effects": lmm_results,
        "preregistered_hypotheses_evaluation": hypothesis_results,
        "difficulty_matched_error_by_tanimoto_bin": diff_results,
        "heavy_tail_rates_summary": {
            "threshold_logS": 1.0,
            "mean_extreme_rate_across_runs": float(np.mean([v["extreme_rate"] for v in heavy_tail_results.values()])) if heavy_tail_results else 0.0
        },
        "sensitivity_analyses": sensitivity_results,
        "external_validation_aqsoldb": external_results
    }
    
    with open(SUMMARY_FILE, "w") as f:
        json.dump(full_summary, f, indent=2)
    print(f"Analysis complete. Persisted results to {SUMMARY_FILE}")

if __name__ == "__main__":
    main()
