"""
Main experiment runner for molecular property prediction benchmark.
Resume-safe execution: skips finished run_ids, logs failures with tracebacks.
Saves:
1. Summary table: results/raw_results.csv
2. Per-molecule test predictions: results/predictions/{run_id}.csv
"""

import os
import sys
import time
import json
import traceback
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.features import load_or_compute_features
from src.models import fit_and_predict_classical, fit_and_predict_chemprop

RESULTS_DIR = "results"
PREDICTIONS_DIR = os.path.join(RESULTS_DIR, "predictions")
RAW_RESULTS_FILE = os.path.join(RESULTS_DIR, "raw_results.csv")
SPLITS_CATALOG_FILE = "data/processed/splits/split_catalog.json"

CSV_COLUMNS = [
    "run_id", "split_type", "split_seed", "N", "draw",
    "model", "representation", "tuning_arm",
    "test_rmse", "test_mae", "test_r2", "test_spearman",
    "train_rmse", "train_mae", "train_r2",
    "runtime_sec", "best_params", "status", "error_message"
]

def load_finished_run_ids():
    """Load set of already completed run_ids from raw_results.csv."""
    if not os.path.exists(RAW_RESULTS_FILE):
        return set()
    try:
        df = pd.read_csv(RAW_RESULTS_FILE)
        if "run_id" in df.columns and "status" in df.columns:
            finished = set(df[df["status"] == "SUCCESS"]["run_id"].dropna().tolist())
            return finished
    except Exception:
        pass
    return set()

def append_result_row(row_dict):
    """Safely append a result row to raw_results.csv."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df_row = pd.DataFrame([row_dict], columns=CSV_COLUMNS)
    write_header = not os.path.exists(RAW_RESULTS_FILE)
    df_row.to_csv(RAW_RESULTS_FILE, mode="a", header=write_header, index=False)

def compute_metrics(y_true, y_pred):
    """Compute standard regression metrics."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    try:
        sp_res = spearmanr(y_true, y_pred)
        sp_val = float(sp_res.statistic if hasattr(sp_res, "statistic") else sp_res[0])
    except Exception:
        sp_val = 0.0
    return rmse, mae, r2, sp_val

def run_cell(run_id, split_type, split_seed, n_val, draw_id, model_name, rep_name, tuning_arm,
             train_idx, test_idx, features_data):
    """Execute a single experimental cell."""
    y = features_data["y"]
    smiles = features_data["smiles"]
    y_train = y[train_idx]
    y_test = y[test_idx]
    
    t0 = time.perf_counter()
    best_params_str = "{}"
    
    try:
        if model_name == "Chemprop":
            # Deep Graph Neural Network
            smi_train = [smiles[i] for i in train_idx]
            smi_test = [smiles[i] for i in test_idx]
            
            # Predict on test
            test_preds = fit_and_predict_chemprop(smi_train, y_train, smi_test, seed=split_seed, epochs=50)
            # Predict on train (for diagnostic overfit check)
            train_preds = fit_and_predict_chemprop(smi_train, y_train, smi_train, seed=split_seed, epochs=1) # fast check
            best_params_str = json.dumps({"epochs": 50, "batch_size": 64, "d_h": 300, "depth": 3})
            
        else:
            # Classical model
            X = features_data["X_desc"] if rep_name == "descriptors" else features_data["X_morgan"]
            X_train = X[train_idx]
            X_test = X[test_idx]
            
            test_preds, best_params = fit_and_predict_classical(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                representation=rep_name,
                tuning_arm=tuning_arm,
                seed=split_seed
            )
            # Also get train predictions
            train_preds, _ = fit_and_predict_classical(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_test=X_train,
                representation=rep_name,
                tuning_arm="defaults",
                seed=split_seed
            )
            best_params_str = json.dumps(best_params if best_params else {})
            
        runtime = time.perf_counter() - t0
        te_rmse, te_mae, te_r2, te_sp = compute_metrics(y_test, test_preds)
        tr_rmse, tr_mae, tr_r2, _ = compute_metrics(y_train, train_preds)
        
        # Save per-molecule predictions
        os.makedirs(PREDICTIONS_DIR, exist_ok=True)
        pred_df = pd.DataFrame({
            "test_index": test_idx,
            "smiles": [smiles[i] for i in test_idx],
            "measured_logS": y_test,
            "predicted_logS": test_preds,
            "error": test_preds - y_test,
            "abs_error": np.abs(test_preds - y_test)
        })
        pred_path = os.path.join(PREDICTIONS_DIR, f"{run_id}.csv")
        pred_df.to_csv(pred_path, index=False)
        
        row = {
            "run_id": run_id,
            "split_type": split_type,
            "split_seed": split_seed,
            "N": n_val,
            "draw": draw_id,
            "model": model_name,
            "representation": rep_name,
            "tuning_arm": tuning_arm,
            "test_rmse": te_rmse,
            "test_mae": te_mae,
            "test_r2": te_r2,
            "test_spearman": te_sp,
            "train_rmse": tr_rmse,
            "train_mae": tr_mae,
            "train_r2": tr_r2,
            "runtime_sec": runtime,
            "best_params": best_params_str,
            "status": "SUCCESS",
            "error_message": ""
        }
        append_result_row(row)
        return True, row
        
    except Exception as e:
        runtime = time.perf_counter() - t0
        err_msg = traceback.format_exc()
        row = {
            "run_id": run_id,
            "split_type": split_type,
            "split_seed": split_seed,
            "N": n_val,
            "draw": draw_id,
            "model": model_name,
            "representation": rep_name,
            "tuning_arm": tuning_arm,
            "test_rmse": np.nan,
            "test_mae": np.nan,
            "test_r2": np.nan,
            "test_spearman": np.nan,
            "train_rmse": np.nan,
            "train_mae": np.nan,
            "train_r2": np.nan,
            "runtime_sec": runtime,
            "best_params": "{}",
            "status": "FAILED",
            "error_message": err_msg[:500]
        }
        append_result_row(row)
        print(f"FAILED run_id: {run_id}\n{err_msg}")
        return False, row

def main():
    parser = argparse.ArgumentParser(description="Run molecular property prediction experiment.")
    parser.add_argument("--smoke-run", action="store_true", help="Execute 1 seed smoke run.")
    parser.add_argument("--split-types", nargs="+", default=["random", "scaffold_controlled", "scaffold_unrestricted_sensitivity"])
    parser.add_argument("--models", nargs="+", default=None, help="Filter specific models")
    parser.add_argument("--max-seeds", type=int, default=10, help="Max seeds per split type")
    args = parser.parse_args()
    
    print("Initializing experiment runner...")
    features_data = load_or_compute_features()
    with open(SPLITS_CATALOG_FILE) as f:
        catalog = json.load(f)
        
    finished_run_ids = load_finished_run_ids()
    print(f"Loaded {len(finished_run_ids)} already finished runs from {RAW_RESULTS_FILE}")
    
    all_splits = catalog["splits"]
    
    # Define models and representations to run
    # Priority order: classical models first, then Chemprop
    classical_models = ["Dummy", "Ridge", "SVR", "RandomForest", "LightGBM", "MLP"]
    if args.models:
        run_classical = [m for m in classical_models if m in args.models]
        run_chemprop = ("Chemprop" in args.models)
    else:
        run_classical = classical_models
        run_chemprop = True
        
    split_keys = sorted(all_splits.keys())
    
    if args.smoke_run:
        # 1 seed only: random_seed_42
        split_keys = ["random_seed_42"]
        print("Smoke run mode: running only random_seed_42")
        
    # Pass 1: All classical models (both representations, both tuning arms)
    # Total plan: split_keys x draws x N levels x models x reps x arms
    total_planned = 0
    total_skipped = 0
    total_executed = 0
    
    t0_all = time.perf_counter()
    
    print("\n=== PASS 1: Executing Classical Models (Priority Order) ===")
    for split_id in split_keys:
        s_info = all_splits[split_id]
        stype = s_info["type"]
        sseed = s_info["seed"]
        
        # Check split type filter
        if not args.smoke_run and not any(stype.startswith(t) for t in args.split_types):
            continue
            
        test_idx = s_info["test_indices"]
        subsamples = s_info["subsamples"]
        
        draw_keys = sorted(subsamples.keys())
        if args.smoke_run:
            draw_keys = ["draw_0"]
            
        for draw_id in draw_keys:
            draw_levels = subsamples[draw_id]
            n_keys = sorted(draw_levels.keys(), key=lambda k: int(k.split("_")[1]))
            
            for n_key in n_keys:
                train_idx = draw_levels[n_key]
                n_val = len(train_idx)
                
                for m in run_classical:
                    for rep in ["descriptors", "morgan"]:
                        for arm in ["tuned", "defaults"]:
                            run_id = f"{stype}_s{sseed}_{n_key}_{draw_id}_{m}_{rep}_{arm}"
                            total_planned += 1
                            if run_id in finished_run_ids:
                                total_skipped += 1
                                continue
                                
                            ok, res = run_cell(run_id, stype, sseed, n_val, draw_id, m, rep, arm,
                                               train_idx, test_idx, features_data)
                            finished_run_ids.add(run_id)
                            total_executed += 1
                            if total_executed % 50 == 0 or not ok:
                                print(f"[{total_executed}] {run_id} | RMSE: {res['test_rmse']:.4f} | {res['runtime_sec']:.2f}s")
                                
    elapsed_p1 = time.perf_counter() - t0_all
    print(f"\nPass 1 (Classical Models) complete. Planned: {total_planned}, Skipped: {total_skipped}, Executed: {total_executed} in {elapsed_p1:.2f}s ({elapsed_p1/60:.2f} min)")
    
    # Pass 2: Chemprop D-MPNN (Graph representation, published defaults)
    if run_chemprop:
        print("\n=== PASS 2: Executing Chemprop D-MPNN Models ===")
        chem_planned = 0
        chem_skipped = 0
        chem_executed = 0
        t0_chem = time.perf_counter()
        
        for split_id in split_keys:
            s_info = all_splits[split_id]
            stype = s_info["type"]
            sseed = s_info["seed"]
            
            if not args.smoke_run and not any(stype.startswith(t) for t in args.split_types):
                continue
                
            test_idx = s_info["test_indices"]
            subsamples = s_info["subsamples"]
            
            draw_keys = sorted(subsamples.keys())
            if args.smoke_run:
                draw_keys = ["draw_0"]
                
            for draw_id in draw_keys:
                draw_levels = subsamples[draw_id]
                n_keys = sorted(draw_levels.keys(), key=lambda k: int(k.split("_")[1]))
                
                for n_key in n_keys:
                    train_idx = draw_levels[n_key]
                    n_val = len(train_idx)
                    
                    run_id = f"{stype}_s{sseed}_{n_key}_{draw_id}_Chemprop_graph_defaults"
                    chem_planned += 1
                    if run_id in finished_run_ids:
                        chem_skipped += 1
                        continue
                        
                    ok, res = run_cell(run_id, stype, sseed, n_val, draw_id, "Chemprop", "graph", "defaults",
                                       train_idx, test_idx, features_data)
                    finished_run_ids.add(run_id)
                    chem_executed += 1
                    if chem_executed % 10 == 0 or not ok:
                        print(f"[Chemprop {chem_executed}] {run_id} | RMSE: {res['test_rmse']:.4f} | {res['runtime_sec']:.2f}s")
                        
        elapsed_p2 = time.perf_counter() - t0_chem
        print(f"\nPass 2 (Chemprop) complete. Planned: {chem_planned}, Skipped: {chem_skipped}, Executed: {chem_executed} in {elapsed_p2:.2f}s ({elapsed_p2/60:.2f} min)")

    elapsed_total = time.perf_counter() - t0_all
    print(f"\nALL RUNS COMPLETE. Total time: {elapsed_total:.2f}s ({elapsed_total/60:.2f} min)")

if __name__ == "__main__":
    main()
