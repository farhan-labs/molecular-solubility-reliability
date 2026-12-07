"""
Splits module for Delaney ESOL dataset.
Implements:
1. Grouping of 11 duplicate InChIKeys (22 records) to prevent duplicate leakage.
2. Stratified 80/20 handling of 317 acyclic molecules (28.10%).
3. Size-controlled scaffold splitting (test size within 226 +- 5).
4. Target distribution acceptance rule: shift <= 0.25 SD and KS p > 0.05.
5. Strictly nested training subsampling (N in {45, 90, 225, 451, full ~902}) with constant test sets.
6. Persistence of all splits with SHA-256 hashes to data/processed/splits/.
"""

import os
import json
import hashlib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import ks_2samp

RAW_ESOL_PATH = "data/raw/delaney-processed.csv"
SPLITS_DIR = "data/processed/splits"

def load_esol_data(raw_path=RAW_ESOL_PATH):
    """Load raw ESOL data and compute verified chemical structures."""
    df = pd.read_csv(raw_path)
    
    # Target variable: strictly measured solubility
    y = df["measured log solubility in mols per litre"].values
    smiles = df["smiles"].values
    
    # InChIKeys and Murcko scaffolds
    inchikeys = []
    scaffolds = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        ik = Chem.MolToInchiKey(mol) if mol else ""
        scaff = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol else ""
        inchikeys.append(ik)
        scaffolds.append(scaff)
        
    df["inchikey"] = inchikeys
    df["scaffold"] = scaffolds
    return df

def get_duplicate_inchikey_info(df):
    """Find all duplicate InChIKey index sets."""
    dup_groups = {}
    for idx, row in df.iterrows():
        ik = row["inchikey"]
        dup_groups.setdefault(ik, []).append(idx)
    return {k: v for k, v in dup_groups.items() if len(v) > 1}

def make_random_split(df, seed, target_test_size=226):
    """
    Random 80/20 split grouping duplicate InChIKeys together.
    Returns (train_indices, test_indices).
    """
    rng = np.random.RandomState(seed)
    
    # Group by InChIKey
    ik_to_indices = {}
    for idx, row in df.iterrows():
        ik_to_indices.setdefault(row["inchikey"], []).append(idx)
        
    ik_list = list(ik_to_indices.values())
    rng.shuffle(ik_list)
    
    test_idx = []
    train_idx = []
    curr_test = 0
    
    for grp in ik_list:
        if curr_test + len(grp) <= target_test_size or len(test_idx) == 0:
            test_idx.extend(grp)
            curr_test += len(grp)
        else:
            train_idx.extend(grp)
            
    return np.array(sorted(train_idx)), np.array(sorted(test_idx))

def make_scaffold_split(df, seed, target_test_size=226, allow_size_margin=5):
    """
    Size-controlled scaffold split with stratified acyclic handling.
    Groups duplicate InChIKeys naturally (identical InChIKeys share scaffolds).
    Returns (train_indices, test_indices).
    """
    rng = np.random.RandomState(seed)
    
    # Separate acyclic vs cyclic scaffolds
    scaffold_to_indices = {}
    for idx, row in df.iterrows():
        scaffold_to_indices.setdefault(row["scaffold"], []).append(idx)
        
    acyclic_indices = scaffold_to_indices.pop("", [])
    n_acyclic = len(acyclic_indices)
    target_test_acyclic = int(round(n_acyclic * 0.20)) # 63
    target_test_scaffold = target_test_size - target_test_acyclic # 163
    
    # Stratified acyclics grouped by InChIKey
    acyclic_ik_groups = {}
    for idx in acyclic_indices:
        acyclic_ik_groups.setdefault(df.loc[idx, "inchikey"], []).append(idx)
    acyclic_groups_list = list(acyclic_ik_groups.values())
    rng.shuffle(acyclic_groups_list)
    
    test_acyc = []
    train_acyc = []
    curr_acyc = 0
    for grp in acyclic_groups_list:
        if curr_acyc + len(grp) <= target_test_acyclic or len(test_acyc) == 0:
            test_acyc.extend(grp)
            curr_acyc += len(grp)
        else:
            train_acyc.extend(grp)
            
    # Cyclic scaffolds
    cyclic_scaffolds_list = list(scaffold_to_indices.values())
    rng.shuffle(cyclic_scaffolds_list)
    
    test_scaff = []
    train_scaff = []
    curr_scaff = 0
    for grp in cyclic_scaffolds_list:
        if curr_scaff + len(grp) <= target_test_scaffold + allow_size_margin:
            test_scaff.extend(grp)
            curr_scaff += len(grp)
        else:
            train_scaff.extend(grp)
            
    test_indices = sorted(test_acyc + test_scaff)
    train_indices = sorted(train_acyc + train_scaff)
    return np.array(train_indices), np.array(test_indices)

def evaluate_split_acceptance(df, train_idx, test_idx, max_shift_sd=0.25, min_ks_pval=0.05):
    """
    Evaluate acceptance rule:
    1. Test size in [221, 231] (226 +- 5)
    2. |mean(test) - mean(train)| <= 0.25 * std(train)
    3. KS test p-value > 0.05
    """
    if not (221 <= len(test_idx) <= 231):
        return False, "test_size_out_of_bounds", len(test_idx), 0.0, 0.0
        
    y = df["measured log solubility in mols per litre"].values
    y_tr = y[train_idx]
    y_te = y[test_idx]
    
    tr_mean = np.mean(y_tr)
    tr_std = np.std(y_tr)
    te_mean = np.mean(y_te)
    
    shift = abs(te_mean - tr_mean)
    shift_sd = shift / tr_std
    
    if shift_sd > max_shift_sd:
        return False, "mean_shift_exceeded", len(test_idx), shift_sd, 0.0
        
    ks_stat, ks_pval = ks_2samp(y_tr, y_te)
    if ks_pval <= min_ks_pval:
        return False, "ks_test_rejected", len(test_idx), shift_sd, ks_pval
        
    return True, "accepted", len(test_idx), shift_sd, ks_pval

def find_accepted_scaffold_seeds(df, n_accepted=10, max_search=1000):
    """Search seeds until n_accepted are found."""
    accepted = []
    rejections = {}
    for seed in range(max_search):
        tr, te = make_scaffold_split(df, seed)
        ok, reason, size, shift, ks_p = evaluate_split_acceptance(df, tr, te)
        if ok:
            accepted.append({
                "seed": seed,
                "test_size": size,
                "train_size": len(tr),
                "shift_sd": float(shift),
                "ks_pval": float(ks_p)
            })
            if len(accepted) == n_accepted:
                break
        else:
            rejections[reason] = rejections.get(reason, 0) + 1
            
    acceptance_rate = len(accepted) / (seed + 1)
    return accepted, rejections, seed + 1, acceptance_rate

def make_nested_subsamples(train_indices, seed, n_sizes=[45, 90, 225, 451, None], n_draws=3):
    """
    For a fixed training pool, create strictly nested subsets:
    S_45 subset S_90 subset S_225 subset S_451 subset S_full
    for each draw in 0..n_draws-1.
    """
    rng = np.random.RandomState(seed + 1000)
    draws = {}
    n_full = len(train_indices)
    
    for d in range(n_draws):
        # Permute the training indices
        perm = rng.permutation(train_indices)
        draw_subsets = {}
        for n in n_sizes:
            if n is None or n >= n_full:
                draw_subsets[f"N_{n_full}"] = sorted(train_indices.tolist())
            else:
                draw_subsets[f"N_{n}"] = sorted(perm[:n].tolist())
        draws[f"draw_{d}"] = draw_subsets
        
    return draws

def compute_tanimoto_similarity(df, train_idx, test_idx):
    """Compute nearest-neighbor Morgan fingerprint Tanimoto similarity."""
    from rdkit.Chem import AllChem, DataStructs
    
    mols = [Chem.MolFromSmiles(s) for s in df["smiles"]]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048) if m else None for m in mols]
    
    tr_fps = [fps[i] for i in train_idx if fps[i] is not None]
    te_fps = [fps[i] for i in test_idx if fps[i] is not None]
    
    nn_sims = []
    for te_fp in te_fps:
        sims = DataStructs.BulkTanimotoSimilarity(te_fp, tr_fps)
        nn_sims.append(max(sims) if sims else 0.0)
        
    return float(np.mean(nn_sims)), float(np.std(nn_sims)), nn_sims

def save_all_splits():
    """Generate, validate, and persist all split protocols."""
    os.makedirs(SPLITS_DIR, exist_ok=True)
    df = load_esol_data()
    
    # 1. Search accepted scaffold seeds
    accepted_scaff_seeds, rejections, total_searched, acc_rate = find_accepted_scaffold_seeds(df, n_accepted=10)
    print(f"Scaffold search: searched {total_searched} seeds, accepted {len(accepted_scaff_seeds)} seeds (acceptance rate: {acc_rate*100:.1f}%)")
    print("Rejection reasons:", rejections)
    
    # 2. Build full split catalog
    split_catalog = {
        "dataset": "Delaney ESOL",
        "n_total": len(df),
        "n_acyclic": int(sum(df["scaffold"] == "")),
        "n_unique_scaffolds": int(df["scaffold"].nunique()),
        "n_unique_inchikeys": int(df["inchikey"].nunique()),
        "target_test_size": 226,
        "acceptance_rule": {
            "test_size_range": [221, 231],
            "max_mean_shift_sd": 0.25,
            "min_ks_pval": 0.05,
            "acceptance_rate": acc_rate,
            "total_searched": total_searched,
            "rejections": rejections
        },
        "splits": {}
    }
    
    # Accepted controlled scaffold splits (10 seeds)
    scaff_seed_list = [s["seed"] for s in accepted_scaff_seeds]
    for s_info in accepted_scaff_seeds:
        seed = s_info["seed"]
        tr_idx, te_idx = make_scaffold_split(df, seed)
        nn_mean, nn_std, _ = compute_tanimoto_similarity(df, tr_idx, te_idx)
        subsamples = make_nested_subsamples(tr_idx, seed=seed)
        
        split_id = f"scaffold_controlled_seed_{seed}"
        split_catalog["splits"][split_id] = {
            "type": "scaffold_controlled",
            "seed": seed,
            "train_size": len(tr_idx),
            "test_size": len(te_idx),
            "shift_sd": s_info["shift_sd"],
            "ks_pval": s_info["ks_pval"],
            "nn_tanimoto_mean": nn_mean,
            "nn_tanimoto_std": nn_std,
            "train_indices": tr_idx.tolist(),
            "test_indices": te_idx.tolist(),
            "subsamples": subsamples
        }
        
    # Unrestricted size-controlled scaffold sensitivity arm (seeds 42..51)
    for seed in range(42, 52):
        tr_idx, te_idx = make_scaffold_split(df, seed)
        nn_mean, nn_std, _ = compute_tanimoto_similarity(df, tr_idx, te_idx)
        subsamples = make_nested_subsamples(tr_idx, seed=seed)
        
        split_id = f"scaffold_unrestricted_seed_{seed}"
        split_catalog["splits"][split_id] = {
            "type": "scaffold_unrestricted_sensitivity",
            "seed": seed,
            "train_size": len(tr_idx),
            "test_size": len(te_idx),
            "nn_tanimoto_mean": nn_mean,
            "nn_tanimoto_std": nn_std,
            "train_indices": tr_idx.tolist(),
            "test_indices": te_idx.tolist(),
            "subsamples": subsamples
        }
        
    # Matched random splits (10 seeds: 42..51)
    for seed in range(42, 52):
        tr_idx, te_idx = make_random_split(df, seed)
        nn_mean, nn_std, _ = compute_tanimoto_similarity(df, tr_idx, te_idx)
        subsamples = make_nested_subsamples(tr_idx, seed=seed)
        
        split_id = f"random_seed_{seed}"
        split_catalog["splits"][split_id] = {
            "type": "random",
            "seed": seed,
            "train_size": len(tr_idx),
            "test_size": len(te_idx),
            "nn_tanimoto_mean": nn_mean,
            "nn_tanimoto_std": nn_std,
            "train_indices": tr_idx.tolist(),
            "test_indices": te_idx.tolist(),
            "subsamples": subsamples
        }
        
    # Save split catalog
    catalog_path = os.path.join(SPLITS_DIR, "split_catalog.json")
    with open(catalog_path, "w") as f:
        json.dump(split_catalog, f, indent=2)
        
    # Compute SHA-256
    sha256 = hashlib.sha256(open(catalog_path, "rb").read()).hexdigest()
    manifest_path = os.path.join(SPLITS_DIR, "splits_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump({
            "catalog_path": catalog_path,
            "sha256": sha256,
            "total_splits": len(split_catalog["splits"]),
            "accepted_scaffold_seeds": scaff_seed_list
        }, f, indent=2)
        
    print(f"Persisted split catalog to {catalog_path} (SHA-256: {sha256[:16]}...)")
    return catalog_path, sha256

if __name__ == "__main__":
    save_all_splits()
