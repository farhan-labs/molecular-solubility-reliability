"""
Features module for molecular property prediction on Delaney ESOL.
Computes:
1. 20 Physicochemical RDKit Descriptors:
   MolLogP, MolWt, TPSA, NumRotatableBonds, NumHDonors, NumHAcceptors,
   NumAromaticRings, NumAliphaticRings, FractionCSP3, LabuteASA, BalabanJ,
   BertzCT, RingCount, HeavyAtomCount, NHOHCount, NOCount, NumValenceElectrons,
   Chi0v, Chi1v, Kappa1
2. 2048-bit Morgan Circular Fingerprints (radius 2) via rdFingerprintGenerator.
3. Preprocessing pipelines with strictly leak-free training-only fit.
4. Cryptographic target leakage prohibition (excludes 'ESOL predicted' column).
"""

import os
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, DataStructs
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

ESOL_RAW_PATH = "data/raw/delaney-processed.csv"
FEATURES_CACHE_DIR = "data/processed/features"

DESCRIPTOR_NAMES = [
    "MolLogP", "MolWt", "TPSA", "NumRotatableBonds", "NumHDonors",
    "NumHAcceptors", "NumAromaticRings", "NumAliphaticRings", "FractionCSP3",
    "LabuteASA", "BalabanJ", "BertzCT", "RingCount", "HeavyAtomCount",
    "NHOHCount", "NOCount", "NumValenceElectrons", "Chi0v", "Chi1v", "Kappa1"
]

def compute_descriptors_single(mol):
    """Compute the design's 20 physicochemical descriptors for one RDKit Mol."""
    if mol is None:
        return [np.nan] * len(DESCRIPTOR_NAMES)
    vals = []
    for name in DESCRIPTOR_NAMES:
        try:
            fn = getattr(Descriptors, name)
            vals.append(float(fn(mol)))
        except Exception:
            vals.append(np.nan)
    return vals

def compute_morgan_fp_single(mol, radius=2, n_bits=2048):
    """Compute modern Morgan circular fingerprint vector for one Mol."""
    arr = np.zeros((n_bits,), dtype=np.float32)
    if mol is None:
        return arr
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fp = gen.GetFingerprint(mol)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def load_or_compute_features(raw_path=ESOL_RAW_PATH, cache_dir=FEATURES_CACHE_DIR):
    """
    Load or compute features for Delaney ESOL.
    Returns:
        dict containing:
            'smiles': list of str
            'y': np.ndarray of shape (N,)
            'X_desc': np.ndarray of shape (N, 20)
            'X_morgan': np.ndarray of shape (N, 2048)
            'descriptor_names': list of str
    """
    os.makedirs(cache_dir, exist_ok=True)
    desc_cache = os.path.join(cache_dir, "X_descriptors_20.npy")
    fp_cache = os.path.join(cache_dir, "X_morgan_2048.npy")
    target_cache = os.path.join(cache_dir, "y_target.npy")
    smiles_cache = os.path.join(cache_dir, "smiles.json")
    
    # Check if all cached files exist
    if all(os.path.exists(p) for p in [desc_cache, fp_cache, target_cache, smiles_cache]):
        import json
        X_desc = np.load(desc_cache)
        X_morgan = np.load(fp_cache)
        y = np.load(target_cache)
        with open(smiles_cache) as f:
            smiles = json.load(f)
        return {
            "smiles": smiles,
            "y": y,
            "X_desc": X_desc,
            "X_morgan": X_morgan,
            "descriptor_names": DESCRIPTOR_NAMES
        }
        
    # Read raw data
    df = pd.read_csv(raw_path)
    
    # STRICT INTEGRITY: The column 'ESOL predicted log solubility in mols per litre'
    # must NEVER be included in feature matrices.
    forbidden = "ESOL predicted log solubility in mols per litre"
    if forbidden in df.columns:
        # Guarantee exclusion
        clean_df = df.drop(columns=[forbidden])
    else:
        clean_df = df
        
    smiles = clean_df["smiles"].tolist()
    y = clean_df["measured log solubility in mols per litre"].values.astype(np.float32)
    
    # Compute representations
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    desc_list = [compute_descriptors_single(m) for m in mols]
    fp_list = [compute_morgan_fp_single(m, radius=2, n_bits=2048) for m in mols]
    
    X_desc = np.array(desc_list, dtype=np.float32)
    X_morgan = np.array(fp_list, dtype=np.float32)
    
    # Persist cache
    np.save(desc_cache, X_desc)
    np.save(fp_cache, X_morgan)
    np.save(target_cache, y)
    import json
    with open(smiles_cache, "w") as f:
        json.dump(smiles, f)
        
    return {
        "smiles": smiles,
        "y": y,
        "X_desc": X_desc,
        "X_morgan": X_morgan,
        "descriptor_names": DESCRIPTOR_NAMES
    }

def build_pipeline(model, representation="descriptors"):
    """
    Build a leak-free Scikit-Learn Pipeline.
    For descriptors: SimpleImputer(median) -> StandardScaler -> model.
    For Morgan fingerprints: model directly (preserves binary sparsity).
    All transformers fit strictly on the active training subset during .fit().
    """
    if representation == "descriptors":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model)
        ])
    elif representation in ["morgan", "fingerprints"]:
        return Pipeline([
            ("model", model)
        ])
    else:
        raise ValueError(f"Unknown representation type: {representation}")
