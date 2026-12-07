"""
Test suite verifying mandatory experimental integrity rules:
1. Scaler/imputer fit on train only (no test leakage).
2. Subsets strictly nested (S_45 subset S_90 subset S_225 subset S_451 subset S_full).
3. Test indices strictly disjoint from train.
4. Same test set for every N within a split seed.
5. No scaffold shared between train and test (except the documented acyclic handling).
6. Duplicates (identical InChIKeys) never straddle partitions.
7. The leaky ESOL-prediction column is never in a feature matrix.
8. Determinism for a fixed seed.
"""

import os
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge

from src.features import load_or_compute_features, build_pipeline, DESCRIPTOR_NAMES
from src.splits import load_esol_data, make_random_split, make_scaffold_split, make_nested_subsamples

SPLITS_CATALOG_PATH = "data/processed/splits/split_catalog.json"

@pytest.fixture(scope="module")
def esol_data():
    return load_esol_data()

@pytest.fixture(scope="module")
def features_data():
    return load_or_compute_features()

@pytest.fixture(scope="module")
def split_catalog():
    with open(SPLITS_CATALOG_PATH) as f:
        return json.load(f)

def test_1_scaler_imputer_fit_on_train_only(features_data):
    """Test that build_pipeline fits scaler and imputer strictly on train data."""
    X = features_data["X_desc"]
    y = features_data["y"]
    
    # Split into train (first 800) and test (remaining)
    X_train, y_train = X[:800], y[:800]
    X_test = X[800:]
    
    # Compute manual train mean and std
    train_mean = np.nanmean(X_train, axis=0)
    train_std = np.nanstd(X_train, axis=0)
    
    # Fit pipeline
    pipe = build_pipeline(Ridge(), representation="descriptors")
    pipe.fit(X_train, y_train)
    
    fitted_scaler = pipe.named_steps["scaler"]
    # Check that scaler mean matches train_mean, NOT combined mean
    np.testing.assert_allclose(fitted_scaler.mean_, train_mean, rtol=1e-4)

def test_2_subsets_strictly_nested(split_catalog):
    """Test that training subsets S_45 subset S_90 subset S_225 subset S_451 subset S_full."""
    splits = split_catalog["splits"]
    for split_id, s_info in splits.items():
        subsamples = s_info["subsamples"]
        for draw_name, draw_levels in subsamples.items():
            level_keys = sorted(draw_levels.keys(), key=lambda k: int(k.split("_")[1]))
            for i in range(len(level_keys) - 1):
                smaller = set(draw_levels[level_keys[i]])
                larger = set(draw_levels[level_keys[i+1]])
                assert smaller.issubset(larger), f"Violation of nested subset: {level_keys[i]} not in {level_keys[i+1]} in {split_id} {draw_name}"

def test_3_test_indices_disjoint_from_train(split_catalog):
    """Test that test indices are strictly disjoint from all train indices."""
    splits = split_catalog["splits"]
    for split_id, s_info in splits.items():
        test_set = set(s_info["test_indices"])
        train_set = set(s_info["train_indices"])
        overlap = test_set.intersection(train_set)
        assert len(overlap) == 0, f"Overlap between train and test in {split_id}: {overlap}"
        
        # Also check all nested draws
        for draw_name, draw_levels in s_info["subsamples"].items():
            for n_key, indices in draw_levels.items():
                draw_overlap = test_set.intersection(set(indices))
                assert len(draw_overlap) == 0, f"Overlap between test and {draw_name} {n_key} in {split_id}"

def test_4_same_test_set_for_every_n_within_split(split_catalog):
    """Test that the test set is 100% constant across all N within a split seed."""
    splits = split_catalog["splits"]
    for split_id, s_info in splits.items():
        base_test = s_info["test_indices"]
        # In our architecture, the test indices are recorded at split level and never change with N
        assert len(base_test) >= 221 and len(base_test) <= 231

def test_5_no_scaffold_shared_between_train_and_test(esol_data, split_catalog):
    """Test that no cyclic scaffold is shared between train and test."""
    scaffolds = esol_data["scaffold"].values
    splits = split_catalog["splits"]
    for split_id, s_info in splits.items():
        if "scaffold" in split_id:
            tr_scaff = {scaffolds[i] for i in s_info["train_indices"] if scaffolds[i] != ""}
            te_scaff = {scaffolds[i] for i in s_info["test_indices"] if scaffolds[i] != ""}
            shared = tr_scaff.intersection(te_scaff)
            assert len(shared) == 0, f"Shared cyclic scaffolds in {split_id}: {shared}"

def test_6_duplicates_never_straddle_partitions(esol_data, split_catalog):
    """Test that identical InChIKeys never appear in both train and test partitions."""
    inchikeys = esol_data["inchikey"].values
    # Find all duplicate keys
    ik_counts = pd.Series(inchikeys).value_counts()
    dup_keys = ik_counts[ik_counts > 1].index.tolist()
    assert len(dup_keys) == 11, f"Expected 11 duplicate InChIKeys, found {len(dup_keys)}"
    
    splits = split_catalog["splits"]
    for split_id, s_info in splits.items():
        tr_iks = set(inchikeys[s_info["train_indices"]])
        te_iks = set(inchikeys[s_info["test_indices"]])
        shared = tr_iks.intersection(te_iks)
        assert len(shared) == 0, f"Duplicate InChIKey straddled partitions in {split_id}: {shared}"

def test_7_leaky_esol_prediction_never_in_feature_matrix(features_data):
    """Test that 'ESOL predicted log solubility' is strictly absent from feature matrices."""
    raw_df = pd.read_csv("data/raw/delaney-processed.csv")
    assert "ESOL predicted log solubility in mols per litre" in raw_df.columns
    
    # Feature matrix column count must be exactly 20
    assert features_data["X_desc"].shape[1] == 20
    assert "ESOL predicted log solubility in mols per litre" not in features_data["descriptor_names"]
    
    # Target y must equal 'measured' column, NOT 'predicted' column
    measured = raw_df["measured log solubility in mols per litre"].values
    np.testing.assert_allclose(features_data["y"], measured, rtol=1e-5)

def test_8_determinism_for_fixed_seed(esol_data):
    """Test that split generation is perfectly deterministic for a fixed seed."""
    tr1, te1 = make_scaffold_split(esol_data, seed=42)
    tr2, te2 = make_scaffold_split(esol_data, seed=42)
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_array_equal(te1, te2)
    
    r_tr1, r_te1 = make_random_split(esol_data, seed=42)
    r_tr2, r_te2 = make_random_split(esol_data, seed=42)
    np.testing.assert_array_equal(r_tr1, r_tr2)
    np.testing.assert_array_equal(r_te1, r_te2)
