"""
Models module for molecular property prediction.
Implements:
1. Classical models: Dummy, Ridge, SVR-RBF, RandomForest, LightGBM, MLP.
2. Chemprop v2 D-MPNN (Message Passing Graph Neural Network).
3. Two tuning arms:
   - 'tuned': 3-fold inner cross-validation within training subset S_N.
   - 'defaults': frozen published default parameters.
"""

import os
import numpy as np
import torch
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV

from src.features import build_pipeline

PARAM_GRIDS = {
    "Ridge": {
        "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
    },
    "SVR": {
        "model__C": [0.1, 1.0, 10.0],
        "model__gamma": ["scale", 0.01, 0.1]
    },
    "RandomForest": {
        "model__n_estimators": [100],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5]
    },
    "LightGBM": {
        "model__n_estimators": [100],
        "model__learning_rate": [0.05, 0.1],
        "model__num_leaves": [15, 31]
    },
    "MLP": {
        "model__alpha": [0.0001, 0.01],
        "model__learning_rate_init": [0.001, 0.01]
    }
}

def get_default_model(model_name, seed=42):
    """Return default model instance for the defaults arm."""
    if model_name == "Dummy":
        return DummyRegressor(strategy="mean")
    elif model_name == "Ridge":
        return Ridge(alpha=1.0, random_state=seed)
    elif model_name == "SVR":
        return SVR(kernel="rbf", C=1.0, gamma="scale")
    elif model_name == "RandomForest":
        return RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1)
    elif model_name == "LightGBM":
        return LGBMRegressor(n_estimators=100, learning_rate=0.1, num_leaves=31, verbose=-1, random_state=seed, n_jobs=1)
    elif model_name == "MLP":
        return MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=seed, early_stopping=True)
    else:
        raise ValueError(f"Unknown classical model: {model_name}")

def fit_and_predict_classical(model_name, X_train, y_train, X_test, representation="descriptors", tuning_arm="defaults", seed=42):
    """
    Fit a classical model and predict on X_test.
    Returns:
        preds (np.ndarray), best_params (dict or None)
    """
    if model_name == "Dummy":
        pipeline = build_pipeline(DummyRegressor(strategy="mean"), representation)
        pipeline.fit(X_train, y_train)
        return pipeline.predict(X_test), {"strategy": "mean"}
        
    base_model = get_default_model(model_name, seed=seed)
    pipeline = build_pipeline(base_model, representation)
    
    if tuning_arm == "tuned" and model_name in PARAM_GRIDS:
        # 3-fold inner cross-validation
        # Ensure at least 3 samples per fold (min training size N=45 is plenty for 3 folds)
        cv = min(3, len(y_train) // 2) if len(y_train) < 6 else 3
        grid = GridSearchCV(
            pipeline,
            PARAM_GRIDS[model_name],
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1
        )
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        best_params = grid.best_params_
        preds = best_pipe.predict(X_test)
        return preds, best_params
    else:
        # Defaults arm
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        return preds, {"default": True}

def fit_and_predict_chemprop(smiles_train, y_train, smiles_test, seed=42, epochs=50, batch_size=64):
    """
    Fit Chemprop v2 D-MPNN and predict on smiles_test.
    Returns:
        preds (np.ndarray)
    """
    from chemprop import data, models, nn
    import lightning as L
    
    # Determinism
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("medium")
        
    # Build datasets
    y_tr_2d = np.array(y_train, dtype=np.float32).reshape(-1, 1)
    train_data = [data.MoleculeDatapoint.from_smi(s, y) for s, y in zip(smiles_train, y_tr_2d)]
    train_dset = data.MoleculeDataset(train_data)
    
    # Batch size: ensure at least 2 batches if possible, or min(batch_size, len(train))
    eff_batch = min(batch_size, max(4, len(train_data) // 2))
    train_loader = data.build_dataloader(train_dset, batch_size=eff_batch, shuffle=True)
    
    # Architecture: standard frozen published defaults
    mp = nn.BondMessagePassing(d_h=300, depth=3)
    agg = nn.MeanAggregation()
    ffn = nn.RegressionFFN(input_dim=300, hidden_dim=300, n_layers=1)
    mpnn = models.MPNN(mp, agg, ffn)
    
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    trainer = L.Trainer(
        max_epochs=epochs,
        accelerator=accelerator,
        devices=1,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False
    )
    trainer.fit(mpnn, train_loader)
    
    # Test predictions
    dummy_y = np.zeros((len(smiles_test), 1), dtype=np.float32)
    test_data = [data.MoleculeDatapoint.from_smi(s, y) for s, y in zip(smiles_test, dummy_y)]
    test_dset = data.MoleculeDataset(test_data)
    test_loader = data.build_dataloader(test_dset, batch_size=64, shuffle=False)
    
    preds_batches = trainer.predict(mpnn, test_loader)
    preds = torch.cat(preds_batches, dim=0).cpu().numpy().flatten()
    return preds
