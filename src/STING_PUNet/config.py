"""
Canonical configuration for the STING-PUNet ESM-2 Main Method.

These are the shared hyperparameters used across PU mining, K=50 seed-ensemble
CV, and the B=50 bootstrap deployment ensemble. Architecture and training
settings follow Section 4 of the methods document; PU-mining settings follow
Section 3. The framework uses no auxiliary protein-list enhancement and no
probability calibration.

These shared values are consumed by the three pipeline modules
(``cv_training.py``, ``inference_training.py``, ``inference.py``) and the
ablations; ``inference_training`` copies this dict for the deployment ensemble.
"""

CONFIG = {
    # --- Architecture (ESM-2 640-dim single-chain concat pair embeddings) ---
    "input_size": 640,
    "hidden_sizes": [1024, 512, 128],
    "use_batchnorm": False,
    "dropout": 0.4,

    # --- Training schedule ---
    "epochs": 80,
    "cv_epochs": 100,
    "batch_size": 128,
    "pos_weight_cap": 5.0,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "early_stopping_patience": 25,

    # --- Ensembling ---
    "n_ensemble": 50,            # K=50 seed-ensemble / B=50 bootstrap deployment size

    # --- Reliable-negative (PU) mining (Section 3) ---
    "pu_spy_folds": 5,           # spy-fold count k
    "pu_iterations": 3,          # iterative refinement rounds
    "pu_n_bootstrap": 100,       # per-sample stability bootstrap rounds
    "pu_stability_thr": 0.999,   # stability filter: keep only stability==1.0 RNs
                                 # (called RN in all 100 bootstrap rounds)
    "pu_threshold_pct": 15.0,    # spy-score separation percentile

    # --- Cross-validation / reproducibility ---
    "cv_method": "mmseqs",       # homology-controlled outer-CV folds (<=30% id)
    "n_folds": 5,
    "reserve_fraction": 0.30,
    "seed": 42,
}
