"""
MODULE 2 — Inference-model training (deployment ensemble, Methods 3 + 4.3).

Two steps:

  mine_reliable_negatives()    PU-mine the deployment reliable-negative set from
                               all 59 curated positives against the unlabeled
                               mining pool -> output/pu_mining/reliable_negatives.tsv
  train_deployment_ensemble()  train the B-member bootstrap ensemble on the 59
                               curated positives vs. those reliable negatives
                               (hard labels) -> output/inference/ensemble/

Run as a module to mine (if needed) and train the deployment ensemble:

    python -m src.STING_PUNet.inference_training

The ensemble size B is ``CONFIG["n_ensemble"]``. Existing members are reused
unless ``output/inference/ensemble/`` is cleared first.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)

from src.STING_PUNet.config import CONFIG
from src.STING_PUNet.pu_mining import PUMiner
from src.shared.data_utils import (
    load_candidates,
    load_esm2_all_pair_embeddings,
    load_positives,
)
from src.shared.model import PPIClassifier, train_model, predict

PU_DIR = os.path.join(ROOT, "output", "pu_mining")
PARTITION_PATH = os.path.join(PU_DIR, "partition.tsv")
RN_PATH = os.path.join(PU_DIR, "reliable_negatives.tsv")
INFER_DIR = os.path.join(ROOT, "output", "inference")
ENSEMBLE_DIR = os.path.join(INFER_DIR, "ensemble")


# ════════════════════════════════════════════════════════════════════════════
# Step 1 — deployment-scale reliable-negative mining (Methods 3)
# ════════════════════════════════════════════════════════════════════════════

def mine_reliable_negatives():
    """Mine the deployment reliable-negative set from all curated positives."""
    os.makedirs(PU_DIR, exist_ok=True)
    print("=" * 72)
    print("Deployment PU mining (all curated positives vs. unlabeled mining pool)")
    print("=" * 72)

    pos_df = load_positives(ROOT)
    cand_df = load_candidates(ROOT)
    embeddings = load_esm2_all_pair_embeddings(ROOT)

    pos_uids = list(pos_df["partner_uniprot"])

    part_df = pd.read_csv(PARTITION_PATH, sep="\t")
    mining_pool_uids = list(part_df[part_df["split"] == "mining_pool"]["partner_uniprot"])
    mining_pool_uids = [u for u in mining_pool_uids if u in embeddings]

    print(f"Positives: {len(pos_uids)}")
    print(f"Mining pool (ESM-2 available): {len(mining_pool_uids)}")

    miner = PUMiner(
        spy_folds=CONFIG["pu_spy_folds"],
        n_iterations=CONFIG["pu_iterations"],
        n_bootstrap=CONFIG["pu_n_bootstrap"],
        stability_thr=CONFIG["pu_stability_thr"],
        threshold_pct=CONFIG["pu_threshold_pct"],
        seed=CONFIG["seed"],
        verbose=True,
    )

    rn_uids, rn_stats = miner.mine(
        pos_uids=pos_uids, unlabeled_uids=mining_pool_uids, embeddings=embeddings)

    cand_meta = cand_df.set_index("partner_uniprot")
    rn_rows = []
    for uid in rn_uids:
        row = {"partner_uniprot": uid, "label": 0,
               "pu_score": rn_stats[uid]["pu_score"],
               "cross_fold_rn_freq": rn_stats[uid]["cross_fold_rn_freq"],
               "bootstrap_stability": rn_stats[uid]["bootstrap_stability"]}
        if uid in cand_meta.index:
            for col in ["rf2ppi_score", "source"]:
                if col in cand_meta.columns:
                    row[col] = cand_meta.loc[uid, col]
        rn_rows.append(row)
    pd.DataFrame(rn_rows).to_csv(RN_PATH, sep="\t", index=False)
    print(f"\nSaved {len(rn_uids)} reliable negatives -> {RN_PATH}")

    _run_pu_sensitivity_analyses(miner, pos_uids, mining_pool_uids, embeddings)
    print("\nReliable-negative mining done.")
    return rn_uids


def _run_pu_sensitivity_analyses(miner, pos_uids, mining_pool_uids, embeddings):
    """Spy-score percentile and spy-fold-count sensitivity scans."""
    pos_arr = [u for u in pos_uids if u in embeddings]
    unl_arr = [u for u in mining_pool_uids if u in embeddings]
    X_pos = np.stack([embeddings[u].numpy() for u in pos_arr])
    X_unl = np.stack([embeddings[u].numpy() for u in unl_arr])
    neg_cand_idx = np.arange(len(X_unl))

    rng = np.random.default_rng(42)

    thr_rows = []
    for pct in [5, 10, 15, 20, 25, 30]:
        old_pct = miner.threshold_pct
        miner.threshold_pct = pct
        _, rn_freq = miner._run_spy_round(X_pos, X_unl, neg_cand_idx, rng)
        n_rn = int((rn_freq >= miner.spy_folds * 0.4).sum())
        thr_rows.append({"percentile": pct, "n_rn": n_rn})
        miner.threshold_pct = old_pct
    pd.DataFrame(thr_rows).to_csv(
        os.path.join(PU_DIR, "threshold_sensitivity.tsv"), sep="\t", index=False)

    fold_rows = []
    for k in [3, 5, 10]:
        old_k = miner.spy_folds
        miner.spy_folds = k
        _, rn_freq = miner._run_spy_round(X_pos, X_unl, neg_cand_idx, rng)
        n_rn = int((rn_freq >= k * 0.4).sum())
        fold_rows.append({"k_folds": k, "n_rn_final": n_rn})
        miner.spy_folds = old_k
    pd.DataFrame(fold_rows).to_csv(
        os.path.join(PU_DIR, "fold_count_sensitivity.tsv"), sep="\t", index=False)


# ════════════════════════════════════════════════════════════════════════════
# Step 2 — bootstrap deployment-ensemble training (Methods 4.3)
# ════════════════════════════════════════════════════════════════════════════

def train_bootstrap_ensemble(pos_uids, rn_uids, embeddings, config, output_dir,
                             verbose=True):
    """
    Train a B-member bootstrap ensemble on the full deployment training set
    (all curated positives, hard label 1.0, + the full reliable-negative set,
    hard label 0.0; Methods 4.3). Each member is trained on an independent
    bootstrap resample (with replacement) of this fixed set -- standard bagging,
    no UID force-included or excluded by identity.

    Returns: list of saved member paths, stability data dict, knee diagnostic.
    """
    os.makedirs(os.path.join(output_dir, "ensemble"), exist_ok=True)
    n_members = config.get("n_ensemble", 50)
    seed = config["seed"]

    full_uids = [u for u in pos_uids if u in embeddings] + [u for u in rn_uids if u in embeddings]
    X_full = torch.stack([embeddings[u] for u in full_uids]).float()
    y_full = torch.tensor(
        [1.0] * sum(1 for u in pos_uids if u in embeddings)
        + [0.0] * sum(1 for u in rn_uids if u in embeddings),
        dtype=torch.float32,
    )

    if verbose:
        n_pos = int((y_full == 1).sum())
        print(f"Deployment ensemble: {n_pos} positives, {len(full_uids) - n_pos} "
              f"reliable negatives; B={n_members}")

    rng = np.random.default_rng(seed)

    reference_scores_per_member = []
    member_paths = []

    for b in range(n_members):
        if verbose and (b % 10 == 0 or b == n_members - 1):
            print(f"  Training member {b+1}/{n_members}...")

        n = len(X_full)
        idx = rng.integers(0, n, size=n)
        X_b = X_full[idx]
        y_b = y_full[idx]

        model = PPIClassifier(
            input_size=config["input_size"],
            hidden_sizes=tuple(config["hidden_sizes"]),
            dropout=config["dropout"],
            use_batchnorm=config.get("use_batchnorm", True),
        )
        train_model(
            model=model,
            X_train=X_b,
            y_train=y_b,
            epochs=config["epochs"],
            batch_size=config.get("batch_size", 128),
            lr=config.get("lr", 1e-3),
            weight_decay=config.get("weight_decay", 1e-3),
            pos_weight=config["pos_weight_cap"],
            seed=seed + b,
            eval_every=999,  # no val needed
            verbose=False,
        )

        path = os.path.join(output_dir, "ensemble", f"member_{b:03d}.pt")
        torch.save(model.state_dict(), path)
        member_paths.append(path)

        _, scores = predict(model, X_full)
        reference_scores_per_member.append(scores)

    stability_data = _compute_stability_curve(
        reference_scores_per_member, full_uids, n_members)

    # The stability knee is a convergence diagnostic only; inference uses the
    # full set of members on disk.
    knee = _find_knee(stability_data)
    if verbose:
        print(f"  Stability knee diagnostic at B={knee}")

    return member_paths, stability_data, knee


def _compute_stability_curve(scores_per_member, uids, n_members):
    """Spearman correlation, Jaccard@top-k, and RMSE vs the full ensemble."""
    from scipy.stats import spearmanr
    all_scores = np.stack(scores_per_member, axis=0)  # (n_members, n_samples)
    full_avg = all_scores.mean(axis=0)

    top_k = min(200, len(uids) // 5)
    full_topk = set(np.argsort(full_avg)[::-1][:top_k])

    rows = []
    for m in range(1, n_members + 1):
        partial_avg = all_scores[:m].mean(axis=0)
        rho = spearmanr(partial_avg, full_avg).correlation
        partial_topk = set(np.argsort(partial_avg)[::-1][:top_k])
        jaccard = len(partial_topk & full_topk) / len(partial_topk | full_topk)
        rmse = float(np.sqrt(np.mean((partial_avg - full_avg) ** 2)))
        rows.append({"n_members": m, "spearman_corr": float(rho),
                     "jaccard_topk": float(jaccard), "rmse": rmse})
    return rows


def _find_knee(stability_data):
    """Knee of the stability curve via the RMSE perpendicular-distance rule."""
    rmses = np.array([r["rmse"] for r in stability_data])
    if len(rmses) < 3:
        return len(rmses)
    norm = (rmses - rmses.min()) / (rmses.max() - rmses.min() + 1e-12)
    x = np.arange(len(norm))
    x_norm = x / x[-1]
    dists = np.abs(norm - (1 - x_norm))
    knee_idx = int(np.argmax(dists)) + 1
    return max(knee_idx, 1)


def train_deployment_ensemble(force=False, verbose=True):
    """Mine reliable negatives (if missing) and train the deployment ensemble.

    Reuses an existing ensemble of >= ``CONFIG["n_ensemble"]`` members unless
    ``force=True`` (or the directory is cleared). Returns ``(member_paths, config)``.
    """
    os.makedirs(INFER_DIR, exist_ok=True)
    if not os.path.exists(RN_PATH):
        mine_reliable_negatives()

    config = dict(CONFIG)
    pos_uids = list(load_positives(ROOT)["partner_uniprot"])
    rn_uids = list(pd.read_csv(RN_PATH, sep="\t")["partner_uniprot"])
    n_ensemble = config["n_ensemble"]

    existing = sorted(glob.glob(os.path.join(ENSEMBLE_DIR, "member_*.pt")))
    if not force and len(existing) >= n_ensemble:
        print(f"Reusing existing deployment ensemble ({len(existing)} members on disk); "
              f"clear {ENSEMBLE_DIR} or pass force=True to retrain.")
        return existing, config

    print(f"Training B={n_ensemble} bootstrap deployment ensemble "
          f"({len(pos_uids)} positives + {len(rn_uids)} reliable negatives)...")
    embeddings = load_esm2_all_pair_embeddings(ROOT)
    member_paths, stab, knee = train_bootstrap_ensemble(
        pos_uids=pos_uids, rn_uids=rn_uids, embeddings=embeddings,
        config=config, output_dir=INFER_DIR, verbose=verbose)
    pd.DataFrame(stab).to_csv(
        os.path.join(INFER_DIR, "ensemble_stability_curve.tsv"), sep="\t", index=False)
    pd.DataFrame([{"stability_knee_n_members": knee}]).to_csv(
        os.path.join(INFER_DIR, "ensemble_summary.tsv"), sep="\t", index=False)
    return member_paths, config


def main():
    train_deployment_ensemble(force=False)


if __name__ == "__main__":
    main()
