"""
MODULE 1 — Cross-validation model training (Methods 5).

Two stages, both writing to ``output/cross_validation/``:

  build_fold_caches()  homology-controlled 5-fold split (MMseqs2, seq-id<=0.30)
                       + per-fold PU mining + homology-aware RN train/holdout
                       split -> fold_data_cache_esm2.pt / fold_data_cache_mint.pt
  train_k50_cv()       K=50 seed-ensemble training on those caches for the Main
                       Method (ESM-2) and Ablation A (MINT) -> k50_* metrics/OOF

The shipped caches let ``train_k50_cv`` run without recomputing the (expensive)
fold-mining stage; ``build_fold_caches`` only rebuilds when its outputs are
missing or ``force=True`` is passed. Run as a module to do both:

    python -m src.STING_PUNet.cv_training
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)

from src.STING_PUNet.config import CONFIG
from src.STING_PUNet.pu_mining import PUMiner
from src.shared.data_utils import (
    build_dataset,
    load_positives,
    load_candidates,
    load_esm2_all_pair_embeddings,
    load_mint_embeddings,
)
from src.shared.homology_split import make_cv_splits_mmseqs, make_holdout_split_mmseqs
from src.shared.metrics import compute_auprc, compute_auroc, compute_best_threshold
from src.shared.model import PPIClassifier, predict, train_model

CV_DIR = os.path.join(ROOT, "output", "cross_validation")
FOLD_ASSIGN_PATH = os.path.join(CV_DIR, "cv_fold_assignments.tsv")
CACHE_ESM2 = os.path.join(CV_DIR, "fold_data_cache_esm2.pt")
CACHE_MINT = os.path.join(CV_DIR, "fold_data_cache_mint.pt")
PARTITION_PATH = os.path.join(ROOT, "output", "pu_mining", "partition.tsv")


# ════════════════════════════════════════════════════════════════════════════
# Stage A — build the per-fold PU-mined caches
# ════════════════════════════════════════════════════════════════════════════

def _load_mining_pool(embeddings):
    part_df = pd.read_csv(PARTITION_PATH, sep="\t")
    pool = list(part_df[part_df["split"] == "mining_pool"]["partner_uniprot"])
    return [u for u in pool if u in embeddings]


def _make_splits(pos_df):
    """Fresh homology-aware CV splits for the current positive set."""
    mmseqs_work = os.path.join(ROOT, "output", "pu_mining", "mmseqs_tmp")
    splits = make_cv_splits_mmseqs(
        pos_df, n_folds=CONFIG["n_folds"], seed=CONFIG["seed"],
        min_seq_id=0.30, coverage=0.8, work_dir=mmseqs_work,
    )
    rows = [{"partner_uniprot": uid, "fold": sp["fold"]}
            for sp in splits for uid in sp["val"]]
    pd.DataFrame(rows).to_csv(FOLD_ASSIGN_PATH, sep="\t", index=False)
    print(f"Saved fresh CV fold assignments ({len(rows)} positives) -> {FOLD_ASSIGN_PATH}")
    return splits


def _prepare(splits, mining_pool_uids, embeddings, cache_path, label, rn_seq_lookup):
    miner = PUMiner(
        spy_folds=CONFIG["pu_spy_folds"],
        n_iterations=CONFIG["pu_iterations"],
        n_bootstrap=CONFIG["pu_n_bootstrap"],
        stability_thr=CONFIG["pu_stability_thr"],
        threshold_pct=CONFIG["pu_threshold_pct"],
        seed=CONFIG["seed"],
        verbose=False,
    )
    prepared = []
    print(f"\n=== Building {label} fold cache ({len(mining_pool_uids)} mining-pool UIDs) ===")
    for split in splits:
        fold = split["fold"]
        train_pos_uids = split["train"]
        val_pos_uids = split["val"]
        rn_uids, _ = miner.mine(
            pos_uids=train_pos_uids, unlabeled_uids=mining_pool_uids, embeddings=embeddings)

        # Homology-aware holdout (Methods 5.1): MMseqs2 cluster the fold's
        # mined RN at <=30% sequence identity and hold out whole clusters
        # (target 20%, at most 500), so the evaluation negatives are not
        # near-homologs of the training negatives.
        rn_seqs = {u: rn_seq_lookup[u] for u in rn_uids if u in rn_seq_lookup}
        mmseqs_work = os.path.join(ROOT, "output", "pu_mining", f"mmseqs_tmp_rn_fold{fold}")
        train_rn_uids, val_rn_uids = make_holdout_split_mmseqs(
            rn_seqs, val_fraction=0.2, max_val=500,
            seed=CONFIG["seed"] + fold, min_seq_id=0.30, coverage=0.8,
            work_dir=mmseqs_work,
        )

        X_train, y_train, _ = build_dataset(train_pos_uids, train_rn_uids, embeddings)
        X_val, y_val, val_uids = build_dataset(val_pos_uids, val_rn_uids, embeddings)
        prepared.append({
            "fold": fold, "X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val, "val_uids": val_uids,
            "n_train_pos": int((y_train == 1).sum().item()),
            "n_train_rn": int((y_train == 0).sum().item()),
            "n_val_pos": int((y_val == 1).sum().item()),
            "n_val_neg": int((y_val == 0).sum().item()),
        })
        print(f"  Fold {fold}: train_pos={prepared[-1]['n_train_pos']}, "
              f"train_rn={prepared[-1]['n_train_rn']}, val_pos={prepared[-1]['n_val_pos']}, "
              f"val_neg={prepared[-1]['n_val_neg']}")
    torch.save(prepared, cache_path)
    print(f"Saved {label} fold cache -> {cache_path}")
    return prepared


def build_fold_caches(force=False):
    """Build the homology-aware per-fold PU-mined caches (ESM-2 + MINT).

    Reuses the shipped caches when present unless ``force=True``. Rebuilding
    needs MMseqs2 on PATH and both embedding files, and overwrites the caches.
    """
    os.makedirs(CV_DIR, exist_ok=True)
    if not force and all(os.path.exists(p) for p in (FOLD_ASSIGN_PATH, CACHE_ESM2, CACHE_MINT)):
        print(f"Fold caches present in {CV_DIR}; reusing (pass force=True to rebuild).")
        return
    for p in (FOLD_ASSIGN_PATH, CACHE_ESM2, CACHE_MINT):
        if os.path.exists(p):
            os.remove(p)

    pos_df = load_positives(ROOT)
    print(f"Curated positives: {len(pos_df)}; stability_thr={CONFIG['pu_stability_thr']}")
    splits = _make_splits(pos_df)

    cand_df = load_candidates(ROOT)
    rn_seq_lookup = dict(zip(cand_df["partner_uniprot"], cand_df["sequence"]))

    esm2 = load_esm2_all_pair_embeddings(ROOT)
    _prepare(splits, _load_mining_pool(esm2), esm2, CACHE_ESM2, "ESM-2 (640-dim)", rn_seq_lookup)
    del esm2

    mint = load_mint_embeddings(ROOT)
    _prepare(splits, _load_mining_pool(mint), mint, CACHE_MINT, "MINT (2560-dim)", rn_seq_lookup)


# ════════════════════════════════════════════════════════════════════════════
# Stage B — K=50 seed-ensemble CV training
# ════════════════════════════════════════════════════════════════════════════

ARCH = {
    "hidden_sizes": [1024, 512, 128],
    "use_batchnorm": True,
    "dropout": 0.4,
    "pos_weight_cap": 5.0,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "batch_size": 128,
    "early_stopping_patience": CONFIG.get("early_stopping_patience", 25),
}

N_SEEDS = 50

RUNS = [
    {
        "name": "main_method_esm2",
        "fold_cache": CACHE_ESM2,
        "input_size": 640,
        "out_dir": CV_DIR,
        "prefix": "k50",
    },
    {
        "name": "ablation_A_mint",
        "fold_cache": CACHE_MINT,
        "input_size": 2560,
        "out_dir": os.path.join(ROOT, "output", "ablation", "ablation_A"),
        "prefix": "ablation_A_k50",
    },
]

RUNS_BY_NAME = {run["name"]: run for run in RUNS}


def _seed_for(fold, s):
    return CONFIG["seed"] + fold if s == 0 else CONFIG["seed"] + fold * 100 + s


def _train_and_eval(item, seed, input_size):
    model = PPIClassifier(
        input_size=input_size,
        hidden_sizes=tuple(ARCH["hidden_sizes"]),
        dropout=ARCH["dropout"],
        use_batchnorm=ARCH["use_batchnorm"],
    )
    train_model(
        model=model,
        X_train=item["X_train"],
        y_train=item["y_train"],
        X_val=item["X_val"],
        y_val=item["y_val"],
        epochs=CONFIG.get("cv_epochs", CONFIG["epochs"]),
        batch_size=ARCH["batch_size"],
        lr=ARCH["lr"],
        weight_decay=ARCH["weight_decay"],
        pos_weight=ARCH["pos_weight_cap"],
        seed=seed,
        eval_every=1,
        verbose=False,
        early_stopping=True,
        patience=ARCH["early_stopping_patience"],
    )
    _, scores = predict(model, item["X_val"])
    return scores


def run_one(run_name):
    """Train the K=50 seed ensemble for one configuration (Main Method or Ablation A)."""
    run = RUNS_BY_NAME[run_name]
    os.makedirs(run["out_dir"], exist_ok=True)
    print("=" * 72)
    print(f"{run['name']}: K={N_SEEDS}-seed ensemble, input_size={run['input_size']}, "
          f"hidden_sizes={ARCH['hidden_sizes']}")
    print("=" * 72)

    fold_data = torch.load(run["fold_cache"])

    ens_rows = []
    ens_oof = []
    for item in fold_data:
        fold = item["fold"]
        labels = item["y_val"].numpy()
        score_sum = np.zeros(len(labels))
        for s in range(N_SEEDS):
            seed = _seed_for(fold, s)
            scores = _train_and_eval(item, seed, run["input_size"])
            score_sum += scores
            if s in (4, 9, 14, 24, 49):
                avg_so_far = score_sum / (s + 1)
                running_auprc = compute_auprc(labels, avg_so_far)
                print(f"  Fold {fold} [running ensemble K={s+1}]: AUPRC={running_auprc:.4f}")

        avg_scores = score_sum / N_SEEDS
        ens_auprc = compute_auprc(labels, avg_scores)
        ens_auroc = compute_auroc(labels, avg_scores)
        threshold = compute_best_threshold(labels, avg_scores)
        print(f"  Fold {fold} [ensemble K={N_SEEDS}]: AUPRC={ens_auprc:.4f} AUROC={ens_auroc:.4f}")
        ens_rows.append({"fold": fold, "auprc": ens_auprc, "auroc": ens_auroc,
                         "best_threshold": threshold,
                         "n_val_pos": item["n_val_pos"], "n_val_neg": item["n_val_neg"]})
        for uid, label, score in zip(item["val_uids"], labels, avg_scores):
            ens_oof.append({"partner_uniprot": uid, "fold": fold,
                            "raw_score": float(score), "label": int(label)})

    ens_df = pd.DataFrame(ens_rows)
    oof_df = pd.DataFrame(ens_oof)
    ens_df.to_csv(os.path.join(run["out_dir"], f"{run['prefix']}_ensemble_results.tsv"), sep="\t", index=False)
    oof_df.to_csv(os.path.join(run["out_dir"], f"{run['prefix']}_ensemble_oof_records.tsv"), sep="\t", index=False)

    e_mean, e_std = ens_df["auprc"].mean(), ens_df["auprc"].std(ddof=0)
    overall_oof = float(average_precision_score(oof_df["label"], oof_df["raw_score"]))

    print("\n" + "=" * 72)
    print(f"{run['name']}: K={N_SEEDS}-SEED ENSEMBLE SUMMARY")
    print("=" * 72)
    print(ens_df.to_string(index=False))
    print(f"\nMean AUPRC={e_mean:.4f} +/- {e_std:.4f}; "
          f"Mean AUROC={ens_df['auroc'].mean():.4f}; Overall OOF AUPRC={overall_oof:.4f}")

    summary = {
        "config": run["prefix"], "n_seeds": N_SEEDS,
        "hidden_sizes": ARCH["hidden_sizes"],
        "cv_auprc_mean": float(e_mean), "cv_auprc_std": float(e_std),
        "cv_auroc_mean": float(ens_df["auroc"].mean()), "overall_oof_auprc": overall_oof,
    }
    with open(os.path.join(run["out_dir"], f"{run['prefix']}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print()
    return ens_df, oof_df, summary


def train_k50_cv():
    """Train the K=50 seed ensemble for the Main Method and Ablation A."""
    for run in RUNS:
        run_one(run["name"])


def main():
    build_fold_caches(force=False)
    train_k50_cv()


if __name__ == "__main__":
    main()
