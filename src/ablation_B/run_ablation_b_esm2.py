import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)

from src.shared.data_utils import build_dataset
from src.STING_PUNet.config import CONFIG
from src.shared.data_utils import (
    load_candidates,
    load_esm2_all_pair_embeddings,
    load_positives,
    get_unlabeled_pool,
)
from src.shared.metrics import compute_auprc, compute_auroc, compute_best_threshold
from src.shared.model import PPIClassifier, predict, train_model

OUT_DIR = os.path.join(ROOT, "output", "ablations", "ablation_B")
FOLD_ASSIGN_PATH = os.path.join(ROOT, "output", "model", "cv_fold_assignments.tsv")
FOLD_DATA_CACHE_ESM2 = os.path.join(ROOT, "output", "model", "fold_data_cache_esm2.pt")

ARCH = {
    "input_size": 640,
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


def _seed_for(fold, s):
    return CONFIG["seed"] + fold if s == 0 else CONFIG["seed"] + fold * 100 + s


def _load_cv_splits(pos_df):
    fold_df = pd.read_csv(FOLD_ASSIGN_PATH, sep="\t")
    all_pos = list(pos_df["partner_uniprot"])
    splits = []
    for fold, grp in sorted(fold_df.groupby("fold"), key=lambda x: int(x[0])):
        val = list(grp["partner_uniprot"])
        val_set = set(val)
        splits.append({
            "fold": int(fold),
            "train": [u for u in all_pos if u not in val_set],
            "val": val,
        })
    return splits


def _train_and_eval(X_train, y_train, X_val, y_val, seed):
    model = PPIClassifier(
        input_size=ARCH["input_size"],
        hidden_sizes=tuple(ARCH["hidden_sizes"]),
        dropout=ARCH["dropout"],
        use_batchnorm=ARCH["use_batchnorm"],
    )
    train_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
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
    _, scores = predict(model, X_val)
    return scores


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 72)
    print("Ablation B (ESM-2): naive negatives, no PU mining, "
          f"hidden_sizes={ARCH['hidden_sizes']}, K={N_SEEDS}-seed ensemble, "
          "same validation set as main method")
    print("=" * 72)

    pos_df = load_positives(ROOT)
    cand_df = load_candidates(ROOT)
    embeddings = load_esm2_all_pair_embeddings(ROOT)
    cv_splits = _load_cv_splits(pos_df)
    fold_data_main = torch.load(FOLD_DATA_CACHE_ESM2)
    fold_main_by_id = {item["fold"]: item for item in fold_data_main}

    unlabeled_uids = get_unlabeled_pool(cand_df, pos_df)
    unl_with_emb = [u for u in unlabeled_uids if u in embeddings]
    print(f"Positives: {len(pos_df)}, Unlabeled pool: {len(unl_with_emb)}")

    rng = np.random.default_rng(CONFIG["seed"])

    ens_rows = []
    ens_oof = []
    for split in cv_splits:
        fold = split["fold"]
        train_pos_uids = split["train"]
        main_item = fold_main_by_id[fold]
        val_uids = main_item["val_uids"]
        val_labels = main_item["y_val"].numpy()
        val_pos_uids = [u for u, l in zip(val_uids, val_labels) if l == 1]
        val_rn_uids = [u for u, l in zip(val_uids, val_labels) if l == 0]
        n_neg_train = main_item["n_train_rn"]


        val_set = set(val_pos_uids) | set(val_rn_uids)
        available_unl = [u for u in unl_with_emb if u not in val_set]
        n_neg_train = min(n_neg_train, len(available_unl))
        neg_idx = rng.choice(len(available_unl), size=n_neg_train, replace=False)
        train_neg_uids = [available_unl[i] for i in neg_idx]

        print(f"\nFold {fold}: {len(train_pos_uids)} train pos, {n_neg_train} train neg "
              f"(random, matched to main train_rn count), {len(val_pos_uids)} val pos, "
              f"{len(val_rn_uids)} val neg (PU-mined, same as main)")

        X_train, y_train, _ = build_dataset(train_pos_uids, train_neg_uids, embeddings)
        X_val, y_val, val_uid_list = build_dataset(val_pos_uids, val_rn_uids, embeddings)
        labels = y_val.numpy()

        score_sum = np.zeros(len(labels))
        for s in range(N_SEEDS):
            seed = _seed_for(fold, s)
            scores = _train_and_eval(X_train, y_train, X_val, y_val, seed)
            score_sum += scores
            if s in (4, 9, 24, 49):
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
                          "n_val_pos": int((labels == 1).sum()), "n_val_neg": int((labels == 0).sum()),
                          "n_train_pos": len([u for u in train_pos_uids if u in embeddings]),
                          "n_train_neg": n_neg_train})
        for uid, label, score in zip(val_uid_list, labels, avg_scores):
            ens_oof.append({"partner_uniprot": uid, "fold": fold,
                             "raw_score": float(score), "label": int(label)})

    ens_df = pd.DataFrame(ens_rows)
    oof_df = pd.DataFrame(ens_oof)
    ens_df.to_csv(os.path.join(OUT_DIR, "ablation_B_esm2_k50_ensemble_results.tsv"), sep="\t", index=False)
    oof_df.to_csv(os.path.join(OUT_DIR, "ablation_B_esm2_k50_ensemble_oof_records.tsv"), sep="\t", index=False)

    e_mean, e_std = ens_df["auprc"].mean(), ens_df["auprc"].std(ddof=0)
    overall_oof = float(average_precision_score(oof_df["label"], oof_df["raw_score"]))

    print("\n" + "=" * 72)
    print(f"Ablation B (ESM-2): K={N_SEEDS}-SEED ENSEMBLE SUMMARY")
    print("=" * 72)
    print(ens_df.to_string(index=False))
    print(f"\nMean AUPRC={e_mean:.4f} +/- {e_std:.4f}; "
          f"Mean AUROC={ens_df['auroc'].mean():.4f}; Overall OOF AUPRC={overall_oof:.4f}")

    summary = {
        "ablation": "B",
        "config": "ablation_B_esm2_k50",
        "description": "Naive binary (ESM-2 640-dim), random negative sampling, no PU",
        "hidden_sizes": ARCH["hidden_sizes"],
        "n_seeds": N_SEEDS,
        "cv_auprc_mean": float(e_mean),
        "cv_auprc_std": float(e_std),
        "cv_auroc_mean": float(ens_df["auroc"].mean()),
        "overall_oof_auprc": overall_oof,
    }
    with open(os.path.join(OUT_DIR, "ablation_B_esm2_k50_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nAblation B (ESM-2) complete.")


if __name__ == "__main__":
    main()
