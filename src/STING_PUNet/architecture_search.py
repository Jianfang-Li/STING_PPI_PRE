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
from src.STING_PUNet.pu_mining import PUMiner
from src.STING_PUNet.config import CONFIG
from src.shared.data_utils import (
    load_esm2_all_pair_embeddings,
    load_positives,
)
from src.shared.homology_split import make_cv_splits_mmseqs
from src.shared.metrics import compute_auprc, compute_auroc, compute_best_threshold
from src.shared.model import PPIClassifier, predict, train_model

OUT_DIR = os.path.join(ROOT, "output", "cross_validation", "network_search")
FOLD_ASSIGN_PATH = os.path.join(ROOT, "output", "cross_validation", "cv_fold_assignments.tsv")
FOLD_DATA_CACHE = os.path.join(ROOT, "output", "cross_validation", "fold_data_cache_esm2.pt")

INPUT_SIZE = 640

# Reference: original Ablation A baseline (ESM-2 + [512,256,128] + default
# hparams, single seed) achieved 0.7997. This search aims to find
# the best architecture/hyperparameters for ESM-2 as the new Main Method.
ESM2_BASELINE_AUPRC = 0.7997

DEFAULT_HPARAMS = {
    "dropout": CONFIG["dropout"],
    "pos_weight_cap": CONFIG["pos_weight_cap"],
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "early_stopping_patience": CONFIG.get("early_stopping_patience", 25),
}

# ---------------------------------------------------------------------------
# Stage 1: architecture search sized for the
# 640-dim ESM-2 input (much smaller than MINT's 2560-dim).
ARCH_CONFIGS = [
    {"network_name": "bn_512_256_128", "display_name": "BN MLP 640-512-256-128-1 (ablation A baseline)",
     "hidden_sizes": [512, 256, 128], "use_batchnorm": True},
    {"network_name": "bn_1024_512_128", "display_name": "BN MLP 640-1024-512-128-1",
     "hidden_sizes": [1024, 512, 128], "use_batchnorm": True},
    {"network_name": "bn_1024_512_256_128", "display_name": "BN MLP 640-1024-512-256-128-1",
     "hidden_sizes": [1024, 512, 256, 128], "use_batchnorm": True},
    {"network_name": "bn_2048_1024_256", "display_name": "BN MLP 640-2048-1024-256-1",
     "hidden_sizes": [2048, 1024, 256], "use_batchnorm": True},
    {"network_name": "bn_768_384_128", "display_name": "BN MLP 640-768-384-128-1",
     "hidden_sizes": [768, 384, 128], "use_batchnorm": True},
    {"network_name": "bn_256_128", "display_name": "BN MLP 640-256-128-1",
     "hidden_sizes": [256, 128], "use_batchnorm": True},
    {"network_name": "bn_512_256", "display_name": "BN MLP 640-512-256-1",
     "hidden_sizes": [512, 256], "use_batchnorm": True},
    {"network_name": "ln_mlp_512_256_128", "display_name": "LayerNorm MLP 640-512-256-128-1 (no BN)",
     "hidden_sizes": [512, 256, 128], "use_batchnorm": False},
]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 72)
    print("NEW Main Method (ESM-2, 640-dim) optimization")
    print(f"Reference: ESM-2 + [512,256,128] (single seed) = {ESM2_BASELINE_AUPRC:.4f}")
    print("=" * 72)

    pos_df = load_positives(ROOT)
    embeddings = load_esm2_all_pair_embeddings(ROOT)
    mining_pool_uids = _load_mining_pool(embeddings)
    cv_splits = _load_or_create_cv_splits(pos_df)

    print(f"Positives: {len(pos_df)}")
    print(f"Mining pool (ESM-2 available): {len(mining_pool_uids)}")

    fold_data = _prepare_fold_data(
        pos_df=pos_df,
        mining_pool_uids=mining_pool_uids,
        embeddings=embeddings,
        cv_splits=cv_splits,
        config=CONFIG,
    )

    all_results = []
    all_oof_records = []
    all_logs = []

    print("\n" + "#" * 72)
    print("STAGE 1: Architecture search")
    print("#" * 72)
    stage1_configs = [_full_config(c) for c in ARCH_CONFIGS]
    _run_stage(stage1_configs, fold_data, all_results, all_oof_records, all_logs)

    stage1_summary = _summarize(pd.DataFrame(all_results), pd.DataFrame(all_oof_records))
    print("\nStage 1 summary:")
    print(stage1_summary[["network_name", "cv_auprc_mean", "cv_auprc_std",
                           "cv_auroc_mean", "overall_oof_auprc"]].to_string(index=False))

    best_arch_name = stage1_summary.iloc[0]["network_name"]
    best_arch = next(c for c in ARCH_CONFIGS if c["network_name"] == best_arch_name)
    print(f"\nBest Stage-1 architecture: {best_arch['display_name']} "
          f"(AUPRC={stage1_summary.iloc[0]['cv_auprc_mean']:.4f})")

    print("\n" + "#" * 72)
    print("STAGE 2: Hyperparameter search around best architecture")
    print("#" * 72)
    stage2_configs = _build_hparam_configs(best_arch)
    _run_stage(stage2_configs, fold_data, all_results, all_oof_records, all_logs)

    results_df = pd.DataFrame(all_results)
    oof_df = pd.DataFrame(all_oof_records)
    log_df = pd.DataFrame(all_logs)

    results_path = os.path.join(OUT_DIR, "search_cv_results.tsv")
    oof_path = os.path.join(OUT_DIR, "search_oof_records.tsv")
    log_path = os.path.join(OUT_DIR, "search_training_log.tsv")
    results_df.to_csv(results_path, sep="\t", index=False)
    oof_df.to_csv(oof_path, sep="\t", index=False)
    log_df.to_csv(log_path, sep="\t", index=False)

    summary_df = _summarize(results_df, oof_df)
    best_row = summary_df.iloc[0].to_dict()
    summary_path = os.path.join(OUT_DIR, "search_cv_summary.tsv")
    best_tsv_path = os.path.join(OUT_DIR, "best_config.tsv")
    best_json_path = os.path.join(OUT_DIR, "best_config.json")
    summary_df.to_csv(summary_path, sep="\t", index=False)
    pd.DataFrame([best_row]).to_csv(best_tsv_path, sep="\t", index=False)
    with open(best_json_path, "w") as f:
        json.dump(best_row, f, indent=2)

    print("\n" + "=" * 72)
    print("FULL SEARCH SUMMARY (ESM-2 Main Method)")
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print("\nBest config:")
    print(f"  {best_row['display_name']} "
          f"(mean AUPRC={best_row['cv_auprc_mean']:.4f} +/- {best_row['cv_auprc_std']:.4f}, "
          f"overall OOF AUPRC={best_row['overall_oof_auprc']:.4f})")
    print(f"\nReference (ESM-2 baseline): {ESM2_BASELINE_AUPRC:.4f}")
    if best_row["cv_auprc_mean"] > ESM2_BASELINE_AUPRC:
        print(f"  >>> Best config beats reference baseline by "
              f"{best_row['cv_auprc_mean'] - ESM2_BASELINE_AUPRC:+.4f}")
    else:
        print(f"  >>> Best config still {ESM2_BASELINE_AUPRC - best_row['cv_auprc_mean']:.4f} "
              f"below reference baseline")
    print(f"\nSaved results -> {results_path}")
    print(f"Saved summary -> {summary_path}")
    print(f"Saved best config -> {best_json_path}")


# ---------------------------------------------------------------------------
def _full_config(arch_cfg):
    cfg = dict(DEFAULT_HPARAMS)
    cfg.update(arch_cfg)
    return cfg


def _build_hparam_configs(best_arch):
    configs = []
    for dropout in (0.2, 0.4, 0.5):
        c = _full_config(best_arch)
        c["dropout"] = dropout
        c["network_name"] = f"{best_arch['network_name']}_drop{dropout}"
        c["display_name"] = f"{best_arch['display_name']} + dropout={dropout}"
        configs.append(c)
    for pwc in (3.0, 7.0, 10.0):
        c = _full_config(best_arch)
        c["pos_weight_cap"] = pwc
        c["network_name"] = f"{best_arch['network_name']}_pw{pwc}"
        c["display_name"] = f"{best_arch['display_name']} + pos_weight_cap={pwc}"
        configs.append(c)
    for wd in (1e-5, 1e-3):
        c = _full_config(best_arch)
        c["weight_decay"] = wd
        c["network_name"] = f"{best_arch['network_name']}_wd{wd}"
        c["display_name"] = f"{best_arch['display_name']} + weight_decay={wd}"
        configs.append(c)
    # Joint regularization variants
    c = _full_config(best_arch)
    c["dropout"] = 0.4
    c["weight_decay"] = 1e-3
    c["network_name"] = f"{best_arch['network_name']}_highreg"
    c["display_name"] = f"{best_arch['display_name']} + dropout=0.4,weight_decay=1e-3"
    configs.append(c)
    c = _full_config(best_arch)
    c["dropout"] = 0.2
    c["pos_weight_cap"] = 7.0
    c["network_name"] = f"{best_arch['network_name']}_lowreg_hipw"
    c["display_name"] = f"{best_arch['display_name']} + dropout=0.2,pos_weight_cap=7.0"
    configs.append(c)
    return configs


def _run_stage(configs, fold_data, all_results, all_oof_records, all_logs):
    for idx, cfg in enumerate(configs):
        print("\n" + "-" * 72)
        print(f"[{idx + 1}/{len(configs)}] {cfg['display_name']}")
        print("-" * 72)
        fold_metrics, oof_records, training_logs = _run_config_cv(cfg, fold_data)
        all_results.extend(fold_metrics)
        all_oof_records.extend(oof_records)
        all_logs.extend(training_logs)

        auprcs = [m["auprc"] for m in fold_metrics]
        aurocs = [m["auroc"] for m in fold_metrics]
        overall = _overall_oof_auprc(oof_records)
        print(f"Mean AUPRC={np.mean(auprcs):.4f} +/- {np.std(auprcs):.4f}; "
              f"Mean AUROC={np.mean(aurocs):.4f}; Overall OOF AUPRC={overall:.4f}")


def _load_mining_pool(embeddings):
    part_path = os.path.join(ROOT, "output", "pu_mining", "partition.tsv")
    part_df = pd.read_csv(part_path, sep="\t")
    pool = list(part_df[part_df["split"] == "mining_pool"]["partner_uniprot"])
    return [u for u in pool if u in embeddings]


def _load_or_create_cv_splits(pos_df):
    if os.path.exists(FOLD_ASSIGN_PATH):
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

    mmseqs_work = os.path.join(ROOT, "output", "pu_mining", "mmseqs_tmp")
    splits = make_cv_splits_mmseqs(
        pos_df, n_folds=CONFIG["n_folds"], seed=CONFIG["seed"],
        min_seq_id=0.30, coverage=0.8, work_dir=mmseqs_work,
    )
    rows = [{"partner_uniprot": uid, "fold": sp["fold"]}
            for sp in splits for uid in sp["val"]]
    pd.DataFrame(rows).to_csv(FOLD_ASSIGN_PATH, sep="\t", index=False)
    return splits


def _prepare_fold_data(pos_df, mining_pool_uids, embeddings, cv_splits, config):
    if os.path.exists(FOLD_DATA_CACHE):
        print(f"\nLoading cached PU-mined fold data from {FOLD_DATA_CACHE}")
        prepared = torch.load(FOLD_DATA_CACHE)
        for item in prepared:
            print(f"  Fold {item['fold']}: train_pos={item['n_train_pos']}, "
                  f"train_rn={item['n_train_rn']}, val_pos={item['n_val_pos']}, "
                  f"val_neg={item['n_val_neg']}")
        return prepared

    miner = PUMiner(
        spy_folds=config["pu_spy_folds"],
        n_iterations=config["pu_iterations"],
        n_bootstrap=config["pu_n_bootstrap"],
        stability_thr=config["pu_stability_thr"],
        threshold_pct=config["pu_threshold_pct"],
        seed=config["seed"],
        verbose=True,
    )

    fold_rows = []
    prepared = []
    for split in cv_splits:
        fold = split["fold"]
        train_pos_uids = split["train"]
        val_pos_uids = split["val"]
        print(f"\nPreparing fold {fold}: {len(train_pos_uids)} train positives, "
              f"{len(val_pos_uids)} validation positives")

        rn_uids, _ = miner.mine(
            pos_uids=train_pos_uids,
            unlabeled_uids=mining_pool_uids,
            embeddings=embeddings,
        )

        rng = np.random.default_rng(config["seed"] + fold)
        rn_arr = np.array(rn_uids)
        n_val_rn = min(int(len(rn_arr) * 0.2), 500)
        val_rn_idx = rng.choice(len(rn_arr), size=n_val_rn, replace=False)
        train_rn_idx = np.setdiff1d(np.arange(len(rn_arr)), val_rn_idx)
        train_rn_uids = list(rn_arr[train_rn_idx])
        val_rn_uids = list(rn_arr[val_rn_idx])

        X_train, y_train, _ = build_dataset(
            train_pos_uids, train_rn_uids, embeddings
        )
        X_val, y_val, val_uids = build_dataset(
            val_pos_uids, val_rn_uids, embeddings
        )

        prepared.append({
            "fold": fold,
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "val_uids": val_uids,
            "n_train_pos": int((y_train == 1).sum().item()),
            "n_train_rn": int((y_train == 0).sum().item()),
            "n_val_pos": int((y_val == 1).sum().item()),
            "n_val_neg": int((y_val == 0).sum().item()),
        })
        fold_rows.append({
            "fold": fold,
            "n_train_pos": int((y_train == 1).sum().item()),
            "n_train_rn": int((y_train == 0).sum().item()),
            "n_val_pos": int((y_val == 1).sum().item()),
            "n_val_neg": int((y_val == 0).sum().item()),
        })
        print(f"  RNs: train={len(train_rn_uids)}, val={len(val_rn_uids)}")

    pd.DataFrame(fold_rows).to_csv(
        os.path.join(OUT_DIR, "fold_data_summary.tsv"),
        sep="\t", index=False,
    )
    torch.save(prepared, FOLD_DATA_CACHE)
    print(f"Saved fold data cache -> {FOLD_DATA_CACHE}")
    return prepared


def _run_config_cv(cfg, fold_data):
    fold_metrics = []
    oof_records = []
    training_logs = []
    for item in fold_data:
        fold = item["fold"]
        model = PPIClassifier(
            input_size=INPUT_SIZE,
            hidden_sizes=tuple(cfg["hidden_sizes"]),
            dropout=cfg["dropout"],
            use_batchnorm=cfg["use_batchnorm"],
        )
        n_params = _count_trainable_params(model)
        print(f"  Fold {fold}: training {cfg['network_name']} "
              f"({n_params:,} trainable params)")
        log = train_model(
            model=model,
            X_train=item["X_train"],
            y_train=item["y_train"],
            X_val=item["X_val"],
            y_val=item["y_val"],
            epochs=CONFIG.get("cv_epochs", CONFIG["epochs"]),
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            pos_weight=cfg["pos_weight_cap"],
            seed=CONFIG["seed"] + fold,
            eval_every=1,
            verbose=False,
            early_stopping=True,
            patience=cfg["early_stopping_patience"],
        )

        _, scores = predict(model, item["X_val"])
        labels = item["y_val"].numpy()
        auprc = compute_auprc(labels, scores)
        auroc = compute_auroc(labels, scores)
        threshold = compute_best_threshold(labels, scores)
        fold_metrics.append({
            "network_name": cfg["network_name"],
            "display_name": cfg["display_name"],
            "hidden_sizes": str(cfg["hidden_sizes"]),
            "use_batchnorm": cfg["use_batchnorm"],
            "dropout": cfg["dropout"],
            "pos_weight_cap": cfg["pos_weight_cap"],
            "lr": cfg["lr"],
            "weight_decay": cfg["weight_decay"],
            "n_params": n_params,
            "fold": fold,
            "auprc": auprc,
            "auroc": auroc,
            "best_threshold": threshold,
            "n_val": len(labels),
            "n_val_pos": item["n_val_pos"],
            "n_val_neg": item["n_val_neg"],
            "n_train_pos": item["n_train_pos"],
            "n_train_rn": item["n_train_rn"],
        })
        for uid, label, score in zip(item["val_uids"], labels, scores):
            oof_records.append({
                "network_name": cfg["network_name"],
                "display_name": cfg["display_name"],
                "partner_uniprot": uid,
                "fold": fold,
                "raw_score": float(score),
                "label": int(label),
            })
        for row in log:
            row = dict(row)
            row["network_name"] = cfg["network_name"]
            row["display_name"] = cfg["display_name"]
            row["fold"] = fold
            training_logs.append(row)
        print(f"    AUPRC={auprc:.4f} AUROC={auroc:.4f}")
    return fold_metrics, oof_records, training_logs


def _summarize(results_df, oof_df):
    summary_rows = []
    for network_name, group in results_df.groupby("network_name", sort=False):
        display_name = group["display_name"].iloc[0]
        oof_group = oof_df[oof_df["network_name"] == network_name]
        labels = oof_group["label"].values
        scores = oof_group["raw_score"].values
        summary_rows.append({
            "network_name": network_name,
            "display_name": display_name,
            "hidden_sizes": group["hidden_sizes"].iloc[0],
            "use_batchnorm": bool(group["use_batchnorm"].iloc[0]),
            "dropout": float(group["dropout"].iloc[0]),
            "pos_weight_cap": float(group["pos_weight_cap"].iloc[0]),
            "lr": float(group["lr"].iloc[0]),
            "weight_decay": float(group["weight_decay"].iloc[0]),
            "n_params": int(group["n_params"].iloc[0]),
            "cv_auprc_mean": float(group["auprc"].mean()),
            "cv_auprc_std": float(group["auprc"].std(ddof=0)),
            "cv_auroc_mean": float(group["auroc"].mean()),
            "cv_auroc_std": float(group["auroc"].std(ddof=0)),
            "overall_oof_auprc": float(average_precision_score(labels, scores)),
            "n_folds": int(group["fold"].nunique()),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(
        ["cv_auprc_mean", "overall_oof_auprc", "cv_auroc_mean"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    summary_df["selected"] = False
    summary_df.loc[0, "selected"] = True
    return summary_df


def _overall_oof_auprc(oof_records):
    df = pd.DataFrame(oof_records)
    if df.empty:
        return float("nan")
    return float(average_precision_score(df["label"].values, df["raw_score"].values))


def _count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    main()
