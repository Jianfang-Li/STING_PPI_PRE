"""
MODULE 3 — Inference (full-universe scoring, Methods 5.3 / 8).

Loads the deployment ensemble (output/inference/ensemble/), averages member
logits over the full 8,793-candidate universe, and writes the ranked deliverable
plus ranking-quality diagnostics. No working threshold is fit and no candidate
is binarized (Methods 5.3, 5.4): the deliverable is the ranked list itself.

Run as a module to score the universe with the ensemble on disk (it is trained
first only if missing):

    python -m src.STING_PUNet.inference

Ranking is by ``ppi_raw_logit`` (the averaged pre-sigmoid logit); the reported
``ppi_confidence = sigmoid(ppi_raw_logit)`` is for interpretability only.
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
from src.shared.data_utils import load_candidates, load_positives, load_esm2_all_pair_embeddings
from src.shared.model import PPIClassifier, predict

TARGET_RANK_REGION = 400     # descriptive reporting cutoff only (not enforced/optimized)
TARGET_RAW_MIN = 0.8         # descriptive reporting cutoff only (not enforced/optimized)

OUT_ROOT = os.path.join(ROOT, "output")
INFER_DIR = os.path.join(OUT_ROOT, "inference")
ENSEMBLE_DIR = os.path.join(INFER_DIR, "ensemble")
PRED_DIR = os.path.join(INFER_DIR, "predictions")
PU_DIR = os.path.join(OUT_ROOT, "pu_mining")
FIG_DIR = os.path.join(OUT_ROOT, "figures")
OOF_PATH = os.path.join(OUT_ROOT, "cross_validation", "k50_ensemble_oof_records.tsv")


# ════════════════════════════════════════════════════════════════════════════
# Ensemble scoring primitives
# ════════════════════════════════════════════════════════════════════════════

def load_ensemble_and_predict(member_paths, X, config, n_members=None):
    """
    Load ensemble members and return the average raw logits + probabilities.
    Logits are averaged in float64 (see src/shared/model.py::predict for why
    this matters for rank discrimination among high-confidence members).
    """
    if n_members is not None:
        member_paths = member_paths[:n_members]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_logits = []
    for path in member_paths:
        model = PPIClassifier(
            input_size=config["input_size"],
            hidden_sizes=tuple(config["hidden_sizes"]),
            dropout=config["dropout"],
            use_batchnorm=config.get("use_batchnorm", True),
        )
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.to(device).eval()
        logits, _ = predict(model, X.float(), device=device)
        all_logits.append(logits.astype(np.float64))
    avg_logits = np.mean(all_logits, axis=0)
    avg_probs = 1.0 / (1.0 + np.exp(-avg_logits))
    return avg_logits, avg_probs


def precision_at_k_from_oof(oof_df, k_vals=(10, 20, 50, 100)):
    """Precision@k on the pooled K=50 OOF scores (Methods 5.2)."""
    labels = oof_df["label"].values
    scores = oof_df["raw_score"].values
    order = np.argsort(scores)[::-1]
    return {k: float(labels[order[:k]].mean()) for k in k_vals}


def infer_universe(member_paths, embeddings, all_candidate_df, oof_df,
                   config, n_members, output_dir,
                   k_vals=(10, 20, 50, 100), verbose=True):
    """
    Score all candidates with the deployment ensemble (Methods 5.3). No
    threshold, no binary classification.

    Returns: predictions_df, summary_dict, precision_at_k_df.
    """
    os.makedirs(output_dir, exist_ok=True)
    if n_members is None:
        n_members = len(member_paths)
    n_members = min(int(n_members), len(member_paths))

    cand_uids = list(all_candidate_df["partner_uniprot"])
    cand_uids_present = [u for u in cand_uids if u in embeddings]
    if verbose:
        print(f"Scoring {len(cand_uids_present)} candidates "
              f"with {n_members} deployment ensemble members...")
    X_all = torch.stack([embeddings[u] for u in cand_uids_present]).float()
    avg_logits, avg_probs = load_ensemble_and_predict(member_paths, X_all, config, n_members)

    cand_meta = all_candidate_df.set_index("partner_uniprot")
    rows = []
    for uid, raw_score, raw_logit in zip(cand_uids_present, avg_probs, avg_logits):
        row = {
            "partner_uniprot": uid,
            "ppi_confidence": float(raw_score),
            "ppi_raw_logit": float(raw_logit),
        }
        if uid in cand_meta.index:
            for col in ["rf2ppi_score", "source", "sequence_accession",
                        "sequence_length", "sequence_status"]:
                if col in cand_meta.columns:
                    row[col] = cand_meta.loc[uid, col]
        rows.append(row)
    pred_df = pd.DataFrame(rows)
    # Rank by ppi_raw_logit (the pre-sigmoid value), not ppi_confidence: sigmoid
    # maps a wide range of large logits to probabilities indistinguishable at
    # float64 precision once close to 1.0, which silently collapses ties among
    # the most confident candidates. The logit has no such ceiling, so sorting
    # by it preserves discrimination at the top of the list. The map is
    # monotone, so it gives the same ordering ppi_confidence would at infinite
    # precision -- it just avoids the precision loss.
    pred_df = pred_df.sort_values("ppi_raw_logit", ascending=False).reset_index(drop=True)
    pred_df.insert(0, "rank", np.arange(1, len(pred_df) + 1))
    pred_df.to_csv(os.path.join(output_dir, "final_predictions.tsv"), sep="\t", index=False)

    translocation_genes = {
        "SEC16B": "O15027", "SEC31A": "O94979",
        "COPA": "P53621", "COPB2": "P35606",
        "COG3": "Q9UKU7", "COG1": "Q8WTW3",
        "STX5": "Q13190", "CHMP2B": "Q9UQN3",
        "USO1": "O60763", "ACBD3": "Q9H3P7",
    }
    rank_lookup = pred_df.set_index("partner_uniprot")
    tloc_rows = []
    for g_idx, (gene, uid) in enumerate(translocation_genes.items()):
        if uid in rank_lookup.index:
            r = rank_lookup.loc[uid]
            tloc_rows.append({"gene": gene, "uid": uid, "score": float(r["ppi_confidence"]),
                              "rank": int(r["rank"]), "in_universe": True, "g_idx": g_idx // 2})
        else:
            tloc_rows.append({"gene": gene, "uid": uid, "score": 0.0, "rank": -1,
                              "in_universe": False, "g_idx": g_idx // 2})
    pd.DataFrame(tloc_rows).to_csv(
        os.path.join(output_dir, "translocation_axis_predictions.tsv"), sep="\t", index=False)

    # --- Ranking-quality diagnostics (Methods 5.2): precision@k and top-k
    # enrichment vs random. No threshold. ---
    prec_at_k = precision_at_k_from_oof(oof_df, k_vals)
    prevalence = float(oof_df["label"].mean())
    prec_rows = []
    for k in k_vals:
        prec_rows.append({
            "k": k, "precision_at_k_oof": prec_at_k[k],
            "enrichment_vs_random": prec_at_k[k] / prevalence if prevalence > 0 else np.nan,
        })
    prec_df = pd.DataFrame(prec_rows)
    prec_df.to_csv(os.path.join(output_dir, "precision_topk.tsv"), sep="\t", index=False)

    summary = {
        "n_candidates": len(pred_df),
        "n_deployment_members": n_members,
        "oof_prevalence": prevalence,
    }
    for k in k_vals:
        summary[f"precision_at_{k}"] = prec_at_k[k]
    pd.DataFrame([summary]).to_csv(
        os.path.join(output_dir, "prediction_summary.tsv"), sep="\t", index=False)

    if verbose:
        print("  Ranking quality by top-k list:")
        for row in prec_rows:
            print(f"    top-{row['k']}: precision@k(OOF)={row['precision_at_k_oof']:.3f}, "
                  f"enrichment={row['enrichment_vs_random']:.2f}x")

    return pred_df, summary, prec_df


# ════════════════════════════════════════════════════════════════════════════
# Orchestration — load ensemble, score, diagnostics, figure data
# ════════════════════════════════════════════════════════════════════════════

def run_inference(verbose=True):
    """Score the full universe with the deployment ensemble on disk."""
    print("=" * 60)
    print("STING-PUNet inference (ESM-2 deployment ensemble, full universe)")
    print("=" * 60)

    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    if not os.path.exists(OOF_PATH):
        raise RuntimeError(
            f"{OOF_PATH} not found. The K=50 CV stage (cv_training.py) must run "
            "before inference -- its pooled OOF scores anchor the precision@k / "
            "top-k enrichment diagnostics (Methods 5.2/5.3)."
        )

    member_paths = sorted(glob.glob(os.path.join(ENSEMBLE_DIR, "member_*.pt")))
    if not member_paths:
        print("No deployment ensemble found; training one first...")
        from src.STING_PUNet.inference_training import train_deployment_ensemble
        member_paths, _ = train_deployment_ensemble(force=False, verbose=verbose)
        member_paths = sorted(member_paths)
    n_members = len(member_paths)

    config = dict(CONFIG)
    config["input_size"] = 640

    # ---- Load data ----
    print("\n[1] Loading data...")
    cand_df = load_candidates(ROOT)
    pos_df = load_positives(ROOT)
    embeddings = load_esm2_all_pair_embeddings(ROOT)
    rn_df = pd.read_csv(os.path.join(PU_DIR, "reliable_negatives.tsv"), sep="\t")
    pos_uids = list(pos_df["partner_uniprot"])
    rn_uids = list(rn_df["partner_uniprot"])
    oof_df = pd.read_csv(OOF_PATH, sep="\t")
    print(f"  Candidates: {len(cand_df)}, positives: {len(pos_uids)}, "
          f"reliable negatives: {len(rn_uids)}, ensemble members: {n_members}")

    # ---- Full-universe inference ----
    print("\n[2] Full-universe inference...")
    pred_df, summary, prec_df = infer_universe(
        member_paths=member_paths, embeddings=embeddings, all_candidate_df=cand_df,
        oof_df=oof_df, config=config, n_members=n_members,
        output_dir=PRED_DIR, verbose=verbose)

    # ---- Score-distribution sanity check (saturation) ----
    raw = pred_df["ppi_confidence"].values
    n_exact_one = int((raw >= 1.0 - 1e-9).sum())
    n_near_one = int((raw >= 0.9999).sum())
    print(f"\n[3] Score distribution: {n_exact_one}/{len(raw)} exactly 1.0, "
          f"{n_near_one}/{len(raw)} >= 0.9999 (saturation check)")

    # ---- Positive-set ranking report (post-hoc only) ----
    print("\n[4] Positive-set ranking report...")
    _write_positive_report(pred_df, pos_df, pos_uids)

    # ---- Save config + summary ----
    config_flat = dict(config)
    config_flat["n_positives"] = len(pos_uids)
    config_flat["n_reliable_negatives"] = len(rn_uids)
    config_flat["n_exact_one"] = n_exact_one
    config_flat["n_near_one_0_9999"] = n_near_one
    pd.DataFrame([config_flat]).to_csv(
        os.path.join(INFER_DIR, "ppi_classifier_config.tsv"), sep="\t", index=False)
    _write_results_summary(config, prec_df, n_members, len(pos_uids), len(rn_uids),
                           n_exact_one, n_near_one, len(raw))

    # ---- Figure data ----
    print("\n[5] Generating figure data files...")
    _generate_figure_data(pred_df=pred_df, pos_uids=pos_uids, rn_uids=rn_uids, embeddings=embeddings)

    print("\nInference complete.")
    return config, summary


def _write_positive_report(pred_df, pos_df, pos_uids):
    rank_lookup = pred_df.set_index("partner_uniprot")
    report_cols = ["rank", "ppi_confidence", "ppi_raw_logit"]
    present = [u for u in pos_uids if u in rank_lookup.index]
    if not present:
        print("  59 curated positives: 0 candidates in universe")
        return
    sub = rank_lookup.loc[present]
    in_region = (sub["rank"] <= TARGET_RANK_REGION)
    raw_ok = (sub["ppi_confidence"] >= TARGET_RAW_MIN)
    both = in_region & raw_ok
    print(f"  59 curated positives: n={len(present)}, "
          f"rank<={TARGET_RANK_REGION}: {int(in_region.sum())}/{len(present)} "
          f"({in_region.mean():.1%}), "
          f"ppi_confidence>={TARGET_RAW_MIN}: {int(raw_ok.sum())}/{len(present)} "
          f"({raw_ok.mean():.1%}), both: {int(both.sum())}/{len(present)} ({both.mean():.1%}), "
          f"median rank={int(sub['rank'].median())}, worst rank={int(sub['rank'].max())}")
    out = sub.reset_index()[["partner_uniprot"] + report_cols]
    out["in_top_region"] = in_region.values
    out["conf_ge_min"] = raw_ok.values
    out["meets_both"] = both.values
    pos_out = pos_df[["partner_uniprot", "partner_gene", "gt_level"]].merge(
        out, on="partner_uniprot", how="left").sort_values("rank").reset_index(drop=True)
    pos_out.to_csv(
        os.path.join(PRED_DIR, "positive_samples_predictions.tsv"), sep="\t", index=False)


def _write_results_summary(config, prec_df, n_members, n_pos, n_rn,
                           n_exact_one, n_near_one, n_total):
    prec_lines = "\n".join(
        f"  top-{int(r.k)}: precision@k(OOF)={r.precision_at_k_oof:.3f}, "
        f"enrichment={r.enrichment_vs_random:.2f}x"
        for r in prec_df.itertuples())
    summary_txt = f"""=== Key Results Summary (ESM-2 Main Method, deployment stage) ===
Embedding: ESM-2 (640-dim, single-chain concat pair embeddings)
Architecture: MLP {config['hidden_sizes']}, BatchNorm, dropout={config['dropout']}
Deployment training set: {n_pos} curated positives vs {n_rn} PU-mined reliable
  negatives -- the same RN set also used as the K=50 CV/OOF training negative set.
  The positive ranks are an independent post-hoc generalization check (positives
  are not used to fit any threshold).
Ranking key: ppi_raw_logit (the pre-sigmoid value), not ppi_confidence.
ppi_confidence = sigmoid(ppi_raw_logit), the deployment ensemble's averaged
probability-scale score; the logit-to-confidence map is monotone.
Deployment ensemble: B={n_members} bootstrap members, standard resampling.

The deliverable is the full ranked candidate list
(output/inference/predictions/final_predictions.tsv); list trustworthiness is
quantified by precision@k / top-k enrichment on the K=50 OOF ranking for any top-k cut:
{prec_lines}

Score saturation check: {n_exact_one}/{n_total} candidates exactly 1.0, {n_near_one}/{n_total} >= 0.9999
"""
    with open(os.path.join(INFER_DIR, "results_summary.txt"), "w") as f:
        f.write(summary_txt)
    print("\n" + summary_txt)


def _generate_figure_data(pred_df, pos_uids, rn_uids, embeddings):
    """Write the figure-data TSVs that depend only on the deployment stage."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    for sub in ("Fig1E_ppi_landscape", "Fig_PU_mining", "Fig_S_embedding_separation"):
        os.makedirs(os.path.join(FIG_DIR, sub), exist_ok=True)

    pred_df[["partner_uniprot", "rank", "ppi_confidence"]].to_csv(
        os.path.join(FIG_DIR, "Fig1E_ppi_landscape", "Fig1E_data.tsv"), sep="\t", index=False)

    rn_path = os.path.join(PU_DIR, "reliable_negatives.tsv")
    if os.path.exists(rn_path):
        pd.read_csv(rn_path, sep="\t").to_csv(
            os.path.join(FIG_DIR, "Fig_PU_mining", "Fig_PU_mining_rn_data.tsv"),
            sep="\t", index=False)
    for fname, outname in [
        ("threshold_sensitivity.tsv", "Fig_PU_mining_threshold_sensitivity.tsv"),
        ("fold_count_sensitivity.tsv", "Fig_PU_mining_fold_sensitivity.tsv"),
    ]:
        src_path = os.path.join(PU_DIR, fname)
        if os.path.exists(src_path):
            pd.read_csv(src_path, sep="\t").to_csv(
                os.path.join(FIG_DIR, "Fig_PU_mining", outname), sep="\t", index=False)

    pos_embs = np.stack([embeddings[u].numpy() for u in pos_uids if u in embeddings])
    rn_embs = np.stack([embeddings[u].numpy() for u in rn_uids if u in embeddings])
    X_sep = np.concatenate([pos_embs, rn_embs], axis=0)
    y_sep = np.array([1] * len(pos_embs) + [0] * len(rn_embs))
    X_sc = StandardScaler().fit_transform(X_sep)
    lr_sep = LogisticRegression(C=0.1, max_iter=1000, random_state=42).fit(X_sc, y_sep)
    lr_auroc = roc_auc_score(y_sep, lr_sep.predict_proba(X_sc)[:, 1])
    mu_pos, mu_neg = pos_embs.mean(0), rn_embs.mean(0)
    s_pos, s_neg = pos_embs.var(0), rn_embs.var(0)
    fisher = float(np.sum((mu_pos - mu_neg) ** 2) / (np.sum(s_pos) + np.sum(s_neg) + 1e-12))
    pd.DataFrame([
        {"metric": "fisher_ratio", "value": fisher},
        {"metric": "lr_auroc", "value": lr_auroc},
        {"metric": "n_pos", "value": len(pos_embs)},
        {"metric": "n_rn", "value": len(rn_embs)},
    ]).to_csv(
        os.path.join(FIG_DIR, "Fig_S_embedding_separation",
                     "Fig_S_embedding_separation_data.tsv"), sep="\t", index=False)


def main():
    return run_inference()


if __name__ == "__main__":
    main()
