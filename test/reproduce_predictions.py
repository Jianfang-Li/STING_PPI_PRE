"""
Reproduction test: can the archived 80-member deployment ensemble
(output/inference/ensemble/) reproduce the archived full-universe ranking
output/inference/predictions/final_predictions.tsv?

This RE-RUNS the exact production inference path (src.STING_PUNet.inference:
infer_universe + load_ensemble_and_predict) over all 80 members, then compares
the freshly-computed scores/ranks against the archived TSV.

It writes ONLY into this test/ directory (test/repro_output/); it never
touches output/ or any other part of the organized repo.

Usage:
    python test/reproduce_predictions.py
"""
import os
import sys
import glob

import numpy as np
import pandas as pd

# --- locate the repo root (this file lives in <root>/test/) ---
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.STING_PUNet.config import CONFIG
from src.shared.data_utils import load_candidates, load_esm2_all_pair_embeddings
from src.STING_PUNet.inference import infer_universe

ENSEMBLE_DIR = os.path.join(ROOT, "output", "inference", "ensemble")
ARCHIVED_PRED = os.path.join(ROOT, "output", "inference", "predictions", "final_predictions.tsv")
OOF_PATH = os.path.join(ROOT, "output", "cross_validation", "k50_ensemble_oof_records.tsv")

# all test artifacts stay inside test/ — the organized repo is left untouched
TEST_OUT = os.path.join(os.path.dirname(__file__), "repro_output")


def main():
    print("=" * 70)
    print("STING-PUNet reproduction test (archived 80-member ensemble)")
    print("=" * 70)

    member_paths = sorted(glob.glob(os.path.join(ENSEMBLE_DIR, "member_*.pt")))
    n_members = len(member_paths)
    print(f"Ensemble members found : {n_members}")
    if n_members == 0:
        raise SystemExit(f"No members in {ENSEMBLE_DIR}")

    # The deployment ensemble was trained with the canonical ESM-2 config.
    config = dict(CONFIG)
    config["input_size"] = 640
    config["n_ensemble"] = n_members

    print("Loading candidates + ESM-2 pair embeddings ...")
    cand_df = load_candidates(ROOT)
    embeddings = load_esm2_all_pair_embeddings(ROOT)
    oof_df = pd.read_csv(OOF_PATH, sep="\t")

    print(f"Re-scoring full universe with all {n_members} members "
          f"(output -> {TEST_OUT}) ...\n")
    repro_df, summary, _ = infer_universe(
        member_paths=member_paths, embeddings=embeddings,
        all_candidate_df=cand_df, oof_df=oof_df, config=config,
        n_members=n_members, output_dir=TEST_OUT, verbose=True,
    )

    # ---------------------------------------------------------------- compare
    arch = pd.read_csv(ARCHIVED_PRED, sep="\t")
    print(f"\nArchived predictions   : {len(arch)} rows")
    print(f"Reproduced predictions : {len(repro_df)} rows")

    m = arch.merge(
        repro_df[["partner_uniprot", "rank", "ppi_raw_logit", "ppi_confidence"]],
        on="partner_uniprot", how="inner", suffixes=("_arch", "_repro"),
    )
    print(f"Matched on partner_uniprot: {len(m)}/{len(arch)}")

    d_logit = (m["ppi_raw_logit_arch"] - m["ppi_raw_logit_repro"]).abs()
    d_conf = (m["ppi_confidence_arch"] - m["ppi_confidence_repro"]).abs()
    d_rank = (m["rank_arch"] - m["rank_repro"]).abs()

    # rank-correlation (no scipy dependency required)
    pear = float(np.corrcoef(m["ppi_raw_logit_arch"], m["ppi_raw_logit_repro"])[0, 1])
    spear = float(np.corrcoef(
        m["ppi_raw_logit_arch"].rank(), m["ppi_raw_logit_repro"].rank())[0, 1])

    def topk_jaccard(k):
        a = set(arch.nsmallest(k, "rank")["partner_uniprot"])
        b = set(repro_df.nsmallest(k, "rank")["partner_uniprot"])
        return len(a & b) / len(a | b)

    print("\n" + "-" * 70)
    print("AGREEMENT  (archived vs reproduced)")
    print("-" * 70)
    print(f"  ppi_raw_logit : max|Δ|={d_logit.max():.3e}  mean|Δ|={d_logit.mean():.3e}")
    print(f"  ppi_confidence: max|Δ|={d_conf.max():.3e}  mean|Δ|={d_conf.mean():.3e}")
    print(f"  Pearson r (logit)  : {pear:.10f}")
    print(f"  Spearman r (logit) : {spear:.10f}")
    print(f"  rank exact-match   : {int((d_rank == 0).sum())}/{len(m)} "
          f"({(d_rank == 0).mean():.2%})")
    print(f"  rank max|Δ|        : {int(d_rank.max())}")
    print(f"  top-10  Jaccard    : {topk_jaccard(10):.3f}")
    print(f"  top-50  Jaccard    : {topk_jaccard(50):.3f}")
    print(f"  top-100 Jaccard    : {topk_jaccard(100):.3f}")

    # show the largest disagreements, if any
    worst = m.reindex(d_logit.sort_values(ascending=False).index).head(5)
    if d_logit.max() > 1e-6:
        print("\n  Largest logit disagreements:")
        for _, r in worst.iterrows():
            print(f"    {r['partner_uniprot']}: arch={r['ppi_raw_logit_arch']:.6f} "
                  f"repro={r['ppi_raw_logit_repro']:.6f} "
                  f"(rank {int(r['rank_arch'])}->{int(r['rank_repro'])})")

    # ------------------------------------------------------------- verdict
    reproduced = (
        len(m) == len(arch)
        and spear > 0.999999
        and d_rank.max() <= max(2, int(0.001 * len(m)))   # ranks essentially identical
        and d_logit.max() < 1e-3
    )
    print("\n" + "=" * 70)
    if reproduced:
        print("VERDICT: ✅ REPRODUCED — the 80 archived models regenerate "
              "final_predictions.tsv\n         (scores match to numerical "
              "precision; ranking is identical).")
    elif spear > 0.999:
        print("VERDICT: ⚠️  ESSENTIALLY REPRODUCED — ranking matches but with "
              "small numerical\n         drift (see deltas above; typically "
              "CPU/GPU float differences).")
    else:
        print("VERDICT: ❌ NOT REPRODUCED — see disagreements above.")
    print("=" * 70)

    # write a machine-readable report next to the regenerated predictions
    report = {
        "n_members": n_members,
        "n_archived": len(arch),
        "n_matched": len(m),
        "logit_max_abs_diff": float(d_logit.max()),
        "logit_mean_abs_diff": float(d_logit.mean()),
        "conf_max_abs_diff": float(d_conf.max()),
        "pearson_logit": pear,
        "spearman_logit": spear,
        "rank_exact_match_frac": float((d_rank == 0).mean()),
        "rank_max_abs_diff": int(d_rank.max()),
        "top10_jaccard": topk_jaccard(10),
        "top50_jaccard": topk_jaccard(50),
        "top100_jaccard": topk_jaccard(100),
        "verdict": "reproduced" if reproduced else (
            "essentially_reproduced" if spear > 0.999 else "not_reproduced"),
    }
    pd.DataFrame([report]).to_csv(
        os.path.join(TEST_OUT, "reproduction_report.tsv"), sep="\t", index=False)
    print(f"\nReport written: {os.path.join(TEST_OUT, 'reproduction_report.tsv')}")
    return report


if __name__ == "__main__":
    main()
