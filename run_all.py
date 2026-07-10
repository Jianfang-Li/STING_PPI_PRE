"""
Master runner for STING-PUNet (ESM-2 Main Method + ablations + figures).

The pipeline is organized into three modules under src/STING_PUNet/, each
reusing cached artifacts on disk when present (delete the relevant output/
subdir, or clear output/inference/ensemble/, to force recomputation):

  1. Cross-validation model training      -> output/cross_validation/
     (src/STING_PUNet/cv_training.py): homology-controlled fold caches +
     K=50 seed-ensemble CV for the Main Method and Ablation A.
  2. Inference-model training             -> output/pu_mining/, output/inference/ensemble/
     (src/STING_PUNet/inference_training.py): deployment reliable-negative
     mining + B-member bootstrap ensemble (Methods 3, 4.3).
  3. Inference                            -> output/inference/predictions/
     (src/STING_PUNet/inference.py): full-universe scoring, no working
     threshold, precision@k / top-k enrichment diagnostics (Methods 5.3).
  4. Ablation A (MINT embeddings)         -> output/ablation/ablation_A/
  5. Ablation B (naive random negatives)  -> output/ablation/ablation_B/
  6. Figures                              -> output/figures/
     (src/figures/generate_figures.py)

Usage:
    python run_all.py                  # CV + inference training + inference + figures
    python run_all.py --with-ablations # also run Ablations A and B
    python run_all.py --skip-cv --skip-train   # inference only, reusing caches/ensemble
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-ablations", action="store_true",
                        help="Also run Ablation A (MINT) and Ablation B (naive negatives).")
    parser.add_argument("--skip-cv", action="store_true",
                        help="Skip CV model training (assumes its outputs already exist).")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip inference-model training (reuse the ensemble on disk).")
    parser.add_argument("--skip-infer", action="store_true",
                        help="Skip the full-universe inference stage.")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()

    if not args.skip_cv:
        _banner("STEP 1: Cross-validation model training (K=50 CV, Main Method + Ablation A)")
        from src.STING_PUNet.cv_training import main as run_cv_training
        run_cv_training()

    if not args.skip_train:
        _banner("STEP 2: Inference-model training (RN mining + bootstrap deployment ensemble)")
        from src.STING_PUNet.inference_training import main as run_inference_training
        run_inference_training()

    if not args.skip_infer:
        _banner("STEP 3: Inference (full-universe scoring, ranking-only)")
        from src.STING_PUNet.inference import main as run_inference
        run_inference()

    if args.with_ablations:
        # Ablation A's K=50 CV is already trained in STEP 1 (cv_training runs
        # both the Main Method and Ablation A); only re-run it standalone if CV
        # was skipped.
        if args.skip_cv:
            _banner("STEP 4: Ablation A (MINT cross-chain embeddings)")
            from src.ablation_A.run_ablation_a import main as run_abl_a
            run_abl_a()
        else:
            print("\n[Ablation A already trained in STEP 1 -- skipping duplicate run]")

        _banner("STEP 5: Ablation B (naive random negatives)")
        from src.ablation_B.run_ablation_b_esm2 import main as run_abl_b
        run_abl_b()

    if not args.skip_figures:
        _banner("STEP 6: Generate all figures")
        fig_script = os.path.join(ROOT, "src", "figures", "generate_figures.py")
        r = subprocess.run([sys.executable, fig_script])
        if r.returncode != 0:
            print("  WARNING: figure generation returned non-zero exit code")

    _banner("ALL STAGES COMPLETE")


def _banner(text):
    print("\n" + "=" * 64 + f"\n{text}\n" + "=" * 64)


if __name__ == "__main__":
    main()
