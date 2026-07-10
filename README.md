# STING-PUNet

**Proteome-wide prediction of the structural and spatial landscape of the STING interactome.**

STING-PUNet is a positive–unlabeled (PU) learning framework that predicts
which human proteins physically interact with STING along its activation-induced
translocation axis (ER → ERGIC → cis/trans-Golgi → endosome). It mines reliable
negatives from an unlabeled candidate pool, trains an ensemble of MLP
classifiers on ESM-2 pair embeddings, and scores the full candidate universe of
8,793 STING–X pairs.

This README is the engineering / reproducibility guide; the full methods are
described in the accompanying manuscript (in preparation).

---

## Method at a glance

| Stage | What it does | Code | Output |
|------|---------------|------|--------|
| 1. Candidate universe | 8,793 STING–X candidate pairs (DCA pre-screen, done upstream) | `data/sting_candidate_sequences.tsv` | — |
| 2. Features | ESM-2-8M single-chain embeddings (320-d) of STING and partner, concatenated → 640-d | `data/esm2_pair_embeddings.pt` | — |
| 3. Reliable-negative mining | Spy method + iterative refinement + bootstrap stability filter | `src/STING_PUNet/inference_training.py` (`mine_reliable_negatives`), `src/STING_PUNet/pu_mining.py` | `output/pu_mining/` |
| 4a. CV report (K=50) | 5-fold homology-controlled CV (positives **and** per-fold RN train/holdout split both via MMseqs2, ≤30% seq-id), K=50 seed-ensemble OOF scores | `src/STING_PUNet/cv_training.py` | `output/cross_validation/k50_*` |
| 4b. Deployment (B=80) | Full-data bootstrap ensemble: positive class = 59 curated positives, negative class = the 1,154 PU-mined reliable negatives, hard labels (no external prior list used as training signal); inference averages all 80 members; the stability knee is diagnostic only | `src/STING_PUNet/inference_training.py` (`train_deployment_ensemble`) | `output/inference/ensemble/` |
| 5. Inference | Full-universe scoring (no working threshold, Methods 5.3/5.4); precision@k / top-k enrichment diagnostics | `src/STING_PUNet/inference.py` | `output/inference/predictions/` |
| 6. Figures | All result figures | `src/figures/generate_figures.py` | `output/figures/` |
| Ablation A | MINT cross-chain embeddings, same pipeline | `src/ablation_A/run_ablation_a.py` | `output/ablation/ablation_A/` |
| Ablation B | Naive random negatives (no PU mining) | `src/ablation_B/run_ablation_b_esm2.py` | `output/ablation/ablation_B/` |

No probability calibration is used and **no working threshold is fit anywhere
in this pipeline** (Methods 5.3, 5.4): the deliverable is the ranked candidate
list itself, never a binary interactor/non-interactor split. The reported
`ppi_confidence` is the deployment ensemble's averaged probability-scale score
(`sigmoid(ppi_raw_logit)`), kept for reporting only; ranking is by the
pre-sigmoid `ppi_raw_logit` (see below).

Deployment inference uses the mean score from all **80** bootstrap ensemble
members. The ensemble-stability knee is retained as a convergence diagnostic,
not as a rule for selecting a smaller inference ensemble.

### Ranking-only deliverable, no working threshold (Section 5.3)

The framework deliberately fits no working threshold and binarizes no
candidate. Trustworthiness of any top-k cut a reader chooses is instead
quantified by **precision@k** and **top-k enrichment vs random** measured on
the pooled K=50 OOF ranking (Methods 5.2), for k = 10/20/50/100.

The deliverable ranks by **`ppi_raw_logit`** (the deployment ensemble's
averaged pre-sigmoid logit), not `ppi_confidence`: sigmoid saturates near 1.0
for a wide range of high-confidence logits, which silently collapses rank
discrimination at the top of the list — logit has no such ceiling.
`ppi_confidence = sigmoid(ppi_raw_logit)` is reported alongside for
interpretability only; the map is monotone, so it gives the same order. The
diagnostic panel is `output/figures/Fig1D_precision_at_k/`.

---

## Repository layout

```
STING_PUNet_final/
├── README.md                 ← you are here
├── LICENSE                   ← MIT (placeholder; change as needed)
├── requirements.txt          ← pip install -r requirements.txt
├── environment.yml           ← conda env create -f environment.yml
├── run_all.py                ← master pipeline runner
├── data/                     ← inputs (sequences, ESM-2 / MINT embeddings)
├── data_for_figure/          ← manuscript figure source-data TSVs
├── src/                      ← all source code
│   ├── shared/               ← data loading, model, metrics, homology splits
│   ├── STING_PUNet/          ← config + pu_mining + 3 modules:
│   │                            cv_training, inference_training, inference
│   │                            (+ architecture_search.py, auxiliary)
│   ├── ablation_A/           ← MINT-embedding ablation
│   ├── ablation_B/           ← naive-negatives ablation
│   └── figures/              ← figure generation + results-doc generator
├── test/                     ← reproduce_predictions.py (inference reproduction check)
└── output/                   ← all results, models (see output/README.md)
    ├── pu_mining/            ← partition, reliable negatives, sensitivity scans
    ├── cross_validation/     ← K=50 CV metrics, fold caches, network_search/
    ├── ablation/             ← ablation A & B results
    └── inference/            ← B=80 ensemble weights + full-universe predictions/
```

> **Note on `output/` naming.** `output/pu_mining/partition.tsv` is the
> unlabeled-pool train/reserve split used by every stage, and
> `output/cross_validation/fold_data_cache_*.pt` holds the homology-aware fold
> caches shared by CV, architecture search, and the ablations — so these
> directories are read across stages, not only written by the stage they are
> named for. See [`output/README.md`](output/README.md) for a full description
> of every artifact.

---

## Installation

```bash
# Option A — conda (recommended; handles the CUDA toolkit + MMseqs2)
conda env create -f environment.yml
conda activate sting-punet

# Option B — pip into an existing Python 3.7+ env
pip install -r requirements.txt
# MMseqs2 is a separate binary (only needed to rebuild caches from scratch):
#   conda install -c bioconda mmseqs2     # or see https://github.com/soedinglab/MMseqs2
```

The archived results were produced with Python 3.7.12, PyTorch 1.12.1 (CUDA
10.2). A CUDA GPU is used automatically if available; everything also runs on
CPU (slower). All commands below are run from the repository root.

---

## Data preparation

All inputs live in `data/`. They ship with the repository **except** the MINT
embedding file, which is a symlink to the upstream feature repo (needed only
for Ablation A / rebuilding the MINT fold cache):

| File | Role | Shipped? |
|------|------|----------|
| `data/sting_positive_sequences.tsv` | 59 curated STING positives (`partner_uniprot`, gene, sequence, …) | ✅ |
| `data/sting_candidate_sequences.tsv` | 8,793 candidate partners + sequences (the scoring universe) | ✅ |
| `data/esm2_pair_embeddings.pt` | ESM-2 640-d STING–partner pair embeddings (Main Method feature) — `dict{partner_uniprot: tensor(640)}` | ✅ |
| `data/all_embeddings.pt` | MINT 2,560-d cross-chain embeddings (Ablation A only) | ⛓ symlink |
| `output/pu_mining/partition.tsv` | unlabeled-pool mining/reserve split (seed 42), consumed by every stage | ✅ |

To run on your **own** candidate set, replace the two `*_sequences.tsv` files
(keep the column names) and regenerate `esm2_pair_embeddings.pt` with the same
ESM-2-8M concatenation scheme (320-d STING ⊕ 320-d partner → 640-d), then
rebuild the fold caches (see *Model preparation*). The MINT file is only
required if you also want the Ablation A results.

---

## Model preparation

The repository ships every trained artifact, so you can run inference and read
all metrics without retraining:

| Artifact | Contents | Needed for |
|----------|----------|-----------|
| `output/inference/ensemble/member_000.pt … member_079.pt` | **B = 80 deployment models** (the cited ensemble) | inference |
| `output/cross_validation/fold_data_cache_esm2.pt` / `_mint.pt` | per-fold PU-mined train/holdout tensors | CV training |
| `output/cross_validation/k50_*` | K=50 CV OOF scores + per-fold metrics | inference score-alignment, figures |
| `output/pu_mining/reliable_negatives.tsv` | the 1,154 PU-mined reliable negatives | deployment training |

Rebuild these from scratch only if you changed the data (expensive: PU mining +
per-fold homology split + MMseqs2 + model training). Stages run in dependency
order:

```bash
# reliable-negative mining (output/pu_mining/) — also run automatically by inference training:
python -c "from src.STING_PUNet.inference_training import mine_reliable_negatives as m; m()"
# homology-aware fold + per-fold RN split (output/cross_validation/fold_data_cache_*.pt):
python -c "from src.STING_PUNet.cv_training import build_fold_caches as b; b(force=True)"
```

`build_fold_caches` needs MMseqs2 on PATH and both embedding files; with
`force=True` it **overwrites** the shipped fold caches (a default run reuses
them). Random seeds are fixed (`seed = 42`, deterministic per-fold rule), so
re-runs reproduce the archived numbers.

---

## Running the pipeline

### 1. Cross-validation model training (K=50 seed-ensemble, Methods 5)

Trains the homology-controlled 5-fold K=50 seed ensemble for the Main Method
(ESM-2) **and** Ablation A (MINT) off the shipped fold caches, and writes the
OOF scores + per-fold AUPRC/AUROC:

```bash
python -m src.STING_PUNet.cv_training
# -> output/cross_validation/k50_ensemble_oof_records.tsv
#    output/cross_validation/k50_ensemble_results.tsv, k50_summary.json
#    output/ablation/ablation_A/ablation_A_k50_*
```

This module first ensures the fold caches exist (reusing the shipped ones, or
rebuilding via MMseqs2 if absent), then trains the K=50 ensemble.

### 2. Inference-model training (B-member deployment ensemble, Methods 4.3)

Trains the bootstrap deployment ensemble on the 59 curated positives vs. the
1,154 PU-mined reliable negatives (hard labels), then immediately scores the
full universe. To force a **fresh** training run, clear the shipped ensemble
first:

```bash
rm -rf output/inference/ensemble
python -m src.STING_PUNet.inference_training
# mines reliable negatives if missing, then trains
# B = CONFIG["n_ensemble"] (=50 by default) members -> output/inference/ensemble/
```

The size is set by `n_ensemble` in [`src/STING_PUNet/config.py`](src/STING_PUNet/config.py)
(the cited deliverable used B = 80; set it to 80 to match exactly). This module
only trains the ensemble — run step 3 to score the universe.

### 3. Inference-model run (score the universe with the trained models)

Exactly reproduce the cited full-universe ranking using the shipped 80-member
ensemble — **no training**:

```bash
python test/reproduce_predictions.py
# -> test/repro_output/final_predictions.tsv  (+ a reproduction_report.tsv vs the archived file)
```

This averages the logits of all 80 archived members and verifies the result
against `output/inference/predictions/final_predictions.tsv` (scores match to
~1e-14, ranking identical). The production entry point does the same thing and
writes into `output/inference/predictions/`:

```bash
python -m src.STING_PUNet.inference   # scores with every member in output/inference/ensemble/
```

It uses **all** members on disk (so the shipped 80-member ensemble reproduces
the cited ranking), and trains an ensemble first only if none is present. The
K=50 CV stage (step 1) must have run — its OOF records anchor the diagnostics.

### One-shot driver and figures

```bash
python run_all.py                  # steps 1–2 + figures (reuses caches/ensemble)
python run_all.py --with-ablations # also run Ablation A and Ablation B
python src/figures/generate_figures.py          # all figures -> output/figures/
python src/figures/generate_figures.py --fig Fig1D   # one figure
```

> `run_all.py` reuses the archived B=80 ensemble if present, so the default run
> does **not** overwrite the cited weights; it only re-derives the K=50 CV
> stage, inference, predictions, and figures.

---

## Key results (archived)

| Metric | Value |
|--------|-------|
| CV AUPRC (K=50 ensemble, per-fold mean) | **0.884 ± 0.057** |
| CV AUPRC (overall OOF) | 0.866 |
| CV AUROC (K=50 ensemble) | 0.954 |
| precision@10 / @20 / @50 / @100 | 1.00 / 1.00 / 0.94 / 0.51 |
| Reliable negatives N_RN | 1,154 |
| Deployment ensemble | B = 80 used for inference; stability knee diagnostic |
| Deployment training set (Methods 4.3) | 59 curated positives vs. 1,154 PU-mined RN, hard labels; no external prior list used as training signal |

Full numbers: `output/cross_validation/k50_summary.json`,
`output/inference/predictions/prediction_summary.tsv`,
`output/inference/predictions/precision_topk.tsv`
(plus `output/inference/results_summary.txt`, written on a deployment re-run).

**Positive-set rank note.** The 59 curated positives' ranks in the delivered
full-universe list are reported as a purely descriptive, post-hoc observation
(`output/inference/predictions/positive_samples_predictions.tsv`, written on a
deployment re-run), not
as evidence of model discrimination; the framework's actual generalization
evidence is the K=50 OOF AUPRC/AUROC/precision@k above.

### No working threshold (Section 5.3, 5.4)

This pipeline fits no working threshold and binarizes no candidate. The
deliverable is the full ranked list
(`output/inference/predictions/final_predictions.tsv`, no binary
column); list trustworthiness is quantified by precision@k and top-k
enrichment above. Among the translocation-axis
proteins, by relative rank in the 8,793-candidate universe: ACBD3 (5), USO1
(7), COPA (54), COG1 (167), STX5 (162), SEC31A (99), SEC16B (177), COG3 (580)
and CHMP2B (5,460) — COPB2 is not in the candidate universe. **Use relative
ranking / percentile, not any absolute score cut**, to interpret these.
See `Fig1D_precision_at_k` and `Fig1E_ppi_landscape`.

---

## Citation

If you use this code, please cite the accompanying manuscript (in preparation):

> *Proteome-wide prediction reveals the structural and spatial landscape of the
> STING interactome.* STING-PUNet, 2026.

Upstream tools: ESM-2 (Lin et al., 2023), MINT (Ullanat et al., 2026),
MMseqs2, the spy-method PU mining approach (Liu et al., 2002), and Kneedle
(Satopää et al., 2011).
