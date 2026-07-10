"""Data loading utilities for STING-PUNet."""
import os
import pandas as pd
import torch
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def load_positives(root=ROOT):
    return pd.read_csv(os.path.join(root, "data", "sting_positive_sequences.tsv"), sep="\t")


def load_candidates(root=ROOT):
    return pd.read_csv(os.path.join(root, "data", "sting_candidate_sequences.tsv"), sep="\t")


def load_mint_embeddings(root=ROOT):
    """Load MINT 2560-dim pair embeddings for all proteins."""
    path = os.path.join(root, "data", "all_embeddings.pt")
    return torch.load(path, map_location="cpu")


def load_esm2_all_pair_embeddings(root=ROOT):
    """Load precomputed ESM-2 640-dim pair embeddings (STING-chain concat
    partner-chain) for all candidate + positive partners. This is the Main
    Method input feature (Section 2)."""
    path = os.path.join(root, "data", "esm2_pair_embeddings.pt")
    return torch.load(path, map_location="cpu")


def build_esm2_pair_embeddings(esm2_emb):
    """
    Concatenate STING + partner ESM-2 embeddings → 640-dim pair embeddings.
    Returns dict {partner_uid: tensor(640)}.
    """
    sting_emb = esm2_emb["STING"]
    pairs = {}
    for uid, emb in esm2_emb.items():
        if uid == "STING":
            continue
        pairs[uid] = torch.cat([sting_emb, emb], dim=0)
    return pairs


def build_dataset(pos_uids, rn_uids, embeddings):
    """
    Build (X, y, uids) tensors from positive and reliable-negative uid lists.

    pos_uids -> label 1.0, rn_uids -> label 0.0; uids not present in
    ``embeddings`` are skipped. Returns ``(X[N, D] float, y[N] float, uids)``;
    an empty selection yields ``(zeros(0, 1), zeros(0), [])``.

    This is the single tensor builder shared by CV data prep, the deployment
    ensemble, and the ablations.
    """
    rows_uid, rows_x, rows_y = [], [], []

    for uid in pos_uids:
        if uid in embeddings:
            rows_uid.append(uid)
            rows_x.append(embeddings[uid])
            rows_y.append(1.0)

    for uid in rn_uids:
        if uid in embeddings:
            rows_uid.append(uid)
            rows_x.append(embeddings[uid])
            rows_y.append(0.0)

    if not rows_x:
        return torch.zeros(0, 1), torch.zeros(0), []

    X = torch.stack(rows_x, dim=0).float()
    y = torch.tensor(rows_y, dtype=torch.float32)
    return X, y, rows_uid


def get_embeddings_subset(uids, embeddings):
    """Extract embedding tensor for a list of UIDs (keep only those present)."""
    present = [u for u in uids if u in embeddings]
    if not present:
        return torch.zeros(0, 1), []
    X = torch.stack([embeddings[u] for u in present], dim=0).float()
    return X, present


def get_unlabeled_pool(candidates_df, positives_df):
    """Return candidate UIDs that are NOT in the positive set."""
    pos_uids = set(positives_df["partner_uniprot"])
    cand_uids = list(candidates_df["partner_uniprot"])
    return [u for u in cand_uids if u not in pos_uids]


def partition_unlabeled(unlabeled_uids, reserve_fraction=0.30, seed=42):
    """
    Split unlabeled pool into mining_pool and reserve_set.
    mining_pool is used for PU mining; reserve_set for held-out evaluation.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(unlabeled_uids))
    n_reserve = int(len(unlabeled_uids) * reserve_fraction)
    reserve_idx = idx[:n_reserve]
    mining_idx = idx[n_reserve:]
    arr = np.array(unlabeled_uids)
    return list(arr[mining_idx]), list(arr[reserve_idx])
