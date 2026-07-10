"""Homology-controlled splits for STING-PUNet.

Implementations:
  make_cv_splits             — legacy k-mer Jaccard (kept for reference)
  make_cv_splits_mmseqs      — MMseqs2 sequence identity ≤30%, n_folds-way
                                (canonical outer-CV fold split, for positives)
  make_holdout_split_mmseqs  — MMseqs2 sequence identity ≤30%, 2-way
                                train/holdout split (for the per-fold reliable-
                                negative evaluation holdout, Methods 5.1)
"""
import os
import subprocess
import shutil
import tempfile
import numpy as np
from collections import defaultdict


def kmer_set(seq, k=3):
    seq = seq.upper()
    return set(seq[i:i+k] for i in range(len(seq) - k + 1))


def kmer_jaccard(seq1, seq2, k=3):
    s1, s2 = kmer_set(seq1, k), kmer_set(seq2, k)
    if not s1 and not s2:
        return 1.0
    union = len(s1 | s2)
    return len(s1 & s2) / union if union > 0 else 0.0


def greedy_cluster(seqs_dict, threshold=0.30, k=3):
    """
    Greedy single-linkage clustering by k-mer Jaccard similarity.
    seqs_dict: {uid: sequence}
    threshold: similarity >= threshold → same cluster
    Returns: {uid: cluster_id}
    """
    uids = list(seqs_dict.keys())
    cluster_ids = {}
    next_cid = 0
    representatives = {}  # cid → representative seq

    for uid in uids:
        seq = seqs_dict[uid]
        assigned = None
        best_sim = -1
        for cid, rep_seq in representatives.items():
            sim = kmer_jaccard(seq, rep_seq, k)
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                assigned = cid
        if assigned is None:
            assigned = next_cid
            representatives[assigned] = seq
            next_cid += 1
        cluster_ids[uid] = assigned

    return cluster_ids


def make_cv_splits(positives_df, n_folds=5, seed=42, similarity_threshold=0.30, k=3):
    """
    Create n_folds CV splits with homology control.
    Proteins in the same homology cluster always go to the same fold.

    Returns: list of n_folds dicts with keys 'train', 'val' (lists of partner_uniprot).
    """
    uids = list(positives_df["partner_uniprot"])
    seqs = dict(zip(positives_df["partner_uniprot"], positives_df["sequence"]))

    cluster_ids = greedy_cluster(seqs, threshold=similarity_threshold, k=k)

    # Group UIDs by cluster
    clusters = defaultdict(list)
    for uid in uids:
        clusters[cluster_ids[uid]].append(uid)
    cluster_list = list(clusters.values())

    # Sort for reproducibility, then shuffle
    cluster_list.sort(key=lambda c: c[0])
    rng = np.random.default_rng(seed)
    rng.shuffle(cluster_list)

    # Assign clusters to folds (round-robin by size to balance)
    fold_clusters = [[] for _ in range(n_folds)]
    fold_sizes = [0] * n_folds
    for cluster in sorted(cluster_list, key=len, reverse=True):
        min_fold = int(np.argmin(fold_sizes))
        fold_clusters[min_fold].append(cluster)
        fold_sizes[min_fold] += len(cluster)

    # Build splits
    splits = []
    all_uids = set(uids)
    for fold in range(n_folds):
        val_uids = [u for cluster in fold_clusters[fold] for u in cluster]
        train_uids = [u for u in uids if u not in set(val_uids)]
        splits.append({"train": train_uids, "val": val_uids, "fold": fold})

    return splits


# ---------------------------------------------------------------------------

def _mmseqs_cluster(uids, seqs, min_seq_id=0.30, coverage=0.8,
                     mmseqs_bin="mmseqs", work_dir=None):
    """
    Run MMseqs2 easy-cluster at <=min_seq_id sequence identity over the given
    UIDs and return {uid: cluster_id} (unmatched/seq-less UIDs become
    singleton clusters). Shared by make_cv_splits_mmseqs (n-way fold split)
    and make_holdout_split_mmseqs (2-way train/holdout split).
    """
    use_temp = work_dir is None
    tmp_root = tempfile.mkdtemp() if use_temp else work_dir
    if not use_temp:
        os.makedirs(tmp_root, exist_ok=True)

    uid_to_cluster = {}
    try:
        fasta_path = os.path.join(tmp_root, "seqs.fasta")
        cluster_prefix = os.path.join(tmp_root, "cluster")
        mmseqs_tmp = os.path.join(tmp_root, "mmseqs_tmp")

        with open(fasta_path, "w") as f:
            for uid in uids:
                seq = seqs.get(uid, "")
                if seq:
                    f.write(f">{uid}\n{seq}\n")

        cmd = [
            mmseqs_bin, "easy-cluster",
            fasta_path, cluster_prefix, mmseqs_tmp,
            "--min-seq-id", str(min_seq_id),
            "-c", str(coverage),
            "--cov-mode", "0",
            "--cluster-mode", "0",
            "-v", "0",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"MMseqs2 clustering failed:\n{result.stderr}")

        # ---- Parse cluster TSV: representative <TAB> member ----
        rep_to_cid = {}
        next_cid = 0
        cluster_tsv = cluster_prefix + "_cluster.tsv"
        with open(cluster_tsv) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                rep, member = parts[0], parts[1]
                if rep not in rep_to_cid:
                    rep_to_cid[rep] = next_cid
                    next_cid += 1
                uid_to_cluster[member] = rep_to_cid[rep]
    finally:
        if use_temp:
            shutil.rmtree(tmp_root, ignore_errors=True)

    next_cid = (max(uid_to_cluster.values()) + 1) if uid_to_cluster else 0
    for uid in uids:
        if uid not in uid_to_cluster:
            uid_to_cluster[uid] = next_cid
            next_cid += 1
    return uid_to_cluster


def make_cv_splits_mmseqs(positives_df, n_folds=5, seed=42,
                           min_seq_id=0.30, coverage=0.8,
                           mmseqs_bin="mmseqs", work_dir=None):
    """
    Create n_folds CV splits using MMseqs2 easy-cluster at ≤30% sequence identity.
    Proteins in the same homology cluster are always placed in the same fold.

    positives_df must have columns: partner_uniprot, sequence
    work_dir: path for MMseqs2 temp files; uses system temp if None.
    """
    uids = list(positives_df["partner_uniprot"])
    seqs = dict(zip(positives_df["partner_uniprot"], positives_df["sequence"]))

    uid_to_cluster = _mmseqs_cluster(uids, seqs, min_seq_id=min_seq_id,
                                     coverage=coverage, mmseqs_bin=mmseqs_bin,
                                     work_dir=work_dir)

    # ---- Group UIDs by cluster ----
    clusters = defaultdict(list)
    for uid in uids:
        clusters[uid_to_cluster[uid]].append(uid)
    cluster_list = list(clusters.values())

    cluster_list.sort(key=lambda c: c[0])
    rng = np.random.default_rng(seed)
    rng.shuffle(cluster_list)

    # ---- Assign clusters to folds (balance by size) ----
    fold_clusters = [[] for _ in range(n_folds)]
    fold_sizes = [0] * n_folds
    for cluster in sorted(cluster_list, key=len, reverse=True):
        min_fold = int(np.argmin(fold_sizes))
        fold_clusters[min_fold].append(cluster)
        fold_sizes[min_fold] += len(cluster)

    # ---- Build splits ----
    splits = []
    for fold in range(n_folds):
        val_uids = [u for cluster in fold_clusters[fold] for u in cluster]
        train_uids = [u for u in uids if u not in set(val_uids)]
        splits.append({"train": train_uids, "val": val_uids, "fold": fold})

    return splits


def make_holdout_split_mmseqs(uid_seq_map, val_fraction=0.2, max_val=500,
                               seed=42, min_seq_id=0.30, coverage=0.8,
                               mmseqs_bin="mmseqs", work_dir=None):
    """
    Homology-aware 2-way train/holdout split (Methods 5.1): used to carve the
    per-fold evaluation subset out of that fold's PU-mined reliable negatives,
    the same way make_cv_splits_mmseqs separates outer-CV folds for positives
    -- proteins in the same MMseqs2 cluster (<=min_seq_id identity) are never
    split across train and holdout, so the held-out evaluation negatives are
    not near-homologs of the training negatives.

    uid_seq_map: {uid: sequence} for the UID set to split (e.g. one fold's
    mined RN set).
    Returns: (train_uids, val_uids).
    """
    uids = list(uid_seq_map.keys())
    if not uids:
        return [], []
    target_val = min(int(round(len(uids) * val_fraction)), max_val)

    uid_to_cluster = _mmseqs_cluster(uids, uid_seq_map, min_seq_id=min_seq_id,
                                     coverage=coverage, mmseqs_bin=mmseqs_bin,
                                     work_dir=work_dir)
    clusters = defaultdict(list)
    for uid in uids:
        clusters[uid_to_cluster[uid]].append(uid)
    cluster_list = list(clusters.values())
    cluster_list.sort(key=lambda c: c[0])
    rng = np.random.default_rng(seed)
    rng.shuffle(cluster_list)

    val_uids, train_uids = [], []
    val_count = 0
    for cluster in cluster_list:
        if val_count + len(cluster) <= target_val:
            val_uids.extend(cluster)
            val_count += len(cluster)
        else:
            train_uids.extend(cluster)

    return train_uids, val_uids
