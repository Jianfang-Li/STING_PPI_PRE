"""Evaluation metrics for STING-PUNet."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve


def compute_auprc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return average_precision_score(labels, scores)


def compute_auroc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return roc_auc_score(labels, scores)


def compute_precision_at_k(labels, scores, k):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    top_k_idx = np.argsort(scores)[::-1][:k]
    return float(labels[top_k_idx].mean())


def compute_enrichment_at_k(labels, scores, k, prevalence=None):
    p_at_k = compute_precision_at_k(labels, scores, k)
    if prevalence is None:
        prevalence = labels.mean()
    if prevalence == 0:
        return float("nan")
    return p_at_k / prevalence


def compute_best_threshold(labels, scores):
    """Find threshold maximizing F1."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(labels, scores)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    best_idx = np.argmax(f1[:-1])
    return float(thr[best_idx])


def compute_all_metrics(labels, scores, ks=(10, 20, 50, 100)):
    """Return dict with AUPRC, AUROC, P@k, enrichment@k."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    prevalence = float(labels.mean())
    result = {
        "auprc": compute_auprc(labels, scores),
        "auroc": compute_auroc(labels, scores),
        "prevalence": prevalence,
        "best_threshold": compute_best_threshold(labels, scores),
    }
    for k in ks:
        result[f"precision_at_{k}"] = compute_precision_at_k(labels, scores, k)
        result[f"enrichment_at_{k}"] = compute_enrichment_at_k(labels, scores, k, prevalence)
    return result
