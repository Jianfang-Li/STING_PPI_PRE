"""PPIClassifier model architecture for STING-PUNet."""
import torch
import torch.nn as nn
import numpy as np


class PPIClassifier(nn.Module):
    """
    MLP for PPI scoring.

    By default this preserves the original architecture:
    LayerNorm → (Linear→BN→GELU→Dropout) x2 → Linear→GELU→Dropout → Linear.

    Set use_batchnorm=False for small-positive, resampled training where
    BatchNorm running statistics can be biased by repeated positives and RNs:
    LayerNorm → (Linear→GELU→Dropout) xN → Linear.
    """

    def __init__(self, input_size=2560, hidden_sizes=(1024, 512, 128),
                 dropout=0.3, use_batchnorm=True):
        super().__init__()
        if not hidden_sizes:
            raise ValueError("hidden_sizes must contain at least one hidden layer")

        layers = [nn.LayerNorm(input_size)]
        in_features = input_size
        last_hidden_idx = len(hidden_sizes) - 1
        for idx, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(in_features, hidden_size))
            # Preserve the original design: BN on the first two hidden layers,
            # but not on the final hidden layer before the logit head.
            if use_batchnorm and idx < min(2, last_hidden_idx):
                layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.GELU())
            layer_dropout = dropout * 2 / 3 if idx == last_hidden_idx else dropout
            layers.append(nn.Dropout(layer_dropout))
            in_features = hidden_size
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def predict_proba(self, x):
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))


def make_weighted_sampler(labels, pos_neg_ratio=5):
    """
    WeightedRandomSampler so each batch has pos:neg ≈ 1:pos_neg_ratio.
    labels: 0/1 tensor or list
    """
    from torch.utils.data import WeightedRandomSampler
    labels = torch.as_tensor(labels)
    n_pos = (labels == 1).sum().item()
    n_neg = (labels == 0).sum().item()
    if n_pos == 0 or n_neg == 0:
        return None
    # weight inversely proportional to class frequency, scaled to achieve ratio
    w_pos = 1.0
    w_neg = (pos_neg_ratio * n_pos) / n_neg if n_neg > 0 else 1.0
    weights = torch.where(labels == 1, torch.tensor(w_pos), torch.tensor(w_neg))
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def train_model(model, X_train, y_train, X_val=None, y_val=None,
                epochs=80, batch_size=32, lr=1e-3, weight_decay=1e-4,
                pos_weight=5.0, max_norm=5.0, seed=42,
                eval_every=5, verbose=False,
                early_stopping=False, patience=20):
    """
    Train PPIClassifier (Methods 4.2): WeightedRandomSampler for batch-level
    pos:neg=1:5 rebalancing + BCEWithLogitsLoss(pos_weight) for the cost-
    sensitive term, AdamW + cosine annealing, global-norm gradient clipping.
    y_train is the hard 0/1 label (positives vs reliable negatives).
    Returns: list of training log dicts.
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_train = y_train.float()
    dataset = TensorDataset(X_train, y_train)
    sampler = make_weighted_sampler(y_train, pos_neg_ratio=5)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True)

    pos_weight_t = torch.tensor(pos_weight, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=80, eta_min=1e-5
    )

    best_val_auprc = -1.0
    best_state = None
    no_improve_count = 0

    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, yb, pos_weight=pos_weight_t
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        scheduler.step()

        row = {"epoch": epoch, "train_loss": total_loss / max(n_batches, 1)}

        if X_val is not None and epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():
                val_logits = model(X_val.to(device)).cpu().numpy()
                val_scores = 1 / (1 + np.exp(-val_logits))
            y_val_np = y_val.numpy()
            if len(np.unique(y_val_np)) > 1:
                row["val_auprc"] = average_precision_score(y_val_np, val_scores)
                row["val_auroc"] = roc_auc_score(y_val_np, val_scores)
            if verbose:
                print(f"  Epoch {epoch:3d}: loss={row['train_loss']:.4f}"
                      + (f" auprc={row.get('val_auprc',0):.4f}" if "val_auprc" in row else ""))

            if early_stopping and "val_auprc" in row:
                if row["val_auprc"] > best_val_auprc:
                    best_val_auprc = row["val_auprc"]
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    no_improve_count = 0
                else:
                    no_improve_count += eval_every
                    if patience > 0 and no_improve_count >= patience:
                        if verbose:
                            print(f"  Early stop epoch {epoch} (best={best_val_auprc:.4f})")
                        break

        log.append(row)

    if early_stopping and best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    return log


@torch.no_grad()
def predict(model, X, batch_size=256, device=None):
    """Return raw logits and probabilities for input X.

    Logits are cast to float64 before the sigmoid: with float32 arithmetic
    1 + exp(-x) rounds to exactly 1.0 once exp(-x) drops below the float32
    machine epsilon (~1.2e-7, i.e. x gtrsim 16), which silently saturates the
    probability to 1.0 for any sample with a sufficiently confident logit even
    though the logits themselves remain distinct. float64 pushes that
    saturation point out to x gtrsim 37, preserving rank discrimination among
    high-confidence samples.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    all_logits = []
    for i in range(0, len(X), batch_size):
        xb = X[i:i + batch_size].to(device)
        all_logits.append(model(xb).cpu())
    logits = torch.cat(all_logits, dim=0).numpy().astype(np.float64)
    probs = 1.0 / (1.0 + np.exp(-logits))
    return logits, probs
