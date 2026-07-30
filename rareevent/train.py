"""Training loop for the rare-event detector."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import Dataset, make_synthetic
from .losses import FocalLoss, weighted_bce
from .metrics import compute_metrics


def _loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def _predict_scores(model, X: np.ndarray, device: str, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def train(
    data: Dataset | None = None,
    hidden_dims=(256, 128, 64),
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    batch_size: int = 2048,
    epochs: int = 30,
    patience: int = 5,
    loss: str = "focal",
    focal_gamma: float = 2.0,
    seed: int = 42,
    out_dir: str = "artifacts",
    verbose: bool = True,
) -> dict:
    """Train the MLP, early-stopping on validation PR-AUC, and save artifacts."""
    from .model import MLP

    torch.manual_seed(seed)
    np.random.seed(seed)
    if data is None:
        data = make_synthetic(seed=seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MLP(data.n_features, hidden_dims, dropout).to(device)
    criterion = (
        FocalLoss(gamma=focal_gamma)
        if loss == "focal"
        else weighted_bce(data.pos_weight).to(device)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_loader = _loader(data.X_train, data.y_train, batch_size, True)

    best_pr = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            criterion(model(xb), yb).backward()
            opt.step()

        val_scores = _predict_scores(model, data.X_val, device)
        val_metrics = compute_metrics(data.y_val, val_scores)
        if verbose:
            print(
                f"epoch {epoch:02d}  val PR-AUC={val_metrics['pr_auc']:.4f}  "
                f"ROC-AUC={val_metrics['roc_auc']:.4f}"
            )

        if val_metrics["pr_auc"] > best_pr:
            best_pr = val_metrics["pr_auc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print(f"early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_scores = _predict_scores(model, data.X_test, device)
    test_metrics = compute_metrics(data.y_test, test_scores)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "metrics.json").write_text(
        json.dumps({"val_pr_auc": best_pr, "test": test_metrics}, indent=2)
    )
    _save_pr_curve(data.y_test, test_scores, out / "pr_curve.png")
    if verbose:
        print("test metrics:", json.dumps(test_metrics, indent=2))
    return test_metrics


def _save_pr_curve(y_true: np.ndarray, scores: np.ndarray, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import average_precision_score, precision_recall_curve

        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        plt.figure(figsize=(5, 4))
        plt.plot(recall, precision, label=f"AP = {ap:.3f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"skipped PR curve plot: {exc}")
