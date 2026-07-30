"""Hyperparameter optimization with Optuna (maximises validation PR-AUC)."""
from __future__ import annotations

import torch

from .data import make_synthetic
from .metrics import compute_metrics


def optimize(n_trials: int = 30, seed: int = 42, epochs: int = 15):
    """Run an Optuna study over architecture and training hyperparameters."""
    import optuna
    from torch.utils.data import DataLoader, TensorDataset

    from .losses import FocalLoss
    from .model import MLP

    data = make_synthetic(seed=seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def objective(trial: "optuna.Trial") -> float:
        torch.manual_seed(seed)
        n_layers = trial.suggest_int("n_layers", 2, 4)
        hidden_dims = [
            trial.suggest_categorical(f"units_l{i}", [64, 128, 256, 512])
            for i in range(n_layers)
        ]
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        gamma = trial.suggest_float("focal_gamma", 0.5, 4.0)

        model = MLP(data.n_features, hidden_dims, dropout).to(device)
        criterion = FocalLoss(gamma=gamma)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

        ds = TensorDataset(torch.from_numpy(data.X_train), torch.from_numpy(data.y_train))
        loader = DataLoader(ds, batch_size=2048, shuffle=True)
        for _ in range(epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                criterion(model(xb), yb).backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            scores = (
                torch.sigmoid(model(torch.from_numpy(data.X_val).to(device)))
                .cpu()
                .numpy()
            )
        return compute_metrics(data.y_val, scores)["pr_auc"]

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    print("best PR-AUC:", study.best_value)
    print("best params:", study.best_params)
    return study
