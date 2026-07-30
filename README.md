# Rare-Event Detection

Deep-learning pipeline for detecting **extremely rare positive events** in highly
imbalanced tabular data — the "needle in a haystack of billions" regime I worked in
at CERN, reframed for industry use cases such as fraud, anomaly, and failure detection.

The default dataset is **synthetic and fully offline** (a ~0.1% positive rate), so the
project runs end-to-end with a single command and no downloads.

## Highlights
- **Imbalance-aware training** — focal loss and positive-class-weighted BCE.
- **Right metrics** — PR-AUC (average precision), ROC-AUC, and precision@k, not accuracy.
- **Reproducible** — fixed seeds, train/val/test split, scaler fit on train only.
- **Hyperparameter optimization** — Optuna search that maximises validation PR-AUC.
- **Artifacts** — saved model, `metrics.json`, and a precision–recall curve.

## Quickstart
```bash
pip install -r requirements.txt

# Train on synthetic imbalanced data (writes ./artifacts)
python run.py train --epochs 30 --loss focal

# Hyperparameter search
python run.py tune --trials 30
```

## Project layout
```
rareevent/
  data.py      # synthetic imbalanced dataset + CSV loader, split & scale
  model.py     # configurable MLP classifier (PyTorch)
  losses.py    # focal loss, weighted BCE
  metrics.py   # PR-AUC, ROC-AUC, precision@k, best-F1 threshold
  train.py     # training loop with early stopping on val PR-AUC
  tune.py      # Optuna hyperparameter optimization
run.py         # CLI entrypoint (train | tune)
```

## Why these choices
On extreme imbalance, accuracy is meaningless (a model predicting "never" scores 99.9%).
This project optimises and reports **precision–recall** behaviour, uses losses that focus
learning on the rare class, and selects the operating threshold from the PR curve — the
same discipline required when a positive event is genuinely one in tens of billions.

## License
MIT © 2026 Prasham Jain
