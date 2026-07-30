"""CLI entrypoint for the rare-event detector."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Rare-event detection demo")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a model on synthetic imbalanced data")
    p_train.add_argument("--epochs", type=int, default=30)
    p_train.add_argument("--loss", choices=["focal", "bce"], default="focal")
    p_train.add_argument("--out-dir", default="artifacts")
    p_train.add_argument("--seed", type=int, default=42)

    p_tune = sub.add_parser("tune", help="hyperparameter search with Optuna")
    p_tune.add_argument("--trials", type=int, default=30)
    p_tune.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "train":
        from rareevent.train import train

        train(epochs=args.epochs, loss=args.loss, out_dir=args.out_dir, seed=args.seed)
    elif args.command == "tune":
        from rareevent.tune import optimize

        optimize(n_trials=args.trials, seed=args.seed)


if __name__ == "__main__":
    main()
