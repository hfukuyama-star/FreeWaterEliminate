#!/usr/bin/env python3
"""Train the four parameter-estimating DNNs on simulated MP-ASL_DANTE data.

Reproduces Section 2.3 of Ishida et al., MRM 2026 (architectures, ELU, MSE,
Adam, He initialization).  The paper used 15,300,000 training and 102,000
validation samples; the defaults here are smaller so training finishes in a
reasonable time on a workstation — pass --paper-sizes for the full setup.

Usage:
    python scripts/train_dnns.py --out models/ [--n-train 1000000] [--epochs 30]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mp_asl_dante.simulation import PAPER_N_TRAIN, PAPER_N_VALID
from mp_asl_dante.training import TrainingConfig, save_models, train_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory for dnn_<param>.pt files")
    parser.add_argument("--n-train", type=int, default=1_000_000)
    parser.add_argument("--n-valid", type=int, default=50_000)
    parser.add_argument("--paper-sizes", action="store_true",
                        help=f"use the paper's dataset sizes "
                             f"({PAPER_N_TRAIN:,} train / {PAPER_N_VALID:,} valid)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--parameters", nargs="+",
                        default=["cbf", "cbva", "att", "ttt"],
                        choices=["cbf", "cbva", "att", "ttt"])
    args = parser.parse_args()

    n_train = PAPER_N_TRAIN if args.paper_sizes else args.n_train
    n_valid = PAPER_N_VALID if args.paper_sizes else args.n_valid
    config = TrainingConfig(epochs=args.epochs, batch_size=args.batch_size,
                            learning_rate=args.lr, seed=args.seed)

    models = train_all(n_train=n_train, n_valid=n_valid,
                       parameters=args.parameters, config=config)
    save_models(models, args.out)
    print(f"Saved trained models to {args.out}/")


if __name__ == "__main__":
    main()
