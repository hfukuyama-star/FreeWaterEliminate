#!/usr/bin/env python3
"""Digital-phantom demonstration of MP-ASL_DANTE parameter estimation.

Builds a small 2D phantom with four tissue classes (normal GM, normal WM,
"moyamoya-like" delayed/dilated tissue, low-flow tissue), simulates the
nine MP-ASL_DANTE signals with Rician noise, estimates CBF/CBVa/ATT/TTT/dTT
by least-squares fitting (and by DNN if trained models are given), and
reports the region means against the ground truth.

Usage:
    python scripts/demo_simulation.py [--models MODEL_DIR] [--noise-sd 0.001]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mp_asl_dante.estimation import estimate_maps
from mp_asl_dante.model import simulate_signals, ttt_from_cbva
from mp_asl_dante.simulation import add_rician_noise

# (name, CBF [mL/100 g/min], ATT [s], CBVa [mL/100 g])
REGIONS = [
    ("normal GM", 60.0, 0.7, 1.0),
    ("normal WM", 25.0, 1.2, 0.5),
    ("delayed (moyamoya-like)", 45.0, 2.0, 2.5),
    ("low flow", 28.0, 2.4, 1.5),
]


def build_phantom(size: int = 32):
    cbf = np.zeros((size, size))
    att = np.zeros((size, size))
    cbva = np.zeros((size, size))
    labels = np.full((size, size), -1)
    h = size // 2
    quads = [(slice(0, h), slice(0, h)), (slice(0, h), slice(h, None)),
             (slice(h, None), slice(0, h)), (slice(h, None), slice(h, None))]
    for k, ((_, c, a, v), q) in enumerate(zip(REGIONS, quads)):
        cbf[q], att[q], cbva[q], labels[q] = c, a, v, k
    return cbf, att, cbva, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=None,
                        help="directory of trained DNNs (dnn_<param>.pt); "
                             "adds a DNN estimation pass")
    parser.add_argument("--noise-sd", type=float, default=0.001,
                        help="Gaussian noise SD in units of M0 (default 0.1%%M0)")
    parser.add_argument("--size", type=int, default=32, help="phantom size")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cbf, att, cbva, labels = build_phantom(args.size)
    ttt = ttt_from_cbva(cbf, att, cbva)

    print(f"Simulating {args.size}x{args.size} phantom "
          f"(noise SD = {100 * args.noise_sd:.2f} %M0) ...")
    signals = add_rician_noise(simulate_signals(cbf, att, ttt), args.noise_sd, rng)

    runs = {"least-squares": estimate_maps(signals, method="lsq")}
    if args.models is not None:
        from mp_asl_dante.training import load_models

        models = load_models(args.models)
        runs["DNN"] = estimate_maps(signals, method="dnn", models=models)

    for method, maps in runs.items():
        print(f"\n=== {method} estimation ===")
        header = (f"{'region':<26}{'CBF true/est':>18}{'CBVa true/est':>18}"
                  f"{'ATT true/est':>18}{'dTT true/est':>18}")
        print(header)
        for k, (name, c, a, v) in enumerate(REGIONS):
            sel = labels == k
            dtt_true = 60.0 * v / c
            print(f"{name:<26}"
                  f"{c:>8.1f}/{maps['cbf'][sel].mean():>8.1f}"
                  f"{v:>9.2f}/{maps['cbva'][sel].mean():>7.2f}"
                  f"{a:>9.2f}/{maps['att'][sel].mean():>7.2f}"
                  f"{dtt_true:>9.2f}/{maps['dtt'][sel].mean():>7.2f}")


if __name__ == "__main__":
    main()
