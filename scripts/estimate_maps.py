#!/usr/bin/env python3
"""Estimate CBF/CBVa/ATT/TTT/dTT maps from measured MP-ASL_DANTE NIfTI images.

Inputs are perfusion-weighted difference images (control - label) in the
order [HE without DANTE x4, LLLD without DANTE, HE with DANTE x4] — either
nine 3D files or one 4D file — plus an M0 reference image for normalization.

Usage:
    # DNN estimation (paper method), models trained with scripts/train_dnns.py
    python scripts/estimate_maps.py --asl asl4d.nii.gz --m0 m0.nii.gz \
        --out maps/ --method dnn --models models/

    # Least-squares estimation (no PyTorch needed)
    python scripts/estimate_maps.py --asl he_nd1.nii.gz ... he_d4.nii.gz \
        --m0 m0.nii.gz --mask brainmask.nii.gz --out maps/ --method lsq
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mp_asl_dante.estimation import estimate_maps, load_signals_nifti, save_maps_nifti


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asl", nargs="+", required=True,
                        help="nine 3D NIfTI volumes or one 4D volume")
    parser.add_argument("--m0", required=True, help="M0 reference NIfTI")
    parser.add_argument("--mask", default=None, help="optional brain mask NIfTI")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--method", choices=["dnn", "lsq"], default="dnn")
    parser.add_argument("--models", type=Path, default=None,
                        help="trained-model directory (required for --method dnn)")
    args = parser.parse_args()

    signals, mask, affine = load_signals_nifti(args.asl, args.m0, args.mask)
    print(f"Loaded signals {signals.shape}, {int(mask.sum())} voxels in mask")

    models = None
    if args.method == "dnn":
        if args.models is None:
            parser.error("--method dnn requires --models")
        from mp_asl_dante.training import load_models

        models = load_models(args.models)

    maps = estimate_maps(signals, method=args.method, models=models, mask=mask)
    save_maps_nifti(maps, affine, args.out)
    print(f"Wrote {', '.join(sorted(maps))} maps to {args.out}/")


if __name__ == "__main__":
    main()
