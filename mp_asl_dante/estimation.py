"""Parameter-map estimation from measured MP-ASL_DANTE images.

Two estimation back ends are available:

* ``method="dnn"`` — the paper's approach: simulation-trained DNNs
  (requires PyTorch and trained models, see :mod:`mp_asl_dante.training`).
* ``method="lsq"`` — voxelwise nonlinear least-squares fitting of the same
  two-compartment model (no PyTorch required).

Input signals must be perfusion-weighted difference images (control - label)
normalized by the equilibrium magnetization M0, ordered as in
:class:`mp_asl_dante.model.SequenceParams`:

    [HE without DANTE x4, LLLD without DANTE, HE with DANTE x4]

:func:`load_signals_nifti` assembles this array from NIfTI files, and
:func:`save_maps_nifti` writes the estimated maps (CBF in mL/100 g/min,
CBVa in mL/100 g, ATT/TTT/dTT in seconds).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from .fitting import fit_signals
from .model import DEFAULT_CONSTANTS, DEFAULT_SEQUENCE, ModelConstants, SequenceParams

__all__ = [
    "estimate_maps",
    "estimate_maps_dnn",
    "load_signals_nifti",
    "save_maps_nifti",
]

MAP_NAMES = ("cbf", "cbva", "att", "ttt", "dtt")


def estimate_maps_dnn(
    signals: np.ndarray,
    models: Dict,
    mask: Optional[np.ndarray] = None,
    batch_size: int = 65536,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    """Estimate parameter maps with trained DNNs (paper method, Figure 1C).

    CBF, CBVa, ATT and TTT are predicted by their dedicated networks and
    dTT is computed as TTT - ATT (Eq. 6).

    Parameters
    ----------
    signals:
        ``spatial_shape + (n_signals,)`` array of dM/M0 values.
    models:
        Mapping ``{"cbf"|"cbva"|"att"|"ttt": ParameterDNN}`` as returned by
        :func:`mp_asl_dante.training.train_all` or ``load_models``.
    """
    import torch

    from .networks import TargetScaler

    signals = np.asarray(signals, dtype=float)
    spatial_shape = signals.shape[:-1]
    flat = signals.reshape(-1, signals.shape[-1]).astype(np.float32)
    if mask is None:
        mask_flat = np.ones(flat.shape[0], dtype=bool)
    else:
        mask_flat = np.asarray(mask, dtype=bool).reshape(-1)
    indices = np.flatnonzero(mask_flat)

    maps = {name: np.zeros(flat.shape[0], dtype=float) for name in MAP_NAMES}
    with torch.no_grad():
        for name in ("cbf", "cbva", "att", "ttt"):
            model = models[name]
            model.eval()
            scaler = TargetScaler.for_parameter(name)
            out = np.empty(indices.size, dtype=float)
            for start in range(0, indices.size, batch_size):
                idx = indices[start : start + batch_size]
                xb = torch.as_tensor(flat[idx], device=device)
                out[start : start + batch_size] = (
                    scaler.denormalize(model(xb)).cpu().numpy()
                )
            maps[name][indices] = out
    maps["dtt"][indices] = maps["ttt"][indices] - maps["att"][indices]
    return {name: arr.reshape(spatial_shape) for name, arr in maps.items()}


def estimate_maps(
    signals: np.ndarray,
    method: str = "lsq",
    models: Optional[Dict] = None,
    mask: Optional[np.ndarray] = None,
    sequence: SequenceParams = DEFAULT_SEQUENCE,
    constants: ModelConstants = DEFAULT_CONSTANTS,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """Estimate CBF/CBVa/ATT/TTT/dTT maps from normalized ASL signals."""
    if method == "dnn":
        if models is None:
            raise ValueError("method='dnn' requires trained models")
        return estimate_maps_dnn(signals, models, mask=mask, **kwargs)
    if method == "lsq":
        result = fit_signals(
            signals, mask=mask, sequence=sequence, constants=constants, **kwargs
        )
        return {
            "cbf": result.cbf,
            "cbva": result.cbva,
            "att": result.att,
            "ttt": result.ttt,
            "dtt": result.dtt,
        }
    raise ValueError(f"unknown method: {method!r} (expected 'dnn' or 'lsq')")


def load_signals_nifti(
    asl_paths: Sequence,
    m0_path,
    mask_path=None,
):
    """Load and normalize MP-ASL_DANTE difference images from NIfTI files.

    Parameters
    ----------
    asl_paths:
        Either nine 3D volumes or a single 4D volume (last axis = 9), in the
        order [HE without DANTE x4, LLLD, HE with DANTE x4].
    m0_path:
        Equilibrium-magnetization (M0/proton-density reference) image used
        to normalize the difference signals.
    mask_path:
        Optional brain-mask image (nonzero = included).

    Returns
    -------
    (signals, mask, affine):
        ``signals`` is ``spatial_shape + (9,)`` in units of M0; ``mask`` is
        boolean (M0 > 0 combined with the optional mask); ``affine`` is the
        NIfTI affine of the first ASL image.
    """
    import nibabel as nib

    asl_paths = [Path(p) for p in np.atleast_1d(asl_paths)]
    if len(asl_paths) == 1:
        img = nib.load(str(asl_paths[0]))
        data = np.asarray(img.dataobj, dtype=float)
        if data.ndim != 4:
            raise ValueError("a single ASL file must be 4D (last axis = volumes)")
        affine = img.affine
    else:
        volumes = []
        affine = None
        for p in asl_paths:
            img = nib.load(str(p))
            if affine is None:
                affine = img.affine
            volumes.append(np.asarray(img.dataobj, dtype=float))
        data = np.stack(volumes, axis=-1)

    m0 = np.asarray(nib.load(str(m0_path)).dataobj, dtype=float)
    mask = m0 > 0
    if mask_path is not None:
        mask &= np.asarray(nib.load(str(mask_path)).dataobj) > 0

    signals = np.zeros_like(data)
    signals[mask] = data[mask] / m0[mask][..., np.newaxis]
    return signals, mask, affine


def save_maps_nifti(maps: Dict[str, np.ndarray], affine, output_dir) -> None:
    """Write each estimated map as ``<output_dir>/<name>.nii.gz``."""
    import nibabel as nib

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in maps.items():
        nib.save(
            nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine),
            str(output_dir / f"{name}.nii.gz"),
        )
