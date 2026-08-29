"""Conventional nonlinear least-squares estimation (no PyTorch required).

The paper estimates CBF, CBVa, ATT and TTT with simulation-trained DNNs.
This module provides a classical alternative: voxelwise trust-region
least-squares fitting of the same two-compartment model to the same nine
measured signals.  It is useful as a reference implementation, for sanity
checks of the DNNs, and on systems without PyTorch.

Identifiability note: when ATT is shorter than the shortest PLD of the
sequence (0.70 s for the default timing), the label has fully entered the
microvascular compartment before every readout and Eqs. 2-3 no longer
depend on ATT, so no estimator (least-squares or DNN) can recover ATT
below that bound from these signals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from .model import (
    DEFAULT_CONSTANTS,
    DEFAULT_SEQUENCE,
    ModelConstants,
    SequenceParams,
    cbva_from_transit_times,
    simulate_signals,
)

__all__ = ["FitResult", "fit_voxel", "fit_signals"]


@dataclass
class FitResult:
    """Estimated parameters. Arrays share the shape of the fitted voxels."""

    cbf: np.ndarray  # mL/100 g/min
    cbva: np.ndarray  # mL/100 g
    att: np.ndarray  # s
    ttt: np.ndarray  # s
    dtt: np.ndarray  # s
    residual: np.ndarray  # RMS residual per voxel (units of M0)


_BOUNDS_LOW = (0.0, 0.1, 0.1)  # cbf, att, ttt
_BOUNDS_HIGH = (200.0, 4.0, 8.0)

# Multi-start grid over (ATT0, dTT0); the cost surface has local minima for
# late-arriving, slow-flow voxels, so the fit keeps the best of these starts.
_START_ATT = (0.8, 1.6, 2.4)
_START_DTT = (0.3, 1.0, 3.0)


def fit_voxel(
    signals: np.ndarray,
    sequence: SequenceParams = DEFAULT_SEQUENCE,
    constants: ModelConstants = DEFAULT_CONSTANTS,
    starts=None,
) -> tuple:
    """Fit (CBF, ATT, TTT) to one measurement vector; returns (x, rms).

    The TTT >= ATT constraint is enforced by parameterizing TTT as
    ATT + dTT with dTT >= 0.  ``starts`` overrides the default multi-start
    grid with an iterable of (cbf0, att0, ttt0) tuples.
    """
    signals = np.asarray(signals, dtype=float)

    def residuals(x):
        cbf, att, log_dtt = x
        ttt = att + np.exp(log_dtt)
        return simulate_signals(cbf, att, ttt, sequence, constants) - signals

    lower = np.array([_BOUNDS_LOW[0], _BOUNDS_LOW[1], np.log(1e-4)])
    upper = np.array(
        [_BOUNDS_HIGH[0], _BOUNDS_HIGH[1], np.log(_BOUNDS_HIGH[2] - _BOUNDS_LOW[1])]
    )
    if starts is None:
        starts = [
            (50.0, att0, att0 + dtt0) for att0 in _START_ATT for dtt0 in _START_DTT
        ]

    best = None
    for cbf0, att0, ttt0 in starts:
        x_init = np.clip(
            np.array([cbf0, att0, np.log(max(ttt0 - att0, 1e-3))]), lower, upper
        )
        sol = least_squares(residuals, x_init, bounds=(lower, upper), method="trf")
        if best is None or sol.cost < best.cost:
            best = sol
    cbf, att, log_dtt = best.x
    ttt = att + np.exp(log_dtt)
    rms = float(np.sqrt(np.mean(best.fun**2)))
    return (cbf, att, ttt), rms


def fit_signals(
    signals: np.ndarray,
    mask: Optional[np.ndarray] = None,
    sequence: SequenceParams = DEFAULT_SEQUENCE,
    constants: ModelConstants = DEFAULT_CONSTANTS,
    verbose: bool = False,
) -> FitResult:
    """Voxelwise least-squares fit of an array of measurement vectors.

    Parameters
    ----------
    signals:
        Array of shape ``spatial_shape + (n_signals,)`` in units of M0.
    mask:
        Optional boolean array of ``spatial_shape``; voxels outside the mask
        are returned as zero.
    """
    signals = np.asarray(signals, dtype=float)
    spatial_shape = signals.shape[:-1]
    flat = signals.reshape(-1, signals.shape[-1])
    if mask is None:
        mask_flat = np.ones(flat.shape[0], dtype=bool)
    else:
        mask_flat = np.asarray(mask, dtype=bool).reshape(-1)

    cbf = np.zeros(flat.shape[0])
    att = np.zeros(flat.shape[0])
    ttt = np.zeros(flat.shape[0])
    residual = np.zeros(flat.shape[0])

    indices = np.flatnonzero(mask_flat)
    for count, i in enumerate(indices):
        (cbf[i], att[i], ttt[i]), residual[i] = fit_voxel(
            flat[i], sequence, constants
        )
        if verbose and (count + 1) % 1000 == 0:
            print(f"fitted {count + 1}/{len(indices)} voxels")

    dtt = np.where(mask_flat, ttt - att, 0.0)
    cbva = np.where(mask_flat, cbva_from_transit_times(cbf, att, ttt), 0.0)
    return FitResult(
        cbf=cbf.reshape(spatial_shape),
        cbva=cbva.reshape(spatial_shape),
        att=att.reshape(spatial_shape),
        ttt=ttt.reshape(spatial_shape),
        dtt=dtt.reshape(spatial_shape),
        residual=residual.reshape(spatial_shape),
    )
