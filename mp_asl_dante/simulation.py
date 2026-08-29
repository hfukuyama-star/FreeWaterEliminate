"""Simulation-based training-data generation for the parameter-estimating DNNs.

Follows Section 2.3 of Ishida et al., MRM 2026;95:506-516:

* Ground-truth ranges: CBF 0-150 mL/100 g/min, CBVa 0.2-4.0 mL/100 g,
  ATT 200-3000 ms.  TTT is derived from CBF, ATT, and CBVa (Eqs. 6-7).
* Rician noise is simulated by adding Gaussian noise (SD drawn from 51
  evenly spaced values in 0-0.5 %M0) to the real and imaginary parts of the
  theoretical signal and taking the magnitude.
* Paper dataset sizes: 15,300,000 (training), 102,000 (validation) and
  510,000 (test) samples.

Note: with CBF near zero the derived TTT (= ATT + 60*CBVa/CBF) diverges, so
by default CBF is sampled above ``cbf_min`` and samples whose TTT exceeds
``ttt_max`` are rejected and redrawn; both bounds are configurable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .model import (
    DEFAULT_CONSTANTS,
    DEFAULT_SEQUENCE,
    ModelConstants,
    SequenceParams,
    simulate_signals,
    ttt_from_cbva,
)

__all__ = [
    "ParameterRanges",
    "TrainingSet",
    "sample_parameters",
    "add_rician_noise",
    "generate_dataset",
]

# Paper dataset sizes (Section 2.3).
PAPER_N_TRAIN = 15_300_000
PAPER_N_VALID = 102_000
PAPER_N_TEST = 510_000


@dataclass(frozen=True)
class ParameterRanges:
    """Uniform ground-truth sampling ranges (paper values by default)."""

    cbf_min: float = 1.0  # mL/100 g/min (paper: 0; >0 keeps TTT finite)
    cbf_max: float = 150.0  # mL/100 g/min
    cbva_min: float = 0.2  # mL/100 g
    cbva_max: float = 4.0  # mL/100 g
    att_min: float = 0.2  # s (200 ms)
    att_max: float = 3.0  # s (3000 ms)
    ttt_max: float = 6.0  # s; samples with larger derived TTT are redrawn
    noise_sd_max: float = 0.005  # 0.5 %M0
    noise_levels: int = 51  # evenly spaced SD values in [0, noise_sd_max]


@dataclass
class TrainingSet:
    """Container for a simulated dataset.

    Attributes
    ----------
    signals:
        ``(n, n_signals)`` noisy magnitude signals in units of M0.
    cbf, cbva, att, ttt:
        ``(n,)`` ground-truth parameter vectors (mL/100 g/min, mL/100 g, s, s).
    noise_sd:
        ``(n,)`` Gaussian noise SD applied to each sample (units of M0).
    """

    signals: np.ndarray
    cbf: np.ndarray
    cbva: np.ndarray
    att: np.ndarray
    ttt: np.ndarray
    noise_sd: np.ndarray

    def targets(self, name: str) -> np.ndarray:
        """Return the ground-truth vector for ``name`` in (cbf|cbva|att|ttt)."""
        return {"cbf": self.cbf, "cbva": self.cbva, "att": self.att, "ttt": self.ttt}[
            name
        ]


def sample_parameters(
    n: int,
    ranges: ParameterRanges = ParameterRanges(),
    rng: Optional[np.random.Generator] = None,
):
    """Draw ``n`` ground-truth parameter sets (CBF, CBVa, ATT, TTT).

    CBF, CBVa and ATT are drawn uniformly from their ranges; TTT is derived
    via Eqs. 6-7.  Draws whose TTT exceeds ``ranges.ttt_max`` are rejected
    and redrawn so every returned sample is physically plausible.
    """
    rng = np.random.default_rng() if rng is None else rng
    cbf = np.empty(n)
    cbva = np.empty(n)
    att = np.empty(n)
    ttt = np.empty(n)

    remaining = np.arange(n)
    while remaining.size:
        m = remaining.size
        c = rng.uniform(ranges.cbf_min, ranges.cbf_max, m)
        v = rng.uniform(ranges.cbva_min, ranges.cbva_max, m)
        a = rng.uniform(ranges.att_min, ranges.att_max, m)
        t = ttt_from_cbva(c, a, v)
        ok = t <= ranges.ttt_max
        idx = remaining[ok]
        cbf[idx], cbva[idx], att[idx], ttt[idx] = c[ok], v[ok], a[ok], t[ok]
        remaining = remaining[~ok]
    return cbf, cbva, att, ttt


def add_rician_noise(
    signals: np.ndarray,
    noise_sd,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Corrupt real-valued signals with Rician noise.

    Gaussian noise of standard deviation ``noise_sd`` is added independently
    to the real and imaginary parts (the noiseless signal being purely real)
    and the magnitude is returned, as described in Section 2.3.
    """
    rng = np.random.default_rng() if rng is None else rng
    signals = np.asarray(signals, dtype=float)
    noise_sd = np.asarray(noise_sd, dtype=float)
    if noise_sd.ndim == signals.ndim - 1:
        noise_sd = noise_sd[..., np.newaxis]
    real = signals + rng.normal(0.0, 1.0, signals.shape) * noise_sd
    imag = rng.normal(0.0, 1.0, signals.shape) * noise_sd
    return np.hypot(real, imag)


def generate_dataset(
    n: int,
    ranges: ParameterRanges = ParameterRanges(),
    sequence: SequenceParams = DEFAULT_SEQUENCE,
    constants: ModelConstants = DEFAULT_CONSTANTS,
    rng: Optional[np.random.Generator] = None,
    chunk_size: int = 500_000,
) -> TrainingSet:
    """Generate ``n`` simulated MP-ASL_DANTE samples with Rician noise.

    Each sample uses a noise SD drawn from ``ranges.noise_levels`` evenly
    spaced values in ``[0, ranges.noise_sd_max]`` (in units of M0), matching
    the paper's 51-level scheme.  Generation is chunked to bound memory use.
    """
    rng = np.random.default_rng() if rng is None else rng
    cbf, cbva, att, ttt = sample_parameters(n, ranges, rng)
    sd_levels = np.linspace(0.0, ranges.noise_sd_max, ranges.noise_levels)
    noise_sd = rng.choice(sd_levels, size=n)

    signals = np.empty((n, sequence.n_signals), dtype=float)
    for start in range(0, n, chunk_size):
        sl = slice(start, min(start + chunk_size, n))
        clean = simulate_signals(cbf[sl], att[sl], ttt[sl], sequence, constants)
        signals[sl] = add_rician_noise(clean, noise_sd[sl], rng)

    return TrainingSet(
        signals=signals, cbf=cbf, cbva=cbva, att=att, ttt=ttt, noise_sd=noise_sd
    )
