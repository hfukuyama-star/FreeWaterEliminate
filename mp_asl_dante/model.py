"""Two-compartment kinetic model for MP-ASL with DANTE (MP-ASL_DANTE).

Implements the signal equations (Eqs. 1-7) of:

    Ishida S, Kimura H, Isozaki M, et al. Comparison between multiparametric
    arterial spin labeling and [15O]H2O positron emission tomography in
    patients with moyamoya disease. Magn Reson Med. 2026;95:506-516.
    doi:10.1002/mrm.70045

and the acquisition timing of the MP-ASL_DANTE sequence (Figure 1A):

* Hadamard-encoded pCASL (3 sub-boli) with an additional encoding step that
  yields a volume for the entire label bolus, acquired twice: once without
  and once with the DANTE vascular-crusher pulse.
* A long-label long-delay (LLLD) acquisition without DANTE.

The two-compartment model (2CM) separates the label into a microvascular and
a tissue compartment.  ASL signals acquired *without* DANTE contain both
compartments (``dM_total = dM_mv + dM_tissue``), whereas signals acquired
*with* DANTE contain only the tissue compartment.

All times are in seconds.  CBF is expressed in mL/100 g/min and CBVa in
mL/100 g, matching the units used in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np

__all__ = [
    "ModelConstants",
    "SequenceParams",
    "DEFAULT_CONSTANTS",
    "DEFAULT_SEQUENCE",
    "delta_m_mv",
    "delta_m_tissue",
    "delta_m_total",
    "ttt_from_cbva",
    "cbva_from_transit_times",
    "simulate_signals",
]


@dataclass(frozen=True)
class ModelConstants:
    """Physiological and sequence constants used in the 2CM (paper Section 2.2).

    Attributes
    ----------
    alpha:
        Labeling efficiency of the pCASL preparation (0.85; Dai et al. 2008).
    beta:
        Background-suppression efficiency (0.75; Garcia et al. 2005).
    lam:
        Blood-brain partition coefficient of water in mL/g
        (0.9; Herscovitch & Raichle 1985).
    t1a:
        Longitudinal relaxation time of arterial blood at 3 T in seconds
        (1.66 s; Lu et al. 2004).
    t1t:
        Longitudinal relaxation time of brain tissue in seconds (1.2 s).
    m0:
        Equilibrium magnetization of brain tissue.  With the default of 1.0
        the returned signals are expressed as a fraction of M0.
    """

    alpha: float = 0.85
    beta: float = 0.75
    lam: float = 0.9
    t1a: float = 1.66
    t1t: float = 1.2
    m0: float = 1.0


@dataclass(frozen=True)
class SequenceParams:
    """Labeling duration / post-labeling delay pairs of MP-ASL_DANTE.

    ``hadamard`` lists the effective (LD, PLD) pairs of the Hadamard-encoded
    acquisition, including the additional encoding step covering the entire
    label bolus.  The Hadamard block is acquired twice (without and with the
    DANTE pulse); the LLLD scan is acquired without DANTE only.

    The per-voxel measurement vector is ordered as::

        [ HE without DANTE (len(hadamard) volumes),
          LLLD without DANTE (1 volume),
          HE with DANTE (len(hadamard) volumes) ]
    """

    hadamard: Tuple[Tuple[float, float], ...] = (
        (0.96, 0.70),
        (1.13, 1.66),
        (1.91, 2.79),
        (4.00, 0.70),  # additional encoding: entire label bolus
    )
    llld: Tuple[float, float] = (4.00, 3.00)

    @property
    def n_signals(self) -> int:
        """Total number of measured volumes per voxel."""
        return 2 * len(self.hadamard) + 1

    @property
    def ld_pld_pairs(self) -> Tuple[Tuple[float, float], ...]:
        """(LD, PLD) pairs in measurement-vector order (DANTE flag excluded)."""
        return self.hadamard + (self.llld,) + self.hadamard

    @property
    def dante_flags(self) -> Tuple[bool, ...]:
        """Whether each entry of the measurement vector used the DANTE pulse."""
        return (False,) * (len(self.hadamard) + 1) + (True,) * len(self.hadamard)


DEFAULT_CONSTANTS = ModelConstants()
DEFAULT_SEQUENCE = SequenceParams()


def _flow_per_second(cbf: np.ndarray) -> np.ndarray:
    """Convert CBF from mL/100 g/min to mL/g/s."""
    return np.asarray(cbf, dtype=float) / 6000.0


def delta_m_mv(
    cbf,
    att,
    ttt,
    tau: float,
    w: float,
    constants: ModelConstants = DEFAULT_CONSTANTS,
) -> np.ndarray:
    """Microvascular compartment signal dM_mv (Eqs. 2 and 3).

    Parameters
    ----------
    cbf:
        Cerebral blood flow ``f`` in mL/100 g/min.
    att:
        Arterial transit time ``delta_a`` in seconds (arrival at the
        microvascular compartment).
    ttt:
        Tissue transit time ``delta_t`` in seconds (arrival at the tissue
        compartment).
    tau, w:
        Labeling duration and post-labeling delay in seconds.

    Notes
    -----
    Derived from the pCASL general kinetic model with plug flow: a spin
    labeled at time ``s`` (0 <= s <= tau) resides in the microvascular
    compartment for ``s + delta_a <= t < s + delta_t`` and relaxes with T1a.
    Evaluated at the measurement time ``t = tau + w``:

    * ``tau + w <  delta_t`` (Eq. 2)::

        dM_mv = (2*alpha*beta*f*T1a*M0/lambda)
                * [exp((min(delta_a - w, 0) - delta_a)/T1a) - exp(-(tau + w)/T1a)]

    * ``delta_t <= tau + w`` (Eq. 3)::

        dM_mv = (2*alpha*beta*f*T1a*M0/lambda)
                * [exp((min(delta_a - w, 0) - delta_a)/T1a)
                   - exp((min(delta_t - w, 0) - delta_t)/T1a)]

    Before label arrival (``tau + w <= delta_a``) the signal is zero.
    """
    f = _flow_per_second(cbf)
    att = np.asarray(att, dtype=float)
    ttt = np.asarray(ttt, dtype=float)
    f, att, ttt = np.broadcast_arrays(f, att, ttt)

    t1a = constants.t1a
    t = tau + w
    amp = 2.0 * constants.alpha * constants.beta * f * t1a * constants.m0 / constants.lam

    # exp(-(age of the newest labeled spin still in the compartment)/T1a)
    newest = np.exp((np.minimum(att - w, 0.0) - att) / t1a)
    # exp(-(age of the oldest labeled spin still in the compartment)/T1a)
    oldest_pre = np.exp(-t / t1a)  # tau + w < delta_t: no spin has left yet
    oldest_post = np.exp((np.minimum(ttt - w, 0.0) - ttt) / t1a)
    oldest = np.where(t < ttt, oldest_pre, oldest_post)

    signal = amp * (newest - oldest)
    # No signal before the label reaches the microvascular compartment.
    signal = np.where(t <= att, 0.0, signal)
    return np.maximum(signal, 0.0)


def delta_m_tissue(
    cbf,
    att,
    ttt,
    tau: float,
    w: float,
    constants: ModelConstants = DEFAULT_CONSTANTS,
) -> np.ndarray:
    """Tissue compartment signal dM_tissue (Eqs. 4 and 5).

    * ``tau + w <  delta_t`` (Eq. 4): ``dM_tissue = 0``
    * ``delta_t <= tau + w`` (Eq. 5)::

        dM_tissue = (2*alpha*beta*f*T1t*M0/lambda) * exp(-delta_t/T1a)
                    * [exp(min(delta_t - w, 0)/T1t)
                       - exp((delta_t - (tau + w))/T1t)]

    Labeled spins relax with T1a during transit (duration ``delta_t``) and
    with T1t once in the tissue; no outflow and no backflow are assumed
    (Meier & Zierler 1954).
    """
    f = _flow_per_second(cbf)
    att = np.asarray(att, dtype=float)
    ttt = np.asarray(ttt, dtype=float)
    f, att, ttt = np.broadcast_arrays(f, att, ttt)

    t1a, t1t = constants.t1a, constants.t1t
    t = tau + w
    amp = 2.0 * constants.alpha * constants.beta * f * t1t * constants.m0 / constants.lam

    newest = np.exp(np.minimum(ttt - w, 0.0) / t1t)
    oldest = np.exp((ttt - t) / t1t)
    signal = amp * np.exp(-ttt / t1a) * (newest - oldest)

    signal = np.where(t <= ttt, 0.0, signal)
    return np.maximum(signal, 0.0)


def delta_m_total(
    cbf,
    att,
    ttt,
    tau: float,
    w: float,
    constants: ModelConstants = DEFAULT_CONSTANTS,
) -> np.ndarray:
    """Total ASL signal without DANTE, dM_total = dM_mv + dM_tissue (Eq. 1)."""
    return delta_m_mv(cbf, att, ttt, tau, w, constants) + delta_m_tissue(
        cbf, att, ttt, tau, w, constants
    )


def ttt_from_cbva(cbf, att, cbva) -> np.ndarray:
    """Compute TTT from CBF, ATT, and CBVa via Eqs. 6 and 7.

    ``CBVa = CBF * dTT`` with ``dTT = TTT - ATT``; with CBF in mL/100 g/min
    and CBVa in mL/100 g, ``dTT = 60 * CBVa / CBF`` seconds.
    """
    cbf = np.asarray(cbf, dtype=float)
    cbva = np.asarray(cbva, dtype=float)
    att = np.asarray(att, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        dtt = 60.0 * cbva / cbf
    return att + dtt


def cbva_from_transit_times(cbf, att, ttt) -> np.ndarray:
    """Compute CBVa (mL/100 g) from CBF, ATT and TTT (Eqs. 6 and 7)."""
    cbf = np.asarray(cbf, dtype=float)
    dtt = np.asarray(ttt, dtype=float) - np.asarray(att, dtype=float)
    return cbf * dtt / 60.0


def simulate_signals(
    cbf,
    att,
    ttt,
    sequence: SequenceParams = DEFAULT_SEQUENCE,
    constants: ModelConstants = DEFAULT_CONSTANTS,
) -> np.ndarray:
    """Simulate the noiseless MP-ASL_DANTE measurement vector.

    Parameters
    ----------
    cbf, att, ttt:
        Scalars or arrays (broadcast together): CBF in mL/100 g/min and
        transit times in seconds.

    Returns
    -------
    numpy.ndarray
        Array of shape ``broadcast_shape + (sequence.n_signals,)`` holding,
        in order: the Hadamard volumes without DANTE (total signal), the
        LLLD volume without DANTE (total signal), and the Hadamard volumes
        with DANTE (tissue signal only).  Signals are in units of M0.
    """
    cbf, att, ttt = np.broadcast_arrays(
        np.asarray(cbf, dtype=float),
        np.asarray(att, dtype=float),
        np.asarray(ttt, dtype=float),
    )
    signals = np.empty(cbf.shape + (sequence.n_signals,), dtype=float)
    for i, ((tau, w), with_dante) in enumerate(
        zip(sequence.ld_pld_pairs, sequence.dante_flags)
    ):
        if with_dante:
            signals[..., i] = delta_m_tissue(cbf, att, ttt, tau, w, constants)
        else:
            signals[..., i] = delta_m_total(cbf, att, ttt, tau, w, constants)
    return signals
