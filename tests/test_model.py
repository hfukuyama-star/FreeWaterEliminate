"""Tests for the two-compartment kinetic model (Eqs. 1-7)."""

import numpy as np
import pytest

from mp_asl_dante.model import (
    DEFAULT_CONSTANTS,
    DEFAULT_SEQUENCE,
    cbva_from_transit_times,
    delta_m_mv,
    delta_m_tissue,
    delta_m_total,
    simulate_signals,
    ttt_from_cbva,
)


def numeric_mv(cbf, att, ttt, tau, w, c=DEFAULT_CONSTANTS, n=200_000):
    """Numerical integration of the plug-flow microvascular signal."""
    t = tau + w
    s = np.linspace(0.0, tau, n)
    in_mv = (s + att <= t) & (t < s + ttt)
    integrand = np.exp(-(t - s) / c.t1a) * in_mv
    f = cbf / 6000.0
    return (
        2 * c.alpha * c.beta * f * c.m0 / c.lam * np.trapezoid(integrand, s)
    )


def numeric_tissue(cbf, att, ttt, tau, w, c=DEFAULT_CONSTANTS, n=200_000):
    """Numerical integration of the tissue signal (T1a in transit, T1t after)."""
    t = tau + w
    s = np.linspace(0.0, tau, n)
    in_tissue = s + ttt <= t
    integrand = np.exp(-ttt / c.t1a) * np.exp(-(t - s - ttt) / c.t1t) * in_tissue
    f = cbf / 6000.0
    return (
        2 * c.alpha * c.beta * f * c.m0 / c.lam * np.trapezoid(integrand, s)
    )


@pytest.mark.parametrize("tau,w", DEFAULT_SEQUENCE.ld_pld_pairs[:5])
@pytest.mark.parametrize(
    "cbf,att,ttt",
    [(60.0, 0.8, 1.6), (30.0, 1.5, 2.2), (90.0, 0.3, 0.9), (45.0, 2.5, 3.4)],
)
def test_analytical_matches_numerical(tau, w, cbf, att, ttt):
    assert delta_m_mv(cbf, att, ttt, tau, w) == pytest.approx(
        numeric_mv(cbf, att, ttt, tau, w), abs=1e-6
    )
    assert delta_m_tissue(cbf, att, ttt, tau, w) == pytest.approx(
        numeric_tissue(cbf, att, ttt, tau, w), abs=1e-6
    )


def test_zero_before_arrival():
    # Measurement ends before the label reaches the voxel.
    assert delta_m_mv(60.0, 2.0, 2.5, 0.96, 0.70) == 0.0
    assert delta_m_tissue(60.0, 2.0, 2.5, 0.96, 0.70) == 0.0


def test_tissue_zero_before_ttt():
    # tau + w = 1.66 < ttt: label has not reached the tissue compartment (Eq. 4).
    assert delta_m_tissue(60.0, 0.5, 2.0, 0.96, 0.70) == 0.0
    assert delta_m_mv(60.0, 0.5, 2.0, 0.96, 0.70) > 0.0


def test_continuity_at_ttt_boundary():
    # dM curves must be continuous where tau + w crosses delta_t.
    cbf, att, ttt, tau = 60.0, 0.7, 1.5, 0.96
    w_at = ttt - tau
    eps = 1e-9
    for fn in (delta_m_mv, delta_m_tissue, delta_m_total):
        below = fn(cbf, att, ttt, tau, w_at - eps)
        above = fn(cbf, att, ttt, tau, w_at + eps)
        assert below == pytest.approx(above, abs=1e-6)


def test_signal_scale_matches_paper_maps():
    # Figure 1A displays dM/M0 on a 0-2.5 % scale for normal GM values.
    signals = simulate_signals(60.0, 0.7, 1.2)
    assert signals.max() < 0.03
    assert signals.max() > 0.005


def test_signals_scale_linearly_with_cbf():
    s1 = simulate_signals(30.0, 0.8, 1.4)
    s2 = simulate_signals(60.0, 0.8, 1.4)
    np.testing.assert_allclose(s2, 2.0 * s1, rtol=1e-12)


def test_dante_removes_microvascular_signal():
    # With-DANTE entries must equal the tissue component of the matching
    # without-DANTE entries (Figure 1B).
    cbf, att, ttt = 60.0, 0.9, 1.7
    signals = simulate_signals(cbf, att, ttt)
    n_he = len(DEFAULT_SEQUENCE.hadamard)
    for i, (tau, w) in enumerate(DEFAULT_SEQUENCE.hadamard):
        without = signals[i]
        with_dante = signals[n_he + 1 + i]
        assert with_dante == pytest.approx(delta_m_tissue(cbf, att, ttt, tau, w))
        assert without == pytest.approx(
            delta_m_mv(cbf, att, ttt, tau, w) + with_dante
        )
        assert without >= with_dante


def test_cbva_roundtrip():
    cbf, att, cbva = 60.0, 0.8, 1.5
    ttt = ttt_from_cbva(cbf, att, cbva)
    assert ttt == pytest.approx(att + 60.0 * cbva / cbf)
    assert cbva_from_transit_times(cbf, att, ttt) == pytest.approx(cbva)


def test_broadcasting_shapes():
    cbf = np.full((4, 5), 60.0)
    signals = simulate_signals(cbf, 0.8, 1.4)
    assert signals.shape == (4, 5, DEFAULT_SEQUENCE.n_signals)
    assert DEFAULT_SEQUENCE.n_signals == 9
