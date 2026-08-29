"""Tests for the least-squares reference estimator."""

import numpy as np
import pytest

from mp_asl_dante.estimation import estimate_maps
from mp_asl_dante.fitting import fit_signals, fit_voxel
from mp_asl_dante.model import simulate_signals, ttt_from_cbva
from mp_asl_dante.simulation import add_rician_noise


@pytest.mark.parametrize(
    "cbf,att,cbva",
    [(60.0, 0.8, 1.5), (35.0, 1.6, 2.5), (90.0, 0.9, 0.8)],
)
def test_fit_voxel_recovers_noiseless_parameters(cbf, att, cbva):
    # ATT is identifiable only above the shortest PLD (0.70 s), so test there.
    ttt = ttt_from_cbva(cbf, att, cbva)
    signals = simulate_signals(cbf, att, ttt)
    (cbf_hat, att_hat, ttt_hat), rms = fit_voxel(signals)
    assert rms < 1e-6
    assert cbf_hat == pytest.approx(cbf, rel=0.02)
    assert att_hat == pytest.approx(att, abs=0.05)
    assert ttt_hat == pytest.approx(ttt, abs=0.10)


def test_att_not_identifiable_below_shortest_pld():
    # For ATT below the shortest PLD the label has fully entered the
    # microvascular compartment before every readout, so the signals do not
    # depend on ATT at all (property of Eqs. 2-3 with w >= delta_a).
    s1 = simulate_signals(60.0, 0.3, 1.8)
    s2 = simulate_signals(60.0, 0.6, 1.8)
    np.testing.assert_allclose(s1, s2, rtol=1e-12)


def test_fit_signals_with_mask_and_noise():
    rng = np.random.default_rng(3)
    cbf = np.array([[60.0, 40.0], [80.0, 55.0]])
    att = np.array([[0.8, 1.2], [1.0, 0.9]])
    ttt = ttt_from_cbva(cbf, att, 1.2)
    signals = simulate_signals(cbf, att, ttt)
    signals = add_rician_noise(signals, 0.0002, rng)
    mask = np.array([[True, True], [True, False]])

    result = fit_signals(signals, mask=mask)
    assert result.cbf.shape == (2, 2)
    assert result.cbf[1, 1] == 0.0  # masked-out voxel
    np.testing.assert_allclose(result.cbf[mask], cbf[mask], rtol=0.1)
    np.testing.assert_allclose(result.att[mask], att[mask], atol=0.15)
    np.testing.assert_allclose(
        result.dtt[mask], (ttt - att)[mask], atol=0.3
    )


def test_estimate_maps_lsq_interface():
    cbf, att = 60.0, 0.8
    ttt = ttt_from_cbva(cbf, att, 1.5)
    signals = simulate_signals(np.full((3,), cbf), att, ttt)
    maps = estimate_maps(signals, method="lsq")
    assert set(maps) == {"cbf", "cbva", "att", "ttt", "dtt"}
    np.testing.assert_allclose(maps["cbf"], cbf, rtol=0.02)
    np.testing.assert_allclose(maps["cbva"], 1.5, rtol=0.1)


def test_estimate_maps_rejects_unknown_method():
    with pytest.raises(ValueError):
        estimate_maps(np.zeros((1, 9)), method="nope")
