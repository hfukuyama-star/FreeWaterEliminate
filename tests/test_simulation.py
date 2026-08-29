"""Tests for training-data generation."""

import numpy as np

from mp_asl_dante.model import ttt_from_cbva
from mp_asl_dante.simulation import (
    ParameterRanges,
    add_rician_noise,
    generate_dataset,
    sample_parameters,
)


def test_sample_parameters_ranges():
    rng = np.random.default_rng(0)
    ranges = ParameterRanges()
    cbf, cbva, att, ttt = sample_parameters(20_000, ranges, rng)
    assert cbf.min() >= ranges.cbf_min and cbf.max() <= ranges.cbf_max
    assert cbva.min() >= ranges.cbva_min and cbva.max() <= ranges.cbva_max
    assert att.min() >= ranges.att_min and att.max() <= ranges.att_max
    assert ttt.max() <= ranges.ttt_max
    np.testing.assert_allclose(ttt, ttt_from_cbva(cbf, att, cbva))
    assert np.all(ttt > att)


def test_rician_noise_statistics():
    rng = np.random.default_rng(1)
    clean = np.full((200_000, 9), 0.02)
    sd = 0.003
    noisy = add_rician_noise(clean, np.full(200_000, sd), rng)
    assert np.all(noisy >= 0.0)
    # For SNR ~ 6.7, the Rician mean slightly exceeds the true signal.
    assert noisy.mean() > clean.mean()
    assert abs(noisy.mean() - clean.mean()) < sd
    # Zero noise leaves the signal untouched.
    untouched = add_rician_noise(clean, np.zeros(200_000), rng)
    np.testing.assert_allclose(untouched, clean)


def test_generate_dataset_shapes_and_noise_levels():
    rng = np.random.default_rng(2)
    ranges = ParameterRanges()
    data = generate_dataset(5_000, ranges=ranges, rng=rng, chunk_size=1024)
    assert data.signals.shape == (5_000, 9)
    assert data.cbf.shape == (5_000,)
    levels = np.unique(data.noise_sd)
    allowed = np.linspace(0.0, ranges.noise_sd_max, ranges.noise_levels)
    assert np.all(np.isin(levels, allowed.round(12)) | np.isclose(levels[:, None], allowed).any(axis=1))
    assert data.targets("cbf") is data.cbf
