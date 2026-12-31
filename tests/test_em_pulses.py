# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The dependences on time of :mod:`openem.em` beyond the Gaussian pulse and the continuous wave."""

import math

import numpy as np
import pytest

import openem.em as em


def spectrum(pulse, f, count=200_001) -> np.ndarray:
    """Transform of the complex amplitude, the time running until the pulse is silent."""
    t = np.linspace(0, pulse.end_time(), count)
    return np.exp(2j * np.pi * np.outer(f, t)) @ pulse.amp_time(t) * (t[1] - t[0]) / np.sqrt(2 * np.pi)


def test_the_pulse_that_fits_a_band():
    low, high = 1e14, 3e14
    pulse = em.GaussianPulse.from_frequency_range(low, high)
    ends = np.abs(spectrum(pulse, [low, high]))
    assert ends[0] == pytest.approx(ends[1], rel=1e-6)
    # any other pulse of the kind is weaker at one of the ends, for an envelope of the same height
    height = pulse.peak_frequency
    for f0, width in ((1.01, 1), (0.99, 1), (1, 1.03), (1, 0.97)):
        other = em.GaussianPulse(freq0=pulse.freq0 * f0, fwidth=pulse.fwidth * width)
        assert np.min(np.abs(spectrum(other, [low, high]))) * other.peak_frequency < ends[0] * height
    plain = em.GaussianPulse.from_frequency_range(low, high, remove_dc_component=False, phase=1)
    assert (plain.freq0, plain.fwidth, plain.phase) == (2e14, 1e14, 1)
    narrow = em.GaussianPulse.from_frequency_range(1.99e14, 2.01e14, minimum_source_bandwidth=0.1)
    assert narrow == em.GaussianPulse.from_frequency_range(1.9e14, 2.1e14)
    with pytest.raises(ValueError, match="fmax must be above fmin"):
        em.GaussianPulse.from_frequency_range(high, low)


@pytest.mark.parametrize("band, count", [((1e14, 3e14), 1), ((1e13, 3e14), 3), ((1e12, 3e14), 4)])
def test_a_broad_band(band, count):
    pulse = em.BroadbandPulse(freq_range=band, amplitude=2, phase=0.4)
    assert len(pulse.pulses) == count
    f = np.geomspace(*band, 60)
    size = np.abs(spectrum(pulse, f))
    assert size.min() > 0.3 * size.max()
    t = np.linspace(0, pulse.end_time(), 200_001)
    envelope = np.abs(pulse.amp_time(t))
    assert envelope.max() <= 2 and envelope[0] < 1e-4 and envelope[-1] < 1e-12
    if count == 1:
        one = em.GaussianPulse.from_frequency_range(*band, amplitude=2, phase=0.4)
        np.testing.assert_allclose(pulse.amp_time(t), one.amp_time(t), atol=1e-14)
    later = pulse.updated_copy(offset=3)
    shift = 3 / (2 * np.pi * (band[1] - band[0]))
    peak = t[np.argmax(envelope)]
    assert np.abs(later.amp_time(peak + shift)) == pytest.approx(np.abs(pulse.amp_time(peak)), rel=1e-6)


def test_an_envelope_of_ones_own():
    values = np.array([0, 1, 3j, 0])
    pulse = em.CustomSourceTime.from_values(
        freq0=2e14, fwidth=1e13, values=values, dt=1e-14, offset=1, amplitude=2, phase=0.3
    )
    late = 1 / (2 * np.pi * 1e13)
    t = late + np.array([-1e-14, 0.5e-14, 1.5e-14, 2e-14, 9e-14])
    carrier = np.exp(1j * (0.3 - 2 * np.pi * 2e14 * t))
    np.testing.assert_allclose(pulse.amp_time(t), 2 * carrier * [0, 0.5, 0.5 + 1.5j, 3j, 0], atol=1e-14)
    assert pulse.end_time() == pytest.approx(late + 3e-14)
    assert pulse.frequency_range_sigma(2) == (1.8e14, 2.2e14)
    copy = em.Component.from_dict(pulse.to_dict())
    assert copy == pulse and hash(copy) == hash(pulse) and copy.json() == pulse.json()


def test_signals_without_a_carrier():
    step = em.BasebandStep(rise_time=1e-9, amplitude=2)
    np.testing.assert_allclose(step.amp_time([4.5e-9, 5e-9, 5.5e-9, 20e-9]), [0.2, 1, 1.8, 2], rtol=1e-12)
    assert step.end_time() is None
    both = em.BasebandRectangularPulse(rise_time=1e-9, twidth=3e-9)
    np.testing.assert_allclose(
        both.amp_time([5e-9, 8e-9, 6.5e-9]), [0.5, 0.5, math.erf(1.5 * 2.5631031 / 2**0.5)], rtol=1e-7
    )
    assert np.abs(both.amp_time(both.end_time())) < 1e-15
    gauss = em.BasebandGaussianPulse(twidth=1e-9)
    f = np.array([0, *gauss.frequency_range_sigma(1), *gauss.frequency_range_sigma(2)])
    size = np.abs(spectrum(gauss, f))
    np.testing.assert_allclose(size / size[0], [1, 1, np.exp(-0.5), 1, np.exp(-2)], rtol=1e-5)
    # the same Gaussian as numbers has the same band, to the resolution of its transform
    t = np.arange(1001) * 1e-11
    given = em.BasebandCustomSourceTime.from_values(gauss.amp_time(t), 1e-11)
    np.testing.assert_allclose(given.amp_time(t), gauss.amp_time(t), rtol=1e-12)
    assert given.frequency_range_sigma(1)[1] == pytest.approx(1 / (2 * np.pi * 1e-9), rel=0.03)
    with pytest.raises(ValueError, match="must be real"):
        em.BasebandCustomSourceTime.from_values(np.array([0, 1j]), 1e-9)
    with pytest.raises(ValueError, match="phase"):
        em.BasebandStep(rise_time=1e-9, phase=1)
    for pulse in (step, both, gauss, given):
        assert em.Component.from_dict(pulse.to_dict()) == pulse


@pytest.mark.parametrize("broad", [False, True])
def test_pulses_are_the_same_as_the_clients(broad, request):
    td = pytest.importorskip("tidy3d")
    if broad:                                  # the client leaves this pulse to its add-on
        request.getfixturevalue("add_on")
    td.config.logging.level = "ERROR"
    values = np.hanning(200) * np.exp(0.1j * np.arange(200))

    def pulses(lib):
        for band in ((1e14, 3e14), (2.8e14, 3e14), (1e14, 1.9e14)):
            yield (lib.BroadbandPulse(freq_range=band, amplitude=2, phase=0.4, offset=1) if broad
                   else lib.GaussianPulse.from_frequency_range(*band))
        if broad:
            return
        yield lib.CustomSourceTime.from_values(freq0=2e14, fwidth=2e13, values=values, dt=5e-16)
        yield lib.BasebandStep(rise_time=1e-14, amplitude=2)
        yield lib.BasebandGaussianPulse(twidth=1e-14, offset=4)
        yield lib.BasebandRectangularPulse(rise_time=1e-14, twidth=3e-14)
        yield lib.BasebandCustomSourceTime.from_values(values=np.hanning(100), dt=1e-15)

    t = np.arange(4000) * 5e-17
    f = np.linspace(1e12, 4e14, 30)
    for a, b in zip(pulses(em), pulses(td)):
        name = type(a).__name__
        np.testing.assert_allclose(a.amp_time(t), b.amp_time(t), atol=1e-12, err_msg=name)
        np.testing.assert_allclose(
            a.spectrum(t, f, 5e-17), b.spectrum(t, f, 5e-17), rtol=1e-6, atol=1e-22, err_msg=name
        )
        if a.end_time() is not None:
            assert a.end_time() == pytest.approx(b.end_time(), rel=1e-12), name
        # the client reads the band of a sum of pulses and of a given signal off a sampled spectrum
        off = 1e-3 if name != "BasebandCustomSourceTime" else 0.5 / 99e-15
        for sigma in (1, 1.5):
            assert a.frequency_range_sigma(sigma) == pytest.approx(
                b.frequency_range_sigma(sigma), rel=1e-6, abs=off
            ), name
