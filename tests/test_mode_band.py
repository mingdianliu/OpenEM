# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The amplitudes of a mode source with several frequencies (``num_freqs``), one pulse per node."""
import numpy as np
import pytest

td = pytest.importorskip("tidy3d")
from openem.scene import modes  # noqa: E402

F0, WIDTH = 1.934e14, 1.253e13
PULSE = td.GaussianPulse(freq0=F0, fwidth=WIDTH)
NODES = F0 + 1.5 * WIDTH * np.cos((2 * np.arange(7) + 1) * np.pi / 14)
DT = 3.1e-17
STEPS = 16_000                                                      # the pulse is over at about 4,000


def test_nothing_comes_in_at_the_end_of_the_run():
    for part in modes._bb_amps(PULSE, NODES, STEPS, DT):
        assert part.shape == (7, STEPS + 1)
        size = np.abs(part) / np.abs(part).max()
        assert size[:, -STEPS // 10:].max() < 0.02                  # .47 with a transform as long as the run
        assert (np.diff([size[:, k:k + 1600].max() for k in range(4800, STEPS, 1600)]) < 0).all()


def test_the_length_of_the_run_does_not_change_the_pulses():
    short, long = (modes._bb_amps(PULSE, NODES, n, DT)[0][:, :STEPS + 1] for n in (STEPS, 3 * STEPS))
    assert np.abs(short - long).max() < 5e-3 * np.abs(long).max()


def test_the_pulses_add_up_to_the_pulse_of_the_source():
    for part, off in zip(modes._bb_amps(PULSE, NODES, STEPS, DT), (0.0, 0.5)):
        whole = np.asarray(PULSE.amp_time((np.arange(STEPS + 1) + off) * DT))
        assert np.abs(part.sum(axis=0) - whole).max() < 1e-4 * np.abs(whole).max()
