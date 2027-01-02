# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""What rings on at a cut-off after the end of a record, against signals whose transform is known."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j1

from openem import cutoff

STOP = 10e9
FREQS = STOP * np.array([0.9, 0.99, 1.0, 1.001, 1.01, 1.05, 1.3])


@pytest.mark.parametrize("p", [0.5, 1.5, 2.5, 6.5])
@pytest.mark.parametrize("z", [0.3, 2.0 + 1.0j, 7.9j, 8.1j, 60j])
def test_the_exponential_integral(p, z):
    """``int_1^inf exp(-z s) s^-p ds`` along ``s = 1 + u / z``, where it does not oscillate."""
    parts = [quad(lambda u: part(np.exp(-u) * (1 + u / z) ** -p), 0, np.inf)[0]
             for part in (np.real, np.imag)]
    assert cutoff.exponential_integral(p, z) == pytest.approx(np.exp(-z) / z * complex(*parts), rel=1e-7)


def test_the_exponential_integral_at_zero():
    assert cutoff.exponential_integral(1.5, [0.0]) == pytest.approx([2.0])


def record(end: float, fall: float = 0.0):
    """``(t, v, exact)``: ``J1(a t) / t exp(-fall t)`` with ``a = 2 pi fc`` and its integral with
    ``exp(-2 pi i f t)``, ``(sqrt(s^2 + a^2) - s) / a`` for ``s = 2 pi i f + fall``."""
    a, t = 2 * np.pi * STOP, np.arange(1, int(end * 400 * STOP)) / (400 * STOP)
    s = 2j * np.pi * FREQS + fall
    return t, j1(a * t) / t * np.exp(-fall * t), (np.sqrt(s * s + a * a) - s) / a


def whole(t, v, rest, freqs):
    """The integral of a record from 0 on by the trapezoid rule, with what follows the record. The one at 0 is
    the next sample on the line through the first two."""
    t, v = np.append(0.0, t), np.append(2 * v[0] - v[1], v)
    return np.trapezoid(v * np.exp(-2j * np.pi * np.outer(freqs, t)), t, axis=1) + rest


@pytest.mark.parametrize("fall", [0.0, 3e7])
def test_the_sum_beyond_the_record(fall):
    """After 50 periods the integral to the end of the record lacks .045 at the cut-off, or .021 with
    losses in the walls, which make the cut-off complex."""
    t, v, exact = record(50 / STOP, fall)
    fit, rest = cutoff.tail(v, t, t[-1], [STOP - 1j * fall / (2 * np.pi)], FREQS)
    without, got = (np.abs(whole(t, v, r, FREQS) - exact) for r in (0.0, rest[0]))
    print("WITHOUT", without, "WITH", got)
    assert without[2] > 0.02 and np.max(got) < 1e-4
    late = t > 0.6 * t[-1]
    assert np.max(np.abs(fit[0] - v)[late]) < 1e-3 * np.max(np.abs(v[late]))
    assert not fit[0][t < cutoff.USED * t[-1]].any()


def test_something_else_that_rings_is_left_alone():
    t, v, _ = record(50 / STOP)
    other = np.max(np.abs(v[t > 0.9 * t[-1]])) * np.cos(2 * np.pi * 1.2 * STOP * t)
    fit, rest = cutoff.tail(np.stack([v, v + 3 * other]), t, t[-1], [STOP], FREQS)
    assert rest[0].any() and fit[0].any() and not rest[1].any() and not fit[1].any()


def test_a_complex_record():
    """That of a cell with a phase between its sides."""
    t, v, _ = record(50 / STOP)
    one, turned = (cutoff.tail(a, t, t[-1], [STOP], FREQS) for a in (v, 1j * v))
    for a, b in zip(one, turned):
        assert a.any() and np.max(np.abs(b - 1j * a)) < 1e-9 * np.max(np.abs(a))


def test_a_guide_without_a_cutoff_adds_nothing():
    t, v, _ = record(50 / STOP)
    parts = cutoff.sums(v[None], t, t[-1], [], FREQS)
    assert not cutoff.tail(v, t, t[-1], [STOP], [])[1].size                                # no frequencies
    assert not any(rest.any() for _, rest in parts) and not parts[0][0].any()
    assert np.array_equal(parts[1][0][0][t < 0.7 * t[-1]], np.zeros(np.sum(t < 0.7 * t[-1])))


def test_the_three_sums_agree():
    """Whether the record is used to its end or fades out before it: the same integral."""
    t, v, exact = record(50 / STOP)
    for out, rest in cutoff.sums(v[None], t, t[-1], [STOP], FREQS):
        assert np.max(np.abs(whole(t, v - out[0], rest[0], FREQS) - exact)) < 5e-3
