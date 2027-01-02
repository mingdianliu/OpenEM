# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""CPML profiles and recursion coefficients.

The coordinate across the layers is stretched by

    s(w) = kappa + sigma / (alpha + 1j * w * EPSILON_0)

with sigma, kappa and alpha rising from the inside of the layers outwards as powers of the depth
(J. A. Roden and S. D. Gedney, Microw. Opt. Technol. Lett. 27, 334 (2000), also for the recursion).

**The unit of sigma and alpha** is ``2 EPSILON_0 / dt``: Tidy3D documents ``sigma_max`` as "Maximum value of
the absorber conductivity" and ``alpha_max`` as "Maximum value of the PML alpha", both with the units
``2 epsilon_0 / Delta t`` (the fields of ``tidy3d.PMLParams``). With it 10 to 20 layers behind a silicon
waveguide send back what the archived runs of a published example report, within 1 dB on average and with
the deepest zero, -109 dB, in its place; the reflection at any angle is held against the exact solution in
tests/test_pml_strength.py. The layers of Tidy3D's *mode solver* are another thing: their sigma goes with
the speed of the wave over the size of the cell (openem/waveguide.py does the same), which is 3.5 times
weaker where all cells are alike and up to 12 times in usual grids, and would send back 0.1 to 0.2 of the
amplitude at 80 degrees from 12 layers.

Two limits keep the layers absorbing where these units alone would not: :data:`LOSS_MOST` and
:data:`ALPHA_MOST`. ``StablePML`` is weaker on purpose: :data:`LOSS_STABLE`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

#: SI constants. These are exactly equal to tidy3d.constants once converted; tests/test_cpml.py
#: locks that. tidy3d works in um, so EPSILON_0[F/um] * 1e6 is the EPSILON_0[F/m] used here.
EPSILON_0 = 8.8541878128e-12       # F/m
MU_0 = 1.25663706212e-6            # H/m
ETA_0 = 376.7303136668535          # ohm, independent of the unit system
C_0 = 299792458.0                  # m/s

Side = Literal["lo", "hi"]

#: The largest loss of a cell in the layers, ``sigma dl / (EPSILON_0 C_0 speed)``, that of sigma in the last.
#:
#: The unit ``2 EPSILON_0 / dt`` follows the smallest cell of the whole grid, and a thin wire somewhere makes
#: the layers as strong as if their own cells were as small: the preset 1.5 gives the last layer a loss of 5
#: where all cells are alike, but of 520 behind cells 100 times the smallest. What a wave loses within one
#: cell it is not led through but sent back by, so waves head on want less of it. Waves that graze the layers
#: want more. The limit is the one with the smallest worst case for the usual 12 layers. In dB, the most that
#: comes back at 0 to 80 degrees, with 10 to 1000 cells to a wavelength and the cells at the edge 3, 10 and 30
#: times the smallest (exact solution, tests/test_pml_strength.py):
#:
#:     limit           5     8    10    11    12    15    20    30
#:     8 layers      -30   -48   -59   -63   -62   -57   -54   -48
#:     12 layers     -45   -71   -81   -81   -81   -81   -74   -71
#:     24 layers     -90  -103  -101  -100  -100   -98   -95   -92
#:
#: One number does for all sizes of the cells: the best one is nearly the same behind cells 10 and 30 times
#: the smallest. Fields that only decay towards the layers, as those beside a strip on a board, come back less
#: the lower the limit is.
LOSS_MOST = 11.0

#: The loss of a cell of ``StablePML`` for each unit of its ``sigma_max``, in place of the unit above.
#:
#: These layers are there for structures whose waves a matched layer makes grow, as a thin film of metal
#: that runs into it, and there it is the strength that does it: behind a film of gold of 50 nm, one cell
#: thick and 30 cells to a wavelength, the preset stays quiet over 40,000 steps with 1 and grows with 1.5, 2
#: and 2.5, whatever alpha is. The unit above would be 3.5 where all cells are alike. The price is paid at
#: grazing angles: 40 layers send back -77 dB at 60 degrees from the normal and -27 dB at 80.
LOSS_STABLE = 1.0

#: The largest alpha, in units of the angular frequency of the source times ``EPSILON_0``.
#:
#: Where alpha is not small against that, the layers stop absorbing. The preset of ``StablePML``, 0.9 times
#: ``2 EPSILON_0 / dt``, is ten times as much at 20 cells per wavelength: its 40 layers would send back .49 of
#: the amplitude at normal incidence, with the limit 5e-7. With several sources the lowest of their central
#: frequencies counts; without any there is no limit.
ALPHA_MOST = 0.5


@dataclass(frozen=True)
class PMLParams:
    """Tidy3D's ``PMLParams``, submitted with simulation.json.

    The defaults here are ``td.PML``'s own presets.
    """

    num_layers: int
    sigma_min: float = 0.0
    sigma_max: float = 1.5
    sigma_order: int = 3
    kappa_min: float = 1.0
    kappa_max: float = 3.0
    kappa_order: int = 3
    alpha_min: float = 0.0
    alpha_max: float = 0.0
    alpha_order: int = 1


def steps(n_pml: int, side: Side, at: Literal["E", "H"]) -> np.ndarray:
    """Normalized depth ``step = x/d`` per layer, ordered by increasing global cell index.

    Reproduces the values from tidy3d's ``create_sfactor_f`` (H positions, forward difference) and
    ``create_sfactor_b`` (E positions, backward difference).

    The E side is **asymmetric** between min and max: at the min end the outermost layer has
    step=1.0, at the max end the innermost has step=0. That falls out of the backward difference
    being off by half a cell. Tidy3D writes it that way, so we copy it rather than correct it.

    Returns:
        ``(n_pml,)``. ``side="lo"`` maps to global indices 0..n-1, ``"hi"`` to N-n..N-1.
    """
    n = n_pml
    if n <= 0:
        return np.zeros(0)
    i = np.arange(n, dtype=np.float64)
    if side == "lo":
        # min end: depth grows from the inside out, hence (n - i)
        return (n - i) / n if at == "E" else (n - i - 0.5) / n
    # max end: j = i - (N - n) runs 0..n-1, and depth grows with j
    return i / n if at == "E" else (i + 0.5) / n


def units(params: PMLParams, dl: float, dt: float, avg_speed: float = 1.0,
          omega: float | None = None, stable: bool = False) -> tuple[float, float]:
    """What ``sigma_max`` and ``alpha_max`` are multiplied by, in S/m: ``2 EPSILON_0 / dt``, or less where
    one of the two limits is reached and in the layers of a ``StablePML`` (``stable``).

    Args:
        dl: the size of the cells across the layers, in metres (one value for all layers).
        avg_speed: the speed of the wave in the layers over ``C_0``, i.e. ``1/n``.
        omega: the lowest angular frequency of the sources; None, without any, leaves alpha without a limit.
    """
    of_sigma = of_alpha = 2.0 * EPSILON_0 / dt
    if params.sigma_max > 0.0:
        of_sigma = min(of_sigma, LOSS_MOST * avg_speed / (ETA_0 * dl) / params.sigma_max)
    if stable:
        of_sigma = min(of_sigma, LOSS_STABLE * avg_speed / (ETA_0 * dl))
    largest = max(params.alpha_min, params.alpha_max)
    if omega is not None and largest > 0.0:
        of_alpha = min(of_alpha, ALPHA_MOST * omega * EPSILON_0 / largest)
    return of_sigma, of_alpha


def profile(
    params: PMLParams,
    side: Side,
    at: Literal["E", "H"],
    of_sigma: float,
    of_alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(sigma, kappa, alpha)`` of each layer, ``(num_layers,)`` each, sigma and alpha in S/m, at the
    places of ``"E"`` or ``"H"``, half a cell apart. The last two arguments are the units of sigma and
    alpha, in S/m: in a simulation those of :func:`units`, in the mode solver the speed of the wave over
    ``ETA_0`` and the cell."""
    if params.sigma_min:
        raise NotImplementedError(
            f"sigma_min={params.sigma_min} is not 0: a PML whose sigma does not start from 0 reflects at its "
            "first layer, and only a sigma that starts from 0 is offered")
    s = steps(params.num_layers, side, at)
    sigma = params.sigma_max * of_sigma * s**params.sigma_order
    kappa = params.kappa_min + (params.kappa_max - params.kappa_min) * s**params.kappa_order
    alpha = of_alpha * (params.alpha_min + (params.alpha_max - params.alpha_min) * s**params.alpha_order)
    return sigma, kappa, alpha


def recursion_coeffs(
    sigma: np.ndarray, kappa: np.ndarray, alpha: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Recursion coefficients ``(a, b)`` for psi: ``psi_new = b*psi + a*d_field``.

    Layers with ``sigma=0`` get ``a=0``, not nan.
    """
    b = np.exp(-dt / EPSILON_0 * (sigma / kappa + alpha))
    denom = sigma + alpha * kappa
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (b - 1.0) * sigma / denom / kappa
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), b


@dataclass(frozen=True)
class PMLCoeffs:
    """Every coefficient for one PML face, ready to hand to a kernel.

    All arrays have length ``num_layers``. ``inv_kappa`` stores the reciprocal so the kernel only
    ever multiplies.
    """

    a_E: np.ndarray
    b_E: np.ndarray
    inv_kappa_E: np.ndarray
    a_H: np.ndarray
    b_H: np.ndarray
    inv_kappa_H: np.ndarray

    @property
    def num_layers(self) -> int:
        return self.a_E.size


def graded(params: PMLParams, side: Side, dt: float, of_sigma: float, of_alpha: float) -> PMLCoeffs:
    """The coefficients of one face from its profile, in the given units of sigma and alpha.

    Every coefficient is computed on the Python side, which is why the kernel contains no ``powf``
    and no boundary branches.
    """
    out = {}
    for at in ("E", "H"):
        sigma, kappa, alpha = profile(params, side, at, of_sigma, of_alpha)  # type: ignore[arg-type]
        a, b = recursion_coeffs(sigma, kappa, alpha, dt)
        out[f"a_{at}"] = a
        out[f"b_{at}"] = b
        out[f"inv_kappa_{at}"] = 1.0 / kappa
    return PMLCoeffs(**out)  # type: ignore[arg-type]


def build(params: PMLParams, dl: float, side: Side, dt: float, avg_speed: float = 1.0,
          omega: float | None = None, stable: bool = False) -> PMLCoeffs:
    """The same in the documented units (:func:`units`)."""
    return graded(params, side, dt, *units(params, dl, dt, avg_speed, omega, stable))
