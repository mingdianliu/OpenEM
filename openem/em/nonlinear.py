# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Media whose polarization has a part that grows with the field.

A :class:`NonlinearSpec` lists the models of a medium; what they add is summed. Every component of
the field acts on itself alone. How they enter the time step is in :mod:`openem.scene.nonlinear`.
The strength of the fields matters here, so the ``amplitude`` of the source does as well: a mode
source or a beam of amplitude ``a`` carries ``a^2`` watts at the crest of its pulse.
"""

from __future__ import annotations

from openem.em.base import (Component, complex_number, component, entry, finite, instance,
                            integer, not_negative, optional, positive, several)


def _index(value):
    out = complex_number(value)
    if out.real < 1:
        raise ValueError(f"must have a real part of at least 1, not {value!r}")
    return out


@component
class NonlinearModel(Component):
    """Any nonlinear model."""


@component
class SecondOrderSusceptibility(NonlinearModel):
    """``P = eps0 chi2 E^2``, with ``chi2`` in um/V: what doubles the frequency of a wave. In terms of the
    coefficient ``d`` it is ``2 d``. The sign of ``chi2`` is that along the positive axes. A crystal that
    responds along one axis only is an ``AnisotropicMedium`` with this model in one of its three media."""

    chi2: float = entry(finite, 0.0)


@component
class NonlinearSusceptibility(NonlinearModel):
    """``P = eps0 chi3 |E|^2 E``, with ``chi3`` in um^2/V^2."""

    chi3: float = entry(finite, 0.0)


@component
class KerrNonlinearity(NonlinearModel):
    """An index ``n0 + n2 I`` that grows with the intensity ``I`` of a wave; ``n2`` in um^2/W.
    ``n0`` is by default the index of the medium at the central frequency of the sources."""

    n2: float = entry(finite, 0.0)
    n0: complex | None = entry(optional(_index), None)


@component
class TwoPhotonAbsorption(NonlinearModel):
    """A wave of the intensity ``I`` loses ``beta I^2`` per length (``beta`` in um/W), two photons
    at a time. Each pair leaves an electron and a hole, which live for ``tau`` seconds; the density
    ``N`` (1/um^3) of these carriers absorbs ``sigma N`` per length (``sigma`` in um^2) and changes
    the index by ``c_e N^e_e + c_h N^e_h``. ``freq0`` (Hz) sets the energy of a photon and ``n0``
    the index; both are by default those of the central frequency of the sources."""

    beta: float = entry(not_negative, 0.0)
    tau: float = entry(not_negative, 0.0)
    sigma: float = entry(not_negative, 0.0)
    e_e: float = entry(not_negative, 1.0)
    e_h: float = entry(not_negative, 1.0)
    c_e: float = entry(finite, 0.0)
    c_h: float = entry(finite, 0.0)
    n0: complex | None = entry(optional(_index), None)
    freq0: float | None = entry(optional(positive), None)


@component
class NonlinearSpec(Component):
    """The nonlinear models of a medium. ``num_iters`` is there for compatibility: the solver
    solves the equation of a cell until it holds."""

    models: tuple = entry(several(instance("SecondOrderSusceptibility", "NonlinearSusceptibility",
                                           "KerrNonlinearity", "TwoPhotonAbsorption")), ())
    num_iters: int = entry(integer(1), 5)
