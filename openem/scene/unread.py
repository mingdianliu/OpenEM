# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Settings of a simulation that the solver does not act on.

The rest of the scene code reads the fields it knows. A setting it does not know would otherwise
pass without a word, and the run would answer a different question than the one that was asked.
So every such setting is listed here: one that changes the physics is refused, and one that only
changes how finely a number is worked out is reported once.
"""

from __future__ import annotations

from openem.scene.kinds import is_a, is_own, name_of

_SAID: set[str] = set()


def note(text: str) -> None:
    """Print a remark about how a simulation is read, once per process."""
    if text not in _SAID:
        _SAID.add(text)
        print(f"[openem] {text}", flush=True)


def check(sim) -> None:
    """Refuse the settings of ``sim`` that would be ignored although they change its physics, and
    report the ones that only change its numerics.

    Raises:
        NotImplementedError: naming every setting that is not supported.
    """
    if is_own(sim):                 # an object of OpenEM has no setting that is not read
        return
    refused = _of_metals(sim)
    if refused:
        raise NotImplementedError("not supported yet: " + "; ".join(refused))
    _report(sim)


def _of_metals(sim) -> list[str]:
    """A lossy metal is a conductor with a surface impedance here, whatever ``subpixel`` says."""
    scheme = getattr(sim.subpixel, "lossy_metal", None)
    if scheme is None or name_of(scheme) == "SurfaceImpedance":
        return []
    if not any(name_of(st.medium) == "LossyMetalMedium" and not st.medium.penetrable
               for st in sim.structures):
        return []
    return [f"SubpixelSpec.lossy_metal={name_of(scheme)} with a LossyMetalMedium (only "
            "SurfaceImpedance; penetrable=True makes it an ordinary conductive medium)"]


def _report(sim) -> None:
    if getattr(sim, "precision", "hybrid") == "double":
        note("precision='double' is not used: fields are kept in single precision")
    for obj in (*sim.sources, *sim.monitors):
        if getattr(obj, "use_colocated_integration", True) is False:
            note("use_colocated_integration=False is not used: powers are integrated from fields "
                 "brought to common points")
            break
    sides = [side for axis in "xyz" for side in (getattr(sim.boundary_spec, axis).minus,
                                                 getattr(sim.boundary_spec, axis).plus)]
    sides += [part.boundary_spec for part in getattr(sim, "internal_absorbers", None) or ()]
    if any(is_a(getattr(side, "freq_spec", None), "BroadbandModeABCSpec") for side in sides):
        note("fit_param of a BroadbandModeABCSpec is not used: one resonance follows the index of "
             "the mode")
    if type(getattr(sim.subpixel, "pec", None)).__name__ == "HeuristicPECStaircasing":
        note("SubpixelSpec.pec=HeuristicPECStaircasing is taken as Staircasing: a field component is "
             "in a perfect conductor where its position is")
    smoothing = getattr(sim, "low_freq_smoothing", None)
    if smoothing is not None and any(
            is_a(m, "AbstractModeMonitor") and m.name in smoothing.monitors for m in sim.monitors):
        note("low_freq_smoothing is not used: mode amplitudes are the computed ones at every "
             "frequency")

