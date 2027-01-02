# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Early shutoff tests. Three quantities; the run stops as soon as any one of them is met.

- :class:`FieldDecay`        instantaneous Σ V·|E|², Tidy3D's convention, used to reproduce its
                             stopping step
- :class:`EnergyDecay`       total energy including H; its envelope does not oscillate at 2ω,
                             and the decay constant tau is fitted from it
- :class:`PhasorConvergence` extrapolates "how much is still going to change" in every flux from
                             tau and stops once that is below the target tolerance; only where
                             fluxes are all that the run is for (:func:`only_fluxes`)

In a scene with inductors or capacitors as lumped elements the first two also count what the poles
of the media hold (:func:`pole_weights`), and the first one weights ``|E|^2`` with the permittivity:
the energy comes back out of the elements long after the field around them has gone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from openem.flux import monitor_flux


@dataclass
class FieldDecay:
    """Instantaneous ``Σ V_cell·|E|²`` over its **historical** maximum (docs/architecture.md
    §4.1).

    Four things that are easy to get wrong: use |E|², not |E|; sum over the whole domain
    instead of taking the largest cell; take the maximum over time in the denominator; include
    the PML. No ε factor, and H is not included.
    """

    threshold: float
    peak: float = 0.0
    ratio: float = float("nan")
    history: list[tuple[int, float]] = field(default_factory=list)

    def look(self, step: int, metric: float) -> None:
        """Take a value between two checks into the maximum."""
        self.peak = max(self.peak, metric)

    def update(self, step: int, metric: float) -> bool:
        self.peak = max(self.peak, metric)
        self.ratio = metric / self.peak if self.peak > 0 else 0.0
        self.history.append((step, self.ratio))
        return self.peak > 0 and self.ratio < self.threshold

    @property
    def deepest(self) -> tuple[int, float]:
        """The deepest check, ``(step, ratio)``, used to say how far it was from firing."""
        if not self.history:
            return (0, float("nan"))
        i = int(np.argmin([r for _, r in self.history]))
        return self.history[i]


@dataclass
class EnergyDecay:
    """Total electromagnetic energy ``½(ε₀ε|E|² + μ₀|H|²)`` over its historical maximum.

    Because H is included, it does not oscillate at 2ω on a resonant mode: it is an envelope
    and does not depend on the sampling phase. The quantity comes from FDTDX's
    ``EnergyThresholdCondition``, and taking the ratio comes from Tidy3D.
    """

    threshold: float
    peak: float = 0.0
    ratio: float = float("nan")
    history: list[tuple[int, float]] = field(default_factory=list)
    #: Absolute total energy ``(step, energy)``, which the divergence guard on the assembly side
    #: needs (the ratio loses the fact that it grew back after the source stopped)
    abs_history: list[tuple[int, float]] = field(default_factory=list)

    def look(self, step: int, energy: float) -> None:
        """Take a value between two checks into the maximum and into the trace."""
        self.abs_history.append((step, float(energy)))
        self.peak = max(self.peak, energy)

    def update(self, step: int, energy: float) -> bool:
        self.abs_history.append((step, float(energy)))
        self.peak = max(self.peak, energy)
        self.ratio = energy / self.peak if self.peak > 0 else 0.0
        self.history.append((step, self.ratio))
        return self.peak > 0 and self.ratio < self.threshold

    @property
    def tau(self) -> float:
        """Decay time constant (in steps): a linear fit of ``ln(ratio)`` over the second half.

        Returns ``inf`` when the decay is extremely slow or the energy is still growing, which
        means "nowhere near converged".
        """
        h = self.history
        if len(h) < 8:
            return float("inf")
        arr = np.asarray(h[len(h) // 2 :], dtype=np.float64)
        s, r = arr[:, 0], arr[:, 1]
        good = r > 0
        if good.sum() < 4:
            return float("inf")
        slope = np.polyfit(s[good], np.log(r[good]), 1)[0]
        if slope >= 0 or not np.isfinite(slope):
            return float("inf")
        return float(-1.0 / slope)


@dataclass
class PhasorConvergence:
    """Stop once the flux estimate stops moving: watch the observable directly, not the field
    decay.

    What is tested is the **extrapolated remaining change**, not the change per window::

        remaining ≈ relative change per window * tau / window length

    The per-window change cannot be used directly: it accumulates coherently, and a few hundred
    windows add up to far more than a single window's worth (measured). At high Q, tau is
    enormous -> the extrapolated value is large -> it correctly reports that the run has not
    converged.

    Nothing has settled while a wave is still on its way to a monitor, however still the others
    are: a monitor that it has not reached reads exactly nothing, window after window. So the test
    also needs the energy that still moves, which may all pass a monitor yet, to be below ``tol`` of
    the peak. What moves has as much magnetic as electric energy; the field of the charges that a
    source leaves behind stays for ever, and has one of the two only.

    Every flux is measured against its own largest value over the frequencies, so that a weak one is
    as settled as a strong one. One that is nothing but rounding would never be: below ``floor`` of the
    largest flux through a plane it does not count.

    Attributes:
        tol: threshold on the remaining relative change; defaults to our target tolerance 1e-3.
        patience: how many times in a row it has to hold, to stop a false trigger at an
            inflection point.
        window_steps: the check interval, needed by the extrapolation.
    """

    tol: float = 1e-3
    patience: int = 3
    floor: float = 1e-6
    #: Length of the check window (steps); the extrapolation uses it to turn "change per window"
    #: into "total remaining change"
    window_steps: int = 400
    _prev: list | None = None
    streak: int = 0
    #: The extrapolated **remaining** relative change; this is what the test looks at
    rel: float = float("inf")
    #: Relative change within the most recent window, for diagnostics
    per_window: float = float("inf")
    history: list[tuple[int, float]] = field(default_factory=list)

    def update(self, step: int, flux, decay_tau: float | None = None,
               left: float = 0.0, largest: float = 0.0) -> bool:
        """``flux`` is a list of fluxes, each an array over its frequencies, or a single one. ``decay_tau``
        comes from :class:`EnergyDecay.tau`; given one, the test extrapolates, otherwise it falls back to
        the per-window change. ``left`` is the energy that still moves over the peak of the energy, and
        ``largest`` the largest flux through a plane, where that is not one of ``flux``."""
        cur = [np.asarray(v, dtype=np.float64) for v in (flux if isinstance(flux, list) else [flux])]
        if self._prev is None:
            self._prev = cur
            return False
        sizes = [float(np.max(np.abs(v))) for v in cur]
        least = self.floor * max(largest, *sizes)
        per_window = max(float(np.max(np.abs(a - b))) / max(size, least) for a, b, size in
                         zip(cur, self._prev, sizes)) if least > 0 else float("inf")
        self._prev = cur
        self.per_window = per_window
        # Extrapolation: remaining contribution ~ change per window * (tau / window length).
        # When tau is enormous (a high-Q resonance) the extrapolated value is enormous too,
        # which correctly says that this run has not actually converged.
        if decay_tau is not None and np.isfinite(decay_tau) and decay_tau > 0:
            self.rel = per_window * decay_tau / max(self.window_steps, 1)
        else:
            self.rel = per_window
        self.history.append((step, self.rel))
        self.streak = self.streak + 1 if self.rel < self.tol and left < self.tol else 0
        return self.streak >= self.patience


#: With this many times the largest energy that it had while the sources were on, a run has diverged: without
#: a source the energy can only fall, and what the layers send back is a ten-thousandth of it.
GROWTH = 1e3

#: A field has not decayed while the energy, and the field at one of the last checks, are this many times what
#: the shutoff asks for.
SWING = 3.0

#: What is left of the energy when the fields, which have single precision, hold nothing but rounding.
ROUNDING = 1e-13


@dataclass
class Policy:
    """The three tests combined: any one of them firing stops the run, and ``reason`` records
    which one did.

    Each can be turned off by passing ``None``. ``interval`` is the check interval, which is
    400 steps in Tidy3D.
    """

    field_decay: FieldDecay | None = None
    energy_decay: EnergyDecay | None = None
    phasor: PhasorConvergence | None = None
    interval: int = 400
    #: The step at which the last monitor begins to record. What it gets is what has not decayed by then: the
    #: run goes on that far, and the decay counts from there.
    begin: int = 0
    reason: str = ""
    #: The energy that still moves over the peak of the energy, at every check
    moving: list[float] = field(default_factory=list)
    #: The energy over its peak when the last monitor began to record
    start: float = 1.0
    #: The largest energy while the sources were on, once they are off
    fed: float | None = None

    def look(self, step: int, e2_weighted: float, energy: float) -> None:
        """Take the energies at a step between two checks into the maxima, and decide nothing."""
        if self.field_decay is not None:
            self.field_decay.look(step, e2_weighted)
        if self.energy_decay is not None:
            self.energy_decay.look(step, energy)

    def check(
        self, step: int, e2_weighted: float, energy: float, flux, magnetic: float | None = None,
        largest: float = 0.0
    ) -> bool:
        """Return whether the run should stop. ``reason`` records which test fired.

        ``magnetic`` is the part of ``energy`` in the magnetic field. Without it all the energy counts
        as moving.

        ``flux`` and ``largest`` are those of :meth:`PhasorConvergence.update`. Without any the test is
        skipped: a scene that has other monitors relies on the field and energy tests.
        """
        if 0 < self.begin <= step:
            self.begin = 0
            if self.energy_decay is not None and self.energy_decay.peak > 0:
                self.start = max(energy / max(energy, self.energy_decay.peak), ROUNDING)
            for test in (self.field_decay, self.energy_decay):
                if test is not None and test.threshold > 0:
                    test.threshold = max(test.threshold * self.start, ROUNDING)
        fired = []
        gone = self.field_decay is not None and self.field_decay.update(step, e2_weighted)
        if self.energy_decay is not None and self.energy_decay.update(step, energy):
            fired.append(f"energy_decay<{self.energy_decay.threshold:g}")
        if gone and not self._swings():
            fired.insert(0, f"field_decay<{self.field_decay.threshold:g}")
        tau, left = None, 0.0
        if self.energy_decay is not None:
            tau, left = self.energy_decay.tau, self.energy_decay.ratio
            if magnetic is not None and self.energy_decay.peak > 0:
                left = 2.0 * min(magnetic, energy - magnetic) / self.energy_decay.peak
            self.moving.append(left)
        if (self.phasor is not None and len(flux) > 0
                and self.phasor.update(step, flux, decay_tau=tau, left=left / self.start, largest=largest)):
            fired.append(
                f"phasor_converged(remaining≈{self.phasor.rel:.2e}<{self.phasor.tol:g}"
                f" x{self.phasor.patience})"
            )
        if fired and not self.begin:
            self.reason = " + ".join(fired)
            return True
        return False

    def _swings(self) -> bool:
        """Whether the electric field is small only for the moment: that of a resonance is nothing twice in
        a period, when all its energy is in the magnetic field. Then the energy is still there, and the
        electric field was larger at one of the last checks."""
        if self.energy_decay is None:
            return False
        much = SWING * self.field_decay.threshold
        return self.energy_decay.ratio > much and max(r for _, r in self.field_decay.history[-4:]) > much

    def ran_away(self, energy: float, source_end: int) -> bool:
        """Return whether the run has diverged by the check just made, and say so in ``reason``: ``energy`` is
        not a number any more, or :data:`GROWTH` times its largest while the sources were on. Steps after that
        give no result, so the run ends at once, whatever waits for its end."""
        seen = [] if self.energy_decay is None else self.energy_decay.abs_history
        if self.fed is None and len(seen) > 3 and seen[-1][0] > source_end:
            # The first values are of a field that has hardly begun: three of them are taken in any case
            first = max(sum(step <= source_end for step, _ in seen), 3)
            self.fed = max(value for _, value in seen[:first])
        if not np.isfinite(energy):
            self.reason = "diverged: the energy of the field is not finite"
        elif self.fed and energy >= GROWTH * self.fed:
            self.reason = f"diverged: {energy / self.fed:.1e} times the largest energy of the time with a source"
        else:
            return False
        return True

    def left(self, source_end: int) -> float:
        """How much of its largest energy still moved when the run ended: the most of the last four checks,
        since a standing wave has all of it in one of its two fields twice in a period. It is nan where the
        largest is not known: with fewer than four values while the source was on, the pulse can have gone
        by between two of them. It is nan as well where the run ended before its first check."""
        seen = [] if self.energy_decay is None else self.energy_decay.abs_history
        known = self.moving and sum(step <= source_end for step, _ in seen) >= 4
        return max(self.moving[-4:]) if known else float("nan")

    def summary(self) -> str:
        parts = []
        if self.field_decay is not None:
            s, r = self.field_decay.deepest
            parts.append(
                f"field_decay now {self.field_decay.ratio:.3e}, deepest {r:.3e}@{s}"
            )
        if self.energy_decay is not None:
            parts.append(f"energy_decay now {self.energy_decay.ratio:.3e}")
        if self.phasor is not None:
            parts.append(
                f"phasor per window {self.phasor.per_window:.3e}, extrapolated remaining "
                f"{self.phasor.rel:.3e}"
            )
        return "; ".join(parts)


def default_policy(tidy3d_shutoff: float, interval: int = 400, begin: int = 0) -> Policy:
    """Production default: all three on, the thresholds taken from Tidy3D's shutoff and the
    phasor tolerance set to 1e-3. Who asks for a shutoff below that of a simulation that names none wants
    more than that, and the tolerance goes down with the field that is left, the root of the energy.

    A shutoff of 0 asks for the whole run time, as it does in Tidy3D. The first two tests can
    then never fire (they still record the decay), and the third is left out."""
    return Policy(
        field_decay=FieldDecay(threshold=tidy3d_shutoff),
        energy_decay=EnergyDecay(threshold=tidy3d_shutoff),
        phasor=(PhasorConvergence(tol=1e-3 * min(1.0, (tidy3d_shutoff / LEFT) ** 0.5), patience=3,
                                  window_steps=interval) if tidy3d_shutoff > 0 else None),
        interval=interval, begin=begin,
    )


def only_fluxes(sc) -> bool:
    """Whether fluxes at frequencies are all that a run records. How far anything else has settled they
    do not tell: a field, the amplitude of a mode or a signal in time then goes by the decay alone."""
    return bool(sc.flux_monitors) and not any((
        sc.field_monitors, sc.field_time_monitors, sc.flux_time_monitors, sc.mode_time_monitors,
        sc.carrier_time_monitors))


def begin_of_records(sc) -> int:
    """The step at which the last monitor at frequencies begins to record, 0 where none waits."""
    starts = [m.apodization[0] for m in (*sc.flux_monitors, *sc.field_monitors) if m.apodization is not None]
    return max([int(np.ceil(t / sc.dt)) for t in starts if t is not None] + [0])


def fluxes(sc, phasors) -> tuple[list[np.ndarray], float]:
    """What the flux monitors give, each ``(nf,)``, and the largest flux through a plane. ``phasors`` gives the
    fields on a :class:`openem.model.FluxMonitor` for its name, on the host or on the GPU; they are asked for
    one plane after the other, since with many frequencies they are large.

    The sides of a box count as the one number that they are for the user, which is often the small
    difference of large ones. Each frequency is divided by the power of the source there; a factor that is
    the same for all of them does not matter here."""
    of_box = {face: box.name for box in sc.box_flux_monitors for face in box.face_names}
    out: dict = {}
    largest = 0.0
    for m in sc.flux_monitors:
        through = np.asarray(monitor_flux(phasors(m.name), sc.grid, m, quiet=True), dtype=np.float64)
        value = m.normal_dir * through / np.maximum(np.abs(m.source_spectrum) ** 2, 1e-300)
        largest = max(largest, float(np.max(np.abs(value))))
        name = of_box.get(m.name, m.name)
        out[name] = out.get(name, 0.0) + value
    return list(out.values()), largest


def pole_weights(am1: np.ndarray, b: np.ndarray, volume: np.ndarray, steps: int) -> np.ndarray:
    """What the poles of a medium hold, in the terms of the sum ``eps |E|^2 V`` of the field: the
    weight of the ``|p|^2`` of every pole (:class:`openem.model.Dispersion`) in a run of ``steps``.

    A pole at ``a`` with the residue ``c`` follows ``dp/dt = a p + c E``, and p and its conjugate
    are the polarization. They carry the current of a branch ``x = p / c`` whose conductivity is
    ``eps0 c a / (s - a)``, and such a branch holds ``eps0 |c a| |x|^2 / 2`` per volume: for a series
    of L and C it is their ``L I^2 / 2 + C V^2 / 2``, for an inductor ``L I^2 / 2``. The two of a pair
    together are ``eps0 |a / c| |p|^2``, and ``|a / c| = |A - 1| / (2 |B|)`` with the coefficients of a
    step.

    A pole that does not get through a radian in the whole run is left out: what it holds is a steady
    current, as that of an inductor between two conductors, which would never end."""
    size, rate = np.abs(b), np.abs(am1)
    moves = (size > 0) & (rate * steps > 1)
    return np.divide(rate, size, out=np.zeros(size.shape), where=moves) * volume


#: With this part of its largest energy still in the domain, or more, a run has not been long enough: a field
#: of a three hundredth of the largest one. It is also the shutoff that a simulation has by default.
LEFT = 1e-5


class Unfinished(UserWarning):
    """The time of a run was up before its field had decayed."""


def unfinished_note(left: float, entry: str = "run_time") -> str:
    """What to say of a run that had the part ``left`` of its largest energy when its time was up. ``entry``
    is what its author has to raise."""
    return (f"the time was up before the field had decayed: {left:.2g} of its largest energy was still there, "
            f"and the results at a frequency lack what it would have added. Raise {entry}")


#: Once the source envelope drops below this fraction of its peak, injection counts as over.
SOURCE_TAIL = 1e-3


def waveforms(sc) -> list[np.ndarray]:
    """What every source of the scene sends out at the whole steps."""
    return [np.asarray(w) for w in (
        [s.waveform.amp_int for s in sc.sources] + [d.waveform.amp_int for d in sc.dipoles]
        + [t.waveform.amp_int for t in sc.tfsf_sources] + [m.amp_e for m in sc.mode_sources])]


def source_end_step(sc) -> int:
    """The step by which every source in the scene has finished injecting. **Early shutoff must
    never fire before this.**

    The test "the field has decayed to 1e-6 of its peak" is **meaningless** while a source is
    still injecting: the source has a small but non-zero turn-on value at t=0, and that
    broadband transient shoots up a peak of its own and is then absorbed by the PML while the
    real pulse has not arrived yet, so the ratio slides downhill all through the ramp-up.
    Measured on DielectricMetasurfaceAbsorber, the ``Σ|E|²`` ratio was down to 0.31 at step
    5200 while the peak of the source envelope is at step 83,400.

    The test uses the **waveform tables that have already been sampled** and does not re-parse
    the source parameters: those tables are the very ones used for the injection, so they
    cannot disagree with what is actually injected.
    """
    end = 0
    for w in waveforms(sc):
        a = np.abs(w)
        peak = float(a.max())
        if peak <= 0:
            continue
        live = np.flatnonzero(a > SOURCE_TAIL * peak)
        if live.size:
            end = max(end, int(live[-1]))
    return end


def looks(step: int, source_end: int, interval: int) -> bool:
    """Whether to look for the peak of the energies at ``step``, between two checks: eight times while the
    sources inject, where the checks are farther apart than that.

    The field of a pulse that is over before the first check has left by then. The little that stays would be
    taken for the peak, and the run would never end by itself."""
    return step <= source_end < 8 * interval and step % max(1, -(-source_end // 8)) == 0
