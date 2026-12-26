# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Throughput of FDTDX on the problems of :mod:`cases`.

    python benchmarks/run_fdtdx.py --out fdtdx.jsonl [--cases pml,monitors] [--sizes 100,200]
                                   [--repeats 5] [--seconds 4]

FDTDX (https://github.com/ymahlau/fdtdx) is an open-source FDTD solver written in JAX. Each case
is built from FDTDX's own objects: its point dipole, its CPML, its sphere, its Lorentz pole and
its phasor detectors, on a uniform grid in single precision. The number of steps is part of the
compiled program, so every case and size is compiled twice: once for a short pilot that tells how
many steps fill ``--seconds``, once for the timed program. The compiled program is called once
without timing and then ``--repeats`` times with timing; a call ends when the fields and the
detector states are back on the host side of the device queue (``block_until_ready``).

The phasor detectors accumulate at every time step (``dft_subsample=1``), as OpenEM does. With
``--dft-subsample auto`` FDTDX picks its own stride.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import cases  # noqa: E402

COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def build(case: str, n: int, steps: int, dft_subsample):
    """The placed objects, arrays and configuration of one case with ``n**3`` cells."""
    import fdtdx
    import jax
    import jax.numpy as jnp

    c = cases.CASES[case]
    grid = fdtdx.UniformGrid(spacing=cases.CELL)
    probe = fdtdx.SimulationConfig(time=1e-15, grid=grid, dtype=jnp.float32)
    dt = cases.CELL * probe.courant_factor / (cases.C0 * math.sqrt(3.0))
    config = fdtdx.SimulationConfig(time=steps * dt, grid=grid, dtype=jnp.float32)

    vacuum = fdtdx.Material(permittivity=1.0)
    volume = fdtdx.SimulationVolume(partial_grid_shape=(n, n, n), material=vacuum)
    objects, constraints = [volume], []
    edge = fdtdx.BoundaryConfig.from_uniform_bound(
        thickness=cases.PML, boundary_type="pml" if c["pml"] else "pec")
    walls, placed = fdtdx.boundary_objects_from_config(edge, volume)
    objects.extend(walls.values())
    constraints.extend(placed)

    centre = fdtdx.WaveCharacter(frequency=cases.F0)
    dipole = fdtdx.PointDipoleSource(
        name="dipole", partial_grid_shape=(1, 1, 1), wave_character=centre, polarization=2,
        temporal_profile=fdtdx.GaussianPulseProfile(
            spectral_width=fdtdx.WaveCharacter(frequency=cases.FWIDTH), center_wave=centre))
    objects.append(dipole)
    constraints.append(dipole.place_at_center(volume))

    if c["sphere"]:
        sphere = fdtdx.Sphere(
            name="sphere", radius=cases.SPHERE_RADIUS * n * cases.CELL, material_name="solid",
            materials={"vacuum": vacuum, "solid": fdtdx.Material(permittivity=cases.SPHERE_EPS)})
        objects.append(sphere)
        constraints.append(sphere.place_at_center(volume))
    if c["lorentz"]:
        side = int(round(cases.BLOCK_SIDE * n))
        # FDTDX: chi = d_eps w0^2 / (w0^2 - w^2 - i g w), angular; cases.py: damping per 2 f gamma
        pole = fdtdx.LorentzPole(resonance_frequency=2 * math.pi * cases.LORENTZ_F,
                                 damping=4 * math.pi * cases.LORENTZ_GAMMA,
                                 delta_epsilon=cases.LORENTZ_DELTA_EPS)
        block = fdtdx.UniformMaterialObject(
            name="block", partial_grid_shape=(side, side, side),
            material=fdtdx.Material(permittivity=cases.LORENTZ_EPS_INF,
                                    dispersion=fdtdx.DispersionModel(poles=(pole,))))
        objects.append(block)
        constraints.append(block.place_at_center(volume))
    if c["monitors"]:
        inner = n - 2 * cases.PML
        waves = tuple(fdtdx.WaveCharacter(frequency=float(f)) for f in cases.monitor_frequencies())
        for axis, name in enumerate("xyz"):
            shape = [inner] * 3
            shape[axis] = 1
            plane = fdtdx.PhasorDetector(
                name=f"plane_{name}", partial_grid_shape=tuple(shape), wave_characters=waves,
                components=COMPONENTS, exact_interpolation=False, scaling_mode="pulse",
                plot=False, dft_subsample=dft_subsample)
            objects.append(plane)
            constraints.append(plane.place_at_center(volume))

    key = jax.random.PRNGKey(0)
    container, arrays, params, config, _ = fdtdx.place_objects(
        object_list=objects, config=config, constraints=constraints, key=key)
    arrays, container, _ = fdtdx.apply_params(arrays, container, params, key)
    return container, arrays, config, key


def timed_program(case: str, n: int, steps: int, dft_subsample):
    """The compiled time loop of one case with a fixed number of steps, and its inputs."""
    import fdtdx
    import jax

    t0 = time.time()
    objects, arrays, config, key = build(case, n, steps, dft_subsample)
    setup = time.time() - t0

    def loop(arrays, key):
        _, out = fdtdx.run_fdtd(arrays=arrays, objects=objects, config=config, key=key,
                                show_progress=False)
        return out

    t0 = time.time()
    program = jax.jit(loop).lower(arrays, key).compile()
    return program, arrays, key, int(config.time_steps_total), setup, time.time() - t0


def call(program, arrays, key) -> float:
    import jax

    t0 = time.time()
    out = program(arrays, key)
    out.fields.E.block_until_ready()
    if out.detector_states:
        jax.block_until_ready(out.detector_states)
    seconds = time.time() - t0
    platforms = {d.platform for d in out.fields.E.devices()}
    if platforms != {"gpu"}:
        raise RuntimeError(f"the fields are on {platforms}, not on the GPU")
    del out
    return seconds


def measure(case: str, n: int, repeats: int, seconds: float, dft_subsample) -> dict:
    pilot = 200
    program, arrays, key, steps, _, _ = timed_program(case, n, pilot, dft_subsample)
    call(program, arrays, key)
    rate = pilot / max(call(program, arrays, key), 1e-6)
    del program, arrays
    want = int(min(200_000, max(pilot, round(rate * seconds))))
    program, arrays, key, steps, setup, compile_s = timed_program(case, n, want, dft_subsample)
    call(program, arrays, key)                           # not timed
    loops = [call(program, arrays, key) for _ in range(repeats)]
    grid = [int(v) for v in arrays.fields.E.shape[1:]]
    return cases.record(
        "fdtdx", cases.package_version("fdtdx"), case, n, steps, loops, grid=grid,
        precision="fp32", setup_s=round(setup, 2), compile_s=round(compile_s, 2),
        dft_subsample=dft_subsample, jax=cases.package_version("jax"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=",".join(cases.CASES))
    ap.add_argument("--sizes", default=",".join(str(n) for n in cases.SIZES))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--dft-subsample", default="1")
    a = ap.parse_args(argv)
    sub = a.dft_subsample if a.dft_subsample == "auto" else int(a.dft_subsample)

    import jax

    device = jax.devices()[0]
    if device.platform != "gpu":
        raise SystemExit(f"no GPU for JAX: {jax.devices()}")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for case in a.cases.split(","):
        for n in (int(v) for v in a.sizes.split(",")):
            try:
                line = measure(case, n, a.repeats, a.seconds, sub)
            except Exception as exc:  # a size that does not fit ends the sweep of this case
                line = {"solver": "fdtdx", "case": case, "n": n,
                        "error": f"{type(exc).__name__}: {exc}"[:400]}
            line.update(gpu=str(getattr(device, "device_kind", device)))
            with out.open("a") as fh:
                fh.write(json.dumps(line) + "\n")
            print("BENCH|" + json.dumps(line), flush=True)
            if "error" in line:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
