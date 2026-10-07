# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Launch geometry of the lean interior path (P25b), checked without a GPU.

``_lean_side_out`` once rebound its ``span`` argument to the interior extents before handing it
to ``_shell_segments``, which unpacks ``(lo, hi)``: every simulation large enough to take the lean
path crashed with "too many values to unpack". None of the golden scenes is large enough, so the
check runs on synthetic dimensions here. It runs in a subprocess with a stand-in ``cupy`` module
when cupy is absent (CI), because the launch arithmetic itself needs no device.
"""
import subprocess
import sys
import textwrap

CODE = textwrap.dedent("""
    import sys, types
    try:
        import cupy  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("cupy")
        stub.__getattr__ = lambda name: object()
        sys.modules["cupy"] = stub
    from openem.dispersion_setup import _lean_side_out
    from openem.pitch import Dims

    def check(d, lo, hi):
        out = _lean_side_out((lo, hi), [], d)
        nx, ny, nzp = d.shape
        oz = (lo[2] // 32) * 32
        assert out["grid"] == ((hi[2] - oz + 127) // 128, hi[1] - lo[1], hi[0] - lo[0]), out["grid"]
        covered = []
        for grid, block, (z0, z1) in out["segs"]:
            assert block == (128, 2, 1)
            assert z1 > z0
            assert grid == ((int(z1 - z0) + 127) // 128, (ny + 1) // 2, nx), grid
            covered.append((int(z0), int(z1)))
        # The three segments tile the whole z range: below, above and beside the interior.
        expect = [(a, b) for a, b in ((0, lo[2]), (hi[2], nzp), (lo[2], hi[2])) if b > a]
        assert covered == expect, covered

    check(Dims(64, 48, 40, 64), (8, 6, 12), (56, 42, 36))     # interior strictly inside
    check(Dims(96, 96, 900, 928), (0, 0, 24), (96, 96, 876))  # periodic x, y: interior spans them
    check(Dims(40, 40, 64, 64), (12, 12, 0), (28, 28, 64))    # interior touches both z ends
    print("LEAN_OK")
""")


def test_lean_launch_geometry():
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "LEAN_OK" in r.stdout, r.stdout + r.stderr
