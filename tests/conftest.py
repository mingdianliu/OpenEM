# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""Some extraction-side tests read an external archive at
``$OPENEM_TABLEA/<example>/Tidy3D/simulation.json``. This turns a missing archive into a skip
instead of a FileNotFoundError.

Without the archive those tests simply cannot run, and an explicit skip carrying the path in its
reason reflects the real state far better than forty red crosses. Patched at module level rather
than through a fixture, so module-scoped fixtures go through it too.
"""
import atexit
import os
import shutil
import tempfile

import pytest

# The folder that runs work in is read when openem is imported, and runs without a name share one below it:
# two test processes in the same folder would write over each other's files.
os.environ["OPENEM_WORK_DIR"] = tempfile.mkdtemp(prefix="openem-tests-")
atexit.register(shutil.rmtree, os.environ["OPENEM_WORK_DIR"], ignore_errors=True)

_TABLEA = os.environ.get("OPENEM_TABLEA", "/nonexistent")  # external reference archive; without
#                                                           OPENEM_TABLEA these cases skip

try:
    import tidy3d as td

    _orig_from_file = td.Simulation.from_file.__func__

    def _patched_from_file(cls, fname, *a, **k):
        try:
            return _orig_from_file(cls, fname, *a, **k)
        except FileNotFoundError:
            if str(fname).startswith(_TABLEA):
                pytest.skip(f"external archive missing: {fname} (point OPENEM_TABLEA at the "
                            "archive directory to run this)")
            raise

    td.Simulation.from_file = classmethod(_patched_from_file)

    _orig_sd_from_file = td.SimulationData.from_file.__func__

    def _patched_sd_from_file(cls, fname, *a, **k):
        try:
            return _orig_sd_from_file(cls, fname, *a, **k)
        except (FileNotFoundError, OSError) as e:
            if str(fname).startswith(_TABLEA) and ("No such file" in str(e) or "Unable to" in str(e)):
                pytest.skip(f"archive missing: {fname}")
            raise

    td.SimulationData.from_file = classmethod(_patched_sd_from_file)
except Exception:  # do nothing when tidy3d is absent
    pass


@pytest.fixture
def add_on():
    """Skips the test where ``tidy3d-extras`` is missing or has no licence for its averaging."""
    pytest.importorskip("tidy3d_extras")
    from openem.scene import subpixel

    if "local_subpixel" not in (subpixel._extras_features() or ()):
        pytest.skip("needs tidy3d-extras with local_subpixel")
