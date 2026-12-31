# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""The objects a simulation is made of.

    import openem.em as em

    sim = em.Simulation(
        size=(4, 4, 4), run_time=1e-12, grid_spec=em.GridSpec.uniform(dl=0.05),
        structures=[em.Structure(geometry=em.Sphere(radius=0.5), medium=em.Medium(permittivity=4))],
        sources=[em.PointDipole(center=(-1, 0, 0), polarization="Ez",
                                source_time=em.GaussianPulse(freq0=2e14, fwidth=2e13))],
        monitors=[em.FluxMonitor(center=(1, 0, 0), size=(0, 2, 2), freqs=[2e14], name="through")])

Lengths are in um, times in seconds, frequencies in Hz, conductivities in S/um, angles in radians;
fields have the time dependence ``exp(-i w t)``. The names of the classes and of their fields are
those of Tidy3D's documented interface, so a description reads the same in both. Every object is a
frozen dataclass whose arguments are given by name: ``updated_copy(...)`` returns a changed one, and
``json()`` a text that holds all of it.

Only numpy is needed. The classes of the results (:mod:`openem.em.data`) need xarray as well, and
are loaded when one of them is first asked for.
"""

from openem.em.arrays import FieldDataset, SpatialDataArray
from openem.em.base import Component
from openem.em.boundary import (PML, Absorber, AbsorberParams, BlochBoundary, Boundary,
                                BoundarySpec, PECBoundary, Periodic, PMCBoundary, PMLParams,
                                StablePML)
from openem.em.constants import C_0, EPSILON_0, ETA_0, MU_0, PEC_VAL, inf
from openem.em.dispersive import Debye, DispersiveMedium, Drude, Lorentz, PoleResidue, Sellmeier
from openem.em.geometry import (Box, ClipOperation, Cylinder, Geometry, GeometryGroup, PolySlab,
                                Sphere, Transformed)
from openem.em.grid import AutoGrid, Coords, CustomGridBoundaries, Grid, GridSpec, UniformGrid
from openem.em.medium import (PEC, AnisotropicMedium, CustomMedium, LossyMetalMedium, Medium,
                              PECMedium)
from openem.em.mode import ModeSpec
from openem.em.mode_solver import ModeSolver
from openem.em.monitor import (ApodizationSpec, DiffractionMonitor, FieldMonitor, FieldTimeMonitor,
                               FluxMonitor, FluxTimeMonitor, ModeMonitor, ModeSolverMonitor,
                               PermittivityMonitor)
from openem.em.pulse import ContinuousWave, GaussianPulse
from openem.em.simulation import Scene, Simulation, Structure
from openem.em.source import (TFSF, AstigmaticGaussianBeam, CustomCurrentSource, GaussianBeam,
                              ModeSource, PlaneWave, PointDipole, UniformCurrentSource)
from openem.em.subpixel import (PECConformal, PolarizedAveraging, Staircasing, SubpixelSpec,
                                SurfaceImpedance, VolumetricAveraging)

#: Version of this interface.
__version__ = "1.0"

_DATA = ("DiffractionData", "DiffractionDataArray", "FieldData", "FieldTimeData", "FluxData",
         "FluxDataArray", "FluxTimeData", "FluxTimeDataArray", "ModeAmpsDataArray", "ModeData",
         "ModeIndexDataArray", "ModeSolverData", "PermittivityData", "ScalarFieldDataArray",
         "ScalarFieldTimeDataArray", "ScalarModeFieldDataArray", "SimulationData")

__all__ = ["Absorber", "AbsorberParams", "AnisotropicMedium", "ApodizationSpec",
           "AstigmaticGaussianBeam", "AutoGrid", "BlochBoundary", "Boundary", "BoundarySpec", "Box",
           "C_0", "ClipOperation", "Component", "ContinuousWave", "Coords", "CustomCurrentSource",
           "CustomGridBoundaries", "CustomMedium", "Cylinder", "Debye", "DiffractionMonitor",
           "DispersiveMedium", "Drude", "EPSILON_0", "ETA_0", "FieldDataset", "FieldMonitor",
           "FieldTimeMonitor", "FluxMonitor", "FluxTimeMonitor", "GaussianBeam", "GaussianPulse",
           "Geometry", "GeometryGroup", "Grid", "GridSpec", "Lorentz", "LossyMetalMedium", "MU_0",
           "Medium", "ModeMonitor", "ModeSolver", "ModeSolverMonitor", "ModeSource", "ModeSpec",
           "PEC", "PECBoundary", "PECConformal", "PECMedium", "PEC_VAL", "PMCBoundary", "PML",
           "PMLParams", "Periodic",
           "PermittivityMonitor", "PlaneWave", "PointDipole", "PolarizedAveraging", "PoleResidue",
           "PolySlab", "Scene", "Sellmeier", "Simulation", "SpatialDataArray", "Sphere",
           "StablePML", "Staircasing", "Structure", "SubpixelSpec", "SurfaceImpedance", "TFSF",
           "Transformed", "UniformCurrentSource", "UniformGrid", "VolumetricAveraging", "inf",
           *_DATA]


def __getattr__(name: str):
    if name in _DATA:
        from openem.em import data
        return getattr(data, name)
    raise AttributeError(f"module 'openem.em' has no attribute {name!r}")
