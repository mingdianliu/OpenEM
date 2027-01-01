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

from openem.em.arrays import FieldDataset, SpatialDataArray, TimeDataArray, TimeDataset
from openem.em.base import Component
from openem.em.boundary import (PML, ABCBoundary, Absorber, AbsorberParams, BlochBoundary, Boundary,
                                BoundarySpec, BroadbandModeABCSpec, InternalAbsorber,
                                ModeABCBoundary, PECBoundary, Periodic, PMCBoundary, PMLParams,
                                StablePML)
from openem.em.constants import C_0, EPSILON_0, ETA_0, MU_0, PEC_VAL, inf
from openem.em.custom import (CustomDebye, CustomDispersiveMedium, CustomDrude, CustomLorentz,
                              CustomPoleResidue, CustomSellmeier)
from openem.em.ferrite import Ferrite
from openem.em.dispersive import (Debye, DispersiveMedium, Drude, Lorentz, PoleResidue, Sellmeier,
                                  medium_from_nk)
from openem.em.geometry import (Box, ClipOperation, Cylinder, Geometry, GeometryArray,
                                GeometryGroup, PolySlab, Sphere, Transformed)
from openem.em.graphene import Graphene
from openem.em.grid import (AutoGrid, Coords, CustomGrid, CustomGridBoundaries, Grid, GridSpec,
                            QuasiUniformGrid, UniformGrid)
from openem.em.lumped import (AdmittanceNetwork, CoaxialLumpedResistor, LinearLumpedElement,
                              LumpedResistor, RLCNetwork)
from openem.em.materials import material_library
from openem.em.medium import (PEC, PMC, AnisotropicMedium, CustomAnisotropicMedium, CustomMedium,
                              FullyAnisotropicMedium, LossyMetalMedium, Medium, PECMedium,
                              PMCMedium)
from openem.em.mode import (ChebSampling, CustomSampling, ModeInterpSpec, ModeSortSpec, ModeSpec,
                            UniformSampling)
from openem.em.mode_solver import ModeSolver
from openem.em.modulation import (ContinuousWaveTimeModulation, ModulationSpec, SpaceModulation,
                                  SpaceTimeModulation)
from openem.em.monitor import (ApodizationSpec, AstigmaticGaussianOverlapMonitor,
                               AuxFieldTimeMonitor, DiffractionMonitor, DipoleEmissionMonitor,
                               DirectivityMonitor, GaussianOverlapMonitor, MediumMonitor,
                               PointCloudFieldMonitor, PointCloudPermittivityMonitor,
                               ThinLensOverlapMonitor,
                               FieldMonitor, FieldProjectionAngleMonitor,
                               FieldProjectionCartesianMonitor, FieldProjectionKSpaceMonitor,
                               FieldTimeMonitor, FluxMonitor, FluxTimeMonitor, ModeMonitor,
                               ModeSolverMonitor, ModeTimeMonitor, PermittivityMonitor)
from openem.em.nonlinear import (KerrNonlinearity, NonlinearSpec, NonlinearSusceptibility,
                                 SecondOrderSusceptibility, TwoPhotonAbsorption)
from openem.em.pulse import (BasebandCustomSourceTime, BasebandGaussianPulse,
                             BasebandRectangularPulse, BasebandStep, BroadbandPulse, ContinuousWave,
                             CustomSourceTime, GaussianPulse)
from openem.em.refinement import (CornerFinderSpec, GridRefinement, LayerRefinementSpec,
                                  MeshOverrideStructure)
from openem.em.rotation import RotationAroundAxis
from openem.em.roughness import HammerstadSurfaceRoughness, HuraySurfaceRoughness
from openem.em.sheet import PEC2D, AnisotropicMediumFromMedium2D, Medium2D
from openem.em.simulation import RunTimeSpec, Scene, Simulation, Structure
from openem.em.source import (TFSF, AstigmaticGaussianBeam, CustomCurrentSource, CustomFieldSource,
                              FixedAngleSpec, FixedInPlaneKSpec, GaussianBeam, ModeSource,
                              PECFrame, PlaneWave, PointDipole, ThinLensBeam,
                              UniformCurrentSource)
from openem.em.subpixel import (PECConformal, PolarizedAveraging, Staircasing, SubpixelSpec,
                                SurfaceImpedance, VolumetricAveraging)
from openem.em.triangles import TriangleMesh

#: Version of this interface.
__version__ = "1.0"

_DATA = ("AuxFieldTimeData", "DiffractionData", "DiffractionDataArray", "DipoleEmissionData",
         "DipoleEmissionDataArray", "DipoleEmissionPositionDataArray", "DirectivityData", "FieldData",
         "FieldOverlapData", "IndexedFreqDataArray", "MediumData", "PointCloudFieldData",
         "PointCloudPermittivityData",
         "FieldProjectionAngleData", "FieldProjectionAngleDataArray",
         "FieldProjectionCartesianData", "FieldProjectionCartesianDataArray",
         "FieldProjectionKSpaceData", "FieldProjectionKSpaceDataArray", "FieldTimeData",
         "FluxData", "FluxDataArray", "FluxTimeData", "FluxTimeDataArray", "ModeAmpsDataArray",
         "ModeAmpsTimeDataArray", "ModeData", "ModeIndexDataArray", "ModeSolverData",
         "ModeTimeData", "PermittivityData",
         "ScalarFieldDataArray", "ScalarFieldTimeDataArray", "ScalarModeFieldDataArray",
         "SimulationData")

__all__ = ["ABCBoundary", "Absorber", "AbsorberParams", "AdmittanceNetwork", "AnisotropicMedium",
           "AnisotropicMediumFromMedium2D", "ApodizationSpec", "AstigmaticGaussianBeam",
           "AstigmaticGaussianOverlapMonitor", "AutoGrid", "AuxFieldTimeMonitor",
           "BasebandCustomSourceTime", "BasebandGaussianPulse", "BasebandRectangularPulse",
           "BasebandStep", "BlochBoundary", "Boundary", "BoundarySpec", "Box", "BroadbandModeABCSpec",
           "BroadbandPulse", "C_0", "ChebSampling", "ClipOperation", "CoaxialLumpedResistor", "Component",
           "ContinuousWave", "ContinuousWaveTimeModulation", "Coords", "CornerFinderSpec",
           "CustomAnisotropicMedium", "CustomCurrentSource", "CustomDebye",
           "CustomDispersiveMedium", "CustomDrude", "CustomFieldSource", "CustomGrid",
           "CustomGridBoundaries", "CustomLorentz", "CustomMedium", "CustomPoleResidue",
           "CustomSampling", "CustomSellmeier", "CustomSourceTime", "Cylinder", "Debye",
           "DiffractionMonitor", "DipoleEmissionMonitor", "DirectivityMonitor", "DispersiveMedium", "Drude",
           "EPSILON_0", "Ferrite",
           "ETA_0", "FieldDataset", "FieldMonitor", "FieldProjectionAngleMonitor",
           "FieldProjectionCartesianMonitor", "FieldProjectionKSpaceMonitor", "FieldTimeMonitor",
           "FixedAngleSpec", "FixedInPlaneKSpec", "FluxMonitor", "FluxTimeMonitor",
           "FullyAnisotropicMedium", "GaussianBeam", "GaussianOverlapMonitor", "GaussianPulse", "Geometry", "GeometryArray",
           "GeometryGroup", "Graphene", "Grid", "GridRefinement", "GridSpec", "HammerstadSurfaceRoughness",
           "HuraySurfaceRoughness", "InternalAbsorber", "KerrNonlinearity",
           "LayerRefinementSpec", "LinearLumpedElement", "Lorentz", "LossyMetalMedium",
           "LumpedResistor", "MU_0", "Medium", "Medium2D", "MediumMonitor", "MeshOverrideStructure",
           "ModeABCBoundary", "ModeInterpSpec", "ModeMonitor", "ModeSolver", "ModeSolverMonitor", "ModeSortSpec",
           "ModeSource", "ModeSpec", "ModeTimeMonitor", "ModulationSpec", "NonlinearSpec", "NonlinearSusceptibility",
           "PEC", "PEC2D", "PECBoundary", "PECConformal", "PECFrame", "PECMedium", "PEC_VAL", "PMC",
           "PMCBoundary", "PMCMedium", "PML", "PMLParams", "Periodic", "PermittivityMonitor",
           "PlaneWave", "PointCloudFieldMonitor", "PointCloudPermittivityMonitor", "PointDipole", "PolarizedAveraging", "PoleResidue", "PolySlab",
           "QuasiUniformGrid", "RLCNetwork", "RotationAroundAxis", "RunTimeSpec", "Scene",
           "SecondOrderSusceptibility", "Sellmeier", "Simulation", "SpaceModulation", "SpaceTimeModulation",
           "SpatialDataArray", "Sphere", "StablePML", "Staircasing", "Structure", "SubpixelSpec", "SurfaceImpedance",
           "TFSF", "ThinLensBeam", "ThinLensOverlapMonitor", "TimeDataArray", "TimeDataset", "Transformed", "TriangleMesh",
           "TwoPhotonAbsorption", "UniformCurrentSource", "UniformGrid", "UniformSampling",
           "VolumetricAveraging", "inf", "material_library", "medium_from_nk",
           *_DATA]


def __getattr__(name: str):
    if name in _DATA:
        from openem.em import data
        return getattr(data, name)
    raise AttributeError(f"module 'openem.em' has no attribute {name!r}")
