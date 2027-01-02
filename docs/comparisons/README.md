# Per-notebook comparison data

One page per notebook, 128 in all, holding every number and every figure that was compared between the reference implementation and OpenEM. Across the set that is **6,643 paired numbers** (6,140 of them compared; the rest are near-zero) and **1,171 figures**.

The notebooks belong to Flexcompute and are **not** redistributed here. Each page links to the notebook on the official example library; what this directory contains is our own measurement of the difference between the two runs.

The summary table with one row per notebook, including the verdict and a one-line note on each, is [`../validation.md`](../validation.md).

## How a comparison is produced

Both sides run the same notebook top to bottom. The reference side is either the output archived with the official notebook, or a rerun against the reference implementation; each page says which. Cells are then matched in order, and within a matched cell:

- **Numbers.** Printed lines carrying numbers are aligned between the two sides. Within an aligned line the numbers are paired left to right, so a line printing three numbers yields three pairs. A round of a loop is paired with the same round, a point of a scan with the same point. Times and prices are left out.
- **Figures.** Images produced by the same cell are compared pixel by pixel, and were looked at side by side. The pixel fraction below is only a screen; see the field table for what it does and does not mean.

## What the fields mean

| Field | Meaning |
|---|---|
| `numbers[].cell` | index of the notebook cell the value was printed from |
| `numbers[].label` | the printed line the value came from, truncated to 90 characters |
| `numbers[].reference` / `.openem` | the two values |
| `numbers[].rel_diff` | `abs(reference - openem) / denominator`, as a **fraction**, not a percentage. The denominator is `max(abs(reference), 0.01 * L)`. In a printed array `L` is the largest absolute value on the same line of the array. In a table or a labelled line the numbers of one line are different quantities, so `L` is 1e-4 times the largest value of the same column. |
| `numbers[].near_zero` | true when `abs(reference) < 0.01 * L`, i.e. this value is at least 100 times smaller than the largest one beside it in its array, or a million times smaller than the largest one of its column. These are **excluded** from `n_numbers_compared`, `max_rel_diff`, `n_over_5pct` and `n_over_20pct`. |
| `figures[].pixel_diff` | fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. A **screening number, not a physical error**: an autoscaled colour bar, antialiasing, or a shifted tick label all register, so a figure can differ by tens of percent by this measure and still show the same physics. The figures were also looked at side by side. In the first round that had missed differences, so in January 2027 every notebook was gone through again, and every row of [`../validation.md`](../validation.md) was written anew. |
| `cells.mismatched` | cells whose printed lines could not be aligned one to one |

## Why a scraped number can differ wildly while the notebook still agrees

The numbers below are **scraped automatically** from printed output. That is a screen for finding places worth looking at, not the basis of any verdict. Three things routinely produce a large difference that is not a solver difference:

1. **The value is not the physical result.** `BroadbandPlaneWaveWithConstantObliqueIncidentAngle` prints the ratio of two prices, `GeneticAlgorithmReflector` the index and the bit string of every individual of a genetic algorithm.
2. **The value is zero, or beyond what the run can resolve.** `ModalSourcesMonitors` prints a backward power of 1e-9 beside a forward one of 1. The tables of resonances in `Bandstructure` and `ResonanceFinder` hold quality factors of hundreds of thousands, which a record of that length cannot tell from infinity, and the phase and the error of each fit.
3. **It is a per-iteration value of a non-convex optimization.** The objective and the gradient printed in each iteration follow the path of the search, and two paths separate even when the solvers agree at every single design. These notebooks are judged on the first step and, where the archive has it, on its final design computed again with OpenEM.

Of the 81 notebooks judged **agree**, 8 contain at least one scraped number over 5%. What it is stands in the row of each in [`../validation.md`](../validation.md), behind the conclusion quantity that the verdict rests on.

The pages of `TidyFab0GC`, `FarFieldProjectionNonDecayingField`, `YJunction`, `MMIPowerSplitter2x2`, `8ChannelDemultiplexer`, `BullseyeCavityPSO`, `Autograd26DiffractiveBeamSplitter`, `Autograd29SourceGradients`, `Autograd24DigitalSplitter` are still those of a run in September 2026: today's code has not run these notebooks from the first cell to the last. Their rows say why, and give what today's code yields for the simulations in the archive. In these pages a number counts as near-zero when it is 100 times smaller than the largest one on its printed line.

## The verdicts

| Verdict | Notebooks | Meaning |
|---|---:|---|
| **agree** | 81 | largest relative difference at most 5% on every comparable number and conclusion quantity, with no real difference in any figure |
| **close** | 23 | between 5% and 20%, or the difference sits on near-zero quantities or on a metric that does not itself converge |
| **trajectory divergence** | 24 | the forward solve, and the first-step gradient where there is one, match, but after a full non-convex optimization or a random search the two sides reach different designs; this kind is inherently incomparable |

## Index

### Tutorial (33)

| Notebook | Verdict | Numbers | Largest rel. diff | Figures | Largest pixel diff |
|---|---|---:|---:|---:|---:|
| [AbsorbingBoundaryReflection](AbsorbingBoundaryReflection.md) | close | 0 | - | 5 | 10.70% |
| [AnimationTutorial](AnimationTutorial.md) | agree | 0 | - | 3 | 5.29% |
| [BeerLambert](BeerLambert.md) | agree | 4 | 1.01% | 3 | 1.82% |
| [BoundaryConditions](BoundaryConditions.md) | agree | 0 | - | 14 | 28.07% |
| [BroadbandPlaneWaveWithConstantObliqueIncidentAngle](BroadbandPlaneWaveWithConstantObliqueIncidentAngle.md) | agree | 1 | 52.42% | 3 | 10.04% |
| [CavityFOM](CavityFOM.md) | agree | 15 | 1,004% | 3 | 4.88% |
| [CustomFieldSource](CustomFieldSource.md) | close | 0 | - | 5 | 11.65% |
| [Dispersion](Dispersion.md) | agree | 0 | - | 7 | 6.07% |
| [FarFieldProjectionNonDecayingField](FarFieldProjectionNonDecayingField.md) | agree | 0 | - | 4 | 34.28% |
| [FieldProjections](FieldProjections.md) | agree | 0 | - | 18 | 8.51% |
| [FullyAnisotropic](FullyAnisotropic.md) | agree | 0 | - | 5 | 6.20% |
| [GDSExport](GDSExport.md) | agree | 0 | - | 3 | 0 |
| [GratingEfficiency](GratingEfficiency.md) | agree | 19 | 0.18% | 7 | 8.23% |
| [GroupDelayCalculation](GroupDelayCalculation.md) | agree | 0 | - | 4 | 4.19% |
| [Gyrotropic](Gyrotropic.md) | agree | 0 | - | 3 | 8.48% |
| [MMIMeepBenchmark](MMIMeepBenchmark.md) | agree | 0 | - | 2 | 8.62% |
| [ModalSourcesMonitors](ModalSourcesMonitors.md) | agree | 23 | 8.97% | 11 | 4.37% |
| [ModeSimulation](ModeSimulation.md) | agree | 298 | 29.54% | 20 | 9.35% |
| [ModeSolver](ModeSolver.md) | agree | 12 | 0 | 19 | 6.29% |
| [Near2FarSphereRCS](Near2FarSphereRCS.md) | agree | 0 | - | 3 | 9.40% |
| [PECSphereRCS](PECSphereRCS.md) | agree | 0 | - | 2 | 13.42% |
| [PlasmonicNanoparticle](PlasmonicNanoparticle.md) | agree | 0 | - | 6 | 17.28% |
| [Primer](Primer.md) | agree | 90 | 0 | 6 | 6.29% |
| [ResonanceFinder](ResonanceFinder.md) | agree | 26 | 117% | 4 | 38.53% |
| [STLImport](STLImport.md) | agree | 0 | - | 11 | 22.17% |
| [SourceNormalization](SourceNormalization.md) | agree | 3 | 0.75% | 12 | 8.12% |
| [StartHere](StartHere.md) | agree | 4 | 0 | 1 | 2.65% |
| [Symmetry](Symmetry.md) | agree | 0 | - | 23 | 15.14% |
| [TFSF](TFSF.md) | close | 6 | 99.93% | 11 | 13.96% |
| [TidyFab0GC](TidyFab0GC.md) | trajectory divergence | 157 | 1,091% | 9 | 12.73% |
| [TimeModulationTutorial](TimeModulationTutorial.md) | close | 2 | 16.10% | 3 | 8.25% |
| [VizData](VizData.md) | agree | 16 | 0.21% | 8 | 8.37% |
| [WaveguidePluginDemonstration](WaveguidePluginDemonstration.md) | close | 32 | 0.00% | 18 | 3.48% |

### Example Library (69)

| Notebook | Verdict | Numbers | Largest rel. diff | Figures | Largest pixel diff |
|---|---|---:|---:|---:|---:|
| [8ChannelDemultiplexer](8ChannelDemultiplexer.md) | agree | 0 | - | 17 | 7.66% |
| [90BendPolarizationSplitterRotator](90BendPolarizationSplitterRotator.md) | agree | 0 | - | 11 | 11.91% |
| [90OpticalHybrid](90OpticalHybrid.md) | agree | 0 | - | 10 | 1.13% |
| [AllDielectricStructuralColor](AllDielectricStructuralColor.md) | close | 129 | 15.27% | 2 | 9.80% |
| [AnisotropicMetamaterialBroadbandPBS](AnisotropicMetamaterialBroadbandPBS.md) | close | 2 | 0.45% | 8 | 1.94% |
| [Bandstructure](Bandstructure.md) | agree | 37 | 129% | 5 | 4.93% |
| [BilayerSiNSiGC](BilayerSiNSiGC.md) | close | 318 | 27.84% | 10 | 3.98% |
| [BilevelPSR](BilevelPSR.md) | close | 0 | - | 10 | 14.04% |
| [BiosensorGrating](BiosensorGrating.md) | close | 0 | - | 3 | 8.59% |
| [BistablePCCavity](BistablePCCavity.md) | agree | 6 | 3.28% | 10 | 9.03% |
| [BraggGratings](BraggGratings.md) | agree | 0 | - | 3 | 10.14% |
| [BroadbandDirectionalCoupler](BroadbandDirectionalCoupler.md) | agree | 4 | 0.00% | 13 | 0.98% |
| [BullseyeCavityPSO](BullseyeCavityPSO.md) | agree | 12 | 0 | 7 | 62.26% |
| [DielectricMetasurfaceAbsorber](DielectricMetasurfaceAbsorber.md) | agree | 0 | - | 7 | 8.22% |
| [DirectionalScatteringNanodisks](DirectionalScatteringNanodisks.md) | agree | 0 | - | 3 | 1.82% |
| [DisorderedPlasmonicColor](DisorderedPlasmonicColor.md) | agree | 1 | 0 | 4 | 3.79% |
| [DistributedBraggReflectorCavity](DistributedBraggReflectorCavity.md) | close | 1 | 0 | 4 | 8.20% |
| [EdgeCoupler](EdgeCoupler.md) | agree | 0 | - | 8 | 3.00% |
| [EffectiveIndexApproximation](EffectiveIndexApproximation.md) | agree | 3 | 3.32% | 10 | 5.70% |
| [EulerWaveguideBend](EulerWaveguideBend.md) | close | 0 | - | 7 | 3.24% |
| [FreeFormCoupler](FreeFormCoupler.md) | agree | 0 | - | 3 | 4.22% |
| [GeneticAlgorithmReflector](GeneticAlgorithmReflector.md) | trajectory divergence | 589 | 425% | 5 | 5.88% |
| [GradientMetasurfaceReflector](GradientMetasurfaceReflector.md) | close | 0 | - | 5 | 1.02% |
| [GrapheneMetamaterial](GrapheneMetamaterial.md) | agree | 0 | - | 5 | 3.03% |
| [GratingCoupler](GratingCoupler.md) | agree | 3 | 5.26% | 4 | 0.78% |
| [HexagonalLatticeBands](HexagonalLatticeBands.md) | agree | 20 | 0 | 5 | 1.32% |
| [HighQGe](HighQGe.md) | close | 0 | - | 2 | 1.59% |
| [HighQSi](HighQSi.md) | close | 0 | - | 2 | 3.35% |
| [MIMResonator](MIMResonator.md) | agree | 0 | - | 3 | 3.70% |
| [MMI1x4](MMI1x4.md) | agree | 0 | - | 9 | 2.04% |
| [MMIPowerSplitter2x2](MMIPowerSplitter2x2.md) | agree | 5 | 0 | 4 | 0.34% |
| [MaxwellStressTensor](MaxwellStressTensor.md) | agree | 5 | 0 | 4 | 0.35% |
| [Metalens](Metalens.md) | close | 620 | 813% | 40 | 2.73% |
| [MetasurfaceBIC](MetasurfaceBIC.md) | agree | 0 | - | 4 | 1.80% |
| [MicrowaveFrequencySelectiveSurface](MicrowaveFrequencySelectiveSurface.md) | agree | 0 | - | 3 | 2.57% |
| [MoS2Waveguide](MoS2Waveguide.md) | close | 0 | - | 6 | 6.23% |
| [MultipoleExpansion](MultipoleExpansion.md) | agree | 8 | 0 | 5 | 1.82% |
| [NanobeamCavity](NanobeamCavity.md) | close | 29 | 90.82% | 7 | 0.61% |
| [NanostructuredBoronNitride](NanostructuredBoronNitride.md) | agree | 0 | - | 5 | 9.23% |
| [NonHermitianMetagratings](NonHermitianMetagratings.md) | agree | 1 | 0.39% | 6 | 11.74% |
| [OpticalLuneburgLens](OpticalLuneburgLens.md) | agree | 0 | - | 9 | 2.89% |
| [OpticalSwitchDBS](OpticalSwitchDBS.md) | agree | 25 | 0.69% | 5 | 14.38% |
| [OptimizedL3](OptimizedL3.md) | close | 6 | 8,800% | 5 | 51.48% |
| [ParticleSwarmOptimizedPBS](ParticleSwarmOptimizedPBS.md) | trajectory divergence | 19 | 33.13% | 6 | 12.48% |
| [PhaseChangeAntennas](PhaseChangeAntennas.md) | agree | 14 | 1.87% | 4 | 26.55% |
| [PhotonicCrystalWaveguidePolarizationFilter](PhotonicCrystalWaveguidePolarizationFilter.md) | agree | 0 | - | 5 | 0.38% |
| [PhotonicSpinSelector](PhotonicSpinSelector.md) | trajectory divergence | 55 | 516% | 4 | 47.57% |
| [PlasmonicNanorodArray](PlasmonicNanorodArray.md) | agree | 1 | 0 | 4 | 20.65% |
| [PlasmonicYagiUdaNanoantenna](PlasmonicYagiUdaNanoantenna.md) | agree | 0 | - | 7 | 14.09% |
| [PolarizationSplitterRotator](PolarizationSplitterRotator.md) | agree | 0 | - | 7 | 1.05% |
| [QMRSMetasurface](QMRSMetasurface.md) | agree | 0 | - | 7 | 51.89% |
| [RingResonator](RingResonator.md) | agree | 0 | - | 3 | 12.70% |
| [SWGBroadbandPolarizer](SWGBroadbandPolarizer.md) | agree | 0 | - | 7 | 13.06% |
| [SWGWaveguideCrossing](SWGWaveguideCrossing.md) | close | 8 | 9.33% | 3 | 6.23% |
| [SbendCMAES](SbendCMAES.md) | agree | 23 | 2.50% | 5 | 6.21% |
| [ScaleInvariantWaveguide](ScaleInvariantWaveguide.md) | agree | 0 | - | 7 | 19.68% |
| [SiliconToPlasmonicCoupler](SiliconToPlasmonicCoupler.md) | trajectory divergence | 5 | 0 | 5 | 15.90% |
| [StripToSlotConverters](StripToSlotConverters.md) | agree | 0 | - | 12 | 9.29% |
| [THzDemultiplexerFilter](THzDemultiplexerFilter.md) | agree | 0 | - | 5 | 7.35% |
| [TopoQuantumPhC](TopoQuantumPhC.md) | close | 0 | - | 6 | 14.78% |
| [TunableChiralMetasurface](TunableChiralMetasurface.md) | agree | 0 | - | 7 | 4.22% |
| [VerticalGratingCoupler](VerticalGratingCoupler.md) | trajectory divergence | 0 | - | 4 | 12.37% |
| [VortexMetasurface](VortexMetasurface.md) | agree | 0 | - | 5 | 0.56% |
| [WaveguideCrossing](WaveguideCrossing.md) | agree | 0 | - | 3 | 1.05% |
| [WaveguideGratingAntenna](WaveguideGratingAntenna.md) | agree | 1 | 0 | 3 | 1.54% |
| [WaveguideSizeConverter](WaveguideSizeConverter.md) | agree | 0 | - | 12 | 1.79% |
| [WaveguideToRingCoupling](WaveguideToRingCoupling.md) | close | 5 | 86.49% | 6 | 19.63% |
| [YJunction](YJunction.md) | agree | 0 | - | 6 | 5.45% |
| [ZonePlateFieldProjection](ZonePlateFieldProjection.md) | agree | 0 | - | 4 | 1.97% |

### Inverse Design (26)

| Notebook | Verdict | Numbers | Largest rel. diff | Figures | Largest pixel diff |
|---|---|---:|---:|---:|---:|
| [Autograd0Quickstart](Autograd0Quickstart.md) | agree | 21 | 1.47% | 1 | 0.46% |
| [Autograd0QuickstartII](Autograd0QuickstartII.md) | agree | 14 | 0 | 1 | 0.01% |
| [Autograd10YBranchLevelSet](Autograd10YBranchLevelSet.md) | trajectory divergence | 702 | 1,119% | 10 | 9.58% |
| [Autograd12LightExtractor](Autograd12LightExtractor.md) | trajectory divergence | 3 | 17.94% | 11 | 20.20% |
| [Autograd13Metasurface](Autograd13Metasurface.md) | agree | 8 | 2.82% | 7 | 10.00% |
| [Autograd15Antenna](Autograd15Antenna.md) | trajectory divergence | 128 | 1,457% | 28 | 2.38% |
| [Autograd16BilayerCoupler](Autograd16BilayerCoupler.md) | trajectory divergence | 96 | 58.41% | 37 | 12.95% |
| [Autograd17BandPassFilter](Autograd17BandPassFilter.md) | trajectory divergence | 149 | 369% | 43 | 21.07% |
| [Autograd18TopologyBend](Autograd18TopologyBend.md) | trajectory divergence | 100 | 159% | 32 | 1.04% |
| [Autograd1Intro](Autograd1Intro.md) | close | 7 | 5.98% | 4 | 0 |
| [Autograd21GaPLightExtractor](Autograd21GaPLightExtractor.md) | trajectory divergence | 210 | 30.72% | 73 | 16.61% |
| [Autograd22PhotonicCrystal](Autograd22PhotonicCrystal.md) | trajectory divergence | 31 | 60.90% | 8 | 3.59% |
| [Autograd24DigitalSplitter](Autograd24DigitalSplitter.md) | trajectory divergence | 125 | 31.15% | 19 | 12.98% |
| [Autograd25WaveguideCrossing](Autograd25WaveguideCrossing.md) | trajectory divergence | 79 | 97.25% | 33 | 11.28% |
| [Autograd26DiffractiveBeamSplitter](Autograd26DiffractiveBeamSplitter.md) | trajectory divergence | 11 | 5,179% | 5 | 29.56% |
| [Autograd27Smatrix](Autograd27Smatrix.md) | trajectory divergence | 108 | 23.43% | 33 | 1.65% |
| [Autograd29SourceGradients](Autograd29SourceGradients.md) | trajectory divergence | 91 | 53.68% | 6 | 8.54% |
| [Autograd2GradientChecking](Autograd2GradientChecking.md) | agree | 32 | 0.06% | 1 | 0 |
| [Autograd30ParallelAdjoint](Autograd30ParallelAdjoint.md) | agree | 3 | 0 | 1 | 0 |
| [Autograd31GratingCouplerWithBeamOptimization](Autograd31GratingCouplerWithBeamOptimization.md) | trajectory divergence | 177 | 203% | 7 | 4.30% |
| [Autograd3InverseDesign](Autograd3InverseDesign.md) | trajectory divergence | 118 | 72.13% | 26 | 8.57% |
| [Autograd5BoundaryGradients](Autograd5BoundaryGradients.md) | trajectory divergence | 252 | 109% | 8 | 1.10% |
| [Autograd6GratingCoupler](Autograd6GratingCoupler.md) | trajectory divergence | 377 | 2,018% | 4 | 8.63% |
| [Autograd7Metalens](Autograd7Metalens.md) | agree | 230 | 136% | 6 | 2.88% |
| [Autograd8WaveguideBend](Autograd8WaveguideBend.md) | agree | 184 | 2.79% | 8 | 0.83% |
| [Autograd9WDM](Autograd9WDM.md) | trajectory divergence | 221 | 121% | 58 | 17.39% |
