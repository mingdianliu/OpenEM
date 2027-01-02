# What OpenEM can do, in detail

[English](features.md) · [简体中文](features.zh-CN.md)

## 30 seconds

A plane wave at normal incidence on a 0.3 µm slab of ε = 4, transmission read off a flux monitor:

```python
import openem
from openem import em

f0 = 2.998e14                          # 1 µm
periodic = em.Boundary(plus=em.Periodic(), minus=em.Periodic())
sim = em.Simulation(
    size=(0.6, 0.6, 3.0),
    grid_spec=em.GridSpec.uniform(dl=0.02),
    structures=[em.Structure(
        geometry=em.Box(center=(0, 0, 0), size=(em.inf, em.inf, 0.3)),
        medium=em.Medium(permittivity=4.0))],
    sources=[em.PlaneWave(
        center=(0, 0, -1.0), size=(em.inf, em.inf, 0), direction="+",
        source_time=em.GaussianPulse(freq0=f0, fwidth=0.2 * f0))],
    monitors=[em.FluxMonitor(center=(0, 0, 1.0), size=(em.inf, em.inf, 0),
                             freqs=[f0], name="T")],
    run_time=4e-13,
    boundary_spec=em.BoundarySpec(x=periodic, y=periodic, z=em.Boundary.pml()))

sim_data = openem.run(sim)
print("transmission =", float(sim_data["T"].flux.values[0]))
```

```
transmission = 0.8310067544691807
```

The analytic single-layer thin-film formula gives 0.8373 for this slab. `examples/01_slab_planewave.py`
is the same simulation over 11 frequencies and prints the reflection and the energy balance as well;
`docs/tutorial.md` walks through it, a mode source and a gradient.

`openem.run` takes one simulation, a list or a `{name: simulation}` dict. It keeps the intermediate
files of a run on disk and reuses them, which the tutorial explains.

**Scripts written for Tidy3D** run without an edit when the `tidy3d` extra is installed: after
`openem.install()`, `td.web.run(sim)`, `web.Batch`, `web.Job` and the `grad` of its autograd interface
solve on the local GPU, and the cost queries return a placeholder, since nothing is submitted.
`openem.run(sim)` takes a `td.Simulation` as well, without patching anything, and hands back a
`td.SimulationData`.

## Website and local interface

[mingdianliu.github.io/OpenEM](https://mingdianliu.github.io/OpenEM/) has an interactive 2-D FDTD explainer that runs in the
browser, the validation results with every paired number, the scaling and convergence study, and a scene builder that writes
a ready-to-run script. From a clone, `openem serve` starts the same pages on `127.0.0.1:8765`, where the builder can also run
the scene on your GPU and plot the result. The local server only accepts its own scene templates with checked numeric
parameters, and only same-origin requests.

## Chat interface, ports and mesher

`openem serve` also opens a chat page (`/chat.html`) for the whole loop on one machine:

1. **Describe.** You say what you want to simulate — "a patch antenna at 2.45 GHz on 1.6 mm FR-4" — and a
   language model asks for what is missing and writes a *simulation description*: plain JSON with the
   objects, materials, ports or sources, domain, boundaries and mesh settings.
2. **Check the mesh.** OpenEM meshes the description and draws the model with its grid lines in three
   cut planes and in a 3D view that can be turned, zoomed and cut open, with the cell counts, the
   smallest and largest cells and the time step.
3. **Run.** One button solves it on the machine: on its GPU, or with `OPENEM_ENGINE=cpu` on the
   CPU (minutes instead of seconds for an antenna).
4. **Ask.** S-parameters, input impedance, port voltages, fields and, when the description asks for
   them, radiation patterns with gain and efficiency are plotted. A second chat answers questions
   about them (resonances, −10 dB bandwidth, impedance at a frequency, what changed since the run
   before) from the numbers of the run, and draws the curves you ask to see, of one run or of two
   runs in one chart.
5. **Tune.** Tell the first chat where a result should be. It reads the last run, changes the
   dimensions, says what it changed and why, and asks you to run again.

Projects, runs and conversations are folders under `./openem_projects` (`openem serve --data` moves
them). Nothing leaves the machine except the chat messages sent to the language model you configure,
through the chat-completions interface that most providers and local model servers offer:

| variable | |
|---|---|
| `OPENEM_LLM_MODEL` | name of the model. Without it the two chat boxes are off; the patch antenna form, the built-in example and the description editor still work |
| `OPENEM_LLM_BASE_URL` | address of the interface; default `https://api.openai.com/v1` |
| `OPENEM_LLM_API_KEY` | the key, sent as a bearer token and never written to disk; leave it unset for a local model server |
| `OPENEM_LLM_PROVIDER` | `api` (the default) is the interface above. `codex` asks the Codex command-line tool instead, which uses its own login (`codex login`) and needs no key. `command` runs the command line in `OPENEM_LLM_COMMAND` once per answer. `OPENEM_LLM_MODEL` is optional for the last two |

The model cannot touch the machine. It can only call eleven tools — set or read the description, design a
patch antenna from the textbook formulas, read finished runs (the summary, a curve, a point on a
curve, a cut of a radiation pattern, the power through a surface, the diffraction orders of a
periodic structure), and draw a chart of curves in the
conversation, of one run or of two runs to compare — and the description it writes is
data that OpenEM validates, never code that is executed. It cannot start a run. The Codex tool can do
more on its own (run commands, read files, browse), so OpenEM starts it with all of that switched off and
throws away an answer in which it used any of it; [`docs/chat.md`](chat.md) lists what is switched off.

The pieces behind the page also work on their own from Python:

- **Lumped ports** (`openem.rf`): a voltage source with a series resistance across the gap between two
  conductors, which is how a microstrip line or a patch antenna is fed. `rf.solve` returns
  S-parameters, input impedance and VSWR and writes Touchstone files; `rf.solve_together` drives
  several ports in one run, each with an amplitude, a phase and a delay of its own, which is how an
  antenna array or a circularly polarized antenna with two feeds is driven.
- **Wave ports** (`openem.rf.WavePort`): a mode of a rectangular or round waveguide, a coaxial cable, a
  microstrip or a coplanar line, sent into the structure, with the S-parameters relative to that mode.
  They work beside lumped ports in one simulation, and `rf.solve_together` drives several of either kind at
  the same time. Of the two modes that a round or a square guide has with the same index, a port takes the one
  whose field points along its `polarization`. A guide may also feed an antenna from outside the domain:
  the far field then leaves out what runs inside the guide. `PortData.step_reflection` turns S-parameters
  into the reflection of a step and the impedance along the line, which shows where a connector or a bend
  reflects, and `rf.between` gives a smooth curve between a few frequencies. The port of a line gives the
  characteristic impedance of the line over frequency (`reference_impedance`), and `s_referred_to(50)` the
  S-parameters that a measurement in a 50 ohm system shows. `attenuation` is what the mode loses along its
  guide, in the media and in the walls, per metre; within 0.5 % of what a run loses between two ports.
- **Networks** (`openem.network`): lines, resistors, inductors, capacitors and blocks with known S-parameters,
  from a simulation or a Touchstone file, joined at their nodes. A connector or a bend that was simulated can
  so be put at the end of a line that is too long to simulate.
- **Models of other programs** (`openem.migrate`): `python -m openem.migrate model.mph -o model.json` turns a
  COMSOL model into a description: bodies, materials, walls, ports and frequencies, with a report on what
  became of every feature. An `.mph` file of COMSOL 6.3 or later also holds its finished geometry, imported
  bodies and parts of a library included. A sweep leaves the geometry of its last value in the file. The
  importer notices that, draws the geometry again with the parameters of the model where it knows all steps,
  and otherwise stops and asks to build the geometry again in COMSOL. Of any version it reads the model saved
  as "Model File for Java", `model.java`, and draws the geometry by its steps. A feature that it cannot take
  over is an error, not a silent omission. So far it reads models with ports, periodic cells lit by a plane
  wave, a plane wave that falls on a body, also on or in layers without end, a beam or a wave that comes in
  through an open side, bodies in open space (models with boundary elements), studies for eigenfrequencies
  and studies in time, in three dimensions, in a plane (one cell deep) or drawn in a plane and turned around
  an axis (a
  quarter of the turned body). A study in time gets the band that it names for its results, or else that of
  its pulse. Of the 181 public RF and wave optics models, 84 convert as a whole: 82 from the file alone, one
  in its third study (`--study 3`), and one whose file names no frequencies, so that the band has to be given
  with `--band`. What a study switches off, physics or single features, is left out of its model, and the
  report says so. Solved on the mesh that the importer chooses, all of them run to a result: 64 agree with the
  published page (a frequency within 0.5 %, a gain or an S-parameter within about 0.3 dB, or a whole curve
  within 0.03 on average), 17 show the same behaviour with a larger difference, and for three the page has no
  number to compare with. Of a sweep or an optimization the converted model has the first or the starting
  design. Finding faces needs `pip install gmsh`. Geometry files that a Java file imports (`.mphbin`,
  `.mphtxt`) are read when they lie beside it. Other bodies that the file does not hold, such as parts of a
  library, or that the importer does not draw
  come with `--geometry all.mphbin`: every COMSOL exports the entire finalized geometry in this format (Geometry
  > Export), with its exact surfaces and its own numbers of the domains and faces. `--shape imp1=body.mphbin`
  brings what one feature leaves, and both take STEP files too. Without Gmsh, `--geometry mesh.mphtxt` takes the
  mesh that COMSOL exports as text (Mesh > Export, with "Export selections"): flat, round, conical and spherical
  faces come back as what they are, others are as fine as the mesh. The files can also simply follow the project
  on the command line, or be sent together to the page of `openem serve`, which puts the report in its chat.
  A permittivity that follows a formula, a function or a Drude-Lorentz model over the band becomes a table of
  it; a function that has its values in a text file finds them where that file lies beside the model.
- **Import of HFSS designs**: the PyAEDT script that draws a design, `python -m openem.migrate design.py`, becomes
  a description with its bodies, sheets, lumped and wave ports, boundary conditions, setups and sweeps, for driven
  and eigenmode solutions. A layout that the script draws layer by layer with PyEDB comes along, with the ports
  between its layers. The script is read and never run. Parts from 3D components, imported CAD files or an
  existing project are not in a script. A project file, `python -m openem.migrate project.aedt` or `.aedtz`, comes
  with its variables, its materials, bodies that were united, subtracted, copied, moved or swept, and the faces on
  which its ports and conditions lie. Imported bodies, 3D components, lines with arcs or splines and finite arrays
  are refused, and so are designs that are not solved here, such as SBR+ or Q3D. The page of `openem serve` takes
  scripts and `.aedt` files.
- **Materials that change over the band** (`"permittivity_table"` in a description): rows of frequency or
  wavelength, real and imaginary part, as measured or from a formula. Both solvers take the same sum of a few
  damped resonances in its place, none of which can give power back at any frequency, and the notes of the build
  say how close it comes to the table.
- **Modes of a cross-section** (`"modes": {"axis": "z"}` in a description): effective index, group index, loss
  per metre, effective area and line impedance of what travels along a fibre, a guide or a cable, without a run
  in time.
- **Resonances** (`openem.resonance`, or `"resonances": {}` in a description): frequency and quality factor of
  everything that rings in a band (the eigenmodes), in cavities, filters, photonic crystals, periodic cells and
  ring resonators.
- **A mesher** (`openem.mesh`, `openem.scene.meshing`): grid lines on every interface, a given number of
  cells per wavelength in each material, a least number of cells across thin layers, neighbouring
  cells that differ by at most a factor of 1.4, and grid lines placed around the edges of thin
  conducting sheets and of films with a resistance so that a strip acts as wide as it is drawn.
- **Far field** (`openem.farfield`): radiation pattern, directivity, gain and radiation efficiency
  from the field on a box around the structure, with image theory for a ground plane. For a structure in
  or on layers without end across any axis (substrates, films, a conductor, with or without a loss) it is
  the field in the half spaces on their two sides, in a description as well (`farfield.over_layers`).
- **Scattering** in a description: a plane wave that fills a box around an object, which leaves the scattered
  field alone outside it, and from the far field the radar cross-section in every direction and the
  scattering, absorption and extinction cross-sections. The background may be any lossless medium. The
  wave may arrive at an angle, and the box may stand in layers: a substrate, a film or a conducting ground.
  A plane wave, here and on periodic structures, may also be circularly polarized.
- **Power absorbed in tissue** (`openem.sar`): the power per volume that a lossy body takes from the field, and
  the specific absorption rate averaged over a cube of a given mass, such as 1 g or 10 g. At the surface of
  a body the rule is simpler than that of IEC/IEEE 62704-1; the module says how.
- **Gaussian beams** in a description: straight on or at an angle, with the waist anywhere along the beam, round
  or the same all along one axis.
- **Periodic structures** in a description: a plane wave that arrives at an angle, a phase between
  the cells of a phased array (the reflection of an element inside the scanned array), and the
  power and angle of every diffraction order, on the GPU and on the numpy solver.
- **Curved conductors** (`openem.scene.conformal`): with `"conformal": true` in the `mesh` of a
  description, the surface of a sphere, a cylinder or a tilted block cuts the cells where it is drawn
  instead of following their edges (the method of Dey and Mittra). On the same grid the backscatter of
  a conducting sphere is then off by 0.6 % instead of 8.7 % (rms over ka = 0.8 to 7.7), for 43 % more
  time steps. A metal with a loss loses what its true surface does (`openem.scene.cut_loss`): with 24
  cells across, the quality factors of a cylinder and of a hollow sphere are within 1 %, and the loss of a
  coaxial line is off by 0.7 % (rms over its place on the grid, 1.9 % at worst). The medium beside the surface
  may be dispersive. It is off by default.
- **Outer edges of conductors** (`openem.scene.corners`): with `"corners": true` beside
  `"conformal": true`, the field at the edges of metal boxes and polygons is taken as it is there, singular,
  instead of uniform over a cell. The capacitance of a strip ten times as wide as thick between two planes is
  then off by 0.14 % with one cell through the strip and by 0.02 % with four, instead of 3.8 and 0.6 %, and
  its loss by 0.8 and 0.2 %, instead of 26 and 16 % too little. It is off by default, and less good in
  these cases (see [the limitations](limitations.md)): bars turned on the grid, a foil with cells beside it that
  are much wider than it is thick, and the points where three edges meet. The time step is that of the conformal treatment: 43 % more steps.
- **Large scatterers** (`openem.scene.wavespeed`): a wave on the grid is a little slower than the true one,
  and the error of its phase grows with the size of the object. With
  `attrs={"openem": {"compensate_wave_speed": True}}` a simulation of `openem.em` or Tidy3D records its
  fields at the slightly lower frequency where the wave on the grid has the true wavelength, and gives them
  back under the frequency asked for. The far field of a conducting sphere of 4 wavelengths radius at 20
  cells per wavelength is then off by 1.8 % instead of 7.2 %, at the same cost; that of a dielectric sphere
  (radius 2 wavelengths, index 1.5) by 14 % instead of 34 %, because the wave inside it is not corrected.
  It is off by default, and works with field, flux and projection monitors.
- **Subpixel averaging** (`openem.mixing`): the permittivity of a cell cut by an interface, computed by
  OpenEM itself. It is used when `tidy3d-extras` is not installed or not licensed, and
  `OPENEM_SUBPIXEL=native` selects it in any case.
  A surface that is slanted or curved couples the three components of the field to each other.
  `OPENEM_AVERAGING=tensor` takes this coupling into the update (`openem.slanted`) instead of keeping each
  component by itself. Against exact values for bodies of index 3.46 in air, the lowest wave along plates turned
  by 45 degrees is then off by 0.5 % instead of 2.2 % at 17 cells per wavelength, and the permittivity that a
  lattice of balls adds by 3.5 % instead of 13.4 % at 3 cells to the radius; the error falls with the square
  of the cell. With the option, cells that only flat faces cut are put together as layers as well, which costs no
  time in the update. That counts where a wall does not lie on a grid line: for the static field around the foot
  of an upright wall, where silicon, glass and air meet, the potential is off by 0.08 to 0.10 % instead of
  0.29 to 0.32 % at 8 cells from the foot to the edge of the square. It is off by default: for a ring and a
  sphere at 12 to 20 cells per wavelength the usual rule comes nearer, because its error and that of the grid
  have opposite signs there, and so it is with the index of a single waveguide. Runs took 11 to 26 % longer,
  and one of 32 million cells 50 %. It covers lossless dielectrics without dispersion; other materials keep the
  usual rule, and gradients are not offered with it.

[`docs/chat.md`](chat.md) describes the page, the description format and these pieces.

## Finite elements

`openem.fem` solves the same simulation with finite elements, one frequency at a time:

```python
from openem import fem
result = fem.run(sim, ports, freqs=np.linspace(1e9, 5e9, 9))    # an openem.rf.PortData, as from rf.solve
data = fem.run(sim)                                             # a plane wave or a mode source: fields, fluxes, far fields
found = fem.modes(sim, near=9.7e9, count=3)                     # resonances with their quality factors
```

Edge elements of order 1 to 3 on tetrahedra with curved sides, lumped ports, wave ports and ring ports of
cables, lumped elements, walls and sheets of real metals, matched layers, symmetry planes, and any frequency
down to 1 Hz. The mesh comes from Gmsh (`pip install gmsh`) and the system is solved on the GPU by cuDSS
(`pip install nvidia-cudss-cu12`); both are optional, and without a GPU scipy solves small models. It suits
structures with fine details or curved conductors and sharp resonances, and a second opinion on a result of
the FDTD solver, which stays the default. On the chat page one click changes the solver of a model, and in a
description `"solver": "fem"` does; the results come in the same form. Mode monitors work on the guide of a
mode source. Before it solves, the mesh is compared with the drawing: a body that Gmsh has lost is named in an
error. See [`docs/finite_elements.md`](finite_elements.md).

## What it covers

| | |
|---|---|
| **Media** | `Medium` (with `conductivity`), anything that reduces to `PoleResidue` (`Lorentz`, `Drude`, `Sellmeier`, `Debye`, and the spatially varying `CustomPoleResidue`, `CustomLorentz`, `CustomDrude`, `CustomSellmeier`), `CustomMedium`, `AnisotropicMedium` (diagonal), `FullyAnisotropicMedium` (full tensor, staircased), `PECMedium` on structures, `LossyMetalMedium` (a perfect conductor whose surfaces lose power with the surface resistance of the middle of its band; `HammerstadSurfaceRoughness` and `HuraySurfaceRoughness` make them rough), sheets without a thickness (`Medium2D`, `PEC2D`, `Graphene`) through their volumetric equivalent, which a description also takes as a film by its `sheet_resistance` in ohm per square and, where the charges are slow to follow as in graphene, a `sheet_inductance` in henry per square, `PMCMedium`, time-modulated media (`modulation_spec`), and nonlinear ones (`nonlinear_spec`: `NonlinearSusceptibility`, `KerrNonlinearity`, `TwoPhotonAbsorption` with its free carriers, and in `openem.em` `SecondOrderSusceptibility`, which doubles the frequency of a wave). In `openem.em` a medium can also be magnetic: a `permeability`, one number or one per axis, with a `magnetic_conductivity` for the loss, one that depends on the frequency (`Lorentz`, `Drude`, any `PoleResidue`), or that of a `Ferrite` in a static field. One simulation can hold several of these kinds. `em.material_library` has the metals, glasses and crystals whose optical constants were published as a formula |
| **Shapes** | `Box`, `Sphere`, `Cylinder` and `PolySlab` (with slanted side walls), `TriangleMesh`, `GeometryGroup`, `GeometryArray`, `ClipOperation` and `Transformed` |
| **Grid** | `UniformGrid`, `CustomGrid`, `CustomGridBoundaries`, `QuasiUniformGrid` and `AutoGrid`, with `override_structures`, `snapping_points` and `layer_refinement_specs` |
| **Boundaries** | `PML` / `StablePML` (CPML), `Absorber`, `Periodic`, `BlochBoundary`, `PECBoundary`, `PMCBoundary`, mirror `symmetry` planes, and absorbing planes for one wave or one mode: `ABCBoundary` and `ModeABCBoundary` on the outer walls, `InternalAbsorber` inside, and the `PECFrame` around a mode source |
| **Sources** | `PlaneWave` (normal and oblique, with a fixed wave vector along the surface or with a fixed angle over the whole band; over the whole cross-section or from a rectangle), `ModeSource` (also in a bend, and in a waveguide that crosses its plane at an angle), `PointDipole`, `UniformCurrentSource`, `GaussianBeam`, `AstigmaticGaussianBeam`, `ThinLensBeam`, `TFSF` (at any angle, also in layers), `CustomFieldSource`, `CustomCurrentSource`, and any mix of them |
| **Lumped elements** | `LumpedResistor`, `CoaxialLumpedResistor`, and `LinearLumpedElement` with an `RLCNetwork` or an `AdmittanceNetwork` |
| **Ports** | lumped ports (`openem.rf.LumpedPort`) and wave ports that feed a mode of a waveguide, a cable or a line (`openem.rf.WavePort`, for simulations of `openem.em`), also mixed: S-parameters, input impedance of the lumped ones, several driven in one run, the response to a step or a pulse, Touchstone export |
| **Monitors** | `FluxMonitor` (plane or box), `FluxTimeMonitor`, `FieldMonitor`, `FieldTimeMonitor`, `ModeMonitor`, `ModeSolverMonitor`, `ModeTimeMonitor`, `PermittivityMonitor`, `MediumMonitor`, `AuxFieldTimeMonitor` (the free carriers), `DiffractionMonitor`, the overlap with a beam (`GaussianOverlapMonitor`, `AstigmaticGaussianOverlapMonitor`, `ThinLensOverlapMonitor`), clouds of points (`PointCloudFieldMonitor`, `PointCloudPermittivityMonitor`), `DipoleEmissionMonitor`, and field projection monitors (angles, a distant plane, k-space, and `DirectivityMonitor`; in two dimensions as well) |
| **Gradients** | for `openem.em`, the discrete adjoint of OpenEM (`openem.gradient`): any parameter that moves a shape or changes a permittivity, a conductivity or the strength of a pole, and every value of a `CustomMedium`, for objectives made of mode amplitudes, fluxes, fields at points, on lines, planes and in volumes, diffraction orders, port quantities (S-parameters, voltages, impedances) and far fields. For a `td.Simulation`, the adjoint behind Tidy3D's autograd interface: permittivity, conductivity, `CustomMedium` pixels, and the parameters of `Box` / `Cylinder` / `PolySlab` / `GeometryGroup` |

Everything outside this list fails closed — the scene builder raises `NotImplementedError` rather than
quietly substituting something else.
