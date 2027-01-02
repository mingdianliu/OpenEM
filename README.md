# OpenEM

[English](README.md) · [简体中文](README.zh-CN.md)

A CUDA FDTD solver for electromagnetic simulations on one local GPU — fp32, Yee grid, single card. A
simulation is a Python script written with OpenEM's own objects (`openem.em`), a description in plain
JSON, or a conversation with a language model in the browser. It can also be a Tidy3D `Simulation`: after
`openem.install()`, `tidy3d.web.run(sim)` and the `grad` of tidy3d's autograd interface run on that GPU,
and an existing notebook needs no edits.

OpenEM is one of the fastest open-source FDTD solvers: on one GPU it updates 19 to 28 billion cells per
second on grids of 16 million cells and more, and among the five open-source codes measured under
[Speed](#speed) it is the fastest on the largest grid with a dispersive medium or with frequency-domain
monitors.

It is an independent research project. Tidy3D's results are the reference that OpenEM checks its optical
simulations against, and OpenEM is not affiliated with or endorsed by Flexcompute, who make Tidy3D.

> **Tidy3D is optional.** Simulations made with `openem.em`, with a description or in the chat use
> OpenEM's own mesher, subpixel averaging and waveguide mode solver, and nothing of Tidy3D has to be
> installed for them. A `td.Simulation` is treated differently: OpenEM takes the grid, the geometry
> rasterization and the material arrays **directly from what the Tidy3D client has already computed**
> and only does the time stepping, the boundaries, the source injection and the monitor readout. This is
> deliberate: with both sides fed the same discretization (with subpixel averaging on, the default; see
> Limitations for staircasing), a difference in the results can only come from the solver itself —
> otherwise you cannot tell a modelling difference from a solver difference.

## Install

```bash
git clone <repository url>
cd OpenEM
pip install -e ".[gpu]"           # or: pip install -e .   if cupy is already installed
pip install -e ".[gpu,tidy3d]"    # to run scripts and notebooks written for Tidy3D as well
```

Requirements: Python ≥ 3.10, NumPy, SciPy, xarray, and an NVIDIA GPU with CUDA 12 or newer
plus `cupy-cuda12x` ≥ 13 (that is what the `gpu` extra pulls in). The `tidy3d` extra installs version
2.12.0, the one everything here was validated with; 2.13 is not supported yet. The CUDA kernels are
compiled by
cupy on first use, so there is no build step and no `nvcc` needed at install time. On a machine
without a GPU the package still imports and the tests that do not need CUDA still run (that is the
configuration CI uses). There, `OPENEM_ENGINE=cpu` selects a numpy solver that is far slower and
covers nearly all of the table below; gradients for Tidy3D scripts need the GPU. See
[`docs/chat.md`](docs/chat.md).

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
throws away an answer in which it used any of it; [`docs/chat.md`](docs/chat.md) lists what is switched off.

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
- **Models of other programs** (`openem.migrate`): `python -m openem.migrate model.java -o model.json` turns a
  COMSOL model saved as "Model File for Java" into a description: bodies, materials, walls, ports and
  frequencies, with a report on what became of every feature. A feature that it cannot take over is an
  error, not a silent omission. So far it reads models with ports, periodic cells lit by a plane wave, a plane
  wave that falls on a body, also on or in layers without end, a beam or a wave that comes in through an open
  side, and studies for eigenfrequencies, in three dimensions, in a plane (one cell deep) or drawn in a plane
  and turned around an axis (a quarter of the turned body). Of the 181 public RF and wave optics models, 67
  convert as a whole from the file alone; five of them have a file that names no frequencies, so the band
  has to be given with `--band`. Solved on the mesh that the importer chooses, all of them run to a result:
  51 agree with the published page (a frequency within 0.5 %, a gain or an S-parameter within about 0.3 dB,
  or a whole curve within 0.03 on average), 14 show the same behaviour with a larger difference, and for two
  the page has no number to compare with. Of a sweep or an optimization the converted model has the first or the
  starting design. Finding faces needs `pip install gmsh`. Bodies that the file does not hold
  (imported ones, parts of a library) or that the importer does not draw come from STEP files:
  `--shape imp1=body.step` for what one feature leaves, `--geometry all.step` for the whole geometry. COMSOL writes STEP files with its CAD
  Import Module, its Design Module or a LiveLink for a CAD program. Without those, `--geometry mesh.mphtxt` takes
  the mesh that COMSOL exports as text (Mesh > Export, with "Export selections"): it holds COMSOL's own numbers
  of the faces, so neither Gmsh nor a list of numbers is needed. Flat, round, conical and spherical faces come
  back as what they are; others are as fine as the mesh. The files can also simply follow the project on the
  command line, or be sent together to the page of `openem serve`, which puts the report in its chat.
- **Import of HFSS designs**: the PyAEDT script that draws a design, `python -m openem.migrate design.py`, becomes
  a description with its bodies, sheets, lumped and wave ports, boundary conditions, setups and sweeps, for driven
  and eigenmode solutions. A layout that the script draws layer by layer with PyEDB comes along, with the ports
  between its layers. The script is read and never run. Parts from 3D components, imported CAD files or an
  existing project are not in a script. A project file, `python -m openem.migrate project.aedt` or `.aedtz`, comes
  with its variables, its materials, bodies that were united, subtracted, copied, moved or swept, and the faces on
  which its ports and conditions lie. Imported bodies, 3D components, lines with arcs or splines and finite arrays
  are refused, and so are designs that are not solved here, such as SBR+ or Q3D. The page of `openem serve` takes
  scripts and `.aedt` files.
- **Modes of a cross-section** (`"modes": {"axis": "z"}` in a description): effective index, group index, loss
  per metre, effective area and line impedance of what travels along a fibre, a guide or a cable, without a run
  in time.
- **Resonances** (`openem.resonance`, or `"resonances": {}` in a description): frequency and quality factor of
  everything that rings in a band (the eigenmodes), in cavities, filters, photonic crystals, periodic cells and
  ring resonators.
- **A mesher** (`openem.mesh`, `openem.scene.meshing`): grid lines on every interface, a given number of
  cells per wavelength in each material, a least number of cells across thin layers, neighbouring
  cells that differ by at most a factor of 1.4, and grid lines placed around the edges of thin
  conducting sheets so that a strip acts as wide as it is drawn.
- **Far field** (`openem.farfield`): radiation pattern, directivity, gain and radiation efficiency
  from the field on a box around the structure, with image theory for a ground plane. For a structure in
  or on layers without end across any axis (substrates, films, a conductor, with or without a loss) it is
  the field in the half spaces on their two sides, in a description as well (`farfield.over_layers`).
- **Scattering** in a description: a plane wave that fills a box around an object, which leaves the scattered
  field alone outside it, and from the far field the radar cross-section in every direction and the
  scattering, absorption and extinction cross-sections. The background may be any lossless medium. The
  wave may arrive at an angle, and the box may stand in layers: a substrate, a film or a conducting ground.
  A plane wave, here and on periodic structures, may also be circularly polarized.
- **Gaussian beams** in a description: straight on or at an angle, with the waist anywhere along the beam, round
  or the same all along one axis.
- **Power absorbed in tissue** (`openem.sar`): the power per volume that a lossy body takes from the field, and
  the specific absorption rate averaged over a cube of a given mass, such as 1 g or 10 g. At the surface of
  a body the rule is simpler than that of IEC/IEEE 62704-1; the module says how.
- **Periodic structures** in a description: a plane wave that arrives at an angle, a phase between
  the cells of a phased array (the reflection of an element inside the scanned array), and the
  power and angle of every diffraction order, on the GPU and on the numpy solver.
- **Curved conductors** (`openem.scene.conformal`): with `"conformal": true` in the `mesh` of a
  description, the surface of a sphere, a cylinder or a tilted block cuts the cells where it is drawn
  instead of following their edges (the method of Dey and Mittra). On the same grid the backscatter of
  a conducting sphere is then off by 0.6 % instead of 8.7 % (rms over ka = 0.8 to 7.7), for 43 % more
  time steps. A metal with a loss loses what its true surface does (`openem.scene.cut_loss`): with 24
  cells across, the quality factors of a cylinder and of a hollow sphere are within 1 %, and the loss of a
  coaxial line is off by 0.7 % (rms over its place on the grid, 1.9 % at worst). It is off by default.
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

[`docs/chat.md`](docs/chat.md) describes the page, the description format and these pieces.

## Finite elements

`openem.fem` solves the same simulation with finite elements, one frequency at a time:

```python
from openem import fem
result = fem.run(sim, ports, freqs=np.linspace(1e9, 5e9, 9))    # an openem.rf.PortData, as from rf.solve
data = fem.run(sim)                                             # a plane wave: fields, fluxes, far fields
found = fem.modes(sim, near=9.7e9, count=3)                     # resonances with their quality factors
```

Edge elements of order 1 to 3 on tetrahedra with curved sides, lumped ports, wave ports and ring ports of
cables, lumped elements, walls and sheets of real metals, matched layers, symmetry planes, and any frequency
down to 1 Hz. The mesh comes from Gmsh (`pip install gmsh`) and the system is solved on the GPU by cuDSS
(`pip install nvidia-cudss-cu12`); both are optional, and without a GPU scipy solves small models. It suits
structures with fine details or curved conductors and sharp resonances, and a second opinion on a result of
the FDTD solver, which stays the default. On the chat page one click changes the solver of a model, and in a
description `"solver": "fem"` does; the results come in the same form. Mode monitors are not supported yet. See
[`docs/finite_elements.md`](docs/finite_elements.md).

## What it covers

| | |
|---|---|
| **Media** | `Medium` (with `conductivity`), anything that reduces to `PoleResidue` (`Lorentz`, `Drude`, `Sellmeier`, `Debye`, and the spatially varying `CustomPoleResidue`, `CustomLorentz`, `CustomDrude`, `CustomSellmeier`), `CustomMedium`, `AnisotropicMedium` (diagonal), `FullyAnisotropicMedium` (full tensor, staircased), `PECMedium` on structures, `LossyMetalMedium` (a perfect conductor whose surfaces lose power with the surface resistance of the middle of its band; `HammerstadSurfaceRoughness` and `HuraySurfaceRoughness` make them rough), sheets without a thickness (`Medium2D`, `PEC2D`, `Graphene`) through their volumetric equivalent, which a description also takes as a film by its `sheet_resistance` in ohm per square and, where the charges are slow to follow as in graphene, a `sheet_inductance` in henry per square, `PMCMedium`, time-modulated media (`modulation_spec`), and nonlinear ones (`nonlinear_spec`: `NonlinearSusceptibility`, `KerrNonlinearity`, `TwoPhotonAbsorption` with its free carriers, and in `openem.em` `SecondOrderSusceptibility`, which doubles the frequency of a wave). In `openem.em` a medium can also be magnetic: a `permeability`, one number or one per axis, with a `magnetic_conductivity` for the loss, one that depends on the frequency (`Lorentz`, `Drude`, any `PoleResidue`), or that of a `Ferrite` in a static field. One simulation can hold several of these kinds. `em.material_library` has the metals, glasses and crystals whose optical constants were published as a formula |
| **Shapes** | `Box`, `Sphere`, `Cylinder` and `PolySlab` (with slanted side walls), `TriangleMesh`, `GeometryGroup`, `GeometryArray`, `ClipOperation` and `Transformed` |
| **Grid** | `UniformGrid`, `CustomGrid`, `CustomGridBoundaries`, `QuasiUniformGrid` and `AutoGrid`, with `override_structures`, `snapping_points` and `layer_refinement_specs` |
| **Boundaries** | `PML` / `StablePML` (CPML), `Absorber`, `Periodic`, `BlochBoundary`, `PECBoundary`, `PMCBoundary`, mirror `symmetry` planes, and absorbing planes for one wave or one mode: `ABCBoundary` and `ModeABCBoundary` on the outer walls, `InternalAbsorber` inside, and the `PECFrame` around a mode source |
| **Sources** | `PlaneWave` (normal and oblique, with a fixed wave vector along the surface or with a fixed angle over the whole band), `ModeSource` (also in a bend, and in a waveguide that crosses its plane at an angle), `PointDipole`, `UniformCurrentSource`, `GaussianBeam`, `AstigmaticGaussianBeam`, `ThinLensBeam`, `TFSF` (at any angle, also in layers), `CustomFieldSource`, `CustomCurrentSource`, and any mix of them |
| **Lumped elements** | `LumpedResistor`, `CoaxialLumpedResistor`, and `LinearLumpedElement` with an `RLCNetwork` or an `AdmittanceNetwork` |
| **Ports** | lumped ports (`openem.rf.LumpedPort`) and wave ports that feed a mode of a waveguide, a cable or a line (`openem.rf.WavePort`, for simulations of `openem.em`), also mixed: S-parameters, input impedance of the lumped ones, several driven in one run, the response to a step or a pulse, Touchstone export |
| **Monitors** | `FluxMonitor` (plane or box), `FluxTimeMonitor`, `FieldMonitor`, `FieldTimeMonitor`, `ModeMonitor`, `ModeSolverMonitor`, `ModeTimeMonitor`, `PermittivityMonitor`, `MediumMonitor`, `AuxFieldTimeMonitor` (the free carriers), `DiffractionMonitor`, the overlap with a beam (`GaussianOverlapMonitor`, `AstigmaticGaussianOverlapMonitor`, `ThinLensOverlapMonitor`), clouds of points (`PointCloudFieldMonitor`, `PointCloudPermittivityMonitor`), `DipoleEmissionMonitor`, and field projection monitors (angles, a distant plane, k-space, and `DirectivityMonitor`; in two dimensions as well) |
| **Gradients** | for `openem.em`, the discrete adjoint of OpenEM (`openem.gradient`): any parameter that moves a shape or changes a permittivity, a conductivity or the strength of a pole, and every value of a `CustomMedium`, for objectives made of mode amplitudes, fluxes, fields at points, on lines, planes and in volumes, diffraction orders, port quantities (S-parameters, voltages, impedances) and far fields. For a `td.Simulation`, the adjoint behind Tidy3D's autograd interface: permittivity, conductivity, `CustomMedium` pixels, and the parameters of `Box` / `Cylinder` / `PolySlab` / `GeometryGroup` |

Everything outside this list fails closed — the scene builder raises `NotImplementedError` rather than
quietly substituting something else.

## Validation

**Optical examples, with the results of Tidy3D's solver as the reference.**

- **122 notebooks** from the Tidy3D example library, each run end to end and compared number by number
  and figure by figure with the reference output: **86 agree**, **16 agree within a wider band**, and
  **20 differ only in the trajectory** a non-convex optimizer walks (forward results and the first-step
  gradient still line up). The per-notebook table, with the actual numbers, is in
  [`docs/validation.md`](docs/validation.md); 17 further notebooks are held back and the reasons are
  listed there too.
- **23 golden simulations** (`tools/golden.py`) compared **bit for bit** against the baseline. Only the
  flux-objective gradient carries a tolerance, for the reason under Limitations.
- The test suite covers the solver piece by piece (`pytest tests`); the CUDA tests skip on a machine
  without a GPU.
- Times of 118 of these simulations, beside those of Tidy3D: [`docs/performance.md`](docs/performance.md).
  Its times start when the finished scene is handed to the solver. Turning a simulation into material
  arrays and solving its waveguide modes, which the processor does, come on top; the page also gives
  the time of complete runs, from the call to the data.
- What "agree" means, and the band behind each verdict: the table at the top of
  [`docs/validation.md`](docs/validation.md).

**Lines, circuits and antennas, against closed forms, a measurement and a second solver.**
[`validation/`](validation/README.md) holds 179 simulations of microwave structures, written in the
description format of the chat interface and meshed by OpenEM itself. All of them together take
about twenty-one minutes on one GPU.

- **Microstrip lines.** The characteristic impedance of a 50 Ω line is 0.92 % from the closed form
  with four cells across the strip and 0.26 % with 24 (13.3 % and 2.5 % without the mesh rule for the
  edges of conducting sheets). The effective permittivity is within 1.0 % on three boards, and the
  attenuation of a lossy line within 6 %.
- **Coupled lines.** The odd-mode impedance is 1.40 % from a static solution of the cross section
  with six cells across the strip (15.1 % without the mesh rule for the gap between the strips).
- **A coplanar line.** With gaps of 0.1 to 0.4 mm between the strip and the two sheets beside it,
  the impedance of a coplanar line over a ground plane is within 1.3 % of a static solution of
  its cross section on 8 to 24 cells across the strip, and its effective permittivity within
  1.0 %.
- **A stripline.** The impedance of a 50 Ω stripline is within 0.4 % of a static solution of its
  cross section on 6 to 24 cells across the strip with as many cells across each of its two
  layers, and 0.7 to 2.1 % low with half as many. On every one of these meshes it is within
  0.002 % of the static field on the grid lines of the run: what is left is the mesh, not the
  solver.
- **Circuits and antennas.** The line-fed patch of Sheen et al. resonates at 7.592 GHz; the
  measurement in the paper is 7.5 GHz. A strip dipole and a monopole have a directivity of 2.150 and
  5.159 dBi, against 2.102 and 5.112 dBi from thin-wire theory, and a radiation efficiency of 0.998.
- **A line through a via.** A 50 Ω line changes sides of its ground plane through a via, from 1 to
  20 GHz. From cells of 0.2 mm around the via to cells of 0.025 mm the S-parameters move by 0.021.
  The power the ports do not get back leaves through a closed box around the model within 0.44 %
  of the available power, once the power is counted that the resistive sheets of the two ports
  take beyond their voltage (0.8 % at 10 GHz, 2.3 % at 20 GHz). A round via, which the grid draws
  in steps, settles as fast, and is within 0.012 of a square post of 0.85 times its diameter.
- **Conductors of a real metal.** With walls of copper, the attenuation of a rectangular
  waveguide is within 0.8 % of the closed form from 8 to 12 GHz and the quality factor of a
  cavity within 0.2 %, for the surface resistance of the middle of the band. A cylindrical
  cavity, whose side wall the grid draws in steps, is within 0.8 % in two modes with 30 to 120
  cells across its diameter. The attenuation of a coaxial line comes out 2.9 % low with 36
  cells across its hole and 0.3 % low with 72, and a shorted section of it resonates within
  0.06 % of the closed form. What is left is the rod, which loses less in steps: the static
  fields of the cross section on the same grid give the quality factor of that section within
  0.08 % of the solver's.
  On a 50 Ω
  microstrip line the loss in the ground plane is within 6.4 % of that of the line as it is
  built. The loss in the strip hangs on its two rims, where the thickness of the foil stops the
  current: with the thickness of the foil given (35 µm) it is within 3.2 % on 6 to 24 cells
  across the strip, and the conductors of the whole line within 4.0 %. Two such lines 0.4 mm
  apart, whose rims face each other across two to six cells, are within 4.3 % of the pair as it
  is built in the even mode and within 2.4 % in the odd mode. The conductors of a coplanar line
  over a ground plane, whose strip faces a sheet across 0.1 to 0.4 mm on either side, are within
  3.7 % together, though the sheets alone lose up to 11 % too little. A stripline of that foil
  loses within 0.9 % of what the line with a strip 35 µm thick loses on a metre: the conductors
  of the simulation have up to 6.1 % more resistance and the line 4.8 % more impedance, because
  a sheet has no thickness in the field. As a sheet without thickness the strip of the
  microstrip line loses 30 to 43 % too little (see Limitations).
- **A second solver.** Thirty-three of the cases were solved again by
  [openEMS](https://www.openems.de), an FDTD code written independently, on the same grid lines.
  The resonances of the antennas agree within 0.01 %, their directivities within 0.02 dB, and the
  complex S-parameters of all thirty-three within 0.0001 to 0.064 over the band.
- **An array with every element driven.** The patch set 2 × 2 to 16 × 16 times on one board, all
  ports driven in one run and steered by delays (`rf.solve_together`). The gain stays within
  0.16 dB of a uniformly lit aperture of the same size. openEMS gives the same gain within
  0.008 dB and the same active reflection in the band of the element within 0.017. With 256
  ports and 28 million cells the time loop takes 21 s on one H800 and the whole run 73 to
  110 s; for the same simulated time the fastest processor engine of openEMS on 60 cores takes
  8 times as long.
- **Structures that repeat.** Forty-two more runs are cells with periodic sides: a plane wave
  at 27° to 82°, a phase between the cells of an array, and the diffraction orders. What a slab
  reflects and passes at an angle is within 0.0049 of the formula of a layer with 20 cells per
  wavelength and within 0.0014 with 40. A grating of strips as wide as its gaps does to the two
  polarizations what Babinet's principle says, within 0.0024 with 40 cells per wavelength. The
  reflection of a cell with a phase between the cells is the one that a row of six cells with
  plain periodic sides gives, within 5 × 10⁻⁸, and a monopole between neighbours in antiphase is
  within 0.0025 of openEMS on the same cell between four conducting walls. The numpy solver
  gives the same S-parameters and fluxes within 6 × 10⁻⁸.
- **Structures that other programs publish.** Six of the tutorials of openEMS and five microwave
  examples from the pages of Tidy3D (patches, filters, a transition, a horn, a sphere, a
  coplanar line with a fence of vias): sixty-four runs on two to four meshes each, set beside
  the tutorial's own script or the numbers of the page. Fourteen of them were repeated by
  openEMS on OpenEM's grid, with the complex S-parameters within 0.076. On one of those boards
  the second solver showed a defect of OpenEM, since corrected: a conductor whose surface lies
  on grid lines could lose the field components on it to rounding. All 243 validation runs were
  repeated with the correction; 210 are the same to the last bit, and in thirteen of those
  fourteen grids the two solvers now hold the same conducting edges inside the outer faces of
  the grid, edge for edge.

**The assistant, measured.** [`evaluation/`](evaluation/README.md) lets a scripted user give the
assistant of the chat interface thirty tasks (nine antennas, twelve lines and circuits, five
plane-wave problems, four waveguides and cavities) in a detailed and a rough wording, and grades
every step by program against the files of the run. With two language models (GPT-6.3 Astra and
Opus 5.5) and three repeats, 360 episodes:

- The task is solved in 353. Every question about the results is answered right (1,044 of
  1,044), every design is tuned to its target (72 of 72) and every chart shows the curves asked
  for (419 of 419).
- Told the goal without the facts, the assistant asks for them first in 52 of 66 episodes. Without
  the tool that reads finished runs, no design reaches its target (0 of 36). Without the mesh
  warnings, one model still solves the three tasks whose default mesh fails in 18 of 18 episodes,
  the other in 13 of 18.
- The episodes that went wrong exposed gaps in OpenEM itself, which are closed. A ground plane
  listed before its substrate was lost; a run of millions of time steps was refused; the summary
  of a run lacked the transmission and gave the lowest reflection only at a sample of the sweep;
  and nothing warned when two metal edges lay closer together than the cells could hold, which
  cost one model all six of its vias. With that warning both models solve the via in 12 of 12.
- Run again on all thirty tasks after these changes (1,014 more episodes), both models solve
  the task in 180 of 180 episodes with every aid. Without the mesh warnings one model solves
  179 of 180 and the other 167; without the answer the interface gives to a description, 90 of
  90 and 82 of 90. All but one of the lost episodes are vias, quarter-wave sections and round
  cavities, whose default mesh is too coarse. Never given the facts on nineteen of the tasks,
  the assistant asks for them first in 96 of 114 episodes.
- Asked for a Python script against OpenEM in place of the interface (180 more episodes), the
  models write one that builds and runs at the first attempt in 175, and the task is solved in
  176; the four misses are mesh choices, an edge correction that a script turned off and a via
  without cells across its lines. So the interface is not what gets these models to a valid
  setup. It is what asks for missing facts, reads the results, tunes the design and warns about
  the mesh, and it lets a server take a request without executing code that a model wrote.

## Speed

[`benchmarks/`](benchmarks/README.md) times the time loop alone on five canonical problems from one
million to 216 million cells, for OpenEM and four other open-source FDTD codes on the same
machine: [FDTDX](https://github.com/ymahlau/fdtdx), [gprMax](https://github.com/gprMax/gprMax) and
openEMS on the GPU, openEMS and [Meep](https://github.com/NanoComp/meep) on 60 processor cores. In
million cell updates per second, on one NVIDIA H800:

- **OpenEM** does 26,000 to 28,000 in an empty box and 19,000 to 25,000 with an absorber, materials
  and monitors, on grids of 16 million cells and more. Its best is 62 % and 49 % to 56 % of what the
  memory bandwidth of the card (3.22 TB/s, measured) allows for a plain field update; a kernel
  that does that update and nothing else reaches 89 %.
- **No GPU solver is the fastest everywhere.** At 216 million cells gprMax leads in the empty box
  (31,000 against OpenEM's 27,400) and, by 3 %, with an absorber. OpenEM leads with a dispersive
  medium and with frequency-domain monitors, which gprMax does not have.
- **Against gprMax**, from 3.4 million cells on: 0.92 to 1.34 times its cell updates with an
  absorber (ahead up to 43 million cells, level at 64 million, behind above), 1.7 to 1.9 times
  with a dispersive medium and 0.78 to 0.88 in an empty box. At one million cells with an
  absorber OpenEM does three times its updates.
- **Against FDTDX**, from 3.4 million cells on: 1.1 to 1.6 times its cell updates, and 1.9 to 2.4
  times with a dispersive medium. At one million cells FDTDX is ahead in three of the five problems.
- **Against the GPU engine of openEMS**, from 3.4 million cells on: 1.04 to 1.24 times with an
  absorber and materials, 0.91 to 1.13 with monitors, and 0.85 to 1.04 in an empty box, where openEMS
  is ahead at eight of nine sizes.
- **Against 60 processor cores**: five to seven times the cell updates of the fastest open engine
  there (the new processor engine of openEMS), 16 to 65 times those of its established engine and 46
  to 76 times those of Meep, which computes in double precision.
- **OpenEM's own optimizations**, switched off and on one by one, are together worth a factor of 1.7
  to 2.3 wherever there is an absorber and 1.09 in an empty box; the results do not change by a bit.

The comparison is of throughput, not of time to a result, and it has things that go against
OpenEM: on these grids the setup is longer than that of the other solvers (see Limitations). The
runners, every record and how to read them are in [`benchmarks/README.md`](benchmarks/README.md).

## Limitations

- **One GPU.** No multi-GPU and no multi-node. A simulation has to fit on a single card;
  `install()` refuses anything above 80 M cells by default, and `install(max_cells=...)` moves that
  ceiling.
- **OpenEM's own objects cover most of what the solver can run, not all of it.** Class names, field
  names, units and defaults are those of Tidy3D's documented interface, with these gaps and
  differences:
  - a `TriangleMesh` is exact in cells that one flat facet cuts; cells where facets meet at an angle
    take longer, which one notices on a fine grid: 3 s for a ball of 1,280 triangles that is 40
    cells across, 21 s at 200 cells;
  - `ModeSpec(angle_rotation=True)` and the corner finder settings `distance_threshold` and
    `corner_rounding_collapse_extent` are refused;
  - some defaults differ, so that a grid or a set of modes does not change without a word:
    `AutoGrid.min_steps_per_sim_size` is None (10 in Tidy3D), and `ModeSpec.track_freq` is None,
    which takes the value of its `sort_spec`;
  - a `RunTimeSpec` takes the highest refractive index of the simulation, as its documentation says;
    Tidy3D 2.12 takes a mean, so its run is shorter when there are structures;
  - a line through the corners of a thin conducting sheet, which a `LayerRefinementSpec` asks for,
    takes the place of the rule that lets the sheet act as wide as it is drawn
    (`corner_snapping=False` keeps that rule);
  - `em.material_library` has 27 of the 59 materials: graphene and those with a published formula,
    which equal the entries of the same name to 2e-9 (silicon 6e-5). Fits to measured tables are not
    repeated; any `PoleResidue` can be written with its poles.
- **Not simulated:** heat, charge transport in semiconductors and eigenmode expansion. Refused, for a
  `td.Simulation` too: monitors of the fields on the surface of a metal, terminal modes of a
  transmission line and the automatic search for the paths of its voltage and current, and a plane
  wave of a fixed angle beside another source, a monitor in time, an absorber, a conductor with a
  loss, or a medium that is fully anisotropic, nonlinear or modulated.
- **The mode solver of `openem.em`** takes media with a diagonal permittivity; against Tidy3D's, the
  effective index of straight waveguides agrees to 6e-11 on the same grid and that of bent ones to
  3e-3 to 8e-3 at cells of 20 nm, and a waveguide that crosses the plane at an angle converges at
  first order.
- **The low end of a very wide band.** In a band from 1 MHz to 10 GHz the pulse hardly contains the lowest
  frequencies. OpenEM adds what the run did not record, estimates how far off the S-parameters are, and says
  from which frequency on that is less than 0.01. It is an estimate, not a bound: in 4 of 13 cases held
  against a longer run it was too low, by about a factor of 2. Below that frequency, solve a band of its own:
  the note gives its start, its end and how long that run has to be at least. The note is too careful with
  loads that discharge slowly: for 10 nF behind 50 ohm it says 100 MHz, while S is good from 5 MHz on. A
  discharge that takes longer than some tens of microseconds cannot be told from the rounding of single
  precision. The note also always comes where the pulse has less than 4e-5 of its largest spectrum, even when
  S is right. With a strong pulse, too, the lowest frequencies are the least exact ones when their period is
  longer than the run: on a transition between two lines S11 was off by 0.0009 at 0.1 GHz. A smaller
  `run.shutoff` helps.
- **A wave port on an open line reads a reflection that is not there.** The mode of a microstrip or a
  coplanar line is solved in a window and its source ends at the rim of the window, so charge collects there;
  its field reaches the plane where the port reads. The error grows toward low frequencies as 1/f and with
  finer cells along the line, which bring the source nearer. On straight lines that should send nothing back:
  a coplanar line in a window of 13 by 8 mm read 0.023 at 0.5 GHz with cells of 2.7 mm and 0.11 with 0.45 mm; a
  microstrip 3 mm wide on 1.5 mm read up to 0.21 from 1 GHz on in a window of 9 by 5 mm, 0.063 in 15 by 8 and
  0.013 in 24 by 12. Make the window eight times as wide as the strip, or feed the line with a lumped port.
  Ports in closed guides and cables have no such rim.
- **Magnetic media** are refused where a part of the program takes the medium for a dielectric one:
  plane waves, beams and boxes of incident waves that start in them, far fields through them, layered
  media with a fixed angle, and gradients. A permeability that depends on the frequency and a ferrite
  cannot run into a perfectly matched layer (an `Absorber` takes them). Modes are solved in media with
  a permeability and refused in a plane with a ferrite. The static field of a ferrite lies along x, y
  or z and is the same in the whole body; it is not computed from the magnet outside.
- **Gradients of a simulation made with `openem.em`** are the slope of the number that the simulation
  returns on its grid, and agree with central differences to about 0.1 %. Perfect conductors that move
  need the conformal treatment and come to 1 %; so do media with a permittivity tensor. Refused are
  objectives of recorded time signals, metal sheets and staircased conductors that move, the shape of
  a body with a tensor, magneto-optic entries, media that are nonlinear or vary in time, and plane
  waves of a fixed angle. Two things are held fixed: the profile of a mode source or monitor, so
  nothing on its plane may change, and the strength of an absorbing layer, which OpenEM sets from the
  mean permittivity inside it. For a structure that runs into the layer the second one costs 2e-4 of
  the derivative with 12 layers and up to 1 % with 8.
- **Gradients for Tidy3D scripts** take the shape derivative from Tidy3D's own surface integral by
  default. It comes near the slope over whole cells (1 to 12 % off for a block on a waveguide), and is
  far from the slope at the point, where the objective has a ripple with the period of one cell
  (features of a few cells: 0.6 to 1.5 times the central difference, and more for small entries).
  `OPENEM_SHAPEGRAD=eps` differentiates the averaged permittivity instead, which gives the slope at the
  point; it came within 2 % of the largest derivative in all test cases, and is the one to use for a
  structure that reaches an absorbing layer. With planes of symmetry it also counts the mirror
  image of a structure that is drawn on one side, which moves with it; the surface integral does
  not, and gives half of the slope for each such plane.
- **For a `td.Simulation`, the grid comes from the Tidy3D client**, as described at the top, and so do
  the materials when `tidy3d-extras` is installed and licensed. Without it OpenEM averages the
  permittivity itself (`OPENEM_SUBPIXEL=extras` or `native` forces either one). The two agree closely
  but not bit for bit: on the waveguide of the tutorial the effective index is 2.3900 with the add-on
  and 2.3884 with OpenEM's averaging, against 2.5775 staircased. Between two waveguides only two to
  four cells apart the grid itself is too coarse: in two couplers of the example library the strength
  of the coupling is off by 2 % to 11 % with either averaging, and not by the same amount (table in
  [`docs/chat.md`](docs/chat.md)), so refine the gap before using such a number. The surface
  of a medium that varies in space is staircased unless the medium says `subpixel=True`, as in Tidy3D.
  `ContourPathAveraging` is taken as `PolarizedAveraging`, with a remark.
- **Conductors are staircased unless the conformal treatment is switched on**, and that treatment covers
  conductors with a volume only: metal sheets stay as they are. For a `td.Simulation` it is switched on
  by `OPENEM_PEC=conformal`, for a metal with a loss only where its `SurfaceImpedance` has a
  `timestep_reduction` (0.3 is what it takes).
- **With subpixel averaging off, a field sample lying exactly on an interface is assigned differently
  from Tidy3D's solver.** OpenEM rasterizes such simulations with tidy3d's point sampling (it pins the client's
  local-subpixel switch off, so the result does not depend on whether `tidy3d-extras` is installed); the
  solver of Tidy3D assigns the sample to the structure. For a 0.3 µm slab whose faces sit exactly on a 25 nm
  grid that gives T = 0.827 in OpenEM and 0.720 in Tidy3D (the thin-film value is 0.837); built with
  that assignment, OpenEM gives 0.7201. With subpixel averaging on, the Tidy3D default, the two
  agree to 1e-4.
- **Fail closed.** Unsupported physics raises `NotImplementedError`. There is no silent degradation,
  because a silent fallback makes every later discrepancy impossible to attribute.
- **One known source of non-determinism.** The adjoint source of an objective is a
  `CustomCurrentSource` that expands into up to several thousand point dipoles; the batched injection
  kernel accumulates with `atomicAdd`, and float addition is not associative, so the arrival order
  changes the last bits. Gradients can only be compared to a tolerance (measured 4e-7 to 3.7e-6
  relative over five runs of a flux objective). All forward data are bitwise reproducible.
- **In a simulation description, a loss tangent holds at the middle of the band, unless the
  description says `"loss": "wideband"`.** By default the loss of a dielectric is simulated as
  the conductivity that gives the loss tangent there; at another frequency the material acts
  as a loss tangent of the given value times (middle frequency ÷ frequency). The builder warns
  when a band is wider than a factor of two and names the loss tangent that acts at its two
  ends. With `"loss": "wideband"` the loss tangent holds from one end of the band to the other
  within 1 %: a line on FR4 is then within 5 % of the closed form from 1 to 10 GHz, where the
  conductivity makes it lose 5.4 times too much at 1 GHz, and a stripline in that board, whose
  wave is a plane wave with a known attenuation, is within 0.5 %. The permittivity of such a board
  falls slowly with the frequency, as it must (4.50 at 1 GHz, 4.36 at 10 GHz for 4.4 at the
  middle), and the board no longer conducts at zero frequency. The assistant of the chat
  interface does not choose the option by itself. A `td.Simulation` can carry a dispersive
  medium instead.
- **A real metal is a perfect conductor with a surface resistance.** A `LossyMetalMedium`, or a
  material of a simulation description with a conductivity of 10⁴ S/m or more, occupies the same
  cells as a perfect conductor, and each of its surfaces loses power with the surface resistance
  √(π f μ0 / σ) of the middle of the band (for a `LossyMetalMedium`, the real part of Tidy3D's
  surface impedance there, which knows the roughness and the thickness the medium may carry). The
  real one grows as the root of the frequency: over 8 to 12 GHz the model loses 12 % too much at
  the low end and 9 % too little at the high end. The reactance of the surface is left out, except in a
  simulation where a lossy surface cuts the cells (the conformal treatment). With
  `"loss": "wideband"` in a description the surfaces carry the surface impedance √(j ω μ0 / σ) over
  the band instead, resistance and reactance: a waveguide is then within 0.8 % from 8 to 12 GHz,
  and the quality factors of nine modes between two plates within 0.3 % from 1.1 to 9.9 GHz. That
  is the impedance of a smooth conductor several skin depths thick; a foil thinner than about three
  skin depths at the low end of the band loses more there, and the builder warns. A foil that thin
  with 4 Ω per square or more is a film that lets part of the field through: a sheet of 50 Ω per
  square passes 21 % of the field of a wave that meets it head on; the model keeps the two sides of
  the sheet apart, and the builder says so. At the rim of a sheet the current crowds closer to the
  edge than the grid resolves, and what stops it there is the thickness of the foil. A metal that
  carries one (`thickness` of the `LossyMetalMedium`, or of the material in a description) loses at
  the rims of its sheets as a foil with a square end does: the conductors of a 50 Ω microstrip line
  then come out 2 to 4 % too high, and 5 to 6 % for 70 µm of foil or a strip under a millimetre
  wide, because the foil is taken as thin against the strip. Two rims that face each other across
  a gap are taken one by one, which is as good with two cells or more across the gap (two coupled
  lines 0.4 mm apart: within 4 %). With a gap of 0.2 mm, less than six times the foil, the
  strips lose up to 4.7 % too little in the odd mode, and the walls of the foil on the gap, which
  a sheet has not, give that mode 5 to 6 % less impedance in air than the simulation has. With a
  single cell across the gap neither rim gets its loss and the odd mode loses 40 % too little; the
  mesh gives such a gap two cells or more by itself. In a coplanar line over a ground plane the
  same walls draw the return current from the ground plane to the sheets beside the strip: with
  gaps of 0.1 to 0.4 mm the sheets of the simulation lose up to 11 % too little and its ground
  plane 10 to 31 % too much, 3.7 % too little at most in the sum, and the line has 3 to 13 % more
  impedance in air than the foil. In a stripline the strip of the simulation has up to 6.9 % more
  resistance than a strip 35 µm thick, and the line 4.8 % more impedance: the two nearly cancel
  in the attenuation (within 0.9 %), and the impedance stays too high. Without a thickness the
  strip of the microstrip
  line loses 30 to 43 % too little and the conductors of the whole line 20 to 29 %; the builder
  warns. A foil drawn with its thickness, as a box one or two cells thick, does no better (34 to 45
  % too little in the strip), has 2 to 8 % less impedance than the sheet and a time step two to six
  times shorter; the builder says to draw a sheet with a `thickness`. A rim that crosses the grid
  in steps keeps the loss of its faces alone. Without the conformal treatment a wall that does not
  follow the grid is drawn in steps, and only the side of a cylinder along a grid axis is corrected for
  them: the stepped part
  of a sphere, a cone or a slanted side of a polygon loses between 17 % too little and 27 % too
  much, depending on the direction of the current. A flat wall between two grid lines is drawn on
  the nearer one, and a round wall can act up to 0.3 cell farther out than it is drawn: the TE111
  mode of a round cavity comes out 1.3 % low with 30 cells across it. A wall named `pec` in the boundaries has no loss, and neither has a metal sheet that lies on the upper of the
  two walls across it, where the wall holds the field; the builder warns. A plane that is to lose
  power lies on the lower wall, or a cell or more inside the domain.
- **Twelve layers send a little back at normal incidence as well.** A wave that meets them head on comes back with
  up to 3.4 × 10⁻⁴ of its amplitude (-69 dB), from `em.PML(num_layers=30)` with up to 1.3 × 10⁻⁵ (-98 dB); with
  only 8 layers the mode of a silicon guide came back with 6.9 × 10⁻⁴. Against 40 layers the gradients of such a
  guide are off by up to 0.1 % with 12 layers and by up to 1 % with 8.
- **A resonance without loss can grow slowly behind a perfectly matched layer.** A field that no absorber
  reaches keeps ringing, and it can gain from the layers. In a waveguide it is a TM wave
  just below its cut-off that does so, held by a piece of dielectric or a wider place close to the layers: they
  end on metal, and together they act on such a wave as a negative resistance. The exact solution for a guide
  with such layers grows at the rate of the solver, up to 1.3 % per period with 12 layers and 0.3 % with 30, and
  faster the closer the wave is held to the layers, so neither a shorter time step nor double precision changes
  it. A little real loss in the layers stops it, up to 34 cells to a wavelength:
  `em.PML(num_layers=30, loss=0.0007)`, which is also what "absorber" means in a description. They send back
  more than layers without loss: -85 dB at 45 degrees with 17 cells to a wavelength and -68 dB with 34, where 12
  layers without loss send back -95 dB. In 12 layers it takes `loss=0.017`, and then it is -44 and -36 dB.
  `Absorber` stops the growth as well, but on such fine grids it sends back much of what does not meet it head
  on, as in a guide near its cut-off. A run that ends soon after its pulse hardly sees the growth; where the
  energy does rise again, the run says so.
- **A wave that carries its energy against its phase grows in a perfectly matched layer.** That follows from
  the stretched coordinates and not from the grid (E. Becache, S. Fauqueux and P. Joly, J. Comput. Phys. 188,
  399, 2003), so no number of cells helps. `StablePML`, whose layers are weaker, holds some of it: behind films
  of gold of 50 to 200 nm in cells of 50 nm and of 10 nm in cells of 5 nm, and behind the first crystal below,
  it was quiet for 40,000 steps; behind films of 10, 30 and 50 nm in cells of 2.5, 5 and 10 nm it was not. It
  pays at grazing angles, with up to 1.6e-4 of the amplitude back at 60 degrees from the normal and 4.7e-2 at
  80. Two things have such waves: a film of metal, a few nanometres or one or two cells thick, above a certain
  frequency, and a crystal whose three permittivities differ much. A slab with 12, 3 and 6 along the axes blew
  up after 9,000 steps and one with 6, 4 and 5 within a million; lithium niobate, nearly uniaxial, was quiet
  for a million. The run names the film or the crystal when its fields grow. Use `Absorber` on the sides where
  it leaves, or end it before the layers. In a description that side is `"slow_absorber"`; `"absorber"` is a PML
  with a little loss and does not help here. The builder says so when a film of metal thinner than 1.5 skin
  depths leaves through another kind of side, and a converted model gets that side by itself.
  A film of 12 nm between two layers that are only 220 nm apart grew by a factor of e in 690 steps, and in 190
  with 55 nm; with 820 nm it did not grow. Keep the layers a wavelength apart or more.
- **Leave three cells between the end of a body and an absorbing layer.** From the second grid line before a layer
  on, the grid has what stands on that line, so that a guide drawn up to the edge of the domain runs on through the
  layer. A film or a dielectric body that ends within those two cells is continued through the layer as well, and
  one that begins there is left out. The run names it and says how far to move the edge of the domain. Lumped
  elements, ports and perfect conductors stay as they are drawn.
- **A flux plane that runs through the side layers counts the power in them.** With `size=(em.inf, em.inf, 0)`
  and absorbing sides the plane reaches into the layers, where a field that is being absorbed still carries
  power. Tidy3D counts it too: for an archived grating antenna our flux agrees within 3e-4 with that power and
  would be 2.2 % off without it. How much it is depends on the layers and not on the structure, 15 % in one small
  domain. Give the plane the size of the domain where the power through the domain is meant.
- **An absorbing plane gives way to a guide that changes in front of it.** `ModeABCBoundary` and
  `InternalAbsorber`, and the wave ports that end in one, could give power to waves below their cut-off where
  the conductors are not the same all along the guide: a horn, a step, a round wall made of triangles. The
  field then grew, sooner or later. There the plane now leaves the E along the guide out of its one layer of
  cells, and follows a band with a response that has loss. It sends back -70 dB or less of the TE modes of
  hollow guides and -80 dB in a cable. Of 16 round guides with a wall that changes at random, none grew
  in 60,000 steps, at one frequency or over a band, where 7 and 6 grew before. For walls that cut the cells
  unevenly this rests on these runs, not on a proof. A mode with more than 1 % of its `|E|²` along the
  guide, such as a TM mode or that of a dielectric waveguide, needs this E: the plane stays as it was, and
  the run says what to do.
- **Without subpixel averaging, a narrow dispersive body that runs into an absorbing layer can grow without
  bound** after some ten thousand steps. It is stable with averaging, which is the default, and where the
  body ends before the layer.
- **Setting up a large grid takes long.** Turning the objects of a simulation into material
  arrays is done on the processor, once for a simulation: about a minute for 216 million cells
  (`benchmarks/README.md`), and longer than that where very many round shapes have to be averaged.
- **What rings without loss can grow over hundreds of thousands of time steps.** With absorbing layers on all
  six sides, four million steps were quiet with nothing but air, with a board of 4.4, with that board and its
  loss held over the band, and with a slab of gold: what is left after the pulse stayed at 1e-12 of its energy or
  less. A medium with a resonance without loss grew from two and a half million steps on, by 4 × 10⁻⁶ per step.
  Where periodic sides keep a wave in the domain that nothing absorbs, as the guided waves of a slab of silicon,
  the run diverged after 440,000 steps; with `em.PML(num_layers=30, loss=0.0007)` or `StablePML` it was quiet for
  a million. The runs of the validation set with absorbing layers take up to 767,000 steps; the longer ones, up
  to 3.6 million, are closed cavities, which do not grow.
- fp32 throughout.
- Code comments and docstrings are English; the pages under `docs/` are still Chinese.

## Documentation

| | |
|---|---|
| [`docs/tutorial.md`](docs/tutorial.md) | three worked steps: slab transmission against the analytic formula, a waveguide mode source and mode monitor, the gradient with respect to three dimensions |
| [`docs/chat.md`](docs/chat.md) | the chat interface of `openem serve`, the simulation description format, lumped ports, the mesher, OpenEM's own subpixel averaging, running without a GPU and sharing one machine behind a site's sign-in |
| [`docs/finite_elements.md`](docs/finite_elements.md) | the finite element solver `openem.fem`: when to use it, how, what it supports and how it works |
| [`docs/architecture.md`](docs/architecture.md) | directory tree, one line per module, and the import boundaries the tests lock down |
| [`docs/validation.md`](docs/validation.md) | the 122-notebook comparison, one row per notebook |
| [`docs/comparisons/`](docs/comparisons/) | the same comparison in full: every one of the 5,870 paired numbers and 1,102 figures, one page and one JSON file per notebook |
| [`docs/performance.md`](docs/performance.md) | the time of every example beside that of Tidy3D, and the time of complete runs |
| [`validation/README.md`](validation/README.md) | 179 lines, circuits, via transitions, antennas, metal walls and losses over a band against closed forms, a measurement and the balance of power, 33 of them also against openEMS; 42 runs of periodic cells (plane waves at an angle, phased-array cells, diffraction orders) against formulas, a row of cells and openEMS; 64 more runs of structures from the tutorials of openEMS and the example pages of Tidy3D; models of 198 structures from the public pages of COMSOL and HFSS, 194 of them compared with the pages so far |
| [`evaluation/README.md`](evaluation/README.md) | the assistant of the chat interface measured on 30 tasks with two language models |
| [`benchmarks/README.md`](benchmarks/README.md) | throughput against FDTDX, gprMax, openEMS and Meep, and against the memory bandwidth of the card |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | the rule for changing solver code: the golden set must stay bit for bit identical |

## License and citation

GPL-3.0-or-later — see [LICENSE](LICENSE). Derivative works must also be released under the GPL. If you use OpenEM in your work, please cite it with the metadata
in [CITATION.cff](CITATION.cff).
