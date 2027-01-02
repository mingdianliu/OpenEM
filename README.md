# OpenEM

[English](README.md) · [简体中文](README.zh-CN.md) · [Website](https://mingdianliu.github.io/OpenEM/)

**Open-source electromagnetic simulation, from antennas to photonics.** Describe a device in your own words,
write it in Python, or bring a COMSOL or HFSS project. OpenEM builds the mesh, solves Maxwell's equations on
one NVIDIA GPU, and shows S-parameters, fields and radiation patterns.

![A patch antenna and its radiation pattern, solved by OpenEM](docs/images/patch_antenna.png)

## What is special about it

- **Two solvers, one model.** FDTD, the time-domain method, covers a wide band in one run. Finite elements suit
  curved metal, fine details and sharp resonances. Both take the same model, so one can check the other.
- **An assistant that builds the model.** It asks for missing facts, sets up sources, ports and mesh, explains
  the results and tunes the design. In a test of 30 tasks, two language models each solved 180 of 180 runs
  ([how it was tested](evaluation/README.md)).
- **Your projects come along.** OpenEM reads COMSOL and HFSS project files and reports what became of every
  feature. 84 of COMSOL's 181 public RF and wave optics models convert as a whole. Run on the mesh that OpenEM
  chooses, 64 of them agree with the published page and 17 come near it. Scripts and notebooks written for
  Tidy3D run without an edit.
- **Fast on a single GPU.** 19 to 28 billion cell updates per second on one NVIDIA H800, which makes it one of
  the fastest open-source FDTD solvers ([benchmarks](benchmarks/README.md)).
- **Design by gradients.** One extra run tells how a result changes with all dimensions and materials, so that
  a device can be optimized automatically.
- **Open, and clear about its limits.** The code, the tests and their results are public. A feature that
  OpenEM does not support stops with an error, and the known limits are written down.

## Get started

```bash
git clone https://github.com/mingdianliu/OpenEM
cd OpenEM
pip install -e ".[gpu]"           # or ".[gpu,tidy3d]" to run Tidy3D scripts as well
```

You need Python 3.10 or newer and an NVIDIA GPU with CUDA 12. There is no build step. Without a GPU,
`OPENEM_ENGINE=cpu` solves small models on the processor.

**In the browser, without code**

```bash
openem serve        # opens on 127.0.0.1:8765
```

Open *Chat*, load the built-in example or say what you want to simulate. The page shows the model and its mesh
in 3D, runs it, and plots the results. The assistant needs access to a language model
([how to connect one](docs/features.md#chat-interface-ports-and-mesher)); everything else works without.

**In Python**

```python
from openem import antennas, rf, spec

patch = antennas.patch_antenna(2.45e9, 4.3, 1.6e-3)   # frequency, permittivity, thickness of the board
b = spec.build(patch["description"])                  # mesh and port
data = rf.solve(b.sim, b.ports, b.freqs)              # S-parameters
data.to_touchstone("patch.s1p")
```

Simulations can also be written object by object with `openem.em`; the [tutorial](docs/tutorial.md) shows how.

**From COMSOL or HFSS**

```bash
pip install gmsh
python -m openem.migrate model.mph -o model.json      # COMSOL 6.3 or later: the model file
python -m openem.migrate model.java -o model.json     # COMSOL: save as "Model File for Java"
python -m openem.migrate project.aedt -o model.json   # HFSS: the project file
```

The chat page takes the same files.

**From Tidy3D**

```python
import openem
openem.install()        # td.web.run, Batch and the gradients now solve on the local GPU
```

## What you can simulate

| | |
|---|---|
| **Antennas and arrays** | impedance, gain, efficiency, radiation pattern, power absorbed in tissue; arrays of up to 256 driven elements in one run |
| **Circuits and interconnects** | S-parameters of lines, filters, couplers, vias and connectors, with the losses of boards and real metals |
| **Waveguides and cavities** | modes, cut-off, loss, resonance frequencies and quality factors, also with ferrites |
| **Photonic devices** | waveguides, couplers, rings, gratings, photonic crystals, metalenses; dispersive and nonlinear materials |
| **Periodic surfaces** | metasurfaces, frequency-selective surfaces and array cells, at any angle of incidence, with every order of diffraction |
| **Scattering** | radar cross-section and far fields of metal and dielectric bodies, in free space or on layers |

The full list of media, shapes, sources, ports and monitors is in [`docs/features.md`](docs/features.md).

## How the results were checked

| Compared with | Number | What came out |
|---|---|---|
| Formulas, a measurement and a second solver | 285 | The impedance of a 50 Ω line is 0.25 % from the formula on a fine mesh. On the same grid the resonances of strip dipoles, strip monopoles and patch antennas agree with openEMS within 0.05 %. |
| Example pages of COMSOL and HFSS | 196 | 100 agree, 85 are near, 9 do not agree yet, and 2 pages show only pictures. |
| Example notebooks of Tidy3D | 128 | 81 agree and 23 agree within a wider band. 24 differ only in the path that an optimizer takes. Another 12 are [held back, with the reasons](docs/validation.md). |

[`docs/checks.md`](docs/checks.md) explains each comparison, and [`validation/`](validation/README.md) has the
cases with their results, the open ones included.

## Limits

- A simulation runs on one GPU and has to fit into its memory.
- Heat, mechanics and charge transport in semiconductors are not simulated.
- In a very wide band, such as 1 MHz to 10 GHz, the lowest frequencies are an estimate. OpenEM says from which
  frequency on the S-parameters are good; solve the ones below as a band of their own.

[`docs/limitations.md`](docs/limitations.md) has the full list. Please read it before you rely on a result.

## Documentation

| Start here | |
|---|---|
| [Tutorial](docs/tutorial.md) | three worked steps in Python, from a slab to a gradient |
| [Chat page and description format](docs/chat.md) | the assistant, the JSON format of a model, ports and mesh |
| [Finite elements](docs/finite_elements.md) | when to use them, what they support, how they work |
| [Features](docs/features.md) · [Limitations](docs/limitations.md) | everything in detail |

| Evidence | |
|---|---|
| [Checks and speed](docs/checks.md) | all comparisons explained |
| [Validation cases](validation/README.md) | lines, circuits, antennas, periodic cells, COMSOL and HFSS examples |
| [128 notebooks](docs/validation.md) | one row per notebook, with [every number](docs/comparisons/) and [the times](docs/performance.md) |
| [Benchmarks](benchmarks/README.md) · [Assistant](evaluation/README.md) | throughput beside other open-source solvers; the 30 tasks |

| Contribute | |
|---|---|
| [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md) | how the code is organized and the rules for changing it |

## License and citation

GPL-3.0-or-later, see [LICENSE](LICENSE). If you use OpenEM in your work, please cite it with the metadata in
[CITATION.cff](CITATION.cff).

OpenEM is an independent research project. It is not affiliated with or endorsed by Ansys, COMSOL or
Flexcompute, the makers of HFSS, COMSOL Multiphysics and Tidy3D.
