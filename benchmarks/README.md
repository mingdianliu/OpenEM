# Throughput benchmark

How many cell updates per second does OpenEM do, how does that compare with other open-source
FDTD solvers on the same machine, and how close is it to what the memory of the card allows? This
folder holds the problems, one runner per solver, the script that measures the memory bandwidth,
the measured records and the script that tabulates them.

```bash
python benchmarks/run_openem.py  --out out/openem.jsonl                       # needs a GPU
python benchmarks/run_fdtdx.py   --out out/fdtdx.jsonl
python benchmarks/run_openems.py --out out/openems-gpu.jsonl --engine gpu
python benchmarks/run_gprmax.py  --out out/gprmax.jsonl
python benchmarks/run_openems.py --out out/openems-cpu.jsonl --engine cpu --threads 60
python benchmarks/run_meep.py    --out out/meep.jsonl --processes 60
python benchmarks/stream.py      --out out/stream.json                        # memory bandwidth
python benchmarks/plain_update.py --out out/plain.jsonl                       # the bare update
python benchmarks/summarize.py out                                            # the tables
```

Every runner takes `--cases`, `--sizes`, `--repeats` and `--seconds`. A runner needs only its own
solver installed.

## The problems

Every problem is a cube of `n³` cubic cells, absorber included, so that the same `n` is the same
amount of work for every solver (`cases.py`). The sizes are `n` = 100, 150, 200, 250, 300, 350,
400, 450, 500 and 600: one million to 216 million cells. One electric dipole in the centre drives
the fields. The five cases add one cost at a time:

| Case | What is in the box | What it costs |
|---|---|---|
| `vacuum` | nothing; perfectly conducting walls | the bare field update |
| `pml` | a CPML absorber of 10 cells on all six faces | the auxiliary fields of the absorber |
| `dielectric` | `pml` and a sphere of radius 0.30 `n` cells with relative permittivity 12.25 | update coefficients that change from cell to cell |
| `dispersive` | `pml` and a block of side 0.50 `n` cells of a Lorentz medium | one auxiliary equation per field component in the block |
| `monitors` | `pml` and frequency-domain field monitors on the three planes through the centre, 11 frequencies each | the running Fourier transforms |

The cell is 20 nm, a fortieth of the wavelength at the centre of the pulse. The scale does not
matter to an explicit scheme: with a cell of 3 mm the same grids are problems at 2.5 GHz, and the
throughput is the same.

## What is measured

    throughput = n³ × time steps / seconds of the time loop

in million cell updates per second. The seconds are those of the time loop alone: no meshing, no
compilation, no output. For every case and size a runner makes a short run that is not timed
(it compiles what has to be compiled), a pilot that tells how many time steps fill about four
seconds, and then five timed runs (three for the two processor engines of openEMS). The tables
give the median; a record holds every time and the smallest and largest throughput.

Every solver takes the time step it chooses itself. The throughput does not depend on it, the
time to a result does: see "How to read these numbers".

## The solvers

| Solver | Version | Runs on | Precision |
|---|---|---|---|
| OpenEM | this repository, with Tidy3D 2.12.0 for the input objects | GPU | single |
| [FDTDX](https://github.com/ymahlau/fdtdx) | 0.6.3, with JAX 0.12.1 | GPU | single |
| [openEMS](https://www.openems.de), engine `gpu` | v0.37.0 | GPU | single |
| [gprMax](https://github.com/gprMax/gprMax) | release v.3.1.7 (it reports itself as 3.1.6), with PyCUDA 2024.1 | GPU | single |
| openEMS, engine `cpu` | v0.37.0 | processor threads | single |
| openEMS, engine `multithreaded` | v0.37.0 | processor threads | single |
| [Meep](https://github.com/NanoComp/meep) | 1.36.0 | processor, MPI processes | double |

Each runner builds the cases from the solver's own objects and otherwise leaves the solver as it
comes. What differs between them, because of how the solvers work:

- **FDTDX** compiles the number of time steps into its program, so every case and size is
  compiled twice (for the pilot and for the timed runs); the compilation is not timed. Its
  detectors accumulate at every time step, as OpenEM's monitors do.
- **Meep** computes in double precision, as it is distributed, and so moves twice the bytes of
  the others for every cell. Its subpixel smoothing is switched off, and its Fourier transforms
  accumulate at every time step.
- **openEMS** ends a run when the field energy has decayed, which a pulse in an absorbing box
  does within seconds; its dipole is therefore driven by a continuous sine. It counts one cell
  per mesh node, so its mesh has `n` lines along each axis. Its frequency-domain dumps take a
  sample once per Nyquist interval of the excitation, not at every time step, which is its own
  choice and less work in the `monitors` case. The engine `multithreaded` is the one openEMS has
  had for years. The engines `cpu` and `gpu` are newer and use temporal blocking: they take
  several time steps on a tile of the grid while the tile is in the cache. Before the timed
  stretch they try a few tiles and the plain sweep for half a second each and go on with the
  fastest; a record holds which one that was (`variant`, empty when the engine did not try). The engine `gpu` is written for
  [HIP](https://github.com/ROCm/HIP) and was built here for the NVIDIA card with HIP's CUDA back
  end.
- **gprMax** reads a text file and solves it in a program run of its own, so every run starts
  gprMax anew. The seconds are the ones it reports for its time loop, which it measures on the
  card; the wall clock agrees: two runs of `pml` at `n` = 400 that differ by 15,000 time steps
  differ by 40.5 seconds, which is 23,700 million cell updates per second, the number its own
  report gives. It has no frequency-domain monitors, so it has no `monitors` case. It keeps a
  material number of four bytes for every field component of every cell, it starts each kernel
  of a time step from Python (three without an absorber, fifteen with one on six faces), and
  its auxiliary arrays for a dispersive medium cover the whole grid. The absorber is its
  default one, 10 cells thick.

## The machine

- **GPU**: one NVIDIA H800 with 80 GB, in a node with Intel Xeon Platinum 8469C processors. For
  each case, OpenEM, FDTDX and the `gpu` engine of openEMS ran one after another in one job, on
  the same card, and OpenEM ran once more at the end at two sizes. gprMax was measured in a
  second set of jobs of the same kind: for each case OpenEM, then gprMax, then OpenEM again, on
  one card.
- **Processor**: 60 cores of a node with Intel Xeon 6982P-C processors. The node is shared with
  other jobs, so these numbers scatter more than those of the card.

## Results

All numbers are million cell updates per second. The records are in `results/`.

### OpenEM, FDTDX and openEMS on the same card

`vacuum`

| n | OpenEM | FDTDX | openEMS `gpu` | OpenEM ÷ FDTDX | OpenEM ÷ openEMS |
|---:|---:|---:|---:|---:|---:|
| 100 | 19,907 | 20,405 | 26,972 | 0.98 | 0.74 |
| 150 | 22,464 | 18,140 | 22,492 | 1.24 | 1.00 |
| 200 | 23,111 | 20,960 | 27,042 | 1.10 | 0.85 |
| 250 | 27,107 | 19,778 | 29,759 | 1.37 | 0.91 |
| 300 | 26,401 | 22,259 | 28,908 | 1.19 | 0.91 |
| 350 | 27,278 | 20,358 | 28,039 | 1.34 | 0.97 |
| 400 | 26,543 | 23,811 | 27,227 | 1.11 | 0.97 |
| 450 | 25,983 | 20,358 | 26,586 | 1.28 | 0.98 |
| 500 | 27,927 | 22,880 | 26,917 | 1.22 | 1.04 |
| 600 | 27,424 | 23,039 | 27,889 | 1.19 | 0.98 |

`pml`

| n | OpenEM | FDTDX | openEMS `gpu` | OpenEM ÷ FDTDX | OpenEM ÷ openEMS |
|---:|---:|---:|---:|---:|---:|
| 100 | 12,927 | 15,228 | 9,939 | 0.85 | 1.30 |
| 150 | 17,986 | 13,516 | 16,538 | 1.33 | 1.09 |
| 200 | 18,572 | 16,439 | 17,205 | 1.13 | 1.08 |
| 250 | 22,321 | 15,020 | 19,108 | 1.49 | 1.17 |
| 300 | 22,605 | 17,838 | 18,647 | 1.27 | 1.21 |
| 350 | 23,990 | 15,687 | 20,552 | 1.53 | 1.17 |
| 400 | 23,675 | 19,393 | 21,380 | 1.22 | 1.11 |
| 450 | 22,929 | 15,872 | 19,296 | 1.44 | 1.19 |
| 500 | 25,004 | 18,896 | 20,643 | 1.32 | 1.21 |
| 600 | 25,106 | 19,189 | 22,340 | 1.31 | 1.12 |

`dielectric`

| n | OpenEM | FDTDX | openEMS `gpu` | OpenEM ÷ FDTDX | OpenEM ÷ openEMS |
|---:|---:|---:|---:|---:|---:|
| 100 | 12,791 | 14,997 | 9,758 | 0.85 | 1.31 |
| 150 | 17,981 | 13,504 | 16,569 | 1.33 | 1.09 |
| 200 | 18,542 | 16,425 | 17,252 | 1.13 | 1.07 |
| 250 | 22,261 | 15,015 | 19,123 | 1.48 | 1.16 |
| 300 | 22,546 | 17,840 | 18,450 | 1.26 | 1.22 |
| 350 | 23,932 | 15,680 | 20,525 | 1.53 | 1.17 |
| 400 | 23,628 | 19,394 | 21,508 | 1.22 | 1.10 |
| 450 | 22,915 | 15,877 | 19,312 | 1.44 | 1.19 |
| 500 | 24,944 | 18,900 | 20,541 | 1.32 | 1.21 |
| 600 | 25,037 | 19,190 | 22,544 | 1.30 | 1.11 |

`dispersive`

| n | OpenEM | FDTDX | openEMS `gpu` | OpenEM ÷ FDTDX | OpenEM ÷ openEMS |
|---:|---:|---:|---:|---:|---:|
| 100 | 11,475 | 8,007 | 10,705 | 1.43 | 1.07 |
| 150 | 14,550 | 7,724 | 14,008 | 1.88 | 1.04 |
| 200 | 16,548 | 8,762 | 15,066 | 1.89 | 1.10 |
| 250 | 18,916 | 8,358 | 15,972 | 2.26 | 1.18 |
| 300 | 19,809 | 9,214 | 15,943 | 2.15 | 1.24 |
| 350 | 20,632 | 8,579 | 17,756 | 2.40 | 1.16 |
| 400 | 20,760 | 9,983 | 18,406 | 2.08 | 1.13 |
| 450 | 19,980 | 8,609 | 18,123 | 2.32 | 1.10 |
| 500 | 21,815 | 9,453 | 18,496 | 2.31 | 1.18 |
| 600 | 21,879 | 9,472 | 20,270 | 2.31 | 1.08 |

`monitors`

| n | OpenEM | FDTDX | openEMS `gpu` | OpenEM ÷ FDTDX | OpenEM ÷ openEMS |
|---:|---:|---:|---:|---:|---:|
| 100 | 9,644 | 6,892 | 9,614 | 1.40 | 1.00 |
| 150 | 14,668 | 9,311 | 16,176 | 1.58 | 0.91 |
| 200 | 16,136 | 12,531 | 16,548 | 1.29 | 0.98 |
| 250 | 19,246 | 12,568 | 18,788 | 1.53 | 1.02 |
| 300 | 19,897 | 15,235 | 18,259 | 1.31 | 1.09 |
| 350 | 21,175 | 14,006 | 20,147 | 1.51 | 1.05 |
| 400 | 21,517 | 17,274 | 21,128 | 1.25 | 1.02 |
| 450 | 20,969 | 14,691 | 19,093 | 1.43 | 1.10 |
| 500 | 23,043 | 17,803 | 20,417 | 1.29 | 1.13 |
| 600 | 23,492 | 17,886 | 22,096 | 1.31 | 1.06 |

OpenEM over the other two, at the smallest size and over the others:

| case | ÷ FDTDX at n = 100 | n = 150 to 600 | median | ÷ openEMS `gpu` at n = 100 | n = 150 to 600 | median |
|---|---:|---:|---:|---:|---:|---:|
| `vacuum` | 0.98 | 1.10 to 1.37 | 1.22 | 0.74 | 0.85 to 1.04 | 0.97 |
| `pml` | 0.85 | 1.13 to 1.53 | 1.32 | 1.30 | 1.08 to 1.21 | 1.17 |
| `dielectric` | 0.85 | 1.13 to 1.53 | 1.32 | 1.31 | 1.07 to 1.22 | 1.16 |
| `dispersive` | 1.43 | 1.88 to 2.40 | 2.26 | 1.07 | 1.04 to 1.24 | 1.13 |
| `monitors` | 1.40 | 1.25 to 1.58 | 1.31 | 1.00 | 0.91 to 1.13 | 1.05 |

From `n` = 150 on:

- In `pml` and `dielectric` OpenEM is the fastest of the three. It does 7 % to 22 % more cell
  updates than the `gpu` engine of openEMS and 13 % to 53 % more than FDTDX.
- In `dispersive` it does 4 % to 24 % more than openEMS and about twice those of FDTDX (1.9 to
  2.4 times).
- In `monitors` it does 25 % to 58 % more than FDTDX. OpenEM and openEMS are within 13 % of each
  other there, either way, and openEMS takes its samples less often.
- In the empty box the `gpu` engine of openEMS is ahead at eight of the nine sizes: OpenEM does
  85 % to 104 % of its cell updates, 97 % in the median.

At `n` = 100, one million cells, OpenEM is behind in the three cases without auxiliary equations
or monitors: it does 85 % to 98 % of the cell updates of FDTDX in `vacuum`, `pml` and
`dielectric`, and 74 % of those of openEMS in `vacuum`. A time step of OpenEM takes 50 to 80
microseconds there, short enough for the cost of starting the kernels to count.

### gprMax on the same card as OpenEM

From the second set of jobs (`results/gprmax/`). OpenEM in these jobs is within 0.1 % of the
tables above in the median and within 1.3 % everywhere.

`vacuum`

| n | OpenEM | gprMax | OpenEM ÷ gprMax |
|---:|---:|---:|---:|
| 100 | 19,657 | 27,250 | 0.72 |
| 150 | 22,426 | 27,738 | 0.81 |
| 200 | 23,013 | 29,688 | 0.78 |
| 250 | 27,056 | 31,192 | 0.87 |
| 300 | 26,346 | 30,645 | 0.86 |
| 350 | 27,222 | 31,699 | 0.86 |
| 400 | 26,496 | 30,930 | 0.86 |
| 450 | 25,882 | 31,748 | 0.82 |
| 500 | 27,892 | 31,890 | 0.87 |
| 600 | 27,325 | 31,045 | 0.88 |

`pml`

| n | OpenEM | gprMax | OpenEM ÷ gprMax |
|---:|---:|---:|---:|
| 100 | 12,835 | 4,163 | 3.08 |
| 150 | 18,020 | 13,472 | 1.34 |
| 200 | 18,575 | 17,402 | 1.07 |
| 250 | 22,303 | 20,028 | 1.11 |
| 300 | 22,612 | 21,474 | 1.05 |
| 350 | 24,008 | 23,186 | 1.04 |
| 400 | 23,697 | 23,656 | 1.00 |
| 450 | 22,975 | 24,842 | 0.92 |
| 500 | 25,051 | 25,527 | 0.98 |
| 600 | 25,120 | 25,870 | 0.97 |

`dielectric`

| n | OpenEM | gprMax | OpenEM ÷ gprMax |
|---:|---:|---:|---:|
| 100 | 12,891 | 4,180 | 3.08 |
| 150 | 17,995 | 13,498 | 1.33 |
| 200 | 18,516 | 17,323 | 1.07 |
| 250 | 22,286 | 20,008 | 1.11 |
| 300 | 22,539 | 21,461 | 1.05 |
| 350 | 23,931 | 23,180 | 1.03 |
| 400 | 23,617 | 23,625 | 1.00 |
| 450 | 22,920 | 24,806 | 0.92 |
| 500 | 24,958 | 25,502 | 0.98 |
| 600 | 25,060 | 25,869 | 0.97 |

`dispersive`

| n | OpenEM | gprMax | OpenEM ÷ gprMax |
|---:|---:|---:|---:|
| 100 | 11,466 | 3,971 | 2.89 |
| 150 | 14,521 | 7,977 | 1.82 |
| 200 | 16,540 | 9,298 | 1.78 |
| 250 | 18,875 | 10,010 | 1.89 |
| 300 | 19,815 | 10,867 | 1.82 |
| 350 | 20,631 | 10,723 | 1.92 |
| 400 | 20,746 | 10,964 | 1.89 |
| 450 | 19,972 | 11,455 | 1.74 |
| 500 | 21,796 | 11,234 | 1.94 |
| 600 | 21,872 | 11,778 | 1.86 |

| case | OpenEM ÷ gprMax at n = 100 | n = 150 to 600 | median |
|---|---:|---:|---:|
| `vacuum` | 0.72 | 0.78 to 0.88 | 0.86 |
| `pml` | 3.08 | 0.92 to 1.34 | 1.04 |
| `dielectric` | 3.08 | 0.92 to 1.33 | 1.03 |
| `dispersive` | 2.89 | 1.74 to 1.94 | 1.86 |

- In the empty box gprMax is ahead at every size: OpenEM does 72 % to 88 % of its cell updates.
- With an absorber (`pml`, `dielectric`) the two cross. OpenEM does three times the cell updates
  of gprMax at one million cells and 1.03 to 1.34 times from 3.4 to 43 million; they are level
  at 64 million, and from 91 million on OpenEM does 92 % to 98 % of gprMax's. A time step of
  gprMax with an absorber is fifteen kernels started from Python, which holds it back on small
  grids.
- With a dispersive medium OpenEM does 1.7 to 1.9 times the cell updates of gprMax, and 2.9
  times at one million cells.

### The four GPU solvers side by side

At the largest size, `n` = 600 or 216 million cells (OpenEM from the first set of jobs; in the
second it is within 0.4 % of these numbers):

| case | OpenEM | gprMax | openEMS `gpu` | FDTDX |
|---|---:|---:|---:|---:|
| `vacuum` | 27,424 | 31,045 | 27,889 | 23,039 |
| `pml` | 25,106 | 25,870 | 22,340 | 19,189 |
| `dielectric` | 25,037 | 25,869 | 22,544 | 19,190 |
| `dispersive` | 21,879 | 11,778 | 20,270 | 9,472 |
| `monitors` | 23,492 | no such monitors | 22,096 | 17,886 |

No solver is the fastest everywhere. At this size gprMax leads in the empty box, by 11 % to
13 % over openEMS and OpenEM, and with an absorber, by 3 % over OpenEM; OpenEM leads with a
dispersive medium and with monitors. Which solver leads with an absorber depends on the size:
FDTDX at one million cells, OpenEM from 3.4 to 43 million, gprMax from 91 million on. With a
dispersive medium OpenEM leads at every size.


### One GPU against 60 processor cores

Median over the sizes from 300 to 600, and how many times faster OpenEM on the card is:

| case | openEMS `cpu` | openEMS `multithreaded` | Meep | OpenEM ÷ openEMS `cpu` | OpenEM ÷ openEMS `multithreaded` | OpenEM ÷ Meep |
|---|---:|---:|---:|---:|---:|---:|
| `vacuum` | 4,798 | 1,540 | 556 | 5.6 | 17.8 | 48.6 |
| `pml` | 3,860 | 875 | 494 | 6.4 | 26.9 | 48.8 |
| `dielectric` | 3,789 | 929 | 478 | 6.5 | 26.1 | 50.4 |
| `dispersive` | 3,408 | 334 | 285 | 6.2 | 61.0 | 73.4 |
| `monitors` | 3,301 | 873 | 441 | 6.4 | 25.5 | 49.8 |

Threads and processes, in the case `pml` at `n` = 300:

| threads (openEMS) or processes (Meep) | openEMS `cpu` | openEMS `multithreaded` | Meep |
|---:|---:|---:|---:|
| 1 | 288 | 106 | 73 |
| 2 | 572 | 201 | 140 |
| 4 | 1,072 | 377 | 232 |
| 8 | 1,916 | 585 | 336 |
| 16 | 3,291 | 768 | 405 |
| 30 | 3,757 | 817 | 456 |
| 60 | 3,547 | 699 | 445 |

None of the three gains from the step from 30 to 60 cores, as one expects of a computation that
is bound by memory bandwidth, on a node that other jobs use as well. The card does five to seven
times the cell updates of the fastest processor engine on these 60 cores, and 16 to 76 times
those of the other two.

### Against the memory bandwidth

An explicit update reads the fields, does a few multiplications and writes the fields back. The
plain update of the six field components reads six arrays and writes three in the magnetic half
step and again in the electric one: 72 bytes for one cell and time step in single precision. A
solver that goes through the grid once for each half step cannot update more cells per second
than the card moves bytes, divided by 72.

`stream.py` measures how many bytes the card moves, with the four kernels of the STREAM
benchmark and with a pure read and a pure write, on arrays of 2 GiB. On three cards of this
model, in GB/s:

| card | copy | scale | add | triad | read | write |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,628 | 2,628 | 2,963 | 2,963 | 3,209 | 3,222 |
| 2 | 2,629 | 2,625 | 2,957 | 2,957 | 3,204 | 3,219 |
| 3 | 2,625 | 2,626 | 2,962 | 2,962 | 3,206 | 3,223 |

The largest rate, 3,223 GB/s, gives a limit of 44,768 million cell updates per second. (The
kernels that read two arrays for every one they write, as the update does, move 2,963 GB/s;
against that rate every share below is a tenth larger. The four cards of the jobs with gprMax
moved 3,221 to 3,227 GB/s.) The best of each solver over the sizes, and its share of the limit:

| case | OpenEM | FDTDX | openEMS `gpu` | gprMax |
|---|---:|---:|---:|---:|
| `vacuum` | 27,927 (62 %) | 23,811 (53 %) | 29,759 (66 %) | 31,890 (71 %) |
| `pml` | 25,106 (56 %) | 19,393 (43 %) | 22,340 (50 %) | 25,870 (58 %) |
| `dielectric` | 25,037 (56 %) | 19,394 (43 %) | 22,544 (50 %) | 25,869 (58 %) |
| `dispersive` | 21,879 (49 %) | 9,983 (22 %) | 20,270 (45 %) | 11,778 (26 %) |
| `monitors` | 23,492 (52 %) | 17,886 (40 %) | 22,096 (49 %) | |

How near can a kernel come? `plain_update.py` is the field update and nothing else: two kernels
of a dozen lines with one coefficient for the whole grid, no absorber, no source and no tables.
On a card of this model (`results/plain/`):

| n | the plain update | with a material number for every field component |
|---:|---:|---:|
| 100 | 55,113 | 29,292 |
| 200 | 38,106 | 30,015 |
| 300 | 39,149 | 30,790 |
| 400 | 39,784 | 31,103 |
| 500 | 39,672 | 31,020 |
| 600 | 39,800 | 31,032 |

From `n` = 200 on the plain update does 85 % to 89 % of the limit (at `n` = 100 its six arrays
fit in the cache of the card, and it is above the limit). The limit is the right yardstick,
then, and no solver comes near it. What separates each solver from it is what its kernels do
besides the plain update:

- **gprMax** reads a material number of four bytes for every field component: 96 bytes for one
  cell and step where the plain update has 72. The plain kernel with such numbers does 30,000 to
  31,100, and gprMax does 29,700 to 31,900 in the empty box from `n` = 200 on. Its kernel is as
  fast as its layout allows, and the fastest of the four there.
- **OpenEM** reaches 62 % of the limit in the empty box and 49 % to 56 % in the other cases. Its
  kernels are general: every cell reads tables along the three axes for its neighbours, the
  walls, the cell sizes and the absorber, so that one kernel serves periodic, conducting and
  absorbing boundaries on graded meshes, and it reads its coefficients through a 16-bit index.
  In the empty box that leaves it 30 % below the plain update. This is where OpenEM has room.
- **openEMS** with its `gpu` engine uses temporal blocking, which takes several time steps for
  one pass through memory and is not held by the limit. It is second in the empty box and
  behind OpenEM and gprMax with an absorber.
- An absorber, materials that change from cell to cell and monitors are bytes on top of the 72
  for every solver.

A kernel that handles one array element per thread does not measure the bandwidth of such a
card: it is held back by the number of threads the card can start, 0.85 TB/s for each array on
this one. `stream.py` gives every thread several elements for that reason.

### What each optimization of OpenEM is worth

Every optimization can be switched off with an environment variable (`openem/knobs.py`), and the
results do not change by a bit. Four of them matter in these problems:

| Name below | Switch | What it does |
|---|---|---|
| one launch | `OPENEM_NO_GRAPH=1` | the kernels of a time step are started as one CUDA graph instead of one by one |
| absorber only | `OPENEM_PSI_SKIP_FRAC=2` | the auxiliary fields of the absorber are updated only in the cells of the absorber |
| coefficient table | `OPENEM_CACB_LUT=0` | a cell reads its update coefficients from a small table through a 16-bit index, instead of from arrays as large as the fields |
| batched monitors | `OPENEM_DFT_BATCH=0` | the running Fourier transforms take the fields of several time steps in one pass |

Switched on one after another, starting from all of them off:

| case | n | all off | + one launch | + absorber only | + coefficient table | + batched monitors (as shipped) | shipped ÷ all off |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vacuum` | 200 | 21,206 | 21,388 | 21,370 | 23,084 | 23,144 | 1.09 |
| `pml` | 200 | 10,587 | 10,622 | 17,474 | 18,644 | 18,646 | 1.76 |
| `dielectric` | 200 | 10,591 | 10,632 | 17,502 | 18,602 | 18,605 | 1.76 |
| `dispersive` | 200 | 9,852 | 9,927 | 15,657 | 16,582 | 16,594 | 1.68 |
| `monitors` | 200 | 6,982 | 7,026 | 9,501 | 9,832 | 16,192 | 2.32 |
| `vacuum` | 400 | 24,414 | 24,499 | 24,436 | 26,575 | 26,641 | 1.09 |
| `pml` | 400 | 11,836 | 11,842 | 22,065 | 23,761 | 23,785 | 2.01 |
| `dielectric` | 400 | 11,827 | 11,835 | 22,075 | 23,699 | 23,734 | 2.01 |
| `dispersive` | 400 | 11,006 | 11,027 | 19,425 | 20,809 | 20,786 | 1.89 |
| `monitors` | 400 | 9,756 | 9,762 | 15,824 | 16,646 | 21,626 | 2.22 |

One of them switched off, and one more that is off as shipped switched on:

| case | n | as shipped | without one launch | without absorber only | without coefficient table | without batched monitors | with the lean kernel |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vacuum` | 200 | 23,144 | −1.4 % | −0.3 % | −7.7 % | +0.1 % | −19.1 % |
| `pml` | 200 | 18,646 | −0.9 % | −40.5 % | −6.1 % | −0.1 % | −0.2 % |
| `dielectric` | 200 | 18,605 | −0.9 % | −40.3 % | −6.0 % | 0.0 % | 0.0 % |
| `dispersive` | 200 | 16,594 | −1.2 % | −37.8 % | −5.6 % | −0.1 % | 0.0 % |
| `monitors` | 200 | 16,192 | −3.0 % | −37.1 % | −5.2 % | −39.3 % | −0.1 % |
| `vacuum` | 400 | 26,641 | −0.3 % | −0.2 % | −8.1 % | −0.3 % | −19.1 % |
| `pml` | 400 | 23,785 | −0.2 % | −47.9 % | −7.3 % | −0.1 % | −10.7 % |
| `dielectric` | 400 | 23,734 | −0.2 % | −47.9 % | −7.1 % | 0.0 % | −11.0 % |
| `dispersive` | 400 | 20,786 | −0.1 % | −44.5 % | −6.6 % | 0.0 % | −11.0 % |
| `monitors` | 400 | 21,626 | −0.7 % | −45.6 % | −6.6 % | −23.0 % | −9.8 % |

With the others on, updating the auxiliary fields only inside the absorber is worth the most, a
factor of 1.6 to 1.9 wherever there is an absorber. Batching the monitors is worth a factor of
1.3 to 1.7 in the case with monitors, and the coefficient table 5 % to 9 % everywhere. Starting
a time step as one graph is worth 3 % at most at these sizes. The lean kernel, a second kernel
for the cells away from the absorber, makes nothing faster here: it changes the throughput by
0.2 % at most in four of the ten rows and costs 10 % to 19 % in the other six. It is therefore off as shipped
(`OPENEM_LEAN=1` switches it on).

### How well the numbers repeat

- **Within a job.** The five timed runs of a record differ by 0.1 % (OpenEM), 0.02 % (FDTDX) and
  1.4 % (openEMS, `gpu`) in the median, and by at most 3.7 %, 1.1 % and 5.0 %. OpenEM at the end
  of each job, after the other two solvers, is within 0.2 % of OpenEM at the beginning
  (`results/gpu/openem_again.jsonl`).
- **Between cards.** OpenEM, FDTDX and openEMS `gpu` were also measured in jobs of their own, on other
  cards of the same model (`results/other_cards/`). Half of those records are within 0.3 % of
  the ones above, nine in ten within 1.4 %, the largest difference is 3.6 %.
- **The jobs with gprMax.** The five timed runs of a record of gprMax differ by 0.2 % in the
  median; in six records, all at `n` = 200 or less with an absorber, they differ by 6 % to
  38 %. OpenEM at the end of each of these jobs is within 0.1 % of OpenEM at the beginning.
- **The processor node** is shared: the timed runs of a record of openEMS differ by 5 % in the
  median and by up to 45 % at the smallest size; those of Meep by 0.6 % and up to 17 %.

### What the time loop leaves out

The seconds before the first time step, which the throughput does not count:

| case | n | OpenEM, building the scene | OpenEM, device setup and readout of a run | FDTDX, setup and compilation | openEMS, before the first step | gprMax, a run outside its time loop |
|---|---:|---:|---:|---:|---:|---:|
| `vacuum` | 200 | 2 | 0.3 | 0.6 | 2 | 5 |
| `vacuum` | 400 | 16 | 2.4 | 0.5 | 12 | 11 |
| `vacuum` | 600 | 52 | 8.4 | 0.6 | 40 | 32 |
| `pml` | 200 | 2 | 0.3 | 0.9 | 3 | 7 |
| `pml` | 400 | 17 | 2.4 | 0.9 | 15 | 16 |
| `pml` | 600 | 58 | 8.4 | 0.9 | 47 | 33 |
| `dielectric` | 200 | 5 | 0.3 | 1.0 | 3 | 7 |
| `dielectric` | 400 | 26 | 3.0 | 0.9 | 17 | 27 |
| `dielectric` | 600 | 74 | 8.2 | 1.0 | 50 | 67 |
| `dispersive` | 200 | 14 | 0.3 | 1.2 | 4 | 4 |
| `dispersive` | 400 | 103 | 1.7 | 1.3 | 22 | 13 |
| `dispersive` | 600 | 344 | 6.2 | 1.0 | 62 | 37 |
| `monitors` | 200 | 2 | 0.6 | 1.7 | 3 | |
| `monitors` | 400 | 17 | 3.4 | 1.5 | 16 | |
| `monitors` | 600 | 58 | 10.8 | 1.3 | 47 | |

Building the scene is where OpenEM turns the Tidy3D objects into material arrays, on the
processor. It is done once for a simulation, and at the larger sizes it is longer than the setup
of the other solvers. A short run on a large grid is dominated by it.

The rows of `dispersive` are of the scene builder these benchmarks ran with. The present one
takes 3, 20 and 60 s for its three sizes, on a node where the earlier one took 12, 90 and 320 s.

## How to read these numbers

- **Throughput is not the time to a result.** That time also holds the setup above, the number
  of time steps and when a solver decides to stop. Every solver takes its own time step: on
  these uniform grids OpenEM steps at 0.99 of the stability limit and Meep, by default, at 0.87
  of it, and a smaller time step means more steps for the same simulated time.
- **Uniform grids in a cube** are the simplest thing a solver meets. The models that antenna and
  circuit designers build have graded meshes, thin sheets and ports; `validation/` runs 85 of
  those and gives their run times.
- **Each solver as it comes**, set up by us from its documentation. Its authors may know
  settings that make it faster; the runners are short and meant to be corrected.
- **One card and one processor model.** Nothing here says how the solvers compare on other
  hardware.
- **Meep computes in double precision**, so its numbers are not a comparison of single-precision
  codes, and the processor node was shared while it and openEMS ran.
- **Speed says nothing about accuracy.** `validation/` compares OpenEM with closed forms, with a
  published measurement and with openEMS on the same grids.

Tidy3D's cloud solver, whose input format OpenEM reads, is not in this benchmark: its time loop
cannot be timed from outside, and its hardware is not ours to choose. `docs/performance.md`
compares whole runs with it on 118 of its published examples instead.

## Files

| File | What it is |
|---|---|
| `cases.py` | the five problems and the form of a record |
| `run_openem.py`, `run_fdtdx.py`, `run_openems.py`, `run_gprmax.py`, `run_meep.py` | one runner per solver |
| `stream.py` | memory bandwidth of the card |
| `plain_update.py` | the field update and nothing else, as a yardstick |
| `summarize.py` | tables from a folder of records |
| `results/gpu/` | OpenEM, FDTDX and openEMS `gpu` on one card per case; OpenEM again at the end of each job; the bandwidth of three cards |
| `results/gprmax/` | OpenEM, gprMax and OpenEM again on one card per case; the bandwidth of the four cards |
| `results/plain/` | the plain update, without and with material numbers |
| `results/other_cards/` | the same three once more, each in jobs of its own |
| `results/cpu/` | the three processor solvers on 60 cores |
| `results/scaling/` | 1 to 60 threads or processes, `pml` at `n` = 300 |
| `results/switches/` | OpenEM with its optimizations switched off and on |

A file is named `<solver>.jsonl`, or `<solver>_<name>.jsonl` for a run with something changed.
`python benchmarks/summarize.py benchmarks/results/gpu` prints the tables of a folder.
