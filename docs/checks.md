# How OpenEM was checked, and how fast it is

[English](checks.md) · [简体中文](checks.zh-CN.md)

## Validation

**Optical examples, with the results of Tidy3D's solver as the reference.**

- **128 notebooks** from the Tidy3D example library, each run end to end and compared number by number
  and figure by figure with the reference output: **81 agree**, **23 agree within a wider band**, and
  **24 differ only in the trajectory** a non-convex optimizer walks (forward results and the first-step
  gradient still line up). The per-notebook table, with the actual numbers, is in
  [`docs/validation.md`](validation.md); 12 further notebooks are held back and the reasons are
  listed there too.
- **23 golden simulations** (`tools/golden.py`) compared **bit for bit** against the baseline. Only the
  flux-objective gradient carries a tolerance, for the reason under Limitations.
- The test suite covers the solver piece by piece (`pytest tests`); the CUDA tests skip on a machine
  without a GPU.
- Times of 118 of these simulations, beside those of Tidy3D: [`docs/performance.md`](performance.md).
  Its times start when the finished scene is handed to the solver. Turning a simulation into material
  arrays and solving its waveguide modes, which the processor does, come on top; the page also gives
  the time of complete runs, from the call to the data.
- What "agree" means, and the band behind each verdict: the table at the top of
  [`docs/validation.md`](validation.md).

**Lines, circuits and antennas, against closed forms, a measurement and a second solver.**
[`validation/`](../validation/README.md) holds 179 simulations of microwave structures, written in the
description format of the chat interface and meshed by OpenEM itself. All of them together take
about two and a half hours on one GPU, nearly all of it for the losses of lines, which are followed to
their last step.

- **Microstrip lines.** The characteristic impedance of a 50 Ω line is 0.94 % from the closed form
  with four cells across the strip and 0.25 % with 24 (13.2 % and 2.5 % without the mesh rule for the
  edges of conducting sheets). The effective permittivity is within 1.3 % on three boards, and the
  attenuation of a lossy line within 6 %.
- **Coupled lines.** The odd-mode impedance is 1.39 % from a static solution of the cross section
  with six cells across the strip (15.2 % without the mesh rule for the gap between the strips).
- **Strips of a resistive film.** A row of strips 0.3 of a wavelength wide, under a wave that meets
  them head on, passes the share of power of an exact solution within 0.012 for 10 to 1000 Ω per
  square, and within 0.042 where the film is inductive, with seven cells across a strip
  (0.105 and 0.26 without the mesh rule for the edges of films).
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
  measurement in the paper is 7.5 GHz. A strip dipole and a monopole have a directivity of 2.138 and
  5.148 dBi, against 2.102 and 5.112 dBi from thin-wire theory, and a radiation efficiency of 0.998.
- **A line through a via.** A 50 Ω line changes sides of its ground plane through a via, from 1 to
  20 GHz. From cells of 0.2 mm around the via to cells of 0.025 mm the S-parameters move by 0.021.
  The power the ports do not get back leaves through a closed box around the model within 0.47 %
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
  current: with the thickness of the foil given (35 µm) it is within 3.3 % on 6 to 24 cells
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
  wavelength and within 0.0012 with 40. A grating of strips as wide as its gaps does to the two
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

**The assistant, measured.** [`evaluation/`](../evaluation/README.md) lets a scripted user give the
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

[`benchmarks/`](../benchmarks/README.md) times the time loop alone on five canonical problems from one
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
runners, every record and how to read them are in [`benchmarks/README.md`](../benchmarks/README.md).
