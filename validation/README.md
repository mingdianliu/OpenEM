# Validation on lines, circuits and antennas

One hundred and seventy-nine simulations of microwave structures whose answer is known from a closed
form, from a static solution of the cross section, from theory or from a published measurement, or
is checked by the balance of power. Most cases take less than a minute on one GPU. Those on the losses
of lines, which are followed to their last step, take up to eleven, and all of them together take about two and
a half hours. Thirty-three of them are also solved by a second, independent solver on the
same grid, and so is an antenna array with up to 256 driven elements (the section on the array).
Forty-two runs of cells with periodic sides, with a plane wave at an angle or a phase between
the cells, are checked against formulas, against each other and against the second solver (the
section on structures that repeat). Sixty-four more runs take their structures from the
tutorials of openEMS and from the example pages of Tidy3D, and are set beside what those report
(the last section).

```bash
python -m validation.report list                 # the cases
python -m validation.report run results          # run them all (needs a GPU)
python -m validation.report run results pair_    # only the cases whose label begins with pair_
python -m validation.report show validation/results/openem    # the tables, from the result files
python -m validation.run microstrip width=0.4 thickness=0.794 permittivity=2.2 cells_h=12
python -m validation.edge_reach                  # the static study behind the mesh rule for edges
```

Every case writes `result.json` (the numbers that are compared) and `curves.npz` (the curves
behind them) into its folder. The files behind the numbers on this page are in `results/`:
`openem/<case>/` for the 179 cases, `openems/<case>/` and `crosscheck/<case>.json` for the
cross-check, `array/` with the same three folders for the array, `periodic/` for the structures
that repeat, and `published/` for the last section. All structures are described in the same
format the chat interface uses (`openem/spec.py`), so they are also examples of that format:
`circuits.py`, `conductors.py`, `boards.py`, `radiators.py`, `arrays.py`, `periodic.py`,
`tutorials.py`, `examples.py` and `openem/antennas.py`.

## What is compared with what

| Structure | Quantity | Reference |
|---|---|---|
| Microstrip line, three boards, width/height 0.3 to 8 | characteristic impedance and effective permittivity, taken from the voltage and the current along the line | closed forms of Hammerstad and Jensen (static) and of Kirschning and Jansen (dispersion) |
| The same with a lossy substrate | attenuation | closed form for the dielectric loss |
| Two coupled lines, two boards, four gaps | even- and odd-mode impedance and effective permittivity | a static finite-difference solution of the cross section (`lines.coupled_static`), which agrees with the closed forms of Kirschning and Jansen within 0.5 % |
| The same | near-end coupling | four-port formulas of two coupled lines with the static mode values |
| Coplanar line over a ground plane, between two conducting walls that join its sheets to the ground plane, three gaps | characteristic impedance and effective permittivity | a static finite-difference solution of the cross section (`lines.coplanar_static`), which agrees with the closed form of Ghione and Naldi within 0.5 % for these lines when the walls are far away |
| Stripline between two conducting walls that join its two planes | characteristic impedance and effective permittivity | a static finite-difference solution of the cross section (`lines.stripline_static`), which is 0.013 % under the closed form of Cohn, whose mapping is exact, when the walls are far away; the static field on the grid lines of each run |
| Low-pass filter, branch-line coupler, line-fed patch of Sheen et al. (1990) | cutoff, notch, power split, resonance | agreement between three meshes; measured resonance of the patch (7.5 GHz) |
| Microstrip line through a via to the other side of its ground plane, square and round via | S-parameters from 1 to 20 GHz; the power the ports do not get back | agreement between five meshes; openEMS on the same grid; the power that leaves through a closed box around the model |
| Rectangular waveguide and cavity with walls of copper and of a poorer metal | attenuation of the TE10 mode, quality factor of the TE101 mode | the perturbation formulas for the loss in the walls |
| Microstrip line with strip and ground plane of copper, as a sheet without thickness, as a foil of 17.5, 35 and 70 µm, and as a box as thick as the foil | conductor attenuation, of the strip and of the ground plane apart | the loss integral of the static field of the cross section, for the same strip on the same grid lines and for a strip with the thickness of the foil |
| Two coupled lines and a coplanar line of copper foil, whose rims face each other across a gap | conductor attenuation of each mode, of all conductors and of each apart | the loss integral of the static field of the cross section in that mode, for the same sheets on the same grid lines and for conductors with the thickness of the foil |
| A stripline of copper foil of 35 and 17.5 µm, whose strip has the same field on its two faces | conductor attenuation, of the strip and of the two planes apart | the loss integral of the static field of the cross section, for the same strip on the same grid lines and for a strip with the thickness of the foil, whose line has less impedance |
| Two microstrip lines, a stripline and a resonator that is all board, with the loss tangent as a conductivity and held over the band | attenuation from 1 to 10 GHz, quality factors of nine modes | the closed form of the dielectric loss with the permittivity of each model, which for the stripline is that of a plane wave in the board; a loss tangent that does not change with the frequency |
| A strip of air between two plates of metal, the waveguides, the coaxial line and the line of copper foil, with the surface resistance of the middle of the band and with the surface impedance over the band | quality factors of nine modes, attenuation over the band | the closed forms with the surface impedance of each model; a resistance that grows as the root of the frequency |
| Strip dipole, strip monopole on a ground plane | resonance, resistance, directivity, pattern, radiation efficiency | thin-wire theory with a sinusoidal current; efficiency 1 for lossless metal |
| Probe-fed patch | directivity, efficiency, front-to-back ratio | efficiency 1; pattern checks |
| Array of 2 × 2 to 16 × 16 line-fed patches, all elements driven in one run | gain, beam, active reflection of every element | the sum of the runs with one element driven; the directivity of a uniform aperture; the array factor; openEMS on the same grid |
| A plane wave at 27° to 82° through a cell with periodic sides: empty, with a slab, a lossy slab, a lossy slab on a conducting wall | reflected and passed share of the power, the diffraction orders | all of the power in the empty cell; the formula of a layer at the angle the wave has at each frequency; the flux through the cell |
| A grating of conducting strips as wide as its gaps, two orders on each side | the power of every order, for both polarizations | Babinet's principle for a screen that is its own complement |
| One cell of a phased array of patches, with a phase between the cells along one axis or both | the power and the angle of every order | the power the port does not get back; the grating equation |
| A block of metal on a port, with a phase between the cells | reflection | the couplings of a row of six such cells with plain periodic sides, added up with that phase |
| A monopole between neighbours in antiphase | reflection, the orders | the same cell between four conducting walls; openEMS on the same grid; the power the port does not get back |

## Results

One NVIDIA H800, single precision. "Cells" in the tables counts the cells across the strip and
across the substrate.

**Microstrip lines.** A 50 Ω line on a 0.794 mm substrate of permittivity 2.2:

| Cells (strip × substrate) | 4 × 2 | 6 × 3 | 8 × 4 | 12 × 6 | 16 × 8 | 24 × 12 |
|---|---|---|---|---|---|---|
| Error of Z0 with the edge correction | −0.94 % | −0.56 % | −0.44 % | −0.33 % | −0.29 % | −0.25 % |
| Error of Z0 without it | −13.24 % | −9.17 % | −6.99 % | −4.78 % | −3.65 % | −2.50 % |

The edge correction places the grid lines around the edge of a conducting sheet so that the sheet
acts as wide as it is drawn (`openem/mesh.py`). Narrow lines need cells across the substrate
that are not much thicker than the cells across the strip: a line of half the substrate height
is 4.7 % low with 6 × 6 cells and 1.7 % low with 6 × 12. The description builder says so when a
description needs it. The effective permittivity is within 1.3 % with the edge correction and
within 1.8 % without it, and the attenuation of a lossy line within 6 %.

**Loss.** A loss tangent is simulated as the conductivity that gives it at the middle of the band
(`openem/spec.py`), and the attenuation above is compared there, at 5.5 GHz. Away from the middle
a line follows that conductivity and not a constant loss tangent. At 1 GHz, where the conductivity
acts as a loss tangent 5.5 times larger, the two 60 mm lines lose 0.352 dB and 1.007 dB (from S21
with the reflected power taken out); the closed form with the larger loss tangent gives 0.355 dB
and 1.000 dB. The description builder warns when a band is wide enough for this to matter and
names the loss tangent that acts at its two ends. A description can ask for a loss tangent that
holds over the whole band instead (Losses over a band, below).

**Coupled lines.** Two 2 mm lines 0.4 mm apart on the same substrate, mesh left to the grid:

| Cells (strip × substrate) | 6 × 3 | 8 × 4 | 12 × 6 | 16 × 8 | 24 × 12 | without the gap rule, 6 × 3 |
|---|---|---|---|---|---|---|
| Error of the odd-mode impedance | −1.39 % | −0.90 % | −0.75 % | −0.66 % | −0.48 % | −15.2 % |
| Near-end coupling, model −14.59 dB | −14.37 | −14.46 | −14.45 | −14.45 | −14.48 | −11.71 |

The gap between two sheets of one plane gets cells of its own whose two outer ones hold the
edges. Where each edge has to sit inside its cell follows from how far a sheet that ends on a
grid line acts beyond that line: about a quarter of `(a^p + n^p)^(1/p)` with `p = 9/4`, for a
cell `a` long across the edge and cells `n` thick normal to the sheet. `edge_reach.py` measures
this law in the static limit (116 meshes, permittivities 1 to 9.8, largest difference 6.2 %).
For square cells it is the familiar third of a cell.

**A coplanar line.** A strip of 1.6 mm between two sheets 0.2 mm away, on the same substrate
over its ground plane (`coplanar_*`). The sheets are 1.5 mm wide and end on two conducting walls
that join them to the ground plane, as two rows of vias do on a board, and the ports stand between
the ground plane and the two ends of the strip. The reference is a static solution of this cross
section (`lines.coplanar_static`); with the walls far away it is within 0.5 % of the closed form
of Ghione and Naldi, whose sheets have no end, for each of the three lines below.

| Strip and gap | 1.6 and 0.2 mm | 1.6 and 0.2 mm | 1.6 and 0.2 mm | 1.6 and 0.2 mm | 2.0 and 0.4 mm | 1.0 and 0.1 mm |
|---|---|---|---|---|---|---|
| Cells (strip × substrate) | 6 × 3 | 8 × 4 | 12 × 6 | 24 × 12 | 12 × 6 | 16 × 8 |
| Cells across a gap | 2 | 2 | 2 | 3 | 3 | 2 |
| Impedance of the static solution | 51.22 Ω | 51.22 Ω | 51.22 Ω | 51.22 Ω | 50.11 Ω | 55.43 Ω |
| Error of the impedance | −2.31 % | −1.25 % | −0.87 % | −0.56 % | −0.62 % | −1.19 % |
| Error of the effective permittivity | −1.14 % | −0.85 % | −0.58 % | −0.34 % | −0.29 % | −0.95 % |

With six cells across the strip the builder warns that cells 0.3 mm thick cannot hold the edges
of a gap of 0.2 mm, and names the four cells across the board that can.

The walls stand close to the gaps for a reason. Sheets, walls and ground plane enclose the board
as a waveguide does, whose first mode runs along the line above c / (2a√ε), with a from wall to
wall: 17 to 24 GHz for these three lines, and 11.5 to 14 GHz with the walls 3 mm from the gaps.
There a pulse for 1 to 10 GHz drives that mode, nothing matches it at the ends of the sheets, and
it rings on. In trial runs, which are not among the stored cases (`side` sets the distance), the
line of 2.0 mm on 24 × 12 cells with the walls at 3 mm had not fallen to 10⁻¹⁰ of its peak energy
after all its 215,230 steps, and as a line of perfect conductors it seemed to gain 0.096 Np/m at
10 GHz; with the walls at 1.5 mm it was there after 76,800 steps and seemed to gain 0.011 Np/m.
These runs also go on until the energy is 10⁻¹⁰ of its peak (`run.shutoff`; the default is
10⁻⁸), because the attenuation of such a line, a few tenths of a neper per metre, is read from
20 mm of it: stopped at 10⁻⁶, the end of the run shows there as a ripple of 0.004 to 0.02 Np/m
over the band.

**A stripline.** A strip of 1.3 mm in the middle of 1.588 mm of the same board, between two
ground planes: 50 Ω (`stripline_*`). Two conducting walls 1 mm beside the strip join the planes,
as the two rows of vias of such a line do, and the ports stand between the lower plane and the
two ends of the strip. The board fills the line, so its wave is a plane wave in the board and its
effective permittivity is that of the board. The reference for the impedance is a static solution
of the cross section (`lines.stripline_static`), 49.92 Ω; with the walls far away it is 0.013 %
under the closed form of Cohn (50.42 Ω), whose mapping is exact. Beside it stands the impedance of
the static field on the grid lines of each run (`conductors.stripline_on_lines`), which has the
strip as the grid holds it.

| Cells (strip × each of the two layers) | 6 × 6 | 12 × 12 | 24 × 24 | 6 × 3 | 12 × 6 | 24 × 12 |
|---|---|---|---|---|---|---|
| Error of the impedance | +0.33 % | +0.00 % | −0.06 % | −2.11 % | −1.19 % | −0.66 % |
| The same against the static field on the grid of the run | −0.001 % | −0.001 % | −0.001 % | −0.001 % | −0.001 % | −0.001 % |
| Error of the effective permittivity | +0.02 % | +0.02 % | +0.02 % | +0.02 % | +0.02 % | +0.02 % |

- **The solver adds nothing to what its grid says.** On every mesh the impedance of the run is
  within 0.002 % of that of the static field on its own grid lines, and the effective permittivity
  at 1 to 2 GHz is 0.02 % over that of the board. Up to 10 GHz it rises by 0.79 %: the dispersion
  of a grid of 20 cells per wavelength along the line.
- **What the mesh costs depends on the shape of the cells at the two edges of the strip.** The
  last conducting line lies a third of a cell inside a drawn edge that is not on a gap, and how
  far a sheet acts beyond that line grows with the thickness of the cells normal to it. The
  impedance of this line falls by 0.51 % for each 0.01 mm of width, so the errors say how far.
  With as many cells across each layer as across the strip the cells are 0.61 times as thick as
  they are wide, the strip acts 0.32 to 0.35 of a cell beyond its last line, and the impedance is
  within 0.4 %. With half as many they are 1.22 times as thick, the strip acts 0.43 to 0.45 of a
  cell beyond it and so wider than it is drawn, and the impedance is 0.7 to 2.1 % low. The law of
  the reach of above, which was measured on microstrip lines, gives 0.28 and 0.38 of a cell for
  the two shapes: it has the difference between them and is 11 to 18 % short of both. It is the
  narrow microstrip line of above again: a strip that is not much wider than the board is thick
  wants cells across the board that are not thicker than those across the strip.

Planes and walls enclose the board as a waveguide does, as the sheets of the coplanar line do:
with the walls 1 mm beside the strip its first mode starts at 30.6 GHz, and the run on 12 × 6
cells is over after 4,000 of its 136,495 steps. In trial runs with the walls at 1.5 mm, which are
not among the stored cases (`side` sets the distance), the mode started at 23.5 GHz: once the
pulse had left, the energy fell by a factor of ten in 50,000 steps, and the line of perfect
conductors seemed to gain up to 0.007 Np/m in the band, against 0.0012 Np/m with the walls at
1 mm. Below its start the mode falls off along the line from each port, the more slowly the
nearer the band comes to it; the apparent gain is consistent with what is left of it over the
middle half of the line, where the wave is measured.

**Circuits of Sheen et al.** From 6 × 3 to 14 × 6 cells the −3 dB frequency of the filter moves
from 5.581 to 5.599 GHz and its notch from 8.202 to 8.240 GHz; the coupler splits the power into
−2.61 and −4.18 dB at 6.5 GHz with 91.5° between the two outputs, and its best match stays at
6.79 to 6.81 GHz. The patch resonates at 7.592 GHz; the measurement in the paper is 7.5 GHz.

**Antennas.**

| Antenna | Resonance | Resistance | Directivity | Theory | Radiation efficiency |
|---|---|---|---|---|---|
| Strip dipole, 0.47 wavelengths | 0.9971 GHz | 72.0 Ω | 2.138 dBi | 2.102 dBi | 0.998 |
| Strip monopole on a ground plane | 0.9977 GHz | 36.0 Ω | 5.148 dBi | 5.112 dBi | 0.998 |
| Line-fed patch | 7.592 GHz | | 7.44 dBi | | 0.998 |
| Probe-fed patch | 2.381 GHz | | 6.77 dBi | | 1.001 |

Between 20 and 40 cells per wavelength the resonance of the dipole moves from 0.9938 to 0.9987 GHz. That is
0.9 to 0.4 % too low: finite elements of third order give 1.0026 GHz and 71.8 Ω, and a run with cells of
0.06 mm at the strip 1.0019 GHz and 72.0 Ω. The cells on both sides of the strip, which stands far from any
other conductor, are half its width by themselves. In cells of 5 to 10 mm, as the wavelength alone asks for, a
strip of 2 mm acts wider than drawn, and the dipole resonates at 0.980 to 0.988 GHz.

## The same models in openEMS

Thirty-three of the cases were solved a second time by openEMS 0.37 (https://www.openems.de), an FDTD
solver written independently of OpenEM, with its established engine on processors
(`crosscheck.py`).

```bash
python -m validation.crosscheck export model.json --label dipole     # needs OpenEM and Tidy3D
python -m validation.crosscheck openems model.json out/dipole        # needs openEMS
python -m validation.crosscheck compare validation/results/openem/dipole validation/results/openems/dipole
python -m validation.crosscheck table validation/results/crosscheck/*.json
```

`export` writes the model as OpenEM simulates it: the grid lines, the objects, the ports, the
walls, the frequencies. `openems` builds that model from the parts of openEMS: its metal and
materials, its lumped ports, its absorber, its near-field to far-field transform. Both solvers
then discretise the same objects on the same grid lines, with ports of the same kind, a resistor
and a source across the gap between two conductors. The update equations and their
coefficients, the materials on the grid, the absorber, the port voltages and currents and the
transforms to frequency and to the far field are independent.

| Structures | Cases | S-parameters, largest difference over the band | What else agrees |
|---|---|---|---|
| Dipole and monopole, three meshes each | 6 | 0.0005 to 0.0007 | resonance within 0.02 %, resistance within 0.03 Ω, directivity within 0.02 dB |
| Probe-fed and line-fed patch | 2 | 0.004 and 0.027 | notch of S11 within 0.01 %, directivity within 0.012 dB |
| Microstrip lines on three boards, two of them lossy | 8 | 0.016 to 0.053 | level of S21 within 0.13 dB |
| Coupled lines on two boards | 8 | 0.017 to 0.053 | level of S21 within 0.08 dB, null of the coupling within 0.3 % |
| Low-pass filter, three meshes | 3 | 0.026 to 0.064 | notch of S21 within 0.01 %, best match within 0.05 % |
| Branch-line coupler, three meshes | 3 | 0.014 to 0.025 | best match within 0.11 %, notch of the isolated port within 0.12 % |
| Line through a square via, two meshes | 2 | 0.055 and 0.059 | level of S21 within 0.03 dB up to 10 GHz (the next section) |

The difference is that of the complex S-parameter, the largest over the band and over the
entries of the matrix; 0.01 is −40 dB.

| Antenna | Cells per wavelength | Resonance, OpenEM / openEMS | Resistance | Directivity |
|---|---|---|---|---|
| Strip dipole | 20 | 0.9938 / 0.9939 GHz | 71.88 / 71.90 Ω | 2.139 / 2.145 dBi |
| | 30 | 0.9971 / 0.9972 GHz | 71.98 / 72.00 Ω | 2.138 / 2.141 dBi |
| | 40 | 0.9987 / 0.9988 GHz | 71.98 / 72.00 Ω | 2.137 / 2.139 dBi |
| Strip monopole | 20 | 0.9944 / 0.9944 GHz | 35.99 / 36.00 Ω | 5.149 / 5.163 dBi |
| | 30 | 0.9977 / 0.9978 GHz | 36.04 / 36.05 Ω | 5.148 / 5.159 dBi |
| | 40 | 0.9993 / 0.9993 GHz | 36.04 / 36.05 Ω | 5.147 / 5.156 dBi |
| Probe-fed patch | | 2.3814 / 2.3813 GHz | | 6.766 / 6.764 dBi |
| Line-fed patch | | 7.5918 / 7.5921 GHz | | 7.442 / 7.453 dBi |

| Circuit of Sheen et al. | Cells (strip × substrate) | Notch of S21, OpenEM / openEMS | Best match, OpenEM / openEMS |
|---|---|---|---|
| Low-pass filter | 6 × 3 | 8.2025 / 8.2024 GHz | 5.0168 / 5.0185 GHz |
| | 10 × 4 | 8.2308 / 8.2309 GHz | 5.0202 / 5.0227 GHz |
| | 14 × 6 | 8.2402 / 8.2402 GHz | 5.0265 / 5.0264 GHz |
| Branch-line coupler (port 2 is the isolated one) | 6 × 3 | 6.7743 / 6.7824 GHz | 6.7899 / 6.7850 GHz |
| | 10 × 4 | 6.7924 / 6.7981 GHz | 6.8060 / 6.8037 GHz |
| | 14 × 6 | 6.7934 / 6.7981 GHz | 6.8039 / 6.7967 GHz |

Two things have to be the same on both sides before the numbers can be compared.

**The reference plane of a port.** openEMS measures the current of a port with the magnetic
field around it. OpenEM takes the current in the resistor and the source, which also charges
the port's own cells. `openems` adds the current of that capacitance, known from the grid (7 to
102 fF here), to the current openEMS measured; it keeps the S-matrix as openEMS measured it in
`s_own`. As measured, the reflection of the dipole differs by 0.007 instead of 0.001 and the
filter by 0.166 instead of 0.026.

What then remains between the two solvers belongs to the ports and not to the lines. The
transmission through a line differs by a fixed delay of 0.2 to 1.2 ps, and it is the same when
the line is made longer (`results/lengths/`):

| Line | Length | Delay of the line | Delay in openEMS minus delay in OpenEM |
|---|---|---|---|
| 50 Ω line, permittivity 2.2 | 20 mm / 60 mm | 97.7 / 282.8 ps | +0.31 / +0.30 ps |
| Line on FR-4 | 20 mm / 60 mm | 137.9 / 394.3 ps | +0.87 / +0.86 ps |
| Pair of lines on alumina | 20 mm / 40 mm | 175.1 / 345.4 ps | +1.15 / +1.17 ps |

The delay per length of the two solvers therefore agrees within 0.02 %. With this fixed delay
taken out, the transmission of the sixteen lines and pairs differs by 0.001 to 0.013 instead of
0.016 to 0.053.

**The box of the far field.** openEMS integrates over the box it chooses itself, one cell inside
the absorber, and OpenEM over a box half way between the antenna and the absorber. The radiated
power is the far field integrated over all directions on both sides. With these boxes the
radiated power is 0.997 to 1.001 of the power the port delivers in OpenEM and 0.993 to 1.011 in
openEMS. (When we gave openEMS the closer box, its far field carried 9.6 % more power than its
port delivered, for the dipole; we did not look for the cause.)

## A line through a via

A 50 Ω line changes sides of its ground plane (`circuits.via_transition`): two boards of the
laminate of Sheen et al. back to back with the ground plane between them, a 2.413 mm line on
top from port 1, a via through a square opening of 1.8 mm in the ground plane, and a line
underneath that goes on to port 2. Each line is 15 mm long and ends half its width beyond the
via; the band is 1 to 20 GHz. No closed form gives the answer here. The case is checked by its
own convergence, by the second solver and by the balance of power.

**Convergence.** A square via, 0.6 mm on a side. The cell size is that of the cells around the
via and across the strips; the cells across the boards are two thirds of it.

| Cells around the via | 0.3 mm | 0.2 mm | 0.1 mm | 0.05 mm | 0.025 mm |
|---|---|---|---|---|---|
| Cells of the model | 0.55 million | 0.67 million | 1.19 million | 2.83 million | 9.09 million |
| S11 at 5 / 10 / 20 GHz | −17.61 / −15.59 / −5.65 dB | −19.21 / −18.23 / −6.08 dB | −19.32 / −18.71 / −6.19 dB | −19.37 / −18.98 / −6.24 dB | −19.39 / −19.12 / −6.25 dB |
| S21 at 5 / 10 / 20 GHz | −0.17 / −0.40 / −3.50 dB | −0.15 / −0.34 / −3.22 dB | −0.15 / −0.33 / −3.19 dB | −0.15 / −0.33 / −3.19 dB | −0.15 / −0.33 / −3.19 dB |
| Largest difference to the finest mesh over the band, S11 / S21 | 0.078 / 0.047 | 0.021 / 0.013 | 0.010 / 0.008 | 0.003 / 0.002 | |
| Run | 2.7 s | 2.7 s | 5.7 s | 13.4 s | 39.4 s |

The edge of a strip and the edge of the opening under it are 0.31 mm apart. The edge correction
needs a cell for each of them, so the cells there have to be about 0.27 mm or smaller; with
larger ones the mesh generator puts a grid line on both edges, and the strips then act wider
than they are.

**openEMS on the same grid.**

| Via | Cells around the via | S11, largest difference | S21 | S21 with the fixed delay taken out | Delay in openEMS minus delay in OpenEM |
|---|---|---|---|---|---|
| Square | 0.2 mm | 0.034 | 0.059 | 0.014 | +0.64 ps |
| Square | 0.1 mm | 0.039 | 0.055 | 0.009 | +0.60 ps |

As for the lines of the section before, most of the difference in the transmission is the fixed
delay of the ports. The level of S21 agrees within 0.03 dB up to 10 GHz; its largest difference,
0.09 to 0.18 dB, is at 17 to 20 GHz.

With a round via the two solvers no longer draw the same conductor: openEMS holds the edges of
the grid whose middle lies in the metal, and OpenEM closes the steps that these edges make (the
section on walls in steps). That adds 680 edges to the 2,768 of the round via with cells of
0.1 mm, and the S-parameters are then 0.24 and 0.30 apart. With the same edges as openEMS they
were 0.026 and 0.055 apart, as for the square via.

**The balance of power.** Nothing in this model absorbs power but the two ports. What they do
not get back, `1 − |S11|² − |S21|²` of the power available from the source, has to leave the
model as radiation and as waves in the boards. Six flux monitors close a box around the
transition and its ports and measure what leaves (`circuits.flux_box`). The two numbers do not
agree at first: at 10 GHz the ports miss 6.1 % and 5.2 % leaves through the box.

The rest is taken by the ports themselves. A lumped port is a sheet of resistance between two
conductors, here 2.4 mm wide and 0.8 mm high, and its S-parameters use the voltage averaged
over that sheet. A resistive sheet in a field that is not uniform takes more power than its
average voltage accounts for: more by the factor `1 + r`, where `r` is the variance of the field
over the sheet divided by the square of its mean. `run._balance` takes `r` from the field on the
cells of each port. It is 0.0002 to 0.0004 at 2 GHz, 0.004 at 10 GHz and 0.011 to 0.024 at
20 GHz, and it changes little with the mesh (the two sheets together take 0.71 % at 10 GHz with
cells of 0.2 mm and 0.81 % with cells of 0.025 mm).

| Share of the power available from the source | 2 GHz | 5 GHz | 10 GHz | 15 GHz | 20 GHz |
|---|---|---|---|---|---|
| **Line through the via**, cells of 0.05 mm: not returned to the ports | 0.18 % | 2.24 % | 6.07 % | 13.90 % | 28.18 % |
| leaves through the box | 0.10 % | 1.93 % | 5.23 % | 12.50 % | 25.73 % |
| taken by the two port sheets beyond their voltage | 0.07 % | 0.30 % | 0.79 % | 1.28 % | 2.26 % |
| left over | 0.01 % | 0.01 % | 0.05 % | 0.11 % | 0.19 % |
| **Straight line between the same ports**, 12 × 6 cells: not returned to the ports | 0.07 % | 0.85 % | 4.05 % | 8.39 % | 14.53 % |
| leaves through the box | 0.13 % | 0.63 % | 3.35 % | 7.09 % | 12.31 % |
| taken by the two port sheets beyond their voltage | 0.04 % | 0.22 % | 0.76 % | 1.41 % | 2.41 % |
| left over | −0.09 % | −0.01 % | −0.06 % | −0.11 % | −0.19 % |

With the sheets counted, the balance closes within 0.07 to 0.48 % of the available power at
every whole GHz from 1 to 20, on all thirteen models of this section; without them it is off by
1.7 to 2.7 %. The sheet voltages taken from the field agree with those of the S-parameters
within 0.08 %.

The second half of the table is a straight 50 Ω line of the same length between the same two
ports (`line_balance`). It loses 3.3 % of the power through the box at 10 GHz and 12.3 % at
20 GHz: each port is a current 0.8 mm high between the ground plane and the open end of a
strip, and it radiates. About half of what leaves the model with the via at 20 GHz (25.7 %)
leaves the straight line as well. A lumped port stands for a feed of that size, with its
radiation and with the power its sheet takes; it is not a reference plane without size. OpenEM
does not have ports that launch the mode of a line yet.

**A round via.** OpenEM draws a round conductor in the steps of the grid, with the steps closed
(below). The same transition with a round via 0.6 mm across, beside a square one: in the static
limit a square post acts as a round one whose radius is 0.59 times its side (Balanis), so a
square via of 0.508 mm stands for this round one:

| Cells around the via | 0.1 mm | 0.05 mm | 0.025 mm |
|---|---|---|---|
| Round via, 0.6 mm across: S11 at 10 / 20 GHz | −21.12 / −7.54 dB | −21.77 / −7.83 dB | −22.03 / −7.91 dB |
| Largest difference to its finest mesh, S11 / S21 | 0.019 / 0.023 | 0.004 / 0.005 | |
| Square via of 0.508 mm: S11 at 10 / 20 GHz | −21.71 / −7.92 dB | −22.15 / −8.08 dB | −22.38 / −8.13 dB |
| Largest difference to its finest mesh, S11 / S21 | 0.012 / 0.014 | 0.004 / 0.004 | |
| Round via against the square one at 0.025 mm, S11 / S21 | 0.029 / 0.035 | 0.015 / 0.017 | 0.011 / 0.012 |

The round via settles as fast as the square one, and the two stay 0.012 apart: the rule of 0.59
is one for a long post. With the steps open, as they were drawn at first, the round via was
0.16 and 0.18 from its own finest mesh at 0.1 mm and still 0.05 at 0.05 mm.

## Conductors of a real metal

A metal with a finite conductivity stays a perfect conductor on the grid, and each of its surfaces
loses power with the surface resistance Rs = √(π f μ0 / σ) of the middle of the band
(`openem/scene/surface.py`; copper at 10 GHz: 26.1 mΩ). Sixty cases test this: a waveguide
and a box-shaped cavity, whose walls lie on the grid and whose loss has a closed form; a
cylindrical cavity and a coaxial line, whose round walls the grid draws in steps; a
microstrip line, whose strip has a rim, as a sheet without thickness, as a foil, and as a box
as thick as the foil; two coupled lines and a coplanar line of foil, whose rims face each
other across a gap; and a stripline of foil, whose strip has the same field on its two faces.

**Walls.** A rectangular waveguide of 22.86 × 10.16 mm (TE10 mode, 8 to 12 GHz) and a cavity of
the same cross section and 22.86 mm length (TE101 mode at 9.27 GHz), each an air box in a block of
metal. The attenuation of the guide comes from the power through two planes 200 mm apart, taken
relative to a run with perfect walls on the same mesh. The quality factor of the cavity is that
of a pole fitted to the field at 41 frequencies across the resonance. Both are run for copper
and for a metal with 24 times its surface resistance (10⁵ S/m):

| | Cells across the air | Copper | 10⁵ S/m |
|---|---|---|---|
| Attenuation at 8 / 10 / 12 GHz, error | 24 × 12 | +0.04 / +0.41 / +0.77 % | +0.01 / +0.37 / +0.73 % |
| | 48 × 24 | +0.08 / +0.16 / +0.25 % | +0.03 / +0.11 / +0.20 % |
| Quality factor, error (closed form 7837.8 and 325.4) | 24 × 12 × 24 | +0.18 % | +0.22 % |
| | 48 × 24 × 48 | +0.05 % | +0.09 % |

The closed forms are the perturbation formulas of the textbooks with one surface resistance at
all frequencies, which is what the model simulates. Three things to know:

- **The surface resistance does not follow the frequency.** That of a real metal grows as the
  root of the frequency, so between 8 and 12 GHz the model loses 11.8 % too much at 8 GHz and
  8.7 % too little at 12 GHz. The description builder warns when a band is wider than a factor of
  two and names the values at its two ends.
- **A real cavity resonates lower.** The field inside a real metal also stores magnetic energy
  (its surface reactance equals its surface resistance), which lowers a resonance by half its
  width: 0.59 MHz for the copper box. The model leaves this out. Its own resonances lie above
  those of the same grid with perfect walls by π f Δt times half their width, which is 30 kHz
  and 715 kHz for the two metals on the coarser mesh, a by-product of how the loss is stepped in
  time.
- **The waveguide needs a long run.** The pulse also excites the guide near its cut-off at
  6.56 GHz, where the wave hardly moves and the absorber hardly absorbs. After 0.15 µs the ratio
  of the two powers still ripples by 2 × 10⁻⁴ over the band, which moves the attenuation of
  copper walls by up to 1.7 %. The cases run 0.6 µs, after which the ripple is 8 × 10⁻⁸. A run
  that is asked for with `"shutoff": 0` runs its whole time.

A wall named `pec` in `boundaries` has no loss. A wall that is to lose power is drawn as a metal:
a block that holds the air, as here, or a sheet on the low wall of its axis, as the ground plane
below.

**A wall that the grid draws in steps.** A cylindrical cavity of 12 mm radius in a block of
metal. The grid cannot follow its side wall and draws it in steps of one cell. Two modes are
measured as the cavity above, after a first run that finds the resonance: the TM010 mode of a
cavity 10 mm high (9.56 GHz), whose magnetic field runs around the axis and whose side wall
takes 45 % of the loss, and the TE111 mode of a cavity 30 mm high (8.86 GHz), where 71 % of the
loss is that of the magnetic field along the axis on the side wall.

| Mode | Metal | Cells across the diameter | Quality factor | Closed form | Error | Without the share of the steps | Resonance against the closed form |
|---|---|---|---|---|---|---|---|
| TM010 | 10⁵ S/m | 30 | 332.5 | 335.1 | −0.78 % | +7.56 % | +0.49 % |
| | | 60 | 334.0 | | −0.35 % | +7.96 % | +0.31 % |
| | | 120 | 334.0 | | −0.33 % | | +0.07 % |
| | copper | 30 | 8004.0 | 8070.9 | −0.83 % | | +0.49 % |
| TE111 | 10⁵ S/m | 30 | 522.8 | 523.9 | −0.21 % | −15.08 % | −1.31 % |
| | | 60 | 523.3 | | −0.11 % | −15.12 % | −0.64 % |

**The steps are closed.** An edge of the grid is conducting by what lies at its middle. On a wall
that does not run along the grid some edges then stick out of the conductor like hairs. The
charge on them counts, but no current can run from one to the next, so the magnetic field
reaches past them: the wall is in one place for the electric field and up to a cell further out
for the magnetic one. So a face of the grid with three conducting edges gets its fourth when an
end of that edge lies outside the conductors (`conducting_edges` in `openem/scene/media.py`).
Where both of its ends lie on a conductor it stays free: that is how the closed end of a slot
one cell wide looks. A wall along the grid on a grid line is not touched by this. One that lies
between two grid lines is drawn on the nearer of the two, half a cell off at most. Before this
rule the resonance of the TM010 cavity was 2.51 %, 1.08 % and 0.51 % low on the three meshes, and
that of the TE111 cavity 2.27 % and 1.50 %.

Two rules make the loss of such a wall right:

- **A step is not a second wall.** Every field component is sampled at its own place. Where the
  wall crosses a cell, the edges that point into the wall conduct, and an H component can have
  three conducting edges around it: the wall and two edges that end in it. Counting each of
  them, as the model did at first (with the steps still open), gave the TM010 cavity a quality
  factor 19 %, 14 % and 9 % too low with 30, 60 and 120 cells across. The four edges are now
  taken as two pairs, and a pair
  of conducting edges beside a conducting edge of the other pair is the inside of the
  conductor and counts for nothing. The walls of the cases above lie on the grid, and their
  loss is the same to the last digit under both ways of counting.
- **The steps have more area than the wall and carry the same current.** With the normal of
  the wall (n1, n2) across the axis of the cylinder, a magnetic field along the axis is the
  same on every step and loses |n1| + |n2| times what it loses on the wall, 27 % too much on
  average around a circle. A field around the axis is shared out over the steps unevenly and
  loses less than on the wall: all of it where the wall runs along the grid, 1/√2 of it at 45°,
  17 % too little on average around a circle. This share follows from the static field in front
  of a straight wall drawn in steps, a difference equation in one variable that
  `surface.steps_loss` solves for the slope of the wall (a slope of 1:2 gives 4/√5 − 1). The
  terms beside the side of a cylinder along a grid axis are divided by these factors. The
  column "without the share of the steps" is the same run without this division.

Three things to know:

- **The resonance still comes out low where the currents run around the cavity**, as in the
  TE111 mode: by 1.3 % with 30 cells across and 0.6 % with 60. For such currents the steps act as
  a wall up to 0.3 cell farther out. For currents along the axis, as in the TM010 mode, the wall
  is where it is drawn within a tenth of a cell. That is the shape of the wall on the grid and not
  its loss, and a perfect conductor shows it as well. The description builder warns about a round
  cavity in metal and names the number of cells that brings the shift to 1 %;
  `mesh.conformal` takes it away.
- **Only cylinders along a grid axis are known to be round**, as a rod, a hole or the dielectric
  of a coaxial line. A sphere, a cone or a slanted side of a polygon is counted by the first
  rule alone: on a surface that takes every direction, between 17 % too little and 27 % too
  much, depending on the direction of the current (29 % and 41 % where the surface lies at 45°
  to the grid).
- **The closed end of a slot one cell wide** has the same three conducting edges around the H
  component of its last cell as a step has. That component takes the loss of the wall that
  closes the slot and not that of the two side walls beside it.

**A coaxial line.** Both conductors of a coaxial line are round, and the current of its wave
runs along them, across the steps. A 7 mm air line (radii 1.52 and 3.5 mm, 50.0 Ω) is measured
twice: its attenuation with conductors of copper from 4 to 8 GHz, as that of the waveguide, and
a section 25 mm long between two walls of the domain, which short it at both ends, with
conductors of 10⁵ S/m. The first resonance of the section tells the speed of the wave, and its
quality factor the attenuation once more.

| Cells across the hole × the rod | 36 × 16 | 72 × 32 |
|---|---|---|
| Attenuation at 4 / 6 / 8 GHz, against the closed form (0.0303 Np/m) | −3.3 / −2.9 / −2.3 % | −0.7 / −0.3 / +0.3 % |
| The same without the share of the steps | −18.9 / −18.6 / −18.1 % | −17.2 / −16.9 / −16.4 % |
| Resonance of the section (half a wavelength at the speed of light: 5.9958 GHz) | 5.9926 GHz, −0.05 % | 5.9924 GHz, −0.06 % |
| Quality factor of the section (smooth line: 85.98) | 89.20, +3.74 % | 86.81, +0.97 % |

What is left belongs to the line as the grid draws it and not to its loss. With the steps closed
the electric and the magnetic field see the same conductors: the wave has the speed of light, and
the resonance is that of half a wavelength but for the cells along the line. The static fields of
the cross section on the grid of the run say the same (`conductors.line_static`), and with the
surface loss of the scene they give the attenuation:

| From the static fields on the grid of the run | 36 × 16 | 72 × 32 |
|---|---|---|
| Inductance / capacitance, against the smooth line | −0.3 % / +0.3 % | −0.4 % / +0.4 % |
| Impedance (smooth line: 50.01 Ω) | 49.88 Ω, −0.3 % | 49.79 Ω, −0.4 % |
| Speed of the wave | 1.0000 c | 1.0000 c |
| Loss of the rod / of the hole, against smooth ones | −6.9 % / +2.9 % | −2.7 % / +1.1 % |
| Attenuation, against the closed form | −3.7 % | −1.1 % |
| Resonance of the section: the solver against this | +0.002 % | −0.002 % |
| Quality factor of the section: the solver against this | +0.00 % | −0.08 % |

The solver gives what the static fields say within 0.002 % in the resonance and 0.08 % in the
quality factor. Its attenuation in the first table is theirs at low frequency and rises over the
band as the wave slows down on its 20 cells per wavelength along the line. The error in the loss
is that of the rod: a circle of 16 or 32 cells is a few steps, and each of them takes the share of
a long straight wall only roughly. It falls as the cells do.

With the steps open, as they were drawn at first, the magnetic field reached a little into them.
The line then had 7.8 % and 4.2 % more inductance and hardly more capacitance, so an impedance
3.7 % and 1.8 % too high and a wave 3.8 % and 2.2 % too slow, and the attenuation came out 5.0 %
and 2.4 % low at 6 GHz.

**A strip.** The 50 Ω line of the first table with its strip and its ground plane of copper, at
5.5 GHz (19.3 mΩ). The attenuation along the line, less that of the same line of perfect
conductors on the same mesh, is taken three times: with both conductors of copper, with the
strip alone, and with the ground plane alone. The two parts add up to the whole within 4 × 10⁻⁵.
Two references come from the static field of the cross section, whose surface charge is
distributed as the current of the line (`conductors.static_loss`): the strip on the grid lines
of the run, counted by the rule of the solver, and a strip 35 µm thick on a grid that resolves
its corners, which is the line as it is built. The cells of that grid grow by 1.15 from one to
the next away from the corners: with 1.05 the reference changes by less than 0.1 %, and on such
a grid the impedance of a stripline without thickness is 0.09 % under the closed form of Cohn,
whose mapping is exact.

The copper is given in two ways. As `{"conductivity": 5.8e7}` the strip is a sheet without
thickness, which loses on its two faces what the grid resolves of them. As
`{"conductivity": 5.8e7, "thickness": 0.035}` it stands for 35 µm of foil, and the solver adds
what the rims of such a foil lose (`openem/scene/rim.py`).

| Cells (strip × substrate) | 6 × 3 | 12 × 6 | 24 × 6 | 24 × 12 | 12 × 6 at 1.5 GHz |
|---|---|---|---|---|---|
| **Sheet without thickness** | | | | | |
| Attenuation with both conductors of copper | 0.0705 Np/m | 0.0747 Np/m | 0.0773 Np/m | 0.0789 Np/m | 0.0384 Np/m |
| Strip, against the line with a strip 35 µm thick | −42.7 % | −36.4 % | −33.3 % | −30.3 % | −37.0 % |
| Both conductors, against the same | −28.9 % | −24.5 % | −22.4 % | −20.1 % | −25.9 % |
| Strip, against the same rule on the static field | +1.6 % | +1.4 % | +1.3 % | +1.3 % | +0.5 % |
| **Foil of 35 µm** | | | | | |
| Attenuation with both conductors of copper | 0.1031 Np/m | 0.1027 Np/m | 0.1024 Np/m | 0.1028 Np/m | 0.0531 Np/m |
| Strip, against the line with a strip 35 µm thick | +3.0 % | +3.0 % | +1.8 % | +3.3 % | +2.5 % |
| Both conductors, against the same | +4.0 % | +3.8 % | +2.8 % | +4.0 % | +2.5 % |
| Strip, against the same rule on the static field | +0.9 % | +0.9 % | +0.8 % | +0.8 % | +0.4 % |
| **Either way** | | | | | |
| Ground plane, against the line with a strip 35 µm thick | +6.4 % | +5.9 % | +5.4 % | +5.9 % | +2.5 % |
| Ground plane, against the same rule on the static field | +4.7 % | +4.7 % | +4.7 % | +4.7 % | +1.4 % |

- **The solver does what its model says.** At 1.5 GHz the loss of the strip is within 0.5 % and
  that of the ground plane within 1.4 % of the same rule applied to the static field, with the
  foil and without it. At 5.5 GHz the fields have drawn together under the strip, and both
  conductors lose a little more than the static field says.
- **The loss of the ground plane is right**, within 6.4 % of that of the line as it is built.
- **A sheet without thickness loses 30 to 43 % too little in the strip.** On such a sheet the
  current grows towards the rim as one over the root of the distance, and the integral of its
  square has no bound. The thickness of the foil ends that growth; the grid ends it earlier, at
  the size of a cell. So the loss of the strip rises slowly with the number of cells, from
  0.0408 Np/m with 6 cells to 0.0495 Np/m with 24, and stays below that of the foil. The
  conductors of the whole line lose 20 to 29 % too little at 50 Ω.
- **With the thickness of the foil the strip is within 3.3 % and the whole line within 4.0 %.**
  A foil with a square end loses what the two faces of a sheet lose when the integral is cut off
  at the thickness over 290.8 from the rim (Lewin 1984; Holloway and Kuester 1994). The grid cuts
  it off at about 0.07 of a cell, so what it misses is known: 38 % of the loss of the strip for
  35 µm of foil on cells of 0.2 mm. The solver puts that loss at the rim, as more loss of the H
  component beyond the rim and as a resistance of the conducting edge on the rim, shared so that
  the two leading terms of the field at the rim both come out right. The numbers it needs are
  those of the edge of a half plane on the cells around the rim, solved in the static limit
  once for each arrangement of cells that occurs. The loss then hardly depends on the mesh:
  0.1024 to 0.1031 Np/m from 6 to 24 cells across the strip.

Other lines and other foils, each against the line with a strip as thick as the foil:

| Line | Cells (strip × substrate) | Foil | Strip without the thickness | Strip with it | Both conductors without | Both with it |
|---|---|---|---|---|---|---|
| 94 Ω, strip as wide as the substrate is thick | 12 × 12 | 35 µm | −37.7 % | +5.5 % | −31.1 % | +5.5 % |
| 25 Ω, strip eight times as wide | 24 × 6 | 35 µm | −21.6 % | +3.2 % | −10.8 % | +4.4 % |
| 50 Ω | 12 × 6 | 17.5 µm | | +1.8 % | | +2.7 % |
| 50 Ω | 12 × 6 | 35 µm | −36.4 % | +3.0 % | −24.5 % | +3.8 % |
| 50 Ω | 12 × 6 | 70 µm | | +5.0 % | | +5.6 % |

What is left has three parts of a few per cent. The model takes the foil as thin against the
strip. A foil that is not carries its current over more surface and loses less, by 1.5 to 2 times
the thickness over the width: 2.7 % of the loss of the strip for 35 µm on 2.4 mm, 4.6 % for
70 µm, and 7 % for 35 µm on the strip of 0.79 mm. On the grid the strip acts a little wider or
narrower than it is drawn, which moves its loss by a per cent or so on these meshes and is why
the mesh of 24 × 6 cells comes out lowest. And the references are static: at 5.5 GHz the strip
loses 0.9 % and the ground plane 4.7 % more than the same rule gives on the static field.

**Two strips side by side.** Two lines 2 mm wide on the same board, 0.4 mm apart, of 35 µm of
copper foil (`pair_foil_*`). The rims on the gap face each other, and in the odd mode the current
of a strip crowds onto them: the strips take about 0.126 Np/m from the odd mode and 0.066 Np/m
from the even mode, and as sheets without thickness they would lose about half of that in the
odd mode. The solver takes every rim as that of a sheet that stands alone. One port is driven,
the voltages and currents along the two lines are split into the two modes, and the attenuation
of each mode, less that of the same lines of perfect conductors on the same mesh, stands against
the static field of the cross section in that mode (`conductors.pair_on_lines`,
`conductors.pair_with_thickness`): the two sheets on the grid lines of the run, counted by the
rule of the solver, and two strips 35 µm thick, which is the pair as it is built. Each reference
is its resistance per length over twice the impedance that the run has in that mode.

| Cells (strip × substrate) | 6 × 3 | 12 × 6 | 12 × 6 | 12 × 6 | 24 × 12 | 24 × 12 |
|---|---|---|---|---|---|---|
| Cells across the gap | 2 | 2 | 3 | 4 | 2 | 6 |
| **Even mode** | | | | | | |
| Attenuation with all conductors of copper | 0.1008 Np/m | 0.1008 Np/m | 0.1005 Np/m | 0.1004 Np/m | 0.1009 Np/m | 0.1005 Np/m |
| Strips, against two strips 35 µm thick | +2.8 % | +3.3 % | +3.0 % | +2.8 % | +3.6 % | +3.2 % |
| All conductors, against the same | +3.7 % | +4.0 % | +3.8 % | +3.7 % | +4.3 % | +4.0 % |
| Strips, against the same rule on the static field | +0.9 % | +0.9 % | +0.9 % | +0.9 % | +0.9 % | +0.9 % |
| **Odd mode** | | | | | | |
| Attenuation with all conductors of copper | 0.1447 Np/m | 0.1421 Np/m | 0.1419 Np/m | 0.1419 Np/m | 0.1408 Np/m | 0.1409 Np/m |
| Strips, against two strips 35 µm thick | +1.4 % | +0.4 % | +0.0 % | −0.0 % | −0.1 % | −0.5 % |
| All conductors, against the same | +2.3 % | +1.5 % | +1.0 % | +0.8 % | +1.1 % | +0.5 % |
| Strips, against the same rule on the static field | +0.2 % | +0.2 % | +0.2 % | +0.2 % | +0.2 % | +0.2 % |

Other gaps, and the gap of 0.4 mm with a single cell across it:

| Gap | 0.2 mm | 0.2 mm | 0.8 mm | 1.6 mm | 0.4 mm |
|---|---|---|---|---|---|
| Cells (strip × substrate), cells across the gap | 12 × 6, two | 24 × 12, four | 12 × 6, five | 12 × 6, seven | 6 × 3, one |
| Even mode: strips / all conductors, against two strips 35 µm thick | +2.9 % / +3.8 % | +3.0 % / +3.8 % | +3.0 % / +3.8 % | +2.7 % / +3.6 % | −5.5 % / −1.7 % |
| Odd mode: strips / all conductors, against the same | −2.5 % / −1.5 % | −4.5 % / −3.5 % | +1.7 % / +2.5 % | +2.6 % / +3.1 % | −43.0 % / −40.4 % |
| Odd mode: strips, against the same rule on the static field | +0.1 % | +0.1 % | +0.4 % | +0.5 % | +0.4 % |
| Odd mode: impedance without the board, the sheets against the strips 35 µm thick | +5.3 % | +5.6 % | +2.2 % | +1.5 % | −12.2 % |

- **The solver does what its model says where two rims face each other.** With one to seven
  cells across the gap the strips lose what the same rule gives on the static field within 1.1 %
  in the even mode and 0.5 % in the odd mode. The ground plane loses 2.7 to 4.7 % more than the
  rule, as it does under the single line at 5.5 GHz, and the parts add up to the whole within
  4 × 10⁻⁵.
- **Across two to seven cells the pair is as good as the single line.** At 0.4 mm the strips are
  between 0.5 % low and 1.4 % high in the odd mode and 2.8 to 3.6 % high in the even mode, which
  is the single line again; all conductors are 0.5 to 2.3 % and 3.7 to 4.3 % high. How many cells
  lie across the gap hardly matters: with 12 cells across the strip, the odd mode loses 0.1421,
  0.1419 and 0.1419 Np/m with two, three and four of them.
- **A foil that is not thin against the gap loses more than the model says.** The foil has walls
  that face each other across the gap, and a sheet has none. At 0.2 mm, less than six times the
  foil, the strips lose 2.5 to 4.5 % too little in the odd mode. The same walls lower the
  impedance of the odd mode: without the board the sheets on these meshes have 2.6 to 4.5 % more
  of it than the strips 35 µm thick at 0.4 mm and 5.3 to 5.6 % more at 0.2 mm, against less than
  1 % more in the even mode.
- **One cell across the gap is too few.** The H in such a gap lies beyond both rims at once, and
  the two keep the loss of their faces alone: the odd mode loses 40 % too little. The mesh gives a
  gap between two sheets two cells or more by itself. This one came from switching that off
  (`"gap_cells": 0`) with six cells across the strip, and the builder says that cells that large
  cannot hold two edges that close.

**A coplanar line of foil.** The coplanar line of the Results with strip, sheets and ground plane
of 35 µm of copper (`coplanar_foil_*`); the two walls stay perfect conductors. Each rim of the
strip faces the rim of a sheet across a gap, and the current returns in the two sheets and in the
ground plane, 60 % and 40 % of it at 0.2 mm by the static solution. At 5.5 GHz the attenuation,
less that of the same line of perfect conductors on the same mesh, stands against the static
field of the cross section as before (`conductors.coplanar_on_lines`,
`conductors.coplanar_with_thickness`), with all conductors of copper and with the strip, the
sheets and the ground plane of copper alone. Of the loss of the line as it is built, the strip
takes 63 %, the sheets 33 % and the ground plane 5 % at 0.2 mm.

| Strip and gap | 1.6 and 0.2 mm | 1.6 and 0.2 mm | 1.6 and 0.2 mm | 2.0 and 0.4 mm | 1.0 and 0.1 mm |
|---|---|---|---|---|---|
| Cells (strip × substrate) | 8 × 4 | 12 × 6 | 24 × 12 | 12 × 6 | 16 × 8 |
| Cells across a gap | 2 | 2 | 3 | 3 | 2 |
| Attenuation with all conductors of copper | 0.2196 Np/m | 0.2177 Np/m | 0.2111 Np/m | 0.1420 Np/m | 0.3811 Np/m |
| Strip / sheets / ground plane alone, Np/m | 0.1367 / 0.0706 / 0.0123 | 0.1365 / 0.0690 / 0.0123 | 0.1352 / 0.0636 / 0.0123 | 0.0976 / 0.0267 / 0.0178 | 0.2224 / 0.1526 / 0.0062 |
| **Against the same rule on the static field** | | | | | |
| All conductors | +0.2 % | +0.3 % | +0.3 % | +0.6 % | +0.2 % |
| Strip / sheets / ground plane | +0.3 % / −0.3 % / +3.4 % | +0.3 % / −0.3 % / +3.4 % | +0.3 % / −0.4 % / +3.4 % | +0.4 % / −0.9 % / +3.7 % | +0.3 % / +0.1 % / +2.9 % |
| **Against a strip and sheets 35 µm thick** | | | | | |
| All conductors | −0.0 % | −0.5 % | −3.2 % | +0.8 % | −3.7 % |
| Strip / sheets / ground plane | −0.4 % / −1.6 % / +16.1 % | −0.2 % / −3.5 % / +16.5 % | −0.9 % / −10.7 % / +16.8 % | +1.4 % / −6.6 % / +10.3 % | −2.7 % / −5.9 % / +30.5 % |
| The rule on the static field against the same: strip / sheets / ground plane | −0.7 % / −1.3 % / +12.3 % | −0.5 % / −3.1 % / +12.7 % | −1.1 % / −10.3 % / +12.9 % | +1.0 % / −5.8 % / +6.3 % | −3.0 % / −6.0 % / +26.8 % |
| Impedance without the board, the sheets against the foil | +5.5 % | +6.0 % | +6.5 % | +3.1 % | +12.7 % |

- **The solver does what its model says.** On all five meshes the conductors together lose what
  the same rule gives on the static field within 0.6 %, the strip within 0.5 % and the sheets
  within 0.9 %. The ground plane loses 2.9 to 3.7 % more than the rule, as it does under the
  microstrip line at 5.5 GHz, and the three parts add up to the whole within 4 × 10⁻⁵.
- **The strip is as good as that of the microstrip line**: within 1.5 % of the strip 35 µm thick
  with gaps of 0.2 and 0.4 mm, and 2.7 % low with a gap of 0.1 mm, less than three times the foil.
- **The sheets lose too little and the ground plane too much, because a sheet has no walls.** The
  walls of the foil face each other across each gap and carry part of the field between the strip
  and the sheets. More of the current then returns in the sheets and less in the ground plane
  than between sheets without thickness: by the static solutions the ground plane of the foil
  loses 11 to 12 % less than that of the sheets on these meshes at 0.2 mm, 6 % less at 0.4 mm and
  21 % less at 0.1 mm. No rule for the rims makes up for that, and the finer the mesh, the more it
  shows: the sheets are 1.6, 3.5 and 10.7 % low with 8, 12 and 24 cells across the strip, as the
  rule on the static field is (1.3, 3.1 and 10.3 %); coarse cells at the rims hide part of it.
- **In the sum the two errors nearly cancel on the coarser meshes.** All conductors are within
  0.9 % with 8 or 12 cells across the strip at 0.2 and 0.4 mm, 3.2 % low with 24 cells, and 3.7 %
  low with the gap of 0.1 mm.
- **The foil has less impedance than the sheets.** Without the board the sheets on these meshes
  have 5.5 to 6.5 % more of it than the strip and sheets 35 µm thick at 0.2 mm, 3.1 % more at
  0.4 mm and 12.7 % more at 0.1 mm. That is no matter of the loss: a sheet has no thickness in
  the field either, and a coplanar line whose gaps are a few times its foil is simulated with too
  high an impedance.

Slots, and coplanar lines without a ground plane, were not run.

**A stripline of foil.** The stripline of the Results with strip and planes of 35 µm of copper,
of 17.5 µm, and once with 40 cells per wavelength along the line in place of 20
(`stripline_foil_*`); the two walls stay perfect conductors. The strip has the
same field on its two faces, where that of a microstrip line has most of it underneath, and takes
81 % of the loss of the line as it is built. At 5.5 GHz the attenuation, less that of the same
line of perfect conductors on the same mesh, stands against the static field of the cross section
as before (`conductors.stripline_on_lines`, `conductors.stripline_with_thickness`), with all
conductors of copper and with the strip and the planes of copper alone.

| Foil | 35 µm | 35 µm | 35 µm | 35 µm | 17.5 µm | 35 µm |
|---|---|---|---|---|---|---|
| Cells (strip × each of the two layers) | 6 × 6 | 12 × 12 | 24 × 24 | 12 × 6 | 12 × 12 | 12 × 12 |
| Cells per wavelength along the line | 20 | 20 | 20 | 20 | 20 | 40 |
| Attenuation with all conductors of copper | 0.1574 Np/m | 0.1565 Np/m | 0.1565 Np/m | 0.1560 Np/m | 0.1653 Np/m | 0.1561 Np/m |
| Strip / planes alone, Np/m | 0.1280 / 0.0295 | 0.1273 / 0.0293 | 0.1273 / 0.0292 | 0.1265 / 0.0295 | 0.1360 / 0.0293 | 0.1269 / 0.0292 |
| **Against the same rule on the static field** | | | | | | |
| All conductors / strip / planes | +0.36 % / +0.36 % / +0.36 % | +0.36 % / +0.36 % / +0.36 % | +0.36 % / +0.36 % / +0.36 % | +0.36 % / +0.36 % / +0.36 % | +0.36 % / +0.36 % / +0.36 % | +0.09 % / +0.09 % / +0.09 % |
| **Against a strip with the thickness of the foil** | | | | | | |
| All conductors | +6.0 % | +5.1 % | +5.0 % | +3.5 % | +3.1 % | +4.8 % |
| Strip / planes | +6.9 % / +2.6 % | +5.9 % / +1.5 % | +5.9 % / +1.4 % | +4.0 % / +1.0 % | +3.6 % / +1.1 % | +5.7 % / +1.3 % |
| The rule on the static field against the same: strip | +6.5 % | +5.6 % | +5.5 % | +3.7 % | +3.2 % | +5.6 % |
| Impedance of the run, and of the line with the thick strip | 50.09 and 47.65 Ω | 49.93 and 47.65 Ω | 49.89 and 47.65 Ω | 49.33 and 47.65 Ω | 49.93 and 48.66 Ω | 49.93 and 47.65 Ω |
| Attenuation against that of the line with the thick strip, each with its own impedance | +0.9 % | +0.3 % | +0.3 % | −0.1 % | +0.5 % | +0.0 % |

- **The solver does what its model says, to the dispersion of its grid.** On the five meshes
  with 20 cells per wavelength along the line the strip, the planes and the two together lose
  0.36 % more than the same rule gives on the static field, and in all six runs the two
  parts add up to the whole within 1.5 × 10⁻⁵. Those 0.36 % are the grid's: with 20 cells per
  wavelength along the line the effective permittivity at 5.5 GHz is 0.24 % over its value at
  low frequencies, so the wave carries its energy 0.36 % more slowly and loses that much more on
  a metre. With 40 cells per wavelength a quarter of it is left, 0.09 %.
- **The rule for the rims loses more than a strip with thickness**: 5.5 to 5.6 % more than one
  of 35 µm and 3.2 % more than one of 17.5 µm with 12 or more cells across the strip and as many
  across each layer, 3.7 % more with half as many across the layers, and 6.5 % more with 6 cells
  across the strip. The planes lose 1.0 to 1.6 % more from 12 cells on, and 2.6 % more with 6.
- **A line of foil has less impedance than a line of sheets, and nearly as much less as the rule
  loses more.** The strip 35 µm thick makes a line of 47.65 Ω where the sheet makes one of
  49.92 Ω, and that of 17.5 µm one of 48.66 Ω: its thickness adds capacitance, and a sheet has no
  thickness in the field. The attenuation is the resistance of a metre over twice the impedance,
  so the two differences nearly cancel: in nepers per metre the run is within 0.9 % of the line
  with the thick strip in all six runs, and within 0.5 % from 12 cells across the strip on.
  The impedance of the simulated line stays 4.8 % too high for a foil of 35 µm and 2.6 % too
  high for one of 17.5 µm.

**A foil drawn with its thickness** is no way round the thickness of the material. The strip
of the same line as a box 35 µm thick that stands on the board, of the copper that carries the
thickness, with one or two cells across it (`strip_block_*`):

| Cells (strip × substrate), cells across the foil | 6 × 3, one | 12 × 6, one | 24 × 6, one | 12 × 6, two |
|---|---|---|---|---|
| Strip, against the line with a strip 35 µm thick | −44.8 % | −38.7 % | −33.6 % | −37.7 % |
| Both conductors, against the same | −31.8 % | −27.0 % | −23.1 % | −26.3 % |
| Strip, against the rule of the faces of the box on the static field | +1.8 % | +1.5 % | +1.4 % | +1.5 % |
| Impedance, against the line with the sheet | −8.2 % | −4.6 % | −2.1 % | −4.6 % |
| Time step, against the line with the sheet | 6.0 times shorter | 3.1 times | 2.4 times | 6.2 times |

The solver again does what its model says, and the model is no better than the sheet without
thickness: the cells across the strip resolve the current at the edges of a box as little as at
the rim of a sheet, and the thickness of the material adds nothing, because the rims that take
it are those of sheets. The impedance falls for two reasons. A strip 35 µm thick does have less
of it: about 1.7 % less in air, by the static solution of the cross section against the closed
form for a strip without thickness. The rest, which shrinks with the cells, is that the mesh
places the free edges of a sheet inside the sheet (Results, above) and leaves those of a box on
the grid lines, where a conductor acts wider than it is drawn. And the cells across the foil,
35 µm beside 0.1 to 0.4 mm, set the time step of the whole run. So a foil is written as a
sheet whose material has a `thickness`. The builder says so when it meets a box of metal
thinner than a twentieth of its next size with no more than two cells across it.

How much the thickness matters depends on the board. On FR4 with a loss tangent of 0.02 the
dielectric takes 26 times what the conductors take at 5.5 GHz (1.97 against 0.077 Np/m), and a
quarter of the conductor loss is one per cent of the whole. On the board of these cases with its
real loss tangent of 0.0009 the conductors take most of the loss: without the thickness the
attenuation of the line comes out about 15 % too low, with it 2 % too high.

The closed form of Hammerstad and Jensen gives 0.119 Np/m for this line. It has no thickness in
it, and lies 20 % above the loss integral for 35 µm of foil (0.0989 Np/m) and 14 % above that
for 17.5 µm (0.1040 Np/m).

**A film.** A foil far thinner than a skin depth has the resistance of its whole thickness, 1 /
(σ t), and that can be tens of ohm per square or more. Such a face is stiff for the time step.
What counts is the loss of a face in half a time step, a = σ* Δt / (2 μ0), with σ* the magnetic
conductivity that stands for the face: at most 0.0011 in the cases above (copper: 0.00004), 0.04
for the plates of 60 Ω per square below, above one on a strip of a thousand ohm per square. A
metal takes its loss off H before the curl is added. The curl is then left without its part of
the loss, which is the same as a permeability lower by 1 / (1 + a) beside the face: the loss
comes out too small by about a, and where a time step has no room left for the faster wave, the
update runs away, as it did on that strip. When a face of a simulation is above a = 0.02, its
faces are therefore stepped after the curl, with the loss centred in the step, and an edge on a
rim that hardly conducts charges the permittivity beside it (`FACE_STIFF` and `RIM_STIFF` in
`openem/model.py`). Two plates of 60 Ω per square, 3 mm apart, then let 1.6 % of the power arrive
40 mm further on, within 0.3 % of the closed form for plates of any surface resistance. Plates of
20 Ω per square, below the threshold at a = 0.014, let 24.8 % arrive where the closed form says
24.4 %, an attenuation 1.1 % too small; stepped after the curl they are within 0.2 %
(`tests/test_surface_loss.py`). The faces of the cases above take the same steps as before.

What the model does not show is the field that passes through a film. A sheet of 50 Ω per
square lets through 21 % of the field of a wave that meets it head on, 4 % of its power; as a
perfect conductor with lossy faces its two sides stay apart. The builder says so for a foil
thinner than three skin depths with 4 Ω per square or more.

These cases were not solved again by openEMS. Its conducting sheet is another model: the impedance
of a foil of a given thickness, fitted over the band, in series with the whole current of the
sheet, as if both faces carried the same share. On the strip of a microstrip line, whose current
flows mostly on the face towards the ground plane, the two models differ by design.

## Losses over a band

A loss holds at the middle of the band by default: a loss tangent becomes one conductivity, and
a metal gets the surface resistance of that frequency (Results and the section above). With
`"loss": "wideband"` at the top of a description both follow the frequency from one end of the
band of the description to the other (`openem/wideband.py`):

- **A board keeps its loss tangent.** Its conductivity gives way to relaxation terms whose loss is
  flat over the band within 1 %: three terms for a decade, two for 4 to 6 GHz. Their rates are
  spread evenly over the logarithm of the frequency, as in the wideband model of FR-4 of Djordjević
  et al., which has a continuous spread of them; here a few terms with fitted weights stand for it.
  A material with such a loss cannot have a constant permittivity, so the permittivity falls slowly
  with the frequency and has the given value at the middle of the band: a board of 4.4 with a loss
  tangent of 0.02 over 1 to 10 GHz has 4.50 at 1 GHz and 4.36 at 10 GHz.
- **A metal gets its surface impedance**, √(j ω μ0 / σ) = Rs (1 + j): a resistance that grows as
  the root of the frequency, and a reactance of the same size, which the model of one frequency
  leaves out. Six relaxation terms hold both within 0.2 % over a decade. They sit on the H
  components beside the faces of the metal and on the edges along the rims of its foils.

Nine cases run a structure with both models. Each model is held against the closed form with
its own permittivity or surface impedance, which shows whether the solver does what the model
says, and against the board or the metal as it is specified, which shows what the model is
worth.

**Boards.** The line of 3.06 mm on FR4 (1.6 mm, 4.4, loss tangent 0.02) and the 50 Ω line on the
board of 0.794 mm (2.2, loss tangent 0.01) from 1 to 10 GHz, each less the same line on a board
without loss; 80 mm of a 50 Ω stripline in that FR4, a strip of 0.45 mm between two layers of
0.5 mm, whose wave is a plane wave in the board; and a strip of the FR4 between two conducting
plates, closed at its ends, whose nine modes lie 1.1 GHz apart (`boards.py`):

| | Loss | 1 GHz | 5.5 GHz | 10 GHz | Largest in the band |
|---|---|---|---|---|---|
| Line on FR4: attenuation, error against the closed form of the model | at the middle | −1.3 % | +3.1 % | +4.9 % | 4.9 % |
| | over the band | −1.0 % | +3.1 % | +4.8 % | 4.8 % |
| The same, over a board with a loss tangent of 0.02 at every frequency | at the middle | 5.44 | 1.03 | 0.58 | |
| | over the band | 0.98 | 1.03 | 1.05 | |
| Line on the board of 2.2: error against the closed form of the model | at the middle | −1.3 % | +0.0 % | +1.2 % | 1.3 % |
| | over the band | −1.2 % | +0.0 % | +1.2 % | 1.2 % |
| The same, over a board with a loss tangent of 0.01 at every frequency | at the middle | 5.44 | 1.00 | 0.56 | |
| | over the band | 0.98 | 1.00 | 1.01 | |
| Stripline in FR4: error against the closed form of the model | at the middle | −0.4 % | +0.2 % | +0.6 % | 0.6 % |
| | over the band | +0.0 % | +0.2 % | +0.6 % | 0.6 % |
| The same, over a board with a loss tangent of 0.02 at every frequency | at the middle | 5.49 | 1.00 | 0.55 | |
| | over the band | 0.99 | 1.00 | 1.01 | |
| Resonator: quality factor of the modes at 1.1 / 5.5 / 9.9 GHz | at the middle | 9.99 | 49.94 | 89.64 | 0.40 % from the closed form |
| | over the band | 50.71 | 49.72 | 49.20 | 0.24 % from the closed form |

- **With the conductivity a line loses 5.4 times what the board loses at 1 GHz, and 0.58 of it at
  10 GHz.** Held over the band it is within 5 % from one end to the other, which is how far the
  line is from its closed form with either model.
- **The stripline shows the solver without the closed form of the microstrip line.** The
  attenuation of a plane wave in the board is known, where that of a microstrip line rests on a
  static estimate of the share of the field in the board. Both models are within 0.6 % of it
  from 1 to 10 GHz. Held over the band, the error grows with the frequency from nothing at 1 GHz
  to 0.57 %, as the dispersion of the grid along the line does (20 cells per wavelength). With the
  loss of the middle it ends at 0.59 % as well, and is 0.38 % low at 1 GHz, where that model loses
  5.5 times as much. With the loss held over the band the line loses 0.096 dB per inch at 1 GHz
  and 0.98 dB per inch at 10 GHz, 0.99 and 1.01 of what a loss tangent of 0.02 gives.
- **The resonator shows the material alone**: its quality factor is one over the loss tangent,
  50. With the conductivity it runs from 10 to 90. Held over the band it is 49.2 to 50.7; the
  closed form with the relaxation terms gives 49.3 to 50.7, which is the 1 % ripple of the terms
  and the fall of the permittivity. The resonances follow the permittivity: the lowest lies 0.95
  % lower and the highest 0.40 % higher than with the conductivity, each within 0.002 % of what
  the two models say.
- The board of 2.2 loses less than 0.1 dB on the 60 mm of its line at 1.5 GHz. Such a small loss is the
  difference of two runs, so both take their whole time: what still rings when a run ends moves its
  attenuation, and drops out only when both end at the same step. Ended at 10⁻⁶ of the peak energy the
  line was 5.9 % off there, and now 1.2 % is the most from 1 to 10 GHz.

**Conductors.** A strip of air 1.6 mm high between two plates of 10⁵ S/m, closed at its ends,
with nine modes 1.1 GHz apart (`conductors.plates`); the waveguides and the coaxial line of the
section above; and the 50 Ω line of 35 µm copper foil with 12 × 6 cells:

| | Loss | Low end | Middle | High end | Largest in the band |
|---|---|---|---|---|---|
| Two plates: quality factor of the modes at 1.1 / 5.5 / 9.9 GHz | at the middle | 14.91 | 74.50 | 133.74 | 0.35 % from the closed form |
| | over the band | 33.83 | 74.95 | 100.42 | 0.21 % from the closed form |
| Waveguide of copper, 8 / 10 / 12 GHz: attenuation, error against the closed form of the model | at the middle | +0.04 % | +0.41 % | +0.77 % | 0.77 % |
| | over the band | +0.02 % | +0.49 % | +0.77 % | 0.77 % |
| The same, over the waveguide of copper as it is | at the middle | 1.118 | 1.004 | 0.920 | |
| | over the band | 1.000 | 1.005 | 1.008 | |
| Waveguide of 10⁵ S/m: error against the closed form of the model | over the band | −0.56 % | +0.24 % | +0.64 % | 0.64 % |
| Coaxial line of copper, 4 / 6 / 8 GHz: the same | at the middle | −5.47 % | −5.02 % | −4.38 % | 5.47 % |
| | over the band | −5.38 % | −5.11 % | −4.28 % | 5.42 % |
| Line of copper foil, 1 / 5.5 / 10 GHz: both conductors, error against the rule on the static field | at the middle | +0.5 % | +1.9 % | +4.2 % | 4.2 % |
| | over the band | +0.0 % | +1.8 % | +3.9 % | 3.9 % |
| The same, over the line of copper as it is | at the middle | 2.356 | 1.019 | 0.773 | |
| | over the band | 1.000 | 1.018 | 1.039 | |

- **The quality factor of a real metal goes as the root of the frequency; with one resistance it
  goes as the frequency.** Between the two plates that is 0.44 of the right value at 1.1 GHz and
  1.33 at 9.9 GHz. Over the band the nine modes are within 0.21 % of the closed form. The
  reactance of the plates, which only this model has, lowers the resonances by 1.5 to 0.5 %, each
  within 0.02 % of the closed form.
- **The waveguide is within 0.8 % from 8 to 12 GHz**, where one resistance is 12 % too high at
  the low end and 9 % too low at the high end.
- **The coaxial line keeps the 3 % of its round walls**, which the grid draws in steps (above):
  the surface impedance changes nothing about them.
- **The line of foil follows the root of the frequency on its faces and on its rims.** The rule
  on the static field, with the resistance of each frequency, is off by nearly the same amount
  for both models, most at 10 GHz, where the current has drawn together under the strip and the
  static field is no longer the field of the line. Frequency by frequency the line over the band
  loses what the line of one frequency loses times √(f / 5.5 GHz), within 0.7 % for the strip,
  the ground plane and both.

What the option does not do:

- **A board held over the band does not conduct at zero frequency.** The relaxation terms have no
  loss there; a conductivity given beside a loss tangent is not part of the description format.
- **A foil thinner than about three skin depths at the low end of the band** loses more there
  than the root of the frequency says, because the field reaches through it. The builder warns
  (for copper: thinner than 6 µm at 1 GHz). A rough surface is not followed either.
- **Other media that depend on the frequency** in the same simulation are refused with the
  option; the option is one of the description format, whose materials have none.
- **The assistant of the chat interface does not choose the option by itself.** Its guide, and
  with it the evaluation, are those of the model of one frequency, which stays the default and
  gives the same results as before, bit for bit.
- **Cost.** A term is one more stored value and one more update in every time step, for each
  field component in the board (three terms over a decade) and for each H component on a face of
  the metal (six). On the grids of these cases, 0.13 to 0.34 million cells, a time step takes
  1.36 times as long for the line on FR4, 1.14 times for the line of foil and 1.04 times for the
  waveguide. The number of time steps does not change.

## An array with every element driven

The line-fed patch of the tables above, `n × n` times on one board with 28 mm from centre to
centre (0.71 wavelengths at 7.6 GHz), every element with a 50 Ω port of its own (`arrays.py`).
All the ports are driven in the same run (`openem.rf.solve_together`), each with a delay when
the beam is steered. One run then gives the beam and the active reflection coefficient of every
element, which is the reflection an element shows while the others radiate too. The gain is
taken from cuts of the far field every 0.05° and from the power the ports accept.

```bash
python -m validation.arrays run out                                # ten runs (needs a GPU)
python -m validation.arrays show validation/results/array/openem   # the tables, from the result files
```

At 7.6 GHz:

| Array | Gain | Uniform aperture | Single element × array factor | Half-power width, xz / yz | Highest side lobe, xz / yz | Active reflection, median / worst element |
|---|---|---|---|---|---|---|
| 1 × 1 | 7.35 dBi | 8.02 dBi |  | 97.94 / 76.27° |  | −22.49 dB |
| 2 × 2 | 13.88 dBi | 14.04 dBi | 13.34 dBi | 37.81 / 36.51° | −9.91 / −16.26 dB | −17.62 / −17.39 dB |
| 2 × 2, steered to 20° | 12.92 dBi | 14.04 dBi | 12.90 dBi | 38.82 / 36.50° | −4.97 / −16.23 dB | −20.53 / −17.38 dB |
| 4 × 4 | 19.98 dBi | 20.06 dBi | 19.36 dBi | 18.54 / 18.00° | −13.94 / −13.23 dB | −14.66 / −12.58 dB |
| 8 × 8 | 26.01 dBi | 26.08 dBi | 25.38 dBi | 9.07 / 8.94° | −12.95 / −13.07 dB | −14.37 / −11.57 dB |
| 16 × 16 | 32.05 dBi | 32.10 dBi | 31.40 dBi | 4.49 / 4.46° | −13.20 / −13.21 dB | −14.70 / −11.34 dB |
| 16 × 16, steered to 30° | 28.97 dBi | 32.10 dBi | 30.21 dBi | 5.11 / 4.46° | −3.78 / −13.10 dB | −16.26 / −10.65 dB |

Four things stand behind these numbers.

**The sum of single runs.** For 2 × 2 the elements were also driven one at a time. By linearity
the sum of those four runs, each weighted with the source of its port, has to give the same
answer as the run that drives them together. It does within 0.0006 for the active reflection
(0.0012 steered) and within 0.01 % of the peak field for the cuts of the far field (0.08 %
steered).

**The size of the aperture.** Unsteered, the gain of the arrays stays 0.04 to 0.16 dB under the
directivity `4πA/λ²` of a uniformly lit aperture of the same size, `n` × 28 mm on a side. It is
0.5 to 0.7 dB above the pattern of the single element times the array factor, which knows
nothing of the neighbours and of the larger ground plane. Integrated over all directions (up to
8 × 8), the far field carries 0.994 to 0.996 of the power the ports accept.

**Steering.** Delays in proportion to the position of the elements steer the beam at all
frequencies at once. Asked for 30°, the 16 × 16 array peaks at 29.9°. With 0.71 wavelengths
between the elements a grating lobe then stands at −64.7°, 3.8 dB under the main beam; the
array factor alone puts it at −65.3°. The gain is 3.1 dB under that of the unsteered array,
and 1.2 dB under what the single element times the array factor expects. The 2 × 2 beam is 38°
wide, and the pattern of the element pulls a beam that wide towards broadside: asked for 20°, it
peaks at 14.65° (16.35° by the single element times the array factor).

**A second solver.** openEMS solved four of the arrays on the same grid, with all the ports
driven as well (`crosscheck.py` with `together=true`). OpenEM / openEMS at 7.6 GHz, both on the
angles of openEMS, every 0.25°:

| Array | Gain | Half-power width, xz | yz | Highest side lobe, xz | yz |
|---|---|---|---|---|---|
| 2 × 2 | 13.879 / 13.872 dBi | 37.81 / 37.74° | 36.51 / 36.52° | −9.91 / −9.98 dB | −16.26 / −16.23 dB |
| 4 × 4 | 19.975 / 19.967 dBi | 18.54 / 18.54° | 18.00 / 17.93° | −13.94 / −13.95 dB | −13.23 / −13.01 dB |
| 8 × 8 | 26.006 / 26.004 dBi | 9.07 / 9.06° | 8.94 / 8.91° | −12.95 / −12.95 dB | −13.08 / −13.02 dB |
| 16 × 16 | 32.054 / 32.056 dBi | 4.49 / 4.49° | 4.46 / 4.46° | −13.20 / −13.20 dB | −13.22 / −13.20 dB |

The two cuts, each relative to its peak, differ by at most 0.4 % of the peak, and by at most
0.6 dB where both are within 20 dB of it. The active reflection, as a level at 7.6 GHz and as
the largest difference of the complex value over the elements:

| Array | Median, OpenEM / openEMS | Worst element | Difference at 7.6 GHz | 7 to 8.2 GHz | 1 to 10 GHz | 10 to 20 GHz |
|---|---|---|---|---|---|---|
| 2 × 2 | −17.62 / −17.68 dB | −17.39 / −17.42 dB | 0.004 | 0.011 | 0.017 | 0.032 |
| 4 × 4 | −14.66 / −14.66 dB | −12.58 / −12.59 dB | 0.005 | 0.012 | 0.019 | 0.032 |
| 8 × 8 | −14.37 / −14.31 dB | −11.57 / −11.67 dB | 0.009 | 0.014 | 0.019 | 0.037 |
| 16 × 16 | −14.70 / −14.68 dB | −11.34 / −11.56 dB | 0.014 | 0.017 | 0.027 | 0.111 |

The largest differences of the 16 × 16 array stand at 10.5 to 10.9 GHz (up to 0.07) and at 13.9
to 15.6 GHz (up to 0.11). At 10.7 and 15.1 GHz the distance between the elements is one and √2
wavelengths: a grating lobe appears along the board, first along the rows and then along the
diagonal, and its waves meet the absorber above the board at a grazing angle, where absorbers
work least well. The answer then depends on where the absorber is. Three more runs of the
16 × 16 array in OpenEM show it, as the largest change of the active reflection and the change
of the gain:

| Change of the 16 × 16 model | Active reflection, 7 to 8.2 GHz | 1 to 20 GHz | Gain |
|---|---|---|---|
| run until the field energy is 1e-9 of its peak, not 1e-6 | 0.0001 | 0.0009 | +0.0004 dB |
| absorbers at the sides 20 mm from the board, not 6 mm | 0.0020 | 0.0092 | +0.0001 dB |
| absorber above the board 30 mm away, not 10 mm | 0.0126 | 0.1071 | +0.0043 dB |

The beam and the gain do not depend on these choices. In the band of the element the active
reflection depends on the air above the board by about as much as the two solvers differ (0.013
against 0.017). Above 10 GHz it moves by 0.11 when the absorber is moved away, again as much as
the two solvers differ: 10 mm of air above the board, a quarter of a wavelength at 7.6 GHz, do
not settle the active reflection at the frequencies where grating lobes appear.

**What a run takes**, on one NVIDIA H800:

| Array | Ports | Cells | Time steps | Port voltages recorded | Time loop | Grid and materials | Whole run |
|---|---|---|---|---|---|---|---|
| 1 × 1 | 1 | 299,970 | 5,600 | every step | 0.34 s | 0.54 s | 4.08 s |
| 2 × 2 | 4 | 748,800 | 6,800 | every step | 0.56 s | 0.92 s | 2.27 s |
| 2 × 2, steered to 20° | 4 | 748,800 | 6,000 | every step | 0.49 s | 0.36 s | 1.97 s |
| 4 × 4 | 16 | 2,251,800 | 7,600 | every step | 1.43 s | 3.55 s | 7.98 s |
| 8 × 8 | 64 | 7,679,160 | 9,200 | every step | 4.68 s | 11.52 s | 26.66 s |
| 16 × 16 | 256 | 28,219,320 | 12,000 | every 3 steps | 20.68 s | 54.73 s | 110.46 s |
| 16 × 16, steered to 30° | 256 | 28,219,320 | 13,200 | every 3 steps | 22.73 s | 20.38 s | 73.44 s |

The time loop is the stepping alone. The grid and the materials are built on one processor
core and take longer than the time loop (the two steered runs reuse the materials that the run
before them stored). The whole run is the call of `rf.solve_together`, from the meshed
simulation to the active reflection: it also starts the solver process, writes and reads the
port voltages and transforms them. Before it, meshing the description takes under 1 s up to
8 × 8 and 8 s for 16 × 16. After it, the cuts of the far field take another 10 s; the whole
pattern, which the runs up to 8 × 8 integrate as well, takes 17 to 100 s.

For the 47,719 steps a run may take at most, the voltages of 256 ports at every step would be
11.5 GiB on the card. They are recorded every third step instead (3.8 GiB): `rf.record_interval`
chooses the interval so that the records of all the ports fit together in the 4 GiB the solver
stores and still resolve the pulse.

**One GPU against 60 processor cores.** openEMS ran the two largest arrays on 60 cores of an
Intel Xeon 6982P-C with both of its processor engines (`cpu` is the newer one, `multithreaded`
the one it has had for years). Its times and speeds are its own, as its log prints them
(`results/array/openems/*/log.txt`):

| Array | Solver | Cells | Time steps | Simulated time | Time loop | Cell updates per second | Seconds per simulated nanosecond |
|---|---|---|---|---|---|---|---|
| 8 × 8 | OpenEM, one H800 | 7.68 million | 9,200 | 5.78 ns | 4.68 s | 15.1 billion | 0.81 |
| | openEMS `cpu`, 60 cores | 7.97 million | 31,368 | 20.75 ns | 136.5 s | 1.83 billion | 6.58 |
| | openEMS `multithreaded`, 60 cores | 7.97 million | 30,992 | 20.51 ns | 454.2 s | 0.54 billion | 22.15 |
| 16 × 16 | OpenEM, one H800 | 28.22 million | 12,000 | 7.54 ns | 20.68 s | 16.4 billion | 2.74 |
| | openEMS `cpu`, 60 cores | 29.22 million | 28,816 | 19.07 ns | 429.6 s | 1.96 billion | 22.53 |
| | openEMS `multithreaded`, 60 cores | 29.22 million | 28,735 | 19.01 ns | 1,770.3 s | 0.47 billion | 93.11 |

For the same simulated time the GPU is 8.1 and 8.2 times faster than the faster engine on 60
cores, and 27 and 34 times faster than the established one. The runs are not equally long. Both
programs are asked to stop when the energy of the field has fallen to 1e-6 of its peak. In both
it has fallen to 1e-4 after 3 to 4 ns; from there on it falls more slowly in openEMS, which
runs 2.5 to 3.6 times longer in simulated time. The agreement above is between runs of these
different lengths, and running OpenEM on to 1e-9 changes the active reflection by less than
0.001 (the table of the three changes).

**Where it ends.** A 32 × 32 array, 1,024 ports and 2,048 metal objects, does not build: the
Tidy3D data model that carries a simulation refuses more than 1,000 objects of one material.
Its port voltages would not fit either, because a pulse from 1 to 20 GHz lets the record be
thinned to every fourth step at most.

## Structures that repeat

Forty-two runs of cells with periodic sides (`periodic.py`): a plane wave that comes in at an
angle, a phase between one cell and the next, and the diffraction orders that carry the power
away. The structures are descriptions in the format of the chat interface and are run the way
that interface runs them, so the numbers below are the ones its page shows. A run has 3,672 to
113,390 cells and takes 0.3 to 17 seconds on one GPU, all of them together less than two minutes;
the numpy solver took up to 149 seconds for one and 17 minutes for all, on eight cores that other
programs used too.

```bash
python -m validation.periodic run out                           # forty-two runs
OPENEM_ENGINE=cpu python -m validation.periodic run out/cpu     # the same on the numpy solver
python -m validation.periodic show validation/results/periodic  # the tables, from the result files
```

Two things hold for all of them. The sides of a cell fix one phase between a cell and its
neighbour, and a plane wave has that phase at a different angle at every frequency: with the
angle θ0 at the middle of the band f0, sin θ falls as f0 / f, so a wave of 40° at 10 GHz comes
in at 44.32° at 9.2 GHz and at 36.53° at 10.8 GHz. Every reference below is taken at the angle
of its frequency. And a diffraction monitor splits the power that crosses a plane into the
orders (m, n), the plane waves that the cell can send out; order (0, 0) is the wave itself, or
the beam of an array. The power of an order is a share of the power of the wave, or of the power
available from the port.

**An empty cell.** Nine runs of a wave through a cell of air: along x, y and z, in both
directions, in both polarizations, tilted towards either axis across it, at 27° to 82°. Less
than 4 × 10⁻⁷ of the power comes back, and all of it goes on within 2 × 10⁻⁵ at every angle. The diffraction
monitor finds the one order, at the angle of the wave to the six decimals that the page keeps
and with the power that the flux monitor has: within 2 × 10⁻⁵ up to 64°, within 3.4 × 10⁻⁴ at
73° to 77° and within 2.1 × 10⁻³ at 78.5° to 82°.

**A slab.** A slab of permittivity 4, 10 mm thick, at 40° and at 60°; the same with a loss
tangent of 0.05; and with a loss tangent of 0.1 and a conducting wall behind it. The reference
is the formula of a layer between two half spaces (Born and Wolf) at the angle of each
frequency. The table has the largest distance over the band of the reflected and of the passed
share of the power from the formula; behind the wall nothing passes.

| Cell | Polarization | 20 cells per wavelength, reflected / passed | 40 cells per wavelength, reflected / passed |
|---|---|---|---|
| slab, 40° | s | 0.0040 / 0.0040 | 0.0010 / 0.0011 |
| slab, 40° | p | 0.0009 / 0.0009 | 0.0002 / 0.0002 |
| slab, 60° | s | 0.0048 / 0.0048 | 0.0012 / 0.0012 |
| slab, 60° | p | 0.0008 / 0.0008 | 0.0002 / 0.0002 |
| lossy slab, 40° | s | 0.0031 / 0.0030 | 0.0008 / 0.0008 |
| lossy slab, 40° | p | 0.0007 / 0.0015 | 0.0002 / 0.0004 |
| lossy slab on a wall, 40° | s | 0.0158 | 0.0042 |
| lossy slab on a wall, 40° | p | 0.0110 | 0.0029 |

Every entry falls by a factor of 3.4 or more when the cells are halved, as the second order of
the scheme has it. Without loss the two shares add up to one within 6 × 10⁻⁵. The loss tangent
of these slabs holds over the band (`"loss": "wideband"`). A material can do that only with a
real part that falls with the frequency: here from 4.013 to 3.988 with a loss tangent of 0.05
and from 4.025 to 3.977 with 0.1. The formula is given the permittivity that the material has
at each frequency (`openem.wideband.permittivity`).

**Strips as wide as the gaps.** A grating of conducting strips without thickness, 15 mm wide
and 30 mm from one to the next, under a wave that is tilted across the strips, 30° at 10 GHz,
from 9 to 11 GHz. Two orders travel on each side, (0, 0) and (−1, 0); "s" is the wave with its
electric field along the strips. With metal and gaps exchanged this screen
is itself again, half a period further on, and Babinet's principle (Booker) then ties what it
does to the two polarizations: the share of the s wave that comes straight back is the share of
the p wave that goes straight on, and the other way round, and every other order has the same
power on both sides and for both polarizations. No number from elsewhere is needed. The s wave
sends 0.36 to 0.45 straight back and 0.21 to 0.24 straight on, and each order (−1, 0) has 0.17
to 0.20. Largest distances over the band:

| Cells per wavelength | Cells | Back of s against on of p, order (0, 0) | On of s against back of p, order (0, 0) | Order (−1, 0), s against p | Order (−1, 0), one side against the other | All orders against the whole | Orders against the flux monitors |
|---|---|---|---|---|---|---|---|
| 20 | 9,522 | 0.0037 | 0.0018 | 0.0011 | 0.00006 | 0.00019 | 0.000063 |
| 40 | 62,376 | 0.0023 | 0.0011 | 0.00065 | 0.00004 | 0.00006 | 0.000014 |

**A cell of a phased array.** A patch of 10 by 8 mm, 2 mm over a ground plane and fed by a
probe, in a cell of 16 mm, 8 to 12 GHz, with a phase between a cell and the next. Nothing in
the cell is lossy, so what the port does not get back has to leave in the orders, and each
order has to leave at the angle that the phase gives it: sin θ is `|φ / 360 + m| λ / L` for a
phase of φ degrees along one axis, and the two axes add up like the sides of a right triangle.

| Phase between the cells | Orders that travel | 1 − \|S11\|² over the band | Orders against it | Left by the end of the record |
|---|---|---|---|---|
| none | (0, 0) | 0.216 to 0.791 | 0.0018 | 6.3 × 10⁻⁷ |
| 60° along x | (0, 0) | 0.237 to 0.793 | 0.0018 | 1.9 × 10⁻⁵ |
| 120° along x | (0, 0) | 0.275 to 0.702 | 0.0015 | 1.0 × 10⁻⁴ |
| 60° along x, 90° along y | (0, 0) | 0.290 to 0.844 | 0.0019 | 7.6 × 10⁻⁵ |
| 150° along x, cells of 24 mm | (−1, 0), (0, 0) | 0.247 to 0.787 | 0.0015 | 1.0 × 10⁻⁴ |

The angles agree with the formula to the six decimals that the page keeps: the beam of the cell
with 60° goes from 22.98° at 8 GHz to 15.08° at 12 GHz, and order (−1, 0) of the wide cell from
65.62° to 37.39°. The last column is the estimate of what the S-parameters lose by the end of
the record. It is largest in the two cells that the builder warns of: an order starts to travel
at 12.49 GHz in the cell with 120° and at 7.29 GHz in the wide one, next to the band, and a
field at such a frequency dies away slowly (the end of this section).

**A cell against a row of cells.** A phase between the cells can be checked without any
formula. Six cells side by side with plain periodic sides are a ring of six ports, and the
reflection of the single cell with a phase φ between the cells is the sum of the couplings from
one driven port to the six, the one to the m-th cell turned by m φ, for every φ that is a
multiple of 60°. The element is a block of metal on a port. With a box of air over every cell
the mesher gives the row the grid of the single cell six times over and the same time step, and
both run for 80 ns, 41,962 steps, without an earlier end, so the two computations differ in
nothing but the boundary.

| Phase between the cells | \|S11\| from 10 to 12 GHz | The cell against the row |
|---|---|---|
| none | 1.000 | 1.6 × 10⁻⁸ |
| 60° | 0.952 to 0.961 | 8 × 10⁻⁹ |
| 120° | 0.654 to 0.770 | 4.2 × 10⁻⁸ |
| 180° | 0.604 to 0.696 | 1.2 × 10⁻⁸ |

That is the rounding of single precision. (Without a phase the port gets everything back: the
one order that travels leaves straight up, where the current of a cell that is the same on all
sides of its port does not radiate.)

**Antiphase and the walls it leaves.** A strip monopole, 2 mm wide and 5 mm high on a ground
plane, in a cell of 24 mm whose neighbours along x and along y are driven in antiphase, 13 to
15 GHz. Half way between two monopoles the field along the border of the cell vanishes, so the
cell is the one between four conducting walls: a model without any phase, which OpenEM runs on
the same grid, and which openEMS can be given as well. S11 goes from −5.22 dB to −1.85 dB.

| | |
|---|---|
| S11 with the phase against S11 between the walls | 4.1 × 10⁻⁹ |
| S11 between the walls, OpenEM against openEMS on the same 83,752 cells | within 0.0021, 0.0019 rms |
| the four orders together over 1 − \|S11\|² | 1.0007 to 1.0010 |
| one order against another | less than 10⁻⁶ |

The four orders, (0, 0), (−1, 0), (0, −1) and (−1, −1), are mirror images of each other and
each carries a quarter.

**A port with width.** The port of that monopole is a single column of cells. With a port as
wide as the strip, 2 mm and four columns, the orders carry only 0.9295 to 0.9602 of 1 − |S11|²
(the run `walls_wide`). The rest is what the sheet of a port takes beyond its voltage, as in
the section on the via: S11 comes from the voltage averaged over the columns of the port, and
at the middle of the band the two columns at the edges of this strip have 1.23 times the
voltage of the two between them. Worked out from the recorded voltages of the four columns in a
run of its own, the sheet takes 0.025 to 0.040 of the available power in this way, and with
that taken off the orders carry 0.9988 to 1.0007 of what is left. A single column has no such
share. Where the balance of power counts, as in a radiation efficiency, a port should not be
wider than the field across it is even.

**The two solvers.** All forty-two runs were repeated on the numpy solver
(`results/periodic/cpu`). The S-parameters and the flux are the same within 6 × 10⁻⁸. The
power of an order is kept to six decimals by the page, and differs by one step of that at most.

**The frequency at which an order starts to travel.** There the wave of the order runs along
the cell, parallel to the absorber, which takes up nothing of it. Next to such a frequency the
field of a cell dies away slowly, and at it the standard absorber can even feed the field: in
the cell with the block and 60° between cells of 16 mm, driven from 8 to 12 GHz, what was left at
the port grew from 9 × 10⁻⁵ of its peak after 24 ns to 2 × 10⁻⁴ after 160 ns, at 3.13 GHz, where
the beam of the cell starts to travel, far below its band; over 640 ns the run diverged. A band
that holds such a frequency gives curves that are wrong next to it: a patch cell with 180° between
cells of 16 mm, from 8 to 12 GHz, where an order starts at 9.37 GHz, came out with |S11| up to
1.011. Three things are done about it. The builder
names these frequencies in a warning when they lie in the band or within reach of the pulse;
five cells of this section have one next to their band and none has one in it. A run of the
chat interface whose field grows ends with an error and without results. And the guide of the
description format asks for a band that is clear of these frequencies and for half a wavelength
of air between the structure and the absorber.

## Examples that other programs publish

The cases above were chosen by us. The sixty-four runs of this section take their structures
from two other programs: six of the tutorials that come with openEMS 0.37, and five microwave
examples from the pages of Tidy3D (`published.py`; the descriptions are in `tutorials.py` and
`examples.py`). Each structure is run on two to four meshes. Beside it stands what the other
program gives for the same structure: for a tutorial its own script, run unchanged in openEMS,
and for an example of Tidy3D the numbers on its page. Fourteen of the runs are repeated by
openEMS on OpenEM's grid, as in the section on the same models above.

```bash
python -m validation.published list                                # the cases
python -m validation.published run out                             # run them all (needs a GPU)
python -m validation.published scripts out <Tutorials of openEMS>  # the tutorial scripts themselves
python -m validation.published show validation/results/published   # the tables, from the result files
```

The files are in `results/published/`: `<case>/` for the sixty-four runs, `scripts/<tutorial>/`
for the six scripts, `openems/<case>/` and `crosscheck/<case>.json` for the fourteen runs on the
same grid. A run takes 2 to 261 seconds on one NVIDIA H800, the finest sphere 325 seconds,
and all of them together fifty-one minutes.

The descriptions of the tutorials have the dimensions of the scripts (openEMS is under the GPL,
as OpenEM is). Those of the examples of Tidy3D take the dimensions and the materials from the
public pages and nothing else: they are written anew, the notebooks are not in this repository,
and Tidy3D was not run. Two things differ from the originals everywhere. The ports: the scripts
of openEMS use its ports for lines, which launch the wave of the line and take voltage and
current further along it, and here every line ends in a lumped port. And the mesh, which each
program chooses for itself.

### Tutorials of openEMS

The number of the script first, then OpenEM from its coarsest mesh to its finest, then the two
solvers on the same grid (the coarsest but one for the horn, the coarsest for the others).

| Tutorial | Quantity | The script | OpenEM, coarse to fine | Same grid, OpenEM / openEMS |
|---|---|---|---|---|
| `Simple_Patch_Antenna.py`: a patch fed through its board | dip of S11 | 2.4338 GHz | 2.4421, 2.4596, 2.4600, 2.4601 GHz | 2.4421 / 2.4420 GHz |
| | directivity at that dip | 6.81 dBi | 6.75, 6.78, 6.79, 6.79 dBi | within 0.012 dB at eight frequencies |
| `Horn_Antenna.py`: a pyramidal horn fed by a pin in its waveguide | directivity at 15 GHz | 16.87 dBi | 17.07, 17.12, 17.18, 17.21 dBi | 17.12 / 16.76 dBi |
| | dip of S11 | 10.550 GHz | 10.569, 10.687, 10.774, 10.802 GHz | 10.687 / 10.574 GHz |
| `RadarUWBTutorial.py`: a planar monopole for 3 to 5 GHz | lower end of the band with S11 below −10 dB | 3.072 GHz | 3.085, 3.059, 3.072, 3.072 GHz | |
| | directivity at 4 GHz | 3.04 dBi | 3.01, 3.02, 3.01, 3.01 dBi | 3.01 / 2.99 dBi |
| | realized gain at 4 GHz | 2.96 dBi | 2.94, 2.94, 2.95, 2.95 dBi | |
| `MSL_NotchFilter.py`: a microstrip line with an open stub | notch of S21 | 3.6723 GHz | 3.6756, 3.6799, 3.6799 GHz | 3.6756 / 3.6756 GHz |
| `StripLine2MSL.py`: a stripline through a via to a microstrip line | level of S21 up to 10 GHz, largest difference from the script | | 0.087, 0.068 dB | |
| `RCS_Sphere.py`: a conducting sphere in a plane wave | backscatter from 50 MHz to 1 GHz against the Mie series, largest error / rms | 3.01 / 1.00 dB | 3.10 / 1.05, 1.21 / 0.45, 0.59 / 0.21 dB | |

| Cells per wavelength, and cells | 1st mesh | 2nd | 3rd | 4th |
|---|---|---|---|---|
| Patch | 20, 0.41 million | 40, 1.61 million | 60, 4.06 million | 80, 8.37 million |
| Horn | 15, 1.65 million | 20, 2.96 million | 30, 8.56 million | 40, 17.38 million |
| Monopole | 20, 0.79 million | 40, 2.43 million | 60, 6.16 million | 80, 12.55 million |
| Notch filter | 50, 0.51 million | 100, 1.90 million | 150, 4.59 million | |
| Transition | 60, 0.48 million | 120, 1.74 million | | |
| Sphere | 20, 1.16 million | 40, 6.43 million | 80, 41.06 million | |

On the same grid the complex S-parameters of the two solvers differ by 0.002 to 0.076 and their
magnitudes by 0.002 to 0.016, over the band and over the entries of the matrix. The horn is the
exception, whose walls the two draw differently (below the table):

| Case | Cells | S-parameters, largest difference | Of their magnitudes | Notch or dip, OpenEM / openEMS | Directivity |
|---|---|---|---|---|---|
| Patch | 413,712 | 0.0038 | 0.0038 | 2.4421 / 2.4420 GHz | within 0.012 dB |
| Horn | 2,962,080 | 0.1174 | 0.1173 | 10.6864 / 10.5744 GHz | within 0.39 dB |
| Monopole | 794,880 | 0.0042 | 0.0021 | 4.7075 / 4.7028 GHz | within 0.023 dB |
| Notch filter | 514,176 | 0.0103 | 0.0044 | 3.6756 / 3.6756 GHz | |
| Transition | 484,848 | 0.0221 | 0.0070 | | |
| Edge-fed patch of Tidy3D, perfect conductors | 1,072,500 | 0.0238 | 0.0065 | 35.1985 / 35.1963 GHz | within 0.013 dB |
| Hybrid filter of Tidy3D, perfect conductors | 2,314,088 | 0.0471 | 0.0130 | 5.1001 / 5.0991 GHz | |
| Coupled-line filter of Tidy3D, as published | 807,840 | 0.0748 | 0.0146 | 7.0031 / 7.0120 GHz | |
| Coupled-line filter of Tidy3D, optimized | 835,380 | 0.0759 | 0.0161 | 5.6247 / 5.6258 GHz | |
| Circularly polarized patch of Tidy3D | 4,225,296 | 0.0019 | 0.0017 | 2.4217 / 2.4207 GHz | within 0.008 dB |
| Coplanar line of Tidy3D without vias, perfect conductors | 467,712 | 0.0299 | 0.0162 | 71.6559 / 71.5849 GHz | |
| The same line with its fence of vias | 589,680 | 0.0251 | 0.0137 | 14.2600 / 14.2525 GHz | |
| The same line as it was built | 434,484 | 0.0214 | 0.0161 | 36.1054 / 36.1063 GHz | |
| As it was built, 30 cells per wavelength | 874,417 | 0.0205 | 0.0084 | 36.0749 / 36.0820 GHz | |

The largest differences, those of the two coupled-line filters, are differences of phase where
nearly all the power is reflected: the magnitudes differ by 0.016 at most. One delay fitted to
the phase of each reflection is 1.3 ps, and with it taken out 0.019 and 0.023 are left. It is
the fixed delay at the ports of the section on the same models.

Each solver can list the edges of the grid on which it holds the field at zero (the end of
this section). In eleven of the fourteen cases every conductor is flat and lies along the grid,
and leaving aside the outer faces of the grid, which are conducting walls or the backs of the
absorbing layers in both, the two lists are the same, edge for edge. The other three have walls
across the grid, whose steps OpenEM closes (the section on walls in steps) and openEMS leaves
open. That adds 67 edges at the cut corners of the circularly polarized patch and 188 at the
round via of the transition, and 20,480 along the flare of the horn, to the 183,622 that are
there without it. With the steps of the horn open the two solvers were 0.043 apart, their dips
at 10.556 and 10.574 GHz and their directivities within 0.11 dB. The rest of that came from two
places where the lists differed already: 408 edges at the corners of the pieces of air that
trim the flare (below), which OpenEM holds and the model given to openEMS leaves to the air, and
a ring of 200 upright edges around the inside of the flare, whose middle lies 0.43 µm outside
the wall, in cells of 744 µm, which openEMS holds and OpenEM does not.

What is left between a script and OpenEM is then a matter of the mesh, of how it draws a wall
across the grid, and of the ports and absorbers the script chooses, not of the solver.

- **Patch.** OpenEM's dip settles at 2.4601 GHz; from 40 cells per wavelength on it moves by
  less than 0.03 %. The script asks for cells of a twentieth of the wavelength in air, 5 mm,
  for a patch of 32 × 40 mm, and its dip is 1.07 % lower. With that one number of the script
  changed to a fortieth and a sixtieth (`results/published/script_mesh_40/` and
  `script_mesh_60/`; the limit of time steps is raised with it) its dip is 2.4547 and
  2.4550 GHz, 0.22 % and 0.21 % below OpenEM's, and its directivity 6.78 dBi.
- **Horn.** The directivity is 0.20 to 0.34 dB above the script's on the four meshes, and the dip
  of the reflection, which the pin and the wall behind it set, 0.2 % to 2.4 %. Both still rise:
  the dip by 1.1 %, 0.8 % and 0.3 % from mesh to mesh, the directivity by 0.03 dB in the last
  step. The script uses 20 cells per wavelength and leaves the steps of the flare open.
- **Monopole.** The curve of S11 differs from the script's by 0.034 to 0.038 on all four
  meshes, the directivity by less than 0.04 dB and the realized gain by less than 0.03 dB. The
  end of the band is read from a curve with a point every 12.8 MHz, 0.42 %.
- **Notch filter.** The notch is 0.09 % to 0.21 % above the script's, and on the first mesh it is that of
  openEMS on the same grid; the magnitude of S21 differs from the script's by 0.024, 0.018 and
  0.017 and that of S11 by 0.047, 0.034 and 0.030.
- **Transition.** The magnitude of S21 differs from the script's by 0.010 and 0.007 and that of
  S11 by 0.030 and 0.021, from 0 to 10 GHz. A stripline has a plane on either side, so its end
  takes two lumped ports, from the lower plane to the strip and from the strip to the upper
  plane; driven against each other they are the port of the stripline
  (`tutorials.stripline_port`).
- **Sphere.** The error against the Mie series falls by more than half each time the cell is
  halved. Around the sphere at 500 MHz the largest error is 0.58, 0.27 and 0.14 dB (the
  script: 1.16 dB), and the total scattered power is within 13 %, 4.7 % and 2.5 % of the
  series. What little of the incident wave leaves its box is taken off with a second run
  without the sphere, so each mesh is two runs.

### Examples of Tidy3D

The first three pages show the result of Tidy3D's own solver with that of a commercial
finite-element solver; the fourth shows its own solver and follows the figures of the paper the
antenna comes from; the fifth shows its own solver for three boards and, for the one of them
that was built, the measured curve and the finite-element curve of its paper. The conductors of
the pages are 17.78, 20 or 35 µm thick. Here they are sheets whose height is not drawn: of copper,
with its loss, for the edge-fed patch, the hybrid filter and the coplanar line, and perfect
conductors for the coupled-line filter and, as on its page, for the circularly polarized patch.
The coplanar line is also run with its conductors as thick as they are.

**Edge-fed patch for 35.3 GHz** ([page](https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/EdgeFeedPatchAntennaBenchmark.html)):

| | Cells | Dip of S11 | Band with S11 below −10 dB | Radiation efficiency | Gain towards the normal, as a ratio | Half-power width |
|---|---|---|---|---|---|---|
| Page: its solver | | | | | 4.7 | 84° |
| Page: finite elements | | | | | 4.8 | 83° |
| OpenEM, 20 cells per wavelength | 1.07 million | 35.199 GHz | 34.875 to 35.525 GHz | 0.908 | 4.58 | 84.6° |
| 30 | 2.55 million | 35.291 GHz | 34.975 to 35.625 GHz | 0.908 | 4.59 | 84.5° |
| 40 | 4.74 million | 35.313 GHz | 35.000 to 35.650 GHz | 0.908 | 4.59 | 84.6° |
| 20, perfect conductors | 1.07 million | 35.199 GHz | 34.900 to 35.500 GHz | 0.967 | 4.89 | 84.6° |

The antenna is designed for 35.3 GHz, where the page takes the far field. On the two finer
meshes the dip of OpenEM is within 0.04 % of that frequency. The gain of the page lies between
OpenEM's with the loss of the copper sheet (0.12 and 0.21 dB below the two values of the page)
and without it (0.16 and 0.07 dB above).

**Coupled-line bandpass filter for 6 GHz** ([page](https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/CoupledLineBandpassFilter.html)),
in the dimensions of the paper it starts from and in those the page arrives at. The page gives
the return loss around the centre: about 15 dB before and about 30 dB after, with the band
centred at 6 GHz.

| | Cells | −3 dB band | Centre | S11 at 6 GHz | Return loss over the middle half of the band | Highest S21 |
|---|---|---|---|---|---|---|
| Page: as published | | | | about −15 dB | | |
| OpenEM, 40 cells per wavelength | 0.81 million | 5.217 to 7.425 GHz | 6.321 GHz | −14.7 dB | 13.1 dB | −0.26 dB |
| 60 | 2.12 million | 5.247 to 7.455 GHz | 6.351 GHz | −14.0 dB | 12.9 dB | −0.25 dB |
| 80 | 4.43 million | 5.263 to 7.470 GHz | 6.366 GHz | −13.8 dB | 12.8 dB | −0.25 dB |
| Page: optimized | | | 6.0 GHz | about −30 dB | | |
| OpenEM, 40 cells per wavelength | 0.84 million | 5.101 to 6.762 GHz | 5.932 GHz | −31.7 dB | 18.3 dB | −0.30 dB |
| 60 | 2.23 million | 5.128 to 6.790 GHz | 5.959 GHz | −31.8 dB | 19.1 dB | −0.29 dB |
| 80 | 4.62 million | 5.141 to 6.802 GHz | 5.972 GHz | −31.8 dB | 18.8 dB | −0.29 dB |

The dimensions the page finds with its own solver also centre the band in OpenEM, 0.5 % below
6 GHz on the finest mesh, and bring the reflection at 6 GHz down from −14 dB to −32 dB. The band
still moves up with the mesh, by 0.24 % and 0.22 % in the last step.

**Hybrid microstrip and coplanar filter for 3.1 to 10.6 GHz** ([page](https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/HybridMicrostripCPWBandpassFilter.html)).
The frequencies without reflection are read from the plot of the page, to 0.05 GHz.

| | Cells | −3 dB band | Frequencies without reflection | Highest S11 between them | Group delay from 3.1 to 10.6 GHz |
|---|---|---|---|---|---|
| Page | | | 3.70, 5.10, 7.25, 9.05, 10.50 GHz | about −10 dB | 0.3 to 0.6 ns |
| OpenEM, 20 cells per wavelength | 2.31 million | 2.812 to 10.814 GHz | 3.57, 5.10, 7.20, 9.08, 10.40 GHz | −11.8 dB | 0.29 to 0.59 ns |
| 30 | 5.64 million | 2.824 to 10.813 GHz | 3.58, 5.12, 7.18, 9.05, 10.38 GHz | −11.6 dB | 0.29 to 0.58 ns |
| 40 | 11.17 million | 2.827 to 10.810 GHz | 3.58, 5.12, 7.16, 9.04, 10.37 GHz | −11.4 dB | 0.29 to 0.58 ns |
| 20, perfect conductors | 2.31 million | 2.818 to 10.836 GHz | 3.58, 5.10, 7.20, 9.09, 10.41 GHz | −11.7 dB | 0.29 to 0.59 ns |

All five frequencies are there, within 0.13 GHz of the plot. The gaps of this filter are 0.18
to 9.5 mm wide, and `mesh.gap_cells` would give every one of them the same number of cells; the
description leaves it out and names the cells of each part with `mesh.min_cells`.

**Circularly polarized patch with parasitic strips for 2.2 to 3 GHz** ([page](https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/CircularlyPolarizedPatchAntenna.html)),
the antenna of Wu, Yin, Wang and Lian: a square patch with two corners cut off, on a board
14 mm above its ground, fed through a pin and a pad under the board, with four strips around
it. The page prints the direction of the main lobe of the right-handed part at 2.6 GHz, found
on angles 1.8° apart (the paper has 5° and −10°). The rest of its row is read by eye from its
three plots: frequencies to about 0.02 GHz, levels to about 0.1 dB and the depth of the dip to
about 0.5 dB.

| | Cells | Dip of S11 | Highest S11 from 2.2 to 3 GHz | Lowest axial ratios towards the normal | Highest between them | Axial ratio below 3 dB | Right-handed gain towards the normal | Main lobe at 2.6 GHz in xz, in yz |
|---|---|---|---|---|---|---|---|---|
| Page | | 2.42 GHz, −31.5 dB | −10.3 dB | 0.85 dB at 2.46 GHz, 0.65 dB at 2.82 GHz | 2.25 dB | 2.36 to 2.92 GHz | 7.75 to 8.70 dBi | 5.4°, −10.8° |
| OpenEM, 20 cells per wavelength | 4.23 million | 2.422 GHz, −25.0 dB | −10.0 dB | 0.64 dB at 2.432 GHz, 0.49 dB at 2.840 GHz | 2.70 dB | 2.323 to 2.928 GHz | 7.89 to 8.72 dBi | 4.6°, −11.6° |
| 30 | 10.75 million | 2.417 GHz, −25.7 dB | −10.1 dB | 0.73 dB at 2.443 GHz, 0.50 dB at 2.838 GHz | 2.57 dB | 2.332 to 2.925 GHz | 7.90 to 8.74 dBi | 4.7°, −11.4° |
| 40 | 22.01 million | 2.418 GHz, −26.5 dB | −10.1 dB | 0.79 dB at 2.449 GHz, 0.56 dB at 2.836 GHz | 2.51 dB | 2.338 to 2.924 GHz | 7.91 to 8.74 dBi | 4.8°, −11.4° |

The antenna is right-handed here as on the page; the left-handed gain towards the normal is at
most 0.91 dBi. Against the readings of the page, on all three meshes: the right-handed gain at
2.2, 2.5, 2.6, 2.8 and 3.0 GHz is within 0.16 dB; the two frequencies of lowest axial ratio are
within 1.2 %, and within 0.6 % on the finest mesh; the band with the axial ratio below 3 dB
ends within 0.25 % and begins 0.9 % to 1.7 % lower; the dip of S11 is within 0.12 % in
frequency; and the lobe points within 0.80° of the page's directions, less than half a step of
its angles.

Three things differ by more than the plots can be read. The dip of S11 is less deep, a
reflection of 0.047 to 0.057 where the page has 0.027. The axial ratio is 0.25 to 0.45 dB
higher between its two minima and 0.26 to 0.78 dB lower at the two ends of the band. And the
reflection at the two ends of the band is −13.3 to −14.4 dB at 2.2 GHz and −10.04 to −10.13 dB
at 3 GHz, where the page has −14.5 and −10.3 dB.

The three meshes close in more slowly than those of the other examples: the lowest axial
ratios still move by up to 0.10 dB from one mesh to the next. The patch with its cut corners is
a polygon, and a polygon has a height in the description format. It is one cell of the board,
0.25, 0.17 and 0.125 mm on the three meshes where the page has 20 µm, so the antenna itself
changes a little with the mesh. Two more things are drawn differently from the page. Its pins
are round, 0.65 mm in radius, with round pads; here each is a strip 2.6 mm wide, which acts
like a wire of a quarter of its width in radius, with a rectangular pad of the same area. And
its port is a coaxial one in a hole of the ground, where here a lumped port spans a gap of
1 mm at the foot of the feed pin.

On the coarsest grid openEMS gives the same curves: S11 apart by 0.0020, dips at 2.4216 and
2.4207 GHz, directivities within 0.009 dB at eight frequencies from 2.2 to 2.375 GHz. What
differs from the page is therefore in how the antenna is drawn and meshed here, not in how
OpenEM solves it.

**Grounded coplanar line with a fence of vias, 1 to 100 GHz** ([page](https://docs.flexcompute.com/projects/tidy3d/en/v2.10.0/notebooks/GroundedCPWViaFence.html)),
the line of Sain and Melde: a strip 177.8 µm wide between two ground strips, 101.6 µm from
each, on a board 101.6 µm thick with a permittivity of 3.5, over a ground plane, 6 mm long.
The page solves three boards. Without vias the ground strips resonate against the ground
plane, and the transmission has six notches below 100 GHz. A row of 21 vias on either side,
0.4 mm from the centre line, takes them away. The third is the board that was built, with 11
vias on either side 1.21 mm from the centre line, from 1 to 40 GHz; for it the page also shows
the measured curve and the finite-element curve of the paper. Every number of the page is
taken off the pixels of its plots: a notch is where it is drawn to 0.2 GHz (0.1 GHz for the
built board) and a level to 0.07 to 0.14 dB. A curve of the page has a point every 0.33 GHz
(0.13 GHz), so a notch may be deeper than it is drawn. The two curves of the paper are read
from the files that the notebook of the page takes them from
([measured](https://github.com/flexcompute/tidy3d-notebooks/blob/pre/2.10/misc/gcpw_sain_experimental.csv),
[finite elements](https://github.com/flexcompute/tidy3d-notebooks/blob/pre/2.10/misc/gcpw_sain_simulated.csv)),
which are not kept here: 52 and 59 points, the finite elements with one every 0.08 to 0.17 GHz
around their notches.

As on the page, one half of the line is solved, with a magnetic wall through the middle of the
strip, and a lumped port of 100 Ω bridges the gap at either end. The conductors of the page are
17.78 µm of copper. Here they are drawn in two ways: as sheets with the loss of that copper,
and as blocks 17.78 µm thick on the board. A via of the page is round, 152.4 µm across; here it
is the square post of 0.85 times that width (the section on the line through a via), and in
one series a round post in the steps of the grid.

The board without vias, with the depth of each notch in brackets:

| | Cells | Notches of S21 in GHz (dB) |
|---|---|---|
| Page | | 45.75 (−4.6), 55.05 (−10.7), 62.65 (−21.5), 70.60 (−23.4), 80.15 (−19.8), 91.95 (−23.4) |
| OpenEM, sheets, 20 cells per wavelength | 0.47 million | 46.24 (−4.9), 55.23 (−8.6), 63.36 (−21.1), 71.56 (−25.9), 80.87 (−21.8), 92.84 (−19.6) |
| 30 | 1.15 million | 46.26 (−4.8), 55.24 (−8.5), 63.40 (−21.0), 71.62 (−25.6), 80.94 (−22.0), 92.98 (−18.3) |
| 40 | 2.23 million | 46.25 (−4.8), 55.24 (−8.4), 63.40 (−21.0), 71.64 (−25.6), 80.96 (−22.2), 93.01 (−18.1) |
| Blocks, 20 | 0.50 million | 45.27 (−4.7), 54.60 (−12.3), 62.28 (−23.4), 70.15 (−24.7), 79.77 (−20.6), 91.27 (−27.9) |
| 30 | 1.23 million | 45.54 (−4.7), 54.83 (−11.8), 62.58 (−22.9), 70.46 (−25.5), 80.02 (−20.8), 91.73 (−26.6) |
| 40 | 2.31 million | 45.67 (−4.7), 54.98 (−11.9), 62.74 (−23.4), 70.56 (−25.5), 80.15 (−20.4), 91.93 (−21.3) |
| 60 | 6.35 million | 45.78 (−4.7), 55.07 (−11.5), 62.86 (−22.7), 70.72 (−25.8), 80.26 (−20.9), 92.11 (−18.8) |
| Sheets, perfect conductors, 20 | 0.47 million | 46.32 (−5.2), 55.27 (−11.7), 63.47 (−27.7), 71.66 (−30.4), 80.96 (−28.5), 92.90 (−22.9) |

All six notches of the page are there. With sheets they have settled, moving by less than
0.04 % in the last step, 0.33 % to 1.47 % above the page's. A sheet leaves out the side walls
of a metal that is a sixth as thick as the board and as the gap. With the strips as thick as
they are the notches come down to the page's: on the finest mesh they are within 0.22 GHz of
them, which is what the plot can be read to. That series still rises by 0.13 % to 0.24 % in its
last step, so it does not say where it ends; it says that what lies between the sheets and
the page is mostly the thickness of the metal. On the finest mesh of either series the first five notches
are as deep as the page's within 2.5 dB, and the last is 4.5 to 5.4 dB less deep.

The board with the fence:

| | Cells | S21 at 50, 60, 70, 80, 90 and 99 GHz |
|---|---|---|
| Page | | −0.22, −0.28, −0.39, −0.39, −0.84, −1.01 dB |
| OpenEM, sheets, 20 cells per wavelength | 0.59 million | −0.32, −0.38, −0.42, −0.48, −0.82, −1.05 dB |
| 30 | 1.39 million | −0.31, −0.38, −0.42, −0.47, −0.83, −1.05 dB |
| 40 | 2.68 million | −0.32, −0.39, −0.42, −0.48, −0.83, −1.06 dB |
| Perfect conductors, 20 | 0.59 million | −0.08, −0.10, −0.10, −0.12, −0.44, −0.62 dB |

The notches are gone here as on the page: S21 has none up to 100 GHz, stays above −0.55 dB up
to 80 GHz and ends at −1.19 to −1.21 dB. The three meshes agree within 0.02 dB at the six
frequencies. Against the page the level is 0.02 to 0.11 dB lower from 50 to 80 GHz and within
0.05 dB at 90 and 99 GHz. The copper and the loss of the board make 0.23 to 0.43 dB of it.

The board that was built:

| | Cells | Notches of S21 in GHz (dB) | S21 at 10, 20, 33 and 37 GHz |
|---|---|---|---|
| Page: its solver | | 35.55 (−10.1), 38.64 (−14.0) | −0.13, −0.17, −0.77, −4.40 dB |
| Paper: finite elements | | 35.69 (−9.1), 38.78 (−12.5) | −0.04, −0.10, −0.77, −4.71 dB |
| Paper: measured | | a shoulder of −3.8 dB from 36.5 to 37.2, then 38.67 (−5.6) | −0.13, −0.49, −0.95, −3.82 dB |
| OpenEM, sheets, square posts, 20 cells per wavelength | 0.43 million | 36.07 (−14.1), 39.16 (−13.0) | −0.11, −0.20, −0.72, −5.27 dB |
| 30 | 0.87 million | 36.03 (−14.2), 39.11 (−13.1) | −0.11, −0.20, −0.73, −5.18 dB |
| 40 | 1.61 million | 36.02 (−14.2), 39.09 (−13.1) | −0.11, −0.21, −0.74, −5.15 dB |
| Blocks, square posts, 20 | 0.46 million | 35.75 (−12.1), 38.91 (−15.6) | −0.07, −0.11, −0.59, −4.06 dB |
| 30 | 1.04 million | 35.79 (−12.2), 38.94 (−15.4) | −0.07, −0.12, −0.63, −4.18 dB |
| 40 | 1.77 million | 35.80 (−12.2), 38.96 (−15.5) | −0.07, −0.12, −0.64, −4.21 dB |
| 60 | 4.28 million | 35.81 (−12.3), 38.98 (−15.5) | −0.07, −0.13, −0.66, −4.26 dB |
| Sheets, round vias in steps, 20 | 0.44 million | 36.12 (−14.3), 39.20 (−12.9) | −0.11, −0.20, −0.71, −5.48 dB |
| 30 | 0.89 million | 36.08 (−14.2), 39.16 (−12.9) | −0.11, −0.20, −0.73, −5.34 dB |
| 40 | 1.54 million | 36.05 (−14.2), 39.12 (−13.0) | −0.11, −0.21, −0.74, −5.26 dB |
| 60 | 3.76 million | 36.02 (−14.2), 39.09 (−13.1) | −0.11, −0.21, −0.74, −5.18 dB |
| Sheets, square posts, perfect conductors, 20 | 0.43 million | 36.11 (−19.2), 39.21 (−17.7) | −0.02, −0.06, −0.46, −4.97 dB |
| 30 | 0.87 million | 36.07 (−18.8), 39.18 (−17.7) | −0.02, −0.06, −0.48, −4.87 dB |

Both notches of the page are there in every row. On the finest mesh of each series of copper
they are above the page's by 1.31 % and 1.17 % with sheets, and the same with round vias as with
the square posts that stand for them, within 0.02 %; with blocks they are 0.74 % and 0.88 %
above. Above the finite elements of the paper they are 0.91 % and 0.81 % with sheets, and 0.35 %
and 0.51 % with blocks. The last step of a series moves them by less than 0.06 % with square
posts and by 0.07 % with round vias, and the whole series by at most 0.19 % and 0.28 %.
At 10 and 20 GHz the level is within 0.04 dB of the page's with sheets and 0.04 to
0.06 dB above it with blocks. At 37 GHz, on the slope between the two notches, it follows
where the notches lie. The measured curve has more loss than any of the solvers, a shoulder
where they have the first notch, and its second notch at 38.67 GHz, where the page's solver
has 38.64, the finite elements 38.78 and OpenEM 38.98 to 39.09 GHz.

Up to 30 GHz, below the resonances of the side grounds, the curves are compared point by
point, at the points of the curve of the paper (`python -m validation.published paper`, with
the two files):

| S21 up to 30 GHz, largest and rms difference | From the measurement | From the finite elements of the paper |
|---|---|---|
| Paper: finite elements | 0.41 dB, 0.25 dB | |
| OpenEM, copper as sheets (8 runs) | below 0.36 dB, 0.21 dB | below 0.12 dB, 0.07 dB |
| OpenEM, copper as blocks (4 runs) | below 0.41 dB, 0.24 dB | below 0.06 dB, 0.03 dB |
| OpenEM, perfect conductors (2 runs) | below 0.53 dB, 0.34 dB | below 0.19 dB, 0.11 dB |

With the copper drawn as in the paper, as blocks 17.78 µm thick, OpenEM follows the finite
elements of the paper within 0.06 dB, and it is as far from the measurement as they are. The
mesh matters little here: over its meshes, each series moves by less than 0.06 dB.

With the absorbing layers 1.5 mm further out on every open side, the S-parameters of the board
without vias and of the built board change by less than 0.0005 and their notches by less than
0.002 %.

On the same grid, with perfect conductors as sheets, openEMS takes the whole line: its
magnetic wall lies half a cell inside its grid, so a half model would not be the same model
(`crosscheck.unfold`). The S-parameters of the two solvers differ by 0.030 on the board
without vias, by 0.025 on the one with the fence, and by 0.021 and 0.021 on the built board at
20 and 30 cells per wavelength, where its first notch is at 36.1054 and 36.1063 GHz and at
36.0749 and 36.0820 GHz.

### A defect that the same grid found

The comparison of the built board with openEMS did not come out like this at first. On the same
grid the S-parameters of the two solvers were 0.150 apart at 20 cells per wavelength and 0.098
at 30, about twice the largest difference of the table above, and OpenEM's two notches were
0.28 % and 0.30 % below those of openEMS. Each solver can list the edges of the grid on which
it holds the field at zero (openEMS with `debug_PEC`, OpenEM as `pec_ex`, `pec_ey` and `pec_ez`
of its scene), and the two lists were not the same: 288 edges were conducting in openEMS alone
and none in OpenEM alone. 168 of them were the upright edges on the two faces that look along
the line of two of the eleven posts, and the other 120 the level edges on the same faces: in
OpenEM those two posts stood two cells shorter than they are drawn. With those two posts drawn
that much shorter, openEMS gave OpenEM's two notches within 0.013 %. openEMS had been right.

OpenEM asks the geometry of the Tidy3D data model which field components lie in a conductor.
A box there is a centre and a size, and a point is inside when it is at most half the size
from the centre. The mesh generator puts grid lines on the faces of a conductor, and for a
point on a face the last bit of that comparison falls either way: of 4,800 points on the faces
of boxes with arbitrary bounds, 1,292 to 1,366 are left out, for coordinates of the order of 1
to 10,000. A face that is left out takes its field components out of the conductor, which is
then a cell smaller there. The same happened at the two ends of a cylinder and of a polygon,
on the lines where a round conductor touches the grid lines around it (it kept none or two of
the four, depending on where it stood), and to a sheet whose plane is a grid plane but for the
last bits. The ground plane of this line is such a sheet. It lies on the conducting wall under
the board, above it by two units of the last bit, and was no conductor. A perfect conductor on
a conducting wall is not missed, but as copper it lost no power.

Now a field component is conducting when a conductor holds one of the eight points beside it,
a millionth of the smallest cell away along each of the three axes (`conducting` in
`openem/scene/media.py`). Each point is asked as before, with a later structure in the place
of an earlier one, and for the question a sheet is as thick as four of those steps. A
component on a face, an edge or a corner of a conductor then has a point inside the conductor
whichever way the last bit falls. An opening that a later structure cuts into a conductor
stays as it is drawn: its flat walls are conducting, since metal lies beside them, and its
mouth is open also where the end of the opening and a face of the conductor are one plane,
since all eight points lie in the opening there. On a round surface the points belong to the
round shape, as they do in Tidy3D where the numbers are exact: conducting on a round
conductor, free on the wall of a round opening.

Moving the surfaces of the conductors out by that step, which was tried first, closes the
mouth of such an opening and leaves its walls free, and the walls matter. Among the notebooks
of Tidy3D that `docs/validation.md` compares OpenEM with, the one on field projections has a
conducting plate with a rectangular aperture, the faces of both on grid lines, and the result
of Tidy3D's own solver for it is at hand from that comparison. The field on the monitor behind
the plate differed from it by 23 % of its norm with the points asked as at first, by 16 % with
the faces of the plate moved out, and differs by 2.6 % now; the far field by 14 %, 12 % and
1.0 %.

Every run of this page was repeated with the rule: the 179 cases and the sixty-four of this
section. 210 of the 243 give the same numbers as before to the last bit. 33 changed:

- The two finer runs of the round via (the section on the line through a via): their
  S-parameters by less than 0.0005.
- The middle mesh of the circularly polarized patch, where the underside of the patch, an end
  of a polygon, had been left out. The dip of its S11 moved by 0.05 % and its two lowest axial
  ratios by 0.24 and 0.15 dB. Before, the three meshes of that antenna did not follow one
  another (0.62, 0.49 and 0.78 dB for the first of the two); now they do (0.62, 0.73 and
  0.78 dB).
- 26 of the 27 runs of the coplanar line, all but the board without vias with perfect
  conductors. With the loss of the ground plane the notches of the board without vias moved
  down by 0.02 % to 0.11 % and the level with the fence fell by 0.02 to 0.06 dB; with the
  posts whole, the notches of the built board moved by up to 0.32 %.
- The four runs of the horn. Each wall of its flare is trimmed by a piece of air where it
  would reach beyond its neighbours, and the corners of those pieces had taken the metal edges
  that lie there: where the flare begins on the guide, and the outer rim of the aperture. The
  dip of S11 moved by less than 0.03 % and the directivity at 15 GHz by less than 0.02 dB.

The numbers of this page are those of the repeated runs, and the files of this section are
those runs. The files of the 179 cases were left as they were where the numbers did not change,
with the times of the runs that wrote them. The question is asked eight times where it was
asked once, and that is felt before the time loop: repeated, a case of the 179 took 0.9 seconds
more at the median, the finest mesh of the round via 54 seconds where it took 40, and the 179
together 27 minutes where they took 25. The finest mesh of the horn took 66 seconds where it
took 50.

The thirty reference runs of `evaluation/` were repeated as well: twenty-nine are the same to
the last digit, and that of the via, whose opening in the ground plane is cut by a box of air,
moved by 0.02 and 0.04 dB in S21 and by 0.47 and 0.53 dB in S11 (`evaluation/README.md`).

`tests/test_pec.py` holds a conductor of each kind with its surface on grid lines, and openings
cut into a conductor by a later box, cylinder and sheet; `tests/test_published.py` counts the
upright edges of the eleven posts of the built board and the edges of its ground plane.

### What is not here

Of the sixteen tutorials of openEMS, ten are not run. `Rect_Waveguide.py`, `Circ_Waveguide.py`
and `Conical_Horn_Antenna.py` are driven and measured by ports that launch a waveguide mode;
OpenEM has such ports now, and the three are still to be run. `Bent_Patch_Antenna.py` and `CylindricalWave_CC.py` are on a
cylindrical grid. `Dipole_SAR.py` and `MRI_Loop_Coil.py` want the power absorbed in tissue, and
the coil lumped capacitors. `Helical_Antenna.py` is a wire along a curve, which the description
format does not have. `CRLH_Extraction.py` takes the circuit of a cell from line ports with
shifted reference planes. `Parallel_Plate_Waveguide.py` only shows a field.

Of the microwave examples of Tidy3D, the differential stripline, which is solved by mode ports
alone, and the varactor-tuned patch, which needs lumped capacitors, are still to be run. Of
the coplanar line, the measured curve and the finite-element curve of the paper are read from
the two files of the page's notebook, which are not kept here. The sphere was not repeated in
openEMS on OpenEM's grid.

## Structures from the public pages of COMSOL and HFSS

`comsol/` holds 174 structures that the public application gallery of COMSOL Multiphysics describes:
filters, couplers and dividers, antennas and arrays, waveguides, boards and lines, circuits of ideal lines,
gratings, crystals and screens, bodies in a plane wave, guided modes, thin layers, lenses and bent guides,
modulators and frequency doubling, junctions with ferrites, a negative refractive index, telephones, tags,
coils and heads beside an antenna, ovens. `hfss.py` holds 24 from the public guides of Ansys HFSS and the
public examples of PyAEDT: antennas, connectors, waveguide junctions and filters, printed lines, spirals and
periodic cells. The models are written for OpenEM from the dimensions and materials on those pages; nothing
of the pages themselves is kept here. What OpenEM gives is set beside the numbers that a page prints in its
text or that can be read off its plots.

```bash
python -m validation.commercial list                       # the cases, each on several meshes
python -m validation.commercial run results filter_name    # those whose label begins with filter_name
python -m validation.commercial show results               # the tables, from the result files
```

`comsol.PUBLISHED` and `hfss.PUBLISHED` have the numbers of the pages, `comsol.page(name)` and
`hfss.page(name)` the address of each. The curves that are read off the plots are not kept here; `show`
takes them from a folder of your own.

The results agree where frequencies are within 0.5 %, gain and scattering within about 0.3 dB, or the mean
difference along a curve of |S| is no more than 0.03. Where the curves have the same shape and the
difference is larger they are called near.

| Pages | Structures | Compared so far | Agree | Near | Open | Pictures only |
|---|---|---|---|---|---|---|
| COMSOL Multiphysics | 174 | 174 | 91 | 74 | 7 | 2 |
| Ansys HFSS, PyAEDT | 24 | 21 | 8 | 11 | 2 | 0 |

Part of a difference comes from the page, whose own mesh may be coarse or whose plot can only be read to a
percent, and part from OpenEM's mesh at round or very thin metal. Some pages take a shape from a file that
is not public; it was then measured in the pictures of the page, and the docstring says so. Nine do not agree
yet: the frequency doubling in the time domain, the metalens whose shape is optimized, the microstrip
low-pass filter, the spiral with eight sides and the three-port ferrite circulator, whose reflection hangs on
the radius of a ferrite post that its page draws and does not state: 0.03 mm decide between -12 and -33 dB.
The sixth is the brick of jelly in a coil for magnetic resonance. Its reference point lies 20 mm from the wall
of the brick, opposite the place of the implant, as the geometry file of the example shows; our model had it
on the other side. The coil is now drawn as on the page, of metal without a thickness, and solved with
`openem.fem`. One of its resonances, at 64.3 MHz, lies just above the 63.87 MHz of the page, so the value at
that frequency says little: at the reference point we have 1.6, 1.7 and 1.8 W/kg on three meshes and the page
1.065. At lower frequencies we have 1.8 W/kg at 60 MHz, 13 at the other resonance at 61.9 MHz, 0.94 at 63.2
MHz and the 1.065 of the page at 63.5 MHz, which is 0.6 % lower; at the resonance above there are 41. The
capacitors have the 29.5 pF of the page, which shows no sweep to tune them by, and nothing was fitted. In a
coil with walls of 14 mm the resonance lies elsewhere, and the value is 1.4 W/kg (time steps) and 1.6
(`openem.fem`).
The other three are drawn from the pictures of their pages.

The low-pass filter reflects least at 1.63 GHz in the plot of its guide and near 2.1 GHz in its text; OpenEM
has 2.24 to 2.28 GHz, `openem.fem` 2.24 GHz, and the power that is lost is that of the guide's table within
0.01. The spiral with eight sides hangs on how its copper is solved: its lowest Q is -5.8 to -5.9 with cells
inside the copper, -11 to -12 with a surface impedance, where `openem.fem` has -11.3 to -11.4, and -4.65 on the
page. Its inductance passes zero at 16.0 to 16.3 GHz either way, and at 14.8 GHz on the page. We have no other
reference for it. The dielectric resonator antenna counts as near: it is matched best at 3.46 to 3.48 GHz with
both methods, against 3.45 GHz, but the peaks of its resistance are 1.2 to 1.8 times those of the guide.

The patch antenna is 3 % high on every mesh, and `openem.fem` comes to within 0.5 %
of that; with elements that are not refined at the edges of the patch it gives nearly the page's values. One
pin in the test with an electrostatic discharge peaks at 1.19 V against 0.98 V; with time steps of 0.1 ns, as
the page takes them, our result gives 0.94 V, but its lowest value stays a fifth short. The coupling between
two lines of a board is not settled on our grids at 5 and 6 GHz; finite elements agree with the page at 4 and
5 GHz and not at 2, 3 and 6 GHz. Two of the HFSS pages publish no result to compare with. These comparisons are work in progress: no result files are kept in
`results/`, and a structure being here does not mean that it is confirmed.

## References

- E. Hammerstad and O. Jensen, "Accurate models for microstrip computer-aided design", IEEE MTT-S
  International Microwave Symposium Digest, 1980.
- M. Kirschning and R. H. Jansen, "Accurate model for effective dielectric constant of microstrip
  with validity up to millimetre-wave frequencies", Electronics Letters 18, 1982.
- M. Kirschning and R. H. Jansen, "Accurate wide-range design equations for the frequency-dependent
  characteristic of parallel coupled microstrip lines", IEEE Trans. Microwave Theory Tech. 32, 1984.
- G. Ghione and C. Naldi, "Parameters of coplanar waveguides with lower ground plane",
  Electronics Letters 19, 1983.
- S. B. Cohn, "Characteristic impedance of the shielded-strip transmission line", IRE Trans.
  Microwave Theory Tech. 2, 52-57, 1954.
- L. Lewin, "A method of avoiding the edge current divergence in perturbation loss calculations",
  IEEE Trans. Microwave Theory Tech. 32, 717-719, 1984.
- C. L. Holloway and E. F. Kuester, "Edge shape effects and quasi-closed form expressions for the
  conductor loss of microstrip lines", Radio Science 29, 539-559, 1994.
- A. R. Djordjević, R. M. Biljić, V. D. Likar-Smiljanić and T. K. Sarkar, "Wideband
  frequency-domain characterization of FR-4 and time-domain causality", IEEE Trans.
  Electromagnetic Compatibility 43, 662-667, 2001.
- A. Sain and K. L. Melde, "Impact of ground via placement in grounded coplanar waveguide
  interconnects", IEEE Trans. Components, Packaging and Manufacturing Technology 6, 136-144, 2016.
- D. M. Sheen, S. M. Ali, M. D. Abouzahra and J. A. Kong, "Application of the three-dimensional
  finite-difference time-domain method to the analysis of planar microstrip circuits", IEEE Trans.
  Microwave Theory Tech. 38, 1990.
- C. A. Balanis, "Antenna Theory: Analysis and Design", Wiley (the equivalent radius of a
  conductor that is not round).
- D. M. Pozar, "Microwave Engineering", Wiley (the loss in the walls of a rectangular waveguide
  and of a rectangular cavity).
- M. Born and E. Wolf, "Principles of Optics", Cambridge University Press (what a layer between
  two half spaces reflects and passes).
- H. G. Booker, "Slot aerials and their relation to complementary wire aerials (Babinet's
  principle)", J. Institution of Electrical Engineers Part IIIA 93, 620-626, 1946.
- T. Liebig, A. Rennings, S. Held and D. Erni, "openEMS – a free and open source equivalent-circuit
  (EC) FDTD simulation platform supporting cylindrical coordinates suitable for the analysis of
  traveling wave MRI applications", Int. J. Numerical Modelling 26, 2013.
