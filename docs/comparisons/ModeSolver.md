# ModeSolver

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/ModeSolver/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | official archived output |
| Cells | 34 on the reference side, 34 on ours, 2 that did not line up |
| Numbers compared | 12 of 13 paired; the other 1 are near-zero, see below |
| Largest relative difference | 0 |
| Over 5% / over 20% | 0 / 0 |
| Figures | 19 on the reference side, 19 on ours |
| Largest pixel difference | 6.29% |

**How it was judged.** All printed numbers are equal. The figures were looked at side by side: mode profiles and amplitudes are the same. In cell 26 the line of the solver with averaged permittivity differs by about .0001 in the index. In cells 29 and 30 the lines carry the same values, and where two modes cross some have swapped labels: the installed client follows the modes from frequency to frequency where the archived run sorted them at each one.

Mode solves in this notebook run in Tidy3D's local client solver, on the permittivity that OpenEM computes.

Machine-readable form of everything below: [`data/ModeSolver.json`](data/ModeSolver.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 9 | first mode effective index at freq0: n_eff = 1.77, k_eff = 0.00e+00 | 1.77 | 1.77 | 0 |  |
| 9 | first mode effective index at freq0: n_eff = 1.77, k_eff = 0.00e+00 | 0 | 0 | 0 | near-zero |
| 25 | Solving for resolution = 10 | 10 | 10 | 0 |  |
| 25 | Solving for resolution = 12 | 12 | 12 | 0 |  |
| 25 | Solving for resolution = 14 | 14 | 14 | 0 |  |
| 25 | Solving for resolution = 16 | 16 | 16 | 0 |  |
| 25 | Solving for resolution = 18 | 18 | 18 | 0 |  |
| 25 | Solving for resolution = 20 | 20 | 20 | 0 |  |
| 25 | Solving for resolution = 22 | 22 | 22 | 0 |  |
| 25 | Solving for resolution = 24 | 24 | 24 | 0 |  |
| 25 | Solving for resolution = 26 | 26 | 26 | 0 |  |
| 25 | Solving for resolution = 28 | 28 | 28 | 0 |  |
| 25 | Solving for resolution = 30 | 30 | 30 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 2 | 0 | 0 |
| 8 | 0 | 0 |
| 10 | 0 | 0.02% |
| 11 | 0 | 0.72% |
| 12 | 0 | 0.64% |
| 13 | 0 | 0.57% |
| 15 | 0 | 0 |
| 17 | 0 | 0.26% |
| 20 | 0 | 0 |
| 21 | 0 | 0.10% |
| 22 | 0 | 0.51% |
| 24 | 0 | 0 |
| 26 | 0 | 2.29% |
| 27 | 0 | 0 |
| 29 | 0 | 0.99% |
| 30 | 0 | 3.32% |
| 32 | 0 | 0 |
| 32 | 1 | 0 |
| 33 | 0 | 6.29% |
