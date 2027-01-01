# BistablePCCavity

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/BistablePCCavity/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | official archived output |
| Cells | 29 on the reference side, 29 on ours, 5 that did not line up |
| Numbers compared | all 6 |
| Largest relative difference | 3.28% |
| Over 5% / over 20% | 0 / 0 |
| Figures | 10 on the reference side, 10 on ours |
| Largest pixel difference | 9.03% |

The power through the guide over time and the two fields were also compared beyond the screen below. Read off the curves of the last figure, the output power of the two sides differs by 1 to 2 % on both plateaus (reference over OpenEM 1.02 before the pulse, 1.01 after it). The two snapshots of the field show the same pattern: taken at the same phase of the carrier, the pictures differ by less than 0.1 % in the mean. The notebook takes them at one fixed time, where the carrier of the two runs differs by 0.41 and 0.07 of a period; that is the pixel difference of cells 25 and 26.

Machine-readable form of everything below: [`data/BistablePCCavity.json`](data/BistablePCCavity.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest number on its own printed line; those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 11 | kappa =  0.16661322815252477 | 0.166613 | 0.16114 | 3.28% |  |
| 13 | 109032284108908.83 | 1.09032e+14 | 1.09018e+14 | 0.01% |  |
| 17 | Transmission at detuned frequency:  0.4375650882720947 | 0.437565 | 0.438258 | 0.16% |  |
| 21 | value, which will set it to 1 internally. A value of 1 means that | 1 | 1 | 0 |  |
| 21 | value, which will set it to 1 internally. A value of 1 means that | 1 | 1 | 0 |  |
| 21 | explicitly setting 'interval=1' in the monitor. | 1 | 1 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 5 | 0 | 0 |
| 7 | 0 | 1.76% |
| 11 | 0 | 0.01% |
| 15 | 0 | 0 |
| 18 | 0 | 3.58% |
| 19 | 0 | 1.31% |
| 23 | 0 | 0 |
| 25 | 0 | 9.03% |
| 26 | 0 | 5.57% |
| 28 | 0 | 1.03% |
