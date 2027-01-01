# RadiativeCoolingGlass

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/RadiativeCoolingGlass/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 13 on the reference side, 13 on ours, 1 that did not line up |
| Numbers compared | 2 |
| Largest relative difference | 0 |
| Over 5% / over 20% | 0 / 0 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 12.37% |

Machine-readable form of everything below: [`data/RadiativeCoolingGlass.json`](data/RadiativeCoolingGlass.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest number on its own printed line; those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 1 | num_Al2O3: 122230 | 122230 | 122230 | 0 |  |
| 1 | num_SiO2: 44 | 44 | 44 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side; a second check of the curves and fields as data is under way.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 2 | 0 | 6.36% |
| 3 | 0 | 7.60% |
| 8 | 0 | 2.88% |
| 8 | 1 | 2.81% |
| 9 | 0 | 12.37% |
| 12 | 0 | 1.95% |
| 12 | 1 | 6.88% |
