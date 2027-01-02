# GratingCoupler

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/GratingCoupler/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 19 on the reference side, 19 on ours, 2 that did not line up |
| Numbers compared | all 3 |
| Largest relative difference | 5.26% |
| Over 5% / over 20% | 1 / 0 |
| Figures | 4 on the reference side, 4 on ours |
| Largest pixel difference | 0.78% |

Machine-readable form of everything below: [`data/GratingCoupler.json`](data/GratingCoupler.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 9 | Calculated grating period is 608 nm | 608 | 608 | 0 |  |
| 13 | Optimal period is 620.0 nm. | 620 | 620 | 0 |  |
| 13 | Optimal source_x is 3.8 μm. | 3.8 | 3.6 | 5.26% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 7 | 0 | 0 |
| 12 | 0 | 0.21% |
| 15 | 0 | 0 |
| 17 | 0 | 0.78% |
