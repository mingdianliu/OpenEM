# TFSF

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/TFSF/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **close** |
| Reference output | reference rerun |
| Cells | 25 on the reference side, 25 on ours, 4 that did not line up |
| Numbers compared | all 6 |
| Largest relative difference | 99.93% |
| Over 5% / over 20% | 4 / 4 |
| Figures | 11 on the reference side, 11 on ours |
| Largest pixel difference | 13.96% |

Machine-readable form of everything below: [`data/TFSF.json`](data/TFSF.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 6 | flux_inj per unit area:  1.0162485 | 1.01625 | 1.01625 | 0.00% |  |
| 6 | flux_box:  4.928323e-10 | 4.92832e-10 | 2.21174e-12 | 99.55% |  |
| 11 | flux_inj per unit area:  0.9999775 | 0.999977 | 0.999981 | 0.00% |  |
| 11 | flux_above:  1.100627e-08 | 1.10063e-08 | 1.28028e-11 | 99.88% |  |
| 11 | flux_below:  -1.3351615e-11 | -1.33516e-11 | -1.57053e-14 | 99.88% |  |
| 16 | flux_box:  3.6874344e-09 | 3.68743e-09 | 2.61532e-12 | 99.93% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 4 | 0 | 6.76% |
| 7 | 0 | 8.82% |
| 9 | 0 | 7.70% |
| 12 | 0 | 11.35% |
| 14 | 0 | 8.05% |
| 17 | 0 | 7.78% |
| 19 | 0 | 6.90% |
| 20 | 0 | 5.82% |
| 20 | 1 | 5.48% |
| 23 | 0 | 13.96% |
| 23 | 1 | 6.67% |
