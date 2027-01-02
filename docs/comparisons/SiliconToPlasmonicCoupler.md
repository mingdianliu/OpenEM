# SiliconToPlasmonicCoupler

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/SiliconToPlasmonicCoupler/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **trajectory divergence** |
| Reference output | reference rerun |
| Cells | 13 on the reference side, 13 on ours, 3 that did not line up |
| Numbers compared | all 5 |
| Largest relative difference | 0 |
| Over 5% / over 20% | 0 / 0 |
| Figures | 5 on the reference side, 5 on ours |
| Largest pixel difference | 15.90% |

Machine-readable form of everything below: [`data/SiliconToPlasmonicCoupler.json`](data/SiliconToPlasmonicCoupler.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 9 | Running 1 Simulations | 1 | 1 | 0 |  |
| 9 | Running 1 Simulations | 1 | 1 | 0 |  |
| 9 | Running 1 Simulations | 1 | 1 | 0 |  |
| 9 | Running 1 Simulations | 1 | 1 | 0 |  |
| 9 | Running 1 Simulations | 1 | 1 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 5 | 0 | 0 |
| 7 | 0 | 0.00% |
| 10 | 0 | 15.90% |
| 11 | 0 | 5.23% |
| 12 | 0 | 1.29% |
