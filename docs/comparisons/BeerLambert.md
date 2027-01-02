# BeerLambert

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/BeerLambert/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | official archived output |
| Cells | 9 on the reference side, 9 on ours, 0 that did not line up |
| Numbers compared | all 4 |
| Largest relative difference | 1.01% |
| Over 5% / over 20% | 0 / 0 |
| Figures | 3 on the reference side, 3 on ours |
| Largest pixel difference | 1.82% |

Machine-readable form of everything below: [`data/BeerLambert.json`](data/BeerLambert.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 2 | medium  conductivity: 0.003982 | 0.003982 | 0.003982 | 0 |  |
| 2 | medium2 conductivity: 0.003982 | 0.003982 | 0.003982 | 0 |  |
| 7 | Total absorbed power: 0.99 | 0.99 | 1 | 1.01% |  |
| 7 | Analytical absorbed power: 0.99 | 0.99 | 0.99 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 4 | 0 | 0 |
| 6 | 0 | 0.69% |
| 8 | 0 | 1.82% |
