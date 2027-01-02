# BroadbandDirectionalCoupler

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/BroadbandDirectionalCoupler/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 25 on the reference side, 25 on ours, 1 that did not line up |
| Numbers compared | all 4 |
| Largest relative difference | 0.00% |
| Over 5% / over 20% | 0 / 0 |
| Figures | 13 on the reference side, 13 on ours |
| Largest pixel difference | 0.98% |

Machine-readable form of everything below: [`data/BroadbandDirectionalCoupler.json`](data/BroadbandDirectionalCoupler.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 5 | Effective indices: 2.459162628532339, 2.43821523251537 | 2.45916 | 2.45916 | 0.00% |  |
| 5 | Effective indices: 2.459162628532339, 2.43821523251537 | 2.43822 | 2.43822 | 0.00% |  |
| 7 | Effective indices: 2.5682454486522666, 2.2176841960818794 | 2.56825 | 2.56825 | 0.00% |  |
| 7 | Effective indices: 2.5682454486522666, 2.2176841960818794 | 2.21768 | 2.21768 | 0.00% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 4 | 0 | 0 |
| 5 | 0 | 0 |
| 6 | 0 | 0 |
| 7 | 0 | 0.04% |
| 9 | 0 | 0 |
| 11 | 0 | 0.11% |
| 12 | 0 | 0 |
| 13 | 0 | 0.18% |
| 15 | 0 | 0 |
| 17 | 0 | 0 |
| 20 | 0 | 0 |
| 23 | 0 | 0.98% |
| 24 | 0 | 0.00% |
