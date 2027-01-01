# DistributedBraggReflectorCavity

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/DistributedBraggReflectorCavity/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 14 on the reference side, 14 on ours, 0 that did not line up |
| Numbers compared | 1 |
| Largest relative difference | 0 |
| Over 5% / over 20% | 0 / 0 |
| Figures | 4 on the reference side, 4 on ours |
| Largest pixel difference | 12.34% |

Machine-readable form of everything below: [`data/DistributedBraggReflectorCavity.json`](data/DistributedBraggReflectorCavity.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest number on its own printed line; those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 3 | The normalized bandwidth of the reflection band is 0.32 | 0.32 | 0.32 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side; a second check of the curves and fields as data is under way.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 8 | 0 | 12.34% |
| 10 | 0 | 4.54% |
| 12 | 0 | 4.78% |
| 13 | 0 | 7.75% |
