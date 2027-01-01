# PlasmonicNanorodArray

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/PlasmonicNanorodArray/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 17 on the reference side, 17 on ours, 1 that did not line up |
| Numbers compared | 1 |
| Largest relative difference | 0 |
| Over 5% / over 20% | 0 / 0 |
| Figures | 4 on the reference side, 4 on ours |
| Largest pixel difference | 26.83% |

Machine-readable form of everything below: [`data/PlasmonicNanorodArray.json`](data/PlasmonicNanorodArray.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest number on its own printed line; those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 15 | The calculated incident field strength is 212.83 V/um. | 212.83 | 212.83 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side; a second check of the curves and fields as data is under way.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 7 | 0 | 8.93% |
| 10 | 0 | 6.12% |
| 11 | 0 | 22.67% |
| 14 | 0 | 26.83% |
