# MultipoleExpansion

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/MultipoleExpansion/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 11 on the reference side, 11 on ours, 2 that did not line up |
| Numbers compared | all 8 |
| Largest relative difference | 0 |
| Over 5% / over 20% | 0 / 0 |
| Figures | 5 on the reference side, 5 on ours |
| Largest pixel difference | 1.82% |

Machine-readable form of everything below: [`data/MultipoleExpansion.json`](data/MultipoleExpansion.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 7 | slice 1 done | 1 | 1 | 0 |  |
| 7 | slice 2 done | 2 | 2 | 0 |  |
| 7 | slice 3 done | 3 | 3 | 0 |  |
| 7 | slice 4 done | 4 | 4 | 0 |  |
| 7 | slice 5 done | 5 | 5 | 0 |  |
| 7 | slice 6 done | 6 | 6 | 0 |  |
| 7 | slice 7 done | 7 | 7 | 0 |  |
| 7 | slice 8 done | 8 | 8 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 8 | 0 | 1.82% |
| 10 | 0 | 0.25% |
| 10 | 1 | 0.35% |
| 10 | 2 | 0.03% |
| 10 | 3 | 0.45% |
