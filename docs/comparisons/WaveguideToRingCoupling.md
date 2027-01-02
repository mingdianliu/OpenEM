# WaveguideToRingCoupling

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguideToRingCoupling/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **close** |
| Reference output | reference rerun |
| Cells | 21 on the reference side, 21 on ours, 0 that did not line up |
| Numbers compared | all 5 |
| Largest relative difference | 86.49% |
| Over 5% / over 20% | 5 / 3 |
| Figures | 6 on the reference side, 6 on ours |
| Largest pixel difference | 19.63% |

Machine-readable form of everything below: [`data/WaveguideToRingCoupling.json`](data/WaveguideToRingCoupling.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 17 | max \|through difference\|: 4.867e-05 | 4.867e-05 | 6.574e-06 | 86.49% |  |
| 17 | max \|drop difference\|: 3.060e-05 | 3.06e-05 | 1.637e-05 | 46.50% |  |
| 18 | max backward drop power, PML extrusion: 2.075e-05 | 2.075e-05 | 1.867e-05 | 10.02% |  |
| 18 | max backward drop power, absorber: 1.226e-05 | 1.226e-05 | 1.408e-05 | 14.85% |  |
| 18 | max \|backward drop power difference\|: 1.320e-05 | 1.32e-05 | 6.802e-06 | 48.47% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 8 | 0 | 0 |
| 11 | 0 | 0 |
| 12 | 0 | 19.63% |
| 17 | 0 | 5.12% |
| 18 | 0 | 2.92% |
| 19 | 0 | 0.03% |
