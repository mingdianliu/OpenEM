# EffectiveIndexApproximation

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/EffectiveIndexApproximation/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 23 on the reference side, 23 on ours, 3 that did not line up |
| Numbers compared | all 3 |
| Largest relative difference | 3.32% |
| Over 5% / over 20% | 0 / 0 |
| Figures | 10 on the reference side, 10 on ours |
| Largest pixel difference | 5.70% |

Mode solves in this notebook run in Tidy3D's local client solver, on the permittivity that OpenEM computes.

Machine-readable form of everything below: [`data/EffectiveIndexApproximation.json`](data/EffectiveIndexApproximation.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 17 | Mean FSR (nm): 21.083 | 21.083 | 21 | 0.39% |  |
| 17 | Mean FSR (nm): 18.583 | 18.583 | 18.583 | 0 |  |
| 17 | Mean FSR difference: 2.500 nm | 2.5 | 2.417 | 3.32% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 5 | 0 | 0 |
| 6 | 0 | 0.36% |
| 10 | 0 | 4.78% |
| 11 | 0 | 0 |
| 12 | 0 | 0 |
| 14 | 0 | 0 |
| 16 | 0 | 5.70% |
| 18 | 0 | 0 |
| 19 | 0 | 0 |
| 21 | 0 | 0.43% |
