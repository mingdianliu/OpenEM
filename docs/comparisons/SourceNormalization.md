# SourceNormalization

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/SourceNormalization/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 37 on the reference side, 37 on ours, 7 that did not line up |
| Numbers compared | all 3 |
| Largest relative difference | 0.75% |
| Over 5% / over 20% | 0 / 0 |
| Figures | 12 on the reference side, 12 on ours |
| Largest pixel difference | 8.12% |

Machine-readable form of everything below: [`data/SourceNormalization.json`](data/SourceNormalization.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 12 | Flux:			0.00134 [W] | 0.00134 | 0.00133 | 0.75% |  |
| 12 | Flux analytic:		0.00133 [W] | 0.00133 | 0.00133 | 0 |  |
| 12 | E0:			1.00918 [V/µm] | 1.00918 | 1.00613 | 0.30% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 4 | 0 | 3.41% |
| 7 | 0 | 3.96% |
| 8 | 0 | 3.77% |
| 15 | 0 | 6.13% |
| 19 | 0 | 5.79% |
| 20 | 0 | 8.12% |
| 21 | 0 | 7.82% |
| 25 | 0 | 5.54% |
| 27 | 0 | 3.87% |
| 30 | 0 | 4.24% |
| 33 | 0 | 4.15% |
| 36 | 0 | 3.38% |
