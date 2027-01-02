# Autograd12LightExtractor

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd12LightExtractor/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Inverse Design |
| Verdict | **trajectory divergence** |
| Reference output | official archived output |
| Cells | 30 on the reference side, 30 on ours, 2 that did not line up |
| Numbers compared | 3 of 4 paired; the other 1 are near-zero, see below |
| Largest relative difference | 17.94% |
| Over 5% / over 20% | 1 / 0 |
| Figures | 11 on the reference side, 111 on ours |
| Largest pixel difference | 20.20% |

Machine-readable form of everything below: [`data/Autograd12LightExtractor.json`](data/Autograd12LightExtractor.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 22 | Text(0.5, 0, 'iteration') | 0.5 | 0.5 | 0 |  |
| 22 | Text(0.5, 0, 'iteration') | 0 | 0 | 0 | near-zero |
| 28 | 0.9658721904728587 | 0.965872 | 0.985275 | 2.01% |  |
| 28 | 0.8196551325491168 | 0.819655 | 0.966738 | 17.94% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 8 | 0 | 0 |
| 10 | 0 | 0.36% |
| 12 | 0 | 0.27% |
| 19 | 0 | 10.65% |
| 20 | 0 | 14.96% |
| 21 | 0 | 5.60% |
| 22 | 0 | 10.84% |
| 23 | 0 | 2.02% |
| 24 | 0 | 2.25% |
| 26 | 0 | 20.20% |
| 27 | 0 | 4.32% |
