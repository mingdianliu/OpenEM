# SbendCMAES

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/SbendCMAES/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 18 on the reference side, 18 on ours, 2 that did not line up |
| Numbers compared | 23 of 24 paired; the other 1 are near-zero, see below |
| Largest relative difference | 2.50% |
| Over 5% / over 20% | 0 / 0 |
| Figures | 5 on the reference side, 5 on ours |
| Largest pixel difference | 6.21% |

Machine-readable form of everything below: [`data/SbendCMAES.json`](data/SbendCMAES.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 10 | Generation 0: Best function value = 0.271 | 0 | 0 | 0 | near-zero |
| 10 | Generation 0: Best function value = 0.271 | 0.271 | 0.272 | 0.37% |  |
| 10 | Generation 1: Best function value = 0.265 | 1 | 1 | 0 |  |
| 10 | Generation 1: Best function value = 0.265 | 0.265 | 0.267 | 0.75% |  |
| 10 | Generation 2: Best function value = 0.229 | 2 | 2 | 0 |  |
| 10 | Generation 2: Best function value = 0.229 | 0.229 | 0.231 | 0.87% |  |
| 10 | Generation 3: Best function value = 0.216 | 3 | 3 | 0 |  |
| 10 | Generation 3: Best function value = 0.216 | 0.216 | 0.217 | 0.46% |  |
| 10 | Generation 4: Best function value = 0.173 | 4 | 4 | 0 |  |
| 10 | Generation 4: Best function value = 0.173 | 0.173 | 0.175 | 1.16% |  |
| 10 | Generation 5: Best function value = 0.119 | 5 | 5 | 0 |  |
| 10 | Generation 5: Best function value = 0.119 | 0.119 | 0.12 | 0.84% |  |
| 10 | Generation 6: Best function value = 0.082 | 6 | 6 | 0 |  |
| 10 | Generation 6: Best function value = 0.082 | 0.082 | 0.083 | 1.22% |  |
| 10 | Generation 7: Best function value = 0.064 | 7 | 7 | 0 |  |
| 10 | Generation 7: Best function value = 0.064 | 0.064 | 0.065 | 1.56% |  |
| 10 | Generation 8: Best function value = 0.064 | 8 | 8 | 0 |  |
| 10 | Generation 8: Best function value = 0.064 | 0.064 | 0.065 | 1.56% |  |
| 10 | Generation 9: Best function value = 0.061 | 9 | 9 | 0 |  |
| 10 | Generation 9: Best function value = 0.061 | 0.061 | 0.062 | 1.64% |  |
| 10 | Generation 10: Best function value = 0.044 | 10 | 10 | 0 |  |
| 10 | Generation 10: Best function value = 0.044 | 0.044 | 0.044 | 0 |  |
| 10 | Generation 11: Best function value = 0.040 | 11 | 11 | 0 |  |
| 10 | Generation 11: Best function value = 0.040 | 0.04 | 0.041 | 2.50% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 4 | 0 | 0 |
| 5 | 0 | 6.21% |
| 11 | 0 | 1.04% |
| 14 | 0 | 0.47% |
| 15 | 0 | 0.09% |
