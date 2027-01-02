# Autograd22PhotonicCrystal

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd22PhotonicCrystal/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Inverse Design |
| Verdict | **trajectory divergence** |
| Reference output | official archived output |
| Cells | 27 on the reference side, 27 on ours, 3 that did not line up |
| Numbers compared | all 31 |
| Largest relative difference | 60.90% |
| Over 5% / over 20% | 7 / 7 |
| Figures | 8 on the reference side, 8 on ours |
| Largest pixel difference | 3.59% |

Machine-readable form of everything below: [`data/Autograd22PhotonicCrystal.json`](data/Autograd22PhotonicCrystal.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 17 | 0.9999248769975477 | 0.999925 | 1.00203 | 0.21% |  |
| 21 | step = 1 | 1 | 1 | 0 |  |
| 21 | J = 5.0388e-01 | 0.50388 | 0.49402 | 1.96% |  |
| 21 | grad_norm = 4.5922e+00 | 4.5922 | 4.6746 | 1.79% |  |
| 21 | step = 2 | 2 | 2 | 0 |  |
| 21 | J = 7.1618e-01 | 0.71618 | 0.70608 | 1.41% |  |
| 21 | grad_norm = 2.2663e+00 | 2.2663 | 2.2823 | 0.71% |  |
| 21 | step = 3 | 3 | 3 | 0 |  |
| 21 | J = 8.0503e-01 | 0.80503 | 0.78264 | 2.78% |  |
| 21 | grad_norm = 1.6398e+00 | 1.6398 | 2.0053 | 22.29% |  |
| 21 | step = 4 | 4 | 4 | 0 |  |
| 21 | J = 8.3990e-01 | 0.8399 | 0.83269 | 0.86% |  |
| 21 | grad_norm = 1.7218e+00 | 1.7218 | 1.7997 | 4.52% |  |
| 21 | step = 5 | 5 | 5 | 0 |  |
| 21 | J = 8.6579e-01 | 0.86579 | 0.88138 | 1.80% |  |
| 21 | grad_norm = 1.9119e+00 | 1.9119 | 1.2884 | 32.61% |  |
| 21 | step = 6 | 6 | 6 | 0 |  |
| 21 | J = 9.0569e-01 | 0.90569 | 0.91031 | 0.51% |  |
| 21 | grad_norm = 1.5462e+00 | 1.5462 | 0.63469 | 58.95% |  |
| 21 | step = 7 | 7 | 7 | 0 |  |
| 21 | J = 9.3005e-01 | 0.93005 | 0.90722 | 2.45% |  |
| 21 | grad_norm = 8.6348e-01 | 0.86348 | 1.2673 | 46.77% |  |
| 21 | step = 8 | 8 | 8 | 0 |  |
| 21 | J = 9.3529e-01 | 0.93529 | 0.91432 | 2.24% |  |
| 21 | grad_norm = 9.1394e-01 | 0.91394 | 1.3748 | 50.43% |  |
| 21 | step = 9 | 9 | 9 | 0 |  |
| 21 | J = 9.3672e-01 | 0.93672 | 0.93241 | 0.46% |  |
| 21 | grad_norm = 1.3241e+00 | 1.3241 | 0.93989 | 29.02% |  |
| 21 | step = 10 | 10 | 10 | 0 |  |
| 21 | J = 9.4567e-01 | 0.94567 | 0.94665 | 0.10% |  |
| 21 | grad_norm = 1.3289e+00 | 1.3289 | 0.51966 | 60.90% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 12 | 0 | 0 |
| 14 | 0 | 0.16% |
| 15 | 0 | 0.38% |
| 16 | 0 | 0.38% |
| 22 | 0 | 1.41% |
| 23 | 0 | 1.93% |
| 25 | 0 | 1.05% |
| 26 | 0 | 3.59% |
