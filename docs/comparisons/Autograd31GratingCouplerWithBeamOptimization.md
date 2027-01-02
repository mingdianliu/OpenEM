# Autograd31GratingCouplerWithBeamOptimization

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd31GratingCouplerWithBeamOptimization/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Inverse Design |
| Verdict | **trajectory divergence** |
| Reference output | official archived output |
| Cells | 15 on the reference side, 15 on ours, 5 that did not line up |
| Numbers compared | all 177 |
| Largest relative difference | 318.37% |
| Over 5% / over 20% | 25 / 17 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 4.51% |

Machine-readable form of everything below: [`data/Autograd31GratingCouplerWithBeamOptimization.json`](data/Autograd31GratingCouplerWithBeamOptimization.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 6 | Initial x_center = 6.000 um | 6 | 6 | 0 |  |
| 6 | Initial tilt = 8.000 deg | 8 | 8 | 0 |  |
| 6 | Initial waist = 2.250 um | 2.25 | 2.25 | 0 |  |
| 7 | epochs = 90, learning_rate = 0.0030 | 90 | 90 | 0 |  |
| 7 | epochs = 90, learning_rate = 0.0030 | 0.003 | 0.003 | 0 |  |
| 7 | step 01/90 \| objective = 0.084270 \| grad norm = 1.229e+00 | 1 | 1 | 0 |  |
| 7 | step 01/90 \| objective = 0.084270 \| grad norm = 1.229e+00 | 90 | 90 | 0 |  |
| 7 | step 01/90 \| objective = 0.084270 \| grad norm = 1.229e+00 | 0.08427 | 0.08433 | 0.07% |  |
| 7 | step 01/90 \| objective = 0.084270 \| grad norm = 1.229e+00 | 1.229 | 1.222 | 0.57% |  |
| 7 | step 05/90 \| objective = 0.140750 \| grad norm = 6.235e-01 | 5 | 5 | 0 |  |
| 7 | step 05/90 \| objective = 0.140750 \| grad norm = 6.235e-01 | 90 | 90 | 0 |  |
| 7 | step 05/90 \| objective = 0.140750 \| grad norm = 6.235e-01 | 0.14075 | 0.140101 | 0.46% |  |
| 7 | step 05/90 \| objective = 0.140750 \| grad norm = 6.235e-01 | 0.6235 | 0.6209 | 0.42% |  |
| 7 | step 10/90 \| objective = 0.145501 \| grad norm = 1.005e+00 | 10 | 10 | 0 |  |
| 7 | step 10/90 \| objective = 0.145501 \| grad norm = 1.005e+00 | 90 | 90 | 0 |  |
| 7 | step 10/90 \| objective = 0.145501 \| grad norm = 1.005e+00 | 0.145501 | 0.144679 | 0.56% |  |
| 7 | step 10/90 \| objective = 0.145501 \| grad norm = 1.005e+00 | 1.005 | 1.06 | 5.47% |  |
| 7 | step 15/90 \| objective = 0.165367 \| grad norm = 8.510e-01 | 15 | 15 | 0 |  |
| 7 | step 15/90 \| objective = 0.165367 \| grad norm = 8.510e-01 | 90 | 90 | 0 |  |
| 7 | step 15/90 \| objective = 0.165367 \| grad norm = 8.510e-01 | 0.165367 | 0.163789 | 0.95% |  |
| 7 | step 15/90 \| objective = 0.165367 \| grad norm = 8.510e-01 | 0.851 | 0.8664 | 1.81% |  |
| 7 | step 20/90 \| objective = 0.176042 \| grad norm = 1.053e+00 | 20 | 20 | 0 |  |
| 7 | step 20/90 \| objective = 0.176042 \| grad norm = 1.053e+00 | 90 | 90 | 0 |  |
| 7 | step 20/90 \| objective = 0.176042 \| grad norm = 1.053e+00 | 0.176042 | 0.17832 | 1.29% |  |
| 7 | step 20/90 \| objective = 0.176042 \| grad norm = 1.053e+00 | 1.053 | 0.8102 | 23.06% |  |
| 7 | step 25/90 \| objective = 0.199274 \| grad norm = 6.669e-01 | 25 | 25 | 0 |  |
| 7 | step 25/90 \| objective = 0.199274 \| grad norm = 6.669e-01 | 90 | 90 | 0 |  |
| 7 | step 25/90 \| objective = 0.199274 \| grad norm = 6.669e-01 | 0.199274 | 0.199797 | 0.26% |  |
| 7 | step 25/90 \| objective = 0.199274 \| grad norm = 6.669e-01 | 0.6669 | 0.7508 | 12.58% |  |
| 7 | step 30/90 \| objective = 0.214997 \| grad norm = 7.155e-01 | 30 | 30 | 0 |  |
| 7 | step 30/90 \| objective = 0.214997 \| grad norm = 7.155e-01 | 90 | 90 | 0 |  |
| 7 | step 30/90 \| objective = 0.214997 \| grad norm = 7.155e-01 | 0.214997 | 0.216696 | 0.79% |  |
| 7 | step 30/90 \| objective = 0.214997 \| grad norm = 7.155e-01 | 0.7155 | 0.8313 | 16.18% |  |
| 7 | step 35/90 \| objective = 0.234634 \| grad norm = 8.797e-01 | 35 | 35 | 0 |  |
| 7 | step 35/90 \| objective = 0.234634 \| grad norm = 8.797e-01 | 90 | 90 | 0 |  |
| 7 | step 35/90 \| objective = 0.234634 \| grad norm = 8.797e-01 | 0.234634 | 0.23469 | 0.02% |  |
| 7 | step 35/90 \| objective = 0.234634 \| grad norm = 8.797e-01 | 0.8797 | 0.9137 | 3.86% |  |
| 7 | step 40/90 \| objective = 0.253888 \| grad norm = 7.545e-01 | 40 | 40 | 0 |  |
| 7 | step 40/90 \| objective = 0.253888 \| grad norm = 7.545e-01 | 90 | 90 | 0 |  |
| 7 | step 40/90 \| objective = 0.253888 \| grad norm = 7.545e-01 | 0.253888 | 0.251595 | 0.90% |  |
| 7 | step 40/90 \| objective = 0.253888 \| grad norm = 7.545e-01 | 0.7545 | 0.7578 | 0.44% |  |
| 7 | step 45/90 \| objective = 0.274034 \| grad norm = 9.434e-01 | 45 | 45 | 0 |  |
| 7 | step 45/90 \| objective = 0.274034 \| grad norm = 9.434e-01 | 90 | 90 | 0 |  |
| 7 | step 45/90 \| objective = 0.274034 \| grad norm = 9.434e-01 | 0.274034 | 0.269228 | 1.75% |  |
| 7 | step 45/90 \| objective = 0.274034 \| grad norm = 9.434e-01 | 0.9434 | 0.9058 | 3.99% |  |
| 7 | step 50/90 \| objective = 0.288923 \| grad norm = 1.119e+00 | 50 | 50 | 0 |  |
| 7 | step 50/90 \| objective = 0.288923 \| grad norm = 1.119e+00 | 90 | 90 | 0 |  |
| 7 | step 50/90 \| objective = 0.288923 \| grad norm = 1.119e+00 | 0.288923 | 0.284773 | 1.44% |  |
| 7 | step 50/90 \| objective = 0.288923 \| grad norm = 1.119e+00 | 1.119 | 0.9819 | 12.25% |  |
| 7 | step 55/90 \| objective = 0.307696 \| grad norm = 8.266e-01 | 55 | 55 | 0 |  |
| 7 | step 55/90 \| objective = 0.307696 \| grad norm = 8.266e-01 | 90 | 90 | 0 |  |
| 7 | step 55/90 \| objective = 0.307696 \| grad norm = 8.266e-01 | 0.307696 | 0.305105 | 0.84% |  |
| 7 | step 55/90 \| objective = 0.307696 \| grad norm = 8.266e-01 | 0.8266 | 0.685 | 17.13% |  |
| 7 | step 60/90 \| objective = 0.317485 \| grad norm = 1.209e+00 | 60 | 60 | 0 |  |
| 7 | step 60/90 \| objective = 0.317485 \| grad norm = 1.209e+00 | 90 | 90 | 0 |  |
| 7 | step 60/90 \| objective = 0.317485 \| grad norm = 1.209e+00 | 0.317485 | 0.317229 | 0.08% |  |
| 7 | step 60/90 \| objective = 0.317485 \| grad norm = 1.209e+00 | 1.209 | 1.06 | 12.32% |  |
| 7 | step 65/90 \| objective = 0.329971 \| grad norm = 4.592e-01 | 65 | 65 | 0 |  |
| 7 | step 65/90 \| objective = 0.329971 \| grad norm = 4.592e-01 | 90 | 90 | 0 |  |
| 7 | step 65/90 \| objective = 0.329971 \| grad norm = 4.592e-01 | 0.329971 | 0.330141 | 0.05% |  |
| 7 | step 65/90 \| objective = 0.329971 \| grad norm = 4.592e-01 | 0.4592 | 0.7186 | 56.49% |  |
| 7 | step 70/90 \| objective = 0.334242 \| grad norm = 9.036e-01 | 70 | 70 | 0 |  |
| 7 | step 70/90 \| objective = 0.334242 \| grad norm = 9.036e-01 | 90 | 90 | 0 |  |
| 7 | step 70/90 \| objective = 0.334242 \| grad norm = 9.036e-01 | 0.334242 | 0.336607 | 0.71% |  |
| 7 | step 70/90 \| objective = 0.334242 \| grad norm = 9.036e-01 | 0.9036 | 0.8624 | 4.56% |  |
| 7 | step 75/90 \| objective = 0.342667 \| grad norm = 7.190e-01 | 75 | 75 | 0 |  |
| 7 | step 75/90 \| objective = 0.342667 \| grad norm = 7.190e-01 | 90 | 90 | 0 |  |
| 7 | step 75/90 \| objective = 0.342667 \| grad norm = 7.190e-01 | 0.342667 | 0.342812 | 0.04% |  |
| 7 | step 75/90 \| objective = 0.342667 \| grad norm = 7.190e-01 | 0.719 | 0.7163 | 0.38% |  |
| 7 | step 80/90 \| objective = 0.344083 \| grad norm = 9.081e-01 | 80 | 80 | 0 |  |
| 7 | step 80/90 \| objective = 0.344083 \| grad norm = 9.081e-01 | 90 | 90 | 0 |  |
| 7 | step 80/90 \| objective = 0.344083 \| grad norm = 9.081e-01 | 0.344083 | 0.349013 | 1.43% |  |
| 7 | step 80/90 \| objective = 0.344083 \| grad norm = 9.081e-01 | 0.9081 | 0.3831 | 57.81% |  |
| 7 | step 85/90 \| objective = 0.352045 \| grad norm = 4.737e-01 | 85 | 85 | 0 |  |
| 7 | step 85/90 \| objective = 0.352045 \| grad norm = 4.737e-01 | 90 | 90 | 0 |  |
| 7 | step 85/90 \| objective = 0.352045 \| grad norm = 4.737e-01 | 0.352045 | 0.349591 | 0.70% |  |
| 7 | step 85/90 \| objective = 0.352045 \| grad norm = 4.737e-01 | 0.4737 | 1.039 | 119.34% |  |
| 7 | step 90/90 \| objective = 0.354362 \| grad norm = 4.982e-01 | 90 | 90 | 0 |  |
| 7 | step 90/90 \| objective = 0.354362 \| grad norm = 4.982e-01 | 90 | 90 | 0 |  |
| 7 | step 90/90 \| objective = 0.354362 \| grad norm = 4.982e-01 | 0.354362 | 0.354805 | 0.13% |  |
| 7 | step 90/90 \| objective = 0.354362 \| grad norm = 4.982e-01 | 0.4982 | 0.3805 | 23.63% |  |
| 8 | Single-layer nominal CE = 0.352976 | 0.352976 | 0.353882 | 0.26% |  |
| 8 | Single-layer x_center = 3.569 um | 3.569 | 3.584 | 0.42% |  |
| 8 | Single-layer tilt = 9.690 deg | 9.69 | 9.928 | 2.46% |  |
| 8 | Single-layer waist = 2.379 um | 2.379 | 2.378 | 0.04% |  |
| 9 | epochs = 90, learning_rate = 0.0030 | 90 | 90 | 0 |  |
| 9 | epochs = 90, learning_rate = 0.0030 | 0.003 | 0.003 | 0 |  |
| 9 | step 01/90 \| objective = 0.198748 \| grad norm = 2.288e+00 | 1 | 1 | 0 |  |
| 9 | step 01/90 \| objective = 0.198748 \| grad norm = 2.288e+00 | 90 | 90 | 0 |  |
| 9 | step 01/90 \| objective = 0.198748 \| grad norm = 2.288e+00 | 0.198748 | 0.199262 | 0.26% |  |
| 9 | step 01/90 \| objective = 0.198748 \| grad norm = 2.288e+00 | 2.288 | 2.275 | 0.57% |  |
| 9 | step 05/90 \| objective = 0.280728 \| grad norm = 1.845e+00 | 5 | 5 | 0 |  |
| 9 | step 05/90 \| objective = 0.280728 \| grad norm = 1.845e+00 | 90 | 90 | 0 |  |
| 9 | step 05/90 \| objective = 0.280728 \| grad norm = 1.845e+00 | 0.280728 | 0.279323 | 0.50% |  |
| 9 | step 05/90 \| objective = 0.280728 \| grad norm = 1.845e+00 | 1.845 | 1.867 | 1.19% |  |
| 9 | step 10/90 \| objective = 0.308899 \| grad norm = 1.517e+00 | 10 | 10 | 0 |  |
| 9 | step 10/90 \| objective = 0.308899 \| grad norm = 1.517e+00 | 90 | 90 | 0 |  |
| 9 | step 10/90 \| objective = 0.308899 \| grad norm = 1.517e+00 | 0.308899 | 0.307367 | 0.50% |  |
| 9 | step 10/90 \| objective = 0.308899 \| grad norm = 1.517e+00 | 1.517 | 1.573 | 3.69% |  |
| 9 | step 15/90 \| objective = 0.345474 \| grad norm = 2.142e+00 | 15 | 15 | 0 |  |
| 9 | step 15/90 \| objective = 0.345474 \| grad norm = 2.142e+00 | 90 | 90 | 0 |  |
| 9 | step 15/90 \| objective = 0.345474 \| grad norm = 2.142e+00 | 0.345474 | 0.348527 | 0.88% |  |
| 9 | step 15/90 \| objective = 0.345474 \| grad norm = 2.142e+00 | 2.142 | 1.488 | 30.53% |  |
| 9 | step 20/90 \| objective = 0.377360 \| grad norm = 2.077e+00 | 20 | 20 | 0 |  |
| 9 | step 20/90 \| objective = 0.377360 \| grad norm = 2.077e+00 | 90 | 90 | 0 |  |
| 9 | step 20/90 \| objective = 0.377360 \| grad norm = 2.077e+00 | 0.37736 | 0.378072 | 0.19% |  |
| 9 | step 20/90 \| objective = 0.377360 \| grad norm = 2.077e+00 | 2.077 | 1.801 | 13.29% |  |
| 9 | step 25/90 \| objective = 0.418240 \| grad norm = 1.794e+00 | 25 | 25 | 0 |  |
| 9 | step 25/90 \| objective = 0.418240 \| grad norm = 1.794e+00 | 90 | 90 | 0 |  |
| 9 | step 25/90 \| objective = 0.418240 \| grad norm = 1.794e+00 | 0.41824 | 0.415705 | 0.61% |  |
| 9 | step 25/90 \| objective = 0.418240 \| grad norm = 1.794e+00 | 1.794 | 2.816 | 56.97% |  |
| 9 | step 30/90 \| objective = 0.451548 \| grad norm = 1.873e+00 | 30 | 30 | 0 |  |
| 9 | step 30/90 \| objective = 0.451548 \| grad norm = 1.873e+00 | 90 | 90 | 0 |  |
| 9 | step 30/90 \| objective = 0.451548 \| grad norm = 1.873e+00 | 0.451548 | 0.451161 | 0.09% |  |
| 9 | step 30/90 \| objective = 0.451548 \| grad norm = 1.873e+00 | 1.873 | 1.662 | 11.27% |  |
| 9 | step 35/90 \| objective = 0.475962 \| grad norm = 4.308e+00 | 35 | 35 | 0 |  |
| 9 | step 35/90 \| objective = 0.475962 \| grad norm = 4.308e+00 | 90 | 90 | 0 |  |
| 9 | step 35/90 \| objective = 0.475962 \| grad norm = 4.308e+00 | 0.475962 | 0.472716 | 0.68% |  |
| 9 | step 35/90 \| objective = 0.475962 \| grad norm = 4.308e+00 | 4.308 | 4.227 | 1.88% |  |
| 9 | step 40/90 \| objective = 0.517014 \| grad norm = 2.262e+00 | 40 | 40 | 0 |  |
| 9 | step 40/90 \| objective = 0.517014 \| grad norm = 2.262e+00 | 90 | 90 | 0 |  |
| 9 | step 40/90 \| objective = 0.517014 \| grad norm = 2.262e+00 | 0.517014 | 0.50064 | 3.17% |  |
| 9 | step 40/90 \| objective = 0.517014 \| grad norm = 2.262e+00 | 2.262 | 5.249 | 132.05% |  |
| 9 | step 45/90 \| objective = 0.549722 \| grad norm = 2.061e+00 | 45 | 45 | 0 |  |
| 9 | step 45/90 \| objective = 0.549722 \| grad norm = 2.061e+00 | 90 | 90 | 0 |  |
| 9 | step 45/90 \| objective = 0.549722 \| grad norm = 2.061e+00 | 0.549722 | 0.549289 | 0.08% |  |
| 9 | step 45/90 \| objective = 0.549722 \| grad norm = 2.061e+00 | 2.061 | 2.723 | 32.12% |  |
| 9 | step 50/90 \| objective = 0.582705 \| grad norm = 1.334e+00 | 50 | 50 | 0 |  |
| 9 | step 50/90 \| objective = 0.582705 \| grad norm = 1.334e+00 | 90 | 90 | 0 |  |
| 9 | step 50/90 \| objective = 0.582705 \| grad norm = 1.334e+00 | 0.582705 | 0.564612 | 3.11% |  |
| 9 | step 50/90 \| objective = 0.582705 \| grad norm = 1.334e+00 | 1.334 | 5.424 | 306.60% |  |
| 9 | step 55/90 \| objective = 0.609034 \| grad norm = 1.604e+00 | 55 | 55 | 0 |  |
| 9 | step 55/90 \| objective = 0.609034 \| grad norm = 1.604e+00 | 90 | 90 | 0 |  |
| 9 | step 55/90 \| objective = 0.609034 \| grad norm = 1.604e+00 | 0.609034 | 0.597249 | 1.94% |  |
| 9 | step 55/90 \| objective = 0.609034 \| grad norm = 1.604e+00 | 1.604 | 1.977 | 23.25% |  |
| 9 | step 60/90 \| objective = 0.624934 \| grad norm = 1.807e+00 | 60 | 60 | 0 |  |
| 9 | step 60/90 \| objective = 0.624934 \| grad norm = 1.807e+00 | 90 | 90 | 0 |  |
| 9 | step 60/90 \| objective = 0.624934 \| grad norm = 1.807e+00 | 0.624934 | 0.610329 | 2.34% |  |
| 9 | step 60/90 \| objective = 0.624934 \| grad norm = 1.807e+00 | 1.807 | 3.898 | 115.72% |  |
| 9 | step 65/90 \| objective = 0.630303 \| grad norm = 3.563e+00 | 65 | 65 | 0 |  |
| 9 | step 65/90 \| objective = 0.630303 \| grad norm = 3.563e+00 | 90 | 90 | 0 |  |
| 9 | step 65/90 \| objective = 0.630303 \| grad norm = 3.563e+00 | 0.630303 | 0.635294 | 0.79% |  |
| 9 | step 65/90 \| objective = 0.630303 \| grad norm = 3.563e+00 | 3.563 | 2.392 | 32.87% |  |
| 9 | step 70/90 \| objective = 0.660135 \| grad norm = 1.067e+00 | 70 | 70 | 0 |  |
| 9 | step 70/90 \| objective = 0.660135 \| grad norm = 1.067e+00 | 90 | 90 | 0 |  |
| 9 | step 70/90 \| objective = 0.660135 \| grad norm = 1.067e+00 | 0.660135 | 0.637366 | 3.45% |  |
| 9 | step 70/90 \| objective = 0.660135 \| grad norm = 1.067e+00 | 1.067 | 4.464 | 318.37% |  |
| 9 | step 75/90 \| objective = 0.668581 \| grad norm = 1.005e+00 | 75 | 75 | 0 |  |
| 9 | step 75/90 \| objective = 0.668581 \| grad norm = 1.005e+00 | 90 | 90 | 0 |  |
| 9 | step 75/90 \| objective = 0.668581 \| grad norm = 1.005e+00 | 0.668581 | 0.66023 | 1.25% |  |
| 9 | step 75/90 \| objective = 0.668581 \| grad norm = 1.005e+00 | 1.005 | 1.602 | 59.40% |  |
| 9 | step 80/90 \| objective = 0.671168 \| grad norm = 2.370e+00 | 80 | 80 | 0 |  |
| 9 | step 80/90 \| objective = 0.671168 \| grad norm = 2.370e+00 | 90 | 90 | 0 |  |
| 9 | step 80/90 \| objective = 0.671168 \| grad norm = 2.370e+00 | 0.671168 | 0.668471 | 0.40% |  |
| 9 | step 80/90 \| objective = 0.671168 \| grad norm = 2.370e+00 | 2.37 | 1.194 | 49.62% |  |
| 9 | step 85/90 \| objective = 0.680527 \| grad norm = 1.543e+00 | 85 | 85 | 0 |  |
| 9 | step 85/90 \| objective = 0.680527 \| grad norm = 1.543e+00 | 90 | 90 | 0 |  |
| 9 | step 85/90 \| objective = 0.680527 \| grad norm = 1.543e+00 | 0.680527 | 0.673863 | 0.98% |  |
| 9 | step 85/90 \| objective = 0.680527 \| grad norm = 1.543e+00 | 1.543 | 0.609 | 60.53% |  |
| 9 | step 90/90 \| objective = 0.685291 \| grad norm = 1.049e+00 | 90 | 90 | 0 |  |
| 9 | step 90/90 \| objective = 0.685291 \| grad norm = 1.049e+00 | 90 | 90 | 0 |  |
| 9 | step 90/90 \| objective = 0.685291 \| grad norm = 1.049e+00 | 0.685291 | 0.680755 | 0.66% |  |
| 9 | step 90/90 \| objective = 0.685291 \| grad norm = 1.049e+00 | 1.049 | 1.015 | 3.24% |  |
| 10 | Reflector nominal CE = 0.685303 | 0.685303 | 0.681963 | 0.49% |  |
| 10 | Reflector x_center = 3.762 um | 3.762 | 3.751 | 0.29% |  |
| 10 | Reflector tilt = 9.858 deg | 9.858 | 9.616 | 2.45% |  |
| 10 | Reflector waist = 2.373 um | 2.373 | 2.375 | 0.08% |  |
| 10 | Reflector period = 0.339 um | 0.339 | 0.337 | 0.59% |  |
| 10 | Reflector duty cycle = 0.417 | 0.417 | 0.43 | 3.12% |  |
| 11 | Single layer \| nominal CE = 0.352976 \| x_center = 3.569 um \| tilt = 9.690 deg \| waist = 2. | 0.352976 | 0.353882 | 0.26% |  |
| 11 | Single layer \| nominal CE = 0.352976 \| x_center = 3.569 um \| tilt = 9.690 deg \| waist = 2. | 3.569 | 3.584 | 0.42% |  |
| 11 | Single layer \| nominal CE = 0.352976 \| x_center = 3.569 um \| tilt = 9.690 deg \| waist = 2. | 9.69 | 9.928 | 2.46% |  |
| 11 | Single layer \| nominal CE = 0.352976 \| x_center = 3.569 um \| tilt = 9.690 deg \| waist = 2. | 2.379 | 2.378 | 0.04% |  |
| 11 | With reflector \| nominal CE = 0.685303 \| x_center = 3.762 um \| tilt = 9.858 deg \| waist =  | 0.685303 | 0.681963 | 0.49% |  |
| 11 | With reflector \| nominal CE = 0.685303 \| x_center = 3.762 um \| tilt = 9.858 deg \| waist =  | 3.762 | 3.751 | 0.29% |  |
| 11 | With reflector \| nominal CE = 0.685303 \| x_center = 3.762 um \| tilt = 9.858 deg \| waist =  | 9.858 | 9.616 | 2.45% |  |
| 11 | With reflector \| nominal CE = 0.685303 \| x_center = 3.762 um \| tilt = 9.858 deg \| waist =  | 2.373 | 2.375 | 0.08% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 6 | 0 | 0 |
| 8 | 0 | 4.04% |
| 10 | 0 | 4.51% |
| 12 | 0 | 0.65% |
| 13 | 0 | 2.23% |
| 13 | 1 | 3.32% |
| 14 | 0 | 1.48% |
