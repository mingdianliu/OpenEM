# Autograd31GratingCouplerWithBeamOptimization

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd31GratingCouplerWithBeamOptimization/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Inverse Design |
| Verdict | **trajectory divergence** |
| Reference output | official archived output |
| Cells | 15 on the reference side, 15 on ours, 5 that did not line up |
| Numbers compared | all 177 |
| Largest relative difference | 202.56% |
| Over 5% / over 20% | 29 / 18 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 4.30% |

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
| 7 | step 05/90 \| objective = 0.140750 \| grad norm = 6.235e-01 | 0.14075 | 0.139507 | 0.88% |  |
| 7 | step 05/90 \| objective = 0.140750 \| grad norm = 6.235e-01 | 0.6235 | 0.6435 | 3.21% |  |
| 7 | step 10/90 \| objective = 0.145501 \| grad norm = 1.005e+00 | 10 | 10 | 0 |  |
| 7 | step 10/90 \| objective = 0.145501 \| grad norm = 1.005e+00 | 90 | 90 | 0 |  |
| 7 | step 10/90 \| objective = 0.145501 \| grad norm = 1.005e+00 | 0.145501 | 0.14348 | 1.39% |  |
| 7 | step 10/90 \| objective = 0.145501 \| grad norm = 1.005e+00 | 1.005 | 1.073 | 6.77% |  |
| 7 | step 15/90 \| objective = 0.165367 \| grad norm = 8.510e-01 | 15 | 15 | 0 |  |
| 7 | step 15/90 \| objective = 0.165367 \| grad norm = 8.510e-01 | 90 | 90 | 0 |  |
| 7 | step 15/90 \| objective = 0.165367 \| grad norm = 8.510e-01 | 0.165367 | 0.163936 | 0.87% |  |
| 7 | step 15/90 \| objective = 0.165367 \| grad norm = 8.510e-01 | 0.851 | 0.8632 | 1.43% |  |
| 7 | step 20/90 \| objective = 0.176042 \| grad norm = 1.053e+00 | 20 | 20 | 0 |  |
| 7 | step 20/90 \| objective = 0.176042 \| grad norm = 1.053e+00 | 90 | 90 | 0 |  |
| 7 | step 20/90 \| objective = 0.176042 \| grad norm = 1.053e+00 | 0.176042 | 0.178278 | 1.27% |  |
| 7 | step 20/90 \| objective = 0.176042 \| grad norm = 1.053e+00 | 1.053 | 0.8285 | 21.32% |  |
| 7 | step 25/90 \| objective = 0.199274 \| grad norm = 6.669e-01 | 25 | 25 | 0 |  |
| 7 | step 25/90 \| objective = 0.199274 \| grad norm = 6.669e-01 | 90 | 90 | 0 |  |
| 7 | step 25/90 \| objective = 0.199274 \| grad norm = 6.669e-01 | 0.199274 | 0.199682 | 0.20% |  |
| 7 | step 25/90 \| objective = 0.199274 \| grad norm = 6.669e-01 | 0.6669 | 0.7372 | 10.54% |  |
| 7 | step 30/90 \| objective = 0.214997 \| grad norm = 7.155e-01 | 30 | 30 | 0 |  |
| 7 | step 30/90 \| objective = 0.214997 \| grad norm = 7.155e-01 | 90 | 90 | 0 |  |
| 7 | step 30/90 \| objective = 0.214997 \| grad norm = 7.155e-01 | 0.214997 | 0.217567 | 1.20% |  |
| 7 | step 30/90 \| objective = 0.214997 \| grad norm = 7.155e-01 | 0.7155 | 0.7996 | 11.75% |  |
| 7 | step 35/90 \| objective = 0.234634 \| grad norm = 8.797e-01 | 35 | 35 | 0 |  |
| 7 | step 35/90 \| objective = 0.234634 \| grad norm = 8.797e-01 | 90 | 90 | 0 |  |
| 7 | step 35/90 \| objective = 0.234634 \| grad norm = 8.797e-01 | 0.234634 | 0.234418 | 0.09% |  |
| 7 | step 35/90 \| objective = 0.234634 \| grad norm = 8.797e-01 | 0.8797 | 0.9206 | 4.65% |  |
| 7 | step 40/90 \| objective = 0.253888 \| grad norm = 7.545e-01 | 40 | 40 | 0 |  |
| 7 | step 40/90 \| objective = 0.253888 \| grad norm = 7.545e-01 | 90 | 90 | 0 |  |
| 7 | step 40/90 \| objective = 0.253888 \| grad norm = 7.545e-01 | 0.253888 | 0.252354 | 0.60% |  |
| 7 | step 40/90 \| objective = 0.253888 \| grad norm = 7.545e-01 | 0.7545 | 0.7255 | 3.84% |  |
| 7 | step 45/90 \| objective = 0.274034 \| grad norm = 9.434e-01 | 45 | 45 | 0 |  |
| 7 | step 45/90 \| objective = 0.274034 \| grad norm = 9.434e-01 | 90 | 90 | 0 |  |
| 7 | step 45/90 \| objective = 0.274034 \| grad norm = 9.434e-01 | 0.274034 | 0.268627 | 1.97% |  |
| 7 | step 45/90 \| objective = 0.274034 \| grad norm = 9.434e-01 | 0.9434 | 1.021 | 8.23% |  |
| 7 | step 50/90 \| objective = 0.288923 \| grad norm = 1.119e+00 | 50 | 50 | 0 |  |
| 7 | step 50/90 \| objective = 0.288923 \| grad norm = 1.119e+00 | 90 | 90 | 0 |  |
| 7 | step 50/90 \| objective = 0.288923 \| grad norm = 1.119e+00 | 0.288923 | 0.284763 | 1.44% |  |
| 7 | step 50/90 \| objective = 0.288923 \| grad norm = 1.119e+00 | 1.119 | 0.9917 | 11.38% |  |
| 7 | step 55/90 \| objective = 0.307696 \| grad norm = 8.266e-01 | 55 | 55 | 0 |  |
| 7 | step 55/90 \| objective = 0.307696 \| grad norm = 8.266e-01 | 90 | 90 | 0 |  |
| 7 | step 55/90 \| objective = 0.307696 \| grad norm = 8.266e-01 | 0.307696 | 0.304476 | 1.05% |  |
| 7 | step 55/90 \| objective = 0.307696 \| grad norm = 8.266e-01 | 0.8266 | 0.6647 | 19.59% |  |
| 7 | step 60/90 \| objective = 0.317485 \| grad norm = 1.209e+00 | 60 | 60 | 0 |  |
| 7 | step 60/90 \| objective = 0.317485 \| grad norm = 1.209e+00 | 90 | 90 | 0 |  |
| 7 | step 60/90 \| objective = 0.317485 \| grad norm = 1.209e+00 | 0.317485 | 0.317663 | 0.06% |  |
| 7 | step 60/90 \| objective = 0.317485 \| grad norm = 1.209e+00 | 1.209 | 0.5849 | 51.62% |  |
| 7 | step 65/90 \| objective = 0.329971 \| grad norm = 4.592e-01 | 65 | 65 | 0 |  |
| 7 | step 65/90 \| objective = 0.329971 \| grad norm = 4.592e-01 | 90 | 90 | 0 |  |
| 7 | step 65/90 \| objective = 0.329971 \| grad norm = 4.592e-01 | 0.329971 | 0.328624 | 0.41% |  |
| 7 | step 65/90 \| objective = 0.329971 \| grad norm = 4.592e-01 | 0.4592 | 0.7261 | 58.12% |  |
| 7 | step 70/90 \| objective = 0.334242 \| grad norm = 9.036e-01 | 70 | 70 | 0 |  |
| 7 | step 70/90 \| objective = 0.334242 \| grad norm = 9.036e-01 | 90 | 90 | 0 |  |
| 7 | step 70/90 \| objective = 0.334242 \| grad norm = 9.036e-01 | 0.334242 | 0.335699 | 0.44% |  |
| 7 | step 70/90 \| objective = 0.334242 \| grad norm = 9.036e-01 | 0.9036 | 0.9529 | 5.46% |  |
| 7 | step 75/90 \| objective = 0.342667 \| grad norm = 7.190e-01 | 75 | 75 | 0 |  |
| 7 | step 75/90 \| objective = 0.342667 \| grad norm = 7.190e-01 | 90 | 90 | 0 |  |
| 7 | step 75/90 \| objective = 0.342667 \| grad norm = 7.190e-01 | 0.342667 | 0.344531 | 0.54% |  |
| 7 | step 75/90 \| objective = 0.342667 \| grad norm = 7.190e-01 | 0.719 | 0.3582 | 50.18% |  |
| 7 | step 80/90 \| objective = 0.344083 \| grad norm = 9.081e-01 | 80 | 80 | 0 |  |
| 7 | step 80/90 \| objective = 0.344083 \| grad norm = 9.081e-01 | 90 | 90 | 0 |  |
| 7 | step 80/90 \| objective = 0.344083 \| grad norm = 9.081e-01 | 0.344083 | 0.347835 | 1.09% |  |
| 7 | step 80/90 \| objective = 0.344083 \| grad norm = 9.081e-01 | 0.9081 | 0.9073 | 0.09% |  |
| 7 | step 85/90 \| objective = 0.352045 \| grad norm = 4.737e-01 | 85 | 85 | 0 |  |
| 7 | step 85/90 \| objective = 0.352045 \| grad norm = 4.737e-01 | 90 | 90 | 0 |  |
| 7 | step 85/90 \| objective = 0.352045 \| grad norm = 4.737e-01 | 0.352045 | 0.351601 | 0.13% |  |
| 7 | step 85/90 \| objective = 0.352045 \| grad norm = 4.737e-01 | 0.4737 | 0.6352 | 34.09% |  |
| 7 | step 90/90 \| objective = 0.354362 \| grad norm = 4.982e-01 | 90 | 90 | 0 |  |
| 7 | step 90/90 \| objective = 0.354362 \| grad norm = 4.982e-01 | 90 | 90 | 0 |  |
| 7 | step 90/90 \| objective = 0.354362 \| grad norm = 4.982e-01 | 0.354362 | 0.353704 | 0.19% |  |
| 7 | step 90/90 \| objective = 0.354362 \| grad norm = 4.982e-01 | 0.4982 | 0.9915 | 99.02% |  |
| 8 | Single-layer nominal CE = 0.352976 | 0.352976 | 0.356514 | 1.00% |  |
| 8 | Single-layer x_center = 3.569 um | 3.569 | 3.566 | 0.08% |  |
| 8 | Single-layer tilt = 9.690 deg | 9.69 | 9.954 | 2.72% |  |
| 8 | Single-layer waist = 2.379 um | 2.379 | 2.378 | 0.04% |  |
| 9 | epochs = 90, learning_rate = 0.0030 | 90 | 90 | 0 |  |
| 9 | epochs = 90, learning_rate = 0.0030 | 0.003 | 0.003 | 0 |  |
| 9 | step 01/90 \| objective = 0.198748 \| grad norm = 2.288e+00 | 1 | 1 | 0 |  |
| 9 | step 01/90 \| objective = 0.198748 \| grad norm = 2.288e+00 | 90 | 90 | 0 |  |
| 9 | step 01/90 \| objective = 0.198748 \| grad norm = 2.288e+00 | 0.198748 | 0.199169 | 0.21% |  |
| 9 | step 01/90 \| objective = 0.198748 \| grad norm = 2.288e+00 | 2.288 | 2.25 | 1.66% |  |
| 9 | step 05/90 \| objective = 0.280728 \| grad norm = 1.845e+00 | 5 | 5 | 0 |  |
| 9 | step 05/90 \| objective = 0.280728 \| grad norm = 1.845e+00 | 90 | 90 | 0 |  |
| 9 | step 05/90 \| objective = 0.280728 \| grad norm = 1.845e+00 | 0.280728 | 0.280208 | 0.19% |  |
| 9 | step 05/90 \| objective = 0.280728 \| grad norm = 1.845e+00 | 1.845 | 1.732 | 6.12% |  |
| 9 | step 10/90 \| objective = 0.308899 \| grad norm = 1.517e+00 | 10 | 10 | 0 |  |
| 9 | step 10/90 \| objective = 0.308899 \| grad norm = 1.517e+00 | 90 | 90 | 0 |  |
| 9 | step 10/90 \| objective = 0.308899 \| grad norm = 1.517e+00 | 0.308899 | 0.305617 | 1.06% |  |
| 9 | step 10/90 \| objective = 0.308899 \| grad norm = 1.517e+00 | 1.517 | 1.945 | 28.21% |  |
| 9 | step 15/90 \| objective = 0.345474 \| grad norm = 2.142e+00 | 15 | 15 | 0 |  |
| 9 | step 15/90 \| objective = 0.345474 \| grad norm = 2.142e+00 | 90 | 90 | 0 |  |
| 9 | step 15/90 \| objective = 0.345474 \| grad norm = 2.142e+00 | 0.345474 | 0.33935 | 1.77% |  |
| 9 | step 15/90 \| objective = 0.345474 \| grad norm = 2.142e+00 | 2.142 | 2.678 | 25.02% |  |
| 9 | step 20/90 \| objective = 0.377360 \| grad norm = 2.077e+00 | 20 | 20 | 0 |  |
| 9 | step 20/90 \| objective = 0.377360 \| grad norm = 2.077e+00 | 90 | 90 | 0 |  |
| 9 | step 20/90 \| objective = 0.377360 \| grad norm = 2.077e+00 | 0.37736 | 0.375962 | 0.37% |  |
| 9 | step 20/90 \| objective = 0.377360 \| grad norm = 2.077e+00 | 2.077 | 1.797 | 13.48% |  |
| 9 | step 25/90 \| objective = 0.418240 \| grad norm = 1.794e+00 | 25 | 25 | 0 |  |
| 9 | step 25/90 \| objective = 0.418240 \| grad norm = 1.794e+00 | 90 | 90 | 0 |  |
| 9 | step 25/90 \| objective = 0.418240 \| grad norm = 1.794e+00 | 0.41824 | 0.418294 | 0.01% |  |
| 9 | step 25/90 \| objective = 0.418240 \| grad norm = 1.794e+00 | 1.794 | 1.479 | 17.56% |  |
| 9 | step 30/90 \| objective = 0.451548 \| grad norm = 1.873e+00 | 30 | 30 | 0 |  |
| 9 | step 30/90 \| objective = 0.451548 \| grad norm = 1.873e+00 | 90 | 90 | 0 |  |
| 9 | step 30/90 \| objective = 0.451548 \| grad norm = 1.873e+00 | 0.451548 | 0.449705 | 0.41% |  |
| 9 | step 30/90 \| objective = 0.451548 \| grad norm = 1.873e+00 | 1.873 | 2.17 | 15.86% |  |
| 9 | step 35/90 \| objective = 0.475962 \| grad norm = 4.308e+00 | 35 | 35 | 0 |  |
| 9 | step 35/90 \| objective = 0.475962 \| grad norm = 4.308e+00 | 90 | 90 | 0 |  |
| 9 | step 35/90 \| objective = 0.475962 \| grad norm = 4.308e+00 | 0.475962 | 0.475764 | 0.04% |  |
| 9 | step 35/90 \| objective = 0.475962 \| grad norm = 4.308e+00 | 4.308 | 4.176 | 3.06% |  |
| 9 | step 40/90 \| objective = 0.517014 \| grad norm = 2.262e+00 | 40 | 40 | 0 |  |
| 9 | step 40/90 \| objective = 0.517014 \| grad norm = 2.262e+00 | 90 | 90 | 0 |  |
| 9 | step 40/90 \| objective = 0.517014 \| grad norm = 2.262e+00 | 0.517014 | 0.493389 | 4.57% |  |
| 9 | step 40/90 \| objective = 0.517014 \| grad norm = 2.262e+00 | 2.262 | 6.844 | 202.56% |  |
| 9 | step 45/90 \| objective = 0.549722 \| grad norm = 2.061e+00 | 45 | 45 | 0 |  |
| 9 | step 45/90 \| objective = 0.549722 \| grad norm = 2.061e+00 | 90 | 90 | 0 |  |
| 9 | step 45/90 \| objective = 0.549722 \| grad norm = 2.061e+00 | 0.549722 | 0.54589 | 0.70% |  |
| 9 | step 45/90 \| objective = 0.549722 \| grad norm = 2.061e+00 | 2.061 | 4.054 | 96.70% |  |
| 9 | step 50/90 \| objective = 0.582705 \| grad norm = 1.334e+00 | 50 | 50 | 0 |  |
| 9 | step 50/90 \| objective = 0.582705 \| grad norm = 1.334e+00 | 90 | 90 | 0 |  |
| 9 | step 50/90 \| objective = 0.582705 \| grad norm = 1.334e+00 | 0.582705 | 0.580953 | 0.30% |  |
| 9 | step 50/90 \| objective = 0.582705 \| grad norm = 1.334e+00 | 1.334 | 1.31 | 1.80% |  |
| 9 | step 55/90 \| objective = 0.609034 \| grad norm = 1.604e+00 | 55 | 55 | 0 |  |
| 9 | step 55/90 \| objective = 0.609034 \| grad norm = 1.604e+00 | 90 | 90 | 0 |  |
| 9 | step 55/90 \| objective = 0.609034 \| grad norm = 1.604e+00 | 0.609034 | 0.603258 | 0.95% |  |
| 9 | step 55/90 \| objective = 0.609034 \| grad norm = 1.604e+00 | 1.604 | 1.972 | 22.94% |  |
| 9 | step 60/90 \| objective = 0.624934 \| grad norm = 1.807e+00 | 60 | 60 | 0 |  |
| 9 | step 60/90 \| objective = 0.624934 \| grad norm = 1.807e+00 | 90 | 90 | 0 |  |
| 9 | step 60/90 \| objective = 0.624934 \| grad norm = 1.807e+00 | 0.624934 | 0.621472 | 0.55% |  |
| 9 | step 60/90 \| objective = 0.624934 \| grad norm = 1.807e+00 | 1.807 | 2.512 | 39.01% |  |
| 9 | step 65/90 \| objective = 0.630303 \| grad norm = 3.563e+00 | 65 | 65 | 0 |  |
| 9 | step 65/90 \| objective = 0.630303 \| grad norm = 3.563e+00 | 90 | 90 | 0 |  |
| 9 | step 65/90 \| objective = 0.630303 \| grad norm = 3.563e+00 | 0.630303 | 0.634056 | 0.60% |  |
| 9 | step 65/90 \| objective = 0.630303 \| grad norm = 3.563e+00 | 3.563 | 2.235 | 37.27% |  |
| 9 | step 70/90 \| objective = 0.660135 \| grad norm = 1.067e+00 | 70 | 70 | 0 |  |
| 9 | step 70/90 \| objective = 0.660135 \| grad norm = 1.067e+00 | 90 | 90 | 0 |  |
| 9 | step 70/90 \| objective = 0.660135 \| grad norm = 1.067e+00 | 0.660135 | 0.652931 | 1.09% |  |
| 9 | step 70/90 \| objective = 0.660135 \| grad norm = 1.067e+00 | 1.067 | 0.721 | 32.43% |  |
| 9 | step 75/90 \| objective = 0.668581 \| grad norm = 1.005e+00 | 75 | 75 | 0 |  |
| 9 | step 75/90 \| objective = 0.668581 \| grad norm = 1.005e+00 | 90 | 90 | 0 |  |
| 9 | step 75/90 \| objective = 0.668581 \| grad norm = 1.005e+00 | 0.668581 | 0.655405 | 1.97% |  |
| 9 | step 75/90 \| objective = 0.668581 \| grad norm = 1.005e+00 | 1.005 | 2.064 | 105.37% |  |
| 9 | step 80/90 \| objective = 0.671168 \| grad norm = 2.370e+00 | 80 | 80 | 0 |  |
| 9 | step 80/90 \| objective = 0.671168 \| grad norm = 2.370e+00 | 90 | 90 | 0 |  |
| 9 | step 80/90 \| objective = 0.671168 \| grad norm = 2.370e+00 | 0.671168 | 0.667003 | 0.62% |  |
| 9 | step 80/90 \| objective = 0.671168 \| grad norm = 2.370e+00 | 2.37 | 0.5175 | 78.16% |  |
| 9 | step 85/90 \| objective = 0.680527 \| grad norm = 1.543e+00 | 85 | 85 | 0 |  |
| 9 | step 85/90 \| objective = 0.680527 \| grad norm = 1.543e+00 | 90 | 90 | 0 |  |
| 9 | step 85/90 \| objective = 0.680527 \| grad norm = 1.543e+00 | 0.680527 | 0.673452 | 1.04% |  |
| 9 | step 85/90 \| objective = 0.680527 \| grad norm = 1.543e+00 | 1.543 | 0.5343 | 65.37% |  |
| 9 | step 90/90 \| objective = 0.685291 \| grad norm = 1.049e+00 | 90 | 90 | 0 |  |
| 9 | step 90/90 \| objective = 0.685291 \| grad norm = 1.049e+00 | 90 | 90 | 0 |  |
| 9 | step 90/90 \| objective = 0.685291 \| grad norm = 1.049e+00 | 0.685291 | 0.677986 | 1.07% |  |
| 9 | step 90/90 \| objective = 0.685291 \| grad norm = 1.049e+00 | 1.049 | 0.7829 | 25.37% |  |
| 10 | Reflector nominal CE = 0.685303 | 0.685303 | 0.678067 | 1.06% |  |
| 10 | Reflector x_center = 3.762 um | 3.762 | 3.75 | 0.32% |  |
| 10 | Reflector tilt = 9.858 deg | 9.858 | 9.528 | 3.35% |  |
| 10 | Reflector waist = 2.373 um | 2.373 | 2.374 | 0.04% |  |
| 10 | Reflector period = 0.339 um | 0.339 | 0.336 | 0.88% |  |
| 10 | Reflector duty cycle = 0.417 | 0.417 | 0.425 | 1.92% |  |
| 11 | Single layer \| nominal CE = 0.352976 \| x_center = 3.569 um \| tilt = 9.690 deg \| waist = 2. | 0.352976 | 0.356514 | 1.00% |  |
| 11 | Single layer \| nominal CE = 0.352976 \| x_center = 3.569 um \| tilt = 9.690 deg \| waist = 2. | 3.569 | 3.566 | 0.08% |  |
| 11 | Single layer \| nominal CE = 0.352976 \| x_center = 3.569 um \| tilt = 9.690 deg \| waist = 2. | 9.69 | 9.954 | 2.72% |  |
| 11 | Single layer \| nominal CE = 0.352976 \| x_center = 3.569 um \| tilt = 9.690 deg \| waist = 2. | 2.379 | 2.378 | 0.04% |  |
| 11 | With reflector \| nominal CE = 0.685303 \| x_center = 3.762 um \| tilt = 9.858 deg \| waist =  | 0.685303 | 0.678067 | 1.06% |  |
| 11 | With reflector \| nominal CE = 0.685303 \| x_center = 3.762 um \| tilt = 9.858 deg \| waist =  | 3.762 | 3.75 | 0.32% |  |
| 11 | With reflector \| nominal CE = 0.685303 \| x_center = 3.762 um \| tilt = 9.858 deg \| waist =  | 9.858 | 9.528 | 3.35% |  |
| 11 | With reflector \| nominal CE = 0.685303 \| x_center = 3.762 um \| tilt = 9.858 deg \| waist =  | 2.373 | 2.374 | 0.04% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 6 | 0 | 0 |
| 8 | 0 | 4.13% |
| 10 | 0 | 4.30% |
| 12 | 0 | 1.22% |
| 13 | 0 | 1.71% |
| 13 | 1 | 3.37% |
| 14 | 0 | 1.67% |
