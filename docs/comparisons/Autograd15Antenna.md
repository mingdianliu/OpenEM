# Autograd15Antenna

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd15Antenna/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Inverse Design |
| Verdict | **trajectory divergence** |
| Reference output | official archived output |
| Cells | 31 on the reference side, 31 on ours, 0 that did not line up |
| Numbers compared | all 128 |
| Largest relative difference | 646.25% |
| Over 5% / over 20% | 37 / 26 |
| Figures | 28 on the reference side, 28 on ours |
| Largest pixel difference | 6.45% |

Machine-readable form of everything below: [`data/Autograd15Antenna.json`](data/Autograd15Antenna.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 21 | Intensity without structure = 2083.5806 (au) | 2083.58 | 2083.6 | 0.00% |  |
| 25 | enhancement = 1.20e+00 | 1.2 | 1.2 | 0 |  |
| 25 | penalty val = 9.98e-01 | 0.998 | 0.998 | 0 |  |
| 25 | objective = 2.17e-03 | 0.00217 | 0.00217 | 0 |  |
| 25 | starting objective function value = 0.0021721132071270124 | 0.00217211 | 0.00217494 | 0.13% |  |
| 26 | step = 1 | 1 | 1 | 0 |  |
| 26 | enhancement = 1.20e+00 | 1.2 | 1.2 | 0 |  |
| 26 | penalty val = 9.98e-01 | 0.998 | 0.998 | 0 |  |
| 26 | objective = 2.17e-03 | 0.00217 | 0.00217 | 0 |  |
| 26 | beta = 1.0000e+00 | 1 | 1 | 0 |  |
| 26 | grad_norm = 1.0915e-02 | 0.010915 | 0.010942 | 0.25% |  |
| 26 | step = 2 | 2 | 2 | 0 |  |
| 26 | enhancement = 2.33e+00 | 2.33 | 2.27 | 2.58% |  |
| 26 | penalty val = 9.98e-01 | 0.998 | 0.998 | 0 |  |
| 26 | objective = 4.51e-03 | 0.00451 | 0.0044 | 2.44% |  |
| 26 | beta = 3.7000e+00 | 3.7 | 3.7 | 0 |  |
| 26 | grad_norm = 2.4471e-02 | 0.024471 | 0.02501 | 2.20% |  |
| 26 | step = 3 | 3 | 3 | 0 |  |
| 26 | enhancement = 4.20e+00 | 4.2 | 4.17 | 0.71% |  |
| 26 | penalty val = 9.97e-01 | 0.997 | 0.997 | 0 |  |
| 26 | objective = 1.36e-02 | 0.0136 | 0.0134 | 1.47% |  |
| 26 | beta = 6.4000e+00 | 6.4 | 6.4 | 0 |  |
| 26 | grad_norm = 7.9013e-02 | 0.079013 | 0.083782 | 6.04% |  |
| 26 | step = 4 | 4 | 4 | 0 |  |
| 26 | enhancement = 7.29e+00 | 7.29 | 7.28 | 0.14% |  |
| 26 | penalty val = 9.90e-01 | 0.99 | 0.99 | 0 |  |
| 26 | objective = 7.31e-02 | 0.0731 | 0.0714 | 2.33% |  |
| 26 | beta = 9.1000e+00 | 9.1 | 9.1 | 0 |  |
| 26 | grad_norm = 4.4960e-01 | 0.4496 | 0.53141 | 18.20% |  |
| 26 | step = 5 | 5 | 5 | 0 |  |
| 26 | enhancement = 1.21e+01 | 12.1 | 12.2 | 0.83% |  |
| 26 | penalty val = 9.61e-01 | 0.961 | 0.962 | 0.10% |  |
| 26 | objective = 4.75e-01 | 0.475 | 0.468 | 1.47% |  |
| 26 | beta = 1.1800e+01 | 11.8 | 11.8 | 0 |  |
| 26 | grad_norm = 7.0505e+00 | 7.0505 | 4.021 | 42.97% |  |
| 26 | step = 6 | 6 | 6 | 0 |  |
| 26 | enhancement = 2.01e+01 | 20.1 | 19.7 | 1.99% |  |
| 26 | penalty val = 8.40e-01 | 0.84 | 0.843 | 0.36% |  |
| 26 | objective = 3.22e+00 | 3.22 | 3.09 | 4.04% |  |
| 26 | beta = 1.4500e+01 | 14.5 | 14.5 | 0 |  |
| 26 | grad_norm = 2.8487e+01 | 28.487 | 27.706 | 2.74% |  |
| 26 | step = 7 | 7 | 7 | 0 |  |
| 26 | enhancement = 3.48e+01 | 34.8 | 34.5 | 0.86% |  |
| 26 | penalty val = 5.08e-01 | 0.508 | 0.513 | 0.98% |  |
| 26 | objective = 1.71e+01 | 17.1 | 16.8 | 1.75% |  |
| 26 | beta = 1.7200e+01 | 17.2 | 17.2 | 0 |  |
| 26 | grad_norm = 1.9941e+02 | 199.41 | 227.88 | 14.28% |  |
| 26 | step = 8 | 8 | 8 | 0 |  |
| 26 | enhancement = 6.64e+01 | 66.4 | 64.7 | 2.56% |  |
| 26 | penalty val = 2.80e-01 | 0.28 | 0.28 | 0 |  |
| 26 | objective = 4.79e+01 | 47.9 | 46.6 | 2.71% |  |
| 26 | beta = 1.9900e+01 | 19.9 | 19.9 | 0 |  |
| 26 | grad_norm = 4.8410e+02 | 484.1 | 499.06 | 3.09% |  |
| 26 | step = 9 | 9 | 9 | 0 |  |
| 26 | enhancement = 1.16e+02 | 116 | 114 | 1.72% |  |
| 26 | penalty val = 1.81e-01 | 0.181 | 0.182 | 0.55% |  |
| 26 | objective = 9.51e+01 | 95.1 | 93.3 | 1.89% |  |
| 26 | beta = 2.2600e+01 | 22.6 | 22.6 | 0 |  |
| 26 | grad_norm = 9.4315e+02 | 943.15 | 859.01 | 8.92% |  |
| 26 | step = 10 | 10 | 10 | 0 |  |
| 26 | enhancement = 2.89e+02 | 289 | 286 | 1.04% |  |
| 26 | penalty val = 1.09e-01 | 0.109 | 0.11 | 0.92% |  |
| 26 | objective = 2.58e+02 | 258 | 254 | 1.55% |  |
| 26 | beta = 2.5300e+01 | 25.3 | 25.3 | 0 |  |
| 26 | grad_norm = 1.6785e+03 | 1678.5 | 1699.3 | 1.24% |  |
| 26 | step = 11 | 11 | 11 | 0 |  |
| 26 | enhancement = 1.69e+02 | 169 | 163 | 3.55% |  |
| 26 | penalty val = 6.00e-02 | 0.06 | 0.0599 | 0.17% |  |
| 26 | objective = 1.58e+02 | 158 | 153 | 3.16% |  |
| 26 | beta = 2.8000e+01 | 28 | 28 | 0 |  |
| 26 | grad_norm = 2.4872e+03 | 2487.2 | 1725.1 | 30.64% |  |
| 26 | step = 12 | 12 | 12 | 0 |  |
| 26 | enhancement = 2.41e+02 | 241 | 214 | 11.20% |  |
| 26 | penalty val = 3.40e-02 | 0.034 | 0.0333 | 2.06% |  |
| 26 | objective = 2.33e+02 | 233 | 207 | 11.16% |  |
| 26 | beta = 3.0700e+01 | 30.7 | 30.7 | 0 |  |
| 26 | grad_norm = 7.4299e+03 | 7429.9 | 2809.3 | 62.19% |  |
| 26 | step = 13 | 13 | 13 | 0 |  |
| 26 | enhancement = 4.95e+02 | 495 | 360 | 27.27% |  |
| 26 | penalty val = 2.07e-02 | 0.0207 | 0.0192 | 7.25% |  |
| 26 | objective = 4.85e+02 | 485 | 354 | 27.01% |  |
| 26 | beta = 3.3400e+01 | 33.4 | 33.4 | 0 |  |
| 26 | grad_norm = 2.4180e+03 | 2418 | 9691 | 300.79% |  |
| 26 | step = 14 | 14 | 14 | 0 |  |
| 26 | enhancement = 5.05e+02 | 505 | 512 | 1.39% |  |
| 26 | penalty val = 1.48e-02 | 0.0148 | 0.0128 | 13.51% |  |
| 26 | objective = 4.97e+02 | 497 | 506 | 1.81% |  |
| 26 | beta = 3.6100e+01 | 36.1 | 36.1 | 0 |  |
| 26 | grad_norm = 2.9640e+03 | 2964 | 4864.9 | 64.13% |  |
| 26 | step = 15 | 15 | 15 | 0 |  |
| 26 | enhancement = 5.88e+02 | 588 | 579 | 1.53% |  |
| 26 | penalty val = 1.29e-02 | 0.0129 | 0.0108 | 16.28% |  |
| 26 | objective = 5.80e+02 | 580 | 573 | 1.21% |  |
| 26 | beta = 3.8800e+01 | 38.8 | 38.8 | 0 |  |
| 26 | grad_norm = 1.3945e+03 | 1394.5 | 3306.6 | 137.12% |  |
| 26 | step = 16 | 16 | 16 | 0 |  |
| 26 | enhancement = 6.60e+02 | 660 | 626 | 5.15% |  |
| 26 | penalty val = 1.35e-02 | 0.0135 | 0.0113 | 16.30% |  |
| 26 | objective = 6.51e+02 | 651 | 619 | 4.92% |  |
| 26 | beta = 4.1500e+01 | 41.5 | 41.5 | 0 |  |
| 26 | grad_norm = 3.1391e+03 | 3139.1 | 4980.1 | 58.65% |  |
| 26 | step = 17 | 17 | 17 | 0 |  |
| 26 | enhancement = 6.67e+02 | 667 | 691 | 3.60% |  |
| 26 | penalty val = 1.64e-02 | 0.0164 | 0.0126 | 23.17% |  |
| 26 | objective = 6.56e+02 | 656 | 682 | 3.96% |  |
| 26 | beta = 4.4200e+01 | 44.2 | 44.2 | 0 |  |
| 26 | grad_norm = 2.5701e+03 | 2570.1 | 8690.2 | 238.13% |  |
| 26 | step = 18 | 18 | 18 | 0 |  |
| 26 | enhancement = 6.17e+02 | 617 | 801 | 29.82% |  |
| 26 | penalty val = 2.01e-02 | 0.0201 | 0.0137 | 31.84% |  |
| 26 | objective = 6.04e+02 | 604 | 790 | 30.79% |  |
| 26 | beta = 4.6900e+01 | 46.9 | 46.9 | 0 |  |
| 26 | grad_norm = 3.9547e+03 | 3954.7 | 15864 | 301.14% |  |
| 26 | step = 19 | 19 | 19 | 0 |  |
| 26 | enhancement = 6.23e+02 | 623 | 885 | 42.05% |  |
| 26 | penalty val = 2.20e-02 | 0.022 | 0.0137 | 37.73% |  |
| 26 | objective = 6.09e+02 | 609 | 873 | 43.35% |  |
| 26 | beta = 4.9600e+01 | 49.6 | 49.6 | 0 |  |
| 26 | grad_norm = 3.3044e+03 | 3304.4 | 24659 | 646.25% |  |
| 26 | step = 20 | 20 | 20 | 0 |  |
| 26 | enhancement = 6.63e+02 | 663 | 909 | 37.10% |  |
| 26 | penalty val = 5.72e-02 | 0.0572 | 0.0203 | 64.51% |  |
| 26 | objective = 6.25e+02 | 625 | 891 | 42.56% |  |
| 26 | beta = 5.2300e+01 | 52.3 | 52.3 | 0 |  |
| 26 | grad_norm = 4.3060e+03 | 4306 | 10511 | 144.10% |  |
| 27 | enhancement = 7.01e+02 | 701 | 940 | 34.09% |  |
| 27 | penalty val = 1.31e-01 | 0.131 | 0.0477 | 63.59% |  |
| 27 | objective = 6.09e+02 | 609 | 896 | 47.13% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 5 | 0 | 1.36% |
| 6 | 0 | 1.30% |
| 11 | 0 | 0 |
| 19 | 0 | 0 |
| 20 | 0 | 0.18% |
| 25 | 0 | 0.94% |
| 26 | 0 | 0 |
| 26 | 1 | 0 |
| 26 | 2 | 0 |
| 26 | 3 | 0 |
| 26 | 4 | 0 |
| 26 | 5 | 0 |
| 26 | 6 | 0 |
| 26 | 7 | 0 |
| 26 | 8 | 0 |
| 26 | 9 | 0 |
| 26 | 10 | 0 |
| 26 | 11 | 0 |
| 26 | 12 | 0.03% |
| 26 | 13 | 0.11% |
| 26 | 14 | 0.13% |
| 26 | 15 | 0.13% |
| 26 | 16 | 0.17% |
| 26 | 17 | 0.55% |
| 26 | 18 | 0.83% |
| 26 | 19 | 1.11% |
| 28 | 0 | 1.88% |
| 30 | 0 | 6.45% |
