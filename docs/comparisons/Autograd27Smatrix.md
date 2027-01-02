# Autograd27Smatrix

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd27Smatrix/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Inverse Design |
| Verdict | **trajectory divergence** |
| Reference output | official archived output |
| Cells | 26 on the reference side, 26 on ours, 2 that did not line up |
| Numbers compared | all 108 |
| Largest relative difference | 23.43% |
| Over 5% / over 20% | 13 / 4 |
| Figures | 33 on the reference side, 33 on ours |
| Largest pixel difference | 1.65% |

Machine-readable form of everything below: [`data/Autograd27Smatrix.json`](data/Autograd27Smatrix.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 4 | 451 451 | 451 | 451 | 0 |  |
| 4 | 451 451 | 451 | 451 | 0 |  |
| 17 | J = 0.2660 | 0.266 | 0.2664 | 0.15% |  |
| 17 | gradient shape = (451, 451) | 451 | 451 | 0 |  |
| 17 | gradient shape = (451, 451) | 451 | 451 | 0 |  |
| 17 | gradient norm = 0.0286 | 0.0286 | 0.0286 | 0 |  |
| 18 | step = 1 | 1 | 1 | 0 |  |
| 18 | J = 2.8214e-01 | 0.28214 | 0.28218 | 0.01% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 1.8372e-02 | 0.018372 | 0.018379 | 0.04% |  |
| 18 | step = 2 | 2 | 2 | 0 |  |
| 18 | J = 2.3074e-01 | 0.23074 | 0.23073 | 0.00% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 9.9531e-03 | 0.0099531 | 0.0099556 | 0.03% |  |
| 18 | step = 3 | 3 | 3 | 0 |  |
| 18 | J = 2.0380e-01 | 0.2038 | 0.20489 | 0.53% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 6.5286e-03 | 0.0065286 | 0.0065362 | 0.12% |  |
| 18 | step = 4 | 4 | 4 | 0 |  |
| 18 | J = 1.8484e-01 | 0.18484 | 0.18454 | 0.16% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 5.9481e-03 | 0.0059481 | 0.0059368 | 0.19% |  |
| 18 | step = 5 | 5 | 5 | 0 |  |
| 18 | J = 1.7224e-01 | 0.17224 | 0.17257 | 0.19% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 5.9589e-03 | 0.0059589 | 0.0059465 | 0.21% |  |
| 18 | step = 6 | 6 | 6 | 0 |  |
| 18 | J = 1.5902e-01 | 0.15902 | 0.1589 | 0.08% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 6.5046e-03 | 0.0065046 | 0.0064813 | 0.36% |  |
| 18 | step = 7 | 7 | 7 | 0 |  |
| 18 | J = 1.4726e-01 | 0.14726 | 0.1474 | 0.10% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 7.5650e-03 | 0.007565 | 0.0075351 | 0.40% |  |
| 18 | step = 8 | 8 | 8 | 0 |  |
| 18 | J = 1.3329e-01 | 0.13329 | 0.13345 | 0.12% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 8.9116e-03 | 0.0089116 | 0.0088354 | 0.86% |  |
| 18 | step = 9 | 9 | 9 | 0 |  |
| 18 | J = 1.1570e-01 | 0.1157 | 0.11612 | 0.36% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 1.0077e-02 | 0.010077 | 0.010048 | 0.29% |  |
| 18 | step = 10 | 10 | 10 | 0 |  |
| 18 | J = 9.7908e-02 | 0.097908 | 0.098225 | 0.32% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 1.0771e-02 | 0.010771 | 0.0108 | 0.27% |  |
| 18 | step = 11 | 11 | 11 | 0 |  |
| 18 | J = 7.7544e-02 | 0.077544 | 0.078475 | 1.20% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 1.0175e-02 | 0.010175 | 0.010186 | 0.11% |  |
| 18 | step = 12 | 12 | 12 | 0 |  |
| 18 | J = 6.2473e-02 | 0.062473 | 0.062044 | 0.69% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 8.5627e-03 | 0.0085627 | 0.0086101 | 0.55% |  |
| 18 | step = 13 | 13 | 13 | 0 |  |
| 18 | J = 5.1949e-02 | 0.051949 | 0.051846 | 0.20% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 9.1905e-03 | 0.0091905 | 0.0091115 | 0.86% |  |
| 18 | step = 14 | 14 | 14 | 0 |  |
| 18 | J = 4.5226e-02 | 0.045226 | 0.043194 | 4.49% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 9.9427e-03 | 0.0099427 | 0.0096989 | 2.45% |  |
| 18 | step = 15 | 15 | 15 | 0 |  |
| 18 | J = 3.7023e-02 | 0.037023 | 0.040386 | 9.08% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 7.7900e-03 | 0.00779 | 0.0073864 | 5.18% |  |
| 18 | step = 16 | 16 | 16 | 0 |  |
| 18 | J = 4.4086e-02 | 0.044086 | 0.043644 | 1.00% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 2.0016e-02 | 0.020016 | 0.020639 | 3.11% |  |
| 18 | step = 17 | 17 | 17 | 0 |  |
| 18 | J = 3.3325e-02 | 0.033325 | 0.032016 | 3.93% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 1.0578e-02 | 0.010578 | 0.010791 | 2.01% |  |
| 18 | step = 18 | 18 | 18 | 0 |  |
| 18 | J = 5.4691e-02 | 0.054691 | 0.060739 | 11.06% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 7.0848e-02 | 0.070848 | 0.076462 | 7.92% |  |
| 18 | step = 19 | 19 | 19 | 0 |  |
| 18 | J = 4.0703e-02 | 0.040703 | 0.044744 | 9.93% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 4.5776e-02 | 0.045776 | 0.045656 | 0.26% |  |
| 18 | step = 20 | 20 | 20 | 0 |  |
| 18 | J = 3.9999e-02 | 0.039999 | 0.045686 | 14.22% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 3.8556e-02 | 0.038556 | 0.044372 | 15.08% |  |
| 18 | step = 21 | 21 | 21 | 0 |  |
| 18 | J = 1.9562e-02 | 0.019562 | 0.019805 | 1.24% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 3.4968e-03 | 0.0034968 | 0.0043161 | 23.43% |  |
| 18 | step = 22 | 22 | 22 | 0 |  |
| 18 | J = 3.2912e-02 | 0.032912 | 0.032754 | 0.48% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 3.0316e-02 | 0.030316 | 0.029618 | 2.30% |  |
| 18 | step = 23 | 23 | 23 | 0 |  |
| 18 | J = 2.6889e-02 | 0.026889 | 0.03204 | 19.16% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 2.1668e-02 | 0.021668 | 0.026541 | 22.49% |  |
| 18 | step = 24 | 24 | 24 | 0 |  |
| 18 | J = 2.1815e-02 | 0.021815 | 0.021776 | 0.18% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 3.9575e-03 | 0.0039575 | 0.0048616 | 22.85% |  |
| 18 | step = 25 | 25 | 25 | 0 |  |
| 18 | J = 2.6270e-02 | 0.02627 | 0.024894 | 5.24% |  |
| 18 | beta = 30.00 | 30 | 30 | 0 |  |
| 18 | grad_norm = 1.5076e-02 | 0.015076 | 0.011679 | 22.53% |  |
| 21 | Text(0.5, 1.0, 'final design') | 0.5 | 0.5 | 0 |  |
| 21 | Text(0.5, 1.0, 'final design') | 1 | 1 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 3 | 0 | 0 |
| 7 | 0 | 0 |
| 10 | 0 | 0 |
| 12 | 0 | 0 |
| 18 | 0 | 0 |
| 18 | 1 | 0 |
| 18 | 2 | 0 |
| 18 | 3 | 0 |
| 18 | 4 | 0 |
| 18 | 5 | 0 |
| 18 | 6 | 0 |
| 18 | 7 | 0 |
| 18 | 8 | 0 |
| 18 | 9 | 0 |
| 18 | 10 | 0 |
| 18 | 11 | 0 |
| 18 | 12 | 0 |
| 18 | 13 | 0 |
| 18 | 14 | 0 |
| 18 | 15 | 0 |
| 18 | 16 | 0 |
| 18 | 17 | 0 |
| 18 | 18 | 0 |
| 18 | 19 | 0 |
| 18 | 20 | 0 |
| 18 | 21 | 0 |
| 18 | 22 | 0 |
| 18 | 23 | 0 |
| 18 | 24 | 0 |
| 19 | 0 | 0.87% |
| 21 | 0 | 0.00% |
| 22 | 0 | 0.37% |
| 24 | 0 | 1.65% |
