# Autograd18TopologyBend

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd18TopologyBend/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Inverse Design |
| Verdict | **trajectory divergence** |
| Reference output | official archived output |
| Cells | 21 on the reference side, 21 on ours, 0 that did not line up |
| Numbers compared | all 100 |
| Largest relative difference | 159.43% |
| Over 5% / over 20% | 21 / 8 |
| Figures | 32 on the reference side, 32 on ours |
| Largest pixel difference | 1.04% |

Machine-readable form of everything below: [`data/Autograd18TopologyBend.json`](data/Autograd18TopologyBend.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 13 | step = 1 | 1 | 1 | 0 |  |
| 13 | beta = 5.00 | 5 | 5 | 0 |  |
| 13 | J = -9.8748e-01 | -0.98748 | -0.9874 | 0.01% |  |
| 13 | grad_norm = 1.1811e-02 | 0.011811 | 0.011837 | 0.22% |  |
| 13 | step = 2 | 2 | 2 | 0 |  |
| 13 | beta = 5.62 | 5.62 | 5.62 | 0 |  |
| 13 | J = -1.7849e-01 | -0.17849 | -0.18158 | 1.73% |  |
| 13 | grad_norm = 1.2433e-02 | 0.012433 | 0.012549 | 0.93% |  |
| 13 | step = 3 | 3 | 3 | 0 |  |
| 13 | beta = 6.25 | 6.25 | 6.25 | 0 |  |
| 13 | J = 1.0090e-02 | 0.01009 | 0.012044 | 19.37% |  |
| 13 | grad_norm = 1.3535e-02 | 0.013535 | 0.013821 | 2.11% |  |
| 13 | step = 4 | 4 | 4 | 0 |  |
| 13 | beta = 6.88 | 6.88 | 6.88 | 0 |  |
| 13 | J = 1.8153e-01 | 0.18153 | 0.20622 | 13.60% |  |
| 13 | grad_norm = 1.4126e-02 | 0.014126 | 0.014767 | 4.54% |  |
| 13 | step = 5 | 5 | 5 | 0 |  |
| 13 | beta = 7.50 | 7.5 | 7.5 | 0 |  |
| 13 | J = 3.0211e-01 | 0.30211 | 0.34395 | 13.85% |  |
| 13 | grad_norm = 1.7756e-02 | 0.017756 | 0.017088 | 3.76% |  |
| 13 | step = 6 | 6 | 6 | 0 |  |
| 13 | beta = 8.12 | 8.12 | 8.12 | 0 |  |
| 13 | J = 4.0307e-01 | 0.40307 | 0.41999 | 4.20% |  |
| 13 | grad_norm = 1.5350e-02 | 0.01535 | 0.013613 | 11.32% |  |
| 13 | step = 7 | 7 | 7 | 0 |  |
| 13 | beta = 8.75 | 8.75 | 8.75 | 0 |  |
| 13 | J = 4.7209e-01 | 0.47209 | 0.47779 | 1.21% |  |
| 13 | grad_norm = 1.4658e-02 | 0.014658 | 0.011791 | 19.56% |  |
| 13 | step = 8 | 8 | 8 | 0 |  |
| 13 | beta = 9.38 | 9.38 | 9.38 | 0 |  |
| 13 | J = 5.4106e-01 | 0.54106 | 0.53032 | 1.98% |  |
| 13 | grad_norm = 1.0828e-02 | 0.010828 | 0.0095218 | 12.06% |  |
| 13 | step = 9 | 9 | 9 | 0 |  |
| 13 | beta = 10.00 | 10 | 10 | 0 |  |
| 13 | J = 5.7739e-01 | 0.57739 | 0.56666 | 1.86% |  |
| 13 | grad_norm = 1.2721e-02 | 0.012721 | 0.012448 | 2.15% |  |
| 13 | step = 10 | 10 | 10 | 0 |  |
| 13 | beta = 10.62 | 10.62 | 10.62 | 0 |  |
| 13 | J = 6.1888e-01 | 0.61888 | 0.60019 | 3.02% |  |
| 13 | grad_norm = 9.5648e-03 | 0.0095648 | 0.010504 | 9.82% |  |
| 13 | step = 11 | 11 | 11 | 0 |  |
| 13 | beta = 11.25 | 11.25 | 11.25 | 0 |  |
| 13 | J = 6.4623e-01 | 0.64623 | 0.6343 | 1.85% |  |
| 13 | grad_norm = 6.8398e-03 | 0.0068398 | 0.0073659 | 7.69% |  |
| 13 | step = 12 | 12 | 12 | 0 |  |
| 13 | beta = 11.88 | 11.88 | 11.88 | 0 |  |
| 13 | J = 6.5977e-01 | 0.65977 | 0.65817 | 0.24% |  |
| 13 | grad_norm = 7.1572e-03 | 0.0071572 | 0.0067224 | 6.08% |  |
| 13 | step = 13 | 13 | 13 | 0 |  |
| 13 | beta = 12.50 | 12.5 | 12.5 | 0 |  |
| 13 | J = 6.7336e-01 | 0.67336 | 0.67411 | 0.11% |  |
| 13 | grad_norm = 4.9686e-03 | 0.0049686 | 0.0046025 | 7.37% |  |
| 13 | step = 14 | 14 | 14 | 0 |  |
| 13 | beta = 13.12 | 13.12 | 13.12 | 0 |  |
| 13 | J = 6.8527e-01 | 0.68527 | 0.6851 | 0.02% |  |
| 13 | grad_norm = 4.6140e-03 | 0.004614 | 0.0046626 | 1.05% |  |
| 13 | step = 15 | 15 | 15 | 0 |  |
| 13 | beta = 13.75 | 13.75 | 13.75 | 0 |  |
| 13 | J = 6.9623e-01 | 0.69623 | 0.69692 | 0.10% |  |
| 13 | grad_norm = 5.1576e-03 | 0.0051576 | 0.0039582 | 23.26% |  |
| 13 | step = 16 | 16 | 16 | 0 |  |
| 13 | beta = 14.38 | 14.38 | 14.38 | 0 |  |
| 13 | J = 7.0596e-01 | 0.70596 | 0.7049 | 0.15% |  |
| 13 | grad_norm = 6.1804e-03 | 0.0061804 | 0.0051295 | 17.00% |  |
| 13 | step = 17 | 17 | 17 | 0 |  |
| 13 | beta = 15.00 | 15 | 15 | 0 |  |
| 13 | J = 7.1413e-01 | 0.71413 | 0.71504 | 0.13% |  |
| 13 | grad_norm = 5.7893e-03 | 0.0057893 | 0.004116 | 28.90% |  |
| 13 | step = 18 | 18 | 18 | 0 |  |
| 13 | beta = 15.62 | 15.62 | 15.62 | 0 |  |
| 13 | J = 7.2290e-01 | 0.7229 | 0.72311 | 0.03% |  |
| 13 | grad_norm = 4.6860e-03 | 0.004686 | 0.0051556 | 10.02% |  |
| 13 | step = 19 | 19 | 19 | 0 |  |
| 13 | beta = 16.25 | 16.25 | 16.25 | 0 |  |
| 13 | J = 7.2951e-01 | 0.72951 | 0.72876 | 0.10% |  |
| 13 | grad_norm = 4.7624e-03 | 0.0047624 | 0.0068669 | 44.19% |  |
| 13 | step = 20 | 20 | 20 | 0 |  |
| 13 | beta = 16.88 | 16.88 | 16.88 | 0 |  |
| 13 | J = 7.3623e-01 | 0.73623 | 0.73074 | 0.75% |  |
| 13 | grad_norm = 3.3963e-03 | 0.0033963 | 0.0084989 | 150.24% |  |
| 13 | step = 21 | 21 | 21 | 0 |  |
| 13 | beta = 17.50 | 17.5 | 17.5 | 0 |  |
| 13 | J = 7.4142e-01 | 0.74142 | 0.73927 | 0.29% |  |
| 13 | grad_norm = 2.8210e-03 | 0.002821 | 0.0073185 | 159.43% |  |
| 13 | step = 22 | 22 | 22 | 0 |  |
| 13 | beta = 18.12 | 18.12 | 18.12 | 0 |  |
| 13 | J = 7.4584e-01 | 0.74584 | 0.74378 | 0.28% |  |
| 13 | grad_norm = 3.0746e-03 | 0.0030746 | 0.006098 | 98.33% |  |
| 13 | step = 23 | 23 | 23 | 0 |  |
| 13 | beta = 18.75 | 18.75 | 18.75 | 0 |  |
| 13 | J = 7.4950e-01 | 0.7495 | 0.74973 | 0.03% |  |
| 13 | grad_norm = 3.4878e-03 | 0.0034878 | 0.0030911 | 11.37% |  |
| 13 | step = 24 | 24 | 24 | 0 |  |
| 13 | beta = 19.38 | 19.38 | 19.38 | 0 |  |
| 13 | J = 7.5294e-01 | 0.75294 | 0.75156 | 0.18% |  |
| 13 | grad_norm = 2.5567e-03 | 0.0025567 | 0.0049684 | 94.33% |  |
| 13 | step = 25 | 25 | 25 | 0 |  |
| 13 | beta = 20.00 | 20 | 20 | 0 |  |
| 13 | J = 7.5589e-01 | 0.75589 | 0.75613 | 0.03% |  |
| 13 | grad_norm = 2.9656e-03 | 0.0029656 | 0.0041139 | 38.72% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 3 | 0 | 0 |
| 6 | 0 | 0 |
| 8 | 0 | 0.06% |
| 13 | 0 | 0 |
| 13 | 1 | 0.01% |
| 13 | 2 | 0.07% |
| 13 | 3 | 0.20% |
| 13 | 4 | 0.27% |
| 13 | 5 | 0.34% |
| 13 | 6 | 0.46% |
| 13 | 7 | 0.45% |
| 13 | 8 | 0.55% |
| 13 | 9 | 0.50% |
| 13 | 10 | 0.46% |
| 13 | 11 | 0.47% |
| 13 | 12 | 0.42% |
| 13 | 13 | 0.43% |
| 13 | 14 | 0.38% |
| 13 | 15 | 0.37% |
| 13 | 16 | 0.41% |
| 13 | 17 | 0.38% |
| 13 | 18 | 0.40% |
| 13 | 19 | 0.41% |
| 13 | 20 | 0.38% |
| 13 | 21 | 0.37% |
| 13 | 22 | 0.37% |
| 13 | 23 | 0.37% |
| 13 | 24 | 0.35% |
| 14 | 0 | 0.51% |
| 15 | 0 | 0.64% |
| 17 | 0 | 0.66% |
| 18 | 0 | 1.04% |
