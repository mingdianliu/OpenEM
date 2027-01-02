# Autograd16BilayerCoupler

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd16BilayerCoupler/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Inverse Design |
| Verdict | **trajectory divergence** |
| Reference output | official archived output |
| Cells | 26 on the reference side, 26 on ours, 5 that did not line up |
| Numbers compared | all 96 |
| Largest relative difference | 58.41% |
| Over 5% / over 20% | 24 / 8 |
| Figures | 37 on the reference side, 37 on ours |
| Largest pixel difference | 12.95% |

Machine-readable form of everything below: [`data/Autograd16BilayerCoupler.json`](data/Autograd16BilayerCoupler.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 8 | Effective index of computed modes:  [[2.70037873 2.18933548 1.81996644]] | 2.70038 | 2.70038 | 0.00% |  |
| 8 | Effective index of computed modes:  [[2.70037873 2.18933548 1.81996644]] | 2.18934 | 2.18936 | 0.00% |  |
| 8 | Effective index of computed modes:  [[2.70037873 2.18933548 1.81996644]] | 1.81997 | 1.81993 | 0.00% |  |
| 18 | objective function value = -0.8573045319173542 | -0.857305 | -0.857343 | 0.00% |  |
| 19 | step = 1 | 1 | 1 | 0 |  |
| 19 | objective = -8.5730e-01 | -0.8573 | -0.85734 | 0.00% |  |
| 19 | grad_norm = 2.7646e-03 | 0.0027646 | 0.0027016 | 2.28% |  |
| 19 | step = 2 | 2 | 2 | 0 |  |
| 19 | objective = -7.0935e-02 | -0.070935 | -0.09055 | 27.65% |  |
| 19 | grad_norm = 1.7276e-02 | 0.017276 | 0.015841 | 8.31% |  |
| 19 | step = 3 | 3 | 3 | 0 |  |
| 19 | objective = 1.9784e-01 | 0.19784 | 0.1864 | 5.78% |  |
| 19 | grad_norm = 2.5687e-02 | 0.025687 | 0.022971 | 10.57% |  |
| 19 | step = 4 | 4 | 4 | 0 |  |
| 19 | objective = 4.1115e-01 | 0.41115 | 0.39625 | 3.62% |  |
| 19 | grad_norm = 2.7394e-02 | 0.027394 | 0.025983 | 5.15% |  |
| 19 | step = 5 | 5 | 5 | 0 |  |
| 19 | objective = 4.7146e-01 | 0.47146 | 0.46005 | 2.42% |  |
| 19 | grad_norm = 2.4444e-02 | 0.024444 | 0.023341 | 4.51% |  |
| 19 | step = 6 | 6 | 6 | 0 |  |
| 19 | objective = 5.4747e-01 | 0.54747 | 0.53477 | 2.32% |  |
| 19 | grad_norm = 1.8427e-02 | 0.018427 | 0.019044 | 3.35% |  |
| 19 | step = 7 | 7 | 7 | 0 |  |
| 19 | objective = 6.0636e-01 | 0.60636 | 0.59946 | 1.14% |  |
| 19 | grad_norm = 1.4281e-02 | 0.014281 | 0.011793 | 17.42% |  |
| 19 | step = 8 | 8 | 8 | 0 |  |
| 19 | objective = 6.3903e-01 | 0.63903 | 0.63403 | 0.78% |  |
| 19 | grad_norm = 1.6747e-02 | 0.016747 | 0.01568 | 6.37% |  |
| 19 | step = 9 | 9 | 9 | 0 |  |
| 19 | objective = 6.8609e-01 | 0.68609 | 0.67089 | 2.22% |  |
| 19 | grad_norm = 1.6021e-02 | 0.016021 | 0.015565 | 2.85% |  |
| 19 | step = 10 | 10 | 10 | 0 |  |
| 19 | objective = 7.2037e-01 | 0.72037 | 0.71229 | 1.12% |  |
| 19 | grad_norm = 1.0072e-02 | 0.010072 | 0.010022 | 0.50% |  |
| 19 | step = 11 | 11 | 11 | 0 |  |
| 19 | objective = 7.3898e-01 | 0.73898 | 0.73941 | 0.06% |  |
| 19 | grad_norm = 1.2367e-02 | 0.012367 | 0.0096359 | 22.08% |  |
| 19 | step = 12 | 12 | 12 | 0 |  |
| 19 | objective = 7.6888e-01 | 0.76888 | 0.75963 | 1.20% |  |
| 19 | grad_norm = 7.8178e-03 | 0.0078178 | 0.01197 | 53.11% |  |
| 19 | step = 13 | 13 | 13 | 0 |  |
| 19 | objective = 7.9041e-01 | 0.79041 | 0.78709 | 0.42% |  |
| 19 | grad_norm = 9.0470e-03 | 0.009047 | 0.008748 | 3.30% |  |
| 19 | step = 14 | 14 | 14 | 0 |  |
| 19 | objective = 8.0788e-01 | 0.80788 | 0.81012 | 0.28% |  |
| 19 | grad_norm = 8.4449e-03 | 0.0084449 | 0.0075314 | 10.82% |  |
| 19 | step = 15 | 15 | 15 | 0 |  |
| 19 | objective = 8.2130e-01 | 0.8213 | 0.82516 | 0.47% |  |
| 19 | grad_norm = 7.3545e-03 | 0.0073545 | 0.00842 | 14.49% |  |
| 19 | step = 16 | 16 | 16 | 0 |  |
| 19 | objective = 8.3541e-01 | 0.83541 | 0.83936 | 0.47% |  |
| 19 | grad_norm = 8.2459e-03 | 0.0082459 | 0.006565 | 20.38% |  |
| 19 | step = 17 | 17 | 17 | 0 |  |
| 19 | objective = 8.5142e-01 | 0.85142 | 0.85087 | 0.06% |  |
| 19 | grad_norm = 6.3082e-03 | 0.0063082 | 0.0066399 | 5.26% |  |
| 19 | step = 18 | 18 | 18 | 0 |  |
| 19 | objective = 8.6365e-01 | 0.86365 | 0.86554 | 0.22% |  |
| 19 | grad_norm = 5.7417e-03 | 0.0057417 | 0.0047599 | 17.10% |  |
| 19 | step = 19 | 19 | 19 | 0 |  |
| 19 | objective = 8.7403e-01 | 0.87403 | 0.87567 | 0.19% |  |
| 19 | grad_norm = 6.1316e-03 | 0.0061316 | 0.0060139 | 1.92% |  |
| 19 | step = 20 | 20 | 20 | 0 |  |
| 19 | objective = 8.8415e-01 | 0.88415 | 0.88552 | 0.15% |  |
| 19 | grad_norm = 4.9958e-03 | 0.0049958 | 0.0048199 | 3.52% |  |
| 19 | step = 21 | 21 | 21 | 0 |  |
| 19 | objective = 8.9300e-01 | 0.893 | 0.89298 | 0.00% |  |
| 19 | grad_norm = 4.6502e-03 | 0.0046502 | 0.0060836 | 30.82% |  |
| 19 | step = 22 | 22 | 22 | 0 |  |
| 19 | objective = 9.0172e-01 | 0.90172 | 0.90015 | 0.17% |  |
| 19 | grad_norm = 4.4607e-03 | 0.0044607 | 0.0050142 | 12.41% |  |
| 19 | step = 23 | 23 | 23 | 0 |  |
| 19 | objective = 9.0994e-01 | 0.90994 | 0.90665 | 0.36% |  |
| 19 | grad_norm = 3.9034e-03 | 0.0039034 | 0.0061834 | 58.41% |  |
| 19 | step = 24 | 24 | 24 | 0 |  |
| 19 | objective = 9.1736e-01 | 0.91736 | 0.91356 | 0.41% |  |
| 19 | grad_norm = 4.2583e-03 | 0.0042583 | 0.0038085 | 10.56% |  |
| 19 | step = 25 | 25 | 25 | 0 |  |
| 19 | objective = 9.2464e-01 | 0.92464 | 0.91914 | 0.59% |  |
| 19 | grad_norm = 3.9619e-03 | 0.0039619 | 0.0053232 | 34.36% |  |
| 19 | step = 26 | 26 | 26 | 0 |  |
| 19 | objective = 9.3161e-01 | 0.93161 | 0.92511 | 0.70% |  |
| 19 | grad_norm = 4.1826e-03 | 0.0041826 | 0.0031674 | 24.27% |  |
| 19 | step = 27 | 27 | 27 | 0 |  |
| 19 | objective = 9.3748e-01 | 0.93748 | 0.9297 | 0.83% |  |
| 19 | grad_norm = 4.7450e-03 | 0.004745 | 0.0049646 | 4.63% |  |
| 19 | step = 28 | 28 | 28 | 0 |  |
| 19 | objective = 9.4364e-01 | 0.94364 | 0.93585 | 0.83% |  |
| 19 | grad_norm = 3.6218e-03 | 0.0036218 | 0.0031061 | 14.24% |  |
| 19 | step = 29 | 29 | 29 | 0 |  |
| 19 | objective = 9.4776e-01 | 0.94776 | 0.94021 | 0.80% |  |
| 19 | grad_norm = 3.9977e-03 | 0.0039977 | 0.0044385 | 11.03% |  |
| 19 | step = 30 | 30 | 30 | 0 |  |
| 19 | objective = 9.5310e-01 | 0.9531 | 0.94494 | 0.86% |  |
| 19 | grad_norm = 4.0515e-03 | 0.0040515 | 0.003456 | 14.70% |  |
| 24 | final penalty (Si) = 0.110 | 0.11 | 0.105 | 4.55% |  |
| 24 | final penalty (SiN) = 0.022 | 0.022 | 0.02 | 9.09% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 6 | 0 | 0 |
| 8 | 0 | 12.95% |
| 11 | 0 | 0 |
| 13 | 0 | 0.41% |
| 18 | 0 | 0.22% |
| 19 | 0 | 0 |
| 19 | 1 | 1.04% |
| 19 | 2 | 2.22% |
| 19 | 3 | 3.49% |
| 19 | 4 | 4.62% |
| 19 | 5 | 5.22% |
| 19 | 6 | 5.64% |
| 19 | 7 | 6.07% |
| 19 | 8 | 6.70% |
| 19 | 9 | 7.00% |
| 19 | 10 | 7.32% |
| 19 | 11 | 7.64% |
| 19 | 12 | 7.97% |
| 19 | 13 | 8.21% |
| 19 | 14 | 8.58% |
| 19 | 15 | 8.95% |
| 19 | 16 | 9.17% |
| 19 | 17 | 9.36% |
| 19 | 18 | 9.66% |
| 19 | 19 | 10.05% |
| 19 | 20 | 10.26% |
| 19 | 21 | 10.51% |
| 19 | 22 | 10.59% |
| 19 | 23 | 10.61% |
| 19 | 24 | 10.73% |
| 19 | 25 | 10.84% |
| 19 | 26 | 11.07% |
| 19 | 27 | 11.27% |
| 19 | 28 | 11.46% |
| 19 | 29 | 11.64% |
| 21 | 0 | 0.98% |
| 23 | 0 | 4.52% |
