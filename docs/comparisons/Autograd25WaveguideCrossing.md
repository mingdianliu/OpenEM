# Autograd25WaveguideCrossing

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Autograd25WaveguideCrossing/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Inverse Design |
| Verdict | **trajectory divergence** |
| Reference output | official archived output |
| Cells | 21 on the reference side, 21 on ours, 1 that did not line up |
| Numbers compared | all 79 |
| Largest relative difference | 97.25% |
| Over 5% / over 20% | 25 / 20 |
| Figures | 33 on the reference side, 33 on ours |
| Largest pixel difference | 11.28% |

Machine-readable form of everything below: [`data/Autograd25WaveguideCrossing.json`](data/Autograd25WaveguideCrossing.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 1 | floor_radius=15 | 15 | 15 | 0 |  |
| 1 | discrete_radius=15 | 15 | 15 | 0 |  |
| 1 | discrete_num_pixels=300 | 300 | 300 | 0 |  |
| 11 | Initial transmission at center wavelength: 0.7747789256088472 | 0.774779 | 0.77719 | 0.31% |  |
| 14 | step = 1 | 1 | 1 | 0 |  |
| 14 | J = 7.7478e-01 | 0.77478 | 0.77719 | 0.31% |  |
| 14 | grad_norm = 2.3355e-03 | 0.0023355 | 0.00256 | 9.61% |  |
| 14 | step = 2 | 2 | 2 | 0 |  |
| 14 | J = 7.9722e-01 | 0.79722 | 0.80086 | 0.46% |  |
| 14 | grad_norm = 5.1836e-03 | 0.0051836 | 0.0066412 | 28.12% |  |
| 14 | step = 3 | 3 | 3 | 0 |  |
| 14 | J = 8.1713e-01 | 0.81713 | 0.8167 | 0.05% |  |
| 14 | grad_norm = 4.7390e-03 | 0.004739 | 0.0035619 | 24.84% |  |
| 14 | step = 4 | 4 | 4 | 0 |  |
| 14 | J = 8.3984e-01 | 0.83984 | 0.8269 | 1.54% |  |
| 14 | grad_norm = 6.0274e-03 | 0.0060274 | 0.0046444 | 22.95% |  |
| 14 | step = 5 | 5 | 5 | 0 |  |
| 14 | J = 8.6152e-01 | 0.86152 | 0.84347 | 2.10% |  |
| 14 | grad_norm = 6.1428e-03 | 0.0061428 | 0.0046955 | 23.56% |  |
| 14 | step = 6 | 6 | 6 | 0 |  |
| 14 | J = 8.8062e-01 | 0.88062 | 0.85977 | 2.37% |  |
| 14 | grad_norm = 4.7030e-03 | 0.004703 | 0.0057239 | 21.71% |  |
| 14 | step = 7 | 7 | 7 | 0 |  |
| 14 | J = 8.7419e-01 | 0.87419 | 0.84642 | 3.18% |  |
| 14 | grad_norm = 3.4181e-02 | 0.034181 | 0.016561 | 51.55% |  |
| 14 | step = 8 | 8 | 8 | 0 |  |
| 14 | J = 8.9761e-01 | 0.89761 | 0.88316 | 1.61% |  |
| 14 | grad_norm = 3.7202e-03 | 0.0037202 | 0.003387 | 8.96% |  |
| 14 | step = 9 | 9 | 9 | 0 |  |
| 14 | J = 8.9889e-01 | 0.89889 | 0.88821 | 1.19% |  |
| 14 | grad_norm = 4.7613e-03 | 0.0047613 | 0.0057066 | 19.85% |  |
| 14 | step = 10 | 10 | 10 | 0 |  |
| 14 | J = 9.0241e-01 | 0.90241 | 0.89509 | 0.81% |  |
| 14 | grad_norm = 4.4704e-03 | 0.0044704 | 0.0088179 | 97.25% |  |
| 14 | step = 11 | 11 | 11 | 0 |  |
| 14 | J = 9.0740e-01 | 0.9074 | 0.90591 | 0.16% |  |
| 14 | grad_norm = 4.6739e-03 | 0.0046739 | 0.0038941 | 16.68% |  |
| 14 | step = 12 | 12 | 12 | 0 |  |
| 14 | J = 9.1445e-01 | 0.91445 | 0.91045 | 0.44% |  |
| 14 | grad_norm = 3.9454e-03 | 0.0039454 | 0.0022385 | 43.26% |  |
| 14 | step = 13 | 13 | 13 | 0 |  |
| 14 | J = 9.2114e-01 | 0.92114 | 0.91528 | 0.64% |  |
| 14 | grad_norm = 3.6759e-03 | 0.0036759 | 0.002735 | 25.60% |  |
| 14 | step = 14 | 14 | 14 | 0 |  |
| 14 | J = 9.2644e-01 | 0.92644 | 0.91905 | 0.80% |  |
| 14 | grad_norm = 5.5271e-03 | 0.0055271 | 0.0023115 | 58.18% |  |
| 14 | step = 15 | 15 | 15 | 0 |  |
| 14 | J = 9.2947e-01 | 0.92947 | 0.92248 | 0.75% |  |
| 14 | grad_norm = 3.0017e-03 | 0.0030017 | 0.0018887 | 37.08% |  |
| 14 | step = 16 | 16 | 16 | 0 |  |
| 14 | J = 9.3158e-01 | 0.93158 | 0.92477 | 0.73% |  |
| 14 | grad_norm = 3.3266e-03 | 0.0033266 | 0.0021085 | 36.62% |  |
| 14 | step = 17 | 17 | 17 | 0 |  |
| 14 | J = 9.3527e-01 | 0.93527 | 0.92821 | 0.75% |  |
| 14 | grad_norm = 2.3057e-03 | 0.0023057 | 0.0019382 | 15.94% |  |
| 14 | step = 18 | 18 | 18 | 0 |  |
| 14 | J = 9.3906e-01 | 0.93906 | 0.931 | 0.86% |  |
| 14 | grad_norm = 1.7436e-03 | 0.0017436 | 0.0023594 | 35.32% |  |
| 14 | step = 19 | 19 | 19 | 0 |  |
| 14 | J = 9.3952e-01 | 0.93952 | 0.93501 | 0.48% |  |
| 14 | grad_norm = 5.8448e-03 | 0.0058448 | 0.0016496 | 71.78% |  |
| 14 | step = 20 | 20 | 20 | 0 |  |
| 14 | J = 9.3894e-01 | 0.93894 | 0.93814 | 0.09% |  |
| 14 | grad_norm = 7.6984e-03 | 0.0076984 | 0.0027341 | 64.48% |  |
| 14 | step = 21 | 21 | 21 | 0 |  |
| 14 | J = 9.4332e-01 | 0.94332 | 0.9406 | 0.29% |  |
| 14 | grad_norm = 3.7946e-03 | 0.0037946 | 0.0023431 | 38.25% |  |
| 14 | step = 22 | 22 | 22 | 0 |  |
| 14 | J = 9.4567e-01 | 0.94567 | 0.94253 | 0.33% |  |
| 14 | grad_norm = 2.9461e-03 | 0.0029461 | 0.0019094 | 35.19% |  |
| 14 | step = 23 | 23 | 23 | 0 |  |
| 14 | J = 9.4783e-01 | 0.94783 | 0.94524 | 0.27% |  |
| 14 | grad_norm = 2.7046e-03 | 0.0027046 | 0.0014729 | 45.54% |  |
| 14 | step = 24 | 24 | 24 | 0 |  |
| 14 | J = 9.4879e-01 | 0.94879 | 0.94608 | 0.29% |  |
| 14 | grad_norm = 2.6637e-03 | 0.0026637 | 0.0036686 | 37.73% |  |
| 14 | step = 25 | 25 | 25 | 0 |  |
| 14 | J = 9.4947e-01 | 0.94947 | 0.94901 | 0.05% |  |
| 14 | grad_norm = 2.5249e-03 | 0.0025249 | 0.0015573 | 38.32% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 3 | 0 | 0 |
| 7 | 0 | 0 |
| 9 | 0 | 0.20% |
| 11 | 0 | 3.78% |
| 14 | 0 | 0 |
| 14 | 1 | 0.07% |
| 14 | 2 | 0.14% |
| 14 | 3 | 0.19% |
| 14 | 4 | 0.25% |
| 14 | 5 | 0.29% |
| 14 | 6 | 0.35% |
| 14 | 7 | 0.34% |
| 14 | 8 | 0.35% |
| 14 | 9 | 0.35% |
| 14 | 10 | 0.36% |
| 14 | 11 | 0.34% |
| 14 | 12 | 0.36% |
| 14 | 13 | 0.38% |
| 14 | 14 | 0.42% |
| 14 | 15 | 0.41% |
| 14 | 16 | 0.44% |
| 14 | 17 | 0.49% |
| 14 | 18 | 0.50% |
| 14 | 19 | 0.47% |
| 14 | 20 | 0.51% |
| 14 | 21 | 0.55% |
| 14 | 22 | 0.59% |
| 14 | 23 | 0.59% |
| 14 | 24 | 0.58% |
| 15 | 0 | 1.97% |
| 16 | 0 | 1.11% |
| 18 | 0 | 1.70% |
| 19 | 0 | 11.28% |
