# NanobeamCavity

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/NanobeamCavity/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **close** |
| Reference output | reference rerun |
| Cells | 26 on the reference side, 26 on ours, 3 that did not line up |
| Numbers compared | all 29 |
| Largest relative difference | 90.82% |
| Over 5% / over 20% | 12 / 9 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 0.61% |

Machine-readable form of everything below: [`data/NanobeamCavity.json`](data/NanobeamCavity.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 194125800000000 | 194126700000000 | 0.00% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 77090180 | 93614450 | 21.43% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 7911051 | 6514666 | 17.65% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 63674.8 | 63379.9 | 0.46% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 0.989458 | 0.988851 | 0.06% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 0.00361 | 0.003493 | 3.24% |  |
| 15 | 1.941258e+14  1544.32022 | 194125800000000 | 194126700000000 | 0.00% |  |
| 15 | 1.941258e+14  1544.32022 | 1544.32 | 1544.31 | 0.00% |  |
| 17 | Mode volume: 0.38 (lambda/n)^3 | 0.38 | 0.39 | 2.63% |  |
| 17 | Mode volume: 0.38 (lambda/n)^3 | 3 | 3 | 0 |  |
| 19 | Mode volume: 0.37 (lambda/n)^3 | 0.37 | 0.38 | 2.70% |  |
| 19 | Mode volume: 0.37 (lambda/n)^3 | 3 | 3 | 0 |  |
| 23 | Mode volume: 0.35 (lambda/n)^3 | 0.35 | 0.35 | 0 |  |
| 23 | Mode volume: 0.35 (lambda/n)^3 | 3 | 3 | 0 |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 194161200000000 | 194157400000000 | 0.00% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 163526600 | 176114800 | 7.70% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 3730129 | 3463442 | 7.15% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 18818 | 18698.2 | 0.64% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | -2.81639 | -2.81335 | 0.11% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 9.8e-05 | 0.000187 | 90.82% |  |
| 23 | 1.941612e+14  1544.038947 | 194161200000000 | 194157400000000 | 0.00% |  |
| 23 | 1.941612e+14  1544.038947 | 1544.04 | 1544.07 | 0.00% |  |
| 25 | Q x = 2.69 MM | 2.69 | 1.82 | 32.34% |  |
| 25 | Q -x = 81.60 MM | 81.6 | 57.39 | 29.67% |  |
| 25 | Q y = 16.45 MM | 16.45 | 13.03 | 20.79% |  |
| 25 | Q -y = 16.45 MM | 16.45 | 12.56 | 23.65% |  |
| 25 | Q z = 18.06 MM | 18.06 | 14.21 | 21.32% |  |
| 25 | Q -z = 18.06 MM | 18.06 | 14.17 | 21.54% |  |
| 25 | Q total Q = 1.62 MM | 1.62 | 1.16 | 28.40% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 6 | 0 | 0 |
| 6 | 1 | 0 |
| 6 | 2 | 0 |
| 10 | 0 | 0 |
| 13 | 0 | 0.61% |
| 20 | 0 | 0 |
| 22 | 0 | 0.61% |
