# NanobeamCavity

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/NanobeamCavity/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **close** |
| Reference output | reference rerun |
| Cells | 26 on the reference side, 26 on ours, 3 that did not line up |
| Numbers compared | all 29 |
| Largest relative difference | 233.67% |
| Over 5% / over 20% | 10 / 7 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 0.56% |

Machine-readable form of everything below: [`data/NanobeamCavity.json`](data/NanobeamCavity.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 194125800000000 | 194124800000000 | 0.00% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 77090180 | 103054300 | 33.68% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 7911051 | 5917862 | 25.19% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 63674.8 | 63435.3 | 0.38% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 0.989458 | 0.990323 | 0.09% |  |
| 15 | 1.941258e+14  7.709018e+07  7.911051e+06  63674.827463  0.989458  0.00361 | 0.00361 | 0.003723 | 3.13% |  |
| 15 | 1.941258e+14  1544.32022 | 194125800000000 | 194124800000000 | 0.00% |  |
| 15 | 1.941258e+14  1544.32022 | 1544.32 | 1544.33 | 0.00% |  |
| 17 | Mode volume: 0.38 (lambda/n)^3 | 0.38 | 0.39 | 2.63% |  |
| 17 | Mode volume: 0.38 (lambda/n)^3 | 3 | 3 | 0 |  |
| 19 | Mode volume: 0.37 (lambda/n)^3 | 0.37 | 0.38 | 2.70% |  |
| 19 | Mode volume: 0.37 (lambda/n)^3 | 3 | 3 | 0 |  |
| 23 | Mode volume: 0.35 (lambda/n)^3 | 0.35 | 0.35 | 0 |  |
| 23 | Mode volume: 0.35 (lambda/n)^3 | 3 | 3 | 0 |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 194161200000000 | 194152900000000 | 0.00% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 163526600 | 165924700 | 1.47% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 3730129 | 3676061 | 1.45% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 18818 | 18682.7 | 0.72% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | -2.81639 | -2.80979 | 0.23% |  |
| 23 | 1.941612e+14  1.635266e+08  3.730129e+06  18817.985879 -2.816392  0.000098 | 9.8e-05 | 0.000327 | 233.67% |  |
| 23 | 1.941612e+14  1544.038947 | 194161200000000 | 194152900000000 | 0.00% |  |
| 23 | 1.941612e+14  1544.038947 | 1544.04 | 1544.1 | 0.00% |  |
| 25 | Q x = 2.69 MM | 2.69 | 2.02 | 24.91% |  |
| 25 | Q -x = 81.60 MM | 81.6 | 65.47 | 19.77% |  |
| 25 | Q y = 16.45 MM | 16.45 | 12.87 | 21.76% |  |
| 25 | Q -y = 16.45 MM | 16.45 | 12.87 | 21.76% |  |
| 25 | Q z = 18.06 MM | 18.06 | 14.56 | 19.38% |  |
| 25 | Q -z = 18.06 MM | 18.06 | 14.56 | 19.38% |  |
| 25 | Q total Q = 1.62 MM | 1.62 | 1.24 | 23.46% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 6 | 0 | 0 |
| 6 | 1 | 0 |
| 6 | 2 | 0 |
| 10 | 0 | 0 |
| 13 | 0 | 0.50% |
| 20 | 0 | 0 |
| 22 | 0 | 0.56% |
