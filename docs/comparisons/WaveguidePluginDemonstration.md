# WaveguidePluginDemonstration

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguidePluginDemonstration/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **close** |
| Reference output | official archived output |
| Cells | 24 on the reference side, 24 on ours, 6 that did not line up |
| Numbers compared | all 32 |
| Largest relative difference | 0.00% |
| Over 5% / over 20% | 0 / 0 |
| Figures | 18 on the reference side, 18 on ours |
| Largest pixel difference | 3.48% |

The mode solves whose numbers are printed run in Tidy3D's local client solver; OpenEM takes no part in them.

Machine-readable form of everything below: [`data/WaveguidePluginDemonstration.json`](data/WaveguidePluginDemonstration.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 4 | Effective indices: [[2.53287852 1.89256577]] | 2.53288 | 2.53288 | 0 |  |
| 4 | Effective indices: [[2.53287852 1.89256577]] | 1.89257 | 1.89257 | 0.00% |  |
| 14 | Solving for resolution = 15 | 15 | 15 | 0 |  |
| 14 | Solving for resolution = 18 | 18 | 18 | 0 |  |
| 14 | Solving for resolution = 21 | 21 | 21 | 0 |  |
| 14 | Solving for resolution = 24 | 24 | 24 | 0 |  |
| 14 | Solving for resolution = 27 | 27 | 27 | 0 |  |
| 14 | Solving for resolution = 30 | 30 | 30 | 0 |  |
| 14 | Solving for resolution = 33 | 33 | 33 | 0 |  |
| 14 | Solving for resolution = 36 | 36 | 36 | 0 |  |
| 14 | Solving for resolution = 39 | 39 | 39 | 0 |  |
| 14 | Solving for resolution = 42 | 42 | 42 | 0 |  |
| 14 | Solving for resolution = 45 | 45 | 45 | 0 |  |
| 17 | Curvature loss: 14.9 dB/cm | 14.9 | 14.9 | 0 |  |
| 18 | Solving for radius = 5.00 | 5 | 5 | 0 |  |
| 18 | Solving for radius = 6.46 | 6.46 | 6.46 | 0 |  |
| 18 | Solving for radius = 8.34 | 8.34 | 8.34 | 0 |  |
| 18 | Solving for radius = 10.77 | 10.77 | 10.77 | 0 |  |
| 18 | Solving for radius = 13.91 | 13.91 | 13.91 | 0 |  |
| 18 | Solving for radius = 17.97 | 17.97 | 17.97 | 0 |  |
| 18 | Solving for radius = 23.21 | 23.21 | 23.21 | 0 |  |
| 18 | Solving for radius = 29.97 | 29.97 | 29.97 | 0 |  |
| 18 | Solving for radius = 38.71 | 38.71 | 38.71 | 0 |  |
| 18 | Solving for radius = 50.00 | 50 | 50 | 0 |  |
| 21 | Effective indices: [[2.58790025 2.55348271 1.98156471 1.85005072]] | 2.5879 | 2.5879 | 0 |  |
| 21 | Effective indices: [[2.58790025 2.55348271 1.98156471 1.85005072]] | 2.55348 | 2.55348 | 0 |  |
| 21 | Effective indices: [[2.58790025 2.55348271 1.98156471 1.85005072]] | 1.98156 | 1.98156 | 0.00% |  |
| 21 | Effective indices: [[2.58790025 2.55348271 1.98156471 1.85005072]] | 1.85005 | 1.85005 | 0.00% |  |
| 21 | Effective mode areas (µm²): [[0.37130773 0.35534603 0.63694388 0.61225581]] | 0.371308 | 0.371308 | 0 |  |
| 21 | Effective mode areas (µm²): [[0.37130773 0.35534603 0.63694388 0.61225581]] | 0.355346 | 0.355346 | 0 |  |
| 21 | Effective mode areas (µm²): [[0.37130773 0.35534603 0.63694388 0.61225581]] | 0.636944 | 0.636944 | 0.00% |  |
| 21 | Effective mode areas (µm²): [[0.37130773 0.35534603 0.63694388 0.61225581]] | 0.612256 | 0.612256 | 0.00% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 2 | 0 | 0 |
| 3 | 0 | 0 |
| 4 | 0 | 0 |
| 5 | 0 | 0 |
| 6 | 0 | 0 |
| 7 | 0 | 0 |
| 8 | 0 | 0 |
| 10 | 0 | 0.01% |
| 11 | 0 | 1.09% |
| 12 | 0 | 0.05% |
| 13 | 0 | 2.92% |
| 15 | 0 | 1.02% |
| 16 | 0 | 0 |
| 19 | 0 | 3.48% |
| 20 | 0 | 0 |
| 21 | 0 | 0 |
| 22 | 0 | 0.01% |
| 23 | 0 | 0 |
