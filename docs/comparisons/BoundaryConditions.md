# BoundaryConditions

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/BoundaryConditions/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | official archived output |
| Cells | 17 on the reference side, 17 on ours, 2 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 14 on the reference side, 14 on ours |
| Largest pixel difference | 28.07% |

Machine-readable form of everything below: [`data/BoundaryConditions.json`](data/BoundaryConditions.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 3 | 0 | 0 |
| 4 | 0 | 0 |
| 5 | 0 | 0 |
| 6 | 0 | 0 |
| 8 | 0 | 0 |
| 10 | 0 | 0.62% |
| 11 | 0 | 0 |
| 13 | 0 | 14.00% |
| 13 | 1 | 15.38% |
| 13 | 2 | 28.07% |
| 14 | 0 | 0 |
| 16 | 0 | 0.62% |
| 16 | 1 | 0.55% |
| 16 | 2 | 0.34% |
