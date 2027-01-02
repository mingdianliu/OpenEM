# Symmetry

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Symmetry/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 29 on the reference side, 29 on ours, 1 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 23 on the reference side, 23 on ours |
| Largest pixel difference | 15.14% |

Machine-readable form of everything below: [`data/Symmetry.json`](data/Symmetry.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 7 | 0 | 5.93% |
| 15 | 0 | 8.07% |
| 16 | 0 | 2.28% |
| 17 | 0 | 1.56% |
| 18 | 0 | 2.48% |
| 19 | 0 | 1.72% |
| 21 | 0 | 2.20% |
| 21 | 1 | 1.65% |
| 21 | 2 | 2.42% |
| 21 | 3 | 7.32% |
| 22 | 0 | 1.46% |
| 22 | 1 | 1.96% |
| 22 | 2 | 4.52% |
| 22 | 3 | 2.66% |
| 23 | 0 | 2.39% |
| 23 | 1 | 15.14% |
| 23 | 2 | 7.15% |
| 23 | 3 | 5.86% |
| 24 | 0 | 1.64% |
| 24 | 1 | 1.84% |
| 24 | 2 | 2.14% |
| 24 | 3 | 3.32% |
| 27 | 0 | 8.25% |
