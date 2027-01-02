# 90OpticalHybrid

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/90OpticalHybrid/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 23 on the reference side, 23 on ours, 1 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 10 on the reference side, 10 on ours |
| Largest pixel difference | 1.13% |

Machine-readable form of everything below: [`data/90OpticalHybrid.json`](data/90OpticalHybrid.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 6 | 0 | 0 |
| 8 | 0 | 0.00% |
| 9 | 0 | 1.13% |
| 10 | 0 | 0.55% |
| 14 | 0 | 0 |
| 16 | 0 | 0.01% |
| 18 | 0 | 0.44% |
| 19 | 0 | 0 |
| 21 | 0 | 0.01% |
| 22 | 0 | 0.90% |
