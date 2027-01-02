# QMRSMetasurface

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/QMRSMetasurface/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 15 on the reference side, 15 on ours, 5 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 51.89% |

Machine-readable form of everything below: [`data/QMRSMetasurface.json`](data/QMRSMetasurface.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 3 | 0 | 51.89% |
| 5 | 0 | 11.46% |
| 7 | 0 | 14.03% |
| 9 | 0 | 14.52% |
| 11 | 0 | 15.51% |
| 13 | 0 | 11.95% |
| 14 | 0 | 14.55% |
