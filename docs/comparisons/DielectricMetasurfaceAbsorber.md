# DielectricMetasurfaceAbsorber

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/DielectricMetasurfaceAbsorber/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 17 on the reference side, 17 on ours, 2 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 8.22% |

Machine-readable form of everything below: [`data/DielectricMetasurfaceAbsorber.json`](data/DielectricMetasurfaceAbsorber.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 7 | 0 | 2.81% |
| 8 | 0 | 8.22% |
| 11 | 0 | 2.42% |
| 12 | 0 | 4.12% |
| 13 | 0 | 5.78% |
| 15 | 0 | 2.57% |
| 16 | 0 | 7.47% |
