# OpticalLuneburgLens

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/OpticalLuneburgLens/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 24 on the reference side, 24 on ours, 1 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 9 on the reference side, 9 on ours |
| Largest pixel difference | 2.89% |

Machine-readable form of everything below: [`data/OpticalLuneburgLens.json`](data/OpticalLuneburgLens.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 10 | 0 | 0 |
| 12 | 0 | 0.07% |
| 13 | 0 | 2.89% |
| 14 | 0 | 0 |
| 17 | 0 | 0 |
| 19 | 0 | 0 |
| 20 | 0 | 1.77% |
| 21 | 0 | 0 |
| 22 | 0 | 1.82% |
