# MMI1x4

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/MMI1x4/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 16 on the reference side, 16 on ours, 3 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 9 on the reference side, 9 on ours |
| Largest pixel difference | 2.04% |

Machine-readable form of everything below: [`data/MMI1x4.json`](data/MMI1x4.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 3 | 0 | 0 |
| 5 | 0 | 0 |
| 7 | 0 | 0.17% |
| 8 | 0 | 2.04% |
| 9 | 0 | 0.17% |
| 12 | 0 | 0 |
| 13 | 0 | 0.27% |
| 14 | 0 | 1.58% |
| 15 | 0 | 0.24% |
