# WaveguideSizeConverter

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/WaveguideSizeConverter/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 26 on the reference side, 26 on ours, 3 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 12 on the reference side, 12 on ours |
| Largest pixel difference | 1.79% |

Machine-readable form of everything below: [`data/WaveguideSizeConverter.json`](data/WaveguideSizeConverter.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 5 | 0 | 0 |
| 7 | 0 | 0.69% |
| 8 | 0 | 0 |
| 10 | 0 | 0.04% |
| 11 | 0 | 1.79% |
| 14 | 0 | 0 |
| 16 | 0 | 0.21% |
| 17 | 0 | 1.31% |
| 19 | 0 | 0 |
| 21 | 0 | 0 |
| 23 | 0 | 0 |
| 24 | 0 | 0.76% |
