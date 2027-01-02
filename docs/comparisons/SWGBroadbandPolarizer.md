# SWGBroadbandPolarizer

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/SWGBroadbandPolarizer/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 21 on the reference side, 21 on ours, 3 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 13.06% |

Machine-readable form of everything below: [`data/SWGBroadbandPolarizer.json`](data/SWGBroadbandPolarizer.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 1 | 0 | 0 |
| 8 | 0 | 8.38% |
| 12 | 0 | 12.95% |
| 15 | 0 | 1.20% |
| 16 | 0 | 13.06% |
| 18 | 0 | 0.35% |
| 19 | 0 | 9.89% |
