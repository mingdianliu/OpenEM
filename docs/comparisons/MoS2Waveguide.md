# MoS2Waveguide

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/MoS2Waveguide/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **close** |
| Reference output | reference rerun |
| Cells | 14 on the reference side, 14 on ours, 2 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 6 on the reference side, 6 on ours |
| Largest pixel difference | 6.23% |

Machine-readable form of everything below: [`data/MoS2Waveguide.json`](data/MoS2Waveguide.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 1 | 0 | 4.94% |
| 7 | 0 | 4.36% |
| 9 | 0 | 1.97% |
| 10 | 0 | 3.42% |
| 11 | 0 | 5.96% |
| 13 | 0 | 6.23% |
