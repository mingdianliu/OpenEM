# STLImport

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/STLImport/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 15 on the reference side, 15 on ours, 0 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 11 on the reference side, 11 on ours |
| Largest pixel difference | 22.17% |

Machine-readable form of everything below: [`data/STLImport.json`](data/STLImport.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 3 | 0 | 7.03% |
| 4 | 0 | 6.63% |
| 7 | 0 | 6.70% |
| 8 | 0 | 22.14% |
| 8 | 1 | 22.17% |
| 9 | 0 | 8.15% |
| 9 | 1 | 7.66% |
| 10 | 0 | 8.67% |
| 12 | 0 | 7.01% |
| 13 | 0 | 11.30% |
| 13 | 1 | 11.30% |
