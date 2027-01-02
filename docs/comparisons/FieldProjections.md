# FieldProjections

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/FieldProjections/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 38 on the reference side, 38 on ours, 7 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 18 on the reference side, 18 on ours |
| Largest pixel difference | 8.51% |

Machine-readable form of everything below: [`data/FieldProjections.json`](data/FieldProjections.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 4 | 0 | 8.30% |
| 9 | 0 | 7.36% |
| 12 | 0 | 7.36% |
| 16 | 0 | 7.36% |
| 20 | 0 | 3.18% |
| 20 | 1 | 6.43% |
| 21 | 0 | 8.51% |
| 21 | 1 | 6.42% |
| 22 | 0 | 7.60% |
| 23 | 0 | 7.47% |
| 29 | 0 | 6.28% |
| 29 | 1 | 7.72% |
| 29 | 2 | 6.47% |
| 30 | 0 | 8.30% |
| 32 | 0 | 6.28% |
| 32 | 1 | 8.28% |
| 34 | 0 | 6.25% |
| 36 | 0 | 4.14% |
