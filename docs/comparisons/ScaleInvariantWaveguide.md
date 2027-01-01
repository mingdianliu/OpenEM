# ScaleInvariantWaveguide

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/ScaleInvariantWaveguide/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 13 on the reference side, 13 on ours, 0 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 23.51% |

This notebook solves modes only, with Tidy3D's local client solver on the permittivity that OpenEM computes; nothing is propagated in time.

Machine-readable form of everything below: [`data/ScaleInvariantWaveguide.json`](data/ScaleInvariantWaveguide.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side; a second check of the curves and fields as data is under way.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 5 | 0 | 4.39% |
| 7 | 0 | 23.51% |
| 8 | 0 | 3.59% |
| 9 | 0 | 9.44% |
| 10 | 0 | 20.64% |
| 11 | 0 | 5.27% |
| 12 | 0 | 9.42% |
