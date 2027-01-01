# GroupDelayCalculation

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/GroupDelayCalculation/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 14 on the reference side, 14 on ours, 3 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 4 on the reference side, 4 on ours |
| Largest pixel difference | 1.26% |

Mode solves in this notebook run in Tidy3D's local client solver, on the permittivity that OpenEM computes.

Machine-readable form of everything below: [`data/GroupDelayCalculation.json`](data/GroupDelayCalculation.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side; a second check of the curves and fields as data is under way.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 6 | 0 | 0 |
| 8 | 0 | 1.26% |
| 9 | 0 | 0 |
| 12 | 0 | 1.18% |
