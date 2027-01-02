# GrapheneMetamaterial

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/GrapheneMetamaterial/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 18 on the reference side, 18 on ours, 2 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 5 on the reference side, 5 on ours |
| Largest pixel difference | 3.03% |

Machine-readable form of everything below: [`data/GrapheneMetamaterial.json`](data/GrapheneMetamaterial.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 10 | 0 | 3.03% |
| 12 | 0 | 0 |
| 14 | 0 | 1.02% |
| 15 | 0 | 0 |
| 16 | 0 | 0 |
