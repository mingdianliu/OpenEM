# PhotonicCrystalWaveguidePolarizationFilter

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/PhotonicCrystalWaveguidePolarizationFilter/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 16 on the reference side, 16 on ours, 0 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 5 on the reference side, 5 on ours |
| Largest pixel difference | 11.10% |

Machine-readable form of everything below: [`data/PhotonicCrystalWaveguidePolarizationFilter.json`](data/PhotonicCrystalWaveguidePolarizationFilter.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side; a second check of the curves and fields as data is under way.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 8 | 0 | 5.22% |
| 9 | 0 | 7.87% |
| 10 | 0 | 6.56% |
| 13 | 0 | 11.10% |
| 14 | 0 | 4.31% |
