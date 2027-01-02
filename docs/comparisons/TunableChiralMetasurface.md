# TunableChiralMetasurface

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/TunableChiralMetasurface/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 16 on the reference side, 16 on ours, 1 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 7 on the reference side, 7 on ours |
| Largest pixel difference | 4.22% |

The notebook fits the optical constants of the phase-change film with Tidy3D's fitter, and the fit differs from run to run: the one behind the archived figures absorbs less than the one of our run (cell 4). That moves the peaks of the amorphous film (0.83 against 0.85 with one circular polarization, 0.33 against 0.35 with the other). With the same fit on both sides, the absorption that the reference computed for the first of the four simulations peaks at 0.8522 and ours at 0.8528, and the two curves differ by at most 0.0033 from 2 to 3 um.

Machine-readable form of everything below: [`data/TunableChiralMetasurface.json`](data/TunableChiralMetasurface.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 4 | 0 | 1.06% |
| 5 | 0 | 0 |
| 9 | 0 | 0 |
| 11 | 0 | 4.22% |
| 12 | 0 | 2.76% |
| 13 | 0 | 0 |
| 14 | 0 | 0 |
