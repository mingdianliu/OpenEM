# BilevelPSR

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/BilevelPSR/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **close** |
| Reference output | reference rerun |
| Cells | 19 on the reference side, 19 on ours, 5 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 10 on the reference side, 10 on ours |
| Largest pixel difference | 14.04% |

What differs is the crosstalk, 30 to 50 dB below the power that goes through (cells 15 and 17): with TE0 in, the TE power in the lower guide is -44 to -39 dB with OpenEM and -33 to -29 dB in the reference. Most of it is made by the mesh. The first 100 um of the device are mirror-symmetric about their axis, so TE0 cannot turn into TE1 there, and what does on a mesh is led into the lower guide by the coupler. OpenEM on that part alone gives TE1 at -42, -45 and -51 dB (the strongest between 1.50 and 1.58 um) with 12, 16 and 24 cells per wavelength; the exact value is zero. The notebook uses 12. The whole device with 16 cells gives -53 to -43 dB, further from the reference. The TM power in the upper guide, also below -31 dB, moves with the cells as well. Modes, fields and the power that goes through agree.

Machine-readable form of everything below: [`data/BilevelPSR.json`](data/BilevelPSR.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 6 | 0 | 0 |
| 7 | 0 | 0 |
| 8 | 0 | 14.04% |
| 9 | 0 | 13.68% |
| 10 | 0 | 13.40% |
| 11 | 0 | 12.17% |
| 15 | 0 | 3.87% |
| 16 | 0 | 0 |
| 17 | 0 | 7.15% |
| 18 | 0 | 0.00% |
