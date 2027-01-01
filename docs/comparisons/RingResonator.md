# RingResonator

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/RingResonator/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 14 on the reference side, 14 on ours, 1 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 3 on the reference side, 3 on ours |
| Largest pixel difference | 12.70% |

Machine-readable form of everything below: [`data/RingResonator.json`](data/RingResonator.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side, and the five resonances were read from the curves of both sides: they lie within 0.00025 um of each other.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 10 | 0 | 5.55% |
| 11 | 0 | 12.70% |
| 12 | 0 | 9.70% |
