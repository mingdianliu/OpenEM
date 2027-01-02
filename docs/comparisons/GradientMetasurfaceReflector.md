# GradientMetasurfaceReflector

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/GradientMetasurfaceReflector/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **close** |
| Reference output | reference rerun |
| Cells | 24 on the reference side, 24 on ours, 2 that did not line up |
| Numbers compared | none printed |
| Largest relative difference | - |
| Over 5% / over 20% | 0 / 0 |
| Figures | 5 on the reference side, 8 on ours |
| Largest pixel difference | 1.02% |

**How it was judged.** The two figures of results (cells 12 and 13, the reflection of one antenna over its length, and the phases chosen from it) were looked at side by side. The phase is the same over the whole range. The reflectivity at its dip (length .13 um) is .842 here and .873 in the archived figure, hence "close". On meshes 1.5, 2 and 3 times finer OpenEM gives .827, .817 and .804. For one length, .04 um, there is also a data file of the same scene from a later release of the reference solver: reflectivity .9759, against .9765 here and about .981 in the archived figure. So part of the difference is one between releases of the reference. The archived notebook ends before the super cell was solved; those figures have nothing to be compared with.

Machine-readable form of everything below: [`data/GradientMetasurfaceReflector.json`](data/GradientMetasurfaceReflector.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 7 | 0 | 0.18% |
| 12 | 0 | 1.02% |
| 13 | 0 | 0.04% |
| 16 | 0 | 0 |
| 17 | 0 | 0.27% |
