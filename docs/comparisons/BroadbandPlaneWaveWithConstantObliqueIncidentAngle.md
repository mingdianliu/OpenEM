# BroadbandPlaneWaveWithConstantObliqueIncidentAngle

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/BroadbandPlaneWaveWithConstantObliqueIncidentAngle/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 18 on the reference side, 18 on ours, 2 that did not line up |
| Numbers compared | all 1 |
| Largest relative difference | 52.42% |
| Over 5% / over 20% | 1 / 1 |
| Figures | 3 on the reference side, 3 on ours |
| Largest pixel difference | 10.04% |

Machine-readable form of everything below: [`data/BroadbandPlaneWaveWithConstantObliqueIncidentAngle.json`](data/BroadbandPlaneWaveWithConstantObliqueIncidentAngle.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 13 | 2.1015297615954602 | 2.10153 | 1 | 52.42% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 0 | 0 | 4.81% |
| 15 | 0 | 10.04% |
| 17 | 0 | 7.20% |
