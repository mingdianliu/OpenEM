# NonHermitianMetagratings

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/NonHermitianMetagratings/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 18 on the reference side, 18 on ours, 3 that did not line up |
| Numbers compared | all 1 |
| Largest relative difference | 0.39% |
| Over 5% / over 20% | 0 / 0 |
| Figures | 6 on the reference side, 6 on ours |
| Largest pixel difference | 11.74% |

Machine-readable form of everything below: [`data/NonHermitianMetagratings.json`](data/NonHermitianMetagratings.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 11 | C_exc = 0.9816 | 0.9816 | 0.9778 | 0.39% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 3 | 0 | 3.35% |
| 7 | 0 | 0 |
| 8 | 0 | 0 |
| 10 | 0 | 0.20% |
| 15 | 0 | 11.74% |
| 16 | 0 | 0.52% |
