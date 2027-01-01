# Near2FarSphereRCS

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/Near2FarSphereRCS/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 15 on the reference side, 15 on ours, 1 that did not line up |
| Numbers compared | 1 |
| Largest relative difference | 33.91% |
| Over 5% / over 20% | 1 / 1 |
| Figures | 3 on the reference side, 3 on ours |
| Largest pixel difference | 2.55% |

Machine-readable form of everything below: [`data/Near2FarSphereRCS.json`](data/Near2FarSphereRCS.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

> 1 of the scraped numbers below differ by more than 5%. The verdict for this notebook is not derived from them: it rests on the conclusion quantity named in its row of [`../validation.md`](../validation.md), plus a visual comparison of the figures. [What produces a large scraped difference](README.md#why-a-scraped-number-can-differ-wildly-while-the-notebook-still-agrees) explains the three causes.

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest number on its own printed line; those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 10 | Local near-to-far with downsampling: 0.20420289039611816 s | 0.204203 | 0.134948 | 33.91% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side; a second check of the curves and fields as data is under way.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 7 | 0 | 0 |
| 13 | 0 | 2.50% |
| 13 | 1 | 2.55% |
