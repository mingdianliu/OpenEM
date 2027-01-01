# TimeModulationTutorial

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/TimeModulationTutorial/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **close** |
| Reference output | official archived output |
| Cells | 27 on the reference side, 27 on ours, 4 that did not line up |
| Numbers compared | 2 |
| Largest relative difference | 15.91% |
| Over 5% / over 20% | 1 / 0 |
| Figures | 3 on the reference side, 3 on ours |
| Largest pixel difference | 8.72% |

Machine-readable form of everything below: [`data/TimeModulationTutorial.json`](data/TimeModulationTutorial.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

> 1 of the scraped numbers below differ by more than 5%. The verdict for this notebook is not derived from them: it rests on the conclusion quantity named in its row of [`../validation.md`](../validation.md), plus a visual comparison of the figures. [What produces a large scraped difference](README.md#why-a-scraped-number-can-differ-wildly-while-the-notebook-still-agrees) explains the three causes.

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest number on its own printed line; those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 16 | The relative difference of photon number with modulation is -0.008978487924419219 | -0.00897849 | -0.00754979 | 15.91% |  |
| 18 | The relative difference of photon number with modulation is -0.008746811484164705 | -0.00874681 | -0.00861059 | 1.56% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side; a second check of the curves and fields as data is under way.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 11 | 0 | 8.72% |
| 14 | 0 | 5.05% |
| 25 | 0 | 5.06% |
