# CavityFOM

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/CavityFOM/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | reference rerun |
| Cells | 14 on the reference side, 14 on ours, 1 that did not line up |
| Numbers compared | all 15 |
| Largest relative difference | 1004.35% |
| Over 5% / over 20% | 1 / 1 |
| Figures | 3 on the reference side, 3 on ours |
| Largest pixel difference | 4.88% |

Machine-readable form of everything below: [`data/CavityFOM.json`](data/CavityFOM.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 1 | Total runtime = 5.52 ps | 5.52 | 5.52 | 0 |  |
| 1 | Start monitoring fields after 0.55 ps | 0.55 | 0.55 | 0 |  |
| 10 | 3.297092e+14  1.091220e+10  94922.365484  144631.787403 -2.015378  0.000069 | 329709200000000 | 329690600000000 | 0.01% |  |
| 10 | 3.297092e+14  1.091220e+10  94922.365484  144631.787403 -2.015378  0.000069 | 10912200000 | 10770590000 | 1.30% |  |
| 10 | 3.297092e+14  1.091220e+10  94922.365484  144631.787403 -2.015378  0.000069 | 94922.4 | 96165 | 1.31% |  |
| 10 | 3.297092e+14  1.091220e+10  94922.365484  144631.787403 -2.015378  0.000069 | 144632 | 144334 | 0.21% |  |
| 10 | 3.297092e+14  1.091220e+10  94922.365484  144631.787403 -2.015378  0.000069 | -2.01538 | -1.97635 | 1.94% |  |
| 10 | 3.297092e+14  1.091220e+10  94922.365484  144631.787403 -2.015378  0.000069 | 6.9e-05 | 0.000762 | 1004.35% |  |
| 11 | V_eff = 0.014 um^3 | 0.014 | 0.014 | 0 |  |
| 11 | V_eff = 0.014 um^3 | 3 | 3 | 0 |  |
| 11 | V_eff = 1.431e-20 m^3 | 1.431e-20 | 1.433e-20 | 0.14% |  |
| 11 | V_eff = 1.431e-20 m^3 | 3 | 3 | 0 |  |
| 11 | V_eff = 0.79 (lambda/n)^3 | 0.79 | 0.79 | 0 |  |
| 11 | V_eff = 0.79 (lambda/n)^3 | 3 | 3 | 0 |  |
| 12 | F_p = 9173 | 9173 | 9276 | 1.12% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 7 | 0 | 3.92% |
| 9 | 0 | 4.88% |
| 13 | 0 | 3.51% |
