# ResonanceFinder

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/ResonanceFinder/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | official archived output |
| Cells | 13 on the reference side, 13 on ours, 0 that did not line up |
| Numbers compared | all 26 |
| Largest relative difference | 117.28% |
| Over 5% / over 20% | 8 / 6 |
| Figures | 4 on the reference side, 4 on ours |
| Largest pixel difference | 38.53% |

Machine-readable form of everything below: [`data/ResonanceFinder.json`](data/ResonanceFinder.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 1 | Total runtime = 5.07 ps | 5.07 | 5.07 | 0 |  |
| 1 | Start monitoring fields after 0.51 ps | 0.51 | 0.51 | 0 |  |
| 9 | 1.541829e+14  1.695818e+11  2.856320e+03  1202.443339  0.792932  0.003391 | 154182900000000 | 154180400000000 | 0.00% |  |
| 9 | 1.541829e+14  1.695818e+11  2.856320e+03  1202.443339  0.792932  0.003391 | 169581800000 | 169604300000 | 0.01% |  |
| 9 | 1.541829e+14  1.695818e+11  2.856320e+03  1202.443339  0.792932  0.003391 | 2856.32 | 2855.89 | 0.01% |  |
| 9 | 1.541829e+14  1.695818e+11  2.856320e+03  1202.443339  0.792932  0.003391 | 1202.44 | 1200.36 | 0.17% |  |
| 9 | 1.541829e+14  1.695818e+11  2.856320e+03  1202.443339  0.792932  0.003391 | 0.792932 | 0.798243 | 0.67% |  |
| 9 | 1.541829e+14  1.695818e+11  2.856320e+03  1202.443339  0.792932  0.003391 | 0.003391 | 0.005226 | 54.11% |  |
| 9 | 1.565102e+14  1.093306e+13  4.497291e+01   377.002522  2.045944  0.136522 | 156510200000000 | 156369000000000 | 0.09% |  |
| 9 | 1.565102e+14  1.093306e+13  4.497291e+01   377.002522  2.045944  0.136522 | 10933060000000 | 11379220000000 | 4.08% |  |
| 9 | 1.565102e+14  1.093306e+13  4.497291e+01   377.002522  2.045944  0.136522 | 44.9729 | 43.1706 | 4.01% |  |
| 9 | 1.565102e+14  1.093306e+13  4.497291e+01   377.002522  2.045944  0.136522 | 377.003 | 376.104 | 0.24% |  |
| 9 | 1.565102e+14  1.093306e+13  4.497291e+01   377.002522  2.045944  0.136522 | 2.04594 | 1.94305 | 5.03% |  |
| 9 | 1.565102e+14  1.093306e+13  4.497291e+01   377.002522  2.045944  0.136522 | 0.136522 | 0.29664 | 117.28% |  |
| 9 | 1.568791e+14  1.801143e+08  2.736319e+06   482.144366  2.413333  0.001979 | 156879100000000 | 156877200000000 | 0.00% |  |
| 9 | 1.568791e+14  1.801143e+08  2.736319e+06   482.144366  2.413333  0.001979 | 180114300 | 229789100 | 27.58% |  |
| 9 | 1.568791e+14  1.801143e+08  2.736319e+06   482.144366  2.413333  0.001979 | 2736319 | 2144769 | 21.62% |  |
| 9 | 1.568791e+14  1.801143e+08  2.736319e+06   482.144366  2.413333  0.001979 | 482.144 | 481.584 | 0.12% |  |
| 9 | 1.568791e+14  1.801143e+08  2.736319e+06   482.144366  2.413333  0.001979 | 2.41333 | 2.41563 | 0.10% |  |
| 9 | 1.568791e+14  1.801143e+08  2.736319e+06   482.144366  2.413333  0.001979 | 0.001979 | 0.001445 | 26.98% |  |
| 9 | 1.592187e+14  6.408398e+12  7.805387e+01   241.837187 -2.164008  0.090593 | 159218700000000 | 159197700000000 | 0.01% |  |
| 9 | 1.592187e+14  6.408398e+12  7.805387e+01   241.837187 -2.164008  0.090593 | 6408398000000 | 6668298000000 | 4.06% |  |
| 9 | 1.592187e+14  6.408398e+12  7.805387e+01   241.837187 -2.164008  0.090593 | 78.0539 | 75.0018 | 3.91% |  |
| 9 | 1.592187e+14  6.408398e+12  7.805387e+01   241.837187 -2.164008  0.090593 | 241.837 | 262.68 | 8.62% |  |
| 9 | 1.592187e+14  6.408398e+12  7.805387e+01   241.837187 -2.164008  0.090593 | -2.16401 | -2.16812 | 0.19% |  |
| 9 | 1.592187e+14  6.408398e+12  7.805387e+01   241.837187 -2.164008  0.090593 | 0.090593 | 0.164666 | 81.76% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 6 | 0 | 0.22% |
| 8 | 0 | 38.53% |
| 10 | 0 | 1.40% |
| 12 | 0 | 16.10% |
