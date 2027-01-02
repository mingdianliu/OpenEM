# OptimizedL3

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/OptimizedL3/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **close** |
| Reference output | reference rerun |
| Cells | 14 on the reference side, 14 on ours, 1 that did not line up |
| Numbers compared | 1 of 6 paired; the other 5 are near-zero, see below |
| Largest relative difference | 0.01% |
| Over 5% / over 20% | 0 / 0 |
| Figures | 5 on the reference side, 5 on ours |
| Largest pixel difference | 51.48% |

The resonance lies at 191.7936 THz with OpenEM and at 191.7742 THz in the reference, 1.0e-4 apart. That is more than the width of the line (quality factor 9.5e5 and 8.9e5), and the field monitors of the notebook sit at the reference's resonance, so the fields of cells 11 and 12 are read beside the peak: the field is 64 % off and the far field 40 %. With the monitors at OpenEM's own resonance the field is within 2.4 % of the reference, .9 % after one common factor, and the far field within 2 %.

Machine-readable form of everything below: [`data/OptimizedL3.json`](data/OptimizedL3.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest number on its own printed line; those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 10 | 1.917742e+14  6.795405e+08  886593.697701  12320.95201 -0.578757  0.000014 | 191774200000000 | 191793600000000 | 0.01% |  |
| 10 | 1.917742e+14  6.795405e+08  886593.697701  12320.95201 -0.578757  0.000014 | 679540500 | 637378100 | 0.00% | near-zero |
| 10 | 1.917742e+14  6.795405e+08  886593.697701  12320.95201 -0.578757  0.000014 | 886594 | 945337 | 0.00% | near-zero |
| 10 | 1.917742e+14  6.795405e+08  886593.697701  12320.95201 -0.578757  0.000014 | 12321 | 12326.3 | 0.00% | near-zero |
| 10 | 1.917742e+14  6.795405e+08  886593.697701  12320.95201 -0.578757  0.000014 | -0.578757 | -0.61763 | 0.00% | near-zero |
| 10 | 1.917742e+14  6.795405e+08  886593.697701  12320.95201 -0.578757  0.000014 | 1.4e-05 | 0.001246 | 0.00% | near-zero |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 4 | 0 | 6.15% |
| 7 | 0 | 6.31% |
| 9 | 0 | 7.06% |
| 11 | 0 | 7.62% |
| 12 | 0 | 51.48% |
