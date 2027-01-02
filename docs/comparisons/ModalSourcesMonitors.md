# ModalSourcesMonitors

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/ModalSourcesMonitors/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Tutorial |
| Verdict | **agree** |
| Reference output | official archived output |
| Cells | 26 on the reference side, 26 on ours, 1 that did not line up |
| Numbers compared | 23 of 43 paired; the other 20 are near-zero, see below |
| Largest relative difference | 8.97% |
| Over 5% / over 20% | 1 / 0 |
| Figures | 11 on the reference side, 11 on ours |
| Largest pixel difference | 4.37% |

Machine-readable form of everything below: [`data/ModalSourcesMonitors.json`](data/ModalSourcesMonitors.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 4 | 1.934145e+14 0                 1.55  2.330600    0.0           0.0 | 193414500000000 | 193414500000000 | 0 |  |
| 4 | 1.934145e+14 0                 1.55  2.330600    0.0           0.0 | 0 | 0 | 0 | near-zero |
| 4 | 1.934145e+14 0                 1.55  2.330600    0.0           0.0 | 1.55 | 1.55 | 0 | near-zero |
| 4 | 1.934145e+14 0                 1.55  2.330600    0.0           0.0 | 2.3306 | 2.3306 | 0 | near-zero |
| 4 | 1.934145e+14 0                 1.55  2.330600    0.0           0.0 | 0 | 0 | 0 | near-zero |
| 4 | 1.934145e+14 0                 1.55  2.330600    0.0           0.0 | 0 | 0 | 0 | near-zero |
| 4 | 1                 1.55  1.545621    0.0           0.0 | 1 | 1 | 0 |  |
| 4 | 1                 1.55  1.545621    0.0           0.0 | 1.55 | 1.55 | 0 |  |
| 4 | 1                 1.55  1.545621    0.0           0.0 | 1.54562 | 1.54625 | 0.04% |  |
| 4 | 1                 1.55  1.545621    0.0           0.0 | 0 | 0 | 0 | near-zero |
| 4 | 1                 1.55  1.545621    0.0           0.0 | 0 | 0 | 0 | near-zero |
| 4 | 2                 1.55  1.370211    0.0           0.0 | 2 | 2 | 0 |  |
| 4 | 2                 1.55  1.370211    0.0           0.0 | 1.55 | 1.55 | 0 |  |
| 4 | 2                 1.55  1.370211    0.0           0.0 | 1.37021 | 1.35384 | 1.20% |  |
| 4 | 2                 1.55  1.370211    0.0           0.0 | 0 | 0 | 0 | near-zero |
| 4 | 2                 1.55  1.370211    0.0           0.0 | 0 | 0 | 0 | near-zero |
| 4 | 1.934145e+14 0                   0.979003        0.708737        0.817743 | 193414500000000 | 193414500000000 | 0 |  |
| 4 | 1.934145e+14 0                   0.979003        0.708737        0.817743 | 0 | 0 | 0 | near-zero |
| 4 | 1.934145e+14 0                   0.979003        0.708737        0.817743 | 0.979003 | 0.979003 | 0 | near-zero |
| 4 | 1.934145e+14 0                   0.979003        0.708737        0.817743 | 0.708737 | 0.708737 | 0 | near-zero |
| 4 | 1.934145e+14 0                   0.979003        0.708737        0.817743 | 0.817743 | 0.817742 | 0.00% | near-zero |
| 4 | 1                   0.068648        0.733946        0.882326 | 1 | 1 | 0 |  |
| 4 | 1                   0.068648        0.733946        0.882326 | 0.068648 | 0.067767 | 1.28% |  |
| 4 | 1                   0.068648        0.733946        0.882326 | 0.733946 | 0.737381 | 0.47% |  |
| 4 | 1                   0.068648        0.733946        0.882326 | 0.882326 | 0.882717 | 0.04% |  |
| 4 | 2                   0.012079        0.842603        0.936079 | 2 | 2 | 0 |  |
| 4 | 2                   0.012079        0.842603        0.936079 | 0.012079 | 0.012149 | 0.35% | near-zero |
| 4 | 2                   0.012079        0.842603        0.936079 | 0.842603 | 0.841137 | 0.17% |  |
| 4 | 2                   0.012079        0.842603        0.936079 | 0.936079 | 0.931251 | 0.52% |  |
| 4 | 1.934145e+14 0            0.186907 | 193414500000000 | 193414500000000 | 0 |  |
| 4 | 1.934145e+14 0            0.186907 | 0 | 0 | 0 | near-zero |
| 4 | 1.934145e+14 0            0.186907 | 0.186907 | 0.186907 | 0 | near-zero |
| 4 | 1            0.407558 | 1 | 1 | 0 |  |
| 4 | 1            0.407558 | 0.407558 | 0.412725 | 1.27% |  |
| 4 | 2            1.784790 | 2 | 2 | 0 |  |
| 4 | 2            1.784790 | 1.78479 | 1.83176 | 2.63% |  |
| 10 | Flux at central frequency:  1.0000015 | 1 | 0.999994 | 0.00% |  |
| 11 | positive dir.  [1.00000157e+00 6.10565813e-17 1.04270062e-17] | 1 | 0.999993 | 0.00% |  |
| 11 | positive dir.  [1.00000157e+00 6.10565813e-17 1.04270062e-17] | 6.10566e-17 | 1.77529e-19 | 0.00% | near-zero |
| 11 | positive dir.  [1.00000157e+00 6.10565813e-17 1.04270062e-17] | 1.0427e-17 | 3.20726e-19 | 0.00% | near-zero |
| 11 | negative dir.  [1.49830280e-09 1.68449502e-18 3.02154446e-19] | 1.4983e-09 | 1.36397e-09 | 8.97% |  |
| 11 | negative dir.  [1.49830280e-09 1.68449502e-18 3.02154446e-19] | 1.6845e-18 | 7.49116e-19 | 0.00% | near-zero |
| 11 | negative dir.  [1.49830280e-09 1.68449502e-18 3.02154446e-19] | 3.02154e-19 | 3.55943e-19 | 0.00% | near-zero |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 3 | 0 | 0 |
| 4 | 0 | 0.69% |
| 8 | 0 | 0.18% |
| 9 | 0 | 0.69% |
| 11 | 0 | 0.18% |
| 12 | 0 | 1.31% |
| 15 | 0 | 0 |
| 17 | 0 | 0.00% |
| 18 | 0 | 1.03% |
| 22 | 0 | 4.37% |
| 24 | 0 | 2.77% |
