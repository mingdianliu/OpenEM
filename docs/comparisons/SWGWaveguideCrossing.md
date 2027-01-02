# SWGWaveguideCrossing

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/SWGWaveguideCrossing/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **close** |
| Reference output | reference rerun |
| Cells | 21 on the reference side, 21 on ours, 2 that did not line up |
| Numbers compared | all 8 |
| Largest relative difference | 9.33% |
| Over 5% / over 20% | 1 / 0 |
| Figures | 3 on the reference side, 3 on ours |
| Largest pixel difference | 6.23% |

Machine-readable form of everything below: [`data/SWGWaveguideCrossing.json`](data/SWGWaveguideCrossing.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 1 | Effective index in regions B: 3.018, C: 3.131, D: 2.567. | 3.018 | 3.018 | 0 |  |
| 1 | Effective index in regions B: 3.018, C: 3.131, D: 2.567. | 3.131 | 3.131 | 0 |  |
| 20 | Average transmittance (dB) for through mode, TE0: -0.269, TE1: -0.343, TE2: -0.436 | -0.269 | -0.268 | 0.37% |  |
| 20 | Average transmittance (dB) for through mode, TE0: -0.269, TE1: -0.343, TE2: -0.436 | -0.343 | -0.338 | 1.46% |  |
| 20 | Average transmittance (dB) for through mode, TE0: -0.269, TE1: -0.343, TE2: -0.436 | -0.436 | -0.444 | 1.83% |  |
| 20 | Average transmittance (dB) into cross mode, TE0: -48.640, TE1: -44.789, TE2: -37.736 | -48.64 | -53.177 | 9.33% |  |
| 20 | Average transmittance (dB) into cross mode, TE0: -48.640, TE1: -44.789, TE2: -37.736 | -44.789 | -45.735 | 2.11% |  |
| 20 | Average transmittance (dB) into cross mode, TE0: -48.640, TE1: -44.789, TE2: -37.736 | -37.736 | -37.443 | 0.78% |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 14 | 0 | 0.12% |
| 18 | 0 | 0.10% |
| 19 | 0 | 6.23% |
