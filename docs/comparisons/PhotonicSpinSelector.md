# PhotonicSpinSelector

[This notebook on the Tidy3D example library](https://www.flexcompute.com/tidy3d/examples/notebooks/PhotonicSpinSelector/). The notebook itself is Flexcompute's and is **not** redistributed here; what follows is our comparison of its output against OpenEM's, number by number and figure by figure.

| | |
|---|---|
| Category | Example Library |
| Verdict | **trajectory divergence** |
| Reference output | reference rerun |
| Cells | 17 on the reference side, 17 on ours, 3 that did not line up |
| Numbers compared | 55 of 155 paired; the other 100 are near-zero, see below |
| Largest relative difference | 516.13% |
| Over 5% / over 20% | 6 / 5 |
| Figures | 4 on the reference side, 4 on ours |
| Largest pixel difference | 26.19% |

Machine-readable form of everything below: [`data/PhotonicSpinSelector.json`](data/PhotonicSpinSelector.json). The verdict and the one-line note for this notebook are in the summary table, [`../validation.md`](../validation.md); what the fields here mean is in [`README.md`](README.md).

## Numbers

One row per number the two sides printed in the same place. `near-zero` marks a value at least 100 times smaller than the largest one of its own array (in a table: a million times smaller than the largest one of its column); those are excluded from the counts above, because a relative difference on them is not meaningful.

| Cell | Printed line | Reference | OpenEM | Rel. diff | |
|---:|---|---:|---:|---:|---|
| 4 | The total numbre of pixels is 435. | 435 | 435 | 0 |  |
| 14 | Starting DBS. Parameters: 435, Initial objective: 0.3477 | 435 | 435 | 0 |  |
| 14 | Starting DBS. Parameters: 435, Initial objective: 0.3477 | 0.3477 | 0.3372 | 3.02% |  |
| 14 | [Pass 1] Improved! Idx 319: 1->0 \| Highest objective value: 0.4293 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 319: 1->0 \| Highest objective value: 0.4293 | 319 | 319 | 0 |  |
| 14 | [Pass 1] Improved! Idx 319: 1->0 \| Highest objective value: 0.4293 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 319: 1->0 \| Highest objective value: 0.4293 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 319: 1->0 \| Highest objective value: 0.4293 | 0.4293 | 0.4159 | 0.42% | near-zero |
| 14 | [Pass 1] Improved! Idx 373: 0->1 \| Highest objective value: 0.4333 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 373: 0->1 \| Highest objective value: 0.4333 | 373 | 373 | 0 |  |
| 14 | [Pass 1] Improved! Idx 373: 0->1 \| Highest objective value: 0.4333 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 373: 0->1 \| Highest objective value: 0.4333 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 373: 0->1 \| Highest objective value: 0.4333 | 0.4333 | 0.4203 | 0.35% | near-zero |
| 14 | [Pass 1] Improved! Idx 189: 0->1 \| Highest objective value: 0.4983 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 189: 0->1 \| Highest objective value: 0.4983 | 189 | 189 | 0 |  |
| 14 | [Pass 1] Improved! Idx 189: 0->1 \| Highest objective value: 0.4983 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 189: 0->1 \| Highest objective value: 0.4983 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 189: 0->1 \| Highest objective value: 0.4983 | 0.4983 | 0.4859 | 0.66% | near-zero |
| 14 | [Pass 1] Improved! Idx 212: 1->0 \| Highest objective value: 0.5031 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 212: 1->0 \| Highest objective value: 0.5031 | 212 | 212 | 0 |  |
| 14 | [Pass 1] Improved! Idx 212: 1->0 \| Highest objective value: 0.5031 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 212: 1->0 \| Highest objective value: 0.5031 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 212: 1->0 \| Highest objective value: 0.5031 | 0.5031 | 0.4932 | 0.47% | near-zero |
| 14 | [Pass 1] Improved! Idx 232: 1->0 \| Highest objective value: 0.5213 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 232: 1->0 \| Highest objective value: 0.5213 | 232 | 232 | 0 |  |
| 14 | [Pass 1] Improved! Idx 232: 1->0 \| Highest objective value: 0.5213 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 232: 1->0 \| Highest objective value: 0.5213 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 232: 1->0 \| Highest objective value: 0.5213 | 0.5213 | 0.5114 | 0.43% | near-zero |
| 14 | [Pass 1] Improved! Idx 185: 0->1 \| Highest objective value: 0.6802 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 185: 0->1 \| Highest objective value: 0.6802 | 185 | 185 | 0 |  |
| 14 | [Pass 1] Improved! Idx 185: 0->1 \| Highest objective value: 0.6802 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 185: 0->1 \| Highest objective value: 0.6802 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 185: 0->1 \| Highest objective value: 0.6802 | 0.6802 | 0.6665 | 0.74% | near-zero |
| 14 | [Pass 1] Improved! Idx 75: 0->1 \| Highest objective value: 0.6975 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 75: 0->1 \| Highest objective value: 0.6975 | 75 | 75 | 0 |  |
| 14 | [Pass 1] Improved! Idx 75: 0->1 \| Highest objective value: 0.6975 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 75: 0->1 \| Highest objective value: 0.6975 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 75: 0->1 \| Highest objective value: 0.6975 | 0.6975 | 0.6851 | 1.65% | near-zero |
| 14 | [Pass 1] Improved! Idx 114: 1->0 \| Highest objective value: 0.7368 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 114: 1->0 \| Highest objective value: 0.7368 | 114 | 114 | 0 |  |
| 14 | [Pass 1] Improved! Idx 114: 1->0 \| Highest objective value: 0.7368 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 114: 1->0 \| Highest objective value: 0.7368 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 114: 1->0 \| Highest objective value: 0.7368 | 0.7368 | 0.7253 | 1.01% | near-zero |
| 14 | [Pass 1] Improved! Idx 36: 0->1 \| Highest objective value: 0.8089 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 36: 0->1 \| Highest objective value: 0.8089 | 36 | 36 | 0 |  |
| 14 | [Pass 1] Improved! Idx 36: 0->1 \| Highest objective value: 0.8089 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 36: 0->1 \| Highest objective value: 0.8089 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 36: 0->1 \| Highest objective value: 0.8089 | 0.8089 | 0.8015 | 0.91% |  |
| 14 | [Pass 1] Improved! Idx 276: 1->0 \| Highest objective value: 0.8198 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 276: 1->0 \| Highest objective value: 0.8198 | 276 | 276 | 0 |  |
| 14 | [Pass 1] Improved! Idx 276: 1->0 \| Highest objective value: 0.8198 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 276: 1->0 \| Highest objective value: 0.8198 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 276: 1->0 \| Highest objective value: 0.8198 | 0.8198 | 0.8137 | 0.22% | near-zero |
| 14 | [Pass 1] Improved! Idx 9: 1->0 \| Highest objective value: 0.8335 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 9: 1->0 \| Highest objective value: 0.8335 | 9 | 9 | 0 |  |
| 14 | [Pass 1] Improved! Idx 9: 1->0 \| Highest objective value: 0.8335 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 9: 1->0 \| Highest objective value: 0.8335 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 9: 1->0 \| Highest objective value: 0.8335 | 0.8335 | 0.8263 | 0.86% |  |
| 14 | [Pass 1] Improved! Idx 242: 0->1 \| Highest objective value: 0.8394 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 242: 0->1 \| Highest objective value: 0.8394 | 242 | 242 | 0 |  |
| 14 | [Pass 1] Improved! Idx 242: 0->1 \| Highest objective value: 0.8394 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 242: 0->1 \| Highest objective value: 0.8394 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 242: 0->1 \| Highest objective value: 0.8394 | 0.8394 | 0.8331 | 0.26% | near-zero |
| 14 | [Pass 1] Improved! Idx 287: 1->0 \| Highest objective value: 0.8430 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 287: 1->0 \| Highest objective value: 0.8430 | 287 | 287 | 0 |  |
| 14 | [Pass 1] Improved! Idx 287: 1->0 \| Highest objective value: 0.8430 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 287: 1->0 \| Highest objective value: 0.8430 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 287: 1->0 \| Highest objective value: 0.8430 | 0.843 | 0.8366 | 0.22% | near-zero |
| 14 | [Pass 1] Improved! Idx 275: 0->1 \| Highest objective value: 0.8520 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 275: 0->1 \| Highest objective value: 0.8520 | 275 | 275 | 0 |  |
| 14 | [Pass 1] Improved! Idx 275: 0->1 \| Highest objective value: 0.8520 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 275: 0->1 \| Highest objective value: 0.8520 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 275: 0->1 \| Highest objective value: 0.8520 | 0.852 | 0.8453 | 0.24% | near-zero |
| 14 | [Pass 1] Improved! Idx 155: 1->0 \| Highest objective value: 0.8946 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 155: 1->0 \| Highest objective value: 0.8946 | 155 | 155 | 0 |  |
| 14 | [Pass 1] Improved! Idx 155: 1->0 \| Highest objective value: 0.8946 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 155: 1->0 \| Highest objective value: 0.8946 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 155: 1->0 \| Highest objective value: 0.8946 | 0.8946 | 0.8883 | 0.41% | near-zero |
| 14 | [Pass 1] Improved! Idx 171: 1->0 \| Highest objective value: 0.8975 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 171: 1->0 \| Highest objective value: 0.8975 | 171 | 171 | 0 |  |
| 14 | [Pass 1] Improved! Idx 171: 1->0 \| Highest objective value: 0.8975 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 171: 1->0 \| Highest objective value: 0.8975 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 171: 1->0 \| Highest objective value: 0.8975 | 0.8975 | 0.8906 | 0.40% | near-zero |
| 14 | [Pass 1] Improved! Idx 234: 1->0 \| Highest objective value: 0.9143 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 234: 1->0 \| Highest objective value: 0.9143 | 234 | 234 | 0 |  |
| 14 | [Pass 1] Improved! Idx 234: 1->0 \| Highest objective value: 0.9143 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 234: 1->0 \| Highest objective value: 0.9143 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 234: 1->0 \| Highest objective value: 0.9143 | 0.9143 | 0.9091 | 0.22% | near-zero |
| 14 | [Pass 1] Improved! Idx 48: 1->0 \| Highest objective value: 0.9218 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 48: 1->0 \| Highest objective value: 0.9218 | 48 | 48 | 0 |  |
| 14 | [Pass 1] Improved! Idx 48: 1->0 \| Highest objective value: 0.9218 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 48: 1->0 \| Highest objective value: 0.9218 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 48: 1->0 \| Highest objective value: 0.9218 | 0.9218 | 0.9153 | 0.71% |  |
| 14 | [Pass 1] Improved! Idx 41: 0->1 \| Highest objective value: 0.9434 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 41: 0->1 \| Highest objective value: 0.9434 | 41 | 41 | 0 |  |
| 14 | [Pass 1] Improved! Idx 41: 0->1 \| Highest objective value: 0.9434 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 41: 0->1 \| Highest objective value: 0.9434 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 41: 0->1 \| Highest objective value: 0.9434 | 0.9434 | 0.9366 | 0.72% |  |
| 14 | [Pass 1] Improved! Idx 175: 0->1 \| Highest objective value: 0.9505 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 175: 0->1 \| Highest objective value: 0.9505 | 175 | 175 | 0 |  |
| 14 | [Pass 1] Improved! Idx 175: 0->1 \| Highest objective value: 0.9505 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 175: 0->1 \| Highest objective value: 0.9505 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 175: 0->1 \| Highest objective value: 0.9505 | 0.9505 | 0.9448 | 0.33% | near-zero |
| 14 | [Pass 1] Improved! Idx 400: 0->1 \| Highest objective value: 0.9567 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 400: 0->1 \| Highest objective value: 0.9567 | 400 | 400 | 0 |  |
| 14 | [Pass 1] Improved! Idx 400: 0->1 \| Highest objective value: 0.9567 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 400: 0->1 \| Highest objective value: 0.9567 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 400: 0->1 \| Highest objective value: 0.9567 | 0.9567 | 0.9522 | 0.11% | near-zero |
| 14 | [Pass 1] Improved! Idx 363: 1->0 \| Highest objective value: 0.9583 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 363: 1->0 \| Highest objective value: 0.9583 | 363 | 363 | 0 |  |
| 14 | [Pass 1] Improved! Idx 363: 1->0 \| Highest objective value: 0.9583 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 363: 1->0 \| Highest objective value: 0.9583 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 363: 1->0 \| Highest objective value: 0.9583 | 0.9583 | 0.954 | 0.12% | near-zero |
| 14 | [Pass 1] Improved! Idx 95: 0->1 \| Highest objective value: 0.9671 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 95: 0->1 \| Highest objective value: 0.9671 | 95 | 95 | 0 |  |
| 14 | [Pass 1] Improved! Idx 95: 0->1 \| Highest objective value: 0.9671 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 95: 0->1 \| Highest objective value: 0.9671 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 95: 0->1 \| Highest objective value: 0.9671 | 0.9671 | 0.9635 | 0.37% |  |
| 14 | [Pass 1] Improved! Idx 390: 1->0 \| Highest objective value: 0.9692 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 390: 1->0 \| Highest objective value: 0.9692 | 390 | 390 | 0 |  |
| 14 | [Pass 1] Improved! Idx 390: 1->0 \| Highest objective value: 0.9692 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 390: 1->0 \| Highest objective value: 0.9692 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 390: 1->0 \| Highest objective value: 0.9692 | 0.9692 | 0.9656 | 0.09% | near-zero |
| 14 | [Pass 1] Improved! Idx 415: 1->0 \| Highest objective value: 0.9720 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 415: 1->0 \| Highest objective value: 0.9720 | 415 | 252 | 39.28% |  |
| 14 | [Pass 1] Improved! Idx 415: 1->0 \| Highest objective value: 0.9720 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 415: 1->0 \| Highest objective value: 0.9720 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 415: 1->0 \| Highest objective value: 0.9720 | 0.972 | 0.9658 | 0.15% | near-zero |
| 14 | [Pass 1] Improved! Idx 388: 1->0 \| Highest objective value: 0.9731 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 388: 1->0 \| Highest objective value: 0.9731 | 388 | 415 | 6.96% |  |
| 14 | [Pass 1] Improved! Idx 388: 1->0 \| Highest objective value: 0.9731 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 388: 1->0 \| Highest objective value: 0.9731 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 388: 1->0 \| Highest objective value: 0.9731 | 0.9731 | 0.9686 | 0.12% | near-zero |
| 14 | [Pass 1] Improved! Idx 107: 0->1 \| Highest objective value: 0.9819 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 107: 0->1 \| Highest objective value: 0.9819 | 107 | 388 | 262.62% |  |
| 14 | [Pass 1] Improved! Idx 107: 0->1 \| Highest objective value: 0.9819 | 0 | 1 | 93.46% | near-zero |
| 14 | [Pass 1] Improved! Idx 107: 0->1 \| Highest objective value: 0.9819 | 1 | 0 | 93.46% | near-zero |
| 14 | [Pass 1] Improved! Idx 107: 0->1 \| Highest objective value: 0.9819 | 0.9819 | 0.9698 | 1.13% | near-zero |
| 14 | [Pass 1] Improved! Idx 102: 1->0 \| Highest objective value: 0.9842 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 102: 1->0 \| Highest objective value: 0.9842 | 102 | 107 | 4.90% |  |
| 14 | [Pass 1] Improved! Idx 102: 1->0 \| Highest objective value: 0.9842 | 1 | 0 | 98.04% | near-zero |
| 14 | [Pass 1] Improved! Idx 102: 1->0 \| Highest objective value: 0.9842 | 0 | 1 | 98.04% | near-zero |
| 14 | [Pass 1] Improved! Idx 102: 1->0 \| Highest objective value: 0.9842 | 0.9842 | 0.9776 | 0.65% | near-zero |
| 14 | [Pass 1] Improved! Idx 423: 1->0 \| Highest objective value: 0.9868 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 423: 1->0 \| Highest objective value: 0.9868 | 423 | 326 | 22.93% |  |
| 14 | [Pass 1] Improved! Idx 423: 1->0 \| Highest objective value: 0.9868 | 1 | 1 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 423: 1->0 \| Highest objective value: 0.9868 | 0 | 0 | 0 | near-zero |
| 14 | [Pass 1] Improved! Idx 423: 1->0 \| Highest objective value: 0.9868 | 0.9868 | 0.9812 | 0.13% | near-zero |
| 14 | [Pass 1] Improved! Idx 31: 1->0 \| Highest objective value: 0.9961 | 1 | 1 | 0 |  |
| 14 | [Pass 1] Improved! Idx 31: 1->0 \| Highest objective value: 0.9961 | 31 | 191 | 516.13% |  |
| 14 | [Pass 1] Improved! Idx 31: 1->0 \| Highest objective value: 0.9961 | 1 | 0 | 100.00% |  |
| 14 | [Pass 1] Improved! Idx 31: 1->0 \| Highest objective value: 0.9961 | 0 | 1 | 322.58% | near-zero |
| 14 | [Pass 1] Improved! Idx 31: 1->0 \| Highest objective value: 0.9961 | 0.9961 | 0.9954 | 0.07% |  |
| 14 | Termination condition reached (objective=0.9961 ≥ 0.99). Stopping optimization. | 0.9961 | 0.9954 | 0.07% |  |
| 14 | Termination condition reached (objective=0.9961 ≥ 0.99). Stopping optimization. | 0.99 | 0.99 | 0 |  |

## Figures

Fraction of pixels whose largest per-channel RGB difference exceeds 30 out of 255. This is a screening number, not a physical error: an autoscaled colour bar, antialiasing, or a shifted tick label all register. The figures were also looked at side by side.

| Cell | Figure | Pixel difference |
|---:|---:|---:|
| 5 | 0 | 4.62% |
| 6 | 0 | 20.00% |
| 9 | 0 | 26.19% |
| 15 | 0 | 0.37% |
