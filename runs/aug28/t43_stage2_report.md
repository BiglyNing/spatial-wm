### Task accuracy — (trained on: each arm's own training mix; evaluated on: the shared frozen t28 exam, identical across arms)

| arm | seed | seenwin adversarial | heldwin adversarial | realized aux fraction | gen stall |
|---|---|---|---|---|---|
| baseline (no auxiliary examples) | 0 | 0.8277 | 0.8167 | nan | nan% |
| baseline (no auxiliary examples) | 1 | 0.8211 | 0.8159 | nan | nan% |
| baseline (no auxiliary examples) | 2 | 0.8242 | 0.8113 | nan | nan% |
| skeleton_route, 20% mix | 0 | 0.7947 | 0.7860 | 0.243 | 24.4% |
| skeleton_route, 20% mix | 1 | 0.7516 | 0.7503 | 0.243 | 24.7% |
| skeleton_route, 20% mix | 2 | 0.7787 | 0.7822 | 0.243 | 19.9% |
| direct, 5% mix | 0 | 0.8154 | 0.8118 | 0.050 | 17.6% |
| direct, 5% mix | 1 | 0.8323 | 0.8239 | 0.050 | 18.6% |
| direct, 5% mix | 2 | 0.8053 | 0.7979 | 0.050 | 46.1% |

- **baseline (no auxiliary examples)**: 0.8243 ± 0.0033 (n=3 seeds)
- **skeleton_route, 20% mix**: 0.7750 ± 0.0218 (n=3 seeds)
- **direct, 5% mix**: 0.8177 ± 0.0137 (n=3 seeds)

The provable set-blind bound for the main corpus is **44.60%** *(triple population: whole corpus, T=1)* and **59.49%** *(pairs seen in ≥10 subsets, T=10)* — §5, §22e. The `direct` arm's auxiliary labels are memorisable and erode the first by ~1.0 pp at a 5% mix (§31e); the `skeleton_route` arm's are subset-specific and erode it not at all.


### Positional transfer per fold pair — mlp reader on the embedding table

Fit the probe on region *i*'s cities, evaluate on region *j*'s, Procrustes aligned on the fit region only. Cells are R²; positive means the two regions share a frame. All arms are d_embed=64, body 128×6 — identical site width, so §11a's 764-vs-128 confound does not apply between them.

| fold pair | main-corpus share of cross-fold labels | baseline (no auxiliary examples) | skeleton_route, 20% mix | direct, 5% mix |
|---|---|---|---|---|
| **connected** | |  |  | |
| Asia ↔ Europe/MENA | 68.0% | -10.45 ± 3.58 (0/6+) | -12.62 ± 4.70 (0/6+) | -11.17 ± 3.75 (0/6+) |
| Asia ↔ Africa | 1.7% | -10.44 ± 1.17 (0/6+) | -11.64 ± 2.11 (0/6+) | -11.78 ± 1.47 (0/6+) |
| Europe/MENA ↔ Africa | 20.3% | -7.59 ± 3.38 (0/6+) | -8.51 ± 3.83 (0/6+) | -7.42 ± 3.45 (0/6+) |
| S.America ↔ N.America | 10.0% | -13.37 ± 4.34 (0/6+) | -13.67 ± 4.89 (0/6+) | -13.05 ± 3.94 (0/6+) |
| **disconnected (no travel distance exists)** | |  |  | |
| Asia ↔ S.America | **0** (undefined) | -33.50 ± 14.13 (0/6+) | -33.01 ± 14.21 (0/6+) | -33.64 ± 14.49 (0/6+) |
| Asia ↔ N.America | **0** (undefined) | -20.88 ± 6.31 (0/6+) | -21.14 ± 5.92 (0/6+) | -20.82 ± 6.01 (0/6+) |
| Europe/MENA ↔ S.America | **0** (undefined) | -24.94 ± 2.47 (0/6+) | -26.13 ± 2.47 (0/6+) | -24.24 ± 2.51 (0/6+) |
| Europe/MENA ↔ N.America | **0** (undefined) | -17.78 ± 2.35 (0/6+) | -18.68 ± 3.89 (0/6+) | -17.76 ± 2.82 (0/6+) |
| S.America ↔ Africa | **0** (undefined) | -15.70 ± 4.18 (0/6+) | -15.43 ± 5.29 (0/6+) | -16.33 ± 5.17 (0/6+) |
| Africa ↔ N.America | **0** (undefined) | -22.47 ± 4.72 (0/6+) | -23.19 ± 5.01 (0/6+) | -23.11 ± 4.54 (0/6+) |


### Within-region (diagonal) — held-out cities, the probe's own ceiling

| region | baseline (no auxiliary examples) | skeleton_route, 20% mix | direct, 5% mix |
|---|---|---|---|
| Asia | +0.735 ± 0.019 | +0.736 ± 0.014 | +0.753 ± 0.064 |
| Europe/MENA | +0.868 ± 0.110 | +0.959 ± 0.014 | +0.903 ± 0.096 |
| S.America | +0.556 ± 0.043 | +0.515 ± 0.085 | +0.559 ± 0.025 |
| Africa | +0.732 ± 0.066 | +0.709 ± 0.042 | +0.700 ± 0.045 |
| N.America | +0.669 ± 0.033 | +0.638 ± 0.027 | +0.576 ± 0.051 |


### Per-seed values, connected pairs only (both directions pooled)


**baseline (no auxiliary examples)**

| seed | Asia↔Europe/MENA | Asia↔Africa | Europe/MENA↔Africa | S.America↔N.America |
|---|---|---|---|---|
| 0 | -10.09 | -10.39 | -7.86 | -13.26 |
| 1 | -10.95 | -10.31 | -7.41 | -13.17 |
| 2 | -10.30 | -10.62 | -7.50 | -13.67 |

**skeleton_route, 20% mix**

| seed | Asia↔Europe/MENA | Asia↔Africa | Europe/MENA↔Africa | S.America↔N.America |
|---|---|---|---|---|
| 0 | -12.91 | -10.84 | -8.10 | -13.16 |
| 1 | -13.06 | -12.21 | -9.00 | -14.48 |
| 2 | -11.90 | -11.89 | -8.41 | -13.36 |

**direct, 5% mix**

| seed | Asia↔Europe/MENA | Asia↔Africa | Europe/MENA↔Africa | S.America↔N.America |
|---|---|---|---|---|
| 0 | -11.48 | -11.34 | -7.75 | -12.39 |
| 1 | -10.46 | -11.87 | -7.67 | -13.73 |
| 2 | -11.57 | -12.14 | -6.84 | -13.03 |
