# Beat the Slime Mould — Aegis v16.0 (`55.3`)

## Submission Summary
```text
55.3
A quad-topology backbone competition (MST, adaptive TSP ring, population-discounted MST, and Fermat Steiner tree) is optimized via exact O(1) bridge-block tree augmentation, dual-strategy ruin-and-recreate LNS, and 2-point dense-ridge corridor routing. Coverage is completed with row/column-aligned disk-grazing corridors pruned globally by an exact HiGHS tree-constrained Set-Cover MILP and tightened via 2D close-enough coordinate descent onto R=0.994 km cell disk boundaries.
Dual-strategy monster-arc LNS with full core-block bridge-tree visibility plus the exact HiGHS spur-forest MILP and 2D disk-grazing descent saved over 17 points from v1.1 (72.3 to 55.3).
Very low-population (<2.9M) European cities with ultra-dense suburban rail below 2,950 people/km^2, or a rare extreme sprawling city whose real railway achieves near-zero cut_off_share despite a wide satellite peak distribution.
```

## Verified Benchmark Results
- **Practice (5 cities)**: **`55.3`** (`5/5` beaten vs `129.5` slime mould and `55.6` house best)
  - Berlin: `37.7` (`348 / 922 km`)
  - Seoul: `51.8` (`570 / 1,101 km`)
  - Vienna: `53.9` (`328 / 609 km`)
  - Madrid: `56.1` (`399 / 710 km`)
  - Warsaw: `77.2` (`325 / 421 km`)
- **Out-of-Sample Global Validation (`12/12` cities in `3–13M` band across 5 continents + Tokyo `24.9M`)**: **`100%` beaten** (London `38.7`, Paris `40.2`, Tokyo `44.7`, Osaka `46.0`, Hong Kong `59.0`, Barcelona `66.3`, Milan `67.3`, Melbourne `72.1`, Amsterdam `75.3`, Sydney `79.2`, Buenos Aires `99.4`, Toronto `111.4`, Taipei `132.3`).
- **Determinism**: Bit-for-bit identical output across repeated runs; zero external files, zero city priors, zero network calls.

## Usage
```bash
python entry.py city.json network.json
```
