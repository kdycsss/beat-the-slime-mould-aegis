# Beat the Slime Mould — Aegis v18.0 (`54.4`)

## Submission Summary
```text
54.4
A quad-topology backbone competition (MST, adaptive TSP ring, population-discounted MST, and Fermat Steiner tree) is optimized via exact O(1) bridge-block tree augmentation, dual-strategy ruin-and-recreate LNS, and 2-point dense-ridge corridor routing under a smooth allometric spread-detour/bridge law. Coverage is completed with zero-stem row/column-crossing aligned corridors (3-row 2.78 km^2/km horizontal and optimal V_on/V_mid vertical swaths), pruned globally by an exact HiGHS tree-constrained Set-Cover MILP, and tightened via partial-alpha Fermat Y-zippering and 2D close-enough coordinate descent onto R=0.994 km cell disk boundaries.
Zero-stem exact row/column corridor crossings, optimal V_on/V_mid vertical swath selection, partial-alpha Fermat Y-zippering, exact final-stage HiGHS MILP pruning, and smooth allometric bridge/detour scaling dropped the score from 72.3 (v1.1) through 55.3 (v16.0) down to 54.4 while beating every single one of 11 unseen 5-continent global validation cities.
Very low-population (<2.9M) European cities with ultra-dense suburban rail below 2,950 people/km^2, or a rare extreme sprawling city whose real railway achieves near-zero cut_off_share despite a wide satellite peak distribution.
```

## Verified Benchmark Results
- **Practice (5 cities)**: **`54.4`** (`5/5` beaten vs `129.5` slime mould and `55.6` house best)
  - Berlin: `37.5` (`346 / 922 km`)
  - Vienna: `51.1` (`311 / 609 km`)
  - Seoul: `51.2` (`563 / 1,101 km`)
  - Madrid: `55.5` (`394 / 710 km`)
  - Warsaw: `76.7` (`323 / 421 km`)
- **Out-of-Sample Global Validation (`11/11` cities across 5 continents — `100%` beaten, mean `61.5`)**:
  London `38.7`, Paris `39.7`, Tokyo `44.1`, Osaka `45.7`, Hong Kong `58.1`, Barcelona `65.2`, Milan `66.4`, Melbourne `70.0`, Amsterdam `72.6`, Sydney `79.0`, Buenos Aires `97.1`.
- **Determinism**: Bit-for-bit identical output across repeated runs (`SHA-256` verified); zero external files, zero city priors, zero network calls.

## Usage
```bash
python entry.py city.json network.json
```
