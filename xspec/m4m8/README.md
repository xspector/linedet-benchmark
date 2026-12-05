# XSPEC run: M4–M8 on a subset (2026-12-05)

A first look at the Bayesian and simulation methods, for the 10 Dec meeting.
**Draft**, like the spec. There are only 20 realisations per cell, so this shows
how the methods behave and what they cost. It cannot measure false-positive rates
at α = 0.0027.

- **Cells:** the 1e3-count cells at Z_A = 0 and Z_A = 3 for all three responses
  (6 cells). Realisations 0–19 of the published seeds, V1 and V2.
- **Methods**, with the `run_xspec.py` defaults (see [`../README.md`](../README.md)):
  - M4: posterior P(F ≤ 0) from a Goodman–Weare chain (16 walkers, 2000 steps kept,
    500 burnt).
  - M5: ln B from nested sampling (400 live points, Δln Z 0.1).
  - M6: `Fit.simftest` p from 1000 simulations of the null.
  - M7: `Fit.lrt` power under `stat lr` (V2 only).
  - M8: ΔELPD by PSIS-LOO over channels, threshold 2 SE.
  - Priors are those of spec section 6.1.
- **M1–M3 on the same spectra** come from [`../m1m3`](../m1m3), so every row of the
  table compares methods on identical data.
- **Code:** XSPEC 13.1 development (`xspec-api`, heasoft `39b54d7c45`), with
  [`../run_xspec.py`](../run_xspec.py). 1200 result rows, about 17 core-hours.

| file | what it is |
|---|---|
| `subset_xspec.csv` | Every M4–M8 row, in the spec section 8 columns |
| `subset.txt` | Per response, variant and method: detections out of 20 at Z_A = 0 and 3, the AUC between the two cells, median values and median wall time |
| `subset.py` | Reproduces it: `python3 subset.py ../../data/grid.json subset_xspec.csv ../m1m3/m1m3_xspec.csv.gz > subset.txt` |

## What it shows

1. **Every method ranks the spectra the same way.** The AUC (the probability that a
   Z_A = 3 spectrum scores above a Z_A = 0 one, over 20 × 20 pairs) is 0.97–0.998
   for all eight methods, and within 0.007 of M1's in every cell. On these
   spectra M4, M5, M6 and M8 carry the same information as ΔC. As with M1–M3, the
   methods differ in their thresholds, not their ranking.
2. **M6 is M1 with a simulated p-value.** Its statistic is ΔC, and at α = 0.0027 it
   detects 9–12 of 20, within two spectra of M1 in every cell. With 1000 simulations, p < 0.0027 means at most 2
   exceedances, so α = 0.0027 needs more simulations than the default to be
   resolved.
3. **M4's P(F ≤ 0) detects slightly more than M1** (11–14 of 20 against 9–12 at
   0.0027), with none in the 60 nulls. But it is a posterior probability, not a
   p-value: at 0.05 it fires in 6 of 60 nulls per variant, against 3 expected.
   Whether it holds α needs the full null cells. Its median at Z_A = 0 is 0.29–0.68.
4. **M5's ln B separates the cells, but needs a threshold.** ln B > 0 in none of the
   60 nulls and in 47 of 60 Z_A = 3 spectra. ln B > ln 150 ("very strong") holds in
   16–17 of 60. The value depends on the F prior width (F_max = 3 × the Z_A = 7 flux,
   spec section 6.1), so any fixed scale is a convention. Calibrate it on the nulls
   (M7).
5. **M8's 2 SE rule almost never detects.** ΔELPD > 0 in 58 of 60 Z_A = 3 spectra,
   and the AUC matches M1's. But the 2 SE threshold has a median of 7.0–7.3 at
   Z_A = 3, against a median ΔELPD of 2.1–4.4, so it detects 0–1 of 20. It also gave 1
   false positive in 60 nulls. The line changes only a few channels, so the
   channel-to-channel SE is a poor scale for this comparison. The Pareto k never
   exceeded 0.65, so PSIS itself was reliable.
6. **M7's per-spectrum `Fit.lrt` power** at Z_A = 3 has a median of 0.44–0.72 and a
   range of 0.01–0.95, because each spectrum's power is evaluated at its own fitted
   line flux. The grid's calibrated power at this α is 0.55–0.58 (`../m1m3`).

## Cost

Median wall time per spectrum (one variant), from `subset.txt`:

| | ccd | grat | cal |
|---|---|---|---|
| M1–M3 | < 0.2 s | < 0.2 s | < 0.4 s |
| M4 | 4–5 s | 9–13 s | 24–31 s |
| M5 | 0.3–2.5 s | 0.6–6 s | 2–17 s |
| M6 | 6–10 s | 13–26 s | 40–76 s |
| M7 (V2) | 22 s | 53 s | 166 s |
| M8 | 5–16 s | 13–45 s | 55–174 s |

The calorimeter spectrum has 16 000 noticed bins, which is what makes it slowest.
At these costs, the full grid (84 cells × 200 realisations, plus 10 000 per null
cell) is out of reach for M6–M8 on one machine. They need either a reduced grid or
a cluster. See spec section 9.

## Notes

- **Memory.** M8 evaluates the per-channel log-likelihood at every chain draw (8000 ×
  16 000 for the calorimeter). The XSPEC 13.1 PyXspec used here peaked at 3.4 GB per
  process, so 4 such processes exhausted an 8 GB machine. PyXspec now evaluates this
  in blocks (heasoft `7a0021db40`); with that and the driver's own fix, M8 peaks at 1.85 GB. Run one M8 process per
  ~4 GB.
