# XSPEC run: M1–M3 over the whole grid (2026-12-04)

The first multi-method results, for discussion at the 10 Dec meeting. **Draft**, like
the spec.

- **Grid:** all 84 cells. 200 realisations per cell and 1000 per null (Z_A = 0) cell,
  realisations 0–199 and 0–999 of the published seeds. V1 and V2.
- **Methods:** M1 ΔC (p = ½ P(χ²₁ > ΔC)), M2 `Fit.ftest`, M3 F/σ with σ from the
  ΔC = 1 interval (F unbounded). See [`../README.md`](../README.md).
- **Code:** XSPEC 13.1 development (`xspec-api`, heasoft `39b54d7c45`), with
  [`../run_xspec.py`](../run_xspec.py). This is 158 400 result rows from 52 800 fit
  pairs, about 40 minutes on 6 cores.
- **Check:** M1's ΔC equals the pilot's independent NumPy fitter
  ([`../../pilot`](../../pilot)) on all 52 800 (realisation, variant) pairs. The
  median difference is 2e−8 and the largest is 1.2e−5.

| file | what it is |
|---|---|
| `m1m3_xspec.csv.gz` | Every row, in the spec section 8 columns |
| `summary.txt` | Per method, variant, response and exposure: the false-positive rate from the method's own p-value, and the power at Z_A = 3 from its own p-value and from a threshold calibrated on the null cell |
| `fpr_own_p.png` | The false-positive rate / α from the summary, for V2 |
| `summarise.py`, `plot_fpr.py` | Reproduce both: `python3 summarise.py ../../data/grid.json m1m3_xspec.csv.gz summary.json > summary.txt`, then `python3 plot_fpr.py summary.json fpr_own_p.png` |

![false-positive rate / alpha](fpr_own_p.png)

## What it shows

1. **Once calibrated, the three methods are equally powerful.** With each threshold
   set to the (1 − α) quantile of its own score in the null cell, the power at
   Z_A = 3 agrees across M1, M2 and M3 in every cell. The median difference is 0.005
   and the largest is 0.065, against a binomial error of about 0.035 from 200
   realisations. For a fixed number of degrees of freedom, F is a monotone function of
   ΔC, and F/σ nearly so. The three methods therefore differ only in how their
   p-values are calibrated.
2. **M1's own p-value is right.** Its false-positive rate is 0.56–1.26 × α at
   α = 0.05 and 0.37–1.11 × α at α = 0.0027, over all responses, exposures and both
   variants. Most of the shortfall below α is at 1e2–1e3 counts, where ΔC = 0 in more
   than half of the nulls (spec section 9, question 3).
3. **M2, the F-test, is wrong in both directions.**
   - At high counts it is conservative: about half of α, because the boundary null
     makes the true distribution the ½χ²₀ + ½χ²₁ mixture, which it does not account
     for.
   - At low counts it is anti-conservative: with 1e2 counts, 11–18% false positives
     at α = 0.05, and 5–12% at α = 0.0027, which is up to 46 × α.
   - Its nominal power at low counts is high only because of this.
4. **M3, F/σ, is very conservative at low counts.**
   - It gives almost no false positives at 1e2–1e3 counts (at most 0.007 at α = 0.05),
     and its own-p power at Z_A = 3 and α = 0.0027 is 0–0.14 where the calibrated power
     is 0.45–0.69.
   - It reaches nominal only at 1e5 counts.
   - In 1562 fits (3%) the interval could not be computed. All are V1, 1540 of them at
     1e2 counts, 1329 at the null. The summary counts them as non-detections.

## Notes

- **Zero-count line channels.** When every channel under a narrow line has zero
  counts, XSPEC's Levenberg–Marquardt fit gets a zero curvature for the line flux and
  pegs it. If that was the only free parameter (V1), `fit` then stops with "No
  variable parameters for fit" instead of returning F = 0, which is the optimum
  there. `run_xspec.py` now catches this and evaluates C at the bound. The M3 errors
  above are the same thing, met in `error`. Minuit gets F = 4e−13 with the same C.
  This is an XSPEC defect dating from 2012 and will be fixed there.
- **Precision.** Power columns come from 200 realisations (±0.035 at 0.5).
  False-positive rates come from 1000 nulls, which at α = 0.0027 is only about 3
  expected events (±0.0016), so the right-hand panel is coarse. The spec's 10 000 nulls
  per cell are what α = 0.0027 needs.
