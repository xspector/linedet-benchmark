# XSPEC run: M1–M3 over the whole grid (2026-12-04, nulls extended 2026-12-05)

The first multi-method results, for discussion at the 10 Dec meeting. **Draft**, like
the spec.

- **Grid:** all 84 cells, V1 and V2.
  - 200 realisations per cell (realisations 0–199 of the published seeds).
  - **10 000 per null (Z_A = 0) cell**, the number in spec section 5: realisations
    0–999 in the first run and 1000–9999 added the next day.
- **Methods:** M1 ΔC (p = ½ P(χ²₁ > ΔC)), M2 `Fit.ftest`, M3 F/σ with σ from the
  ΔC = 1 interval (F unbounded). See [`../README.md`](../README.md).
- **Code:** XSPEC 13.1 development (`xspec-api`; heasoft `39b54d7c45`), with
  [`../run_xspec.py`](../run_xspec.py).
  - The first run is 158 400 result rows from 52 800 fit pairs, about 40 minutes
    on 6 cores.
  - The added nulls are 648 000 rows from 216 000 fit pairs, about 8 hours on 3
    cores. They were generated as 500-realisation type II files
    (`make_linedet.py simulate OUT CELL --first K --n 500`), which `run_xspec.py`
    reads through their `LD_FIRST` keyword. XSPEC reads a whole type II file into
    memory, and a 10 000-row calorimeter file is 640 MB.
- **Check:** M1's ΔC equals the pilot's independent NumPy fitter
  ([`../../pilot`](../../pilot)) on all 52 800 (realisation, variant) pairs of the
  first run. The median difference is 2e−8 and the largest is 1.2e−5.

| file | what it is |
|---|---|
| `m1m3_xspec.csv.gz` | First run: every row, in the spec section 8 columns |
| `m1m3_nulls_1000_9999.csv.gz` | Null realisations 1000–9999 of all 12 null cells, same columns |
| `summary.txt` | Per method, variant, response and exposure: the false-positive rate from the method's own p-value, and the power at Z_A = 3 from its own p-value and from a threshold calibrated on the null cell (10 000 nulls) |
| `fpr_nulls.txt` | The own-p false-positive rate / α at α = 0.05, 0.01 and 0.0027, with the binomial z of the departure from α |
| `fpr_own_p.png` | The false-positive rate / α from the summary, for V2 |
| `summarise.py`, `fpr_nulls.py`, `plot_fpr.py` | Reproduce them. `python3 summarise.py ../../data/grid.json m1m3_xspec.csv.gz m1m3_nulls_1000_9999.csv.gz summary.json > summary.txt`, `python3 fpr_nulls.py ../../data/grid.json m1m3_xspec.csv.gz m1m3_nulls_1000_9999.csv.gz > fpr_nulls.txt`, then `python3 plot_fpr.py summary.json fpr_own_p.png` |

![false-positive rate / alpha](fpr_own_p.png)

## What it shows

1. **Once calibrated, the three methods are equally powerful.** With each threshold
   set to the (1 − α) quantile of its own score in the null cell, the power at
   Z_A = 3 agrees across M1, M2 and M3 in every cell. The median spread is 0.005
   and the largest is 0.050, against a binomial error of about 0.035 from 200
   realisations. For a fixed number of degrees of freedom, F is a monotone function of
   ΔC, and F/σ nearly so. The three methods therefore differ only in how their
   p-values are calibrated.
2. **M1's own p-value is right, or slightly conservative.**
   - At α = 0.0027 its false-positive rate is 0.48–1.26 × α over all responses,
     exposures and both variants, and no cell departs from α by more than 2.7σ.
   - At α = 0.05 it is 0.54–0.97 × α. 10 000 nulls show that the shortfall at
     1e2–1e3 counts is real (down to −10.6σ, V1 CCD at 1e2). There ΔC = 0 in more
     than half of the nulls (spec section 9, question 3), and the discrete counts
     leave ΔC short of its asymptotic tail.
   - By 1e5 counts it is 0.93–0.97 × α, within 1.5σ of nominal.
3. **M2, the F-test, is wrong in both directions.**
   - At high counts it is conservative: 0.3–0.6 × α, because the boundary null
     makes the true distribution the ½χ²₀ + ½χ²₁ mixture, which it does not account
     for. At α = 0.05 this is 9–14σ below α in every 1e4 and 1e5 cell.
   - At low counts it is anti-conservative. With 1e2 counts it gives 2.3–3.8 × α at
     α = 0.05, 8–13 × α at α = 0.01, and 18–47 × α at α = 0.0027 (the calorimeter
     is worst: 12.7% false positives where 0.27% are nominal).
   - Its nominal power at low counts is high only because of this.
4. **M3, F/σ, is very conservative at low counts.**
   - At 1e2 counts it gives at most 0.02 × α false positives at α = 0.05, and none at
     all in 10 000 nulls at α = 0.0027. At 1e3 counts it is 0.09–0.31 × α at
     α = 0.05.
   - Its own-p power at Z_A = 3 and α = 0.0027 is 0–0.14 at 1e2–1e3 counts, where
     the calibrated power is 0.47–0.59.
   - Even at 1e5 counts it is only 0.77–0.88 × α (α = 0.05).
   - In 13 587 fits the interval could not be computed: 13 354 in the null cells
     (5.6% of 240 000), all but 2 of them V1 at 1e2–1e3 counts. The summary counts
     them as non-detections.

## Notes

- **Zero-count line channels.** When every channel under a narrow line has zero
  counts, XSPEC's Levenberg–Marquardt fit gets a zero curvature for the line flux and
  pegs it. If that was the only free parameter (V1), `fit` then stops with "No
  variable parameters for fit" instead of returning F = 0, which is the optimum
  there. `run_xspec.py` now catches this and evaluates C at the bound. Minuit gets
  F = 4e−13 with the same C. This is an XSPEC defect dating from 2012, fixed in
  heasoft `bcf141b272`, which the 2026-12-05 null runs used.
- **The M3 interval failures are a related but different case**, and `bcf141b272`
  does not cure them: the rate was the same in both runs. M3 lets F go negative.
  With no counts under the line, C falls as F goes slightly negative, to a minimum
  just below zero (F = −5.3e−6 in `cal_c1e2_z0` realisation 1002, where Minuit
  agrees), well inside the parameter limits. Two XSPEC defects then combine:
  - Levenberg–Marquardt sees zero curvature at F = 0 and leaves F there.
  - `error` finds the lower C and refits. Before that refit, `renorm` scales the free
    norms by a ratio of counts. Here both count sums are negative, so the ratio
    (+123) looks valid, and it sends F to −6.5e−4. The refit stops worse
    (C = 828.9 against 799.8), and `error` fails.

  Both are fixed in XSPEC development (heasoft `8749f7be3a`: a line search finds the
  interior minimum; `f4356da066`: `renorm` applies a count ratio only when both sums
  are positive; `1258ca40a9` and `bd7e439e76`: `error` restores the best fit if a
  refit ends worse). The rows here were not re-run with them. F̂ is at or below zero
  either way, so these fits are non-detections, as the summary counts them.
- **1478 M3 intervals in the first run are wrong but not flagged.** In
  `m1m3_xspec.csv.gz`, 1478 V2 rows have `F_lo` > `F_hi`: `error` returned the line
  flux's limits (±1.04e−3) in reverse order instead of an interval. 1465 of them are at
  1e2 counts and 1259 are in null cells. The driver took the negative width as no σ
  and recorded F/σ = 0 with F̂ = 0, so these rows read as valid non-detections. They
  come from the same zero-count case (heasoft `bcf141b272` fixes this one), and the
  added nulls, run with it, have none. Re-running realisations 0–19 of every cell with
  all the fixes gives each of the 41 such rows there a proper interval with F̂ ≤ 0,
  and no row's detection changes.
- **Precision.** Power columns come from 200 realisations (±0.035 at 0.5).
  False-positive rates come from 10 000 nulls per cell: at α = 0.0027 that is 27
  expected events (±0.0005, or ±0.19 × α), and at α = 0.05 it is ±0.0022
  (±0.044 × α).
