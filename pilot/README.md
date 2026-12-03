# Pilot: M1 (ΔC) over the whole grid

A quick check that the Z_A grid does what it is meant to: span the detection
transition at every response and exposure. It is **not** a method comparison.

- **Method:** M1, ΔC between the fits with and without the line, with the
  boundary (Chernoff) p-value p = ½ P(χ²₁ > ΔC). Detection means p < α.
- **Variants:** V1 (continuum fixed at the truth) and V2 (Γ and K free). The line
  energy and width are fixed at the truth in both.
- **Realisations:** 200 per cell, and 1000 for each Z_A = 0 cell. Realisation k is
  `make_linedet.draw(cell, k, mu)`, so these are exactly the counts in the
  published files.
- **Fitter:** `pilot_m1.py` is a small NumPy/SciPy fitter, used for speed. On 16
  of the sample spectra it reproduces XSPEC's ΔC (V2) to three decimals.

![detection fraction vs Z_A](pilot_alpha0.0027.png)

The dashed curve is the asymptotic prediction Φ(Z_A − z_α). The full tables are
in [`summary.txt`](summary.txt), and every ΔC is in `pilot_m1.csv`.

## What it shows

- **False positives match α.** At Z_A = 0 the rates are 0.029–0.063 at α = 0.05,
  and 1–3 per 1000 at α = 0.0027, for every response and both variants: within
  binomial scatter.
- **Detection follows Φ(Z_A − z_α)** for every response and exposure. The median
  √ΔC tracks Z_A to about 0.2 from 1e3 counts upward. So the grid spans the
  transition everywhere, which a grid in equivalent width would not: the Z_A = 3
  equivalent widths run from 3.2 keV to 52 eV on the CCD, 404 to 6.5 eV on the
  calorimeter, and 35 to 0.7 eV on the grating.
- **The 1e2-count cells are different, and are where methods should disagree.**
  ΔC = 0 in 85% of null realisations on the CCD and calorimeter (Chernoff
  predicts 50%), so the test is conservative, and the detection curve is
  flatter than predicted.
- **V1 and V2 barely differ.** With the line energy known, freeing a
  two-parameter continuum costs almost nothing.

## Reproducing

```sh
python3 pilot/pilot_m1.py data pilot/pilot_m1.csv --n 200 --null-n 1000 -j 6   # ~15 min on 6 cores
python3 pilot/plot_pilot.py data pilot/pilot_m1.csv pilot/pilot               # needs matplotlib
```
