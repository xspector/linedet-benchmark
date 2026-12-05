# XSPEC reference driver (P2)

XSPEC's run of the detection methods over the grid. **DRAFT**, like the spec: the
priors below are not in `P0_SPEC.md` yet, and the method list may change at the
10 Dec 2026 meeting.

| file | what it is |
|---|---|
| `run_xspec.py` | Fits each realisation with PyXspec and writes one CSV row per (cell, realisation, variant, method), in the `P0_SPEC.md` section 8 columns |
| `roc.py` | M7: false-positive rates, calibrated thresholds, power, ROC and AUC per method, from **any** code's result CSV |
| [`m1m3/`](m1m3/) | Results: M1–M3 over the whole grid (2026-12-04; 10 000 nulls per null cell added 2026-12-05), with a summary and what it shows |
| [`m4m8/`](m4m8/) | Results: M4–M8 on the 1e3-count cells, 20 realisations (2026-12-05), with the cost of each method |

## Methods

Model `powerlaw + gaussian`, line energy and width frozen at the truth. V1 freezes
the power law at the truth; V2 frees Γ and K. Every method starts from the same two
fits: the null first, then the alternative started from the null's best fit, so no
method inherits a bad local minimum (fitting the alternative first left it above the
null in the pilot).

| | statistic | p-value |
|---|---|---|
| M1 | ΔC = C(null) − C(alt), F ≥ 0 | ½ P(χ²₁ > ΔC) |
| M2 | `Fit.ftest` on the two C values | as given (invalid at a boundary; included for that reason) |
| M3 | F/σ, F unbounded, σ from the ΔC = 1 interval | P(N(0,1) > F/σ) |
| M4 | posterior P(F ≤ 0), Goodman–Weare chain | P(F ≤ 0) |
| M5 | ln B from nested sampling, F ≥ 0 | none; calibrate with M7 |
| M6 | `Fit.simftest`, NITER simulations of the null | simulated |
| M7 | ROC from the score distributions (`roc.py`); `run_xspec.py --methods M7` adds a per-spectrum cross-check with `Fit.lrt` power under `stat lr` (V2) | calibrated |
| M8 | ΔELPD by PSIS-LOO over channels (ArviZ) | none; threshold 2 SE |

Priors for M4, M5 and M8: K Jeffreys on [K₀/10, 10 K₀]; Γ uniform on [0, 4]; F
uniform up to `--fmax-factor` (default 3) × the Z_A = 7 line flux of the same
response and exposure (M4 allows F down to −Fmax).

## Running

```sh
python3 run_xspec.py DATA out.csv --cells 'cal_c1e3_*' --first 0 --n 100 \
        --variants V1,V2 --methods M1,M2,M3,M6
python3 roc.py DATA out.csv [other_code.csv ...] --alphas 0.05,0.01,0.0027
```

`DATA` holds the cell files (`<cell>.pha`, type II, row k+1 = realisation k), the
responses and `grid.json`, as written by `make_linedet.py`.

Requirements: PyXspec from the XSPEC 13.1 development branch. The per-spectrum
`Fit.lrt` power under `stat lr` and the `xspec.arviz` module are not in 13.0.1,
and in earlier builds `Fit.simftest` could spend minutes on a single simulation.
Also NumPy, SciPy, Astropy, and ArviZ for M8.

Cost on one core (V1 + V2, 1e3-count calorimeter spectra): about 220 s per
spectrum for M4 + M5 + M8 and 300 s for M6 + M7 with 1000 simulations; M1–M3
take well under a second. The Bayesian and simulation methods will therefore be run on a subset of
realisations per cell.
