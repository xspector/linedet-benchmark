# Line-detection benchmark (P0 draft)

A shared problem for the OpenAstronomy fitting-benchmarking group
([forum thread](https://community.openastronomy.org/t/fitting-benchmarking/1487)):
is there an emission line at a known energy? The aim is that every code fits the
**same files** with the **same model and statistic**, so that differences in results
come from the detection method, not from conventions.

**Status: DRAFT for discussion at the 10 Dec 2026 meeting.** The grid, file formats
and reporting schema may change. Open questions are in section 9 of the spec.

## Contents

| file | what it is |
|---|---|
| [`P0_SPEC.md`](P0_SPEC.md) | The problem definition: model, responses, grid, files, statistic, parity check, reporting format, open questions |
| `make_linedet.py` | Writes the responses, the expected counts and the simulated spectra. Needs only NumPy, SciPy and Astropy |
| `check_xspec.py` | The XSPEC side of the parity check (spec section 7). An example for other codes; needs PyXspec |
| `check_sherpa.py` | The same check with Sherpa (4.19); needs `sherpa` from pip (on macOS it built from source, which needs FFTW) |
| `data/` | The three synthetic responses (`ccd`, `cal`, `grat`: RMF + ARF), `expected.fits`, `grid.json`, and a small sample of spectra |

The sample spectra are three pairs of type I files (`<resp>_c1e4_z3_r0000k.pha`:
1e4 continuum counts, Z_A = 3) and one type II file with 10 rows
(`cal_c1e3_z0.pha`). The full set (84 cells, 1000-10000 realisations each) is
a few GB and will be published separately once the grid is agreed.

## Generating files

```sh
pip install -r requirements.txt
python3 make_linedet.py responses out                        # 3 RMF + 3 ARF
python3 make_linedet.py expected  out                        # expected.fits + grid.json
python3 make_linedet.py simulate  out ccd_c1e4_z3 --n 1000   # one type II PHA per cell
python3 make_linedet.py simulate  out ccd_c1e4_z3 --n 2 --typei
python3 make_linedet.py all       out                        # the whole grid
```

Cell names are `<resp>_c1e<N>_z<ZA>`, e.g. `grat_c1e3_z5`; `grid.json` lists them all
with their exposure, line flux, equivalent width and expected counts.

Realisation k of a cell is drawn from its own seed, so any realisation can be
regenerated alone. NumPy does not promise identical Poisson streams across
versions, so the **published files are the reference**; `grid.json` records the
NumPy version and the SHA-256 of each file.

## Notes for readers of these files

- Type II files give the response and ARF as per-row `RESPFILE` and `ANCRFILE`
  columns. XSPEC 13.0.1 and earlier misread a single `ANCRFILE` keyword in a type II
  file (row k is taken to mean extension k of the ARF), so keywords are avoided.
- The truth for each spectrum is in its header (`LD_*` keywords; spec section 5).

## Parity check (before any detection results)

With the parameters at the truth, each code should reproduce the folded counts in
`expected.fits` (L0) and the Cash statistic C = 2 Σ (μ − n + n ln(n/μ)) (L1). XSPEC
agrees to 4e-9 relative in counts and 1e-6 in C on all three responses:

```sh
python3 check_xspec.py data grat_c1e4_z3_r00000.pha "cal_c1e3_z0.pha{2}"
```

Sherpa agrees to 5e-14 in counts and 1e-12 in C, and its ΔC with the continuum free
equals XSPEC's to 1e-3 on all the sample spectra (spec section 7, which also lists
two differences in how the codes read type II files and start the fit):

```sh
python3 check_sherpa.py data grat_c1e4_z3_r00000.pha "cal_c1e3_z0.pha{2}"
```

## Pilot

[`pilot/`](pilot/) has a quick run of one method (ΔC) over the whole grid, to check
that the Z_A grid spans the detection transition at every response and exposure.
It does: false-positive rates match α, and detection follows the predicted curve.

## XSPEC driver

[`xspec/`](xspec/) runs methods M1-M8 with PyXspec and writes the section 8 result
CSV; its `roc.py` computes M7 (calibrated thresholds, power, ROC) from any
code's CSV. Draft: its priors are proposed in spec section 6.1.
[`xspec/m1m3/`](xspec/m1m3/) has the first multi-method results: M1–M3 over the
whole grid. Calibrated on the null cells the three methods are equally powerful;
only ΔC's own p-value is right at every count level.

## Licence

BSD 3-Clause; see [`LICENSE`](LICENSE).
