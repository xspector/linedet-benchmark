#!/usr/bin/env python3
"""P1 parity, XSPEC side: L0 folded counts and L1 C statistic at the truth.

    python3 check_xspec.py OUT FILE.pha[{row}] ...

For each spectrum: load it, set powerlaw + gaussian to the cell's truth,
compare XSPEC's folded model (counts/s/channel) with T*mu from expected.fits,
and XSPEC's cstat with 2 sum(mu - n + n ln(n/mu)) computed here.  Then fit the
null (line norm frozen at 0) and then the alternative (line norm free, >= 0,
started from the null's best fit) with the continuum free, and print delta C.
"""
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_linedet as ld  # noqa: E402

import xspec  # noqa: E402

out = sys.argv[1]
grid = {c["cell"]: c for c in ld.load_grid(out)["cells"]}
xspec.Xset.chatter = 0
xspec.Fit.statMethod = "cstat"
xspec.Fit.query = "yes"
os.chdir(out)
worst = 0.0
for arg in sys.argv[2:]:
    fname, row = (arg.split("{")[0], int(arg.split("{")[1].rstrip("}"))) \
        if "{" in arg else (arg, None)
    with fits.open(fname) as h:
        hd = h["SPECTRUM"].header
        n = (np.array(h["SPECTRUM"].data["COUNTS"][row - 1 - hd.get("LD_FIRST", 0)],
                      dtype=float) if row else
             np.array(h["SPECTRUM"].data["COUNTS"], dtype=float))
    cell = grid[hd["LD_CELL"]]
    mu = ld.mu_for(".", cell)
    xspec.AllData.clear()
    xspec.AllModels.clear()
    xspec.AllData(arg)
    m = xspec.Model("powerlaw + gaussian")
    m.powerlaw.PhoIndex = cell["gamma"]
    m.powerlaw.norm = cell["pl_norm"]
    m.gaussian.LineE = cell["line_E"]
    m.gaussian.Sigma = cell["line_sigma"]
    m.gaussian.norm = cell["line_flux"]
    folded = np.array(m.folded(1))*cell["exposure"]
    rel = np.max(np.abs(folded - mu)/np.maximum(mu, 1e-30*mu.max() + 1e-300))
    absd = np.max(np.abs(folded - mu))
    good = n > 0
    c_ref = 2.0*np.sum(mu - n) + 2.0*np.sum(n[good]*np.log(n[good]/mu[good]))
    c_xs = xspec.Fit.statistic
    # delta C with the continuum free; line E and sigma frozen at truth
    m.gaussian.LineE.frozen = True
    m.gaussian.Sigma.frozen = True
    # null first, then the alternative from the null's best fit (P0_SPEC 6)
    m.gaussian.norm.values = [0.0, -1]
    xspec.Fit.perform()
    c_null = xspec.Fit.statistic
    best = None
    null = [m.powerlaw.PhoIndex.values[0], m.powerlaw.norm.values[0]]
    for f0 in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        m.powerlaw.PhoIndex.values = null[0]
        m.powerlaw.norm.values = null[1]
        m.gaussian.norm.values = [f0, 1e-3*f0, 0, 0, 1e10, 1e10]
        xspec.Fit.perform()
        best = xspec.Fit.statistic if best is None else min(best, xspec.Fit.statistic)
    c_alt = min(best, c_null)
    worst = max(worst, abs(c_xs - c_ref))
    print(f"{os.path.basename(arg):28s} L0 max|dmu| {absd:9.2e} (rel {rel:8.2e})"
          f"  L1 C_xs {c_xs:12.5f} C_ref {c_ref:12.5f} d {c_xs - c_ref:+9.2e}"
          f"  dC {c_null - c_alt:8.3f}")
print(f"worst |C_xs - C_ref| = {worst:.3e}")
