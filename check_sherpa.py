#!/usr/bin/env python3
"""P1 parity, Sherpa side: L0 folded counts and L1 C statistic at the truth.

    python3 check_sherpa.py OUT FILE.pha[{row}] ...

The Sherpa counterpart of check_xspec.py, with the same arguments and the same
output columns.  For each spectrum: read it with Sherpa's own OGIP reader, set
powlaw1d + normgauss1d to the cell's truth, compare Sherpa's folded model
(counts per channel) with T*mu from expected.fits, and Sherpa's cstat with
2 sum(mu - n + n ln(n/mu)) computed here.  Then fit the null (line flux frozen
at 0) and then the alternative (line flux free, >= 0, started from the null's
best fit) with the continuum free, and print delta C.  Fitting the null first
matters: an alternative fitted first from the truth can stop above the null.

Model mapping (both are integrated over each response energy bin):
  XSPEC powerlaw  PhoIndex, norm   -> powlaw1d   gamma, ampl (ref = 1 keV)
  XSPEC gaussian  LineE, Sigma, norm -> normgauss1d pos, fwhm = 2 sqrt(2 ln 2) Sigma, ampl

Type II rows: Sherpa reads a type II file as a list of spectra but does not
take the response from per-row RESPFILE / ANCRFILE columns, so the response
named in that row is attached explicitly (reported as "resp: set by hand").
"""
import math
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_linedet as ld  # noqa: E402

from sherpa.astro import io as sio  # noqa: E402
from sherpa.astro import ui  # noqa: E402
from sherpa.utils.logging import SherpaVerbosity  # noqa: E402
import sherpa  # noqa: E402

FWHM_PER_SIGMA = 2.0*math.sqrt(2.0*math.log(2.0))
ALT_STARTS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)   # line flux, ph/cm^2/s


def load(fname, row):
    """Load one spectrum as data set 1; return (counts, how the response was found)."""
    pha = sio.read_pha(fname)
    if isinstance(pha, list):                  # type II
        with fits.open(fname) as h:
            first = h["SPECTRUM"].header.get("LD_FIRST", 0)
            d = h["SPECTRUM"].data
            rmf_name = d["RESPFILE"][row - 1 - first].strip()
            arf_name = d["ANCRFILE"][row - 1 - first].strip()
        pha = pha[row - 1 - first]
        ui.set_data(1, pha)
        how = "resp: set by hand"
        if pha.get_response() == (None, None):
            ui.load_rmf(1, rmf_name)
            ui.load_arf(1, arf_name)
        else:
            how = "resp: from the row"
    else:
        ui.set_data(1, pha)
        how = "resp: from the header"
    if ui.get_rmf(1) is None or ui.get_arf(1) is None:
        raise RuntimeError(f"{fname}: no response attached")
    return np.array(ui.get_data(1).counts, dtype=float), how


def main(argv):
    out = argv[1]
    grid = {c["cell"]: c for c in ld.load_grid(out)["cells"]}
    os.chdir(out)
    ui.set_stat("cstat")
    ui.set_method("levmar")
    worst = 0.0
    print(f"Sherpa {sherpa.__version__}")
    for arg in argv[2:]:
        fname, row = (arg.split("{")[0], int(arg.split("{")[1].rstrip("}"))) \
            if "{" in arg else (arg, None)
        ui.clean()
        ui.set_stat("cstat")
        ui.set_method("levmar")
        with SherpaVerbosity("ERROR"):
            n, how = load(fname, row)
        hd = fits.getheader(fname, "SPECTRUM")
        cell = grid[hd["LD_CELL"]]
        mu = ld.mu_for(".", cell)
        with SherpaVerbosity("ERROR"):
            ui.set_analysis(1, "energy")
            ui.notice()                        # every channel, no grouping
        pl = ui.create_model_component("powlaw1d", "pl")
        g = ui.create_model_component("normgauss1d", "g")
        ui.set_source(1, pl + g)
        pl.ref = 1.0
        pl.gamma = cell["gamma"]
        pl.ampl = cell["pl_norm"]
        g.pos = cell["line_E"]
        g.fwhm = FWHM_PER_SIGMA*cell["line_sigma"]
        g.ampl = cell["line_flux"]
        folded = ui.get_data(1).eval_model(ui.get_model(1))
        rel = np.max(np.abs(folded - mu)/np.maximum(mu, 1e-30*mu.max() + 1e-300))
        absd = np.max(np.abs(folded - mu))
        good = n > 0
        c_ref = 2.0*np.sum(mu - n) + 2.0*np.sum(n[good]*np.log(n[good]/mu[good]))
        c_sh = ui.calc_stat(1)
        # delta C with the continuum free; line position and width frozen
        g.pos.freeze()
        g.fwhm.freeze()
        pl.ref.freeze()
        g.ampl.min = 0.0
        g.ampl.max = 1e10
        with SherpaVerbosity("ERROR"):
            g.ampl = 0.0
            g.ampl.freeze()
            ui.fit(1)
            c_null = ui.calc_stat(1)
            # levmar does not leave F = 0 when it starts on the bound, so
            # start the alternative from the null's continuum at several
            # positive F and keep the best (then polish with Nelder-Mead)
            g.ampl.thaw()
            null = [pl.gamma.val, pl.ampl.val]
            best = None
            for f0 in ALT_STARTS:
                pl.gamma, pl.ampl = null
                g.ampl = f0
                ui.set_method("levmar")
                ui.fit(1)
                ui.set_method("neldermead")
                ui.fit(1)
                c = ui.calc_stat(1)
                if best is None or c < best:
                    best = c
            c_alt = min(best, c_null)
        worst = max(worst, abs(c_sh - c_ref))
        print(f"{os.path.basename(arg):28s} L0 max|dmu| {absd:9.2e} (rel {rel:8.2e})"
              f"  L1 C_sh {c_sh:12.5f} C_ref {c_ref:12.5f} d {c_sh - c_ref:+9.2e}"
              f"  dC {c_null - c_alt:8.3f}  {how}")
    print(f"worst |C_sh - C_ref| = {worst:.3e}")


if __name__ == "__main__":
    main(sys.argv)
