#!/usr/bin/env python3
"""XSPEC reference run for the line-detection benchmark (P2): methods M1-M6, M8.

    python3 run_xspec.py DATA OUT.csv --cells PAT [--first K] [--n N]
           [--variants V1,V2] [--methods M1,M2,M3,M4,M5,M6,M8] [method options]

DATA holds the cell files (<cell>.pha, type II, row k+1 = realisation k), the
responses, and grid.json.  One CSV row per (cell, realisation, variant,
method), in the P0_SPEC section 8 columns.  M7 (ROC) is not a per-spectrum
method: it is computed afterwards from these rows (roc.py).

Model: powerlaw + gaussian, line energy and width frozen at the truth.
V1 freezes the power law at the truth; V2 frees Gamma and K.  V3 and V4
(P0_SPEC 6.2, 6.3) free the continuum as V2 does and search for the line:
  V3   E free in the window, sigma fixed at the truth;
  V4a  E fixed at E0, sigma = E v/c free, v in 0..3000 km/s;
  V4b  both free.
The alternative is the global maximum: a steppar scan over E (V3; V4b at
each v of VELS, sigma linked to E v/c) or the v grid at E0 (V4a), every
point fitting F >= 0 and the continuum free, then E and/or sigma freed
from the three best local maxima of delta C and the three best grid points
(peaks()); the lowest C is kept.
Each spectrum's delta-C grid goes to OUT.profiles.npz for M9 (m9.py).
Under V3/V4 only M1 runs; the others are written as 'skipped'.

  M1  delta C = C(null) - C(alt), alt with F >= 0; p = 0.5 P(chi2_1 > dC).
  M2  Fit.ftest on the two C values and dofs (invalid at a boundary, which
      is the point of including it).
  M3  F/sigma, F unbounded, sigma = half the delta-C = 1 interval from
      Fit.error; p = P(N(0,1) > F/sigma).
  M4  Posterior P(F <= 0) from a Goodman-Weare chain with F's prior uniform
      on [-Fmax, Fmax]; p = P(F <= 0).
  M5  ln B = ln Z(alt) - ln Z(null) by nested sampling, F uniform on
      [0, Fmax]; no nominal threshold (calibrate with M7).
  M6  Fit.simftest: p from NITER simulations of the null's best fit.
  M7  per-spectrum cross-check of the ROC: Fit.lrt power under stat lr
      (V2), giving delta* at alpha and the power; the ROC itself is roc.py.
  M8  ELPD(alt) - ELPD(null) by PSIS-LOO over channels (arviz), from chains of
      both models; value = the difference, p empty, threshold = 2 SE.

Priors (M4, M5, M8): K Jeffreys on [K0/10, 10 K0]; Gamma uniform on [0, 4];
F uniform with Fmax = FMAX_FACTOR x the Z_A = 7 line flux of the same
response and exposure.  These are NOT in P0_SPEC yet.

Every method starts from the same two fits (null first, then the alternative
started from the null), so a method never inherits a bad local minimum.
"""
import argparse
import csv
import fnmatch
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
from astropy.io import fits
from scipy.stats import chi2, norm

import xspec

ALPHA = 0.0027                       # 'detected' column; p is the full answer
Z_ALPHA = norm.isf(ALPHA)
COLS = ["cell", "realisation", "variant", "code", "code_version", "method",
        "statistic", "value", "p_value", "threshold", "detected", "F_hat",
        "F_lo", "F_hi", "E_hat", "sigma_hat", "wall_s", "n_eval"]
# parameter numbers in "powerlaw + gaussian"
P_GAM, P_K, P_E, P_SIG, P_F = 1, 2, 3, 4, 5
C_KMS = 299792.458
# V3/V4 search window and scan step (a quarter of the instrument FWHM), keV
WINDOW = {"ccd": (6.0, 7.0, 0.033), "cal": (6.0, 7.0, 0.00125),
          "grat": (0.95, 1.10, 0.00048)}
VELS = (0.0, 100.0, 300.0, 1000.0, 3000.0)   # V4 width grid, km/s
# v = 0 is evaluated as sigma = SIG_FLOOR x E (0.3 km/s), which is also the
# lower limit of a free sigma.  XSPEC's Sigma = 0 is a delta line that puts
# all the flux in the energy bin holding E; on a bin edge (E0 = 6.4 keV is
# one, in the ccd and cal grids) that is not the narrow-line limit, which
# splits the flux, and on a ccd line spectrum it added 0.17 to delta C.
SIG_FLOOR = 1e-6


def sig_of(e, v):
    return e*max(v/C_KMS, SIG_FLOOR)


def peaks(c, k=3):
    """Flat indices of the k lowest local minima of the grid c (1-D or 2-D,
    4-neighbour), then the k lowest points, without repeats.  Three starts
    at the three lowest points can all sit on one ridge and miss a second
    peak; the local minima alone can all sit at v = 0 (below)."""
    a = np.atleast_2d(c)
    pad = np.pad(a, 1, constant_values=np.inf)
    lm = np.ones(a.shape, bool)
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        lm &= a <= pad[1 + di:1 + di + a.shape[0], 1 + dj:1 + dj + a.shape[1]]
    order = np.argsort(a, axis=None, kind="stable")
    first = [int(i) for i in order if lm.flat[i]][:k]
    return first + [int(i) for i in order[:k] if i not in first]
SEARCH = ("V3", "V4a", "V4b")
SEARCH_CONT = "free"       # --search-cont fixed: V3/V4 on V1's frozen continuum
STEP_SCALE = 1.0           # --step-scale: scan step x this (checks only)


def egrid_of(resp):
    """(lo, step, n): the scan grid lo + step*[0..n], inside the window."""
    lo, hi, st = WINDOW[resp]
    st *= STEP_SCALE
    return lo, st, int((hi - lo)/st + 1e-9)


def seed_for(cell, k, method):
    """Deterministic, distinct per (cell, realisation, method)."""
    h = (cell["r"]*1000003 + cell["x"]*10007 + cell["w"]*101 + k)*31 + \
        int(method[1:])
    return 1 + (h % 2147483000)


class Spectrum:
    """One realisation loaded in XSPEC, with helpers to set up each model."""

    def __init__(self, data, cell, k, variant, fmax):
        self.cell, self.k, self.variant, self.fmax = cell, k, variant, fmax
        xspec.AllData.clear()
        xspec.AllModels.clear()
        xspec.AllChains.clear()
        xspec.AllData(f"{cell['cell']}.pha{{{k + 1 - cell.get('ld_first', 0)}}}")
        self.m = xspec.Model("powerlaw + gaussian")
        self.reset()

    def reset(self):
        c, m = self.cell, self.m
        free = self.variant != "V1" and not (self.variant in SEARCH
                                             and SEARCH_CONT == "fixed")
        m(P_GAM).values = [c["gamma"], 0.01 if free else -0.01, 0.0, 0.0, 4.0, 4.0]
        m(P_K).values = [c["pl_norm"], 1e-4*c["pl_norm"] if free else -1,
                         c["pl_norm"]/10, c["pl_norm"]/10,
                         c["pl_norm"]*10, c["pl_norm"]*10]
        if not free:
            m(P_K).frozen = True
        m(P_E).values = [c["line_E"], -1]
        m(P_SIG).values = [c["line_sigma"], -1]
        m(P_E).frozen = m(P_SIG).frozen = True

    def line(self, mode, value=None):
        """mode: 'null' (F frozen at 0), 'pos' (0..Fmax), 'signed' (-Fmax..Fmax)."""
        p = self.m(P_F)
        fm = self.fmax
        if mode == "null":
            p.values = [0.0, -1]
            p.frozen = True
            return
        lo = 0.0 if mode == "pos" else -fm
        v = value if value is not None else 0.0
        v = min(max(v, lo), fm)
        p.values = [v, 1e-3*fm, lo, lo, fm, fm]
        p.frozen = False

    def pars(self):
        return [self.m(i).values[0] for i in (P_GAM, P_K, P_F)]

    def setpars(self, v):
        for i, x in zip((P_GAM, P_K, P_F), v):
            if not self.m(i).frozen:
                self.m(i).values = x

    def nfree(self):                   # Fit.nVarPars throws when it is 0
        return sum(not self.m(i).frozen for i in (P_GAM, P_K, P_F))

    def fit(self):
        if self.nfree() > 0:           # with nothing free the statistic is
            try:                       # already current after the last change
                xspec.Fit.perform()
            except Exception as e:
                # LM pegs a parameter whose curvature is zero -- under cstat,
                # F when every channel under the line has 0 counts -- and when
                # that was the only free parameter it stops with "No variable
                # parameters" instead of returning the bound, which is the
                # optimum there (dC/dF > 0).  Recompute C at the pegged value.
                if "No variable parameters" not in str(e):
                    raise
                p = self.m(P_F)
                p.values = p.values[0]
        return xspec.Fit.statistic

    def fit_pair(self):
        """Null first, then the alternative (F >= 0) from the null and from
        one line count; keeps the lower.  Returns (C0, dof0, C1, dof1, F1, x0, x1)."""
        self.reset()
        self.line("null")
        c0 = self.fit()
        d0, x0 = xspec.Fit.dof, self.pars()
        f1 = 1.0/(self.cell["exposure"]*self.line_rate)
        best = None
        for start in (0.0, f1):
            self.setpars(x0)
            self.line("pos", start)
            c = self.fit()
            if best is None or c < best[0]:
                best = (c, self.pars())
        c1, x1 = best
        if c1 > c0:                     # the alternative nests the null
            c1, x1 = c0, [x0[0], x0[1], 0.0]
        self.setpars(x1)
        self.line("pos", x1[2])
        return c0, d0, c1, xspec.Fit.dof, x1[2], x0, x1


    # ------------------------------------------------------ V3/V4 search
    def egrid(self):
        return egrid_of(self.cell["response"])

    def set_line(self, e, sig, efree=False, sfree=False, smax=None):
        """E and sigma at given values, each frozen or free (E within the
        window, sigma within [SIG_FLOOR x E, smax])."""
        lo, st, n = self.egrid()
        pe, ps = self.m(P_E), self.m(P_SIG)
        if ps.link:
            ps.untie()
        hi = WINDOW[self.cell["response"]][1]
        pe.values = [e, 0.1*st if efree else -1, lo, lo, hi, hi]
        pe.frozen = not efree
        bot = min(sig, SIG_FLOOR*e)
        top = max(smax if smax is not None else sig, sig)
        ps.values = [sig, 0.1*st if sfree else -1, bot, bot, top, top]
        ps.frozen = not sfree

    def scan_e(self, x0, f1, v):
        """steppar over E with F >= 0 and the continuum free, from the null's
        continuum and one line count, each point started where the one before
        it ended (steppar current; at fixed E the fit has one minimum), to
        criticalDelta scan_crit: the best three points are refitted fully.
        v None: sigma fixed at the truth (V3); else sigma = E v/c (V4b).
        Returns (C[nE], F[nE])."""
        lo, st, n = self.egrid()
        c = self.cell
        self.set_line(lo, c["line_sigma"] if v is None else sig_of(lo, v),
                      efree=True, smax=WINDOW[c["response"]][1]*VELS[-1]/C_KMS)
        if v is not None:
            self.m(P_SIG).link = f"{sig_of(1.0, v)!r}*p{P_E}"
        self.setpars(x0)
        self.line("pos", f1)
        with SimTolerance(self.scan_crit):
            xspec.Fit.steppar(f"current nolog {P_E} {lo} {lo + n*st} {n}")
        cs = np.array(xspec.Fit.stepparResults("statistic"), dtype=float)
        fs = np.array(xspec.Fit.stepparResults(f"{P_F}"), dtype=float)
        return cs, fs

    def point_fit(self, x0, f1, e, sig, efree, sfree, smax):
        """Fit F >= 0 at (e, sig), either frozen or free, from the null's
        continuum and from one line count; the lower C."""
        best = None
        for start in (0.0, f1):
            self.set_line(e, sig, efree, sfree, smax)
            self.setpars(x0)
            self.line("pos", start)
            cc = self.fit()
            if best is None or cc < best[0]:
                best = (cc, self.pars(), self.m(P_E).values[0],
                        self.m(P_SIG).values[0])
        return best

    def refine(self, x0, f1, e, sg, efree, sfree):
        """point_fit with the width bound v <= VELS[-1] at the FITTED E.  A
        free sigma gets a box up to the window top x VELS[-1]/c; a result
        beyond E_hat x VELS[-1]/c is replaced by the fit on that edge (sigma
        linked to E), the constrained optimum when the free one is outside."""
        lo, st, n = self.egrid()
        vmax = VELS[-1]/C_KMS
        r = self.point_fit(x0, f1, e, sg, efree, sfree,
                           (WINDOW[self.cell["response"]][1] if efree else e)*vmax)
        if not (sfree and r[3] > r[2]*vmax*(1 + 1e-9)):
            return r
        best = None
        for start in (0.0, f1):
            self.set_line(r[2], r[2]*vmax, efree, False, None)
            self.m(P_SIG).link = f"{vmax!r}*p{P_E}"
            self.setpars(x0)
            self.line("pos", start)
            cc = self.fit()
            if best is None or cc < best[0]:
                best = (cc, self.pars(), self.m(P_E).values[0],
                        self.m(P_SIG).values[0])
        self.m(P_SIG).untie()
        return best

    def search(self, fp):
        """The V3/V4 alternative: grid, then refinement from the three best
        local maxima of delta C and the three best grid points.  Returns the fit_pair tuple with the alternative
        replaced, and sets self.found = (E_hat, sigma_hat, profile)."""
        c0, d0, _, _, _, x0, _ = fp
        c = self.cell
        f1 = 1.0/(c["exposure"]*self.line_rate)
        lo, st, n = self.egrid()
        egrid = lo + st*np.arange(n + 1)
        var = self.variant
        if var == "V3":
            cs, _ = self.scan_e(x0, f1, None)
            pts = [(cs[j], egrid[j], None) for j in peaks(cs)]
            prof = c0 - cs
            efree, sfree = True, False
        elif var == "V4a":
            e0 = c["line_E"]
            cv = np.array([self.point_fit(x0, f1, e0, sig_of(e0, v), False,
                                          False, None)[0] for v in VELS])
            pts = [(cv[i], e0, VELS[i]) for i in peaks(cv)]
            prof = c0 - cv
            efree, sfree = False, True
        else:
            grid = np.empty((len(VELS), n + 1))
            for i, v in enumerate(VELS):
                grid[i], _ = self.scan_e(x0, f1, v)
            pts = [(grid.flat[q], egrid[q % (n + 1)], VELS[q//(n + 1)])
                   for q in peaks(grid)]
            prof = c0 - grid
            efree, sfree = True, True
        # A free sigma started at the floor stays there: below the
        # resolution C is flat in sigma, and in E inside one response energy
        # bin, so LM sees no gradient.  A start at v = 0 gets twins at the
        # next two widths of the grid (100 alone missed by 0.034 on grat null
        # 1008: from there E went the wrong way).
        starts = []
        for cg, e, v in pts:
            for vv in ((v,) if v is None else (v,) + VELS[1:3] if v == 0 else (v,)):
                if (e, vv) not in starts:
                    starts.append((e, vv))
        best = None
        for e, v in starts:
            sg = c["line_sigma"] if v is None else sig_of(e, v)
            for free in (False, True):          # the grid point, then freed
                r = self.refine(x0, f1, e, sg, efree and free, sfree and free)
                if best is None or r[0] < best[0]:
                    best = r
        c1, x1, eh, sh = best
        if c1 > c0:                             # the alternative nests the null
            c1, x1 = c0, [x0[0], x0[1], 0.0]
        self.set_line(eh, sh)
        self.setpars(x1)
        self.line("pos", x1[2])
        c1 = self.fit()
        self.found = (eh if var != "V4a" else "", sh if var != "V3" else "",
                      prof.astype(np.float32))
        return c0, d0, c1, xspec.Fit.dof, x1[2], x0, x1


def line_rate_per_flux(data, cell):
    with fits.open(os.path.join(data, "expected.fits")) as h:
        return float(np.sum(h[cell["response"].upper()].data["LINE_RATE_PER_FLUX"]))


# ------------------------------------------------------------------ methods
def m1(s, fp, o):
    c0, d0, c1, d1, f1 = fp[:5]
    dc = max(c0 - c1, 0.0)
    p = 0.5*chi2.sf(dc, 1) if dc > 0 else 1.0
    r = dict(statistic="dC", value=dc, p_value=p,
             threshold=chi2.isf(2*ALPHA, 1), detected=int(p < ALPHA), F_hat=f1)
    if s.variant in SEARCH:            # p is the naive one; M9 corrects it
        r.update(E_hat=s.found[0], sigma_hat=s.found[1])
    return r


def m2(s, fp, o):
    c0, d0, c1, d1, f1 = fp[:5]
    p = xspec.Fit.ftest(c1, d1, c0, d0) if c1 < c0 else 1.0
    f = ((c0 - c1)/(d0 - d1))/(c1/d1)
    return dict(statistic="F", value=f, p_value=p, threshold="",
                detected=int(p < ALPHA), F_hat=f1)


def m3(s, fp, o):
    x1 = fp[6]
    s.setpars(x1)
    s.line("signed", x1[2])
    s.fit()
    fh = s.m(P_F).values[0]
    xspec.Fit.error(f"stop 100,0.001 1.0 {P_F}")
    lo, hi = s.m(P_F).error[:2]
    sig = 0.5*(hi - lo)
    r = fh/sig if sig > 0 else 0.0
    return dict(statistic="F/sigma", value=r, p_value=norm.sf(r),
                threshold=Z_ALPHA, detected=int(r > Z_ALPHA), F_hat=fh,
                F_lo=lo, F_hi=hi)


def priors(s, mode):
    """Jeffreys K, uniform Gamma, uniform F over its current limits."""
    xspec.Fit.bayes = "on"
    if not s.m(P_K).frozen:
        s.m(P_K).prior = "jeffreys"
    if not s.m(P_GAM).frozen:
        s.m(P_GAM).prior = "cons"
    if mode != "null":
        s.m(P_F).prior = "cons"


def run_chain(s, fn, o, seed):
    xspec.Xset.seed = seed
    xspec.AllChains.clear()
    if os.path.exists(fn):             # chain will not overwrite a file
        os.remove(fn)
    n = s.nfree()
    w = max(o.walkers, 2*n + 2)
    w += w % 2
    xspec.Chain(fn, fileType="fits", burn=o.burn*w, runLength=o.length*w,
                algorithm="gw", walkers=w)
    with fits.open(fn) as h:
        d = h[1].data
        return d


def m4(s, fp, o, tmp):
    x1 = fp[6]
    s.setpars(x1)
    s.line("signed", max(x1[2], 0.0))
    s.fit()
    priors(s, "signed")
    d = run_chain(s, os.path.join(tmp, "m4.fits"), o, seed_for(s.cell, s.k, "M4"))
    names = d.columns.names
    col = [c for c in names if c.lower().startswith("norm__5") or c.endswith("__5")]
    f = np.asarray(d[col[0]] if col else d.field(s.nfree() - 1), dtype=float)
    xspec.Fit.bayes = "off"
    p = float(np.mean(f <= 0.0))
    lo, hi = np.quantile(f, [ALPHA/2, 1 - ALPHA/2])
    return dict(statistic="P(F<=0)", value=p, p_value=p, threshold=ALPHA,
                detected=int(p < ALPHA), F_hat=float(np.median(f)), F_lo=lo,
                F_hi=hi, n_eval=f.size)


def lnz(s, mode, fn, o, seed):
    """ln Z under the priors; a model with nothing free gives ln L(point)."""
    priors(s, mode)
    if s.nfree() == 0:
        z, ze = -0.5*xspec.Fit.statistic, 0.0
    else:
        r = xspec.runNested(fn, nLive=o.nlive, dlogZTol=o.dlogz, seed=seed)
        z, ze = r.logZ, r.logZerr
    xspec.Fit.bayes = "off"
    return z, ze


def m5(s, fp, o, tmp):
    x0, x1 = fp[5], fp[6]
    sd = seed_for(s.cell, s.k, "M5")
    s.setpars(x0)
    s.line("null")
    s.fit()
    z0, e0 = lnz(s, "null", os.path.join(tmp, "m5n.fits"), o, sd)
    s.setpars(x1)
    s.line("pos", x1[2])
    s.fit()
    z1, e1 = lnz(s, "pos", os.path.join(tmp, "m5a.fits"), o, sd + 1)
    return dict(statistic="lnB", value=z1 - z0, p_value="", threshold="",
                detected="", F_hat=x1[2], F_lo="", F_hi=math.hypot(e0, e1))


class SimTolerance:
    """criticalDelta for the simulation refits of M6/M7.  Simulated statistics
    need no better than 0.01.  Before heasoft e07dc18bec this was also a
    workaround: LM crept towards a hard limit without pegging, and lrt's
    forced query YES let it run unbounded (2 of 100 CCD simulations took
    30-40 s at 1e-6).  With that fix both settings take ~0.03 s."""
    def __init__(self, crit):
        self.crit = crit

    def __enter__(self):
        self.saved = xspec.Fit.criticalDelta
        xspec.Fit.criticalDelta = self.crit

    def __exit__(self, *a):
        xspec.Fit.criticalDelta = self.saved


def m6(s, fp, o):
    x1 = fp[6]
    s.setpars(x1)
    s.line("pos", x1[2])
    s.fit()
    with SimTolerance(o.sim_crit):
        r = xspec.Fit.simftest(2, o.niter, seed=seed_for(s.cell, s.k, "M6"))
    p = float(r["p"])
    return dict(statistic="p_sim", value=float(r["observed"]), p_value=p,
                threshold="", detected=int(p < ALPHA) if o.niter*ALPHA >= 3 else "",
                F_hat=x1[2], n_eval=int(r["simulations"]))


def m7(s, fp, o):
    """Cross-check for the ROC: Fit.lrt with power under stat lr, for this
    spectrum: delta* at ALPHA from simulations of the null's best fit, and
    the power from simulations of the alternative's.  V2 only (lrt refits
    the null model expression from scratch, so the continuum is free)."""
    if s.variant != "V2":
        return dict(statistic="skipped", value="", p_value="", threshold="V1")
    x1 = fp[6]
    s.setpars(x1)
    s.line("pos", x1[2])
    s.fit()
    with SimTolerance(o.sim_crit):
        r = xspec.Fit.lrt(o.niter, "powerlaw", None, seed=seed_for(s.cell, s.k, "M7"),
                          power=True, alpha=[ALPHA])
    t = r["thresholds"][0]
    return dict(statistic="power", value=float(t["power"]), p_value=float(r["p"]),
                threshold=float(t["delta"]), detected=int(r["observed"] > t["delta"]),
                F_hat=x1[2], n_eval=int(r["simulations"]))


LOO_BLOCK = 256                        # channels per az.loo call (M8)


def pointwise_fixed(s):
    """-0.5 x each channel's cstat term at the current (fixed) model."""
    mu = np.array(s.m.folded(1))*s.cell["exposure"]
    n = np.array(xspec.AllData(1).values)*s.cell["exposure"]
    t = mu - n
    g = n > 0
    t[g] += n[g]*np.log(n[g]/mu[g])
    return -t                          # -0.5 x 2(...)


def loo_pointwise(o):
    """PSIS-LOO per channel from the loaded chain.  Channels whose
    log-likelihood is the same at every draw (no line or continuum leverage
    there) are exact: arviz cannot Pareto-smooth them, and need not."""
    import arviz as az
    from xspec import arviz as xaz
    dt = xaz.from_chain(thin=o.thin)
    ll = dt["log_likelihood"].to_dataset()
    name = list(ll.data_vars)[0]
    v = ll[name]
    dim = [d for d in v.dims if d not in ("chain", "draw")][0]
    a = v.values.reshape(-1, v.shape[-1])
    # max - min and max|.| from the two column reductions: np.ptp is the same
    # max - min, and np.abs(a) would be a temporary as large as the array
    mx, mn = a.max(axis=0), a.min(axis=0)
    keep = mx - mn > 1e-12*np.maximum(np.maximum(np.abs(mx), np.abs(mn)), 1e-300)
    out = a[0].copy()                  # the constant channels
    del a
    # PSIS smooths each channel on its own, so blocks of channels give the
    # same answer as one call; arviz copies its input several times, and one
    # call on every bin (8000 draws x 16000 bins for cal) peaked at 3.4 GB
    k = 0.0
    idx = np.flatnonzero(keep)
    for i in range(0, idx.size, LOO_BLOCK):
        blk = idx[i:i + LOO_BLOCK]
        dt["log_likelihood"] = ll.isel({dim: blk})
        lo = az.loo(dt, pointwise=True)
        out[blk] = np.asarray(lo.elpd_i).ravel()
        k = max(k, float(np.max(np.asarray(lo.pareto_k))))
    return out, k


def m8(s, fp, o, tmp):
    x0, x1 = fp[5], fp[6]
    sd = seed_for(s.cell, s.k, "M8")
    pw, kmax = {}, 0.0
    for mode, x, tag in (("null", x0, "n"), ("pos", x1, "a")):
        s.setpars(x)
        s.line(mode, x[2] if mode == "pos" else None)
        s.fit()
        if s.nfree() == 0:             # nothing to integrate: ELPD = ln L
            pw[tag] = pointwise_fixed(s)
            continue
        priors(s, mode)
        run_chain(s, os.path.join(tmp, f"m8{tag}.fits"), o, sd + (tag == "a"))
        pw[tag], k = loo_pointwise(o)
        kmax = max(kmax, k)
        xspec.Fit.bayes = "off"
    diff = pw["a"] - pw["n"]
    d = float(diff.sum())
    se = float(np.sqrt(diff.size*np.var(diff)))
    return dict(statistic="dELPD", value=d, p_value="", threshold=2*se,
                detected=int(d > 2*se), F_hat=x1[2], F_lo=se, F_hi=kmax)


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--cells", default="*")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--variants", default="V1,V2")
    ap.add_argument("--methods", default="M1,M2,M3,M4,M5,M6,M8")
    ap.add_argument("--fmax-factor", type=float, default=3.0)
    ap.add_argument("--walkers", type=int, default=16)
    ap.add_argument("--length", type=int, default=2000, help="steps per walker kept")
    ap.add_argument("--burn", type=int, default=500, help="steps per walker burnt")
    ap.add_argument("--thin", type=int, default=4, help="M8: thin draws for LOO")
    ap.add_argument("--nlive", type=int, default=400)
    ap.add_argument("--dlogz", type=float, default=0.1)
    ap.add_argument("--niter", type=int, default=1000, help="M6 simulations")
    ap.add_argument("--sim-crit", type=float, default=0.01,
                    help="M6/M7: criticalDelta for the simulation refits")
    ap.add_argument("--scan-crit", type=float, default=1e-3,
                    help="V3/V4: criticalDelta for the grid fits")
    ap.add_argument("--search-cont", choices=("free", "fixed"), default="free",
                    help="V3/V4 continuum: free as in V2 (the spec), or "
                         "frozen at the truth as in V1 (parity checks)")
    ap.add_argument("--step-scale", type=float, default=1.0,
                    help="V3/V4: scan step x this (0.5 halves it; checks only)")
    o = ap.parse_args()
    global SEARCH_CONT, STEP_SCALE
    SEARCH_CONT, STEP_SCALE = o.search_cont, o.step_scale

    data = os.path.abspath(o.data)
    o.out = os.path.abspath(o.out)
    grid = json.load(open(os.path.join(data, "grid.json")))
    cells = [c for c in grid["cells"] if fnmatch.fnmatch(c["cell"], o.cells)]
    missing = [c["cell"] for c in cells
               if not os.path.exists(os.path.join(data, c["cell"] + ".pha"))]
    if missing:                        # XSPEC would sit at a filename prompt
        print(f"skipping {len(missing)} cell(s) with no file: "
              + ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else ""),
              file=sys.stderr)
        cells = [c for c in cells if c["cell"] not in missing]
    for c in cells:                    # a file holding realisations K.. (LD_FIRST = K)
        c["ld_first"] = int(fits.getheader(os.path.join(data, c["cell"] + ".pha"),
                                           "SPECTRUM").get("LD_FIRST", 0))
    z7 = {(c["response"], c["x"]): c["line_flux"] for c in grid["cells"]
          if c["z_asimov"] == 7}
    methods = o.methods.split(",")
    xspec.Xset.chatter = 0
    xspec.Xset.logChatter = 0
    xspec.Fit.statMethod = "cstat"
    xspec.Fit.query = "yes"
    xspec.Fit.nIterations = 1000
    xspec.Fit.criticalDelta = 1e-6
    version = xspec.Xset.version[1] if isinstance(xspec.Xset.version, tuple) \
        else str(xspec.Xset.version)
    os.chdir(data)
    new = not os.path.exists(o.out) or os.path.getsize(o.out) == 0
    fh = open(o.out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=COLS)
    if new:
        w.writeheader()
    tmp = tempfile.mkdtemp(prefix="linedet_")
    prof = {}
    pfile = os.path.splitext(o.out)[0] + ".profiles.npz"

    def save_profiles():
        """Profiles of every V3/V4 spectrum, merged into OUT.profiles.npz:
        key cell/realisation/variant -> delta-C on the grid (V3 [nE], V4a
        [nv], V4b [nv, nE]); egrid_<resp> and vels give the axes."""
        if not prof:
            return
        old = dict(np.load(pfile)) if os.path.exists(pfile) else {}
        old.update(prof)
        for r in WINDOW:
            lo, st, n = egrid_of(r)
            old[f"egrid_{r}"] = lo + st*np.arange(n + 1)
        old["vels"] = np.array(VELS)
        tmpf = pfile + ".tmp.npz"
        np.savez_compressed(tmpf, **old)
        os.replace(tmpf, pfile)
        prof.clear()

    for cell in cells:
        fmax = o.fmax_factor*z7[(cell["response"], cell["x"])]
        lr = line_rate_per_flux(data, cell)
        for k in range(o.first, o.first + o.n):
            for var in o.variants.split(","):
                t = time.time()
                s = Spectrum(data, cell, k, var, fmax)
                s.line_rate = lr
                s.scan_crit = o.scan_crit
                fp = s.fit_pair()
                if var in SEARCH:
                    fp = s.search(fp)
                    prof[f"{cell['cell']}/{k}/{var}"] = s.found[2]
                tfit = time.time() - t
                for mth in methods:
                    t = time.time()
                    if var in SEARCH and mth != "M1":
                        r = dict(statistic="skipped", value="", p_value="",
                                 threshold=f"{var}: M1 only")
                        row = dict(cell=cell["cell"], realisation=k, variant=var,
                                   code="xspec", code_version=version, method=mth)
                        row.update(r)
                        w.writerow({c: row.get(c, "") for c in COLS})
                        continue
                    try:
                        f = {"M1": m1, "M2": m2, "M3": m3, "M6": m6, "M7": m7}.get(mth)
                        r = f(s, fp, o) if f else \
                            {"M4": m4, "M5": m5, "M8": m8}[mth](s, fp, o, tmp)
                        s.m = xspec.AllModels(1)     # lrt reinstalls the model
                    except Exception as e:               # record, carry on
                        r = dict(statistic="error", value="", p_value="",
                                 detected="", threshold=str(e)[:200])
                        xspec.Fit.bayes = "off"
                        s.m = xspec.AllModels(1)
                    row = dict(cell=cell["cell"], realisation=k, variant=var,
                               code="xspec", code_version=version, method=mth,
                               wall_s=round(time.time() - t + (tfit if mth == "M1" else 0), 3))
                    row.update(r)
                    w.writerow({c: row.get(c, "") for c in COLS})
                    fh.flush()
                    print(f"{cell['cell']} {k} {var} {mth} {row['statistic']}="
                          f"{row['value']} p={row['p_value']} {row['wall_s']} s",
                          flush=True)
        save_profiles()


if __name__ == "__main__":
    main()
