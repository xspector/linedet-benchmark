#!/usr/bin/env python3
"""Pilot: M1 (delta C, Chernoff p) over the P0 grid, V1 and V2.

    python3 pilot/pilot_m1.py data pilot/pilot_m1.csv [--n 200] [--null-n 1000] [--cells PAT] [-j N]

Realisation k of a cell is make_linedet.draw(cell, k, mu), i.e. exactly the
counts the published files hold.  C = 2 sum(mu - n + n ln(n/mu)) (cstat).
V1: continuum fixed at truth, F >= 0 free.  V2: K, Gamma, F >= 0 free.
Line energy and width fixed at truth in both.
"""
import argparse
import fnmatch
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np                                    # noqa: E402
import scipy.sparse as sp                             # noqa: E402
from scipy.optimize import minimize, brentq           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # repository root: make_linedet.py
import make_linedet as ld                             # noqa: E402

_RESP = {}


def model_ops(data, name):
    """Sparse A (rows x chan) with A[i,c] = area_i R_ic, plus energy grid."""
    if name not in _RESP:
        elo, ehi, area, rows, nchan = ld.read_response(data, name)
        ii, jj, vv = [], [], []
        for i, ((f, p), a) in enumerate(zip(rows, area)):
            if p.size:
                ii.append(np.full(p.size, i))
                jj.append(np.arange(f, f + p.size))
                vv.append(a*p)
        A = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))),
                          shape=(len(elo), nchan))
        _RESP[name] = (A.T.tocsr(), elo, ehi)
    return _RESP[name]


def pl_and_dgamma(elo, ehi, gamma):
    """Integrated power law with K=1 and its derivative in gamma."""
    if abs(gamma - 1.0) < 1e-6:
        gamma = 1.0 + 1e-6
    a = 1.0 - gamma
    lh, ll = np.log(ehi), np.log(elo)
    eh, el = np.exp(a*lh), np.exp(a*ll)
    f = (eh - el)/a
    # d/dgamma = -d/da
    dfa = (lh*eh - ll*el)/a - (eh - el)/a**2
    return f, -dfa


def cstat(mu, n, good):
    return 2.0*(np.sum(mu - n) + np.sum(n[good]*np.log(n[good]/mu[good])))


def fit_v1(b, L, n):
    """min over F>=0 of C(b + F L). Returns (C_null, C_alt, F_hat)."""
    good = n > 0
    c0 = cstat(b, n, good)
    g0 = np.sum(L*(1.0 - n/b))
    if g0 >= 0:
        return c0, c0, 0.0

    def dC(F):
        return np.sum(L*(1.0 - n/(b + F*L)))
    hi = 1.0/L.sum()
    while dC(hi) < 0:
        hi *= 2.0
    F = brentq(dC, 0.0, hi, xtol=1e-14*hi, rtol=1e-12)
    return c0, cstat(b + F*L, n, good), F


class V2:
    def __init__(self, RT, elo, ehi, expo, L, n):
        self.RT, self.elo, self.ehi, self.expo = RT, elo, ehi, expo
        self.L, self.n, self.good = L, n, n > 0
        self.Fs = 1.0/L.sum()           # flux giving one line count

    def cont(self, gamma):
        f, d = pl_and_dgamma(self.elo, self.ehi, gamma)
        return self.expo*(self.RT @ f), self.expo*(self.RT @ d)

    def fun(self, x, with_line):
        k, gamma = x[0]*ld.K_PL, x[1]
        F = x[2]*self.Fs if with_line else 0.0
        c, dc = self.cont(gamma)
        mu = k*c + F*self.L
        mu = np.maximum(mu, 1e-300)
        C = cstat(mu, self.n, self.good)
        w = 2.0*(1.0 - self.n/mu)
        g = [np.dot(w, c)*ld.K_PL, np.dot(w, k*dc)]
        if with_line:
            g.append(np.dot(w, self.L)*self.Fs)
        return C, np.array(g)

    def fit(self, x0, with_line):
        bounds = [(1e-6, None), (-3.0, 7.0)] + ([(0.0, None)] if with_line else [])
        r = minimize(self.fun, x0, args=(with_line,), jac=True, method="L-BFGS-B",
                     bounds=bounds, options=dict(ftol=1e-15, gtol=1e-9, maxiter=2000))
        return r.fun, r.x, r.nfev


def run_cell(args):
    data, cell, nreal = args
    RT, elo, ehi = model_ops(data, cell["response"])
    expo = cell["exposure"]
    sig = ld.line_sigma(cell["line_E"])
    L = expo*(RT @ ld.line_flux(elo, ehi, cell["line_E"], sig))
    b = expo*(RT @ ld.pl_flux(elo, ehi))
    mu = b + cell["line_flux"]*L
    rows = []
    t0 = time.time()
    for k in range(nreal):
        n = ld.draw(cell, k, mu).astype(float)
        c0, c1, F1 = fit_v1(b, L, n)
        v = V2(RT, elo, ehi, expo, L, n)
        # null: profile K analytically at start, then fit (K, Gamma)
        cn, xn, en = v.fit([max(n.sum(), 1.0)/b.sum(), ld.GAMMA], False)
        # alt: start from the null best fit with a small line, and from the truth
        best = None
        for x0 in ([xn[0], xn[1], 1.0], [1.0, ld.GAMMA, max(F1/v.Fs, 1.0)]):
            ca, xa, ea = v.fit(x0, True)
            if best is None or ca < best[0]:
                best = (ca, xa, ea)
        ca, xa, ea = best
        if ca > cn:      # alt nests null: it can never be worse
            ca, xa = cn, np.array([xn[0], xn[1], 0.0])
        rows.append((cell["cell"], k, "V1", c0 - c1, F1))
        rows.append((cell["cell"], k, "V2", cn - ca, xa[2]*v.Fs))
    return cell["cell"], rows, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--null-n", type=int, default=1000)
    ap.add_argument("--cells", default="*")
    ap.add_argument("-j", type=int, default=1)
    a = ap.parse_args()
    cells = [c for c in ld.load_grid(a.data)["cells"] if fnmatch.fnmatch(c["cell"], a.cells)]
    jobs = [(a.data, c, a.null_n if c["z_asimov"] == 0 else a.n) for c in cells]
    # biggest first
    jobs.sort(key=lambda j: -(j[2]*{"cal": 16, "grat": 4, "ccd": 1}[j[1]["response"]]))
    out = open(a.out, "w")
    out.write("cell,realisation,variant,dC,F_hat\n")
    if a.j > 1:
        import multiprocessing as mp
        it = mp.get_context("fork").Pool(a.j).imap_unordered(run_cell, jobs)
    else:
        it = map(run_cell, jobs)
    for name, rows, dt in it:
        for r in rows:
            out.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.8g},{r[4]:.8g}\n")
        out.flush()
        print(f"{name:16s} {len(rows)//2:5d} real  {dt:7.1f} s", flush=True)


if __name__ == "__main__":
    main()
