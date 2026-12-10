#!/usr/bin/env python3
"""M9 for the line-detection benchmark: delta C with a look-elsewhere
correction (P0_SPEC 6.2, 6.3), from run_xspec.py's V3/V4 output.

    python3 m9.py OUT.csv [OUT2.csv ...] [--c0 1] [--c1 2] [--rows m9.csv]

Reads each OUT.csv and its OUT.profiles.npz.  Pass 1 calibrates, per
(response, count level), on the null cells (Z_A = 0):
  V3   N(c0), the mean number of upcrossings of the delta-C(E) profile above
       c0 (Gross & Vitells 2010);  p(c) = 0.5 P(chi2_1 > c) + N(c0) e^-(c-c0)/2.
  V4b  the mean Euler characteristic of the excursion set {delta-C > u} of
       the 2-D (v, E) grid at u = c0 and c1, solved for N1, N2 in
       E[phi(A_u)] = 0.5 P(chi2_1 > u) + e^-u/2 (N1 + N2 sqrt(u))
       (Vitells & Gross 2011, one-sided, one degree of freedom);
       p(c) = E[phi(A_c)].  Also the 1-D form on the width-profiled
       max_v delta-C(E), which the pilot found not conservative.
  V4a  no correction: the measured false-alarm rate at delta C = 9 against
       0.5 P(chi2_1 > 9) is printed.
Pass 2 writes one row per M1 row of V3/V4b (and V4a, p_m9 empty) with the
naive, M9 and Bonferroni p-values (Bonferroni: naive p x window / observed
line FWHM, the trials of P0_SPEC 6.2's table), and prints, for the null
cells, the measured false-alarm rate against M9's prediction.
"""
import argparse
import csv
import math
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import chi2

TRIALS = {"ccd": 1.0/0.134, "cal": 1.0/0.0159, "grat": 0.150/0.0031}
CELL = re.compile(r"^(ccd|cal|grat)_c(1e\d)_z(\d+)$")


def upcross(p, c0):
    """Upcrossings of c0 along the last axis."""
    return np.sum((p[..., :-1] <= c0) & (p[..., 1:] > c0), axis=-1)


def euler(grid, u):
    """Euler characteristic V - E + F of {grid > u} on a 2-D lattice with
    4-neighbour edges and unit-square faces."""
    a = grid > u
    v = a.sum()
    e = (a[:, :-1] & a[:, 1:]).sum() + (a[:-1, :] & a[1:, :]).sum()
    f = (a[:-1, :-1] & a[:-1, 1:] & a[1:, :-1] & a[1:, 1:]).sum()
    return int(v - e + f)


def half_chi2(c):
    return 0.5*chi2.sf(c, 1) if c > 0 else 1.0


def p_gv1(c, n0, c0):
    return min(1.0, half_chi2(c) + n0*math.exp(-(c - c0)/2)) if c > 0 else 1.0


def p_gv2(c, n1, n2):
    return min(1.0, half_chi2(c) + math.exp(-c/2)*(n1 + n2*math.sqrt(c))) \
        if c > 0 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--c0", type=float, default=1.0)
    ap.add_argument("--c1", type=float, default=2.0, help="V4b: second EC level")
    ap.add_argument("--rows", default="m9.csv")
    o = ap.parse_args()

    rows, prof = [], {}
    for fn in o.csv:
        pf = os.path.splitext(fn)[0] + ".profiles.npz"
        if os.path.exists(pf):
            with np.load(pf) as d:
                prof.update({k: d[k] for k in d.files if "/" in k})
        rows += [r for r in csv.DictReader(open(fn))
                 if r["method"] == "M1" and r["variant"] in ("V3", "V4a", "V4b")
                 and r["statistic"] == "dC"]

    def group(r):
        m = CELL.match(r["cell"])
        return m.group(1), m.group(2), int(m.group(3))

    # pass 1: calibration on the null cells
    acc = defaultdict(list)
    for r in rows:
        resp, cnt, z = group(r)
        key = f"{r['cell']}/{r['realisation']}/{r['variant']}"
        if z != 0 or key not in prof:
            continue
        p = prof[key]
        if r["variant"] == "V3":
            acc[(resp, cnt, "V3")].append(upcross(p, o.c0))
        elif r["variant"] == "V4b":
            acc[(resp, cnt, "V4b")].append(
                (euler(p, o.c0), euler(p, o.c1), upcross(p.max(0), o.c0)))
    cal = {}
    print(f"calibration on the null cells (c0 = {o.c0:g}, c1 = {o.c1:g})")
    for (resp, cnt, var), v in sorted(acc.items()):
        if var == "V3":
            cal[(resp, cnt, var)] = dict(n0=float(np.mean(v)))
            print(f"  {resp} {cnt} V3   n={len(v):6d}  N(c0)={np.mean(v):.3f}")
        else:
            a = np.array(v, dtype=float)
            e0, e1, n0 = a.mean(0)
            # E[phi] - half_chi2 = e^-u/2 (N1 + N2 sqrt(u)) at u = c0, c1
            y0 = (e0 - 0.5*chi2.sf(o.c0, 1))*math.exp(o.c0/2)
            y1 = (e1 - 0.5*chi2.sf(o.c1, 1))*math.exp(o.c1/2)
            n2 = (y1 - y0)/(math.sqrt(o.c1) - math.sqrt(o.c0))
            n1 = y0 - n2*math.sqrt(o.c0)
            cal[(resp, cnt, var)] = dict(n1=n1, n2=n2, n0=n0)
            print(f"  {resp} {cnt} V4b  n={len(a):6d}  EC(c0)={e0:.3f} EC(c1)={e1:.3f}"
                  f"  N1={n1:.3f} N2={n2:.3f}  1-D N(c0)={n0:.3f}")

    # pass 2: p-values for every row
    out = []
    for r in rows:
        resp, cnt, z = group(r)
        c = float(r["value"])
        pn = half_chi2(c)
        k = cal.get((resp, cnt, r["variant"]))
        row = dict(cell=r["cell"], realisation=r["realisation"],
                   variant=r["variant"], dC=c, p_naive=pn, p_m9="", p_m9_1d="",
                   n0="", n1="", n2="", p_bonf="")
        if r["variant"] != "V4a":
            row["p_bonf"] = min(1.0, pn*TRIALS[resp])
        if k and r["variant"] == "V3":
            row.update(p_m9=p_gv1(c, k["n0"], o.c0), n0=k["n0"])
        elif k and r["variant"] == "V4b":
            row.update(p_m9=p_gv2(c, k["n1"], k["n2"]),
                       p_m9_1d=p_gv1(c, k["n0"], o.c0),
                       n0=k["n0"], n1=k["n1"], n2=k["n2"])
        out.append(row)
    with open(o.rows, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]) if out else ["cell"])
        w.writeheader()
        w.writerows(out)
    print(f"wrote {len(out)} rows to {o.rows}")

    # check on the nulls: measured false-alarm rate against the prediction
    print("null cells: measured false-alarm rate vs prediction")
    by = defaultdict(list)
    for r in out:
        resp, cnt, z = group(r)
        if z == 0:
            by[(resp, cnt, r["variant"])].append(r["dC"])
    for (resp, cnt, var), v in sorted(by.items()):
        v = np.array(v)
        for c in (4.0, 9.0, 16.0):
            meas = float(np.mean(v > c))
            k = cal.get((resp, cnt, var))
            pred = (p_gv1(c, k["n0"], o.c0) if var == "V3" else
                    p_gv2(c, k["n1"], k["n2"]) if var == "V4b" else
                    half_chi2(c)) if (k or var == "V4a") else float("nan")
            print(f"  {resp} {cnt} {var:4s} dC>{c:4.1f}: measured {meas:.2e}"
                  f" ({int(np.sum(v > c))}/{v.size})  predicted {pred:.2e}"
                  + ("  (0.5 chi2_1)" if var == "V4a" else ""))


if __name__ == "__main__":
    main()
