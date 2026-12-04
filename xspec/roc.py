#!/usr/bin/env python3
"""M7: false-positive rates, calibrated thresholds, power and ROC per method,
from any code's result CSV (P0_SPEC section 8 columns).

    python3 roc.py DATA RESULTS.csv [RESULTS2.csv ...] [--alphas 0.05,0.01,0.0027]
                   [--json OUT.json]

For each (code, method, variant, response, exposure):
  * nominal false-positive rate: the fraction of Z_A = 0 realisations the
    method itself calls a detection at alpha (from p_value, or 'detected'
    where there is no p) -- is the method's own p-value right?
  * calibrated threshold: the (1 - alpha) quantile of the method's score in
    the Z_A = 0 realisations, and the power at each Z_A > 0 with it -- how
    good is the score once calibrated?  This is the ROC: one point per
    alpha, for every alpha at once from the score distributions.
  * AUC of null vs each Z_A.

The score is 'larger means more line': dC, F, F/sigma, lnB, dELPD as they
are; for P(F<=0) and p_sim, -p (ties are broken conservatively).
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict

import numpy as np

P_SCORE = {"P(F<=0)", "p_sim"}


def score(r):
    if r["statistic"] in P_SCORE:
        return -float(r["value"]) if r["value"] != "" else math.nan
    return float(r["value"]) if r["value"] not in ("", None) else math.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--alphas", default="0.05,0.01,0.0027")
    ap.add_argument("--json")
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    grid = {c["cell"]: c for c in json.load(open(f"{a.data}/grid.json"))["cells"]}
    sc = defaultdict(list)          # key -> list of (score, p, detected)
    for f in a.csv:
        for r in csv.DictReader(open(f)):
            if r["statistic"] == "error":
                continue
            c = grid[r["cell"]]
            key = (r["code"], r["method"], r["variant"], c["response"],
                   int(c["cont_counts"]), c["z_asimov"])
            p = float(r["p_value"]) if r["p_value"] not in ("", None) else math.nan
            sc[key].append((score(r), p))
    groups = sorted({k[:5] for k in sc})
    out = []
    hdr = (f"{'code':6s} {'meth':4s} {'var':3s} {'resp':4s} {'counts':>7s} "
           f"{'alpha':>7s} {'n0':>5s} {'FPR(own p)':>10s} {'thr':>10s}  power at Z_A = "
           + " ".join(f"{z:>5d}" for z in (1, 2, 3, 4, 5, 7)))
    print(hdr)
    for g in groups:
        null = np.array([s for s, _ in sc.get(g + (0,), [])], dtype=float)
        nullp = np.array([p for _, p in sc.get(g + (0,), [])], dtype=float)
        if null.size == 0:
            continue
        for al in alphas:
            fpr = float(np.mean(nullp < al)) if np.isfinite(nullp).any() else math.nan
            thr = float(np.quantile(null, 1 - al, method="higher"))
            pw = {}
            for z in (1, 2, 3, 4, 5, 7):
                s = np.array([x for x, _ in sc.get(g + (z,), [])], dtype=float)
                pw[z] = float(np.mean(s > thr)) if s.size else math.nan
            out.append(dict(code=g[0], method=g[1], variant=g[2], response=g[3],
                            counts=g[4], alpha=al, n_null=int(null.size),
                            fpr_own=fpr, threshold=thr, power=pw,
                            resolvable=bool(null.size*al >= 3)))
            print(f"{g[0]:6s} {g[1]:4s} {g[2]:3s} {g[3]:4s} {g[4]:7d} {al:7.4f} "
                  f"{null.size:5d} {fpr:10.4f} {thr:10.4g}  {'':14s}"
                  + " ".join(f"{pw[z]:5.2f}" for z in (1, 2, 3, 4, 5, 7))
                  + ("" if null.size*al >= 3 else "   (alpha below 3/n0)"))
        # AUC per Z_A
        auc = {}
        for z in (1, 2, 3, 4, 5, 7):
            s = np.array([x for x, _ in sc.get(g + (z,), [])], dtype=float)
            if s.size:
                # P(score_alt > score_null) + 0.5 P(tie)
                gt = (s[:, None] > null[None, :]).mean()
                eq = (s[:, None] == null[None, :]).mean()
                auc[z] = float(gt + 0.5*eq)
        out.append(dict(code=g[0], method=g[1], variant=g[2], response=g[3],
                        counts=g[4], auc=auc))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
