#!/usr/bin/env python3
"""M1-M3 summary: own-p false-positive rate, own-p and calibrated power at Z_A = 3.

    python3 summarise.py GRID.json RESULTS.csv[.gz] [MORE.csv[.gz] ...] summary.json > summary.txt

An M3 row with statistic "error" (no interval) counts as a non-detection.
The calibrated threshold is the (1 - alpha) quantile of the score in the null
cell; power is the fraction of the Z_A = 3 cell above it."""
import csv, gzip, json, math, sys
import numpy as np
from collections import defaultdict
from scipy.stats import norm
GRID, CSVS, OUT = sys.argv[1], sys.argv[2:-1], sys.argv[-1]
g={c["cell"]:c for c in json.load(open(GRID))["cells"]}
S=defaultdict(list)
for r in (r for CSV in CSVS for r in csv.DictReader(gzip.open(CSV, "rt") if CSV.endswith(".gz") else open(CSV))):
    c=g[r["cell"]]; err=r["statistic"]=="error"
    sc=-np.inf if err else float(r["value"]); p=1.0 if err else float(r["p_value"])
    S[(r["method"],r["variant"],c["response"],int(c["cont_counts"]),c["z_asimov"])].append((sc,p))
out=[]
def tab(variant, a):
    print(f"\n== {variant}, alpha = {a}: own-p false-positive rate | own-p power at Z_A=3 | calibrated power at Z_A=3   (asymptotic {norm.cdf(3-norm.isf(a)):.3f})")
    print(f"{'':10s}" + "".join(f"{m:>26s}" for m in ("M1 dC","M2 F-test","M3 F/sigma")))
    for resp in ("ccd","cal","grat"):
        for n in (100,1000,10000,100000):
            line=f"{resp:4s} {n:>6d}"
            for m in ("M1","M2","M3"):
                z0=np.array(S[(m,variant,resp,n,0)]); z3=np.array(S[(m,variant,resp,n,3)])
                fpr=np.mean(z0[:,1]<a); own=np.mean(z3[:,1]<a)
                thr=np.quantile(z0[:,0],1-a, method="higher")
                cal=np.mean(z3[:,0]>thr)
                line+=f"   {fpr:6.3f} {own:6.3f} {cal:6.3f}  "
                out.append(dict(method=m,variant=variant,response=resp,counts=n,alpha=a,fpr_own=fpr,power3_own=own,power3_cal=cal,n_null=len(z0)))
            print(line)
for v in ("V2","V1"):
    for a in (0.05,0.0027): tab(v,a)
json.dump(out, open(OUT, "w"), indent=1)
