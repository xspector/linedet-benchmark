"""Own-p false-positive rate in the null cells: rate / alpha and the binomial z.

    python3 fpr_nulls.py GRID.json RESULTS.csv[.gz] [MORE.csv[.gz] ...] > fpr_nulls.txt

An M3 row with statistic "error" counts as a non-detection."""
import csv, gzip, json, sys, math
from collections import defaultdict
import numpy as np
g={c["cell"]:c for c in json.load(open(sys.argv[1]))["cells"]}
P=defaultdict(list)
for r in (r for f in sys.argv[2:] for r in csv.DictReader(gzip.open(f,"rt") if f.endswith(".gz") else open(f))):
    c=g[r["cell"]]
    if c["z_asimov"]: continue
    p=1.0 if r["statistic"]=="error" else float(r["p_value"])
    P[(r["method"],r["variant"],c["response"],int(c["cont_counts"]))].append(p)
for a in (0.05,0.01,0.0027):
    for v in ("V2","V1"):
        print(f"\n== {v}, alpha={a}: rate/alpha (binomial z), N per cell at the end of each row")
        print(f"{'':12s}"+"".join(f"{m:>18s}" for m in ("M1","M2","M3")))
        for resp in ("ccd","cal","grat"):
            for n in (100,1000,10000,100000):
                s=f"{resp:4s} {n:>6d} "
                for m in ("M1","M2","M3"):
                    p=np.array(P[(m,v,resp,n)]); N=len(p); k=(p<a).sum()
                    z=(k-N*a)/math.sqrt(N*a*(1-a))
                    s+=f"   {k/N/a:6.2f} ({z:+6.1f})"
                print(s+f"  N={N}")
