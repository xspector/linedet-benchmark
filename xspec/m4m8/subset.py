"""M4-M8 subset (1e3 counts, Z_A 0 and 3, realisations 0-19) with M1-M3 on the same spectra.
   python3 subset.py ../../data/grid.json subset_xspec.csv ../m1m3/m1m3_xspec.csv.gz > subset.txt"""
import csv, gzip, json, sys
from collections import defaultdict
import numpy as np
g={c["cell"]:c for c in json.load(open(sys.argv[1]))["cells"]}
op=lambda f: gzip.open(f,"rt") if f.endswith(".gz") else open(f)
R=defaultdict(dict)     # (method,variant,resp,z) -> {k: row}
cells={f"{r}_c1e3_z{z}" for r in ("ccd","cal","grat") for z in (0,3)}
for f in sys.argv[2:]:
    for r in csv.DictReader(op(f)):
        if r["cell"] in cells and int(r["realisation"])<20:
            c=g[r["cell"]]; R[(r["method"],r["variant"],c["response"],c["z_asimov"])][int(r["realisation"])]=r
def score(m,r):
    if r["statistic"] in ("error","skipped"): return -np.inf if r["statistic"]=="error" else np.nan
    v=float(r["value"])
    return {"M4":-v,"M3":v}.get(m, v) if m!="M6" else -float(r["p_value"])+1e-9*v
def det(m,r,a=0.0027):
    if r["statistic"] in ("error","skipped"): return 0 if r["statistic"]=="error" else np.nan
    if m in ("M1","M2","M3","M4","M6"): return float(r["p_value"])<a
    if m=="M8": return int(r["detected"])
    return np.nan
def auc(x0,x3):
    x0,x3=np.asarray(x0),np.asarray(x3)
    return np.mean([(b>a)+0.5*(b==a) for a in x0 for b in x3])
print("1e3 continuum counts, 20 realisations per cell. det = detections out of 20 (alpha 0.0027; M8 dELPD > 2 SE).")
print("AUC = P(score at Z_A=3 > score at Z_A=0) over the 20 x 20 pairs. wall = median s per spectrum.")
for v in ("V1","V2"):
    print(f"\n== {v}\n{'':5s}{'':4s} {'det Z0':>7s} {'det Z3':>7s} {'AUC':>6s} {'med Z0':>10s} {'med Z3':>10s} {'wall':>7s}")
    for resp in ("ccd","cal","grat"):
        for m in ("M1","M2","M3","M4","M5","M6","M7","M8"):
            a0=R[(m,v,resp,0)]; a3=R[(m,v,resp,3)]
            if not a0: continue
            if any(r["statistic"]=="skipped" for r in a0.values()):
                print(f"{resp:5s}{m:4s}  (not defined for {v})"); continue
            s0=[score(m,r) for r in a0.values()]; s3=[score(m,r) for r in a3.values()]
            d0=np.nansum([det(m,r) for r in a0.values()]); d3=np.nansum([det(m,r) for r in a3.values()])
            dd = "     -" if m in ("M5","M7") else f"{int(d0):3d}/{len(a0):2d}"
            dd3= "     -" if m in ("M5","M7") else f"{int(d3):3d}/{len(a3):2d}"
            v0=np.median([float(r["value"]) for r in a0.values() if r["value"]]); v3=np.median([float(r["value"]) for r in a3.values() if r["value"]])
            w=np.median([float(r["wall_s"]) for r in list(a0.values())+list(a3.values())])
            A=auc(s0,s3) if m!="M7" else np.nan
            print(f"{resp:5s}{m:4s} {dd:>7s} {dd3:>7s} {A:6.3f} {v0:10.4g} {v3:10.4g} {w:7.1f}")
