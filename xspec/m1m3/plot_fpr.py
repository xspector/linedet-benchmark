#!/usr/bin/env python3
"""Own-p false-positive rate / alpha against counts, V2.  python3 plot_fpr.py summary.json out.png"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
SUMMARY, outp = sys.argv[1], sys.argv[2]
d=json.load(open(SUMMARY))
N=min(x["n_null"] for x in d); floor=0.3/N     # a zero rate is plotted at 0.3 / N
fig,ax=plt.subplots(1,2,figsize=(10,4),sharey=False)
col={"M1":"#1f77b4","M2":"#d62728","M3":"#2ca02c"}; mk={"ccd":"o","cal":"s","grat":"^"}
lab={"M1":"M1 ΔC (Chernoff)","M2":"M2 F-test","M3":"M3 F/σ"}
for i,a in enumerate((0.05,0.0027)):
    for m in ("M1","M2","M3"):
        for r in ("ccd","cal","grat"):
            pts=sorted((x["counts"],x["fpr_own"]) for x in d if x["method"]==m and x["response"]==r and x["variant"]=="V2" and x["alpha"]==a)
            n,f=zip(*pts); f=np.array(f)
            ax[i].plot(n,np.maximum(f,floor)/a,marker=mk[r],color=col[m],label=lab[m] if r=="ccd" else None,lw=1,alpha=.85)
    ax[i].axhline(1,color="k",lw=.8,ls="--"); ax[i].set_xscale("log"); ax[i].set_yscale("log")
    ax[i].set_xlabel("continuum counts"); ax[i].set_ylabel("false-positive rate / α (own p-value)")
    ax[i].set_title(f"V2, α = {a}  ({N} nulls; 0 plotted at {floor:.0e}/α)")
ax[0].legend(fontsize=8); fig.text(0.5,0.005,"markers: ○ CCD  □ calorimeter  △ grating",ha="center",fontsize=8)
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(outp,dpi=120)
