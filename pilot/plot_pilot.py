#!/usr/bin/env python3
"""Pilot summary: detection fraction vs Z_A, and false-positive rates.

    python3 pilot/plot_pilot.py data pilot/pilot_m1.csv pilot/pilot   (needs matplotlib)
"""
import csv
import json
import math
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import norm, chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data, csvf, pre = sys.argv[1:4]
grid = {c["cell"]: c for c in json.load(open(f"{data}/grid.json"))["cells"]}
dc = defaultdict(list)
for r in csv.DictReader(open(csvf)):
    dc[(r["cell"], r["variant"])].append(float(r["dC"]))

ALPHAS = [0.05, 0.01, 0.0027]
# Chernoff: p = 0.5 P(chi2_1 > dC); detect if p < alpha  <=>  dC > chi2.isf(2 alpha, 1)
THR = {a: chi2.isf(2*a, 1) for a in ALPHAS}
RESP = [("ccd", "CCD (6.4 keV)"), ("cal", "Calorimeter (6.4 keV)"),
        ("grat", "Grating (1.02 keV)")]
NC = [100, 1000, 10000, 100000]
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MK = ["o", "s", "^", "D"]
ZA = [0, 1, 2, 3, 4, 5, 7]


def frac(cell, var, a):
    d = np.array(dc[(cell, var)])
    k, n = int(np.sum(d > THR[a])), d.size
    return k, n


def wilson(k, n, z=1.0):
    p = k/n
    den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    h = z*math.sqrt(p*(1 - p)/n + z*z/(4*n*n))/den
    return c - h, c + h


def figure(a, fname):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666",
                         "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666"})
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    zz = np.linspace(0, 7.3, 200)
    za_thr = norm.isf(a)
    for i, var in enumerate(["V1", "V2"]):
        for j, (r, title) in enumerate(RESP):
            ax = axs[i, j]
            ax.plot(zz, norm.cdf(zz - za_thr), color="#9c9c9c", lw=2, ls="--",
                    label=r"Asimov: $\Phi(Z_A - z_\alpha)$", zorder=1)
            ax.axhline(a, color="#c8c8c8", lw=1, zorder=0)
            for x, nc in enumerate(NC):
                ys, lo, hi = [], [], []
                for za in ZA:
                    cell = f"{r}_c1e{int(math.log10(nc))}_z{za}"
                    k, n = frac(cell, var, a)
                    l, h = wilson(k, n)
                    ys.append(k/n); lo.append(k/n - l); hi.append(h - k/n)
                off = (x - 1.5)*0.07
                ax.errorbar(np.array(ZA) + off, ys, yerr=[lo, hi], color=COL[x],
                            marker=MK[x], ms=5, lw=2, capsize=0, elinewidth=1,
                            markeredgecolor="white", markeredgewidth=0.8,
                            label=f"{nc:.0e} cts".replace("e+0", "e"), zorder=3)
            ax.set_ylim(-0.02, 1.02)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_xticks(ZA)
            ax.grid(True, color="#efefef", lw=0.8, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=11, color="#191919")
            if j == 0:
                ax.set_ylabel(f"{var}: {'continuum fixed' if var == 'V1' else 'continuum free'}"
                              "\ndetection fraction")
            if i == 1:
                ax.set_xlabel(r"Asimov significance $Z_A$")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(rf"M1 ($\Delta C$, Chernoff p) detection fraction at $\alpha$ = {a}"
                 "  (200 realisations per cell, 1000 at $Z_A$ = 0; bars are 1$\\sigma$)",
                 y=0.925, fontsize=10, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(fname, dpi=150)
    plt.close(fig)


for a in ALPHAS:
    figure(a, f"{pre}_alpha{a}.png")

# tables
print("False-positive rate at Z_A = 0 (expected = alpha):")
print(f"{'cell':14s} {'var':3s} " + " ".join(f"{'a=' + str(a):>16s}" for a in ALPHAS))
for r, _ in RESP:
    for nc in NC:
        cell = f"{r}_c1e{int(math.log10(nc))}_z0"
        for var in ("V1", "V2"):
            s = []
            for a in ALPHAS:
                k, n = frac(cell, var, a)
                s.append(f"{k:4d}/{n} {k/n:.4f}")
            print(f"{cell:14s} {var:3s} " + " ".join(f"{x:>16s}" for x in s))
print("\nFraction with dC = 0 exactly at Z_A = 0 (Chernoff predicts 0.5):")
for r, _ in RESP:
    for nc in NC:
        cell = f"{r}_c1e{int(math.log10(nc))}_z0"
        print(f"  {cell:14s} " + "  ".join(
            f"{v} {np.mean(np.array(dc[(cell, v)]) < 1e-6):.3f}" for v in ("V1", "V2")))
print("\nMedian sqrt(dC) vs Z_A (V2):")
print(f"{'cell':10s} " + " ".join(f"{z:>6d}" for z in ZA))
for r, _ in RESP:
    for nc in NC:
        row = [np.median(np.sqrt(np.maximum(dc[(f'{r}_c1e{int(math.log10(nc))}_z{z}', 'V2')], 0)))
               for z in ZA]
        print(f"{r}_c1e{int(math.log10(nc)):d}    " + " ".join(f"{v:6.2f}" for v in row))
print("\nEW (eV) of the Z_A = 3 cells:")
for r, _ in RESP:
    print("  " + r + ": " + ", ".join(
        f"{nc:.0e}: {grid[f'{r}_c1e{int(math.log10(nc))}_z3']['ew_eV']:.3g}" for nc in NC))
