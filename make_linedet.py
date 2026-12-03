#!/usr/bin/env python3
"""Line-detection benchmark files (P0, DRAFT 2026-12-03).

A code-neutral problem for the OpenAstronomy fitting-benchmarking group:
a power law plus a Gaussian line at a known energy, folded through three
synthetic responses (CCD, calorimeter, grating), at four exposures and seven
line strengths.  Every file is OGIP, every number is derived from this script
and P0_SPEC.md, and nothing depends on XSPEC.

    python3 make_linedet.py responses OUT          # 3 RMF + 3 ARF
    python3 make_linedet.py expected  OUT          # expected.fits + grid.json
    python3 make_linedet.py simulate  OUT CELL [--n N] [--first K] [--typei]
    python3 make_linedet.py all       OUT [--n N] [--null-n M]

`simulate` writes one type II PHA per cell (row k = realisation k), or with
--typei one type I file per realisation.  Realisation k of a cell is drawn
from numpy's PCG64 seeded with SeedSequence(MASTER_SEED, spawn_key=(r, x, w,
k)), so any realisation can be regenerated alone, in any order.  NumPy does
not promise identical Poisson streams across versions: the published FITS
files, not this script, are the reference, and grid.json records the NumPy
version and a SHA-256 of every file written.

Conventions (P0_SPEC.md says why):
  * model photon flux is integrated analytically over each response row;
  * line flux F (ph/cm^2/s) is set per cell from its Asimov significance
    (see ZA); EW = F / (K * E0**-Gamma) is recorded;
  * line sigma is 300 km/s in velocity: sigma_E = E0 * 300 / c;
  * expected counts mu_c = T * sum_rows A_row * flux_row * R[row, c];
  * the C statistic at any parameter set is 2 sum (mu - n + n ln(n/mu)).
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
from astropy.io import fits
from scipy.special import erf

MASTER_SEED = 20261203
HC = 12.398419843320026          # keV Angstrom
C_KMS = 299792.458
GAMMA = 2.0
K_PL = 0.01                      # ph/cm^2/s/keV at 1 keV
V_LINE = 300.0                   # km/s, line sigma
NCOUNTS = [1.0e2, 1.0e3, 1.0e4, 1.0e5]   # expected continuum counts, whole band
# Line strength is set per cell by its EXPECTED significance (Asimov,
# Cowan et al. 2011): Z_A = sqrt(dC_A), dC_A = 2 sum[(b+s) ln(1+s/b) - s]
# over channels, continuum b and line s at their expected values.  This
# spans the detection transition at every response and exposure; the
# equivalent width that results is recorded per cell.
ZA = [0, 1, 2, 3, 4, 5, 7]


# ---------------------------------------------------------------- responses
def _ccd_sigma(e):
    # Fano-limited CCD: w 3.65 eV, Fano 0.115, read noise 6.2 e- rms
    # -> FWHM 130 eV at 6 keV, 64 eV at 0.5 keV
    w = 3.65e-3
    return w*np.sqrt(6.2**2 + 0.115*e/w)


def _cal_sigma(e):
    return 0.005/2.3548200450309493*np.ones_like(e)      # FWHM 5 eV


def _grat_sigma(e):
    return (e*e/HC)*(0.023/2.3548200450309493)            # FWHM 0.023 A


def _ccd_area(e):
    return 400.0*(1.0 - np.exp(-(e/0.6)**3))*np.exp(-(e/8.0)**2.5)


def _cal_area(e):
    return 250.0*(1.0 - np.exp(-(e/1.5)**3))*np.exp(-(e/12.0)**3)


def _grat_area(e):
    return 40.0*np.exp(-0.5*(np.log(e/1.2)/0.45)**2)


def _grids(name):
    """Row edges (energy, ascending) and channel edges (energy, ascending)."""
    if name == "ccd":
        rows = 0.20 + 0.005*np.arange(2061)                 # 0.200-10.500
        chans = 0.30 + 0.010*np.arange(971)                 # 0.30-10.00, 970 ch
    elif name == "cal":
        rows = 1.95 + 0.0005*np.arange(16201)               # 1.950-10.050
        chans = 2.00 + 0.0005*np.arange(16001)              # 2.0-10.0, 16000 ch
    elif name == "grat":
        lam_r = 25.1 - 0.0025*np.arange(8081)               # 25.1-4.9 A
        lam_c = 25.0 - 0.005*np.arange(4001)                # 25-5 A, 4000 ch
        rows, chans = HC/lam_r, HC/lam_c
    else:
        raise ValueError(name)
    return rows[:-1], rows[1:], chans[:-1], chans[1:]


RESP = {
    "ccd":  dict(sigma=_ccd_sigma,  area=_ccd_area,  e0=6.4,
                 instrume="LD_CCD",  r=0),
    "cal":  dict(sigma=_cal_sigma,  area=_cal_area,  e0=6.4,
                 instrume="LD_CAL",  r=1),
    "grat": dict(sigma=_grat_sigma, area=_grat_area, e0=HC/12.134,
                 instrume="LD_GRAT", r=2),
}


def redistribution(name):
    """Sparse Gaussian redistribution: per row (first channel 0-based, probs)."""
    elo, ehi, clo, chi = _grids(name)
    sig = RESP[name]["sigma"]
    out = []
    for lo, hi in zip(elo, ehi):
        e = 0.5*(lo + hi)
        s = float(sig(np.array([e]))[0])
        a = max(0, int(np.searchsorted(chi, e - 8.0*s)))
        b = min(clo.size, int(np.searchsorted(clo, e + 8.0*s)) + 1)
        p = 0.5*(erf((chi[a:b] - e)/(s*math.sqrt(2.0)))
                 - erf((clo[a:b] - e)/(s*math.sqrt(2.0))))
        keep = np.nonzero(p > 1.0e-9)[0]
        if keep.size == 0:
            out.append((0, np.zeros(0)))
            continue
        out.append((a + int(keep[0]), p[keep[0]:keep[-1] + 1]))
    return out


def _common(name, nchan):
    return dict(TELESCOP="LINEDET", INSTRUME=RESP[name]["instrume"],
                FILTER="NONE", CHANTYPE="PI", DETCHANS=nchan, HDUCLASS="OGIP")


def write_responses(out):
    os.makedirs(out, exist_ok=True)
    written = []
    for name in RESP:
        elo, ehi, clo, chi = _grids(name)
        red = redistribution(name)
        ngrp = np.array([1 if p.size else 0 for _, p in red], dtype=np.int32)
        fch = np.array([f + 1 if p.size else 0 for f, p in red], dtype=np.int32)
        nch = np.array([p.size for _, p in red], dtype=np.int32)
        mat = np.array([p.astype(np.float32) for _, p in red], dtype=object)
        m = fits.BinTableHDU.from_columns([
            fits.Column("ENERG_LO", "D", array=elo, unit="keV"),
            fits.Column("ENERG_HI", "D", array=ehi, unit="keV"),
            fits.Column("N_GRP", "J", array=ngrp),
            fits.Column("F_CHAN", "J", array=fch),
            fits.Column("N_CHAN", "J", array=nch),
            fits.Column("MATRIX", "PE()", array=mat)])
        m.name = "MATRIX"
        m.header.update(_common(name, clo.size))
        m.header.update(HDUCLAS1="RESPONSE", HDUCLAS2="RSP_MATRIX",
                        HDUVERS="1.3.0", TLMIN4=1, LO_THRES=1.0e-9)
        eb = fits.BinTableHDU.from_columns([
            fits.Column("CHANNEL", "J", array=np.arange(1, clo.size + 1,
                                                        dtype=np.int32)),
            fits.Column("E_MIN", "D", array=clo, unit="keV"),
            fits.Column("E_MAX", "D", array=chi, unit="keV")])
        eb.name = "EBOUNDS"
        eb.header.update(_common(name, clo.size))
        eb.header.update(HDUCLAS1="RESPONSE", HDUCLAS2="EBOUNDS",
                         HDUVERS="1.2.0", TLMIN1=1, TLMAX1=clo.size)
        p = os.path.join(out, f"{name}.rmf")
        fits.HDUList([fits.PrimaryHDU(), m, eb]).writeto(p, overwrite=True)
        written.append(p)

        area = RESP[name]["area"](0.5*(elo + ehi))
        a = fits.BinTableHDU.from_columns([
            fits.Column("ENERG_LO", "D", array=elo, unit="keV"),
            fits.Column("ENERG_HI", "D", array=ehi, unit="keV"),
            fits.Column("SPECRESP", "E", array=area.astype(np.float32),
                        unit="cm**2")])
        a.name = "SPECRESP"
        a.header.update(_common(name, clo.size))
        a.header.update(HDUCLAS1="RESPONSE", HDUCLAS2="SPECRESP",
                        HDUVERS="1.1.0")
        p = os.path.join(out, f"{name}.arf")
        fits.HDUList([fits.PrimaryHDU(), a]).writeto(p, overwrite=True)
        written.append(p)
    return written


# ---------------------------------------------------------------- folding
def read_response(out, name):
    """Dense-free fold operator from the WRITTEN files (float32 as stored)."""
    with fits.open(os.path.join(out, f"{name}.rmf")) as h:
        m = h["MATRIX"].data
        nchan = h["EBOUNDS"].header["DETCHANS"]
        elo = np.array(m["ENERG_LO"], dtype=float)
        ehi = np.array(m["ENERG_HI"], dtype=float)
        rows = [(int(f) - 1, np.array(v, dtype=float))
                for f, v in zip(m["F_CHAN"], m["MATRIX"])]
    with fits.open(os.path.join(out, f"{name}.arf")) as h:
        area = np.array(h["SPECRESP"].data["SPECRESP"], dtype=float)
    return elo, ehi, area, rows, nchan


def fold(resp, photflux):
    elo, ehi, area, rows, nchan = resp
    c = np.zeros(nchan)
    w = area*photflux
    for (f, p), wi in zip(rows, w):
        if p.size:
            c[f:f + p.size] += wi*p
    return c


def pl_flux(elo, ehi, k=K_PL, gamma=GAMMA):
    if abs(gamma - 1.0) < 1e-12:
        return k*np.log(ehi/elo)
    return k*(ehi**(1.0 - gamma) - elo**(1.0 - gamma))/(1.0 - gamma)


def line_flux(elo, ehi, e0, sigma, f=1.0):
    s = sigma*math.sqrt(2.0)
    return f*0.5*(erf((ehi - e0)/s) - erf((elo - e0)/s))


def line_sigma(e0):
    return e0*V_LINE/C_KMS


def cell_id(name, n, za):
    return f"{name}_c1e{int(round(math.log10(n)))}_z{za}"


def asimov_dc(b, s):
    m = s > 0
    out = 2.0*np.sum(np.where(b[m] > 0,
                              (b[m] + s[m])*np.log1p(s[m]/np.maximum(b[m], 1e-300))
                              - s[m], 0.0))
    return out + 2.0*np.sum(np.where((b[m] <= 0), np.inf, 0.0))


def flux_for_z(b, unit, za):
    """Line flux whose Asimov significance is za (bisection in log flux)."""
    if za == 0:
        return 0.0
    lo, hi = 1e-12, 1.0
    while math.sqrt(asimov_dc(b, hi*unit)) < za:
        hi *= 10.0
    for _ in range(200):
        mid = math.sqrt(lo*hi)
        if math.sqrt(asimov_dc(b, mid*unit)) < za:
            lo = mid
        else:
            hi = mid
        if hi/lo < 1 + 1e-12:
            break
    return math.sqrt(lo*hi)


def build_expected(out):
    """Unit fold vectors and the cell table; writes expected.fits, grid.json."""
    hdus, cells = [fits.PrimaryHDU()], []
    for name, spec in RESP.items():
        resp = read_response(out, name)
        elo, ehi = resp[0], resp[1]
        e0 = spec["e0"]
        cont = fold(resp, pl_flux(elo, ehi))                  # counts/s, K_PL
        line = fold(resp, line_flux(elo, ehi, e0, line_sigma(e0)))  # per ph/cm2/s
        t = fits.BinTableHDU.from_columns([
            fits.Column("CHANNEL", "J", array=np.arange(1, cont.size + 1,
                                                        dtype=np.int32)),
            fits.Column("CONT_RATE", "D", array=cont, unit="count/s"),
            fits.Column("LINE_RATE_PER_FLUX", "D", array=line,
                        unit="count/s per ph/cm**2/s")])
        t.name = name.upper()
        t.header.update(LD_GAMMA=GAMMA, LD_K=K_PL, LD_E0=e0,
                        LD_SIGMA=line_sigma(e0))
        hdus.append(t)
        ctot = cont.sum()
        for xi, n in enumerate(NCOUNTS):
            expo = n/ctot
            for wi, za in enumerate(ZA):
                fl = flux_for_z(expo*cont, expo*line, za)
                ew = 1.0e3*fl/(K_PL*e0**(-GAMMA))
                cells.append(dict(
                    cell=cell_id(name, n, za), response=name, r=spec["r"],
                    x=xi, w=wi, exposure=expo, cont_counts=n, z_asimov=za,
                    ew_eV=ew,
                    gamma=GAMMA, pl_norm=K_PL, line_E=e0,
                    line_sigma=line_sigma(e0), line_flux=fl,
                    line_counts=float(expo*fl*line.sum())))
    p = os.path.join(out, "expected.fits")
    fits.HDUList(hdus).writeto(p, overwrite=True)
    return cells


def mu_for(out, cell, cache={}):
    key = (out, cell["response"])
    if key not in cache:
        with fits.open(os.path.join(out, "expected.fits")) as h:
            d = h[cell["response"].upper()].data
            cache[key] = (np.array(d["CONT_RATE"]),
                          np.array(d["LINE_RATE_PER_FLUX"]))
    cont, line = cache[key]
    return cell["exposure"]*(cont*(cell["pl_norm"]/K_PL)
                             + line*cell["line_flux"])


# ---------------------------------------------------------------- simulation
def draw(cell, k, mu):
    ss = np.random.SeedSequence(MASTER_SEED,
                                spawn_key=(cell["r"], cell["x"], cell["w"], k))
    return np.random.Generator(np.random.PCG64(ss)).poisson(mu)


def _pha_keys(cell, nchan):
    name = cell["response"]
    return dict(TELESCOP="LINEDET", INSTRUME=RESP[name]["instrume"],
                FILTER="NONE", CHANTYPE="PI", DETCHANS=nchan, HDUCLASS="OGIP",
                HDUCLAS1="SPECTRUM", HDUCLAS2="TOTAL", HDUCLAS3="COUNT",
                HDUVERS="1.2.1", EXPOSURE=cell["exposure"], BACKSCAL=1.0,
                AREASCAL=1.0, CORRSCAL=0.0, POISSERR=True,
                RESPFILE=f"{name}.rmf", ANCRFILE=f"{name}.arf",
                BACKFILE="none", CORRFILE="none", GROUPING=0, QUALITY=0,
                LD_CELL=cell["cell"], LD_GAMMA=cell["gamma"],
                LD_K=cell["pl_norm"], LD_E0=cell["line_E"],
                LD_SIGMA=cell["line_sigma"], LD_FLINE=cell["line_flux"],
                LD_EW=cell["ew_eV"], LD_SEED=MASTER_SEED)


def simulate(out, cell, n, first=0, typei=False):
    mu = mu_for(out, cell)
    nchan = mu.size
    chan = np.arange(1, nchan + 1, dtype=np.int32)
    keys = _pha_keys(cell, nchan)
    written = []
    if typei:
        for k in range(first, first + n):
            c = draw(cell, k, mu).astype(np.int32)
            h = fits.BinTableHDU.from_columns([
                fits.Column("CHANNEL", "J", array=chan),
                fits.Column("COUNTS", "J", array=c, unit="count")])
            h.name = "SPECTRUM"
            h.header.update(keys)
            h.header.update(TLMIN1=1, TLMAX1=nchan, LD_REAL=k)
            p = os.path.join(out, f"{cell['cell']}_r{k:05d}.pha")
            fits.HDUList([fits.PrimaryHDU(), h]).writeto(p, overwrite=True)
            written.append(p)
        return written
    counts = np.array([draw(cell, k, mu) for k in range(first, first + n)],
                      dtype=np.int32)
    # 16-bit where it fits; RESPFILE/ANCRFILE as per-row COLUMNS, because a
    # type II reader may take a single keyword to mean extension k for row k
    ctype, cdt = ("I", np.int16) if counts.max() < 32767 else ("J", np.int32)
    name = cell["response"]
    h = fits.BinTableHDU.from_columns([
        fits.Column("SPEC_NUM", "J", array=np.arange(first + 1, first + n + 1,
                                                     dtype=np.int32)),
        fits.Column("CHANNEL", f"{nchan}I" if nchan < 32767 else f"{nchan}J",
                    array=np.tile(chan.astype(np.int16 if nchan < 32767
                                              else np.int32), (n, 1))),
        fits.Column("COUNTS", f"{nchan}{ctype}", array=counts.astype(cdt),
                    unit="count"),
        fits.Column("RESPFILE", "16A", array=[f"{name}.rmf"]*n),
        fits.Column("ANCRFILE", "16A", array=[f"{name}.arf"]*n)])
    h.name = "SPECTRUM"
    keys = {k: v for k, v in keys.items() if k not in ("RESPFILE", "ANCRFILE")}
    h.header.update(keys)
    h.header.update(HDUCLAS4="TYPE:II", LD_FIRST=first)
    p = os.path.join(out, f"{cell['cell']}.pha")
    fits.HDUList([fits.PrimaryHDU(), h]).writeto(p, overwrite=True)
    return [p]


# ---------------------------------------------------------------- bookkeeping
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_grid(out, cells, files):
    g = dict(spec="P0_SPEC.md draft 2026-12-03", master_seed=MASTER_SEED,
             numpy=np.__version__, statistic="cstat (unbinned channels)",
             model="powerlaw + gaussian", cells=cells,
             sha256={os.path.basename(p): sha256(p) for p in sorted(files)})
    with open(os.path.join(out, "grid.json"), "w") as f:
        json.dump(g, f, indent=1)


def load_grid(out):
    with open(os.path.join(out, "grid.json")) as f:
        return json.load(f)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["responses", "expected", "simulate", "all"])
    ap.add_argument("out")
    ap.add_argument("cell", nargs="?")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--null-n", type=int, default=10000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--typei", action="store_true")
    a = ap.parse_args(argv)
    if a.what in ("responses", "all"):
        files = write_responses(a.out)
    if a.what in ("expected", "all"):
        cells = build_expected(a.out)
        files = [os.path.join(a.out, f"{n}.{x}") for n in RESP
                 for x in ("rmf", "arf")] + [os.path.join(a.out,
                                                          "expected.fits")]
        write_grid(a.out, cells, files)
    if a.what == "simulate":
        g = load_grid(a.out)
        cell = next(c for c in g["cells"] if c["cell"] == a.cell)
        for p in simulate(a.out, cell, a.n, a.first, a.typei):
            print(p)
    if a.what == "all":
        g = load_grid(a.out)
        out_files = list(files)
        for c in g["cells"]:
            n = a.null_n if c["z_asimov"] == 0 else a.n
            out_files += simulate(a.out, c, n)
        write_grid(a.out, g["cells"], out_files)


if __name__ == "__main__":
    main(sys.argv[1:])
