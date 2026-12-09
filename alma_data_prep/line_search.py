"""Moment-8 line search of a continuum-subtracted cube at several widths.

A moment-8 map of single channels dilutes a broad line, so the cube is
averaged over overlapping windows of each trial width first. Channels much
noisier than the median are left out, and so are the EDGE_KMS next to them
and to the ends of each spw, where the continuum subtraction fails. The same search on the inverted cube
gives the number of false detections. `lines` picks the candidates that are
lines. Writes to OUT_DIR:

    candidates.csv            peaks above the threshold
    moment8_<width>kms.fits   peak S/N map of each width
    line_search.png           maps and candidate spectra

Needs no CASA:  python line_search.py CUBE OUT_DIR [--widths 70 250 500]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import curve_fit

C_KMS = 299792.458
CO10_GHZ = 115.271203
WIDTHS_KMS = (70.0, 250.0, 500.0)  # narrowest = FWHM_KMS_MIN of export_cube
SIGMA = 6.0
PB_MIN = 0.2
EDGE_KMS = 500.0
FWHM_MAX_KMS = 3000.0  # broader is continuum left over, not a line
CONT_MAX = 20  # a brighter continuum source leaves residuals, in rms
MAX_RMS = 1.5  # times the median channel rms
DISH_M = 12.0


class Cube:
    def __init__(self, path):
        with fits.open(path) as hdul:
            self.header = hdul[0].header
            self.data = np.squeeze(hdul[0].data).astype(np.float32)
            if "BMAJ" in self.header:
                self.beam = self.header["BMAJ"] * 3600
            else:
                bmaj = hdul[1].data["BMAJ"]
                self.beam = float(np.median(bmaj[bmaj > 0]))
        h = self.header
        self.chan = h["CDELT3"] / 1e9
        self.freq = (h["CRVAL3"] / 1e9 + self.chan
                     * (np.arange(len(self.data)) + 1 - h["CRPIX3"]))
        self.cell = h["CDELT2"] * 3600
        self.wcs = WCS(h).celestial
        ny, nx = self.data.shape[1:]
        yy, xx = np.mgrid[:ny, :nx]
        self.east = -(xx + 1 - h["CRPIX1"]) * self.cell
        self.north = (yy + 1 - h["CRPIX2"]) * self.cell
        self.rms = np.nanstd(self.data, axis=(1, 2))
        good = self.rms > 0
        good &= self.rms < MAX_RMS * np.median(self.rms[good])
        edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
        # (first, last + 1) of each stretch of good channels
        self.runs = edges.reshape(-1, 2)

    def pb(self, freq):
        """Primary-beam response over the map."""
        wavelength = C_KMS * 1e3 / (freq * 1e9)
        fwhm = np.rad2deg(1.13 * wavelength / DISH_M) * 3600
        r2 = self.east ** 2 + self.north ** 2
        return np.exp(-4 * np.log(2) * r2 / fwhm ** 2)


def moment8(cube, width):
    """Peak S/N map of the cube averaged over `width` km/s, the frequency
    of each peak, and the peak S/N map of the inverted cube."""
    shape = cube.data.shape[1:]
    best, worst = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    freq = np.zeros(shape)
    for lo, hi in cube.runs:
        dv = abs(cube.chan) / cube.freq[lo:hi].mean() * C_KMS
        n = max(1, round(width / dv))
        edge = round(EDGE_KMS / dv)
        lo, hi = lo + edge, hi - edge
        if hi - lo < n:
            continue
        csum = np.cumsum(np.nan_to_num(cube.data[lo:hi]), axis=0,
                         dtype=np.float64)
        for i in range(0, hi - lo - n + 1, max(1, n // 4)):
            img = csum[i + n - 1] - (csum[i - 1] if i else 0)
            img = img / img.std()
            up = img > best
            best[up] = img[up]
            freq[up] = cube.freq[lo + i:lo + i + n].mean()
            worst = np.maximum(worst, -img)
    return best, freq, worst


def peaks(cube, snr, sigma):
    """Pixels (y, x) of the peaks above `sigma`, one per beam."""
    inside = cube.pb(np.median(cube.freq)) > PB_MIN
    left = np.where(inside, snr, 0)
    out = []
    while left.max() > sigma:
        y, x = np.unravel_index(left.argmax(), left.shape)
        out.append((y, x))
        r = np.hypot(cube.east - cube.east[y, x],
                     cube.north - cube.north[y, x])
        left[r < cube.beam] = 0
    return out


def search(cube, widths, sigma):
    """Candidates merged over the widths (highest S/N kept), the maps, and
    the peaks of the inverted cube."""
    found, maps, false = [], {}, []
    for width in widths:
        snr, freq, inverted = moment8(cube, width)
        maps[width] = snr
        found += [dict(y=y, x=x, snr=float(snr[y, x]), width=width,
                       freq=float(freq[y, x]))
                  for y, x in peaks(cube, snr, sigma)]
        false += [(width, float(inverted[p]))
                  for p in peaks(cube, inverted, sigma)]
    kept = []
    for c in sorted(found, key=lambda c: -c["snr"]):
        if not any(np.hypot(c["x"] - k["x"], c["y"] - k["y"]) * cube.cell
                   < cube.beam
                   and abs(c["freq"] - k["freq"]) / c["freq"] * C_KMS
                   < max(c["width"], k["width"]) for k in kept):
            kept.append(c)
    for c in kept:
        c["snr_by_width"] = {
            w: float(m[max(0, c["y"] - 2):c["y"] + 3,
                       max(0, c["x"] - 2):c["x"] + 3].max())
            for w, m in maps.items()}
    return kept, maps, false


def gauss(f, amp, centre, sig):
    return amp * np.exp(-0.5 * ((f - centre) / sig) ** 2)


def fit_line(cube, c):
    """Gaussian fit of the peak-pixel spectrum, started at the window in
    which the candidate was found; mJy, GHz, km/s."""
    lo, hi = next(r for r in cube.runs
                  if cube.freq[r[0]] - 1e-6 <= c["freq"]
                  <= cube.freq[r[1] - 1] + 1e-6)
    f, rms = cube.freq[lo:hi], cube.rms[lo:hi] * 1e3
    spec = cube.data[lo:hi, c["y"], c["x"]] * 1e3
    w = c["width"] / C_KMS * c["freq"]
    use = np.abs(f - c["freq"]) < max(3 * w, 1000 / C_KMS * c["freq"])
    start = [spec[np.abs(f - c["freq"]) <= w / 2].mean(), c["freq"],
             w / 2.355]
    try:
        par, cov = curve_fit(
            gauss, f[use], spec[use], start, sigma=rms[use],
            absolute_sigma=True,
            bounds=([0, c["freq"] - w, abs(cube.chan) / 2.355],
                    [np.inf, c["freq"] + w, 3 * w]))
    except (RuntimeError, ValueError):
        return None
    err = np.sqrt(np.diag(cov))
    kms = 2.3548 * C_KMS / par[1]
    flux = par[0] * par[2] * np.sqrt(2 * np.pi) * C_KMS / par[1]
    rel = np.sqrt((cov[0, 0] / par[0] ** 2 + cov[2, 2] / par[2] ** 2
                   + 2 * cov[0, 2] / par[0] / par[2]))
    return dict(amp=par[0], centre=par[1], sig=par[2], fwhm=par[2] * kms,
                fwhm_err=err[2] * kms, centre_err=err[1], flux=flux,
                flux_err=flux * rel)


def write_csv(path, cube, cands, widths):
    rows = []
    for i, c in enumerate(cands, 1):
        y, x, fit = c["y"], c["x"], c["fit"]
        pb = cube.pb(c["freq"])[y, x]
        sky = cube.wcs.pixel_to_world(x, y).to_string(
            "hmsdms", sep=":", precision=2).split()
        row = dict(id=i, ra=sky[0], dec=sky[1],
                   east_arcsec=f"{cube.east[y, x]:.1f}",
                   north_arcsec=f"{cube.north[y, x]:.1f}", pb=f"{pb:.2f}",
                   snr=f"{c['snr']:.2f}", width_kms=f"{c['width']:.0f}",
                   freq_GHz=f"{c['freq']:.4f}")
        row.update({f"snr_{w:.0f}kms": f"{c['snr_by_width'][w]:.2f}"
                    for w in widths})
        names = ("fit_GHz", "fit_fwhm_kms", "fit_fwhm_err_kms",
                 "flux_mJykms_pbcor", "flux_err", "z_if_CO10")
        vals = ("",) * len(names) if fit is None else (
            f"{fit['centre']:.4f}", f"{fit['fwhm']:.0f}",
            f"{fit['fwhm_err']:.0f}", f"{fit['flux'] / pb:.1f}",
            f"{fit['flux_err'] / pb:.1f}",
            f"{CO10_GHZ / fit['centre'] - 1:.4f}")
        row.update(zip(names, vals))
        rows.append(row)
        c["pb"] = pb
    if rows:
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    elif os.path.exists(path):
        os.remove(path)
    return rows


def plot(path, cube, cands, maps, title, nmax=6):
    shown = cands[:nmax]
    nrow = 1 + (len(shown) + 2) // 3
    fig, axes = plt.subplots(nrow, 3, figsize=(15, 4.6 * nrow),
                             squeeze=False, layout="constrained")
    ext = [cube.east[0, 0] + cube.cell / 2, cube.east[0, -1] - cube.cell / 2,
           cube.north[0, 0] - cube.cell / 2,
           cube.north[-1, 0] + cube.cell / 2]
    pb = cube.pb(np.median(cube.freq))
    for ax, (width, snr) in zip(axes[0], maps.items()):
        im = ax.imshow(snr, origin="lower", extent=ext, cmap="inferno",
                       vmin=3, vmax=7)
        ax.contour(pb, [PB_MIN, 0.5], colors="w", linewidths=.7,
                   linestyles=["--", ":"], extent=ext)
        fig.colorbar(im, ax=ax, label="peak S/N", shrink=.8)
        for i, c in enumerate(cands, 1):
            e, n = cube.east[c["y"], c["x"]], cube.north[c["y"], c["x"]]
            ax.plot(e, n, "x", color="cyan", ms=8, mew=1.6)
            ax.annotate(str(i), (e, n), xytext=(6, 4), color="cyan",
                        textcoords="offset points", weight="bold")
        ax.set(title=f"{title}, {width:.0f} km/s",
               xlabel="RA offset [arcsec]", ylabel="Dec offset [arcsec]")
    for ax in axes[1:].flat:
        ax.set_visible(False)
    for i, (ax, c) in enumerate(zip(axes[1:].flat, shown), 1):
        ax.set_visible(True)
        dv = abs(cube.chan) / c["freq"] * C_KMS
        nb = max(1, round(c["width"] / 4 / dv))
        for lo, hi in cube.runs:
            n = (hi - lo) // nb
            if n == 0:
                continue
            part = slice(lo, lo + n * nb)
            v = (cube.freq[part].reshape(n, nb).mean(1) / c["freq"]
                 - 1) * -C_KMS
            s = cube.data[part, c["y"], c["x"]].reshape(n, nb).mean(1)
            e = cube.rms[part].reshape(n, nb).mean(1) / np.sqrt(nb)
            ax.fill_between(v, -e * 1e3, e * 1e3, step="mid", color="0.85")
            ax.step(v, s * 1e3, where="mid", color="C0")
        if c["fit"]:
            v = np.linspace(-2500, 2500, 1000)
            ax.plot(v, gauss(c["freq"] * (1 - v / C_KMS), c["fit"]["amp"],
                             c["fit"]["centre"], c["fit"]["sig"]), "C1")
        ax.axhline(0, color="k", lw=.7)
        ax.set(xlim=(-2500, 2500), xlabel="Velocity offset [km/s]",
               ylabel="mJy/beam", title=f"{i}: {c['freq']:.3f} GHz, "
               f"{c['snr']:.1f} sigma at {c['width']:.0f} km/s")
    fig.savefig(path, dpi=80)
    plt.close(fig)


def run(cube_path, out_dir, widths=WIDTHS_KMS, sigma=SIGMA, title=""):
    os.makedirs(out_dir, exist_ok=True)
    cube = Cube(cube_path)
    cands, maps, false = search(cube, widths, sigma)
    for c in cands:
        c["fit"] = fit_line(cube, c)
    cands = [c for c in cands
             if not c["fit"] or c["fit"]["fwhm"] < FWHM_MAX_KMS]
    rows = write_csv(os.path.join(out_dir, "candidates.csv"), cube, cands,
                     widths)
    hdr = cube.wcs.to_header()
    hdr["BUNIT"] = "SNR"
    for width, snr in maps.items():
        fits.writeto(os.path.join(out_dir, f"moment8_{width:.0f}kms.fits"),
                     snr, hdr, overwrite=True)
    plot(os.path.join(out_dir, "line_search.png"), cube, cands, maps, title)
    print(f"[line_search] {title}: {len(rows)} candidate(s); inverted cube: "
          f"{[(w, round(s, 2)) for w, s in false]}", flush=True)
    for row in rows:
        print("  ", list(row.values()), flush=True)
    return cube, cands


def lines(cube, cands, continuum):
    """Records for LineSubtractor of the candidates that are not on a bright
    source of the continuum map (on the grid of the cube)."""
    snr = continuum / (1.4826 * np.nanmedian(np.abs(continuum)))
    out = []
    for i, c in enumerate(cands, 1):
        y, x, fit = c["y"], c["x"], c["fit"]
        near = snr[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
        if np.nanmax(near) > CONT_MAX:
            print(f"[line_search] candidate {i} at {c['freq']:.4f} GHz is on "
                  "a bright continuum source; not a line.")
            continue
        sky = cube.wcs.pixel_to_world(x, y).icrs
        out.append(dict(
            detection=i, pix_x=int(x), pix_y=int(y), RA_deg=sky.ra.deg,
            Dec_deg=sky.dec.deg,
            center_GHz_f=fit["centre"] if fit else c["freq"],
            fwhm_kms_f=fit["fwhm"] if fit else c["width"]))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cube")
    parser.add_argument("out_dir")
    parser.add_argument("--widths", type=float, nargs="+",
                        default=WIDTHS_KMS)
    parser.add_argument("--sigma", type=float, default=SIGMA)
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    run(args.cube, args.out_dir, args.widths, args.sigma, args.title)
