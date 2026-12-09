"""Line subtraction via clean-in-mask + ft + uvsub.

After detections are identified, clean the line emission inside the same 4σ
ellipse masks used for spectral extraction (down to nsigma=1), then subtract the
resulting clean model from the *non-continuum-subtracted* visibilities with the
CASA tasks ``ft`` and ``uvsub``. The output is written to
``<ms>.replace('.ms', '_linesubtracted.ms')``.

Workflow
--------
1. Build a CRTF mask: one spectral-ranged ellipse per detection (combined).
2. ``tclean`` (usemask='user', niter large, nsigma=1) on the
   continuum-subtracted MS -> a pure-line clean model. One cube per spw that
   holds a line, with specmode='cubedata': its channels are those of the MS,
   same width, start and frame. ``ft`` does not convert frames, so a model on
   an LSRK grid would be subtracted from the wrong channels.
3. For each non-contsub target MS: copy -> ``_linesubtracted.ms``, ``ft`` the
   model into MODEL_DATA, then ``uvsub`` (CORRECTED = CORRECTED - MODEL).

The subtracted visibilities live in the CORRECTED_DATA column of the output MS.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Dict, Any

import os
import shutil
import subprocess

import numpy as np
from casatasks import tclean, exportfits, ft, uvsub, clearcal, split
from casatools import image, table

C_KMS = 2.99792458e5


def _safe_rmtree(path: str) -> None:
    """Remove a directory tree robustly, handling CASA table directories."""
    try:
        shutil.rmtree(path)
    except OSError:
        subprocess.run(["rm", "-rf", path], check=True)


def build_line_mask_crtf(detections: Sequence[Dict[str, Any]], outfile: str,
                         n_fwhm: float = 2.0) -> str:
    """Write a CRTF mask with one spectral-ranged ellipse per detection.

    Each detection dict must provide ``RA_deg``, ``Dec_deg``, ``a_arcsec``,
    ``b_arcsec``, ``pa_deg``, ``center_GHz_f`` and ``fwhm_kms_f``. The spectral
    ``range`` spans center ± ``n_fwhm`` × FWHM (conservatively wide by default).
    """
    lines = ["#CRTFv0"]
    for d in detections:
        ra   = float(d["RA_deg"]);  dec = float(d["Dec_deg"])
        a    = float(d["a_arcsec"]); b  = float(d["b_arcsec"]); pa = float(d["pa_deg"])
        cen  = float(d["center_GHz_f"]); fwhm = float(d["fwhm_kms_f"])
        fwhm_ghz = fwhm / C_KMS * cen
        f_lo = cen - n_fwhm * fwhm_ghz
        f_hi = cen + n_fwhm * fwhm_ghz
        lines.append(
            f"ellipse[[{ra:.6f}deg, {dec:+.6f}deg], "
            f"[{a:.3f}arcsec, {b:.3f}arcsec], {pa:.2f}deg], "
            f"range=[{f_lo:.6f}GHz, {f_hi:.6f}GHz]"
        )
    os.makedirs(os.path.dirname(os.path.abspath(outfile)), exist_ok=True)
    with open(outfile, "w") as f:
        f.write("\n".join(lines) + "\n")
    return outfile


class LineSubtractor:
    """Clean line emission inside detection masks and subtract it from the visibilities."""

    _IMG_SUFFIXES = [".image", ".pb", ".psf", ".model", ".sumwt",
                     ".weight", ".residual", ".mask"]

    def __init__(self, output_dir: str, imsize: int, cell: str,
                 weighting: str = "natural", gridder: str = "standard",
                 pblimit: float = 0.0, restfreq: str = "", width_kms: str = "",
                 nsigma: float = 1.0, niter: int = 100000, n_fwhm: float = 2.0,
                 overwrite: bool = False, suffix: str = "_linesubtracted"):
        self.output_dir = Path(output_dir)
        self.imsize     = imsize
        self.cell       = cell
        self.weighting  = weighting
        self.gridder    = gridder
        self.pblimit    = pblimit
        self.restfreq   = restfreq
        self.width_kms  = width_kms
        self.nsigma     = nsigma
        self.niter      = niter
        self.n_fwhm     = n_fwhm
        self.overwrite  = overwrite
        self.suffix     = suffix
        self.model_cube_fits = []   # clean components (Jy/pixel), per spw

    def _line_spws(self, ms, detections):
        """{spw id: channel frequencies [Hz]} of the spws that hold a line."""
        tb = table()
        tb.open(f"{ms}/SPECTRAL_WINDOW")
        freqs = [tb.getcell("CHAN_FREQ", i) for i in range(tb.nrows())]
        tb.close()
        return {i: f for i, f in enumerate(freqs) if any(
            f.min() < d["center_GHz_f"] * 1e9 < f.max() for d in detections)}

    @staticmethod
    def _check_grid(model, freqs):
        """Raise unless the model channels are the MS channels."""
        ia = image()
        ia.open(model)
        cs = ia.coordsys()
        axis = cs.findcoordinate("spectral")["pixel"][0]
        nchan = ia.shape()[axis]
        pixel = list(cs.referencepixel()["numeric"])
        grid = []
        for c in (0, nchan - 1):
            pixel[axis] = c
            grid.append(cs.toworld(pixel)["numeric"][axis])
        cs.done()
        ia.close()
        offset = np.abs(np.array(grid) - freqs[[0, -1]]).max()
        width = abs(freqs[1] - freqs[0])
        if nchan != len(freqs) or offset > 0.01 * width:
            raise RuntimeError(f"{model}: {nchan} channels, {grid} Hz; MS "
                               f"has {len(freqs)}, {freqs[[0, -1]]} Hz")
        print(f"[LineSubtractor] {model}: {nchan} channels of "
              f"{width / 1e6:.4f} MHz, the same as the MS.")

    @staticmethod
    def _check_model_column(ms, model, nrow=200):
        """Raise unless MODEL_DATA holds this model and nothing else.

        ``ft`` only logs its errors and then leaves the column as it was:
        1 Jy after ``clearcal``, or the model of the previous spw.
        """
        ia = image()
        ia.open(model)
        comps = np.squeeze(ia.getchunk())
        ia.close()
        limit = np.abs(comps).sum(axis=(0, 1))
        line_spw = int(model.rsplit("_spw", 1)[1].split(".")[0])
        tb = table()
        tb.open(ms)
        for spw in np.unique(tb.getcol("DATA_DESC_ID")):
            rows = tb.query(f"DATA_DESC_ID=={spw}")
            peak = np.abs(rows.getcol("MODEL_DATA", 0, nrow)).max(axis=(0, 2))
            rows.close()
            top = limit if spw == line_spw else 0 * peak
            if (peak > top * 1.01 + 1e-7).any() or (
                    spw == line_spw and peak.max() < 0.01 * limit.max()):
                tb.close()
                raise RuntimeError(f"ft of {model} failed: spw {spw} of {ms}"
                                   f" has up to {peak.max():.3g} Jy")
        tb.close()

    def _clean_line_model(self, line_vis: List[str],
                          detections: Sequence[Dict[str, Any]],
                          imagename_full: str) -> List[str]:
        """tclean the lines, one cube per spw; return the .model paths."""
        mask = build_line_mask_crtf(detections, imagename_full + ".lines.crtf", self.n_fwhm)
        models = []
        for spw, freqs in self._line_spws(line_vis[0], detections).items():
            name = f"{imagename_full}_spw{spw}"
            # A stale .mask makes tclean fail when a user mask is supplied.
            self._remove_images(name)
            tclean(
                vis=line_vis if len(line_vis) > 1 else line_vis[0],
                imagename=name,
                spw=str(spw),
                specmode="cubedata",
                imsize=self.imsize,
                cell=self.cell,
                weighting=self.weighting,
                gridder=self.gridder,
                pblimit=self.pblimit,
                niter=self.niter,
                nsigma=self.nsigma,
                usemask="user",
                mask=mask,
                datacolumn="data",
                parallel=False,
            )
            for kind in ("image", "model"):
                exportfits(f"{name}.{kind}", f"{name}.{kind}.fits",
                           overwrite=True)
            self._check_grid(f"{name}.model", freqs)
            models.append(f"{name}.model")
        self.model_cube_fits = [f"{m}.fits" for m in models]
        return models

    def _remove_images(self, name):
        for suffix in self._IMG_SUFFIXES:
            if os.path.exists(name + suffix):
                _safe_rmtree(name + suffix)

    def run(self, line_vis, target_vis, detections, imagename: Optional[str] = None) -> List[str]:
        """Clean the line model from ``line_vis`` and subtract it from each ``target_vis``.

        Parameters
        ----------
        line_vis : str | list[str]
            Continuum-subtracted MS(es) the line model is cleaned from.
        target_vis : str | list[str]
            Non-continuum-subtracted MS(es) to subtract the model from.
        detections : list[dict]
            Kept-detection records (see ``build_line_mask_crtf``).
        imagename : str, optional
            Base name for the clean model image.
        """
        if not detections:
            print("[LineSubtractor] No detections; skipping line subtraction.")
            return []

        line_vis   = [line_vis]   if isinstance(line_vis, str)   else list(line_vis)
        target_vis = [target_vis] if isinstance(target_vis, str) else list(target_vis)

        fits_dir = self.output_dir / "fits"
        fits_dir.mkdir(parents=True, exist_ok=True)
        imagename = imagename or "line_clean"
        imagename_full = str(fits_dir / f"{imagename}_lineclean")

        models = self._clean_line_model(line_vis, detections, imagename_full)

        outputs = []
        for ms in target_vis:
            out = ms.replace(".ms", f"{self.suffix}.ms")
            if os.path.exists(out):
                if self.overwrite:
                    print(f"[LineSubtractor]   Removing existing {out}")
                    _safe_rmtree(out)
                else:
                    print(f"[LineSubtractor]   Skipping {out} (exists, overwrite=False).")
                    outputs.append(out)
                    continue
            print(f"[LineSubtractor]   {ms} -> {out}")
            tmp = ms.replace(".ms", "_linesub_tmp.ms")
            if os.path.exists(tmp):
                _safe_rmtree(tmp)
            shutil.copytree(ms, tmp)
            clearcal(vis=tmp, addmodel=True)   # create CORRECTED (=DATA) and MODEL columns
            # uvsub accumulates in CORRECTED; ft(incremental=True) would add
            # the earlier models twice.
            for model in models:
                ft(vis=tmp, model=model, usescratch=True)
                self._check_model_column(tmp, model)
                uvsub(vis=tmp)
            # Materialize line-removed CORRECTED into DATA so downstream Export/
            # ExportCube (which read the DATA column) use the subtracted visibilities.
            split(vis=tmp, outputvis=out, datacolumn="corrected")
            _safe_rmtree(tmp)
            outputs.append(out)

        for model in models:   # the FITS copies are kept
            self._remove_images(model[:-len(".model")])

        print(f"[LineSubtractor] Done; wrote {len(outputs)} line-subtracted MS.")
        return outputs
