#!/usr/bin/env python
# coding: utf-8

# In[1]:

import glob
from astropy.io import fits
import os
import subprocess
from astropy.convolution import convolve, Gaussian2DKernel, Box2DKernel, Tophat2DKernel
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
import re
from matplotlib.patches import Ellipse
from astropy.visualization import simple_norm
from concurrent.futures import ProcessPoolExecutor, as_completed
from galmex.Utils_module import get_files_with_format, remove_central_region, recenter_image, extract_cutouts
from galmex.Background_module import BackgroundEstimator
from galmex.Detection_module import ObjectDetector
from galmex.Cleaning_module import GalaxyCleaner
from galmex.Petrosian_module import PetrosianCalc
from galmex.Flagging_module import FlaggingHandler
from galmex.Segmentation_module import SegmentImage
from galmex.Metrics_module import Concentration, Asymmetry, Smoothness, Moment_of_light, Shannon_entropy, Gini_index, GPA
import csv
from enum import IntEnum, IntFlag
import math
import numpy as np
import multiprocessing as mp
import pandas as pd
from itertools import repeat
from tqdm.auto import tqdm
from dataclasses import dataclass
from pathlib import Path
from functools import partial
from typing import Iterator, Iterable
import multiprocessing as mp
from tqdm import tqdm





class Err(IntEnum):
    OK = 0
    FITS_READ = 10
    SEP_FAIL = 20
    NO_CENTER_OBJ = 21
    SEG_EMPTY = 22
    SEP_PIXSTACK = 23
    TOO_MANY_DETECTIONS = 24

    PETRO_BAD = 30
    RECENTER_FAIL = 31
    CUTOUT_FAIL = 32

    ASYM_FAIL = 40
    SMOOTH_FAIL = 41

    M20_FAIL = 50
    ENTROPY_FAIL = 51
    GINI_FAIL = 52
    G2_FAIL = 53

    FLAG_FAIL = 60
    UNKNOWN = 99

class Warn(IntFlag):
    NONE         = 0
    FLAG_FAIL    = 1 << 0
    CUTOUT_FAIL  = 1 << 1

    # asymmetry components
    A1_FAIL      = 1 << 2   # Conselice A_gal / A_noise
    A2_FAIL      = 1 << 3   # Ferrari
    A3_FAIL      = 1 << 4   # shape asymmetry

    # smoothness components
    S1_FAIL      = 1 << 5   # Conselice smoothness
    S2_FAIL      = 1 << 6   # Ferrari smoothness

    M20_FAIL     = 1 << 7
    ENTROPY_FAIL = 1 << 8
    GINI_FAIL    = 1 << 9
    G2_FAIL      = 1 << 10


# In[4]:


def classify_error(e: Exception) -> int:
    msg = str(e).lower()

    # match specific known failures first
    if "internal pixel buffer full" in msg or "pixstack" in msg:
        return int(Err.SEP_PIXSTACK)
    if "no galaxy detected at the center" in msg:
        return int(Err.NO_CENTER_OBJ)
    if "no pixels found" in msg or "segmentation mask" in msg:
        return int(Err.SEG_EMPTY)
    if "requested recentered image would exceed" in msg:
        return int(Err.RECENTER_FAIL)

    # fallback by exception type
    if isinstance(e, FileNotFoundError):
        return int(Err.FITS_READ)
    if isinstance(e, MemoryError):
        return int(Err.UNKNOWN)

    return int(Err.UNKNOWN)


# In[5]:




def parse_segs(s: str):
    allowed = {"ksigma", "circ", "ellip", "int"}
    segs = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in segs if x not in allowed]
    if bad:
        raise ValueError(f"Unknown seg(s) {bad}. Allowed: {sorted(allowed)}")
    # de-dup preserving order
    return list(dict.fromkeys(segs))

def parse_kis(s: str):
    s = s.strip()
    if ":" in s:
        # format: start:stop:step  (stop is inclusive)
        a, b, c = [float(x) for x in s.split(":")]
        arr = np.arange(a, b + 0.5 * c, c)
    else:
        arr = np.array([float(x) for x in s.split(",") if x.strip()], dtype=float)

    kis = [round(float(x), 2) for x in arr]
    # de-dup preserving order
    return list(dict.fromkeys(kis))
    
    
    
def _to_builtin(x):
    if isinstance(x, (np.generic,)):
        return x.item()
    return x

def _sanitize_row(row, fieldnames):
    out = {}
    for k in fieldnames:
        out[k] = _to_builtin(row.get(k, np.nan))
    return out

def run_folder_mp(
    folder,
    outcsv,
    nproc=18,
    chunksize=25,
    flush_every=200,
    recursive=False,
    maxtasksperchild=200,
    resume=False,
    resume_mode="any",
    silence_warnings=True,
    hdu=0,
    max_files=None,
    segs=None,
    kis=None,
    ):
    if segs is None:
        segs = ["ksigma", "circ", "ellip", "int"]
    if kis is None:
        kis = list(np.arange(0.5, 2.51, 0.25))
    output_columns = build_output_columns(segs, kis)
    
    
    files = list(iter_files(folder, recursive=recursive))
    files = sorted(files) 
    if max_files is not None:
        files = files[:max_files]

   


    if resume:
        done = load_done_objs(outcsv, mode=resume_mode)
        if done:
            files = [p for p in files if obj_from_path(p) not in done]
            print(f"[resume] loaded {len(done)} done objs; remaining to run: {len(files)}")
        else:
            print("[resume] no existing output (or empty); starting fresh")

    os.makedirs(os.path.dirname(outcsv) or ".", exist_ok=True)
    write_header = (not os.path.exists(outcsv)) or os.path.getsize(outcsv) == 0
    f = open(outcsv, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=output_columns)
    if write_header:
        writer.writeheader()
        f.flush()

    # --- warnings silencer in workers ---
    def _worker_init():
        if not silence_warnings:
            return
        import warnings
        # numpy runtime warnings you pasted
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice.*")
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in.*")
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="Degrees of freedom <= 0.*")

        # astropy convolve warning you pasted
        try:
            from astropy.utils.exceptions import AstropyUserWarning
            warnings.filterwarnings("ignore", category=AstropyUserWarning, message=".*nan_treatment.*")
        except Exception:
            pass
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=nproc, maxtasksperchild=maxtasksperchild, initializer=_worker_init,) as pool:
        worker = partial(process_single_galaxy, hdu=hdu, segs=segs, kis=kis)
        it = pool.imap_unordered(worker, files, chunksize=chunksize)

        buf = []
        for row in tqdm(it, total=len(files), desc="Processing"):
            buf.append(_sanitize_row(row, output_columns))
            if len(buf) >= flush_every:
                writer.writerows(buf)
                f.flush()
                buf.clear()

        if buf:
            writer.writerows(buf)
            f.flush()

    f.close()
    return outcsv




# In[6]:


from pathlib import Path
from typing import Iterator, Iterable

def iter_files(
    root: str | Path,
    suffixes: Iterable[str] = (".fits", ".fit", ".fts"),
    recursive: bool = False,
) -> Iterator[str]:
    """
    Fast generator of file paths under `root`.
    Uses os.scandir (very fast) and yields full paths as strings.
    """
    root = Path(root)
    suf = tuple(s.lower() for s in suffixes)

    if not recursive:
        with os.scandir(root) as it:
            for entry in it:
                if entry.is_file():
                    name = entry.name.lower()
                    if name.endswith(suf):
                        yield entry.path
        return

    # recursive
    stack = [str(root)]
    while stack:
        d = stack.pop()
        with os.scandir(d) as it:
            for entry in it:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        if entry.name.lower().endswith(suf):
                            yield entry.path
                except OSError:
                    # permissions / broken links, etc.
                    continue





def obj_from_path(path: str) -> str:
    """Match your process_single_galaxy naming: basename without extension."""
    base = os.path.basename(path)
    # handle .fits/.fit/.fts (case-insensitive)
    for ext in (".fits", ".fit", ".fts"):
        if base.lower().endswith(ext):
            return base[:-len(ext)]
    return os.path.splitext(base)[0]

def load_done_objs(csv_path: str, mode: str = "any") -> set:
    """
    mode:
      - "any": skip any obj already present in CSV
      - "ok":  skip only objs with status in {0,2} (i.e., keep fatal=1 to re-run)
    """
    done = set()
    if (not csv_path) or (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0:
        return done

    with open(csv_path, "r", newline="") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or "obj" not in r.fieldnames:
            return done

        for row in r:
            obj = row.get("obj")
            if not obj:
                continue

            if mode == "any":
                done.add(obj)
            elif mode == "ok":
                try:
                    st = int(row.get("status", "1"))
                except Exception:
                    st = 1
                if st in (0, 2):
                    done.add(obj)
            else:
                raise ValueError("mode must be 'any' or 'ok'")

    return done


# In[9]:
BASE_COLUMNS = [
    "obj", "ra", "dec",
    # keep these only if you truly set them somewhere; otherwise remove them:
    "petro_theta", "cutout_flag", "cutout_scale",
    "bkg_median", "bkg_std", "Ndetect",
    "x", "y", "a", "b", "theta", "npix", "mag",
    "rp_circ_pixels", "r50_circ_pixels",
    "rp_ellip_pixels", "r50_ellip_pixels",
    "rkron_pixels",
    "C", "r20", "r80",
    "CSrms", "CSnrms", "CSnmax",
    "L", "B", "P",
]

# what you save per (seg, ki)
METRIC_FAMILIES = ["A1", "A1n", "A2", "A3", "S1", "S2", "M20", "E", "Gini", "G2"]

FLAG_COLUMNS = [
    "maingalaxy_flag", "rflag_pixels", "edge_flag", "N_rcheck",
    "Nsec_flag", "N_deltaMAG", "minMAG_diff", "dist_minMAG_diff",
    "BrightObj_flag", "normDist_closest",
]

def build_output_columns(segs, kis):
    
    if segs is None:
        segs = ["ksigma", "circ", "ellip", "int"]
    if kis is None:
        kis = list(np.arange(0.5, 2.51, 0.25))
    
    cols = []
    cols += BASE_COLUMNS

    for seg in segs:
        for ki in kis:
            cols.append(f"Npix_{seg}_{ki:.2f}")

    for ki in kis:
        cols.append(f"mup_{ki:.2f}")

    for seg in segs:
        for ki in kis:
            for m in METRIC_FAMILIES:
                cols.append(f"{m}_{seg}_{ki:.2f}")

    cols += FLAG_COLUMNS
    cols += ["status", "err_code", "warn_mask"]
    return cols



# In[10]:


# ------------------------------------------------------------------
# NEW FUNCTIONS!!!!
# ------------------------------------------------------------------

def compute_isophotal_centroid_shift(
    image,
    xm,
    ym,
    am,
    bm,
    thetam,
    rpe,
    rmin_factor=0.1,
    rmax_factor=1.5,
    n_annuli=10,
):
    """
    Compute isophotal centroid shift metrics in elliptical annuli.

    Parameters
    ----------
    image : 2D ndarray
        Background-subtracted, neighbour-cleaned galaxy image (e.g. galaxy_clean).
    xm, ym : float
        Reference centre (e.g. SEP-detected main object centroid) in pixel coordinates.
    am, bm : float
        Semi-major and semi-minor axes (in pixels) of the global ellipse.
    thetam : float
        Position angle of the global ellipse, in radians, measured from +x to major axis.
    rpe : float
        Elliptical Petrosian radius (in pixels) used as the scale for normalization.
    rmin_factor, rmax_factor : float, optional
        Inner and outer radial range in units of rpe (default: 0.1–1.5 rpe).
    n_annuli : int, optional
        Number of elliptical annuli in the chosen radial range.

    Returns
    -------
    cs_rms : float
        RMS centroid shift in pixels across valid annuli (np.nan if not well-defined).
    cs_rms_norm : float
        RMS centroid shift normalized by rpe (dimensionless).
    cs_max_norm : float
        Maximum centroid shift normalized by rpe (dimensionless).
    n_valid : int
        Number of annuli that contributed (with positive flux).
    """
    # basic checks
    if not np.isfinite(rpe) or rpe <= 0:
        return np.nan, np.nan, np.nan, 0

    ny, nx = image.shape
    yy, xx = np.indices(image.shape)  # yy=row (y), xx=col (x)

    # Elliptical radius field aligned with (a, b, theta)
    cos_t = np.cos(thetam)
    sin_t = np.sin(thetam)

    dx = xx - xm
    dy = yy - ym

    # Rotate into major-axis frame: (x', y')
    xp =  dx * cos_t + dy * sin_t
    yp = -dx * sin_t + dy * cos_t

    # Axis ratio (semi-minor / semi-major)
    q = bm / am if am > 0 else 1.0
    q = max(q, 1e-3)  # safety

    # Elliptical radius in pixels
    R_ell = np.sqrt(xp**2 + (yp / q)**2)

    # Radial range
    rmin = rmin_factor * rpe
    rmax = rmax_factor * rpe
    if rmax <= rmin:
        return np.nan, np.nan, np.nan, 0

    # Radial bins
    r_edges = np.linspace(rmin, rmax, n_annuli + 1)
    dr_list = []

    for i in range(n_annuli):
        rin, rout = r_edges[i], r_edges[i + 1]
        ann_mask = (R_ell >= rin) & (R_ell < rout)

        if not np.any(ann_mask):
            continue

        I = image[ann_mask]
        flux = I.sum()

        # Skip annuli with zero or negative total flux
        if flux <= 0:
            continue

        x_ann = (xx[ann_mask] * I).sum() / flux
        y_ann = (yy[ann_mask] * I).sum() / flux

        # Shift relative to reference centre (xm, ym)
        dr = np.hypot(x_ann - xm, y_ann - ym)
        dr_list.append(dr)

    n_valid = len(dr_list)

    if n_valid >= 2:
        dr_arr = np.asarray(dr_list, dtype=float)
        cs_rms = float(np.sqrt(np.mean(dr_arr**2)))      # in pixels
        cs_rms_norm = cs_rms / float(rpe)               # dimensionless
        cs_max_norm = float(np.max(dr_arr) / float(rpe))
    else:
        cs_rms = np.nan
        cs_rms_norm = np.nan
        cs_max_norm = np.nan

    return cs_rms, cs_rms_norm, cs_max_norm, n_valid


# In[11]:


def compute_elliptical_fourier(
    image,
    xm,
    ym,
    am,
    bm,
    thetam,
    rpe,
    rmin_factor=0.1,
    rmax_factor=1.5,
    m_max=10,
):
    """
    Compute global Fourier-based isophotal indices in a single elliptical aperture.

    Parameters
    ----------
    image : 2D ndarray
        Background-subtracted, neighbour-cleaned galaxy image (e.g. galaxy_clean).
    xm, ym : float
        Reference centre in pixel coordinates (e.g. SEP centroid).
    am, bm : float
        Semi-major and semi-minor axes (pixels) of the global ellipse.
    thetam : float
        Position angle of the global ellipse, in radians, measured from +x to major axis.
    rpe : float
        Elliptical Petrosian radius (pixels), sets the radial scale.
    rmin_factor, rmax_factor : float, optional
        Inner and outer radius in units of rpe that define the aperture.
        Default: use pixels with r in [0.1 rpe, 1.5 rpe].
    m_max : int, optional
        Maximum Fourier mode m to include (>= 3 to make P_hi meaningful).

    Returns
    -------
    L_iso : float
        Global relative m=1 amplitude (lopsidedness), dimensionless.
    B_iso : float
        Global relative m=2 amplitude (bi-symmetric / bar-like), dimensionless.
    P_hi : float
        Sum_{m>=3} f_m^2 (high-order angular structure), dimensionless.
    n_pix : int
        Number of pixels in the aperture (for sanity / quality cuts).
    """
    # basic checks
    if not np.isfinite(rpe) or rpe <= 0 or m_max < 1:
        return np.nan, np.nan, np.nan, 0

    ny, nx = image.shape
    yy, xx = np.indices(image.shape)  # yy=row (y), xx=col (x)

    # Elliptical coordinates
    cos_t = np.cos(thetam)
    sin_t = np.sin(thetam)

    dx = xx - xm
    dy = yy - ym

    # Rotate into major-axis frame: (x', y')
    xp =  dx * cos_t + dy * sin_t
    yp = -dx * sin_t + dy * cos_t

    # Axis ratio q = b/a
    q = bm / am if am > 0 else 1.0
    q = max(q, 1e-3)  # avoid division by zero

    # Elliptical radius and angle
    R_ell = np.sqrt(xp**2 + (yp / q)**2)
    phi_ell = np.arctan2(yp / q, xp)  # angle in circularized coords

    # Aperture mask: one global elliptical region
    rmin = rmin_factor * rpe
    rmax = rmax_factor * rpe
    if rmax <= rmin:
        return np.nan, np.nan, np.nan, 0

    mask = (R_ell >= rmin) & (R_ell <= rmax)
    if not np.any(mask):
        return np.nan, np.nan, np.nan, 0

    I = image[mask]
    phi = phi_ell[mask]
    n_pix = I.size

    flux = I.sum()
    if flux <= 0:
        return np.nan, np.nan, np.nan, int(n_pix)

    # per-m relative amplitudes f_m (0..1)
    f_m = []
    for m in range(1, m_max + 1):
        cosm = np.cos(m * phi)
        sinm = np.sin(m * phi)

        # intensity-weighted cos/sin averages, normalized by total flux
        C_m = (I * cosm).sum() / flux
        S_m = (I * sinm).sum() / flux

        amp_rel = np.hypot(C_m, S_m)  # relative amplitude in [0,1]
        f_m.append(amp_rel)

    f_m = np.asarray(f_m, dtype=float)

    # Lopsidedness (m=1)
    L_iso = f_m[0] if f_m.size >= 1 else np.nan

    # Bi-symmetric / bar-like (m=2)
    B_iso = f_m[1] if f_m.size >= 2 else np.nan

    # High-order angular structure (m>=3)
    if f_m.size >= 3:
        P_hi = np.sum(f_m[2:]**2)
    else:
        P_hi = np.nan

    return float(L_iso), float(B_iso), float(P_hi), int(n_pix)


# In[12]:

def process_single_galaxy(file, hdu=0, segs=None, kis=None):

    if segs is None:
        segs = ["ksigma", "circ", "ellip", "int"]
    if kis is None:
        kis = list(np.arange(0.5, 2.51, 0.25))

    cols = build_output_columns(segs, kis)
    result_row = {c: np.nan for c in cols}
    
    galaxy_name = obj_from_path(file)
    result_row["obj"] = galaxy_name
    result_row["status"] = 1                 # default = fatal until proven ok/partial
    result_row["err_code"] = int(Err.UNKNOWN)
    result_row["warn_mask"] = 0              # 0 = no warnings

    try:
        with fits.open(file, memmap=False) as hdul:
            header0 = hdul[0].header
            data0 = hdul[0].data

            galaxy_image = None
            header = None
    
            # Case A) multi-extension FITS: use hdul[hdu] if it exists and is 2D
            if (0 <= hdu < len(hdul)) and (hdul[hdu].data is not None):
                d = hdul[hdu].data
                if hasattr(d, "ndim") and d.ndim == 2:
                    galaxy_image = d
                    header = hdul[hdu].header

            # Case B) cube in primary HDU: treat --hdu as the plane index
            if galaxy_image is None:
                if (data0 is None) or (not hasattr(data0, "ndim")):
                    raise ValueError("HDU0 has no image data.")
    
                if data0.ndim == 2:
                    galaxy_image = data0
                    header = header0

                elif data0.ndim == 3:
                    n3 = header0.get("NAXIS3", None)
    
                    # infer band axis if NAXIS3 missing
                    if n3 is None:
                        n3 = data0.shape[0]  # common convention
    
                    if data0.shape[0] == n3:
                        if not (0 <= hdu < n3):
                            raise IndexError(f"hdu/band index {hdu} out of range (0..{n3-1})")
                        galaxy_image = data0[hdu, :, :]
    
                    elif data0.shape[-1] == n3:
                        if not (0 <= hdu < n3):
                            raise IndexError(f"hdu/band index {hdu} out of range (0..{n3-1})")
                        galaxy_image = data0[:, :, hdu]

                    else:
                        # fallback: assume first axis is bands
                        if not (0 <= hdu < data0.shape[0]):
                            raise IndexError(f"hdu/band index {hdu} out of range (0..{data0.shape[0]-1})")
                        galaxy_image = data0[hdu, :, :]

                    header = header0

                else:
                    raise ValueError(f"Unsupported data dimensionality: {data0.ndim}")

    except Exception as e:
        # TEMP: helpful while debugging
        # print("FITS_READ failed:", file, "hdu=", hdu, "->", repr(e))
    
        result_row["status"] = 1
        result_row["err_code"] = int(Err.FITS_READ)
        return result_row
    
    try:
        ra_center  = header.get("CRVAL1", header0.get("CRVAL1", np.nan))
        dec_center = header.get("CRVAL2", header0.get("CRVAL2", np.nan))
        result_row["ra"] = float(ra_center)
        result_row["dec"] = float(dec_center)

        #### Subtract background
        bkg_estimator = BackgroundEstimator(galaxy_name, galaxy_image)
        bkg_median, bkg_std, bkg_image, galaxy_image = bkg_estimator.frame_background(0.2, 
                                                                                          True, 
                                                                                          2.5)

        result_row['bkg_median'] = float(bkg_median)
        result_row['bkg_std'] = float(bkg_std)

    
        detector = ObjectDetector(galaxy_name, galaxy_image) 

        catalog, first_segmentation = detector.sep_detector(thresh = 1.5, minarea = 30, deblend_nthresh = 32, 
                                                            deblend_cont = 0.005, filter_type = 'matched',
                                                            bkg_std = bkg_std, sub_bkg = False)
    

        result_row['Ndetect'] = len(catalog)
        ny, nx = first_segmentation.shape
        cx, cy = nx // 2, ny // 2   # x from nx, y from ny
        main_id = int(first_segmentation[cy, cx])
        if main_id <= 0:
            raise ValueError("No galaxy detected at the center of the segmentation map.")
        if main_id > len(catalog):
            raise ValueError(f"Segmentation label {main_id} out of range (Ndetections={len(catalog)}).")

        row_main = catalog.iloc[main_id - 1]
        xm, ym, am, bm, thetam, npixm, magm = row_main[['x','y','a','b','theta','npix','mag']]

        result_row['x'] = xm
        result_row['y'] = ym
        result_row['a'] = am
        result_row['b'] = bm
        result_row['theta'] = thetam
        result_row['npix'] = npixm
        result_row['mag'] = magm

        if len(catalog) >= 1000:
            raise ValueError(f"Extremely large number of detected objects: {len(catalog)}")

        cleaner = GalaxyCleaner(galaxy_image, first_segmentation)
        galaxy_clean = cleaner.isophotes_filler(catalog['theta'][main_id - 1])

        #### Light profile analysis
        rp_calc = PetrosianCalc(galaxy_clean, xm, ym, am, bm, thetam)
        eta, growth_curve, radius, rpc, eta_flag = rp_calc.calculate_petrosian_radius(rp_thresh = 0.2, 
                                                                                      aperture = 'circular', 
                                                                                      optimize_rp = True,
                                                                                      interpolate_order = 3, 
                                                                                      Naround = 3, 
                                                                                      rp_step = 1,
                                                                                      method = "photutils")

        r50c, cum_flux, sma_values = rp_calc.calculate_fractional_radius(f=0.5, rmax=2*rpc, 
                                                                         step=1, aperture="circular", 
                                                                         method="photutils")

        result_row['rp_circ_pixels']  = float(rpc)
        result_row['r50_circ_pixels'] = float(r50c)
    

        #### Light profile analysis
        rp_calc = PetrosianCalc(galaxy_clean, xm, ym, am, bm, thetam)
        eta, growth_curve, radius, rpe, eta_flag = rp_calc.calculate_petrosian_radius(rp_thresh = 0.2, 
                                                                                      aperture = 'elliptical', 
                                                                                      optimize_rp = True,
                                                                                      interpolate_order = 3, 
                                                                                      Naround = 3, 
                                                                                      rp_step = 1,
                                                                                      method = "photutils")

        r50e, cum_flux, sma_values = rp_calc.calculate_fractional_radius(f=0.5, rmax=2*rpe, 
                                                                         step=1, aperture="elliptical", 
                                                                         method="photutils")

        result_row['rp_ellip_pixels']  = float(rpe)
        result_row['r50_ellip_pixels'] = float(r50e)


        rkron = rp_calc.calculate_kron_radius(rmax=2*rpe)
        result_row['rkron_pixels'] = float(rkron)
   
        if (not np.isfinite(rpc)) or rpc <= 0 or (not np.isfinite(rpe)) or rpe <= 0:
            result_row["status"] = 1
            result_row["err_code"] = int(Err.PETRO_BAD)
            return result_row

        # robust (force odd)
        k = max(1, int(np.ceil(rpe/6)))
        if k % 2 == 0:
            k += 1
        kernel = Box2DKernel(k)

        galaxy_clean2 = np.nan_to_num(galaxy_clean, nan=0.0, posinf=0.0, neginf=0.0)
        smoothed_image = convolve(
            galaxy_clean2, kernel,
            normalize_kernel=True,
            nan_treatment="fill",
            fill_value=0.0,
            preserve_nan=False,
        )

        ##### CONCENTRATION #######

        conc = Concentration(smoothed_image, x = xm, y = ym, a = am, b = bm, theta = thetam)

        C, rinner, routter = conc.get_concentration(method = 'conselice', 
                                                    f_inner = 0.2, 
                                                    f_outter = 0.8,
                                                    rmax = 1.5*rpe, 
                                                    sampling_step = 0.1, 
                                                    Naround = 3, 
                                                    interp_order = 3)

        result_row[f'C'] = C
        result_row[f'r20'] = rinner
        result_row[f'r80'] = routter

        try:
            cs_rms, cs_rms_norm, cs_max_norm, n_iso = compute_isophotal_centroid_shift(
                                                                                       image=galaxy_clean,
                                                                                       xm=xm,
                                                                                       ym=ym,
                                                                                       am=am,
                                                                                       bm=bm,
                                                                                       thetam=thetam,
                                                                                       rpe=rpe,
                                                                                       rmin_factor=0.1,
                                                                                       rmax_factor=1.5,
                                                                                       n_annuli=10,
                                                                                       )
            result_row["CSrms"] = cs_rms
            result_row["CSnrms"] = cs_rms_norm
            result_row["CSnmax"] = cs_max_norm

        except Exception as e_iso:
            result_row["CSrms"] = np.nan
            result_row["CSnrms"] = np.nan
            result_row["CSnmax"] = np.nan

        # ============================================================
        # Global isophotal Fourier indices (single elliptical aperture)
        # ============================================================
        try:
            L_iso, B_iso, P_hi, n_four_pix = compute_elliptical_fourier(
                                                                        image=galaxy_clean,
                                                                        xm=xm,
                                                                        ym=ym,
                                                                        am=am,
                                                                        bm=bm,
                                                                        thetam=thetam,
                                                                        rpe=rpe,
                                                                        rmin_factor=0.1,
                                                                        rmax_factor=1.5,
                                                                        m_max=10,
                                                                        )
            result_row["L"] = L_iso
            result_row["B"] = B_iso
            result_row["P"] = P_hi

        except Exception as e_four:
            result_row["L"] = np.nan
            result_row["B"] = np.nan
            result_row["P"] = np.nan

        if np.isfinite(rpe) and rpe > 0:
            try:
                flagger = FlaggingHandler(catalog, first_segmentation, galaxy_image)
                delta_mag = 1
                k_flag = 2
                nsec_max = 5
                r_flag = rpe

                flags = flagger.flag_objects(k_flag = k_flag, delta_mag = delta_mag, nsec_max = nsec_max, r = r_flag)
                result_row.update(flags)

            except Exception as e:
                result_row["warn_mask"] |= int(Warn.FLAG_FAIL)
                
        #### Recentering on detection pixels
        galaxy_clean_r = recenter_image(galaxy_clean, xm, ym)
    
        # Compute ONCE per galaxy, before the seg/ki loops
        smoothed_image_r = recenter_image(smoothed_image, xm, ym)
        if segs is None:
            segs = ["ksigma", "circ", "ellip", "int"]
        if kis is None:
            kis = list(np.arange(0.5, 2.51, 0.25))
            
        for seg in segs:
            for ki in kis:
    
                # ---------- build mask ----------
                try:
                    if seg == "ksigma":
                        _, seglab = detector.sep_detector(
                            thresh=ki, minarea=30, deblend_nthresh=32,
                            deblend_cont=0.005, filter_type="matched",
                            bkg_std=bkg_std, sub_bkg=False
                        )
                        cy, cx = seglab.shape[0] // 2, seglab.shape[1] // 2
                        mid = int(seglab[cy, cx])
                        mask = (seglab == mid).astype(np.uint8) if mid > 0 else None
                        mup = np.nan

                    elif seg == "circ":
                        segm = SegmentImage(galaxy_clean, first_segmentation, rpe, xm, ym, am, am, thetam)
                        mask = segm.limit_to_ellipse(k_segmentation=ki)
                        mup = np.nan

                    elif seg == "ellip":
                        segm = SegmentImage(galaxy_clean, first_segmentation, rpe, xm, ym, am, bm, thetam)
                        mask = segm.limit_to_ellipse(k_segmentation=ki)
                        mup = np.nan

                    elif seg == "int":
                        segm = SegmentImage(galaxy_clean, first_segmentation, rpe, xm, ym, am, bm, thetam)
                        mask, mup = segm.limit_to_intensity(k_segmentation=ki)
                        result_row[f"mup_{ki:.2f}"] = float(mup)

                    else:
                        raise ValueError(f"Unknown segmentation type: {seg}")
    
                except Exception:
                    mask = None
    
                # ---------- validate + recenter mask ----------
                if mask is None:
                    result_row[f"Npix_{seg}_{ki:.2f}"] = 0
                    # you can still compute *global* metrics without a mask if you want,
                    # but most of yours need it; so skipping this iteration is reasonable:
                    continue

                mask = (mask > 0).astype(np.uint8)
                if mask.sum() == 0:
                    result_row[f"Npix_{seg}_{ki:.2f}"] = 0
                    continue

                try:
                    mask_r = recenter_image(mask, xm, ym)
                    mask_r = (mask_r > 0).astype(np.uint8)
                except Exception:
                    result_row[f"Npix_{seg}_{ki:.2f}"] = 0
                    continue

                result_row[f"Npix_{seg}_{ki:.2f}"] = int(mask_r.sum())
    
                # Boolean mask for indexing + for metric classes
                m = (mask_r > 0)
                A_gal = A_noise = A_ferrari = np.nan
                Ashape = np.nan
                S1 = S2 = np.nan
                try:
                    seg_180 = mask_r[::-1, ::-1]
                    den = 2.0 * float(mask_r.sum())
                    if den > 0:
                        num = float(np.count_nonzero(mask_r ^ seg_180))
                        Ashape = num / den
                    else:
                        Ashape = np.nan
                except Exception:
                    result_row["warn_mask"] |= int(Warn.A3_FAIL)
                    Ashape = np.nan

                result_row[f"A3_{seg}_{ki:.2f}"] = Ashape

                # ---------- cutouts (only needed for A/S) ----------
                cutouts_ok = False
                try:
                    clean_mini, segmented_mini, ranges, noise_mini, best_corner = extract_cutouts(
                        galaxy_clean_r, mask_r, expansion_factor=1.2, estimate_noise=True
                    )
                    segmented_mini = (segmented_mini > 0).astype(np.uint8)
    
                    y1, y2, x1, x2 = ranges
                    smooth_mini = smoothed_image_r[y1:y2, x1:x2]

                    if smooth_mini.shape == segmented_mini.shape and segmented_mini.sum() > 0:
                        cutouts_ok = True
                except Exception:
                    cutouts_ok = False
                
                # >>> THIS is the "failed cutouts" block (right here) <<<
                if not cutouts_ok:
                    result_row["warn_mask"] |= int(
                    Warn.CUTOUT_FAIL | Warn.A1_FAIL | Warn.A2_FAIL | Warn.S1_FAIL | Warn.S2_FAIL
                    )
                
                # ---------- Asymmetry (does NOT abort other metrics) ----------
                if cutouts_ok:
                    try:
                        asymmetry_calculator = Asymmetry(smooth_mini, segmentation=segmented_mini, noise=noise_mini)
                        _, A_gal, A_noise, *_ = asymmetry_calculator.get_conselice_asymmetry(
                            method="absolute", pixel_comparison="simple", max_iter=50
                        )
                    except Exception:
                        result_row["warn_mask"] |= int(Warn.A1_FAIL)

                    try:
                        A_ferrari, *_ = asymmetry_calculator.get_ferrari_asymmetry(
                            corr_type="spearman", pixel_comparison="equal", max_iter=50
                        )
                    except Exception:
                        result_row["warn_mask"] |= int(Warn.A2_FAIL)




                result_row[f"A1_{seg}_{ki:.2f}"]  = A_gal
                result_row[f"A1n_{seg}_{ki:.2f}"] = A_noise
                result_row[f"A2_{seg}_{ki:.2f}"]  = A_ferrari

                # ---------- Smoothness (only if cutouts exist) ----------
                S1 = S2 = np.nan
                if cutouts_ok:
                    ny_mini, nx_mini = segmented_mini.shape
                    xc, yc = nx_mini // 2, ny_mini // 2

                    rr = 0.2 * rpe
                    rr = min(rr, 0.45 * min(nx_mini, ny_mini))

                    segmented_smooth = remove_central_region(segmented_mini, remove_radius=rr, xc=xc, yc=yc)
    
                    try:
                        smoothness_calculator = Smoothness(
                            clean_mini,
                            segmentation=segmented_smooth,
                            noise=noise_mini,
                            smoothing_factor=1.5 * rpe / 5,
                        smoothing_filter="box"
                        )
                        S1 = smoothness_calculator.get_smoothness_conselice()
                    except Exception:
                        result_row["warn_mask"] |= int(Warn.S1_FAIL)

                    try:
                        S2, _ = smoothness_calculator.get_smoothness_ferrari()
                    except Exception:
                        result_row["warn_mask"] |= int(Warn.S2_FAIL)

                result_row[f"S1_{seg}_{ki:.2f}"] = S1
                result_row[f"S2_{seg}_{ki:.2f}"] = S2
    
                # ---------- The rest: these use galaxy_clean_r + mask_r only ----------
                # Make sure your classes accept bool masks; otherwise pass mask_r
                try:
                    moment_calculator = Moment_of_light(galaxy_clean_r, segmentation=mask_r)
                    m20, xc_m, yc_m = moment_calculator.get_m20(f=0.2, minimize_total=True)
                except Exception:
                    m20 = np.nan
                    result_row["warn_mask"] |= int(Warn.M20_FAIL)

                result_row[f"M20_{seg}_{ki:.2f}"] = float(m20)

                try:
                    pixels = galaxy_clean_r[m]
                    pixels = pixels[np.isfinite(pixels)]
                    if pixels.size < 2:
                        h = np.nan
                    else:
                        bin_w = 2*(np.quantile(pixels, 0.75) - np.quantile(pixels, 0.25)) / (pixels.size ** (1/3))
                        nbins = 1 if (not np.isfinite(bin_w)) or (bin_w <= 0) else int(np.ceil((pixels.max() - pixels.min()) / bin_w))
                        entropy_calculator = Shannon_entropy(galaxy_clean_r, segmentation=mask_r)
                        h = entropy_calculator.get_entropy(normalize=True, nbins=max(1, nbins))
                except Exception:
                    h = np.nan
                    result_row["warn_mask"] |= int(Warn.ENTROPY_FAIL)

                result_row[f"E_{seg}_{ki:.2f}"] = float(h)

                try:
                    gini_calculator = Gini_index(galaxy_clean_r, segmentation=mask_r)
                    gini = gini_calculator.get_gini()
                except Exception:
                    gini = np.nan
                    result_row["warn_mask"] |= int(Warn.GINI_FAIL)
                    
                result_row[f"Gini_{seg}_{ki:.2f}"] = float(gini)

                try:
                    gpa = GPA(image=galaxy_clean_r, segmentation=mask_r)
                    g2 = gpa.get_g2(mtol=0.05, ptol=144)
                except Exception:
                    g2 = np.nan
                    result_row["warn_mask"] |= int(Warn.G2_FAIL)
                result_row[f"G2_{seg}_{ki:.2f}"] = float(g2)

        result_row["err_code"] = int(Err.OK)
        result_row["status"] = 2 if result_row["warn_mask"] != 0 else 0
        
    except Exception as e:
        result_row["status"] = 1
        result_row["err_code"] = classify_error(e)    
    
    return result_row







    

if __name__ == "__main__":
    import argparse



    parser = argparse.ArgumentParser(
        description="Run GalMEx-style non-parametric metrics on a folder of FITS cutouts (multiprocessing)."
    )

    # Positional: folder
    parser.add_argument(
        "folder",
        nargs="?",
        default="/home/vitorms/Dropbox/galmex/Examples/test_galaxies/",
        help="Folder containing FITS files."
    )

    parser.add_argument(
        "--hdu",
        type=int,
        default=0,
        help="FITS HDU index to use as the image (e.g. 0=g, 1=r, 2=i, 3=z)."
    )
    # Output
    parser.add_argument(
        "--outcsv",
        default="/home/vitorms/Dropbox/galmex/Examples/results_r.csv",
        help="Output CSV path."
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Process only the first N FITS files (after sorting). Useful for tests."
    )
    
    # MP controls
    parser.add_argument(
        "--nproc",
        type=int,
        default=18,
        help="Number of worker processes."
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=10,
        help="Pool.imap_unordered chunksize."
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=20,
        help="Flush results to disk every N processed files."
    )
    parser.add_argument(
        "--maxtasksperchild",
        type=int,
        default=200,
        help="Recycle worker processes after N tasks (helps with memory leaks)."
    )

    # File discovery
    parser.add_argument(
        "--recursive",
        action="store_true",
        default=False,
        help="Recursively scan subfolders."
    )

    # Resume logic
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Enable resume (skip files already present in output CSV)."
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Disable resume."
    )
    parser.add_argument(
        "--resume-mode",
        choices=["any", "ok"],
        default="any",
        help="Resume mode: 'any' skips if obj exists in CSV; 'ok' skips only if status==0."
    )
    
    parser.add_argument(
        "--segs",
        type=parse_segs,
        default=parse_segs("ksigma,circ,ellip,int"),
        help="Comma-separated segmentation modes. Allowed: ksigma,circ,ellip,int",
    )

    parser.add_argument(
        "--kis",
        type=parse_kis,
        default=parse_kis("0.5:2.5:0.25"),
        help="k values either as comma list '0.5,1.0,1.5' or range 'start:stop:step' (stop inclusive).",
    )

    # Warning control
    parser.add_argument(
        "--silence-warnings",
        dest="silence_warnings",
        action="store_true",
        default=True,
        help="Silence common numpy/astropy warnings while processing."
    )
    parser.add_argument(
        "--no-silence-warnings",
        dest="silence_warnings",
        action="store_false",
        help="Do not silence warnings."
    )

    args = parser.parse_args()
    
    run_folder_mp(
                  args.folder,
                  args.outcsv,
                  nproc=args.nproc,
                  chunksize=args.chunksize,
                  flush_every=args.flush_every,
                  recursive=args.recursive,
                  maxtasksperchild=args.maxtasksperchild,
                  resume=args.resume,
                  resume_mode=args.resume_mode,
                  silence_warnings=args.silence_warnings,
                  hdu=args.hdu,
                  max_files=args.max_files,
                  segs=args.segs,
                  kis=args.kis,  
                )
