"""Generate `Volcano_V6_Oral_Figures.ipynb` using the Python standard library."""

import json
from pathlib import Path
import textwrap

HERE = Path(__file__).resolve().parent
cells = []


def md(s):
    cells.append(
        dict(cell_type="markdown", metadata={}, source=textwrap.dedent(s).strip() + "\n")
    )


def code(s):
    cells.append(
        dict(
            cell_type="code",
            metadata={},
            execution_count=None,
            outputs=[],
            source=textwrap.dedent(s).strip() + "\n",
        )
    )


md(r"""
# Volcano V6: Step-by-Step Pipeline Walkthrough

Run all cells in order to generate publication-ready diagnostic figures (`220 dpi` PNG and vector PDF) under `outputs/oral_report/figures/`.

- **Survey header & continuum cutout**: Inspects FITS headers, WCS axes, and a memory-mapped first-plane region of interest (`REAL_ROI`).
- **Controlled synthetic walkthrough**: Demonstrates multi-threshold envelope extraction, harmonic matched filtering, joint background + PSF + shell optimization, transverse wall profiling, and 4-fold spatial block cross-validation on a fixed-seed synthetic field.
""")

md("""
## 00 Configuration & Plotting Helpers
Set `FITS_PATH` to a local continuum FITS mosaic or cube, and optionally specify `REAL_ROI = (x0, y0, x1, y1)`.
""")

code(r"""
import copy
import csv
import inspect
import json
import math
import os
from pathlib import Path
import sys
import textwrap

ROOT = next(
    (p for p in [Path.cwd(), *Path.cwd().parents] if (p / "filters/joint_model.py").exists()),
    None,
)
if ROOT is None:
    raise RuntimeError("Launch Jupyter from Volcano_v6 or its notebooks/ subdirectory.")
sys.path.insert(0, str(ROOT))

FITS_PATH = Path("G:/FitsArchive/G_Mosaic/G002.5+0.0IFx_Mosaic.fits")
BEAM_ARCSEC = None      # Required only if the FITS header omits BMAJ/BMIN
REAL_ROI = None         # Optional (x0, y0, x1, y1); defaults to the central 512x512 cutout
RUN_COMPARISONS = True  # Run 4-fold spatial holdout model comparisons

OUT = ROOT / "outputs/oral_report"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

from astropy.io import fits
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    gaussian_filter,
    label,
    map_coordinates,
)
from skimage.filters import threshold_otsu, threshold_triangle
from skimage.measure import regionprops
from threadpoolctl import threadpool_limits

from filters.full_ring import original_evidence
from filters.joint_model import (
    LocalFit,
    background_maps,
    detect,
    fit_deep,
    grade,
    propose,
    shell_template,
    spectrum_from_background,
)
from filters.precision import compare_nonring, reassess_candidate
from filters.proposals import EnvelopeIndex, deduplicate, scan_tile, starts
from filters.wall import components, measure_wall
from imaging.fits_image import FitsImage, normalize
from pipeline.scan import resolved_proposals
from settings import load_config

threadpool_limits(1)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.constrained_layout.use": True,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

CONFIG = load_config()
CFG = CONFIG["joint"] | {"wall": CONFIG["wall"]}
BEAM = CONFIG["proposals"]["reference_beam_px"]
PCFG = resolved_proposals(CONFIG["proposals"], BEAM)
manifest = []


def save(fig, name, source, note=""):
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    manifest[:] = [m for m in manifest if m["figure"] != name]
    manifest.append(dict(figure=name, source=source, note=note))
    plt.show()
    plt.close(fig)


def image(ax, a, title, cmap="inferno", **kw):
    finite = a[np.isfinite(a)]
    if "vmin" not in kw and finite.size:
        kw.update(vmin=np.percentile(finite, 1), vmax=np.percentile(finite, 99.5))
    im = ax.imshow(a, origin="lower", cmap=cmap, **kw)
    ax.set_title(title)
    ax.set_xlabel("x [pixel]")
    ax.set_ylabel("y [pixel]")
    return im


def table_figure(rows, headers, title, name, source):
    widths = [0.24, 0.26, 0.50] if len(headers) == 3 else [1 / len(headers)] * len(headers)
    wrapped = [
        [textwrap.fill(str(v), max(18, int(95 * widths[j]))) for j, v in enumerate(r)]
        for r in rows
    ]
    height = max(
        3.0, 1.0 + 0.31 * sum(max(v.count("\n") + 1 for v in row) + 0.3 for row in wrapped)
    )
    fig, ax = plt.subplots(figsize=(12, height))
    ax.axis("off")
    ax.set_title(title, pad=20)
    t = ax.table(
        cellText=wrapped,
        colLabels=headers,
        colWidths=widths,
        bbox=[0, 0, 1, 0.96],
        cellLoc="left",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    units = [1.3] + [max(v.count("\n") + 1 for v in row) + 0.3 for row in wrapped]
    for i, u in enumerate(units):
        for j in range(len(headers)):
            t[i, j].set_height(0.96 * u / sum(units))
    save(fig, name, source)


print("Project root:", ROOT, "\nFigure output:", FIG)
""")

md(r"""
## 01 FITS Header, Synthesized Beam, WCS, and Data Axes
`FitsImage.__init__()` inspects HDU headers with `memmap=True` without loading full spectral cubes into RAM. If `FITS_PATH` is absent locally, a small synthetic FITS file is created for demonstration.
""")

code(r"""
IS_REAL = FITS_PATH.is_file()
if not IS_REAL:
    FITS_PATH = OUT / "SYNTHETIC_header_demo.fits"
    h = fits.Header()
    h["TELESCOP"] = "SIMULATED"
    h["OBJECT"] = "SYNTHETIC_DEMO"
    h["CTYPE1"] = "GLON-CAR"
    h["CTYPE2"] = "GLAT-CAR"
    h["CRPIX1"] = 128.5
    h["CRPIX2"] = 128.5
    h["CRVAL1"] = 2.5
    h["CRVAL2"] = 0.0
    h["CDELT1"] = -2.2 / 3600
    h["CDELT2"] = 2.2 / 3600
    h["BMAJ"] = 8.0 / 3600
    h["BMIN"] = 8.0 / 3600
    h["BUNIT"] = "Jy/beam"
    fits.writeto(
        FITS_PATH,
        np.random.default_rng(41).normal(0, 1e-5, (256, 256)).astype("f4"),
        h,
        overwrite=True,
    )
    print("FITS_PATH not found; generated synthetic demonstration FITS.")

with fits.open(FITS_PATH, memmap=True, do_not_scale_image_data=True) as hdul:
    headers = [h.header.copy() for h in hdul]
    selected = next(
        i
        for i, h in enumerate(hdul)
        if h.is_image
        and h.header.get("NAXIS", 0) >= 2
        and h.header.get("NAXIS1", 0) > 1
        and h.header.get("NAXIS2", 0) > 1
    )

HEADER = headers[selected]
(OUT / "fits_headers.txt").write_text(
    "\n\n".join(f"HDU {i}\n{h.tostring(sep=chr(10), padding=False)}" for i, h in enumerate(headers)),
    encoding="utf-8",
)

keys = [
    "TELESCOP", "INSTRUME", "OBJECT", "DATE-OBS", "BUNIT", "NAXIS",
    "NAXIS1", "NAXIS2", "NAXIS3", "NAXIS4", "CTYPE1", "CTYPE2",
    "CTYPE3", "CTYPE4", "CRVAL3", "CUNIT3", "BMAJ", "BMIN", "BPA",
    "CLEANBMJ", "CLEANBMN", "BSCALE", "BZERO",
]
rows = [
    (k, str(HEADER[k]) if k in HEADER else "(absent)", HEADER.comments[k] if k in HEADER else "")
    for k in keys
]
table_figure(
    rows,
    ["Keyword", "Value", "Header comment"],
    ("Survey FITS" if IS_REAL else "Synthetic FITS") + " | Selected HDU Header",
    "01_header",
    str(FITS_PATH),
)

axis_rows = [
    (
        i,
        HEADER.get(f"NAXIS{i}"),
        HEADER.get(f"CTYPE{i}", ""),
        HEADER.get(f"CRVAL{i}", ""),
        HEADER.get(f"CDELT{i}", ""),
        HEADER.get(f"CUNIT{i}", ""),
    )
    for i in range(1, HEADER["NAXIS"] + 1)
]
table_figure(
    axis_rows,
    ["Axis", "Length", "CTYPE", "CRVAL", "CDELT", "Unit"],
    "FITS data axes (plane index 0 is read on non-spatial axes)",
    "02_axes",
    str(FITS_PATH),
)
""")

md(r"""
## 02 MeerKAT / SMGPS Continuum Data Products
In SARAO MeerKAT Galactic Plane Survey (`SMGPS`, Goedhart et al. 2024, MNRAS, 531, 649) `I_Mosaic` and `IFx_Mosaic` cubes, plane 0 (`SPECLNMF` index 0) contains the broadband continuum intensity at ~1.36 GHz (`8"` circularized beam, typical RMS `10-20 uJy/beam`).
""")

code(r"""
fig, axs = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1, 1.5]})
axs[0].axis("off")
axs[0].text(0.02, 0.92, "MeerKAT / SMGPS", fontsize=20, weight="bold", va="top")
axs[0].text(
    0.02,
    0.73,
    "64-dish interferometer (Karoo, South Africa)\n"
    "SMGPS L-band Galactic Plane Survey (~1.3 GHz)\n"
    "Synthesized beam: 8.0 arcsec FWHM\n"
    "Typical continuum RMS: 10-20 uJy/beam\n"
    "SPECLNMF plane 0: wideband Stokes I (~1359.7 MHz)",
    va="top",
    linespacing=1.8,
)
for lo, hi in [(-109, -2), (2, 61)]:
    axs[1].add_patch(Rectangle((lo, -1.5), hi - lo, 3, color="#277da8", alpha=0.75))
axs[1].set(
    xlim=(-180, 180),
    ylim=(-3, 3),
    xlabel="Galactic longitude l [deg]",
    ylabel="Galactic latitude b [deg]",
    title="SMGPS DR1 Galactic Plane Coverage",
)
axs[1].grid(alpha=0.2)
fig.text(0.12, -0.02, "Reference: Goedhart et al. (2024, MNRAS, 531, 649)", fontsize=9)
save(fig, "03_meerkat_smgps", "Goedhart et al. (2024)")
""")

md(r"""
## 03 Memory-Mapped First-Plane Overview & ROI Cutout
`FitsImage.read()` slices only the requested spatial window from disk. The effective beam FWHM in pixels is $b = \sqrt{\theta_{\mathrm{maj}}\theta_{\mathrm{min}}} / \sqrt{p_x p_y}$.
""")

code(r"""
with FitsImage(FITS_PATH, BEAM_ARCSEC) as fi:
    META = fi.metadata()
    HH, WW = fi.shape
    step = max(1, math.ceil(max(HH, WW) / 700))
    preview = np.stack([fi.read(0, y, WW, y + 1)[0, ::step] for y in range(0, HH, step)])
    if REAL_ROI is None:
        side = min(512, HH, WW)
        xa = (WW - side) // 2
        ya = (HH - side) // 2
        roi = (xa, ya, xa + side, ya + side)
    else:
        roi = tuple(map(int, REAL_ROI))
    xa, ya, xb, yb = roi
    if not (0 <= xa < xb <= WW and 0 <= ya < yb <= HH):
        raise ValueError("REAL_ROI lies outside image bounds")
    real_crop = fi.read(xa, ya, xb, yb)

fig, axs = plt.subplots(1, 2, figsize=(13, 5))
image(
    axs[0],
    preview,
    ("Survey" if IS_REAL else "Synthetic") + " first plane (subsampled)",
    extent=(0, WW, 0, HH),
)
axs[0].add_patch(Rectangle((xa, ya), xb - xa, yb - ya, fill=False, ec="cyan", lw=2))
im = image(axs[1], real_crop, "ROI cutout", extent=(xa, xb, ya, yb))
fig.colorbar(im, ax=axs[1], label=META["bunit"], shrink=0.7)
save(fig, "04_real_first_plane", str(FITS_PATH), f"ROI {roi}; stride {step}")
(OUT / "fits_metadata.json").write_text(
    json.dumps(META, indent=2, ensure_ascii=False), encoding="utf-8"
)
""")

md(r"""
## 04 Synthetic Multi-Morphology Test Field
Constructs a `384 x 384` field containing a complete ring, a partial elliptical arc, a filled disk, and an elongated ridge embedded in beam-correlated noise and a planar background gradient (`seed = 41`).
""")

code(r"""
rng = np.random.default_rng(41)
Y, X = np.indices((384, 384), dtype=float)
noise = gaussian_filter(rng.normal(size=X.shape), BEAM / 2.35482)
noise /= noise.std()
bg = 2 + 0.003 * X + 0.002 * Y
ring = 14 * shell_template(X, Y, 150, 150, 12, 0, 0, 1.8, BEAM)
arc = 12 * shell_template(X, Y, 280, 110, 17, 0.10, 0.04, 2, BEAM, ("arc", 0.4, 4.3))
disk = 12 * gaussian_filter((np.hypot(X - 100, Y - 280) < 12).astype(float), BEAM / 2.35482)
ridge = 11 * np.exp(-0.5 * ((X - 280) / 19) ** 2 - 0.5 * ((Y - 280) / 3) ** 2)
scene = (bg + noise + ring + arc + disk + ridge).astype("f4")

fig, ax = plt.subplots(figsize=(7, 6))
image(ax, scene, "Synthetic scene: ring, arc, disk, and ridge")
for x, y, t in [(150, 150, "ring"), (280, 110, "arc"), (100, 280, "disk"), (280, 280, "ridge")]:
    ax.text(x + 18, y + 15, t, color="cyan")
save(fig, "05_synthetic_scene", "Synthetic seed=41 + shell_template")
""")

md(r"""
## 05 Overlapping Tile Geometry & Beam Scaling
`starts()` steps tiles by $\Delta = L - O$, while `resolved_proposals()` scales linear dimensions by $b / b_{\mathrm{ref}}$ and pixel areas by $(b / b_{\mathrm{ref}})^2$.
""")

code(r"""
fig, axs = plt.subplots(1, 3, figsize=(16, 5))
for ax, title in zip(
    axs,
    ["FirstCheck overlapping tiles", "Search core + context halo", "Beam-scaled tile geometry"],
):
    image(ax, scene, title)

for y in starts(384, PCFG["tile_size"], PCFG["overlap"]):
    for x in starts(384, PCFG["tile_size"], PCFG["overlap"]):
        axs[0].add_patch(
            Rectangle((x, y), PCFG["tile_size"], PCFG["tile_size"], fill=False, ec="cyan", alpha=0.35)
        )
axs[0].add_patch(Rectangle((128, 128), 128, 128, fill=False, ec="lime", lw=2))
axs[1].add_patch(Rectangle((96, 96), 128, 128, fill=False, ec="lime", lw=2, label="core: 128 px"))
axs[1].add_patch(
    Rectangle((-32, -32), 384, 384, fill=False, ec="cyan", lw=2, label="context: 384 px")
)
axs[1].set(xlim=(-40, 390), ylim=(-40, 390))
axs[1].legend(loc="lower right")

axs[2].clear()
for factor in [0.5, 1.0, 2.0]:
    c = resolved_proposals(CONFIG["proposals"], BEAM * factor)
    axs[2].plot(
        factor,
        c["tile_size"],
        "o",
        label=f"{factor:g}x beam: tile={c['tile_size']}, overlap={c['overlap']}",
    )
axs[2].set(
    xlabel="Beam / reference beam",
    ylabel="Tile side [pixel]",
    title="Linear scaling with beam FWHM",
)
axs[2].legend(fontsize=8)
save(fig, "06_tiling", "starts / resolved_proposals / read_window")
""")

md(r"""
## 06 Percentile Normalization & Dual-Scale Smoothing
`normalize()` maps `[P_1, P_99.5]` onto `[0, 1]`, followed by Gaussian smoothing at `proposal_sigma` and `fragment_sigma`.
""")

code(r"""
TX = TY = 96
tile = scene[TY : TY + 128, TX : TX + 128]
norm = normalize(tile)
sm1 = gaussian_filter(norm, PCFG["proposal_sigma"])
sm2 = gaussian_filter(norm, PCFG["fragment_sigma"])

fig, axs = plt.subplots(1, 4, figsize=(16, 4))
for ax, a, t in zip(
    axs,
    [tile, norm, sm1, sm2],
    ["Raw tile", "Percentile normalized", "sigma = 0.65 px", "sigma = 1.2 px"],
):
    image(ax, a, t)
save(fig, "07_normalize_smooth", "normalize / scan_tile")
""")

md(r"""
## 07 Adaptive Multi-Threshold Connected Components
`scan_tile()` sweeps 12 threshold levels $T_k$ from $\min(T_{\mathrm{triangle}}, T_{\mathrm{Otsu}})$ up to `threshold_upper`.
""")

code(r"""
try:
    lower = min(float(threshold_triangle(sm2.ravel())), float(threshold_otsu(sm2.ravel())))
except ValueError:
    lower = float(np.percentile(sm2, 65))
lower = float(np.clip(lower, 0.08, PCFG["threshold_upper"] - 0.03))
levels = np.linspace(lower, PCFG["threshold_upper"], PCFG["threshold_levels"])

fig, axs = plt.subplots(2, 3, figsize=(12, 8))
for ax, t in zip(axs.flat, levels[[0, 2, 4, 6, 8, 11]]):
    labs, n = label(sm2 >= t)
    image(ax, labs, f"T={t:.3f}; regions={n}", cmap="tab20", vmin=0, vmax=max(n, 1))
save(fig, "08_thresholds", "scan_tile: threshold sweep")
""")

md(r"""
## 08 Morphological Closing vs. Topological Hole Filling
`binary_closing` bridges narrow sub-beam gaps ($M \bullet K = (M \oplus K) \ominus K$), while `binary_fill_holes` fills interior cavities enclosed by the rim without closing wide open arcs.
""")

code(r"""
yy, xx = np.indices((80, 80))
rr = np.hypot(xx - 40, yy - 40)
ph = np.arctan2(yy - 40, xx - 40)
base = (rr >= 18) & (rr <= 23)
masks = [base, base & ~((np.abs(ph) < 0.035) & (xx > 40)), base & ~(np.abs(ph) < 0.6)]

fig, axs = plt.subplots(3, 3, figsize=(10, 10))
for row, m, name in zip(axs, masks, ["Closed ring", "Narrow gap", "Wide opening"]):
    cl = binary_closing(m, iterations=PCFG["fragment_closing_px"])
    fill = binary_fill_holes(cl)
    for ax, a, t in zip(row, [m, cl, fill], ["Threshold mask", "Binary closing", "Hole filling"]):
        image(ax, a, name + "\n" + t, cmap="gray", vmin=0, vmax=1)
save(fig, "09_closing_filling", "binary_closing / binary_fill_holes")
""")

md(r"""
## 09 Envelope Geometry & Shape Filtering
Equivalent radius $r_{\mathrm{eq}} = \sqrt{A_{\mathrm{filled}} / \pi}$, solidity $A / A_{\mathrm{convex}}$, and eccentricity $\sqrt{1 - b^2/a^2}$ are evaluated on the hole-filled mask.
""")

code(r"""
t = levels[3]
mask = sm2 >= t
closed = binary_closing(mask, iterations=PCFG["fragment_closing_px"])
labs, _ = label(closed)
props = regionprops(labs)
target = min(props, key=lambda p: np.hypot(p.centroid[1] - (150 - TX), p.centroid[0] - (150 - TY)))
filled = binary_fill_holes(target.image)
shape = regionprops(filled.astype("u1"))[0]
area = int(filled.sum())
radius = np.sqrt(area / np.pi)
y0, x0, y1, x1 = target.bbox
contrast = float(np.median(sm2[y0:y1, x0:x1][target.image]) - np.median(sm2))
score = 0.4 * min(contrast / 0.3, 2) + 0.35 * shape.solidity + 0.25 * (1 - shape.eccentricity)

diagnostics = [
    ("Pre-fill pixel area", target.area, f"{PCFG['area_min']}..{PCFG['area_max']}"),
    ("Hole-filled area", area, "Used for equivalent radius"),
    ("Equivalent radius [px]", round(radius, 3), f"{PCFG['radius_min']:.1f}..{PCFG['radius_max']:.1f}"),
    ("Solidity", round(shape.solidity, 3), ">= 0.50"),
    ("Eccentricity", round(shape.eccentricity, 3), "<= 0.94"),
    ("Contrast", round(contrast, 3), ">= 0.12"),
    ("Envelope ranking score", round(score, 3), "Weighted contrast + shape"),
    ("Touches tile boundary", y0 == 0 or x0 == 0 or y1 == 128 or x1 == 128, "Must be False"),
]
table_figure(
    diagnostics,
    ["Metric", "Value", "Criterion"],
    "Connected-component envelope metrics",
    "10_region_decisions",
    "scan_tile",
)
""")

md(r"""
## 10 Full-Scene Envelope Extraction & Deduplication
Runs `scan_tile()` and spatial-grid `deduplicate()` across all overlapping tiles of the synthetic scene.
""")

code(r"""
all_proposals = []
tile_kept = []
for y in starts(scene.shape[0], PCFG["tile_size"], PCFG["overlap"]):
    for x in starts(scene.shape[1], PCFG["tile_size"], PCFG["overlap"]):
        local = scan_tile(scene[y : y + PCFG["tile_size"], x : x + PCFG["tile_size"]], x, y, PCFG)
        all_proposals.extend(local)
        tile_kept.extend(deduplicate(local, PCFG))
envelopes = deduplicate(tile_kept, PCFG)
ENV = EnvelopeIndex([c.row() for c in envelopes])

fig, axs = plt.subplots(1, 2, figsize=(13, 6))
for ax, cs, t in zip(
    axs,
    [all_proposals, envelopes],
    ["Raw multi-threshold proposals", "Deduplicated FirstCheck envelopes"],
):
    image(ax, scene, f"{t} (n={len(cs)})")
    for c in cs:
        ax.add_patch(Circle((c.center_x, c.center_y), c.radius_px, fill=False, ec="cyan", alpha=0.3))
save(fig, "11_firstcheck_dedup", "scan_tile / deduplicate")

with (OUT / "synthetic_firstcheck.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(envelopes[0].row()) if envelopes else ["center_x"])
    writer.writeheader()
    writer.writerows(c.row() for c in envelopes)
print(f"raw={len(all_proposals)}, tile_dedup={len(tile_kept)}, global_dedup={len(envelopes)}")
""")

md(r"""
## 11 Coarse Background Mesh & Correlated Noise PSD
`background_maps()` estimates local background $B$ and scatter $s$ with two-pass source masking ($z = (I - B)/s$), while `spectrum_from_background()` derives the stationary noise power spectrum from the tapered autocorrelation function.
""")

code(r"""
B, S, Z, EM, GOOD = background_maps(scene, BEAM, CFG)
POWER = spectrum_from_background(Z, GOOD, BEAM)

fig, axs = plt.subplots(1, 4, figsize=(17, 4))
for ax, a, t in zip(
    axs,
    [B, S, EM.astype(float), Z],
    ["Background B", "Noise scatter s", "Emission mask", "Whitened z = (I-B)/s"],
):
    image(ax, a, t)
save(fig, "12_background_noise", "background_maps / spectrum_from_background")
""")

md(r"""
## 12 Harmonic Matched-Filter Seeds & Envelope Gating
`propose()` combines FFT harmonic shell responses (`m = 0, 1, 2`) and connected intensity islands inside the central `128 x 128` core, filtered by `EnvelopeIndex.matches()`.
""")

code(r"""
search_noise = gaussian_filter(np.random.default_rng(83).normal(size=(384, 384)), BEAM / 2.35482)
search_noise /= search_noise.std()
search_raw = (2 + 0.002 * X + search_noise + 14 * shell_template(X, Y, 192, 192, 12, 0, 0, 1.8, BEAM)).astype("f4")

search_cs = []
for y in starts(384, 128, 64):
    for x in starts(384, 128, 64):
        search_cs.extend(scan_tile(search_raw[y : y + 128, x : x + 128], x, y, PCFG))
search_env = EnvelopeIndex([c.row() for c in deduplicate(search_cs, PCFG)])

sb, ss, sz, se, sg = background_maps(search_raw, BEAM, CFG)
sp = spectrum_from_background(sz, sg, BEAM)
seeds = propose(search_raw, sz, BEAM, sp, CFG)
matched = [s for s in seeds if search_env.matches(s["x"], s["y"], s["r"], BEAM, eta=0.70, low=0.30, high=2.0)]

fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, seq, title in zip(axs, [seeds, matched], ["Raw matched-filter seeds", "Envelope-matched seeds"]):
    image(ax, search_raw, f"{title} (n={len(seq)})")
    ax.add_patch(Rectangle((128, 128), 128, 128, fill=False, ec="lime"))
    for seed in seq:
        ax.add_patch(Circle((seed["x"], seed["y"]), seed["r"], fill=False, ec="cyan", alpha=0.4))
save(fig, "13_ring_seeds", "propose / EnvelopeIndex.matches")
""")

md(r"""
## 13 Adaptive Fitting Cutout & Background Annulus
`LocalFit` scales the circular fitting aperture $h = \lceil \max(1.8r, r + 3b) \rceil$ and outer background annulus $[r_0, r_1] = [\max(1.5r, r + 1.5b), \max(3.5r, r + 7b)]$ to each seed radius $r$.
""")

code(r"""
seed = (
    min(matched, key=lambda s: np.hypot(s["x"] - 192, s["y"] - 192) + abs(s["r"] - 12))
    if matched
    else dict(x=192.0, y=192.0, r=12.0, width=1.8, proposal_score=10.0, branch="diagnostic")
)
local = LocalFit(search_raw, sb, ss, se, seed, BEAM, sp, CFG)
r = seed["r"]
h = math.ceil(max(1.8 * r, r + 3 * BEAM))
r0 = max(1.5 * r, r + 1.5 * BEAM)
r1 = max(3.5 * r, r + 7 * BEAM)

fig, ax = plt.subplots(figsize=(7, 6))
image(ax, search_raw, "Seed-adaptive fitting and background radii")
for rad, color, name in [
    (r, "lime", "seed radius"),
    (h, "cyan", "fit aperture"),
    (r0, "white", "bg inner"),
    (r1, "dodgerblue", "bg outer"),
]:
    ax.add_patch(Circle((seed["x"], seed["y"]), rad, fill=False, ec=color, label=f"{name}: {rad:.1f} px"))
ax.add_patch(
    Rectangle((local.x0, local.y0), local.raw.shape[1], local.raw.shape[0], fill=False, ec="cyan", ls="--")
)
ax.set(xlim=(192 - r1 - 15, 192 + r1 + 15), ylim=(192 - r1 - 15, 192 + r1 + 15))
ax.legend(fontsize=8)
save(fig, "14_local_windows", "LocalFit.__init__ / local_background")
""")

md(r"""
## 14 Shell Support Templates & Joint Decomposition
$\rho^2 = (1+e_1)\Delta x^2 + 2e_2\Delta x\Delta y + (1-e_1)\Delta y^2$, convolved with the Gaussian beam: $T \propto G_{b/2.355} * [\exp(-(\rho-r)^2/(2w^2)) W(\phi)]$. `fit_deep()` jointly estimates planar background, non-negative point sources, and shell amplitude.
""")

code(r"""
fig, axs = plt.subplots(1, 4, figsize=(16, 4))
yy, xx = np.indices((80, 80), dtype=float)
supports = [("full", 0, 0), ("arc", 0.4, 4.3), ("bilateral", 0.4, 1.6)]
for ax, support in zip(axs[:3], supports):
    a = shell_template(xx, yy, 40, 40, 15, 0.16, 0.06, 2, BEAM, support)
    image(ax, a, support[0], vmin=0, vmax=1)
a = shell_template(xx, yy, 40, 40, 15, 0.16, 0.06, 2, BEAM, modulation=(0.65, 0.2))
image(axs[3], a, "modulated full ring", vmin=0, vmax=1)
save(fig, "15_model_families", "shell_template")

fit = fit_deep(search_raw, sb, ss, se, seed, BEAM, sp, CFG)
if fit is None:
    raise RuntimeError("Synthetic local fit returned None")
original, residual = components(search_raw, fit, BEAM)
yy, xx = np.indices(original.shape, dtype=float)
xx += fit["_origin"][0]
yy += fit["_origin"][1]
support = (fit["support_mode"], fit["phase"], fit["arc_angle"])
template = shell_template(xx, yy, *fit["_parameters"], BEAM, support)
signal = fit["shell_amplitude"] / fit["noise"] * template

fig, axs = plt.subplots(1, 4, figsize=(17, 4))
for ax, a, t in zip(
    axs,
    [original, residual, signal, residual - signal],
    ["Background subtracted", "PSF subtracted", "Fitted shell model", "Net residual"],
):
    image(ax, a, t)
save(fig, "16_joint_fit", "fit_deep / components")
print("Fitted parameters:", {k: fit[k] for k in ["r", "width", "shell_snr", "support_mode"]})
""")

md(r"""
## 15 Centre-Safe Transverse Wall Profiling
`measure_wall()` samples normal profiles around the fitted ellipse while clamping inward offsets before the origin, measuring $\Delta_{\mathrm{in}} = f_{\mathrm{peak}} - f_{\mathrm{inner}}$ and $\Delta_{\mathrm{out}} = f_{\mathrm{peak}} - f_{\mathrm{outer}}$.
""")

code(r"""
wall = measure_wall(search_raw, fit, BEAM)
fit.update(wall)
fit.update(original_evidence(search_raw, fit, BEAM))

phi = np.linspace(0, 2 * np.pi, 120, endpoint=False)
rad = fit["r"] / np.sqrt(1 + fit["e1"] * np.cos(2 * phi) + fit["e2"] * np.sin(2 * phi))
px = rad * np.cos(phi)
py = rad * np.sin(phi)
nx = (1 + fit["e1"]) * px + fit["e2"] * py
ny = fit["e2"] * px + (1 - fit["e1"]) * py
nn = np.hypot(nx, ny)
nx /= nn
ny /= nn

d = max(0.85 * BEAM, min(1.5 * BEAM, 1.5 * fit["width"]))
offset = np.linspace(-1.4 * d, 1.4 * d, 81)

fig, axs = plt.subplots(1, 2, figsize=(13, 5))
image(axs[0], residual, "Fitted ellipse and normal chords")
ox, oy = fit["_origin"]
axs[0].plot(fit["x"] + px - ox, fit["y"] + py - oy, "c-")
for k in [0, 15, 30, 45]:
    safe = np.maximum(offset, -0.95 * (px[k] * nx[k] + py[k] * ny[k]))
    sx = fit["x"] + px[k] + nx[k] * safe - ox
    sy = fit["y"] + py[k] + ny[k] * safe - oy
    values = map_coordinates(residual, [sy, sx], order=1, mode="constant", cval=np.nan)
    line = axs[1].plot(offset / BEAM, values, label=f"{np.degrees(phi[k]):.0f} deg")[0]
    axs[0].plot(sx, sy, color=line.get_color())
axs[1].axvline(0, color="k", ls="--", alpha=0.4)
axs[1].set(
    xlabel="Normal offset [beam FWHM]",
    ylabel="Intensity / local noise",
    title="Transverse normal profiles",
)
axs[1].legend()
save(fig, "17_wall_profiles", "measure_wall")

table_figure(
    [(k, round(float(v), 4)) for k, v in wall.items() if not k.startswith("_")],
    ["Wall metric", "Value"],
    "Measured transverse wall statistics",
    "18_wall_metrics",
    "measure_wall",
)
""")

md(r"""
## 16 Four-Fold Spatial Block Cross-Validation
Pixels are partitioned into $2 \times 2$ checkerboard blocks of side $q = \lceil b \rceil$: $k = (\lfloor x/q \rfloor + 2\lfloor y/q \rfloor) \bmod 4$. Out-of-fold SSE gains $G_{\mathrm{disk}} = 1 - E_{\mathrm{ring}} / E_{\mathrm{disk}}$ and $G_{\mathrm{blob}} = 1 - E_{\mathrm{ring}} / E_{\mathrm{blob}}$ separate genuine rings from filled disks and single/double Gaussian lobes.
""")

code(r"""
yy, xx = np.indices((128, 128), dtype=float)
rr = np.hypot(xx - 64, yy - 64)
fold = ((xx // math.ceil(BEAM) + 2 * (yy // math.ceil(BEAM))) % 4).astype(int)

fig, ax = plt.subplots(figsize=(5, 5))
image(ax, fold, "4-fold spatial checkerboard blocks", cmap="tab10", vmin=0, vmax=9)
save(fig, "19_spatial_folds", "compare_nonring")

comparison_rows = []
if RUN_COMPARISONS:
    signals = {
        "ring": 14 * shell_template(xx, yy, 64, 64, 12, 0, 0, 1.8, BEAM),
        "disk": 14 * gaussian_filter((rr < 12).astype(float), BEAM / 2.35482),
        "gaussian": 14 * np.exp(-0.5 * (rr / 5) ** 2),
        "two_blobs": (
            14 * np.exp(-0.5 * ((xx - 57) / 3) ** 2 - 0.5 * ((yy - 64) / 3) ** 2)
            + 12 * np.exp(-0.5 * ((xx - 71) / 3) ** 2 - 0.5 * ((yy - 64) / 3) ** 2)
        ),
    }
    for name, sig in signals.items():
        eps = gaussian_filter(np.random.default_rng(41).normal(size=xx.shape), BEAM / 2.35482)
        eps /= eps.std()
        raw = (sig + eps + 0.002 * xx).astype("f4")
        bb, ss_, zz, ee, gg = background_maps(raw, BEAM, CFG)
        pp = spectrum_from_background(zz, gg, BEAM)
        known = dict(x=64.0, y=64.0, r=12.0, width=1.8, proposal_score=10.0, branch="diagnostic")
        ll = LocalFit(raw, bb, ss_, ee, known, BEAM, pp, CFG)
        pars = np.array([64.0, 64.0, 12.0, 0.0, 0.0, 1.8])
        row = ll.score(pars, ll.evaluate(pars), ("full", 0.0, 0.0))
        stats = compare_nonring(raw, row, BEAM, CFG)
        comparison_rows.append(dict(kind=name, **stats))

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    names = [r["kind"] for r in comparison_rows]
    ix = np.arange(len(names))
    for j, key in enumerate(["ring", "disk", "blob"]):
        axs[0].bar(ix + (j - 1) * 0.24, [r[f"precision_cv_{key}_sse"] for r in comparison_rows], 0.24, label=key)
    axs[0].set_xticks(ix, names)
    axs[0].set(ylabel="Held-out SSE", title="Out-of-fold residual sum of squares")
    axs[0].legend()

    for j, key in enumerate(["disk", "blob"]):
        axs[1].bar(ix + (j - 0.5) * 0.34, [r[f"precision_cv_{key}_gain"] for r in comparison_rows], 0.34, label=key)
    axs[1].axhline(0.02, color="k", ls="--", label="acceptance margin (0.02)")
    axs[1].set_yscale("symlog", linthresh=0.05)
    axs[1].set_xticks(ix, names)
    axs[1].set(ylabel="1 - SSE_ring / SSE_null", title="Spatial holdout predictive gain")
    axs[1].legend()
    save(fig, "20_nonring_competition", "compare_nonring")
""")

md(r"""
## 17 End-to-End Automated Window Detection (`detect()`)
Runs the complete `detect()` pipeline from blind seed generation through `precision_grade()` and quality sub-tiering (`gold` / `silver` / `borderline`).
""")

code(r"""
automatic = detect(search_raw, BEAM, CFG, search_env, (0, 0))
auto_rows = automatic["candidates"]

fig, ax = plt.subplots(figsize=(7, 6))
image(ax, search_raw, "End-to-end detect() output")
colors = {"result": "lime", "unconfirmed_result": "cyan", "excluded": "red"}
for row in auto_rows:
    tier = row.get("tier", grade(row, CFG)["tier"])
    qtier = row.get("quality_tier", "")
    tag = f"{tier} ({qtier})" if qtier and tier == "result" else tier
    ax.add_patch(Circle((row["x"], row["y"]), row["r"], fill=False, ec=colors[tier], lw=2))
    ax.text(row["x"] + row["r"], row["y"], tag, color=colors[tier], fontsize=8)
save(fig, "21_automatic_decisions", "detect / select_model / precision_grade")

summary = [
    {
        k: r.get(k)
        for k in [
            "x", "y", "r", "tier", "quality_tier", "reason",
            "shell_snr", "original_wall_fraction",
            "precision_cv_disk_gain", "precision_cv_blob_gain",
        ]
    }
    for r in auto_rows
]
print(json.dumps(summary, indent=2))
if summary:
    table_figure(
        [
            (round(r["x"], 2), round(r["y"], 2), round(r["r"], 2), r["tier"], r.get("quality_tier", ""), r["reason"])
            for r in summary
        ],
        ["x", "y", "r", "tier", "quality", "reason"],
        "Automated candidate summary",
        "22_decision_table",
        "detect",
    )
(OUT / "automatic_synthetic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
""")

md(r"""
## 18 Synthetic Control Suite Summary & Methodological Scope
Summarizes recorded results from `checks/precision_synthetic_controls.json` and key operational assumptions.
""")

code(r"""
validation = ROOT / "checks/precision_synthetic_controls.json"
if validation.exists():
    record = json.loads(validation.read_text(encoding="utf-8"))
    cases = record.get("cases", [])
    rows = [(r["kind"], r["seed"], r["tier"], ", ".join(r.get("failures", []))) for r in cases]
    if rows:
        table_figure(
            rows,
            ["Morphology", "Seed", "Tier", "Failed gates"],
            "Synthetic positive and negative control suite",
            "23_repository_validation",
            str(validation),
        )

table_figure(
    [
        ("Envelope pre-screening", "Faint or heavily fragmented arcs below threshold may be missed"),
        ("Bounded radius bank", "Scales dynamically with survey beam FWHM up to non-wrapping FFT halo"),
        ("Stationary PSD variance", "Local empirical noise covariance within each 384x384 context window"),
        ("Spatial block holdout", "4-fold beam-sized checkerboard cross-validation against disk and lobe models"),
        ("Quality sub-tiers", "Dimensionless gold / silver / borderline grading via radius_beams and CV gain"),
    ],
    ["Component", "Operational scope"],
    "Pipeline design summary",
    "24_limits",
    "Volcano V6",
)
""")

md(r"""
## 19 Figure Manifest, Package Versions, and Source Inspection
Writes `figure_index.md` and `versions.json`, and provides `show_source(fn)` for inspecting module implementations.
""")

code(r"""
import importlib.metadata

versions = {
    m: importlib.metadata.version(m)
    for m in ["numpy", "scipy", "astropy", "scikit-image", "matplotlib"]
}
(OUT / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
(OUT / "figure_manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)

index = ["# Diagnostic Figure Index", "", f"Input FITS: `{FITS_PATH}` (real={IS_REAL})", ""]
for item in manifest:
    index.extend(
        [
            f"## {item['figure']}",
            f"Source: {item['source']}. {item['note']}",
            f"![{item['figure']}](figures/{item['figure']}.png)",
            "",
        ]
    )
(OUT / "figure_index.md").write_text("\n".join(index), encoding="utf-8")


def show_source(function):
    lines, start = inspect.getsourcelines(function)
    print(f"{inspect.getsourcefile(function)}:{start}")
    print("".join(f"{i:4d}  {s}" for i, s in enumerate(lines, start)))


print("Exported", len(manifest), "figure groups to", FIG)
print("Package versions:", versions)
""")

nb = dict(
    nbformat=4,
    nbformat_minor=5,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "file_extension": ".py"},
    },
    cells=cells,
)
for i, c in enumerate(cells):
    c["id"] = f"oral-{i:03d}"

HERE.mkdir(parents=True, exist_ok=True)
dest = HERE / "Volcano_V6_Oral_Figures.ipynb"
dest.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(dest, f"({len(cells)} cells)")
