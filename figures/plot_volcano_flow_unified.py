"""Generate the publication-ready Volcano pipeline framework figure matching
the exact styling and color palette of Section 3 figures (fig1–fig5).

Outputs (default: ./out relative to this script; override with --output-dir):
  - volcano_detection_flow.png  (300 dpi)
  - volcano_detection_flow.pdf
  - volcano_detection_flow.svg
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    Rectangle,
)


# ---------------------------------------------------------------------------
# Unified Section 3 Palette & Typography
# ---------------------------------------------------------------------------
WHITE = "#FFFFFF"
INK = "#1E242B"           # Titles, primary curves, math
MUTED = "#596573"         # Secondary labels / captions
RULE = "#9AA5B1"          # Hairline axes, dividers, guides
LIGHT_GRID = "#E4E8EE"    # Subtle gridlines / background tint
CARD_BG = "#FAFBFC"       # Whisper-light tint strictly where helpful (sub-areas)

# Unified Section 3 plotting palette
CLR_CLEAR = "#1b7f5f"
CLR_FAIR = "#d9822b"
CLR_TENT = "#a94442"
CLR_PREF = "#5c6b7a"
CLR_CONT = "#d95f02"
CLR_SURVEY_BLUE = "#1f77b4"

# Monochrome slate-blue colormap for PSD & harmonic positive lobes
_slate_colors = np.array(
    [
        [1.000, 1.000, 1.000, 0.00],
        [0.865, 0.892, 0.922, 0.65],
        [0.680, 0.735, 0.795, 0.85],
        [0.480, 0.548, 0.625, 0.95],
        [0.290, 0.348, 0.415, 1.00],
        [0.145, 0.185, 0.235, 1.00],
    ]
)
CMAP_SLATE = LinearSegmentedColormap.from_list("sec3_slate", _slate_colors)

# Canvas geometry (inches): crisp 2x3 grid suitable for both ApJL 2-col & 16:9 PPT
W_IN = 11.40
H_IN = 6.20


def add_ax(fig, x: float, y: float, w: float, h: float):
    """Create a transparent frameless axes in inch coordinates."""
    ax = fig.add_axes([x / W_IN, y / H_IN, w / W_IN, h / H_IN])
    ax.set_facecolor("none")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def panel_header(ax_root, x: float, y: float, w: float, h: float, title: str, tag: str | None = None, tag_color: str = CLR_PREF):
    """Bold serif panel title matching fig1–fig5, with optional understated stage chip."""
    ax_root.text(
        x + 0.02,
        y + h - 0.03,
        title,
        color=INK,
        fontsize=10.6,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=5,
    )
    if tag:
        ax_root.text(
            x + w - 0.02,
            y + h - 0.045,
            tag,
            color=tag_color,
            fontsize=7.3,
            fontweight="bold",
            ha="right",
            va="top",
            bbox=dict(
                boxstyle="round,pad=0.22,rounding_size=0.18",
                facecolor=WHITE,
                edgecolor=tag_color,
                linewidth=0.75,
                alpha=0.95,
            ),
            zorder=5,
        )


def panel_caption(ax_root, x: float, y: float, w: float, text: str):
    """Clean centered single-line summary below each panel."""
    ax_root.text(
        x + w / 2.0,
        y + 0.13,
        text,
        color=MUTED,
        fontsize=8.1,
        ha="center",
        va="center",
        zorder=5,
    )


def draw_connector(ax_root, x0: float, y0: float, x1: float, y1: float, *, color: str = RULE, ls: str = "-", lw: float = 1.15, label: str | None = None, label_dy: float = 0.10):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5.0,head_width=3.2",
        color=color,
        linestyle=ls,
        linewidth=lw,
        mutation_scale=1.0,
        zorder=6,
    )
    ax_root.add_patch(arr)
    if label:
        ax_root.text(
            0.5 * (x0 + x1),
            0.5 * (y0 + y1) + label_dy,
            label,
            color=color,
            fontsize=7.0,
            ha="center",
            va="center",
            style="italic",
            bbox=dict(boxstyle="round,pad=0.12", facecolor=WHITE, edgecolor="none", alpha=0.92),
            zorder=7,
        )


# ---------------------------------------------------------------------------
# Panel (a): Sliding Window & Noise PSD
# ---------------------------------------------------------------------------
def draw_panel_a(fig, ax_root, x: float, y: float, w: float, h: float):
    panel_header(ax_root, x, y, w, h, "(a) Windowing & Noise PSD")

    # Left: synthetic radio ring patch in magma + sliding window boxes + beam
    im_s = 1.50
    im_x = x + 0.08
    im_y = y + 0.44
    ax_im = add_ax(fig, im_x, im_y, im_s, im_s)

    rng = np.random.default_rng(11)
    n = 128
    yy, xx = np.mgrid[0:n, 0:n]
    noise = gaussian_filter(rng.normal(0.0, 1.0, (n, n)), 1.6)
    noise = 0.11 * noise / np.std(noise)
    bg = 0.16 * (xx / n) + 0.12 * (yy / n)

    def make_ring(cx, cy, r, wd, amp, arc=None):
        dx, dy = xx - cx, yy - cy
        rr = np.hypot(dx, dy)
        s = np.exp(-0.5 * ((rr - r) / wd) ** 2)
        if arc is not None:
            ang = np.mod(np.arctan2(dy, dx) - arc[0], 2 * np.pi)
            s *= (ang <= arc[1]).astype(float)
        return amp * gaussian_filter(s, 1.5)

    img = (
        bg
        + noise
        + make_ring(60, 60, 18.0, 2.4, 1.05)
        + 0.42 * np.exp(-0.5 * ((xx - 60) ** 2 + (yy - 60) ** 2) / 3.4**2)
        + make_ring(98, 38, 11.5, 2.0, 0.56, arc=(0.4, 3.6))
        + 0.65 * np.exp(-0.5 * ((xx - 28) ** 2 + (yy - 98) ** 2) / 3.8**2)
    )
    vmin, vmax = np.percentile(img, [4, 99.6])
    ax_im.imshow(img, origin="lower", cmap="magma", vmin=vmin, vmax=vmax, interpolation="bilinear")

    # Sliding window core (solid) + halo (dashed)
    ax_im.add_patch(Rectangle((12, 12), 104, 104, fill=False, edgecolor=WHITE, lw=0.70, ls="--", alpha=0.72, zorder=4))
    ax_im.add_patch(Rectangle((34, 34), 60, 60, fill=False, edgecolor=WHITE, lw=0.95, alpha=0.95, zorder=4))

    # Beam inset bottom-left
    ax_im.add_patch(Rectangle((4.5, 4.5), 17.0, 17.0, facecolor="#0D0819", edgecolor=WHITE, lw=0.55, alpha=0.80, zorder=5))
    ax_im.add_patch(Ellipse((13.0, 13.0), 9.6, 6.2, angle=32, facecolor=WHITE, edgecolor="none", alpha=0.96, zorder=6))

    for sp in ax_im.spines.values():
        sp.set_visible(True)
        sp.set_color(INK)
        sp.set_linewidth(0.75)
    ax_im.set_xlim(0, n)
    ax_im.set_ylim(0, n)

    ax_root.text(im_x + im_s / 2, im_y - 0.12, "384 px window (128 px core)", color=MUTED, fontsize=7.2, ha="center", va="center")

    # Right: 2D correlated noise PSD P(k)
    psd_s = 1.40
    psd_x = x + w - psd_s - 0.14
    psd_y = im_y + 0.05
    ax_psd = add_ax(fig, psd_x, psd_y, psd_s, psd_s)

    k = np.linspace(-1.0, 1.0, 110)
    kx, ky = np.meshgrid(k, k)
    psd = np.exp(-0.5 * ((kx / 0.34) ** 2 + (ky / 0.42) ** 2)) + 0.12 * np.exp(-0.5 * ((kx / 0.68) ** 2 + (ky / 0.68) ** 2))
    psd /= psd.max()

    ax_psd.contourf(kx, ky, psd, levels=np.linspace(0.08, 1.04, 8), cmap=CMAP_SLATE, zorder=2)
    ax_psd.contour(kx, ky, psd, levels=[0.18, 0.38, 0.60, 0.82], colors=[INK], linewidths=0.60, alpha=0.72, zorder=3)
    ax_psd.plot([-1.04, 1.04], [0, 0], color=RULE, lw=0.55, ls=":", zorder=3.5)
    ax_psd.plot([0, 0], [-1.04, 1.04], color=RULE, lw=0.55, ls=":", zorder=3.5)
    ax_psd.add_patch(Circle((0, 0), 0.96, fill=False, edgecolor=RULE, lw=0.70, zorder=4))
    ax_psd.text(1.04, 0.0, r"$k_x$", color=INK, fontsize=8.0, ha="left", va="center", zorder=5)
    ax_psd.text(0.0, 1.05, r"$k_y$", color=INK, fontsize=8.0, ha="center", va="bottom", zorder=5)
    ax_psd.set_xlim(-1.14, 1.24)
    ax_psd.set_ylim(-1.14, 1.24)
    ax_psd.set_aspect("equal")

    ax_root.text(psd_x + psd_s / 2, im_y - 0.12, r"Correlated PSD $P(\mathbf{k})$", color=MUTED, fontsize=7.2, ha="center", va="center")

    panel_caption(ax_root, x, y, w, r"$Z=(I-B)/\sigma$  $\cdot$  2-pass $\sigma$-clipped bg  $\cdot$  envelope index")


# ---------------------------------------------------------------------------
# Panel (b): Harmonic Seeding & Island Branch
# ---------------------------------------------------------------------------
def draw_panel_b(fig, ax_root, x: float, y: float, w: float, h: float):
    panel_header(ax_root, x, y, w, h, "(b) Candidate Proposals")

    # Top row: three 2D harmonic kernels m = 0, 1, 2
    ks = 0.72
    gap = 0.30
    total_kw = 3 * ks + 2 * gap
    kx0 = x + (w - total_kw) / 2.0
    ky0 = y + 1.18

    g = np.linspace(-1.35, 1.35, 84)
    gx, gy = np.meshgrid(g, g)
    rr = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    shell = np.exp(-0.5 * ((rr - 0.78) / 0.19) ** 2)

    for idx, m in enumerate((0, 1, 2)):
        axk = add_ax(fig, kx0 + idx * (ks + gap), ky0, ks, ks)
        kern = shell * (1.0 if m == 0 else np.cos(m * ang))
        pos = np.clip(kern, 0.0, None)
        neg = np.clip(-kern, 0.0, None)
        if pos.max() > 0:
            axk.contourf(gx, gy, pos, levels=np.linspace(0.18, 1.04, 6), cmap=CMAP_SLATE, zorder=2)
            axk.contour(gx, gy, pos, levels=[0.35, 0.72], colors=[INK], linewidths=0.60, zorder=3)
        if neg.max() > 0.15:
            axk.contour(gx, gy, neg, levels=[0.35, 0.72], colors=[RULE], linewidths=0.60, linestyles="--", zorder=3)
        axk.add_patch(Circle((0, 0), 1.28, fill=False, edgecolor=LIGHT_GRID, lw=0.75, zorder=1))
        axk.set_xlim(-1.34, 1.34)
        axk.set_ylim(-1.34, 1.34)
        axk.set_aspect("equal")

        ax_root.text(
            kx0 + idx * (ks + gap) + ks / 2.0,
            ky0 + ks + 0.10,
            rf"$m = {m}$",
            color=INK,
            fontsize=8.6,
            ha="center",
            va="center",
        )

    # Bottom: crisp 1D response curve S(r)
    cw = 2.66
    ch = 0.56
    cx0 = x + (w - cw) / 2.0 + 0.08
    cy0 = y + 0.48
    ax_c = add_ax(fig, cx0, cy0, cw, ch)

    r_axis = np.linspace(0.0, 1.0, 220)
    resp = (
        0.15
        + 0.78 * np.exp(-0.5 * ((r_axis - 0.36) / 0.095) ** 2)
        + 0.30 * np.exp(-0.5 * ((r_axis - 0.72) / 0.115) ** 2)
    )
    ax_c.fill_between(r_axis, 0.0, resp, color="#E7ECF2", zorder=1)
    ax_c.plot(r_axis, resp, color=INK, lw=1.25, zorder=3)
    ax_c.axhline(0.42, color=CLR_CONT, lw=0.85, ls="--", zorder=2)
    ax_c.scatter([0.36], [0.93], s=22, color=CLR_SURVEY_BLUE, edgecolor=WHITE, lw=0.6, zorder=4)
    ax_c.text(0.98, 0.47, r"$S = 2.5$", color=CLR_CONT, fontsize=7.0, ha="right", va="bottom")

    for sp in ("bottom", "left"):
        ax_c.spines[sp].set_visible(True)
        ax_c.spines[sp].set_color(INK)
        ax_c.spines[sp].set_linewidth(0.80)
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.08)

    ax_root.text(cx0 - 0.11, cy0 + ch / 2.0, r"$S$", color=INK, fontsize=8.8, ha="center", va="center")
    ax_root.text(cx0 + cw + 0.06, cy0 + 0.02, r"$r$", color=INK, fontsize=8.8, ha="left", va="center")

    panel_caption(ax_root, x, y, w, r"$P(\mathbf{k})$-norm FFT + islands ($Z=2.5,4,6$)  $\cdot$  $\leq 16$ seeds/win")


# ---------------------------------------------------------------------------
# Panel (c): Forward Joint Modeling on Unsmoothed Image
# ---------------------------------------------------------------------------
def draw_panel_c(fig, ax_root, x: float, y: float, w: float, h: float):
    panel_header(ax_root, x, y, w, h, "(c) Joint Forward Modeling")

    ts = 0.72
    gap = 0.14
    total_tw = 4 * ts + 3 * gap
    tx0 = x + (w - total_tw) / 2.0
    ty0 = y + 1.15

    g = np.linspace(-1.35, 1.35, 96)
    gx, gy = np.meshgrid(g, g)
    rho = np.sqrt(1.08 * gx**2 + 0.12 * gx * gy + 0.92 * gy**2)
    ang = np.mod(np.arctan2(gy, gx), 2.0 * np.pi)
    base = np.exp(-0.5 * ((rho - 0.74) / 0.14) ** 2)

    def blur_norm(arr):
        out = gaussian_filter(arr, 2.0)
        return out / max(out.max(), 1e-12)

    models = [
        (blur_norm(base), "Uniform"),
        (blur_norm(base * (1.0 + 0.72 * np.cos(ang - 0.55))), r"Mod. ($\alpha$)"),
        (blur_norm(base * (np.mod(ang - 0.25, 2 * np.pi) <= 1.25 * np.pi)), "Single arc"),
        (
            blur_norm(
                base
                * (
                    np.minimum(
                        np.abs(np.angle(np.exp(1j * (ang - 0.35)))),
                        np.abs(np.angle(np.exp(1j * (ang - 0.35 - np.pi)))),
                    )
                    <= 0.34 * np.pi
                )
            ),
            "Bilateral",
        ),
    ]

    for i, (arr, lbl) in enumerate(models):
        axm = add_ax(fig, tx0 + i * (ts + gap), ty0, ts, ts)
        axm.imshow(arr, origin="lower", cmap="magma", vmin=0.0, vmax=1.0, interpolation="bilinear")
        axm.contour(arr, levels=[0.42, 0.78], colors=[WHITE], linewidths=0.40, alpha=0.48)
        for sp in axm.spines.values():
            sp.set_visible(True)
            sp.set_color(INK)
            sp.set_linewidth(0.70)
        ax_root.text(
            tx0 + i * (ts + gap) + ts / 2.0,
            ty0 - 0.14,
            lbl,
            color=INK,
            fontsize=7.8,
            ha="center",
            va="center",
        )

    # Prominent equation pill
    ax_root.add_patch(
        Rectangle(
            (x + 0.34, y + 0.44),
            w - 0.68,
            0.40,
            facecolor=CARD_BG,
            edgecolor=LIGHT_GRID,
            linewidth=0.85,
            zorder=2,
        )
    )
    ax_root.text(
        x + w / 2.0,
        y + 0.64,
        r"$I = B_0 + \sum_i c_i G_i + a\,T_\theta + \varepsilon$",
        color=INK,
        fontsize=10.6,
        ha="center",
        va="center",
        zorder=4,
    )

    panel_caption(ax_root, x, y, w, r"Unsmoothed image  $\cdot$  Huber + QR/NNLS  $\cdot$  $\leq 2$ mod./win")


# ---------------------------------------------------------------------------
# Panel (d): Rim Wall Profile & 4-Fold Spatial CV
# ---------------------------------------------------------------------------
def draw_panel_d(fig, ax_root, x: float, y: float, w: float, h: float):
    panel_header(ax_root, x, y, w, h, "(d) Rim Test & 4-Fold CV", tag="STAGE 1", tag_color=CLR_PREF)

    # Left: normal profile I_rad(Delta s), pre vs post point-source subtraction
    pw = 1.62
    ph = 1.18
    px0 = x + 0.24
    py0 = y + 0.59
    ax_p = add_ax(fig, px0, py0, pw, ph)

    ds = np.linspace(-1.4, 1.4, 240)
    after = 0.12 + 0.82 * np.exp(-0.5 * (ds / 0.29) ** 2) - 0.12 * np.exp(-0.5 * ((ds + 0.92) / 0.34) ** 2)
    before = after + 0.46 * np.exp(-0.5 * ((ds + 1.32) / 0.34) ** 2)

    ax_p.fill_between(ds, 0.0, after, where=(np.abs(ds) <= 0.50), color="#E6EBF2", zorder=1)
    ax_p.plot(ds, before, color=RULE, lw=1.05, ls="--", zorder=2, label="pre-sub")
    ax_p.plot(ds, after, color=INK, lw=1.35, zorder=3, label="post-sub")
    ax_p.axvline(0.0, color=LIGHT_GRID, lw=0.80, ls=":", zorder=1.5)
    ax_p.scatter([0.0], [0.94], s=20, color=INK, edgecolor=WHITE, lw=0.5, zorder=4)

    ax_p.text(-1.28, 0.68, "pre", color=MUTED, fontsize=7.6, style="italic", ha="left", va="bottom")
    ax_p.text(0.42, 0.64, "post", color=INK, fontsize=7.6, style="italic", ha="left", va="bottom")
    ax_p.text(0.95, 0.20, "+knot\nveto", color=CLR_TENT, fontsize=6.6, ha="center", va="bottom")

    for sp in ("bottom", "left"):
        ax_p.spines[sp].set_visible(True)
        ax_p.spines[sp].set_color(INK)
        ax_p.spines[sp].set_linewidth(0.80)
    ax_p.set_xlim(-1.42, 1.42)
    ax_p.set_ylim(-0.04, 1.09)

    ax_root.text(px0 + pw / 2.0, py0 - 0.14, r"Normal offset $\Delta s$", color=INK, fontsize=8.0, ha="center", va="center")
    ax_root.text(px0 - 0.14, py0 + ph / 2.0, r"$I_{\mathrm{rad}}$", color=INK, fontsize=8.6, ha="center", va="center")

    # Right: 6x6 4-fold spatial block grid
    gs = 1.18
    gx0 = x + w - gs - 0.14
    gy0 = py0
    ax_g = add_ax(fig, gx0, gy0, gs, gs)

    n_blk = 6
    fold_palette = ["#45566B", "#7B8C9F", "#BCC7D4", "#ECF0F5"]
    for iy in range(n_blk):
        for ix in range(n_blk):
            fk = (ix + 2 * iy) % 4
            alpha_f = 0.28 if fk == 0 else 0.80
            ax_g.add_patch(
                Rectangle(
                    (ix, iy),
                    1.0,
                    1.0,
                    facecolor=fold_palette[fk],
                    alpha=alpha_f,
                    edgecolor=WHITE,
                    linewidth=0.80,
                    zorder=2,
                )
            )
    ax_g.add_patch(Circle((n_blk / 2.0, n_blk / 2.0), 1.88, fill=False, edgecolor=INK, lw=1.40, zorder=4))
    for sp in ax_g.spines.values():
        sp.set_visible(True)
        sp.set_color(INK)
        sp.set_linewidth(0.75)
    ax_g.set_xlim(0, n_blk)
    ax_g.set_ylim(0, n_blk)
    ax_g.set_aspect("equal")

    ax_root.text(gx0 + gs / 2.0, py0 - 0.14, "4-fold blocks (vs. disk, 1G, 2G)", color=MUTED, fontsize=7.2, ha="center", va="center")

    panel_caption(ax_root, x, y, w, r"$G_D = 1 - E_{\rm sh}/E_{\rm disk}$,  $G_G = 1 - E_{\rm sh}/\min(E_{\rm 1G},E_{\rm 2G})$")


# ---------------------------------------------------------------------------
# Panel (e): Preferred vs. Contested Decision Plane (Inside detect())
# ---------------------------------------------------------------------------
def draw_panel_e(fig, ax_root, x: float, y: float, w: float, h: float):
    panel_header(ax_root, x, y, w, h, "(e) Preferred vs. Contested", tag="STAGE 1 · detect()", tag_color=CLR_PREF)

    pw = 2.66
    ph = 1.24
    px0 = x + 0.48
    py0 = y + 0.56
    ax_p = add_ax(fig, px0, py0, pw, ph)

    # Coordinate range matching fig2(c) intuition: G_D in [-0.32, 0.92], G_G in [-1.25, 0.95]
    ax_p.set_xlim(-0.32, 0.92)
    ax_p.set_ylim(-1.25, 0.95)

    # Rejected / incompatible background
    ax_p.add_patch(Rectangle((-0.32, -1.25), 0.22, 2.20, facecolor="#F0F2F5", edgecolor="none", zorder=0))
    ax_p.add_patch(Rectangle((-0.10, -1.25), 1.02, 0.25, facecolor="#F0F2F5", edgecolor="none", zorder=0))

    # Contested L-shaped tolerance region: G_D >= -0.10, G_G >= -1.00, min < 0.02
    ax_p.add_patch(Rectangle((-0.10, -1.00), 0.12, 1.95, facecolor=CLR_CONT, alpha=0.14, edgecolor="none", zorder=1))
    ax_p.add_patch(Rectangle((0.02, -1.00), 0.90, 1.02, facecolor=CLR_CONT, alpha=0.14, edgecolor="none", zorder=1))

    # Preferred upper-right quadrant: min(G_D, G_G) >= 0.02
    ax_p.add_patch(Rectangle((0.02, 0.02), 0.90, 0.93, facecolor=CLR_PREF, alpha=0.18, edgecolor="none", zorder=1))

    # Floor & gain=0.02 boundaries
    ax_p.axvline(0.02, ymin=0.0, ymax=1.0, color=CLR_PREF, lw=1.0, ls="--", zorder=2)
    ax_p.axhline(0.02, xmin=0.0, xmax=1.0, color=CLR_PREF, lw=1.0, ls="--", zorder=2)
    ax_p.plot([-0.10, -0.10], [-1.00, 0.95], color=RULE, lw=0.80, ls=":", zorder=2)
    ax_p.plot([-0.10, 0.92], [-1.00, -1.00], color=RULE, lw=0.80, ls=":", zorder=2)

    # Schematic dots mirroring real fig2(c), kept clear of label boxes
    rng = np.random.default_rng(7)
    pref_x = np.clip(rng.normal(0.30, 0.18, 46), 0.05, 0.84)
    pref_y = np.clip(rng.normal(0.34, 0.18, 46), 0.06, 0.86)
    keep_p = ~((pref_x > 0.25) & (pref_x < 0.86) & (pref_y > 0.50))
    pref_x, pref_y = pref_x[keep_p], pref_y[keep_p]

    cont_x = np.concatenate([rng.uniform(0.05, 0.52, 14), rng.uniform(-0.08, 0.00, 5)])
    cont_y = np.concatenate([rng.uniform(-0.88, -0.05, 14), rng.uniform(-0.55, 0.45, 5)])
    keep_c = ~((cont_x > 0.26) & (cont_y > -0.78) & (cont_y < -0.22))
    cont_x, cont_y = cont_x[keep_c], cont_y[keep_c]

    rej_x = np.array([-0.20, -0.24, -0.18, 0.14, 0.30])
    rej_y = np.array([0.15, -0.40, -1.12, -1.14, -1.11])

    ax_p.scatter(pref_x, pref_y, s=12, color=CLR_PREF, alpha=0.72, edgecolors="none", zorder=3)
    ax_p.scatter(cont_x, cont_y, s=14, color=CLR_CONT, alpha=0.88, edgecolors=WHITE, lw=0.3, zorder=4)
    ax_p.scatter(rej_x, rej_y, s=16, color=RULE, marker="x", lw=0.95, zorder=4)

    # Clean in-panel labels
    ax_p.text(
        0.56, 0.70,
        "preferred (n=875)\ndirect → result",
        color=INK, fontsize=7.0, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=CLR_PREF, lw=0.68, alpha=0.95),
        zorder=5,
    )
    ax_p.text(
        0.55, -0.50,
        "contested (n=107)\n+4 strict rim cuts*",
        color=CLR_CONT, fontsize=6.85, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=CLR_CONT, lw=0.68, alpha=0.95),
        zorder=5,
    )
    ax_p.text(-0.21, -1.13, "rej.", color=MUTED, fontsize=6.4, ha="center", va="center", zorder=5)

    for sp in ("bottom", "left"):
        ax_p.spines[sp].set_visible(True)
        ax_p.spines[sp].set_color(INK)
        ax_p.spines[sp].set_linewidth(0.80)
    ax_p.set_xticks([-0.10, 0.02, 0.50])
    ax_p.set_xticklabels(["−0.1", "0.02", "0.5"], fontsize=7.0, color=INK)
    ax_p.get_xticklabels()[0].set_ha("right")
    ax_p.get_xticklabels()[1].set_ha("left")
    ax_p.set_yticks([-1.0, 0.02, 0.6])
    ax_p.set_yticklabels(["−1.0", "0.02", "0.6"], fontsize=7.1, color=INK)
    ax_p.tick_params(length=2.8, width=0.7, pad=2.5)

    ax_root.text(px0 + pw / 2.0, py0 - 0.24, r"Disk gain $G_D$", color=INK, fontsize=7.9, ha="center", va="center")
    ax_root.text(px0 - 0.38, py0 + ph / 2.0, r"Gaussian gain $G_G$", color=INK, fontsize=7.9, ha="center", va="center", rotation=90)

    panel_caption(ax_root, x, y, w, r"*run $\geq 5 b$, weak arc $\geq 2/3$, $C_r \geq 0.12$, rough $\leq 0.20$")


# ---------------------------------------------------------------------------
# Panel (f): Post-Detection Decoupled eCDF Clarity Grading (Q_pct)
# ---------------------------------------------------------------------------
def draw_panel_f(fig, ax_root, x: float, y: float, w: float, h: float):
    panel_header(ax_root, x, y, w, h, "(f) eCDF Clarity Grading $Q_{\\rm pct}$", tag="STAGE 2 · grade_ecdf()", tag_color=CLR_CLEAR)

    # Top block: 6 equal-weight (1/6) native catalog metrics
    bar_x = x + 0.14
    bar_w = w - 0.28
    bar_y = y + 1.41
    bar_h = 0.31
    feats = ["Smooth", "Cont.", "Wall", "Round", "S/N", "Cavity"]
    fw = bar_w / 6.0

    ax_root.text(bar_x, bar_y + bar_h + 0.09, "6 native catalog metrics  (eCDF mid-rank in [0, 1], weight = 1/6)", color=MUTED, fontsize=6.95, ha="left", va="bottom")

    for i, name in enumerate(feats):
        fx = bar_x + i * fw
        ax_root.add_patch(
            Rectangle(
                (fx + 0.015, bar_y),
                fw - 0.03,
                bar_h,
                facecolor="#EEF2F6",
                edgecolor=CLR_PREF,
                linewidth=0.72,
                zorder=2,
            )
        )
        ax_root.text(fx + fw / 2.0, bar_y + bar_h / 2.0, name, color=INK, fontsize=7.45, fontweight="bold", ha="center", va="center", zorder=3)

    # Small downward arrow to Q_pct bar
    draw_connector(ax_root, x + w / 2.0, bar_y - 0.03, x + w / 2.0, bar_y - 0.23, color=CLR_CLEAR, lw=1.0)
    ax_root.text(x + w / 2.0 + 0.08, bar_y - 0.13, r"$Q_{\rm pct} = 100 \times \mathrm{mean}$", color=CLR_CLEAR, fontsize=7.0, ha="left", va="center")

    # Middle block: Equal-count tertiles along [0, 100]
    sy = y + 0.84
    sh = 0.31
    tiers = [
        (0.0, 100.0 / 3.0, CLR_TENT, "tentative\n(lower 1/3)"),
        (100.0 / 3.0, 200.0 / 3.0, CLR_FAIR, "fair\n(mid 1/3)"),
        (200.0 / 3.0, 100.0, CLR_CLEAR, "clear\n(upper 1/3)"),
    ]
    for lo, hi, col, lbl in tiers:
        tx0 = bar_x + (lo / 100.0) * bar_w
        tw = ((hi - lo) / 100.0) * bar_w
        ax_root.add_patch(
            Rectangle((tx0, sy), tw, sh, facecolor=col, alpha=0.86, edgecolor=WHITE, linewidth=0.9, zorder=2)
        )
        ax_root.text(tx0 + tw / 2.0, sy + sh / 2.0, lbl, color=WHITE, fontsize=7.2, fontweight="bold", ha="center", va="center", zorder=3)

    # Scale ticks below Q_pct bar
    for val, txt in ((0.0, "0"), (100.0 / 3.0, "P33.3"), (200.0 / 3.0, "P66.7"), (100.0, "100")):
        tx = bar_x + (val / 100.0) * bar_w
        ax_root.plot([tx, tx], [sy - 0.01, sy - 0.055], color=INK, lw=0.75, zorder=3)
        ax_root.text(tx, sy - 0.075, txt, color=INK, fontsize=6.9, ha="center", va="top")

    # Bottom block: decoupling properties
    fy = y + 0.38
    ax_root.text(bar_x, fy + 0.16, "Decoupled design:", color=MUTED, fontsize=6.9, ha="left", va="bottom")
    props = ["CSV-only input", "No fitted weights", "Pure tertiles"]
    chip_w = bar_w / 3.0
    for i, fl in enumerate(props):
        cx = bar_x + i * chip_w
        ax_root.add_patch(
            Rectangle((cx + 0.015, fy - 0.04), chip_w - 0.03, 0.18, facecolor=CARD_BG, edgecolor=RULE, lw=0.62, zorder=2)
        )
        ax_root.text(cx + chip_w / 2.0, fy + 0.05, fl, color=INK, fontsize=6.55, ha="center", va="center", zorder=3)

    panel_caption(ax_root, x, y, w, r"Parameter-free eCDF ($\rho=+0.65$, $n=248$)  $\cdot$  does not alter admission")


# ---------------------------------------------------------------------------
# Main Assembly
# ---------------------------------------------------------------------------
def main():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )

    fig = plt.figure(figsize=(W_IN, H_IN), facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H_IN)
    ax.set_facecolor(WHITE)
    ax.axis("off")

    # 2 x 3 balanced grid with breathing room for subtle arrows & row divider
    mx = 0.24
    my_bot = 0.18
    my_top = 0.28
    gx = 0.42
    gy = 0.56

    pw = (W_IN - 2 * mx - 2 * gx) / 3.0       # ~3.36 in
    ph = (H_IN - my_bot - my_top - gy) / 2.0  # ~2.59 in

    xs = [mx + i * (pw + gx) for i in range(3)]
    y_top = my_bot + ph + gy
    y_bot = my_bot

    # Subtle row banner label + crisp divider separating Detection from Admission/Grading
    div_y = my_bot + ph + gy * 0.52
    ax.plot([mx, W_IN - mx], [div_y, div_y], color=LIGHT_GRID, lw=1.0, zorder=0)

    # Very light vertical dashed separator between Stage 1 (detect) and Stage 2 (classify)
    sep_x = xs[2] - gx * 0.50
    ax.plot([sep_x, sep_x], [my_bot + 0.04, y_bot + ph - 0.02], color=CLR_CLEAR, lw=0.85, ls="--", alpha=0.45, zorder=0)

    # Draw panels
    draw_panel_a(fig, ax, xs[0], y_top, pw, ph)
    draw_panel_b(fig, ax, xs[1], y_top, pw, ph)
    draw_panel_c(fig, ax, xs[2], y_top, pw, ph)
    draw_panel_d(fig, ax, xs[0], y_bot, pw, ph)
    draw_panel_e(fig, ax, xs[1], y_bot, pw, ph)
    draw_panel_f(fig, ax, xs[2], y_bot, pw, ph)

    # Clean, whisper-light connectors showing actual execution flow
    mid_top = y_top + ph * 0.50
    mid_bot = y_bot + ph * 0.50
    draw_connector(ax, xs[0] + pw + 0.06, mid_top, xs[1] - 0.06, mid_top, color=RULE)
    draw_connector(ax, xs[1] + pw + 0.06, mid_top, xs[2] - 0.06, mid_top, color=RULE)

    # Elegant Z-return from (c) bottom to (d) top via the gap
    ax.plot(
        [xs[2] + pw * 0.50, xs[2] + pw * 0.50, xs[0] + pw * 0.50],
        [y_top - 0.02, div_y, div_y],
        color=RULE,
        lw=1.05,
        zorder=1,
    )
    draw_connector(ax, xs[0] + pw * 0.50, div_y, xs[0] + pw * 0.50, y_bot + ph + 0.02, color=RULE)

    # Bottom row connectors: (d) -> (e) solid; (e) - -> (f) dashed (post-detection!)
    draw_connector(ax, xs[0] + pw + 0.06, mid_bot, xs[1] - 0.06, mid_bot, color=CLR_PREF)
    draw_connector(
        ax, xs[1] + pw + 0.04, mid_bot, xs[2] - 0.04, mid_bot,
        color=CLR_CLEAR, ls="--", lw=1.15, label="decoupled", label_dy=0.14
    )

    # Clean header line matching publication style
    ax.text(
        mx,
        H_IN - 0.04,
        "Volcano Detection & Clarity-Grading Framework",
        color=INK,
        fontsize=8.3,
        fontweight="bold",
        ha="left",
        va="top",
    )
    ax.text(
        W_IN - mx,
        H_IN - 0.045,
        "Primary catalog counts shown (N = 982)  ·  Stage 1: Frozen Detection & CV  →  Stage 2: Decoupled Visual Grading",
        color=MUTED,
        fontsize=7.1,
        ha="right",
        va="top",
    )

    ap = argparse.ArgumentParser(description="Render the Volcano detection & grading flow figure.")
    ap.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "out")
    args = ap.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "volcano_detection_flow.png"
    pdf_path = out_dir / "volcano_detection_flow.pdf"
    svg_path = out_dir / "volcano_detection_flow.svg"

    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    fig.savefig(svg_path, facecolor=WHITE)
    plt.close(fig)
    print(f"Saved:\n  {png_path}\n  {pdf_path}\n  {svg_path}")


if __name__ == "__main__":
    main()
