"""Generate a schematic of Volcano's sliding-window tiling
and two-pass 64x64 px background estimation.
"""

import argparse
import math
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable


# ---------------------------------------------------------------------------
# Two-pass background estimation (matches src/volcano/background.py)
# ---------------------------------------------------------------------------
def robust_sigma(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    if len(a) < 10:
        return float("nan")
    s = 1.4826022185 * np.median(np.abs(a - np.median(a)))
    return float(max(s, 0.15 * np.std(a), 1e-30))


def clipped_stats(a):
    v = np.asarray(a)
    v = v[np.isfinite(v)]
    if v.size < 10:
        return float("nan"), float("nan")
    for _ in range(5):
        m = float(np.median(v))
        s = robust_sigma(v)
        good = np.abs(v - m) < 3 * s
        if good.all() or good.sum() < 30:
            break
        v = v[good]
    return float(np.median(v)), robust_sigma(v)


def background_maps(raw, beam, step=64):
    n, m = raw.shape
    ny = math.ceil(n / step)
    nx = math.ceil(m / step)
    bm = np.zeros((ny, nx))
    sm = np.zeros_like(bm)
    for iy in range(ny):
        for ix in range(nx):
            bm[iy, ix], sm[iy, ix] = clipped_stats(
                raw[iy * step : min(n, (iy + 1) * step), ix * step : min(m, (ix + 1) * step)]
            )
    grid_good = np.isfinite(bm) & np.isfinite(sm) & (sm > 0)
    if not grid_good.all():
        nearest = distance_transform_edt(~grid_good, return_distances=False, return_indices=True)
        bm = bm[tuple(nearest)]
        sm = sm[tuple(nearest)]
    yy, xx = np.indices(raw.shape)
    coords = [(yy + 0.5) / step - 0.5, (xx + 0.5) / step - 0.5]
    b1 = map_coordinates(bm, coords, order=1, mode="nearest")
    s1 = map_coordinates(sm, coords, order=1, mode="nearest")
    valid = np.isfinite(raw)
    z1 = np.where(valid, (raw - b1) / s1, 0.0)
    emission1 = binary_dilation((z1 > 3.8) | (~valid), iterations=max(1, round(0.6 * beam)))
    good1 = valid & ~emission1 & (np.abs(z1) < 4)
    # Pass 2: re-estimate mesh outside masked bright emission
    for iy in range(ny):
        for ix in range(nx):
            sl = (
                slice(iy * step, min(n, (iy + 1) * step)),
                slice(ix * step, min(m, (ix + 1) * step)),
            )
            values = raw[sl][good1[sl]]
            if len(values) >= 80:
                bm[iy, ix], sm[iy, ix] = clipped_stats(values)
    b2 = map_coordinates(bm, coords, order=1, mode="nearest")
    s2 = map_coordinates(sm, coords, order=1, mode="nearest")
    z2 = np.where(valid, (raw - b2) / s2, 0.0)
    emission2 = binary_dilation((z2 > 3.8) | (~valid), iterations=max(1, round(0.6 * beam)))
    return b2, s2, z2, emission1, emission2


# ---------------------------------------------------------------------------
# Realistic synthetic Galactic continuum mosaic (with diffuse gradient + rings)
# ---------------------------------------------------------------------------
def build_synthetic_mosaic(H=440, W=540, beam=3.64, seed=42):
    rng = np.random.default_rng(seed)
    sigma_b = beam / 2.354820045
    yy, xx = np.indices((H, W), dtype=float)

    # Beam-correlated noise with mild spatial rms variation
    white = rng.normal(0.0, 1.0, (H, W))
    corr_noise = gaussian_filter(white, sigma_b)
    corr_noise /= np.std(corr_noise)
    rms_grad = 0.85 + 0.35 * (xx / W) + 0.15 * (yy / H)
    noise = corr_noise * rms_grad

    # Smooth Galactic diffuse emission gradient + broad diffuse ridge
    bg = (
        1.5
        + 7.5 * (xx / W) ** 1.2
        + 4.5 * (yy / H)
        + 5.5 * np.exp(-0.5 * (((xx - 390) / 115.0) ** 2 + ((yy - 310) / 95.0) ** 2))
        + 3.0 * np.exp(-0.5 * (((xx - 110) / 85.0) ** 2 + ((yy - 115) / 70.0) ** 2))
    )

    signal = np.zeros((H, W), dtype=float)

    def add_ring(cx, cy, r, w, amp, e1=0.0, e2=0.0, central_amp=0.0, arc=None):
        dx, dy = xx - cx, yy - cy
        rho = np.sqrt(np.maximum((1 + e1) * dx * dx + 2 * e2 * dx * dy + (1 - e1) * dy * dy, 0.0))
        shell = np.exp(-0.5 * ((rho - r) / w) ** 2)
        if arc is not None:
            phi0, span = arc
            ang = np.mod(np.arctan2(dy, dx) - phi0, 2 * np.pi)
            shell *= ang <= span
        shell = gaussian_filter(shell, sigma_b)
        shell = amp * shell / max(shell.max(), 1e-12)
        nonlocal signal
        signal += shell
        if central_amp > 0:
            psf = np.exp(-0.5 * (dx * dx + dy * dy) / sigma_b**2)
            signal += central_amp * psf

    def add_point(cx, cy, amp, sx=None, sy=None):
        dx, dy = xx - cx, yy - cy
        s1 = sigma_b if sx is None else sx
        s2 = sigma_b if sy is None else sy
        nonlocal signal
        signal += amp * np.exp(-0.5 * (dx * dx / s1**2 + dy * dy / s2**2))

    # Window k sits at x in [28, 412), y in [28, 412); core k sits at x in [156, 284), y in [156, 284)
    # Core k+1 sits at x in [252, 380), y in [156, 284); overlap x in [252, 284)
    # 1. Strong ring + central source inside Core k
    add_ring(196, 202, r=16.5, w=2.2, amp=13.5, e1=0.06, central_amp=6.5)
    # 2. Faint ring inside Core k
    add_ring(218, 256, r=12.5, w=2.0, amp=5.8, e2=-0.08)
    # 3. Boundary ring right inside the 32 px core overlap zone (center at x=268, y=214)
    add_ring(268, 214, r=18.0, w=2.4, amp=11.0, e1=-0.05)
    # 4. Partial arc in Core k+1 (halo of Window k)
    add_ring(332, 245, r=15.0, w=2.2, amp=9.5, arc=(0.4, 4.1))
    # 5. Bright compact sources & extended HII-like clump in the halo (to show emission masking!)
    add_point(92, 240, amp=18.0, sx=2.5 * sigma_b, sy=2.0 * sigma_b)
    add_point(108, 345, amp=16.0)
    add_point(340, 108, amp=19.0, sx=2.2 * sigma_b, sy=2.2 * sigma_b)
    add_ring(96, 134, r=14.0, w=2.2, amp=10.5)
    add_point(255, 348, amp=14.0)
    add_point(455, 195, amp=15.0)
    add_ring(445, 295, r=15.0, w=2.2, amp=10.0)

    return bg + signal + noise


def main():
    beam = 3.64
    H, W = 440, 540
    mosaic = build_synthetic_mosaic(H=H, W=W, beam=beam)

    # Window k origin (x0, y0)
    x0, y0 = 28, 28
    ctx = 384
    core = 128
    halo = (ctx - core) // 2  # 128
    stride = 96
    mesh = 64

    win_k = mosaic[y0 : y0 + ctx, x0 : x0 + ctx]
    b_map, s_map, z_map, em1, _ = background_maps(win_k, beam=beam, step=mesh)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "mathtext.fontset": "dejavusans",
        }
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(15.0, 5.15), gridspec_kw={"width_ratios": [1.22, 1.0, 1.0], "wspace": 0.24}
    )

    vmin_I, vmax_I = np.percentile(mosaic, [2, 99.3])

    # =========================================================================
    # Panel (a): Overlapping Sliding Windows on the Mosaic
    # =========================================================================
    ax = axes[0]
    im_a = ax.imshow(mosaic, origin="lower", cmap="inferno", vmin=vmin_I, vmax=vmax_I)

    # Window k (solid)
    ax.add_patch(
        Rectangle((x0, y0), ctx, ctx, fill=False, edgecolor="#38BDF8", linewidth=2.0, zorder=4)
    )
    ax.add_patch(
        Rectangle(
            (x0 + halo, y0 + halo),
            core,
            core,
            fill=False,
            edgecolor="#FBBF24",
            linewidth=2.3,
            zorder=6,
        )
    )

    # Window k+1 (shifted right by stride = 96 px, dashed)
    x1 = x0 + stride
    ax.add_patch(
        Rectangle(
            (x1, y0),
            ctx,
            ctx,
            fill=False,
            edgecolor="#93C5FD",
            linewidth=1.5,
            linestyle="--",
            zorder=3,
        )
    )
    ax.add_patch(
        Rectangle(
            (x1 + halo, y0 + halo),
            core,
            core,
            fill=False,
            edgecolor="#FB7185",
            linewidth=2.0,
            linestyle="--",
            zorder=6,
        )
    )

    # Shaded 32-px core overlap strip
    ov_x = x1 + halo  # x0 + 128 + 96 = 252
    ov_w = core - stride  # 32
    ax.add_patch(
        Rectangle(
            (ov_x, y0 + halo),
            ov_w,
            core,
            facecolor="#FDE047",
            alpha=0.22,
            edgecolor="none",
            hatch="///",
            zorder=5,
        )
    )

    # Clean dimension arrows & annotations
    # 1. Context window label (top-left of Window k)
    ax.text(
        x0 + 6,
        y0 + ctx - 10,
        r"Window $k$: $384\times 384$ px",
        color="#38BDF8",
        fontsize=8.6,
        fontweight="bold",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.58),
        zorder=8,
    )
    ax.text(
        x1 + ctx - 6,
        y0 + ctx - 10,
        r"Window $k+1$",
        color="#93C5FD",
        fontsize=8.3,
        fontweight="bold",
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.58),
        zorder=8,
    )

    # 2. Left 128 px halo double arrow (cleanly placed in open lower-left halo)
    ax.annotate(
        "",
        xy=(x0 + halo, y0 + 48),
        xytext=(x0, y0 + 48),
        arrowprops=dict(arrowstyle="<->", color="white", lw=1.4),
        zorder=8,
    )
    ax.text(
        x0 + halo / 2,
        y0 + 38,
        "128 px halo",
        color="white",
        fontsize=8.0,
        ha="center",
        va="top",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", fc="black", ec="none", alpha=0.60),
        zorder=8,
    )

    # 3. Stride = 96 px arrow between Core k left edge and Core k+1 left edge
    y_stride = y0 + halo + core + 24
    ax.annotate(
        "",
        xy=(x1 + halo, y_stride),
        xytext=(x0 + halo, y_stride),
        arrowprops=dict(arrowstyle="->", color="#FBBF24", lw=1.6),
        zorder=8,
    )
    ax.plot([x0 + halo, x0 + halo], [y0 + halo + core, y_stride + 5], color="#FBBF24", lw=0.9, ls=":")
    ax.plot([x1 + halo, x1 + halo], [y0 + halo + core, y_stride + 5], color="#FB7185", lw=0.9, ls=":")
    ax.text(
        x0 + halo + stride / 2,
        y_stride + 7,
        "Stride = 96 px",
        color="#FDE68A",
        fontsize=8.2,
        ha="center",
        va="bottom",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", fc="black", ec="none", alpha=0.62),
        zorder=8,
    )

    # 4. Core k / Core k+1 labels & 32 px overlap callout
    ax.text(
        x0 + halo + 5,
        y0 + halo + 6,
        r"Core $k$",
        color="#FBBF24",
        fontsize=8.1,
        fontweight="bold",
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65),
        zorder=8,
    )
    ax.text(
        x1 + halo + core - 5,
        y0 + halo + 6,
        r"Core $k+1$",
        color="#FDA4AF",
        fontsize=8.0,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65),
        zorder=8,
    )
    ax.annotate(
        "32 px core overlap\n(edge ring safe)",
        xy=(ov_x + ov_w / 2, y0 + halo + 12),
        xytext=(ov_x + 42, y0 + 66),
        color="#FEF08A",
        fontsize=7.9,
        fontweight="bold",
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="#FDE047", lw=0.75, alpha=0.70),
        arrowprops=dict(arrowstyle="->", color="#FEF08A", lw=1.2, connectionstyle="arc3,rad=-0.15"),
        zorder=9,
    )

    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_xlabel("Mosaic $x$ (px)")
    ax.set_ylabel("Mosaic $y$ (px)")
    ax.set_title("(a) Overlapping Sliding Windows", fontweight="bold", pad=8)

    # =========================================================================
    # Panel (b): Two-Pass 64x64 px Background Mesh inside Window k
    # =========================================================================
    ax = axes[1]
    ax.imshow(win_k, origin="lower", cmap="inferno", vmin=vmin_I, vmax=vmax_I)

    # Draw exact 6x6 grid of 64x64 px cells
    for g in range(mesh, ctx, mesh):
        ax.axvline(g, color="white", lw=0.85, ls="--", alpha=0.65, zorder=4)
        ax.axhline(g, color="white", lw=0.85, ls="--", alpha=0.65, zorder=4)

    # Outer border (384x384) and central 128x128 search core
    ax.add_patch(Rectangle((0, 0), ctx, ctx, fill=False, edgecolor="#38BDF8", lw=2.2, zorder=5))
    ax.add_patch(
        Rectangle((halo, halo), core, core, fill=False, edgecolor="#FBBF24", lw=2.3, zorder=7)
    )

    # Pass-1 dilated emission mask (Z > 3.8) excluded during Pass-2 mesh stats
    ax.contourf(
        em1.astype(float),
        levels=[0.5, 1.5],
        colors=["none"],
        hatches=["xxxx"],
        alpha=0.0,
        zorder=6,
    )
    # Colored translucent fill + crisp cyan contour for masked emission
    overlay = np.zeros((ctx, ctx, 4), dtype=float)
    overlay[em1] = [0.13, 0.83, 0.93, 0.30]  # cyan translucent
    ax.imshow(overlay, origin="lower", zorder=6)
    ax.contour(em1.astype(float), levels=[0.5], colors=["#22D3EE"], linewidths=1.1, zorder=6)

    # Highlight one 64x64 cell in top-left with annotation
    ax.add_patch(
        Rectangle((0, 5 * mesh), mesh, mesh, fill=False, edgecolor="white", lw=1.6, zorder=7)
    )
    ax.annotate(
        r"$64\times 64$ px" + "\ncell (6×6)",
        xy=(mesh / 2, 5 * mesh + 8),
        xytext=(92, 342),
        color="white",
        fontsize=8.1,
        fontweight="bold",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="white", lw=0.7, alpha=0.68),
        arrowprops=dict(arrowstyle="->", color="white", lw=1.1),
        zorder=9,
    )

    # Annotate masked emission cleanly pointing to the nearby masked ring
    ax.annotate(
        r"Pass-1 mask ($Z>3.8$)" + "\nexcluded in Pass 2",
        xy=(68, 92),
        xytext=(12, 16),
        color="#67E8F9",
        fontsize=7.9,
        fontweight="bold",
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="#22D3EE", lw=0.75, alpha=0.74),
        arrowprops=dict(arrowstyle="->", color="#67E8F9", lw=1.3, connectionstyle="arc3,rad=0.12"),
        zorder=9,
    )

    # Core label
    ax.text(
        halo + core / 2,
        halo + core + 9,
        r"Central $128\times 128$ core ($2\times 2$ cells)",
        color="#FBBF24",
        fontsize=8.0,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.16", fc="black", ec="none", alpha=0.65),
        zorder=8,
    )

    ax.set_xlim(0, ctx)
    ax.set_ylim(0, ctx)
    ax.set_xticks([0, 64, 128, 192, 256, 320, 384])
    ax.set_yticks([0, 64, 128, 192, 256, 320, 384])
    ax.set_xlabel(r"Window $k$ local $x$ (px)")
    ax.set_ylabel(r"Window $k$ local $y$ (px)")
    ax.set_title(r"(b) Two-Pass $64\times 64$ Background Mesh", fontweight="bold", pad=8)

    # =========================================================================
    # Panel (c): Resulting Standardized Map Z = (I - B) / s
    # =========================================================================
    ax = axes[2]
    im_c = ax.imshow(z_map, origin="lower", cmap="RdBu_r", vmin=-3.5, vmax=7.5)
    ax.add_patch(Rectangle((0, 0), ctx, ctx, fill=False, edgecolor="#38BDF8", lw=2.0, zorder=5))
    ax.add_patch(
        Rectangle((halo, halo), core, core, fill=False, edgecolor="#F59E0B", lw=2.3, zorder=6)
    )

    # Subtle background-contour overlay of B(x,y) to show removed diffuse gradient
    cs = ax.contour(
        b_map,
        levels=[6, 8, 10, 12, 14],
        colors=["#1E293B"],
        linewidths=0.85,
        alpha=0.50,
        zorder=4,
    )
    ax.clabel(
        cs,
        inline=True,
        fontsize=7.2,
        fmt=r"$B=%.0f$",
        manual=[(52, 300), (145, 315), (230, 315), (305, 315), (345, 295)],
    )

    ax.text(
        halo + core / 2,
        halo + core + 9,
        "Proposals searched inside core",
        color="#B45309",
        fontsize=8.0,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#F59E0B", lw=0.8, alpha=0.92),
        zorder=8,
    )
    ax.text(
        10,
        10,
        "Diffuse gradient removed;\n" + r"contours show fitted $B(x,y)$",
        color="#0F172A",
        fontsize=7.8,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#94A3B8", lw=0.75, alpha=0.90),
        zorder=8,
    )

    ax.set_xlim(0, ctx)
    ax.set_ylim(0, ctx)
    ax.set_xticks([0, 64, 128, 192, 256, 320, 384])
    ax.set_yticks([0, 64, 128, 192, 256, 320, 384])
    ax.set_xlabel(r"Window $k$ local $x$ (px)")
    ax.set_ylabel(r"Window $k$ local $y$ (px)")
    ax.set_title(r"(c) Standardized Map $Z = (I - B)/s$", fontweight="bold", pad=8)

    # Flush colorbar matching exact height of Panel (c) without shrinking its axes
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4.8%", pad=0.08)
    cbar = fig.colorbar(im_c, cax=cax)
    cbar.set_label(r"$Z$ (local $\sigma$)", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8.0)

    ap = argparse.ArgumentParser(description="Render the sliding-window background schematic.")
    ap.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "out")
    args = ap.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "sliding_window_background_schematic.png"
    pdf_path = out_dir / "sliding_window_background_schematic.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
