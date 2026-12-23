"""Build an interactive HTML browser for eCDF tertile-graded Volcano detections.

Usage:
    python build_gallery_ecdf.py --catalog graded_catalog.csv \
        --results-root path/to/outputs_all --out gallery_out/
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

THUMB_SIZE = 280


def find_frame_box(arr: np.ndarray, x_hint: tuple[int, int], y_hint: tuple[int, int]) -> tuple[int, int, int, int]:
    x0, x1 = x_hint
    y0, y1 = y_hint
    gray = arr[y0:y1, x0:x1].mean(axis=2)
    ys = np.where((gray < 110).mean(axis=1) > 0.75)[0]
    xs = np.where((gray < 110).mean(axis=0) > 0.75)[0]
    if ys.size >= 2 and xs.size >= 2:
        top, bot = int(ys[0]) + 1, int(ys[-1])
        left, right = int(xs[0]) + 1, int(xs[-1])
        if bot - top > 250 and right - left > 250:
            return (x0 + left, y0 + top, x0 + right, y0 + bot)
    return (182, 137, 566, 521) if x_hint[0] < 600 else (848, 137, 1232, 521)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=pathlib.Path, required=True, help="graded_catalog.csv from grade_ecdf.py")
    ap.add_argument("--results-root", type=pathlib.Path, required=True, help="Root containing <survey>/<mosaic>/result/rank_*.png")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output directory for HTML and cropped thumbs")
    args = ap.parse_args()

    thumbs_raw = args.out / "thumbs" / "raw"
    thumbs_fit = args.out / "thumbs" / "fit"
    thumbs_raw.mkdir(parents=True, exist_ok=True)
    thumbs_fit.mkdir(parents=True, exist_ok=True)

    with args.catalog.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    q_vals = np.array([float(r["Q_pct"]) for r in rows], dtype=float)
    t_lo, t_hi = [float(v) for v in np.percentile(q_vals, [33.333333, 66.666667])]

    def ensure_thumb(row: dict) -> str:
        grp, mos, rk = row.get("survey_group", ""), row.get("mosaic", ""), str(row["rank"])
        tid = f"{mos}_r{rk}"
        p_raw, p_fit = thumbs_raw / f"{tid}.jpg", thumbs_fit / f"{tid}.jpg"
        if p_raw.exists() and p_fit.exists():
            return "cached"
        png = args.results_root / grp / mos / "result" / f"rank_{rk}.png"
        if not png.is_file():
            png = args.results_root / mos / "result" / f"rank_{rk}.png"
        if not png.is_file():
            return "missing"
        arr = np.asarray(Image.open(png).convert("RGB"))
        br = find_frame_box(arr, (130, 620), (95, 570))
        bf = find_frame_box(arr, (790, 1280), (95, 570))
        Image.fromarray(arr[br[1]:br[3], br[0]:br[2]]).resize((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS).save(p_raw, quality=85, optimize=True)
        Image.fromarray(arr[bf[1]:bf[3], bf[0]:bf[2]]).resize((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS).save(p_fit, quality=85, optimize=True)
        return "created"

    with ThreadPoolExecutor(max_workers=8) as ex:
        statuses = list(ex.map(ensure_thumb, rows))
    print(f"Thumbnails: created={statuses.count('created')}, cached={statuses.count('cached')}, missing={statuses.count('missing')}")

    compact = [
        {
            "id": f"{r.get('mosaic', '')}_r{r['rank']}",
            "grp": r.get("survey_group", "all"),
            "mos": r.get("mosaic", ""),
            "rank": str(r["rank"]),
            "Q": float(r["Q_pct"]),
            "g": r["grade_ecdf"],
            "cv": r.get("cv_status", ""),
            "mode": r.get("support_mode", ""),
            "fs": round(float(r["f_smooth"]), 2),
            "fc": round(float(r["f_cont"]), 2),
            "fw": round(float(r["f_wall"]), 2),
            "fr": round(float(r["f_round"]), 2),
            "fn": round(float(r["f_snr"]), 2),
            "fv": round(float(r["f_cavity"]), 2),
            "l": round(float(r.get("fitted_gal_lon_deg", 0.0)), 4),
            "b": round(float(r.get("fitted_gal_lat_deg", 0.0)), 4),
        }
        for r in sorted(rows, key=lambda x: -float(x["Q_pct"]))
    ]
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Volcano eCDF Clarity Gallery</title>
<style>
body{{margin:0;background:#0f141c;color:#e6ecf5;font-family:-apple-system,"Segoe UI",sans-serif}}
header{{position:sticky;top:0;z-index:10;background:#171e29;border-bottom:1px solid #2a3444;padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
select,button{{background:#1f2937;color:#e6ecf5;border:1px solid #334155;border-radius:6px;padding:5px 9px;font-size:12px;cursor:pointer}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(198px,1fr));gap:10px;padding:14px}}
.card{{background:#171e29;border:1.5px solid #2a3444;border-radius:9px;padding:7px;font-size:11px;line-height:1.38}}
.card.clear{{border-color:#166534}}.card.fair{{border-color:#92400e}}.card.tentative{{border-color:#7f1d1d}}
.card img{{width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:5px;background:#000;margin-bottom:5px}}
.muted{{color:#94a3b8}}
</style></head><body>
<header>
  <b>Volcano · eCDF Tertiles</b>
  <select id="tier"><option value="all">All tiers</option><option value="clear">clear (Q_pct ≥ {t_hi:.1f})</option><option value="fair">fair ({t_lo:.1f}–{t_hi:.1f})</option><option value="tentative">tentative (&lt; {t_lo:.1f})</option></select>
  <select id="grp"><option value="all">All surveys</option></select>
  <select id="mode"><option value="all">All modes</option><option value="full">full</option><option value="arc">arc</option><option value="bilateral">bilateral</option></select>
  <select id="cv"><option value="all">All CV</option><option value="preferred">preferred</option><option value="contested">contested</option></select>
  <button id="fitBtn">Toggle contour (Space)</button>
  <span id="stat" class="muted" style="margin-left:auto"></span>
</header>
<div class="grid" id="grid"></div>
<script>
const DATA = {json.dumps(compact)};
let useFit = false;
const grps = [...new Set(DATA.map(d => d.grp))].sort();
const grpSel = document.getElementById("grp");
grps.forEach(g => {{ const o = document.createElement("option"); o.value = g; o.textContent = g; grpSel.appendChild(o); }});
function render() {{
  const t = document.getElementById("tier").value, g = grpSel.value, m = document.getElementById("mode").value, cv = document.getElementById("cv").value;
  const arr = DATA.filter(d => (t==="all"||d.g===t) && (g==="all"||d.grp===g) && (m==="all"||d.mode===m) && (cv==="all"||d.cv===cv));
  document.getElementById("stat").textContent = `${{arr.length}} / ${{DATA.length}}`;
  document.getElementById("grid").innerHTML = arr.slice(0, 600).map(d => `
    <div class="card ${{d.g}}">
      <img loading="lazy" src="thumbs/${{useFit?'fit':'raw'}}/${{d.id}}.jpg" />
      <div><b>Q_pct=${{d.Q.toFixed(1)}}</b> · ${{d.g}}</div>
      <div class="muted">${{d.grp}} · ${{d.mos.slice(0,16)}} · r${{d.rank}}</div>
      <div class="muted">${{d.mode}} · ${{d.cv}} · l=${{d.l.toFixed(2)}} b=${{d.b.toFixed(2)}}</div>
      <div class="muted">sm:${{d.fs}} cn:${{d.fc}} wl:${{d.fw}} rd:${{d.fr}} sn:${{d.fn}} cv:${{d.fv}}</div>
    </div>`).join("");
}}
["tier","grp","mode","cv"].forEach(id => document.getElementById(id).onchange = render);
document.getElementById("fitBtn").onclick = () => {{ useFit = !useFit; render(); }};
window.addEventListener("keydown", e => {{ if (e.code === "Space") {{ e.preventDefault(); useFit = !useFit; render(); }} }});
render();
</script></body></html>"""
    out_html = args.out / "gallery_ecdf.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"Saved {out_html}")


if __name__ == "__main__":
    main()
