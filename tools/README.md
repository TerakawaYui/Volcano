# Auxiliary Analysis Tools

This directory holds optional post-processing, cross-matching, visual inspection, and figure-generation utilities kept strictly separate from the core `src/volcano/` detection package.

| Subfolder | Contents | Notes |
| :--- | :--- | :--- |
| `crossmatch/` | Multi-wavelength reference catalog matching & summary table builders (`build.py`, `report.py`) | Requires external Galactic reference catalogs (MIPSGAL, WISE, HASH, SNR, WR/LBV); pass local paths via environment variables or script parameters. |
| `visual_scoring/` | Windows PowerShell scripts (`Score-VisualResults.ps1`, `Export-VisualScoresPdf.ps1`) for optional local Ollama VLM visual inspection & PDF atlas export | Requires a local Ollama server and a vision-language model (e.g., `qwen3-vl:4b`). |
| `figures/` | Standalone publication schematic script (`plot_window_bg_schematic.py`) | Generates the sliding-window background & $Z$-map schematic figure into `outputs/figures/`. |
