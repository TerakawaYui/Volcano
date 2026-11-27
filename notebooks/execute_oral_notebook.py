"""Execute `Volcano_V6_Oral_Figures.ipynb` using a project-local Jupyter kernelspec."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".notebook_deps"))

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
import nbformat


def main():
    out = ROOT / "outputs" / "oral_report"
    kernels = out / "jupyter" / "kernels"
    kernel = kernels / "volcano_oral"
    kernel.mkdir(parents=True, exist_ok=True)

    env = dict(
        PYTHONPATH=os.pathsep.join([str(ROOT / ".notebook_deps"), str(ROOT)]),
        MPLBACKEND="module://matplotlib_inline.backend_inline",
        IPYTHONDIR=str(out / "jupyter" / "ipython"),
        JUPYTER_RUNTIME_DIR=str(out / "jupyter" / "runtime"),
    )
    (kernel / "kernel.json").write_text(
        json.dumps(
            dict(
                argv=[
                    sys.executable,
                    "-m",
                    "ipykernel_launcher",
                    "-f",
                    "{connection_file}",
                ],
                display_name="Volcano V6 Figures",
                language="python",
                env=env,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    nbpath = ROOT / "notebooks" / "Volcano_V6_Oral_Figures.ipynb"
    nb = nbformat.read(nbpath, as_version=4)
    nbformat.validate(nb)

    manager = KernelManager(
        kernel_name="volcano_oral",
        kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]),
    )
    client = NotebookClient(
        nb,
        km=manager,
        timeout=900,
        resources={"metadata": {"path": str(ROOT)}},
        on_cell_start=lambda cell, idx: print(
            f"Cell {idx}: {cell.source.splitlines()[0][:95]}", flush=True
        ),
    )

    try:
        client.execute()
    finally:
        nbformat.write(nb, ROOT / "notebooks" / "Volcano_V6_Oral_Figures.executed.ipynb")

    print("Notebook executed successfully.", flush=True)


if __name__ == "__main__":
    main()
