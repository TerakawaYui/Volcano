"""Small, network-free FITS -> resume -> export integration test."""
import json

from astropy.io import fits
import numpy as np
import pytest

from volcano.config import load_config
from volcano.pipeline import run_image
from volcano.storage import read_csv


def test_image_checkpoint_and_resume(tmp_path):
    path = tmp_path / "example.fits"
    image = fits.PrimaryHDU(np.random.default_rng(25).normal(size=(96, 96)).astype("f4"))
    image.header.update(CTYPE1="GLON-TAN", CTYPE2="GLAT-TAN", CDELT1=-1.1/3600,
                        CDELT2=1.1/3600, CRPIX1=48., CRPIX2=48., CRVAL1=1., CRVAL2=0.,
                        BMAJ=4./3600, BMIN=4./3600)
    image.writeto(path)
    out = tmp_path / "survey"
    cfg = load_config()
    cfg["detection"].update(max_refine=2, max_coarse=4)
    report = run_image(path, out, cfg, workers=1, render=False)
    assert report["status"] == "complete"
    assert not report["result"] and not read_csv(out / "result/clear/catalog.csv")
    assert json.loads((out / "manifest.json").read_text())["method"] == "volcano_v8"
    assert run_image(path, out, cfg, workers=1, render=False) == report
    cfg["scoring"]["cv_min_gain"] = .05
    with pytest.raises(ValueError, match="changed"):
        run_image(path, out, cfg, workers=1, render=False)

