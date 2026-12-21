import pytest

from volcano.config import load_config
from volcano.storage import read_csv, write_csv
from volcano.visual import split_result


def test_only_v8_admitted_rows_can_be_grouped(tmp_path):
    path = tmp_path / "catalog.csv"
    write_csv(path, [dict(rank=1, tier="result", visual_class="clear",
                          selection_version="v8", detection_passed=False)])
    with pytest.raises(ValueError, match="Invalid V8"):
        split_result(tmp_path)


def test_catalog_refresh_does_not_move_results(tmp_path):
    write_csv(tmp_path / "catalog.csv", [dict(rank=1, tier="result", visual_class="clear",
                                             selection_version="v8", detection_passed=True)])
    for suffix in ("", "_directions"):
        (tmp_path / f"rank_1{suffix}.png").write_bytes(b"fixture")
    for _ in range(2):
        assert split_result(tmp_path) == {"clear": 1, "tentative": 0}
        assert (tmp_path / "rank_1.png").read_bytes() == b"fixture"
        assert (tmp_path / "clear/rank_1.png").read_bytes() == b"fixture"
        assert read_csv(tmp_path / "tentative/catalog.csv") == []


def test_old_config_not_silently_accepted(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text('{"visual":{"faint_contrast_sigma":2.5}}')
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(path)

