"""Website dataset browser: reads data/splits/manifest.csv and serves only the files it lists."""

import csv

from drpinn.api.datasets_browser import DatasetBrowser

COLS = ["dataset", "part", "image_id", "rel_path", "official_split", "split", "fold", "dr_grade"]


def _data(tmp_path):
    rows = [
        ["APTOS2019", "grading", "a1", "APTOS2019/train_images/a1.png", "train", "train", "", "0"],
        ["APTOS2019", "grading", "a2", "APTOS2019/train_images/a2.png", "train", "test", "", "3"],
        ["IDRiD", "grading", "IDRiD_001-test", "IDRiD/test/IDRiD_001.jpg", "test", "train", "", "4"],
        ["DRIVE", "vessels", "21", "DRIVE/images/21_training.tif", "train", "cv", "0", ""],
        ["IDRiD", "grading", "gone", "IDRiD/test/missing.jpg", "test", "test", "", "1"],
    ]
    for r in rows[:4]:
        p = tmp_path / r[3]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    (tmp_path / "splits").mkdir()
    with open(tmp_path / "splits" / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    (tmp_path.parent / "secret.txt").write_text("not a dataset file")
    return DatasetBrowser(tmp_path)


def test_lists_filters_and_roles(tmp_path):
    b = _data(tmp_path)
    st = b.status()
    assert st["available"] and st["photos"] == 5
    # IDRiD uses its official split, because it is external for the grading models
    assert st["counts"]["IDRiD"] == {"test": 2}
    test = b.list(dataset="APTOS2019", split="test")["items"]
    assert [i["image_id"] for i in test] == ["a2"] and "held-out" in test[0]["role"]
    assert b.list(grade=4)["items"][0]["image_id"] == "IDRiD_001-test"
    assert b.list(grade=4)["items"][0]["role"].startswith("external photo")
    missing = b.list(dataset="IDRiD")["items"][1]
    assert missing["image_id"] == "gone" and missing["exists"] is False


def test_serves_only_listed_files(tmp_path):
    b = _data(tmp_path)
    assert b.path(0) == (tmp_path / "APTOS2019/train_images/a1.png").resolve()
    assert b.path(4) is None and b.path(99) is None and b.path(-1) is None


def test_path_outside_the_data_folder_is_refused(tmp_path):
    b = _data(tmp_path)
    b.rows()[0]["rel_path"] = "../secret.txt"
    assert b.path(0) is None


def test_no_manifest_says_what_to_do(tmp_path):
    st = DatasetBrowser(tmp_path / "nothing").status()
    assert not st["available"] and "m4_prepare_datasets.py" in st["detail"]
