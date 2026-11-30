"""Browse the project's own datasets from the website.

Reads <data>/splits/manifest.csv (written by scripts/m4_prepare_datasets.py, notebook step 11d) and serves
only the image files that manifest lists, so the page can never read anything else on the disk.
Each photo carries its dataset label (DR grade) and which role it had for the grading models, so a result
on a training photo is not mistaken for a result on unseen data.
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path

GRADED = {"APTOS2019", "IDRiD"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".ppm", ".gif"}


def role(row: dict) -> str:
    """What the triage models (M6 / M15, trained on APTOS) did with this photo."""
    ds, split = row.get("dataset"), row.get("split")
    if ds == "APTOS2019":
        return {"train": "training photo: the model learned from it (results look better than reality)",
                "val": "validation photo: used to calibrate the thresholds",
                "test": "held-out test photo: never used for training or calibration"}.get(split, split or "")
    if ds == "IDRiD":
        return (f"external photo, IDRiD official {split} set (other hospital and camera): "
                "never used to train the grading models")
    return "no DR grade in this dataset (vessel datasets)"


class DatasetBrowser:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir).expanduser().resolve()
        self._rows: list[dict] | None = None
        self._lock = threading.Lock()

    @property
    def manifest(self) -> Path:
        return self.data_dir / "splits" / "manifest.csv"

    def rows(self) -> list[dict]:
        with self._lock:
            if self._rows is None:
                out = []
                if self.manifest.exists():
                    with open(self.manifest, newline="") as f:
                        for r in csv.DictReader(f):
                            rel = r.get("rel_path") or ""
                            if Path(rel).suffix.lower() not in IMAGE_SUFFIXES:
                                continue
                            ds = r.get("dataset", "")
                            # IDRiD is external for the grading models: its own official train/test split is
                            # the one that matters (the M4 split column is only used by the vessel models)
                            split = (r.get("official_split") or r.get("split", "")) if ds == "IDRiD" else r.get("split", "")
                            out.append({"dataset": ds, "part": r.get("part", ""),
                                        "image_id": r.get("image_id", ""), "split": split,
                                        "official_split": r.get("official_split", ""),
                                        "dr_grade": int(r["dr_grade"]) if (r.get("dr_grade") or "").isdigit() else None,
                                        "rel_path": rel})
                for i, r in enumerate(out):
                    r["id"] = i
                self._rows = out
            return self._rows

    def status(self) -> dict:
        rows = self.rows()
        if not rows:
            return {"available": False, "data_dir": str(self.data_dir),
                    "detail": f"no manifest at {self.manifest}. Put the datasets in that folder and run "
                              "`python scripts/m4_prepare_datasets.py --data-dir <folder>` (notebook step 11d), "
                              "or start with --data-dir pointing at a folder that has splits/manifest.csv."}
        counts: dict = {}
        for r in rows:
            d = counts.setdefault(r["dataset"], {})
            d[r["split"]] = d.get(r["split"], 0) + 1
        return {"available": True, "data_dir": str(self.data_dir), "photos": len(rows), "counts": counts}

    def list(self, dataset: str = "", split: str = "", grade: int | None = None, offset: int = 0,
             limit: int = 50) -> dict:
        rows = [r for r in self.rows()
                if (not dataset or r["dataset"] == dataset) and (not split or r["split"] == split)
                and (grade is None or r["dr_grade"] == grade)]
        page = rows[max(0, offset): max(0, offset) + max(1, min(limit, 200))]
        return {"total": len(rows), "offset": offset,
                "items": [{k: r[k] for k in ("id", "dataset", "part", "image_id", "split", "dr_grade")}
                          | {"role": role(r), "exists": (self.data_dir / r["rel_path"]).exists()} for r in page]}

    def path(self, idx: int) -> Path | None:
        rows = self.rows()
        if not 0 <= idx < len(rows):
            return None
        p = (self.data_dir / rows[idx]["rel_path"]).resolve()
        if self.data_dir not in p.parents or not p.is_file():  # only files under the data folder
            return None
        return p

    def item(self, idx: int) -> dict | None:
        rows = self.rows()
        if not 0 <= idx < len(rows):
            return None
        r = rows[idx]
        return {k: r[k] for k in ("id", "dataset", "part", "image_id", "split", "dr_grade")} | {"role": role(r)}
