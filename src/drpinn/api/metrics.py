"""Real evaluation numbers for the website, read from the reports/ folder.

Nothing here is typed in by hand: every number comes from a results file written by the
notebooks (M5 segmentation, M6 / M15 triage). A file that is missing is reported as missing.
"""

from __future__ import annotations

import json
from pathlib import Path

SET_LABELS = {
    "val": "APTOS validation (used to calibrate)",
    "test_internal": "APTOS internal test",
    "external_idrid_test": "IDRiD official test (external)",
    "external_idrid_train": "IDRiD train photos (external)",
}
TRIAGE_MODELS = {
    "m15": ("M15 · EfficientNet-B3", "m6_m15"),
    "full": ("M6 · MobileNetV3-Large", "m6_full"),
}
FIGURES = {
    "m6_full": ["m6_confusion.png", "m6_roc_reliability.png", "m6_gradcam.png", "m6_training.png"],
    "m6_m15": ["m6_confusion.png", "m6_roc_reliability.png", "m6_gradcam.png", "m6_training.png"],
}


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _val(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    if isinstance(d, dict) and "value" in d:
        return {"value": d.get("value"), "ci": d.get("ci")}
    return d


def _set_metrics(s: dict) -> dict:
    ref = s.get("referable", {})
    return {
        "photos": s.get("images"),
        "accuracy": _val(s, "accuracy"),
        "macro_f1": _val(s, "macro_f1"),
        "qwk": _val(s, "qwk"),
        "referable_auc": _val(ref, "auc"),
        "sensitivity": _val(ref, "sensitivity"),
        "specificity": _val(ref, "specificity"),
        "per_class_recall": [c.get("sensitivity", c.get("recall")) for c in s.get("per_class", [])
                             if isinstance(c, dict)] or None,
        "confusion_matrix": s.get("confusion_matrix"),
    }


def triage_metrics(project: Path) -> dict:
    out = {}
    for key, (label, folder) in TRIAGE_MODELS.items():
        r = _read(Path(project) / "reports" / folder / "m6_results.json")
        if not r or r.get("status") != "complete":
            out[key] = {"label": label, "available": False, "detail": f"reports/{folder}/m6_results.json not found"}
            continue
        cfg = r.get("config", {})
        figs = [f"/reports/{folder}/{f}" for f in FIGURES.get(folder, [])
                if (Path(project) / "reports" / folder / f).exists()]
        out[key] = {
            "label": label, "available": True, "arch": cfg.get("arch"), "image_size": cfg.get("image_size"),
            "preprocess": cfg.get("preprocess", "none"), "tta": cfg.get("tta", False),
            "best_epoch": _val(r, "training", "best_epoch"),
            "operating_point": r.get("operating_point"),
            "sets": {k: {"label": SET_LABELS.get(k, k), **_set_metrics(v)} for k, v in r.get("sets", {}).items()},
            "figures": figs,
        }
    return out


def vessel_metrics(project: Path) -> dict:
    r = _read(Path(project) / "reports" / "m5_full" / "m5_results.json")
    if not r:
        return {"available": False, "detail": "reports/m5_full/m5_results.json not found"}
    summ = (r.get("test") or {}).get("summary", {})
    pick = {}
    for k in ("accuracy", "dice", "sensitivity", "specificity", "auc", "radius_median_abs_error"):
        if isinstance(summ.get(k), dict):
            pick[k] = {"mean": summ[k].get("mean"), "sd": summ[k].get("sd"), "n": summ[k].get("n")}
    return {"available": True, "label": "M5 · U-Net (DRIVE / RITE)", "use_av": r.get("use_av"), "test": pick}


def all_metrics(project: Path, active_triage: str | None = None) -> dict:
    return {"active_triage": active_triage, "triage": triage_metrics(project), "vessels": vessel_metrics(project)}
