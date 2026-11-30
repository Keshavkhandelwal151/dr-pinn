"""Milestone 15: does the stronger CNN beat the M6 CNN? Paired comparison on the same photos.

Reads the predictions of two M6-pipeline runs (e.g. reports/m6_full and
reports/m6_m15) and compares them photo by photo: only photos present in both,
with the same set and grade, are used. Every difference (new minus baseline) has
a paired bootstrap 95 % interval (2,000 resamples over photos).

Pre-specified (docs/m15_cnn.md): primary = QWK on the APTOS internal test and
referable AUC on the IDRiD official test, as in M6. Secondary = accuracy,
macro-F1, per-grade recall, and referral sensitivity / specificity, each model
at its own validation-chosen threshold. Validation is shown but not used to
judge: every setting of both models was chosen on it.

For m15_multi the IDRiD test is in-domain (IDRiD photos were in training), so
its IDRiD numbers are not an external result; the report says so.

Usage:
  python scripts/m15_compare.py --baseline reports/m6_full --new reports/m6_m15
  python scripts/m15_compare.py --synthetic /tmp/fake_m15                  # software check only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drpinn import DISCLAIMER, __version__  # noqa: E402
from drpinn.evaluation import plot_confusion_heatmap  # noqa: E402
from drpinn.segmentation.metrics import roc_auc  # noqa: E402
from drpinn.triage.decision import OBJECTIVES, grade_scores, paired_difference  # noqa: E402
from drpinn.triage.metrics import bootstrap_ci, confusion_matrix  # noqa: E402

GRADES = ["0 none", "1 mild", "2 moderate", "3 severe", "4 PDR"]
SETS = ("val", "test_internal", "external_idrid_test", "external_idrid_train")
METRIC = {"accuracy": "accuracy", "macro_f1": "macro-F1", "qwk": "QWK", "referable_auc": "referable AUC",
          "sensitivity": "referral sensitivity", "specificity": "referral specificity"}


def read_run(folder: Path) -> tuple[dict[tuple, dict], dict]:
    """Predictions keyed by (set, dataset, image_id), and the run's results summary (if present)."""
    folder = Path(folder)
    path = folder / "m6_predictions.csv" if folder.is_dir() else folder
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"set", "dataset", "image_id", "true_grade", "priority", *(f"p{g}" for g in range(5))}
    if not rows or need - set(rows[0]):
        raise ValueError(f"{path} is not an M6 predictions file")
    out = {}
    for r in rows:
        if r.get("true_grade", "") == "":
            continue
        p = np.array([float(r[f"p{g}"]) for g in range(5)])
        out[(r["set"], r["dataset"], r["image_id"])] = {
            "y": int(float(r["true_grade"])), "p": p / p.sum(), "refer": r["priority"] == "higher priority"}
    res_path = (folder if folder.is_dir() else path.parent) / "m6_results.json"
    info = {}
    if res_path.exists():
        r = json.loads(res_path.read_text())
        info = {"preset": r.get("preset"), "config": r.get("config"), "idrid_external": r.get("idrid_external", True),
                "drpinn_version": r.get("drpinn_version"), "headline": r.get("headline")}
    return out, info


def _sens_spec(refer: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    pos = y >= 2
    sens = float(refer[pos].mean()) if pos.any() else float("nan")
    spec = float((~refer[~pos]).mean()) if (~pos).any() else float("nan")
    return sens, spec


def scores(p: np.ndarray, refer: np.ndarray, y: np.ndarray) -> dict:
    s = grade_scores(y, p.argmax(1))
    s["referable_auc"] = roc_auc(p[:, 2:].sum(1), y >= 2)
    s["sensitivity"], s["specificity"] = _sens_spec(refer, y)
    return s


def _diff(fn, n: int, n_boot: int, seed: int) -> dict:
    v, lo, hi = bootstrap_ci(fn, n, n_boot, seed)
    return {"value": v, "ci": [lo, hi]}


def compare(base: dict, new: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    out = {}
    for s in SETS:
        keys = sorted(k for k in base if k[0] == s and k in new)
        if not keys:
            continue
        bad = [k for k in keys if base[k]["y"] != new[k]["y"]]
        if bad:
            raise ValueError(f"{len(bad)} photos have different grades in the two runs (e.g. {bad[0]}): "
                             "not the same data")
        y = np.array([base[k]["y"] for k in keys])
        pb, pn = np.stack([base[k]["p"] for k in keys]), np.stack([new[k]["p"] for k in keys])
        rb, rn = np.array([base[k]["refer"] for k in keys]), np.array([new[k]["refer"] for k in keys])
        gb, gn = pb.argmax(1), pn.argmax(1)
        d = {m: paired_difference(y, gb, gn, m, n_boot, seed) for m in OBJECTIVES}
        d["referable_auc"] = _diff(
            lambda i: roc_auc(pn[i, 2:].sum(1), y[i] >= 2) - roc_auc(pb[i, 2:].sum(1), y[i] >= 2), y.size, n_boot, seed)
        d["sensitivity"] = _diff(
            lambda i: _sens_spec(rn[i], y[i])[0] - _sens_spec(rb[i], y[i])[0], y.size, n_boot, seed)
        d["specificity"] = _diff(
            lambda i: _sens_spec(rn[i], y[i])[1] - _sens_spec(rb[i], y[i])[1], y.size, n_boot, seed)
        out[s] = {"photos": int(y.size), "only_in_baseline": sum(1 for k in base if k[0] == s and k not in new),
                  "only_in_new": sum(1 for k in new if k[0] == s and k not in base),
                  "grade_counts": np.bincount(y, minlength=5).tolist(),
                  "baseline": scores(pb, rb, y), "new": scores(pn, rn, y), "difference": d,
                  "confusion": {"baseline": confusion_matrix(y, gb).tolist(), "new": confusion_matrix(y, gn).tolist()}}
    return out


def run(baseline: Path, new: Path, out_dir: Path, n_boot: int = 2000, seed: int = 0, synthetic: bool = False,
        names: tuple[str, str] = ("M6", "M15"), figures: bool = True) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (b, bi), (n, ni) = read_run(baseline), read_run(new)
    res = {"synthetic": synthetic, "drpinn_version": __version__, "disclaimer": DISCLAIMER, "names": list(names),
           "baseline": {"path": str(baseline), **bi}, "new": {"path": str(new), **ni},
           "sets": compare(b, n, n_boot, seed)}
    if not res["sets"]:
        raise ValueError("the two runs share no photos")
    res["figures"] = []
    if figures:
        for s in ("test_internal", "external_idrid_test"):
            if s in res["sets"]:
                for tag, nm in (("baseline", names[0]), ("new", names[1])):
                    res["figures"].append(str(plot_confusion_heatmap(
                        res["sets"][s]["confusion"][tag], GRADES, out_dir / f"heatmap_{s}_{tag}.png",
                        f"DR grade, {s}, {nm}")))
    res["seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "m15_comparison.json").write_text(json.dumps(res, indent=2, default=float))
    (out_dir / "m15_comparison.md").write_text(markdown(res))
    return res


def _f(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def _d(d: dict) -> str:
    v, (lo, hi) = d["value"], d["ci"]
    if not np.isfinite(v):
        return "-"
    mark = " ▲" if np.isfinite(lo) and lo > 0 else (" ▼" if np.isfinite(hi) and hi < 0 else "")
    return f"{v:+.3f} [{_f(lo)}, {_f(hi)}]{mark}"


def markdown(res: dict) -> str:
    b, n = res["names"]
    md = [f"# M15 · {n} vs {b}, paired on the same photos", "", f"> {res['disclaimer']}", ""]
    if res["synthetic"]:
        md += ["**SYNTHETIC inputs: software check only, these are not results.**", ""]
    for tag, nm in (("baseline", b), ("new", n)):
        r = res[tag]
        cfg = r.get("config") or {}
        md.append(f"- **{nm}**: `{r['path']}`" + (f" — {cfg.get('arch')}, {cfg.get('image_size')} px, "
                                                   f"preprocess {cfg.get('preprocess', 'none')}, "
                                                   f"TTA {cfg.get('tta', False)}, ordinal weight "
                                                   f"{cfg.get('ordinal_weight', 0.0)}, trained on "
                                                   f"{cfg.get('train_sources', 'aptos')}" if cfg else ""))
    in_domain = not res["new"].get("idrid_external", True) or not res["baseline"].get("idrid_external", True)
    md += ["", "Change = new − baseline on the same photos, paired bootstrap 95 % interval. ▲ / ▼: interval entirely "
               "above / below 0. Primary (pre-specified, as in M6): QWK on the APTOS internal test and referable AUC "
               "on the IDRiD official test. Referral sensitivity / specificity: each model at its own validation "
               "threshold."]
    if in_domain:
        md += ["", "⚠️ IDRiD training photos were used to train one of these models: its IDRiD results are "
                   "**in-domain, not external**. Do not report them as external validation."]
    for s, e in res["sets"].items():
        note = "  (validation: every setting was chosen here — not for judging)" if s == "val" else ""
        md += ["", f"## {s} — {e['photos']} photos{note}", "",
               f"| metric | {b} | {n} | change (95 % interval) |", "|---|---|---|---|"]
        for m, label in METRIC.items():
            primary = (s == "test_internal" and m == "qwk") or (s == "external_idrid_test" and m == "referable_auc")
            md.append(f"| {'**' + label + ' (primary)**' if primary else label} | {_f(e['baseline'][m])} | "
                      f"{_f(e['new'][m])} | {_d(e['difference'][m])} |")
        if s != "val":
            md += ["", "Recall per grade (" + b + " → " + n + "):", "", "| " + " | ".join(GRADES) + " |",
                   "|" + "---|" * 5, "| " + " | ".join(
                       f"{_f(x['recall'])} → {_f(z['recall'])} (n={x['n']})"
                       for x, z in zip(e["baseline"]["per_grade"], e["new"]["per_grade"], strict=True)) + " |"]
        if e["only_in_baseline"] or e["only_in_new"]:
            md += ["", f"Not compared: {e['only_in_baseline']} photos only in {b}, {e['only_in_new']} only in {n}."]
    md += ["", "## How to read this",
           "- Judge on the test sets only, and on the primary metrics first. A change whose interval includes 0 is "
           "no evidence of a difference.",
           f"- {n} changes several things at once (backbone, normalisation, flip averaging, ordinal penalty): an "
           "improvement cannot be credited to any single one without an ablation.",
           "- The M6 numbers stay as reported. The test photos were looked at once before (M6, M13, M14); M15's "
           "settings were fixed before its training (docs/m15_cnn.md), so this is one more pre-specified look.",
           "", "## Figures", ""] + [f"- `{Path(x).name}`" for x in res["figures"]]
    return "\n".join(md) + "\n"


def make_synthetic(root: Path, seed: int = 0) -> tuple[Path, Path]:
    """Two FAKE prediction folders on the same photos; the 'new' model is somewhat better (software check)."""
    rng = np.random.default_rng(seed)
    sizes = {"val": 539, "test_internal": 541, "external_idrid_test": 102, "external_idrid_train": 406}
    rows = {"base": [], "new": []}
    for s, k in sizes.items():
        y = rng.choice(5, k, p=[0.49, 0.10, 0.27, 0.05, 0.09])
        for tag, strength in (("base", 1.8), ("new", 2.6)):
            z = np.eye(5)[y] * strength + rng.normal(0, 1.0, (k, 5))
            p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
            for i in range(k):
                pr = float(p[i, 2:].sum())
                rows[tag].append({"set": s, "dataset": "FAKE", "image_id": f"{s}_{i}", "true_grade": int(y[i]),
                                  "pred_grade": int(p[i].argmax()),
                                  **{f"p{g}": round(float(p[i, g]), 4) for g in range(5)},
                                  "p_referable": round(pr, 4),
                                  "priority": "higher priority" if pr >= 0.3 else "lower priority"})
    out = []
    for tag in ("base", "new"):
        d = root / tag
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "m6_predictions.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[tag][0]))
            w.writeheader()
            w.writerows(rows[tag])
        out.append(d)
    return out[0], out[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", default=str(ROOT / "reports" / "m6_full"), help="M6 run folder (or predictions CSV)")
    ap.add_argument("--new", default=str(ROOT / "reports" / "m6_m15"), help="M15 run folder (or predictions CSV)")
    ap.add_argument("--out", default=None, help="default: reports/m15_compare_<new folder name>")
    ap.add_argument("--names", default="M6,M15")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", default=None, help="FAKE predictions here (software check only)")
    a = ap.parse_args()
    base, new = Path(a.baseline), Path(a.new)
    if a.synthetic:
        base, new = make_synthetic(Path(a.synthetic), a.seed)
        print("SYNTHETIC predictions - software check only, not results", flush=True)
    else:
        for p, step in ((base, "step 15"), (new, "step 22")):
            if not (p / "m6_predictions.csv" if p.is_dir() else p).exists():
                ap.error(f"no predictions in {p}: run {step} first")
    out = Path(a.out or ROOT / "reports" / f"m15_compare_{(new if new.is_dir() else new.parent).name}")
    run(base, new, out, a.bootstrap, a.seed, bool(a.synthetic), tuple(a.names.split(",")))
    print((out / "m15_comparison.md").read_text())


if __name__ == "__main__":
    main()
