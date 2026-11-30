"""Milestone 13: particle swarm optimisation (PSO) of the DR grade decision, fitted on validation only.

The M6 model calls the grade with the highest calibrated probability. M13 learns
one offset per grade, grade = argmax_g (log p_g + b_g), with PSO choosing the
offsets that give the best macro-F1 (or accuracy, or QWK) on the APTOS
VALIDATION photos. Works from the saved M6 predictions file: CPU only, no
PyTorch, about a minute.

Protocol (docs/m13_pso.md):
  1. fit the offsets on the validation photos (set "val") only;
  2. 5-fold cross-validation inside validation: does the gain hold on photos
     the offsets were not fitted on? This decides whether to use them, before
     any test result is looked at;
  3. apply the fitted offsets unchanged to every test set and report before /
     after with paired bootstrap 95 % intervals.
Post-hoc and secondary: the pre-registered M6 numbers stay the primary results.
Referral decisions (P(grade >= 2) against the M6 threshold) are not changed.

Output (reports/m13_pso/):
  pso_results.json, pso_results.md          every number, and a plain-language report
  m6_predictions_pso.csv                    the M6 predictions plus the PSO grade
  pso_convergence.png                       best validation score per PSO iteration
  heatmap_<set>_before.png / _after.png     5 x 5 DR-grade confusion before and after

Usage:
  python scripts/m13_pso_tune.py --predictions reports/m6_full/m6_predictions.csv
  python scripts/m13_pso_tune.py --synthetic /tmp/fake_m13        # software check only, no real data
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
from drpinn.optim import PSOConfig  # noqa: E402
from drpinn.triage.decision import (OBJECTIVES, OffsetConfig, apply_offsets, cross_validate, fit_offsets,  # noqa: E402
                                    grade_scores, paired_difference)
from drpinn.triage.metrics import confusion_matrix  # noqa: E402

GRADES = ["0 none", "1 mild", "2 moderate", "3 severe", "4 PDR"]
SET_NAMES = {"val": "APTOS validation (offsets fitted here)", "test_internal": "APTOS internal test",
             "external_idrid_test": "IDRiD official test (external)",
             "external_idrid_train": "IDRiD train images (external, secondary)"}
METRIC_NAMES = {"accuracy": "accuracy", "macro_f1": "macro-F1", "qwk": "QWK"}


def read_predictions(path: Path) -> tuple[list[dict], dict[str, dict]]:
    """All rows, and per set the rows with a true grade: probabilities (n, 5) and true grades."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    missing = {"set", "true_grade", *(f"p{g}" for g in range(5))} - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"{path} is not an M6 predictions file (missing columns {sorted(missing)})")
    sets: dict[str, dict] = {}
    for i, r in enumerate(rows):
        if r.get("true_grade", "") in ("", None):
            continue
        s = sets.setdefault(r["set"], {"index": [], "probs": [], "y": []})
        s["index"].append(i)
        s["probs"].append([float(r[f"p{g}"]) for g in range(5)])
        s["y"].append(int(float(r["true_grade"])))
    for s in sets.values():
        p = np.array(s["probs"], float)
        s["probs"] = p / p.sum(1, keepdims=True)  # the file rounds to 4 decimals
        s["y"] = np.array(s["y"], int)
    return rows, sets


def run(predictions: Path, out_dir: Path, config: OffsetConfig = OffsetConfig(), folds: int = 5,
        n_boot: int = 2000, seed: int = 0, synthetic: bool = False) -> dict:
    t0 = time.perf_counter()
    rows, sets = read_predictions(Path(predictions))
    if "val" not in sets:
        raise ValueError(f"no validation photos (set 'val') in {predictions}: re-run step 15 (M6), "
                         "whose predictions file lists them")
    out_dir.mkdir(parents=True, exist_ok=True)
    val = sets["val"]
    fit = fit_offsets(val["probs"], val["y"], config)
    cv = cross_validate(val["probs"], val["y"], config, folds, seed, n_boot)
    verdict = decide(cv, config)

    res = {"synthetic": synthetic, "drpinn_version": __version__, "source": str(predictions),
           "disclaimer": DISCLAIMER, "analysis": "post-hoc, secondary (the pre-registered M6 results stay primary)",
           "config": config.to_dict(), "offsets": fit.offsets.tolist(), "fit": fit.to_dict(),
           "cross_validation": cv, "verdict": verdict, "use_offsets": verdict == "use", "sets": {},
           "figures": []}
    pso_grade = {}
    order = [n for n in SET_NAMES if n in sets] + [n for n in sets if n not in SET_NAMES]
    for name in order:
        s = sets[name]
        before, after = s["probs"].argmax(1), apply_offsets(s["probs"], fit.offsets)
        pso_grade.update(zip(s["index"], after.tolist(), strict=True))
        res["sets"][name] = {
            "description": SET_NAMES.get(name, name), "images": int(s["y"].size),
            "grade_counts": np.bincount(s["y"], minlength=5).tolist(),
            "changed_grade": int((before != after).sum()), "before": grade_scores(s["y"], before),
            "after": grade_scores(s["y"], after),
            "difference": {m: paired_difference(s["y"], before, after, m, n_boot, seed) for m in OBJECTIVES},
            "confusion_before": confusion_matrix(s["y"], before).tolist(),
            "confusion_after": confusion_matrix(s["y"], after).tolist()}
        if name != "val":
            for tag, cm in (("before", res["sets"][name]["confusion_before"]),
                            ("after", res["sets"][name]["confusion_after"])):
                res["figures"].append(str(plot_confusion_heatmap(
                    cm, GRADES, out_dir / f"heatmap_{name}_{tag}.png",
                    f"DR grade, {name}, {'original argmax' if tag == 'before' else 'PSO offsets'}")))
    res["figures"].insert(0, str(plot_convergence(fit, config, out_dir / "pso_convergence.png")))

    fields = list(rows[0]) + ["pred_grade_pso"]
    with open(out_dir / "m6_predictions_pso.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({**r, "pred_grade_pso": pso_grade.get(i, "")} for i, r in enumerate(rows))
    res["seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "pso_results.json").write_text(json.dumps(res, indent=2, default=float))
    (out_dir / "pso_results.md").write_text(markdown(res))
    return res


def decide(cv: dict, config: OffsetConfig) -> str:
    """Pre-set rule, on validation only: 'use' needs a held-out gain whose 95 % interval excludes 0
    and (with keep_accuracy) no loss of held-out accuracy; 'inconclusive' = gain, interval includes 0."""
    lo = cv["difference"][config.objective]["ci"][0]
    if cv["gain"] <= 0 or (config.keep_accuracy and cv["accuracy_change"] < -1e-12):
        return "no_gain"
    return "use" if np.isfinite(lo) and lo > 0 else "inconclusive"


def plot_convergence(fit, config: OffsetConfig, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(range(len(fit.pso.history)), fit.pso.history, color="#1f77b4", label="swarm best")
    ax.axhline(fit.before[config.objective], color="grey", ls="--", lw=1, label="original argmax")
    ax.set_xlabel("PSO iteration")
    ax.set_ylabel(f"validation {METRIC_NAMES[config.objective]}")
    ax.set_title(f"PSO, {config.pso.particles} particles: best validation {METRIC_NAMES[config.objective]}",
                 fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _f(v: float) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:.3f}"


def _d(d: dict) -> str:
    v, (lo, hi) = d["value"], d["ci"]
    return "-" if not np.isfinite(v) else f"{v:+.3f} [{_f(lo)}, {_f(hi)}]"


def markdown(res: dict) -> str:
    cfg, cv = res["config"], res["cross_validation"]
    obj = METRIC_NAMES[cfg["objective"]]
    md = ["# M13 · PSO-tuned DR grade decision", "", f"> {res['disclaimer']}", ""]
    if res["synthetic"]:
        md += ["**SYNTHETIC inputs: software check only, these are not results.**", ""]
    md += ["**Post-hoc, secondary analysis.** The pre-registered M6 numbers stay the primary results. "
           "Referral decisions (P(grade ≥ 2) against the M6 threshold) are unchanged.", "",
           "## What PSO chose",
           f"Objective: validation {obj}"
           + (", without lowering validation accuracy." if cfg["keep_accuracy"] and cfg["objective"] != "accuracy"
              else "."),
           f"{cfg['pso']['particles']} particles, {res['fit']['pso']['iterations']} iterations, "
           f"{res['fit']['pso']['evaluations']:,} evaluations, seed {cfg['pso']['seed']}. "
           "Grade = argmax(log p + offset).", "",
           "| grade | " + " | ".join(GRADES) + " |", "|---|" + "---|" * 5,
           "| offset | " + " | ".join(f"{b:+.3f}" for b in res["offsets"]) + " |", "",
           f"## Does it hold on unseen photos? ({cv['folds']}-fold cross-validation inside validation)",
           "Fitted on 4/5 of the validation photos, scored on the other 1/5, five times.", "",
           "| | accuracy | macro-F1 | QWK |", "|---|---|---|---|",
           f"| original argmax | {_f(cv['before']['accuracy'])} | {_f(cv['before']['macro_f1'])} | "
           f"{_f(cv['before']['qwk'])} |",
           f"| PSO offsets (held-out folds) | {_f(cv['after']['accuracy'])} | {_f(cv['after']['macro_f1'])} | "
           f"{_f(cv['after']['qwk'])} |",
           f"| change (95 % interval) | {_d(cv['difference']['accuracy'])} | {_d(cv['difference']['macro_f1'])} | "
           f"{_d(cv['difference']['qwk'])} |", ""]
    gain = f"{obj} {_d(cv['difference'][cfg['objective']])}, accuracy {cv['accuracy_change']:+.3f}"
    md.append("**Verdict (pre-set rule, decided on validation only):** " + {
        "use": f"the gain holds on held-out validation photos ({gain}). Report the PSO grades as a secondary, "
               "post-hoc result next to M6.",
        "inconclusive": f"a small gain on held-out validation photos, but its interval includes 0 ({gain}). Not "
                        "enough evidence that the offsets help: keep the M6 grades as the result and report PSO "
                        "as inconclusive.",
        "no_gain": f"no gain on held-out validation photos ({gain}). The offsets fit noise: keep the M6 grades "
                   "and report PSO as a negative result."}[res["verdict"]])
    md += ["", "## Before and after, every set",
           "Change = PSO minus original on the same photos, with a paired bootstrap 95 % interval. "
           "The validation row is where the offsets were fitted, so it is optimistic.", "",
           "| set | photos | accuracy | change | macro-F1 | change | QWK | change | grades changed |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name, s in res["sets"].items():
        b, a, d = s["before"], s["after"], s["difference"]
        md.append(f"| {name} | {s['images']} | {_f(b['accuracy'])} → {_f(a['accuracy'])} | {_d(d['accuracy'])} | "
                  f"{_f(b['macro_f1'])} → {_f(a['macro_f1'])} | {_d(d['macro_f1'])} | "
                  f"{_f(b['qwk'])} → {_f(a['qwk'])} | {_d(d['qwk'])} | {s['changed_grade']} |")
    md += ["", "### Recall of each grade (share of photos of that grade called correctly)", "",
           "| set | " + " | ".join(GRADES) + " |", "|---|" + "---|" * 5]
    for name, s in res["sets"].items():
        if name == "val":
            continue
        cells = [f"{_f(pb['recall'])} → {_f(pa['recall'])} (n={pb['n']})"
                 for pb, pa in zip(s["before"]["per_grade"], s["after"]["per_grade"], strict=True)]
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    md += ["", "An interval that includes 0 means no evidence of a change on that set. External IDRiD sets test a "
               "different camera and clinic: offsets fitted on APTOS cannot fix a domain shift.", "",
           "## Figures", ""] + [f"- `{Path(f).name}`" for f in res["figures"]]
    return "\n".join(md) + "\n"


def make_synthetic(root: Path, seed: int = 0) -> Path:
    """FAKE M6 predictions with a grade bias that offsets can correct (software check only)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    bias = np.array([0.8, -0.9, 0.4, -0.7, -0.5])  # the model under-calls grades 1, 3 and 4
    rows = []
    for name, n in (("val", 539), ("test_internal", 541), ("external_idrid_test", 22),
                    ("external_idrid_train", 120)):
        y = rng.choice(5, n, p=[0.49, 0.10, 0.27, 0.05, 0.09])
        logits = np.eye(5)[y] * rng.uniform(1.0, 3.5, (n, 1)) + rng.normal(0, 1.0, (n, 5)) + bias
        p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        for i in range(n):
            pr = float(p[i, 2:].sum())
            rows.append({"set": name, "dataset": "fake", "image_id": f"{name}_{i}", "true_grade": int(y[i]),
                         "pred_grade": int(p[i].argmax()), **{f"p{g}": round(float(p[i, g]), 4) for g in range(5)},
                         "p_referable": round(pr, 4), "priority": "higher priority" if pr >= 0.5 else "lower priority"})
    path = root / "m6_predictions.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", default=str(ROOT / "reports" / "m6_full" / "m6_predictions.csv"),
                    help="M6 predictions with the validation rows (set 'val')")
    ap.add_argument("--out", default=str(ROOT / "reports" / "m13_pso"))
    ap.add_argument("--objective", choices=OBJECTIVES, default="macro_f1")
    ap.add_argument("--allow-lower-accuracy", action="store_true",
                    help="let the offsets lower validation accuracy (default: they may not)")
    ap.add_argument("--bound", type=float, default=3.0, help="offsets searched in [-bound, bound]")
    ap.add_argument("--particles", type=int, default=30)
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", default=None, help="write FAKE predictions here and tune them (software check)")
    a = ap.parse_args()
    cfg = OffsetConfig(objective=a.objective, keep_accuracy=not a.allow_lower_accuracy, bound=a.bound,
                       pso=PSOConfig(particles=a.particles, iterations=a.iterations, seed=a.seed))
    preds = Path(a.predictions)
    if a.synthetic:
        preds = make_synthetic(Path(a.synthetic), a.seed)
        print("SYNTHETIC inputs - software check only, not results", flush=True)
    elif not preds.exists():
        ap.error(f"{preds} not found: run M6 (scripts/m6_triage.py, notebook step 15) first")
    run(preds, Path(a.out), cfg, a.folds, a.bootstrap, a.seed, synthetic=bool(a.synthetic))
    print((Path(a.out) / "pso_results.md").read_text())


if __name__ == "__main__":
    main()
