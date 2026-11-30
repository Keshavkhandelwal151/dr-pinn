"""Milestone 14b: PSO-weighted fusion of the M6 CNN with a physics-feature classifier.

Research question: do physics-derived retinal vascular features improve DR
grading when combined with the CNN? Protocol fixed in docs/m14_fusion.md
before the real run:

  1. CHECK the split: every photo the M6 model was evaluated on must have the
     same set and grade in the M14a features file; no training photo may be in
     an evaluated set. Any mismatch stops the run (retrain M6 / redo M14a).
  2. TRAIN two physics-only classifiers on the APTOS TRAIN photos only:
     "full" (geometry + hemodynamic features) and "geometry" (no flow solve).
  3. FIT on the VALIDATION photos with PSO: M13 offsets (comparator), M14
     fusion alpha + offsets (primary), alpha only (with a grid check), and the
     geometry-only fusion (ablation).
  4. DECIDE on validation only: 5-fold CV inside validation compares M14 with
     M13 on the same held-out photos, plus a shuffled-physics permutation
     control. Verdict: physics_helps / inconclusive / no_gain.
  5. TEST once: every architecture on the APTOS internal test and both IDRiD
     sets, paired bootstrap 95 % intervals. Reported whatever they show.

Inputs: reports/m14_features/m14_features.csv (M14a) and
reports/m6_<preset>/m6_predictions.csv (M6, calibrated probabilities). CPU, minutes.

Usage:
  python scripts/m14_fusion.py --features reports/m14_features/m14_features.csv \\
                               --predictions reports/m6_full/m6_predictions.csv
  python scripts/m14_fusion.py --synthetic /tmp/fake_m14 --scenario planted   # software check only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drpinn import DISCLAIMER, __version__  # noqa: E402
from drpinn.evaluation import plot_confusion_heatmap  # noqa: E402
from drpinn.fusion.classifier import ClassifierConfig, PhysicsClassifier  # noqa: E402
from drpinn.fusion.features import FEATURE_GROUPS, FEATURES, HEMODYNAMIC  # noqa: E402
from drpinn.fusion.fuse import (FusionConfig, alpha_grid, cross_validate_fusion, decide, fit_fusion,  # noqa: E402
                                fused_grades, fuse, permutation_control)
from drpinn.optim import PSOConfig  # noqa: E402
from drpinn.segmentation.metrics import roc_auc  # noqa: E402
from drpinn.triage.decision import (OBJECTIVES, apply_offsets, fit_offsets, grade_scores,  # noqa: E402
                                    paired_difference)
from drpinn.triage.metrics import bootstrap_ci, confusion_matrix  # noqa: E402

GRADES = ["0 none", "1 mild", "2 moderate", "3 severe", "4 PDR"]
EVAL_SETS = ("val", "test_internal", "external_idrid_test", "external_idrid_train")
SET_NAMES = {"val": "APTOS validation (all M14 numbers fitted here)", "test_internal": "APTOS internal test",
             "external_idrid_test": "IDRiD official test (external)",
             "external_idrid_train": "IDRiD train images (external, secondary)"}
ARCHS = {"cnn": "MobileNetV3 (M6, argmax)", "cnn_m13": "MobileNetV3 + M13 PSO offsets",
         "physics": "Physics features only", "fusion_alpha": "M14 fusion, alpha only",
         "fusion": "M14 fusion, alpha + offsets (PRIMARY)", "fusion_geometry": "M14 fusion, geometry features only"}
METRIC = {"accuracy": "accuracy", "macro_f1": "macro-F1", "qwk": "QWK"}
USABLE = ("ok", "no_physics")


class SplitMismatch(RuntimeError):
    pass


# ----------------------------------------------------------------------------- inputs

def _float(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def read_features(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "key" not in rows[0]:
        raise ValueError(f"{path} is not an M14a features file")
    missing = [c for c in FEATURES if c not in rows[0]]
    if missing:
        raise ValueError(f"{path} lacks feature columns {missing[:3]}...: it was made with other code; redo M14a")
    out = {}
    for r in rows:
        out[r["key"]] = {"set": r["set"], "grade": int(float(r["dr_grade"])), "status": r["status"],
                         "group": r.get("dup_group") or r["key"], "x": np.array([_float(r[c]) for c in FEATURES])}
    return out


def read_predictions(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"set", "dataset", "image_id", "true_grade", *(f"p{g}" for g in range(5))}
    if not rows or need - set(rows[0]):
        raise ValueError(f"{path} is not an M6 predictions file")
    out = {}
    for r in rows:
        if r.get("true_grade", "") == "":
            continue
        p = np.array([float(r[f"p{g}"]) for g in range(5)])
        out[f"{r['dataset']}_{r['image_id']}"] = {"set": r["set"], "grade": int(float(r["true_grade"])),
                                                  "p": p / p.sum()}
    return out


def check_split(feats: dict, preds: dict, allow_incomplete: bool) -> dict:
    """The leakage and consistency checks of step 1. Raises SplitMismatch with the reason."""
    problems, missing = [], []
    for k, f in feats.items():  # leaks first: they are the most serious problem
        if f["set"] == "train" and k in preds:
            problems.append(f"{k}: a TRAIN photo of the features file was evaluated by M6 (leak)")
    for k, p in preds.items():
        f = feats.get(k)
        if f is None:
            missing.append(k)
        elif f["set"] != p["set"] and f["set"] != "train":
            problems.append(f"{k}: M6 evaluated it as '{p['set']}', the features file says '{f['set']}'")
        elif f["grade"] != p["grade"]:
            problems.append(f"{k}: grade {p['grade']} in M6, {f['grade']} in the features file")
    for k, f in feats.items():
        if f["set"] in EVAL_SETS and k not in preds:
            problems.append(f"{k}: in '{f['set']}' of the features file but not in the M6 predictions")
    if problems:
        raise SplitMismatch(
            f"{len(problems)} split problems, e.g. {problems[0]}. The features and the M6 model do not use the "
            "same split (the manifest changed since M6 was trained?). Retrain M6 (step 15) on the current "
            "manifest, then redo M14a (step 20) - never mix splits.")
    if missing and not allow_incomplete:
        raise SplitMismatch(f"{len(missing)} evaluated photos have no features yet (e.g. {missing[0]}): run M14a "
                            "(step 20) again until it says complete, or pass --allow-incomplete.")
    train = [k for k, f in feats.items() if f["set"] == "train"]
    return {"evaluated_photos": len(preds), "without_features": len(missing), "train_photos": len(train),
            "train_usable": sum(feats[k]["status"] in USABLE for k in train),
            "checks": ["same set and grade for every evaluated photo", "no training photo evaluated",
                       "every evaluated set of the features file is in M6"]}


# ----------------------------------------------------------------------------- analysis

def referable_auc(p: np.ndarray, y: np.ndarray) -> float:
    return roc_auc(p[:, 2:].sum(1), y >= 2)


def auc_difference(y, p_before, p_after, n_boot, seed) -> dict:
    v, lo, hi = bootstrap_ci(lambda i: referable_auc(p_after[i], y[i]) - referable_auc(p_before[i], y[i]),
                             y.size, n_boot, seed)
    return {"value": v, "ci": [lo, hi]}


def run(features_path: Path, predictions_path: Path, out_dir: Path, cfg: FusionConfig = FusionConfig(),
        ccfg: ClassifierConfig = ClassifierConfig(), folds: int = 5, n_perm: int = 39, n_boot: int = 2000,
        seed: int = 0, allow_incomplete: bool = False, synthetic: bool = False, figures: bool = True) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feats, preds = read_features(Path(features_path)), read_predictions(Path(predictions_path))
    split = check_split(feats, preds, allow_incomplete)
    if "val" not in {p["set"] for p in preds.values()}:
        raise ValueError("no validation photos in the M6 predictions: re-run step 15")

    # 2. physics classifiers, APTOS train only
    train = [k for k, f in feats.items() if f["set"] == "train" and f["status"] in USABLE]
    if len(train) < 50:
        raise ValueError(f"only {len(train)} usable training photos with features: finish M14a first")
    Xtr = np.stack([feats[k]["x"] for k in train])
    ytr = np.array([feats[k]["grade"] for k in train])
    gtr = np.array([feats[k]["group"] for k in train])
    cols = {name: [FEATURES.index(c) for c in group] for name, group in FEATURE_GROUPS.items()}
    clf = {name: PhysicsClassifier(list(group), ccfg).fit(Xtr[:, cols[name]], ytr, gtr)
           for name, group in FEATURE_GROUPS.items()}

    # per evaluated set: CNN probabilities, physics probabilities (NaN where no usable features)
    data = {}
    for s in EVAL_SETS:
        keys = sorted(k for k, p in preds.items() if p["set"] == s)
        if not keys:
            continue
        pc = np.stack([preds[k]["p"] for k in keys])
        y = np.array([preds[k]["grade"] for k in keys])
        pp = {}
        for name in FEATURE_GROUPS:
            pp[name] = np.full_like(pc, np.nan)
            ok = [i for i, k in enumerate(keys) if k in feats and feats[k]["status"] in USABLE]
            if ok:
                pp[name][ok] = clf[name].predict_proba(np.stack([feats[keys[i]]["x"][cols[name]] for i in ok]))
        data[s] = {"keys": keys, "pc": pc, "pp": pp, "y": y}

    # 3. fits on validation
    v = data["val"]
    m13 = fit_offsets(v["pc"], v["y"], cfg.offsets_config())
    fit = {"fusion": fit_fusion(v["pc"], v["pp"]["full"], v["y"], cfg),
           "fusion_alpha": fit_fusion(v["pc"], v["pp"]["full"], v["y"], replace(cfg, mode="alpha")),
           "fusion_geometry": fit_fusion(v["pc"], v["pp"]["geometry"], v["y"], cfg)}
    grid_a, grid_s = alpha_grid(v["pc"], v["pp"]["full"], v["y"], cfg.objective)

    # 4. decide on validation only
    cv = {name: cross_validate_fusion(v["pc"], v["pp"][name], v["y"], cfg, folds, seed, n_boot)
          for name in FEATURE_GROUPS}
    obs = cv["full"]["m14_minus_m13"][cfg.objective]["value"]
    perm = permutation_control(v["pc"], v["pp"]["full"], v["y"], cfg, folds, n_perm, seed, obs) if n_perm else None
    verdict = decide(cv["full"], perm, cfg)
    yv = v["y"]
    hemo = {m: paired_difference(yv, np.array(cv["geometry"]["held_out_m14"]), np.array(cv["full"]["held_out_m14"]),
                                 m, n_boot, seed) for m in OBJECTIVES}

    # 5. every architecture on every set
    def grades_of(s):
        d = data[s]
        pc, pf, pg = d["pc"], d["pp"]["full"], d["pp"]["geometry"]
        phys = np.where(np.isfinite(pf).all(1), np.nan_to_num(pf).argmax(1), -1)
        return {"cnn": pc.argmax(1), "cnn_m13": apply_offsets(pc, m13.offsets), "physics": phys,
                "fusion_alpha": fused_grades(pc, pf, fit["fusion_alpha"].alpha),
                "fusion": fused_grades(pc, pf, fit["fusion"].alpha, fit["fusion"].offsets),
                "fusion_geometry": fused_grades(pc, pg, fit["fusion_geometry"].alpha, fit["fusion_geometry"].offsets)}

    def probs_of(s):
        """Probabilities behind each rule (offsets change the decision, not the probabilities)."""
        d = data[s]
        return {"cnn": d["pc"], "cnn_m13": d["pc"],
                "fusion_alpha": fuse(d["pc"], d["pp"]["full"], fit["fusion_alpha"].alpha),
                "fusion": fuse(d["pc"], d["pp"]["full"], fit["fusion"].alpha),
                "fusion_geometry": fuse(d["pc"], d["pp"]["geometry"], fit["fusion_geometry"].alpha)}

    res = {"synthetic": synthetic, "drpinn_version": __version__, "disclaimer": DISCLAIMER,
           "analysis": "pre-specified in docs/m14_fusion.md; secondary to the M6 results",
           "inputs": {"features": str(features_path), "predictions": str(predictions_path)}, "split": split,
           "config": {"fusion": cfg.to_dict(), "classifier": ccfg.to_dict(), "folds": folds, "permutations": n_perm,
                      "bootstrap": n_boot, "seed": seed},
           "physics_classifier": {}, "fits": {"cnn_m13": m13.to_dict(), **{k: f.to_dict() for k, f in fit.items()}},
           "alpha_grid": {"alpha": grid_a.tolist(), "score": grid_s.tolist(),
                          "best_alpha": float(grid_a[grid_s.argmax()]), "best_score": float(grid_s.max())},
           "cross_validation": {k: {kk: vv for kk, vv in c.items() if not kk.startswith("held_out")}
                                for k, c in cv.items()},
           "hemodynamic_vs_geometry_cv": hemo, "permutation": perm, "verdict": verdict, "sets": {}}
    for name, c in clf.items():
        oof = c.oof_probs
        res["physics_classifier"][name] = {
            **c.summary(), "coefficients": c.coefficients(),
            "train_out_of_fold": {**grade_scores(ytr, oof.argmax(1)), "referable_auc": referable_auc(oof, ytr)}}
    rows_out = []
    for s, d in data.items():
        g, p, y = grades_of(s), probs_of(s), d["y"]
        has = np.isfinite(d["pp"]["full"]).all(1)
        entry = {"description": SET_NAMES.get(s, s), "images": int(y.size), "with_physics": int(has.sum()),
                 "grade_counts": np.bincount(y, minlength=5).tolist(), "architectures": {}}
        for a, pred in g.items():
            if a == "physics":
                sc = grade_scores(y[has], pred[has]) if has.any() else {}
                sc["referable_auc"] = referable_auc(d["pp"]["full"][has], y[has]) if has.any() else float("nan")
                sc["note"] = f"{int(has.sum())} photos with physics features"
            else:
                sc = grade_scores(y, pred)
                sc["referable_auc"] = referable_auc(p[a], y)
            entry["architectures"][a] = sc
        entry["difference"] = {
            pair: {m: paired_difference(y, g[b], g[a], m, n_boot, seed) for m in OBJECTIVES}
            for pair, (a, b) in {"fusion_minus_cnn": ("fusion", "cnn"), "fusion_minus_m13": ("fusion", "cnn_m13"),
                                 "fusion_minus_geometry": ("fusion", "fusion_geometry")}.items()}
        entry["difference"]["fusion_minus_cnn"]["referable_auc"] = auc_difference(y, p["cnn"], p["fusion"], n_boot,
                                                                                    seed)
        entry["confusion"] = {a: confusion_matrix(y, g[a]).tolist() for a in ("cnn", "cnn_m13", "fusion")}
        res["sets"][s] = entry
        for i, k in enumerate(d["keys"]):
            rows_out.append({"set": s, "key": k, "true_grade": int(y[i]), **{f"grade_{a}": int(g[a][i]) for a in g},
                             **{f"p_phys{j}": _r(d["pp"]["full"][i, j]) for j in range(5)},
                             **{f"p_fused{j}": _r(p["fusion"][i, j]) for j in range(5)}})
    res["feature_associations"] = associations(Xtr, ytr)
    res["figures"] = plots(res, data, fit, out_dir) if figures else []
    with open(out_dir / "m14_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "m14_results.json").write_text(json.dumps(res, indent=2, default=float))
    (out_dir / "m14_results.md").write_text(markdown(res))
    return res


def _r(x: float):
    return "" if not np.isfinite(x) else round(float(x), 4)


def associations(X: np.ndarray, y: np.ndarray) -> list[dict]:
    """Spearman correlation of each feature with the grade on the TRAIN photos (descriptive)."""
    from scipy.stats import spearmanr

    out = []
    for j, name in enumerate(FEATURES):
        ok = np.isfinite(X[:, j])
        if ok.sum() < 20 or np.ptp(X[ok, j]) == 0:
            rho, p = float("nan"), float("nan")
        else:
            rho, p = spearmanr(X[ok, j], y[ok])
        out.append({"feature": name, "group": "hemodynamic" if name in HEMODYNAMIC else "geometry",
                    "n": int(ok.sum()), "rho": float(rho), "p": float(p)})
    return sorted(out, key=lambda r: -abs(np.nan_to_num(r["rho"])))


# ----------------------------------------------------------------------------- figures and report

def plots(res: dict, data: dict, fit: dict, out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    obj = METRIC[res["config"]["fusion"]["objective"]]
    g = res["alpha_grid"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(g["alpha"], g["score"], color="#1f77b4", label="alpha only (grid)")
    ax[0].axvline(fit["fusion_alpha"].alpha, color="#d62728", ls="--", lw=1, label="PSO, alpha only")
    ax[0].axvline(fit["fusion"].alpha, color="#2ca02c", ls=":", lw=1.5, label="PSO, alpha + offsets")
    ax[0].set_xlabel("alpha  (1 = CNN only, 0 = physics only)")
    ax[0].set_ylabel(f"validation {obj}")
    ax[0].set_title("Fusion weight on validation", fontsize=10)
    ax[0].legend(fontsize=8)
    perm = res.get("permutation")
    if perm and perm["gains"]:
        ax[1].hist(perm["gains"], bins=15, color="#bbbbbb", label="physics shuffled")
        ax[1].axvline(perm["observed"], color="#d62728", lw=2, label=f"real physics (p = {perm['p_value']:.3f})")
        ax[1].set_xlabel(f"held-out {obj}: M14 minus M13 (5-fold CV in validation)")
        ax[1].set_title("Permutation control", fontsize=10)
        ax[1].legend(fontsize=8)
    else:
        ax[1].axis("off")
    fig.tight_layout()
    files.append(out_dir / "m14_alpha_and_permutation.png")
    fig.savefig(files[-1], dpi=120)
    plt.close(fig)

    a = [r for r in res["feature_associations"] if np.isfinite(r["rho"])][:20][::-1]
    if a:
        fig, ax = plt.subplots(figsize=(7, 0.28 * len(a) + 1.2))
        ax.barh([r["feature"] for r in a], [r["rho"] for r in a],
                color=["#d62728" if r["group"] == "hemodynamic" else "#1f77b4" for r in a])
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("Spearman rho with DR grade (APTOS train)")
        ax.set_title("Physics features vs grade (red: hemodynamic, blue: geometry)", fontsize=10)
        fig.tight_layout()
        files.append(out_dir / "m14_feature_associations.png")
        fig.savefig(files[-1], dpi=120)
        plt.close(fig)
    for s in ("test_internal", "external_idrid_test"):
        if s in res["sets"]:
            for arch in ("cnn", "fusion"):
                files.append(plot_confusion_heatmap(res["sets"][s]["confusion"][arch], GRADES,
                                                    out_dir / f"heatmap_{s}_{arch}.png",
                                                    f"DR grade, {s}, {ARCHS[arch]}"))
    return [str(f) for f in files]


def _f(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def _d(d: dict) -> str:
    v, (lo, hi) = d["value"], d["ci"]
    return "-" if not np.isfinite(v) else f"{v:+.3f} [{_f(lo)}, {_f(hi)}]"


def markdown(res: dict) -> str:
    cfg = res["config"]["fusion"]
    obj = METRIC[cfg["objective"]]
    md = ["# M14 · PSO-weighted fusion of the CNN and physics features", "", f"> {res['disclaimer']}", ""]
    if res["synthetic"]:
        md += ["**SYNTHETIC inputs: software check only, these are not results.**", ""]
    sp = res["split"]
    md += ["Protocol pre-specified in `docs/m14_fusion.md`; the M6 numbers stay the primary results. "
           "Referral decisions are unchanged.", "",
           "## 1 · Split checks (passed)",
           f"{sp['evaluated_photos']} photos evaluated by M6, {sp['without_features']} of them without physics "
           f"features (they keep the CNN probabilities). Physics classifiers trained on {sp['train_usable']} of "
           f"{sp['train_photos']} APTOS training photos. " + "; ".join(sp["checks"]) + ".", "",
           "## 2 · Physics-only classifiers (APTOS train, out-of-fold)", "",
           "| features | inputs | L2 | temperature | accuracy | macro-F1 | QWK | referable AUC |",
           "|---|---|---|---|---|---|---|---|"]
    for name, c in res["physics_classifier"].items():
        o = c["train_out_of_fold"]
        md.append(f"| {name} | {len(c['inputs'])} | {c['l2']:g} | {c['temperature']:.2f} | {_f(o['accuracy'])} | "
                  f"{_f(o['macro_f1'])} | {_f(o['qwk'])} | {_f(o['referable_auc'])} |")
    f, fa, fg, g = res["fits"]["fusion"], res["fits"]["fusion_alpha"], res["fits"]["fusion_geometry"], res["alpha_grid"]
    md += ["", "## 3 · What PSO chose (validation)",
           f"Objective: validation {obj}" + (", without lowering validation accuracy below the plain CNN's."
                                             if cfg["keep_accuracy"] and cfg["objective"] != "accuracy" else "."),
           "P_final = alpha · P_CNN + (1 − alpha) · P_physics; grade = argmax(log P_final + offset).", "",
           "| fit | alpha | offsets (grades 1–4) | validation " + obj + " |", "|---|---|---|---|",
           f"| M13: offsets only | 1 (CNN) | {_offs(res['fits']['cnn_m13']['offsets'])} | "
           f"{_f(res['fits']['cnn_m13']['fit_after'][cfg['objective']])} |",
           f"| M14: alpha + offsets (PRIMARY) | {f['alpha']:.3f} | {_offs(f['offsets'])} | "
           f"{_f(f['fit_after'][cfg['objective']])} |",
           f"| M14: alpha only | {fa['alpha']:.3f} | - | {_f(fa['fit_after'][cfg['objective']])} |",
           f"| M14: geometry features only | {fg['alpha']:.3f} | {_offs(fg['offsets'])} | "
           f"{_f(fg['fit_after'][cfg['objective']])} |", "",
           f"Check of the alpha-only PSO: a grid over alpha (step 0.01) is best at alpha = {g['best_alpha']:.2f} "
           f"({obj} {g['best_score']:.3f}); PSO found {fa['alpha']:.3f} ({_f(fa['fit_after'][cfg['objective']])}). "
           "alpha near 1 means the physics gets almost no weight.", "",
           "## 4 · Verdict, decided on validation only",
           f"{res['config']['folds']}-fold cross-validation inside validation: every rule is fitted on 4/5 and scored "
           "on the other 1/5; all rules see the same held-out photos.", "",
           "| rule (held-out validation) | accuracy | macro-F1 | QWK |", "|---|---|---|---|"]
    cvf, cvg = res["cross_validation"]["full"], res["cross_validation"]["geometry"]
    for label, s in (("MobileNetV3", cvf["cnn"]), ("+ M13 offsets", cvf["m13"]), ("+ M14 fusion", cvf["m14"]),
                     ("+ M14 fusion, geometry only", cvg["m14"])):
        md.append(f"| {label} | {_f(s['accuracy'])} | {_f(s['macro_f1'])} | {_f(s['qwk'])} |")
    md.append(f"| **M14 − M13** (95 % interval) | {_d(cvf['m14_minus_m13']['accuracy'])} | "
              f"{_d(cvf['m14_minus_m13']['macro_f1'])} | {_d(cvf['m14_minus_m13']['qwk'])} |")
    h = res["hemodynamic_vs_geometry_cv"]
    md.append(f"| M14 full − M14 geometry only | {_d(h['accuracy'])} | {_d(h['macro_f1'])} | {_d(h['qwk'])} |")
    perm = res.get("permutation")
    if perm:
        md += ["", f"Permutation control: with the physics probabilities shuffled between photos ({perm['n_perm']} "
                   f"times), the held-out M14 − M13 {obj} gain averaged {perm['mean']:+.3f} (95th percentile "
                   f"{perm['p95']:+.3f}); the real physics gave {perm['observed']:+.3f}, p = {perm['p_value']:.3f}."]
    md += ["", "**Verdict (pre-set rule):** " + {
        "physics_helps": "the physics features improve the grade decision beyond M13 on held-out validation photos "
                         "(interval above 0, accuracy not lower, permutation p < 0.05). Report the test results below "
                         "as the M14 result.",
        "inconclusive": "a positive held-out gain over M13, but not enough evidence (" + _why(res) + "). Report M14 "
                        "as inconclusive; M13 / M6 stay the results.",
        "no_gain": "no held-out gain over M13. The physics features do not improve DR grading in this setup: a "
                   "negative result, reported as such."}[res["verdict"]],
        "", "## 5 · Test sets (applied once, fitted numbers unchanged)",
        "Differences are paired (same photos) with bootstrap 95 % intervals; an interval including 0 is no evidence "
        "of a change. The validation rows are where everything was fitted (optimistic).", ""]
    for s, e in res["sets"].items():
        md += [f"### {s} — {e['description']} ({e['images']} photos, {e['with_physics']} with physics)", "",
               "| architecture | accuracy | macro-F1 | QWK | referable AUC |", "|---|---|---|---|---|"]
        for a, sc in e["architectures"].items():
            note = f" ({sc['note']})" if "note" in sc else ""
            md.append(f"| {ARCHS[a]}{note} | {_f(sc.get('accuracy'))} | {_f(sc.get('macro_f1'))} | "
                      f"{_f(sc.get('qwk'))} | {_f(sc.get('referable_auc'))} |")
        dd = e["difference"]
        md += ["", "| difference | accuracy | macro-F1 | QWK | referable AUC |", "|---|---|---|---|---|",
               f"| M14 − MobileNetV3 | {_d(dd['fusion_minus_cnn']['accuracy'])} | "
               f"{_d(dd['fusion_minus_cnn']['macro_f1'])} | {_d(dd['fusion_minus_cnn']['qwk'])} | "
               f"{_d(dd['fusion_minus_cnn']['referable_auc'])} |",
               f"| M14 − M13 | {_d(dd['fusion_minus_m13']['accuracy'])} | {_d(dd['fusion_minus_m13']['macro_f1'])} | "
               f"{_d(dd['fusion_minus_m13']['qwk'])} | - |",
               f"| M14 − geometry-only M14 | {_d(dd['fusion_minus_geometry']['accuracy'])} | "
               f"{_d(dd['fusion_minus_geometry']['macro_f1'])} | {_d(dd['fusion_minus_geometry']['qwk'])} | - |", ""]
        if s != "val":
            md += ["Recall per grade (MobileNetV3 → M13 → M14):", "",
                   "| | " + " | ".join(GRADES) + " |", "|---|" + "---|" * 5,
                   "| recall | " + " | ".join(
                       f"{_f(a['recall'])} → {_f(b['recall'])} → {_f(c['recall'])} (n={a['n']})"
                       for a, b, c in zip(e["architectures"]["cnn"]["per_grade"],
                                          e["architectures"]["cnn_m13"]["per_grade"],
                                          e["architectures"]["fusion"]["per_grade"], strict=True)) + " |", ""]
    md += ["## 6 · Which physics features carry grade information (APTOS train, descriptive)",
           "Spearman rho with the grade; many features are tested, so small p-values here are not findings.", "",
           "| feature | group | n | rho | p |", "|---|---|---|---|---|"]
    md += [f"| {r['feature']} | {r['group']} | {r['n']} | {_f(r['rho'])} | {r['p']:.2g} |"
           for r in res["feature_associations"][:12]]
    md += ["", "## How to read this",
           "- Compare M14 with **M13**, not only with the plain CNN: both use the PSO offsets; only M14 uses physics.",
           "- alpha is the CNN's share. alpha ≈ 1 means PSO gave the physics almost no weight.",
           "- 'Geometry only' answers whether the flow model (WSS) adds anything beyond vessel shape. If the full and "
           "geometry-only results are the same, the hemodynamic claim is not supported.",
           "- WSS here is model-derived under assumed boundary conditions, and haemorrhages segmented as vessel can "
           "leak into the features: an association with grade is not evidence of a hemodynamic mechanism.",
           "- IDRiD is another camera and clinic, and its official test set is small: wide intervals are expected.",
           "", "## Figures", ""] + [f"- `{Path(x).name}`" for x in res["figures"]]
    return "\n".join(md) + "\n"


def _why(res: dict) -> str:
    """Which part of the pre-set rule an 'inconclusive' verdict failed."""
    cv, obj = res["cross_validation"]["full"], res["config"]["fusion"]["objective"]
    why = []
    if not res["cross_validation"]["full"]["m14_minus_m13"][obj]["ci"][0] > 0:
        why.append("the 95 % interval of the gain includes 0")
    if res["config"]["fusion"]["keep_accuracy"] and cv["m14"]["accuracy"] < cv["m13"]["accuracy"]:
        why.append("held-out accuracy is lower than M13's")
    perm = res.get("permutation")
    if perm and perm.get("p_value", 1.0) >= 0.05:
        why.append(f"permutation p = {perm['p_value']:.3f} ≥ 0.05" +
                   (f"; {perm['n_perm']} shuffles cannot give p < 0.05, use at least 39" if perm["n_perm"] < 19 + 20
                    else ""))
    return "; ".join(why) or "see the table"


def _offs(o: list[float]) -> str:
    return ", ".join(f"{b:+.2f}" for b in o[1:])


# ----------------------------------------------------------------------------- synthetic

def make_synthetic(root: Path, scenario: str = "planted", seed: int = 0) -> tuple[Path, Path]:
    """FAKE M14a features + M6 predictions (software check only).

    'planted': two geometry and two hemodynamic features carry grade information whose errors are
    independent of the CNN's, so fusion can help and the hemodynamic part adds beyond geometry.
    'null': the features are noise.
    """
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    sizes = {"train": 1800, "val": 539, "test_internal": 541, "external_idrid_test": 22, "external_idrid_train": 120}
    bias = np.array([0.7, -0.8, 0.4, -0.6, -0.4])
    feats, preds = [], []
    k = 0
    for s, n in sizes.items():
        y = rng.choice(5, n, p=[0.49, 0.10, 0.27, 0.05, 0.09])
        X = rng.normal(size=(n, len(FEATURES)))
        if scenario == "planted":
            for name, w in (("vessel_density", 0.7), ("artery_tortuosity_median", 0.5),
                            ("artery_wss_median_pa", 0.7), ("wss_av_ratio", 0.5)):
                X[:, FEATURES.index(name)] += w * y
        X[rng.random(X.shape) < 0.02] = np.nan
        status = np.where(rng.random(n) < 0.03, "failed", "ok")
        z = np.eye(5)[y] * rng.uniform(1.0, 3.0, (n, 1)) + rng.normal(0, 1.1, (n, 5)) + bias
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        for i in range(n):
            key = f"FAKE_{k:05d}"
            row = {"key": key, "set": s, "dataset": "FAKE", "image_id": f"{k:05d}", "dr_grade": int(y[i]),
                   "dup_group": f"g{k // 2}", "status": status[i], "error": "", "seconds": 1.0}
            row.update({c: ("" if status[i] == "failed" or not np.isfinite(X[i, j]) else f"{X[i, j]:.5g}")
                        for j, c in enumerate(FEATURES)})
            feats.append(row)
            if s != "train":
                preds.append({"set": s, "dataset": "FAKE", "image_id": f"{k:05d}", "true_grade": int(y[i]),
                              "pred_grade": int(p[i].argmax()),
                              **{f"p{g}": round(float(p[i, g]), 4) for g in range(5)}})
            k += 1
    fp, pp = root / "m14_features.csv", root / "m6_predictions.csv"
    for path, rows in ((fp, feats), (pp, preds)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return fp, pp


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", default=str(ROOT / "reports" / "m14_features" / "m14_features.csv"))
    ap.add_argument("--predictions", default=str(ROOT / "reports" / "m6_full" / "m6_predictions.csv"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "m14_fusion"))
    ap.add_argument("--objective", choices=OBJECTIVES, default="macro_f1")
    ap.add_argument("--allow-lower-accuracy", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--permutations", type=int, default=39, help="shuffled-physics control runs (0 = skip)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--particles", type=int, default=30)
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="evaluated photos without features keep the CNN probabilities")
    ap.add_argument("--synthetic", default=None, help="write FAKE features + predictions here (software check)")
    ap.add_argument("--scenario", choices=["planted", "null"], default="planted")
    a = ap.parse_args()
    cfg = FusionConfig(objective=a.objective, keep_accuracy=not a.allow_lower_accuracy,
                       pso=PSOConfig(particles=a.particles, iterations=a.iterations, seed=a.seed))
    feats, preds = Path(a.features), Path(a.predictions)
    if a.synthetic:
        feats, preds = make_synthetic(Path(a.synthetic), a.scenario, a.seed)
        print(f"SYNTHETIC ({a.scenario}) inputs - software check only, not results", flush=True)
    else:
        for p, step in ((feats, "M14a (step 20)"), (preds, "M6 (step 15)")):
            if not p.exists():
                ap.error(f"{p} not found: run {step} first")
    try:
        run(feats, preds, Path(a.out), cfg, ClassifierConfig(seed=a.seed), a.folds, a.permutations, a.bootstrap,
            a.seed, a.allow_incomplete, synthetic=bool(a.synthetic))
    except SplitMismatch as exc:
        sys.exit(f"STOPPED, nothing fitted: {exc}")
    print((Path(a.out) / "m14_results.md").read_text())


if __name__ == "__main__":
    main()
