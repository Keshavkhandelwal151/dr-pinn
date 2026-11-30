"""Milestone 13: per-grade decision offsets tuned by particle swarm optimisation (numpy only).

The M6 model gives calibrated probabilities p_g for the grades g = 0..4 and
calls the grade argmax_g p_g. That rule gives the highest expected accuracy
only if the probabilities are right grade by grade. One temperature fixes the
overall confidence, not the balance between grades, so rare grades (1, 3, 4)
tend to be under-called. M13 adds one offset b_g per grade:

    grade = argmax_g (log p_g + b_g),     b_0 = 0 (only differences matter)

PSO chooses b_1..b_4 to maximise a grading score (macro-F1 by default) on the
VALIDATION photos. By default validation accuracy may not fall below that of
the original argmax. The score is a step function of the offsets, so a
derivative-free optimiser is needed.

Protocol (docs/m13_pso.md): the offsets are fitted on validation only and
applied unchanged to every test set. A k-fold cross-validation inside the
validation set estimates, before any test photo is used, whether the gain
carries over to photos the offsets were not fitted on. Referral decisions
(P(grade >= 2) against the M6 threshold) are not changed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..optim.pso import PSOConfig, PSOResult, particle_swarm
from .metrics import N_GRADES, bootstrap_ci, macro_f1, per_class, quadratic_weighted_kappa

OBJECTIVES = ("macro_f1", "accuracy", "qwk")


def apply_offsets(probs: ArrayLike, offsets: ArrayLike) -> NDArray[np.int64]:
    """Grade = argmax(log p + offsets). Zero offsets give the original argmax."""
    p = np.asarray(probs, float)
    b = np.asarray(offsets, float)
    if p.ndim != 2 or b.shape != (p.shape[1],):
        raise ValueError(f"probs must be (n, {b.size}) and offsets ({p.shape[-1]},)")
    return (np.log(np.clip(p, 1e-6, 1.0)) + b).argmax(1)


def grade_scores(y: ArrayLike, pred: ArrayLike) -> dict:
    """Accuracy, macro-F1 and QWK (as in M6) plus recall and F1 of each grade."""
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    return {"images": int(y.size), "accuracy": float((pred == y).mean()) if y.size else float("nan"),
            "macro_f1": macro_f1(y, pred), "qwk": quadratic_weighted_kappa(y, pred),
            "per_grade": [{"grade": c["grade"], "n": c["n"], "recall": c["sensitivity"], "f1": c["f1"]}
                          for c in per_class(y, pred)]}


def objective_value(y: NDArray, pred: NDArray, objective: str) -> float:
    if objective == "accuracy":
        return float((pred == y).mean())
    if objective == "macro_f1":
        return macro_f1(y, pred)
    if objective == "qwk":
        return quadratic_weighted_kappa(y, pred)
    raise ValueError(f"objective must be one of {OBJECTIVES}")


@dataclass(frozen=True)
class OffsetConfig:
    objective: str = "macro_f1"
    keep_accuracy: bool = True   # reject offsets that lower accuracy on the photos they are fitted on
    bound: float = 3.0           # each offset searched in [-bound, bound] (log-probability units)
    l2: float = 1e-5             # tiny pull towards 0: among equally good offsets, prefer the smallest
    pso: PSOConfig = field(default_factory=PSOConfig)

    def __post_init__(self):
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        if self.bound <= 0:
            raise ValueError("bound must be positive")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class OffsetFit:
    offsets: NDArray[np.float64]   # (5,), offsets[0] = 0
    before: dict                   # grade_scores of the original argmax on the fitting photos
    after: dict                    # grade_scores with the offsets, same photos
    pso: PSOResult

    def to_dict(self) -> dict:
        return {"offsets": self.offsets.tolist(), "fit_before": self.before, "fit_after": self.after,
                "pso": self.pso.to_dict()}


def fit_offsets(probs: ArrayLike, y: ArrayLike, config: OffsetConfig = OffsetConfig()) -> OffsetFit:
    """Offsets b_1..b_4 that maximise `config.objective` on these photos (b_0 = 0)."""
    p, y = np.asarray(probs, float), np.asarray(y, int)
    if p.ndim != 2 or p.shape[0] != y.size or p.shape[0] == 0:
        raise ValueError("probs must be (n, grades) with one true grade per row")
    k = p.shape[1]
    logp = np.log(np.clip(p, 1e-6, 1.0))
    base_pred = logp.argmax(1)
    base_acc = float((base_pred == y).mean())
    guard = config.keep_accuracy and config.objective != "accuracy"

    def fitness(b: NDArray) -> float:
        pred = (logp + np.r_[0.0, b]).argmax(1)
        if guard:
            acc = float((pred == y).mean())
            if acc < base_acc - 1e-12:  # infeasible: below every allowed score, closer is better
                return -2.0 - (base_acc - acc)
        return objective_value(y, pred, config.objective) - config.l2 * float(b @ b)

    res = particle_swarm(fitness, np.full(k - 1, -config.bound), np.full(k - 1, config.bound), config.pso,
                         x0=np.zeros(k - 1))
    offsets = np.r_[0.0, res.x]
    return OffsetFit(offsets, grade_scores(y, base_pred), grade_scores(y, apply_offsets(p, offsets)), res)


def stratified_folds(y: ArrayLike, folds: int, seed: int = 0) -> NDArray[np.int64]:
    """Fold number of every photo; each grade is spread evenly over the folds."""
    y = np.asarray(y, int)
    rng = np.random.default_rng(seed)
    out = np.empty(y.size, np.int64)
    for g in np.unique(y):
        idx = np.flatnonzero(y == g)
        rng.shuffle(idx)
        out[idx] = (np.arange(idx.size) + rng.integers(folds)) % folds
    return out


def cross_validate(probs: ArrayLike, y: ArrayLike, config: OffsetConfig = OffsetConfig(), folds: int = 5,
                   seed: int = 0, n_boot: int = 2000) -> dict:
    """Fit on k-1 folds, apply to the held-out fold; scores of the pooled held-out predictions.

    `difference` gives held-out minus original for every metric with a paired
    bootstrap 95 % interval over photos (the intervals ignore the variation from
    re-fitting the offsets, so they are slightly too narrow).
    """
    p, y = np.asarray(probs, float), np.asarray(y, int)
    if folds < 2 or y.size < 2 * folds:
        raise ValueError("need at least 2 folds and 2 photos per fold")
    fold = stratified_folds(y, folds, seed)
    pred = np.empty(y.size, np.int64)
    fold_offsets = []
    for k in range(folds):
        test = fold == k
        fit = fit_offsets(p[~test], y[~test], config)
        pred[test] = apply_offsets(p[test], fit.offsets)
        fold_offsets.append(fit.offsets.tolist())
    base = p.argmax(1)
    before, after = grade_scores(y, base), grade_scores(y, pred)
    return {"folds": folds, "before": before, "after": after, "objective": config.objective,
            "gain": after[config.objective] - before[config.objective],
            "accuracy_change": after["accuracy"] - before["accuracy"],
            "difference": {m: paired_difference(y, base, pred, m, n_boot, seed) for m in OBJECTIVES},
            "fold_offsets": fold_offsets}


def paired_difference(y: ArrayLike, pred_before: ArrayLike, pred_after: ArrayLike, metric: str,
                      n_boot: int = 2000, seed: int = 0) -> dict:
    """after - before on the same photos, with a percentile bootstrap 95 % interval over photos."""
    y, a, b = np.asarray(y, int), np.asarray(pred_before, int), np.asarray(pred_after, int)
    est, lo, hi = bootstrap_ci(lambda i: objective_value(y[i], b[i], metric) - objective_value(y[i], a[i], metric),
                               y.size, n_boot, seed)
    return {"value": est, "ci": [lo, hi]}


__all__ = ["N_GRADES", "OBJECTIVES", "OffsetConfig", "OffsetFit", "apply_offsets", "cross_validate",
           "fit_offsets", "grade_scores", "objective_value", "paired_difference", "stratified_folds"]
