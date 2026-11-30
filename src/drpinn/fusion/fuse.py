"""Milestone 14: PSO-weighted fusion of CNN and physics grade probabilities (numpy only).

    P_final = alpha * P_CNN + (1 - alpha) * P_physics           (linear opinion pool)
    grade   = argmax_g ( log P_final,g + b_g ),  b_0 = 0        (b: the M13 per-grade offsets)

PSO chooses alpha in [0, 1] and, in the primary mode, b_1..b_4 in [-3, 3]
together (5 numbers), maximising macro-F1 on the VALIDATION photos without
lowering validation accuracy below the plain CNN's. One particle starts at
alpha = 1, b = 0 (the plain CNN), so the fit is never worse than the CNN on
validation. In mode "alpha" only alpha is searched (1 number); a grid search
over alpha is reported next to it as a check that PSO found the optimum.

Photos without physics probabilities (feature extraction failed) keep P_CNN.

The fair comparison is M14 against M13 (offsets only, same objective): both
have the offsets; only M14 can use the physics. `cross_validate_fusion` fits
both inside the same validation folds; `permutation_control` repeats M14 with
the physics probabilities shuffled between photos (same number of parameters,
no information) to show how much gain an extra parameter alone produces.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..optim.pso import PSOConfig, PSOResult, particle_swarm
from ..triage.decision import (OBJECTIVES, OffsetConfig, apply_offsets, fit_offsets, grade_scores, objective_value,
                               paired_difference, stratified_folds)

MODES = ("alpha_offsets", "alpha")


def fuse(p_cnn: ArrayLike, p_phys: ArrayLike, alpha: float) -> NDArray[np.float64]:
    """alpha * P_CNN + (1 - alpha) * P_physics, row by row; rows with no physics (NaN) keep P_CNN."""
    pc, pp = np.asarray(p_cnn, float), np.asarray(p_phys, float)
    if pc.shape != pp.shape or pc.ndim != 2:
        raise ValueError("p_cnn and p_phys must both be (n, grades)")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    has = np.isfinite(pp).all(1)
    out = pc.copy()
    out[has] = alpha * pc[has] + (1 - alpha) * pp[has]
    return out


def fused_grades(p_cnn, p_phys, alpha: float, offsets=None) -> NDArray[np.int64]:
    p = fuse(p_cnn, p_phys, alpha)
    return apply_offsets(p, np.zeros(p.shape[1]) if offsets is None else offsets)


@dataclass(frozen=True)
class FusionConfig:
    mode: str = "alpha_offsets"
    objective: str = "macro_f1"
    keep_accuracy: bool = True   # no fit may lower accuracy below the plain CNN's on the photos it is fitted on
    bound: float = 3.0
    l2: float = 1e-5             # tiny pull of the offsets towards 0 (as M13)
    alpha_pull: float = 1e-5     # tiny pull of alpha towards 1 (CNN only): ties go to "physics not needed"
    pso: PSOConfig = field(default_factory=PSOConfig)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")

    def offsets_config(self) -> OffsetConfig:
        """The matching M13 fit (offsets only), for the like-for-like comparison."""
        return OffsetConfig(objective=self.objective, keep_accuracy=self.keep_accuracy, bound=self.bound,
                            l2=self.l2, pso=self.pso)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FusionFit:
    alpha: float
    offsets: NDArray[np.float64]
    before: dict      # plain CNN on the fitting photos
    after: dict
    pso: PSOResult

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "offsets": self.offsets.tolist(), "fit_before": self.before,
                "fit_after": self.after, "pso": self.pso.to_dict()}


def fit_fusion(p_cnn: ArrayLike, p_phys: ArrayLike, y: ArrayLike, cfg: FusionConfig = FusionConfig()) -> FusionFit:
    pc, pp, y = np.asarray(p_cnn, float), np.asarray(p_phys, float), np.asarray(y, int)
    if pc.shape[0] != y.size or y.size == 0:
        raise ValueError("one true grade per photo needed")
    k = pc.shape[1]
    has = np.isfinite(pp).all(1)
    lc = np.log(np.clip(pc, 1e-6, 1))
    base_pred = lc.argmax(1)
    base_acc = float((base_pred == y).mean())
    guard = cfg.keep_accuracy and cfg.objective != "accuracy"
    with_b = cfg.mode == "alpha_offsets"

    def fitness(x: NDArray) -> float:
        a = float(x[0])
        p = pc.copy()
        p[has] = a * pc[has] + (1 - a) * pp[has]
        b = np.r_[0.0, x[1:]] if with_b else np.zeros(k)
        pred = (np.log(np.clip(p, 1e-6, 1)) + b).argmax(1)
        if guard:
            acc = float((pred == y).mean())
            if acc < base_acc - 1e-12:
                return -2.0 - (base_acc - acc)
        pen = cfg.alpha_pull * (1 - a) ** 2 + (cfg.l2 * float(x[1:] @ x[1:]) if with_b else 0.0)
        return objective_value(y, pred, cfg.objective) - pen

    lo = np.r_[0.0, np.full(k - 1, -cfg.bound)] if with_b else np.array([0.0])
    hi = np.r_[1.0, np.full(k - 1, cfg.bound)] if with_b else np.array([1.0])
    x0 = np.r_[1.0, np.zeros(k - 1)] if with_b else np.array([1.0])
    res = particle_swarm(fitness, lo, hi, cfg.pso, x0=x0)
    alpha = float(res.x[0])
    offsets = np.r_[0.0, res.x[1:]] if with_b else np.zeros(k)
    return FusionFit(alpha, offsets, grade_scores(y, base_pred),
                     grade_scores(y, fused_grades(pc, pp, alpha, offsets)), res)


def alpha_grid(p_cnn, p_phys, y, objective: str = "macro_f1", step: float = 0.01) -> tuple[NDArray, NDArray]:
    """Score of the alpha-only rule on a grid of alpha (the check for PSO in mode 'alpha')."""
    y = np.asarray(y, int)
    alphas = np.round(np.arange(0.0, 1.0 + step / 2, step), 6)
    return alphas, np.array([objective_value(y, fused_grades(p_cnn, p_phys, a), objective) for a in alphas])


def _pooled_cv(p_cnn, p_phys, y, cfg: FusionConfig, fold: NDArray) -> tuple[NDArray, NDArray, list]:
    """Held-out M14 and M13 grades over the folds; fitted (alpha, offsets) of each fold."""
    pc, pp, y = np.asarray(p_cnn, float), np.asarray(p_phys, float), np.asarray(y, int)
    m14, m13, fits = np.empty(y.size, int), np.empty(y.size, int), []
    for k in np.unique(fold):
        te, tr = fold == k, fold != k
        f = fit_fusion(pc[tr], pp[tr], y[tr], cfg)
        o = fit_offsets(pc[tr], y[tr], cfg.offsets_config())
        m14[te] = fused_grades(pc[te], pp[te], f.alpha, f.offsets)
        m13[te] = apply_offsets(pc[te], o.offsets)
        fits.append({"alpha": f.alpha, "offsets": f.offsets.tolist()})
    return m14, m13, fits


def cross_validate_fusion(p_cnn, p_phys, y, cfg: FusionConfig = FusionConfig(), folds: int = 5, seed: int = 0,
                          n_boot: int = 2000) -> dict:
    """k-fold CV inside validation: plain CNN, M13 and M14 scored on the same held-out photos."""
    y = np.asarray(y, int)
    fold = stratified_folds(y, folds, seed)
    m14, m13, fits = _pooled_cv(p_cnn, p_phys, y, cfg, fold)
    base = np.asarray(p_cnn, float).argmax(1)
    return {"folds": folds, "objective": cfg.objective,
            "cnn": grade_scores(y, base), "m13": grade_scores(y, m13), "m14": grade_scores(y, m14),
            "m14_minus_m13": {m: paired_difference(y, m13, m14, m, n_boot, seed) for m in OBJECTIVES},
            "m14_minus_cnn": {m: paired_difference(y, base, m14, m, n_boot, seed) for m in OBJECTIVES},
            "fold_fits": fits, "held_out_m14": m14.tolist(), "held_out_m13": m13.tolist()}


def permutation_control(p_cnn, p_phys, y, cfg: FusionConfig = FusionConfig(), folds: int = 5, n_perm: int = 20,
                        seed: int = 0, observed: float | None = None) -> dict:
    """Held-out (M14 - M13) gain with the physics rows shuffled between photos, n_perm times.

    Same folds, same number of fitted numbers, physics carries no information:
    the spread shows how much 'gain' the extra parameter produces by chance.
    p = (1 + #{shuffled gain >= observed}) / (1 + n_perm).
    """
    pc, pp, y = np.asarray(p_cnn, float), np.asarray(p_phys, float), np.asarray(y, int)
    fold = stratified_folds(y, folds, seed)
    rng = np.random.default_rng([seed, 14])
    _, m13, _ = _pooled_cv(pc, pp, y, cfg, fold)  # M13 does not use the physics: same for every shuffle
    base13 = objective_value(y, m13, cfg.objective)
    gains = []
    for _ in range(n_perm):
        m14, _, _ = _pooled_cv(pc, pp[rng.permutation(y.size)], y, cfg, fold)
        gains.append(objective_value(y, m14, cfg.objective) - base13)
    out = {"n_perm": n_perm, "objective": cfg.objective, "gains": gains,
           "mean": float(np.mean(gains)) if gains else float("nan"),
           "p95": float(np.percentile(gains, 95)) if gains else float("nan")}
    if observed is not None and gains:
        out["observed"] = observed
        out["p_value"] = float((1 + sum(g >= observed - 1e-12 for g in gains)) / (1 + n_perm))
    return out


def decide(cv: dict, perm: dict | None, cfg: FusionConfig) -> str:
    """Pre-set rule (docs/m14_fusion.md), on validation only.

    'physics_helps': held-out M14 - M13 gain in the objective with a 95 % interval above 0, held-out
                     accuracy not below M13's, and (if run) permutation p < 0.05.
    'inconclusive' : a positive gain that fails one of those.   'no_gain': gain <= 0.
    """
    d = cv["m14_minus_m13"][cfg.objective]
    gain, lo = d["value"], d["ci"][0]
    if not np.isfinite(gain) or gain <= 0:
        return "no_gain"
    acc_ok = not cfg.keep_accuracy or cv["m14"]["accuracy"] >= cv["m13"]["accuracy"] - 1e-12
    perm_ok = perm is None or perm.get("p_value", 1.0) < 0.05
    return "physics_helps" if (np.isfinite(lo) and lo > 0 and acc_ok and perm_ok) else "inconclusive"
