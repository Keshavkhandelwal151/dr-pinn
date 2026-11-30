"""Milestone 14: physics-only DR grade classifier (numpy + scipy; no scikit-learn needed).

Multinomial logistic regression on the per-eye physics features:
  - missing values: train medians, plus a 0/1 "was missing" column for every
    feature missing in more than 1 % of training eyes;
  - outliers: clipped to the train 1st / 99th percentiles, then standardised
    with train mean and SD;
  - L2 penalty chosen by 5-fold cross-validation on the TRAIN eyes, folds by
    near-duplicate group (M4 dup_group) and stratified by grade, minimising the
    out-of-fold log-loss; refitted on all train eyes;
  - one temperature fitted on the out-of-fold train probabilities, so the
    probabilities are calibrated without touching validation (which M14 keeps
    for the fusion weight).
Unweighted classes: the probabilities estimate the real grade frequencies, as
the calibrated CNN probabilities they are mixed with do.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize, minimize_scalar


@dataclass(frozen=True)
class ClassifierConfig:
    l2_grid: tuple[float, ...] = (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
    folds: int = 5
    missing_indicator_min: float = 0.01
    clip_quantiles: tuple[float, float] = (1.0, 99.0)
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class Standardiser:
    """Train-fitted imputation, missing indicators, clipping and scaling."""

    def fit(self, X: ArrayLike, names: list[str], cfg: ClassifierConfig) -> Standardiser:
        X = np.asarray(X, float)
        miss = ~np.isfinite(X)
        self.names = list(names)
        self.median = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.0 for c in X.T])
        self.indicator = miss.mean(0) > cfg.missing_indicator_min
        Xi = np.where(miss, self.median, X)
        self.lo, self.hi = np.percentile(Xi, cfg.clip_quantiles, axis=0)
        Xc = np.clip(Xi, self.lo, self.hi)
        self.mean, self.sd = Xc.mean(0), Xc.std(0)
        self.sd[self.sd < 1e-12] = 1.0
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        X = np.asarray(X, float)
        miss = ~np.isfinite(X)
        Z = (np.clip(np.where(miss, self.median, X), self.lo, self.hi) - self.mean) / self.sd
        return np.hstack([Z, miss[:, self.indicator].astype(float)])

    @property
    def columns(self) -> list[str]:
        return self.names + [f"{n}_missing" for n, m in zip(self.names, self.indicator, strict=True) if m]


def _softmax(z: NDArray) -> NDArray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_softmax(Z: NDArray, y: NDArray, l2: float, k: int) -> NDArray[np.float64]:
    """Weights (d + 1, k), bias in row 0; minimises mean cross-entropy + l2/2 * ||W[1:]||^2."""
    n, d = Z.shape
    A = np.hstack([np.ones((n, 1)), Z])
    Y = np.eye(k)[y]

    def loss(w):
        W = w.reshape(d + 1, k)
        P = _softmax(A @ W)
        ce = -np.sum(Y * np.log(np.clip(P, 1e-12, 1))) / n
        G = A.T @ (P - Y) / n
        G[1:] += l2 * W[1:]
        return ce + 0.5 * l2 * np.sum(W[1:] ** 2), G.ravel()

    w0 = np.zeros((d + 1) * k)
    prior = np.bincount(y, minlength=k) / n
    w0[:k] = np.log(np.clip(prior, 1e-6, 1))
    res = minimize(loss, w0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return res.x.reshape(d + 1, k)


def logits(Z: NDArray, W: NDArray) -> NDArray:
    return np.hstack([np.ones((Z.shape[0], 1)), Z]) @ W


def grouped_folds(y: ArrayLike, groups: ArrayLike, folds: int, seed: int = 0) -> NDArray[np.int64]:
    """Fold per eye: whole near-duplicate groups go to one fold, groups spread evenly by (max) grade."""
    y, groups = np.asarray(y, int), np.asarray(groups).astype(str)
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    g_grade = np.zeros(uniq.size, int)
    np.maximum.at(g_grade, inv, y)
    g_fold = np.empty(uniq.size, int)
    for g in np.unique(g_grade):
        idx = np.flatnonzero(g_grade == g)
        rng.shuffle(idx)
        g_fold[idx] = (np.arange(idx.size) + rng.integers(folds)) % folds
    return g_fold[inv]


def fit_temperature(z: NDArray, y: NDArray) -> float:
    def nll(log_t):
        p = _softmax(z / np.exp(log_t))
        return -np.mean(np.log(np.clip(p[np.arange(y.size), y], 1e-12, 1)))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


@dataclass
class PhysicsClassifier:
    names: list[str]
    config: ClassifierConfig
    k: int = 5

    def fit(self, X: ArrayLike, y: ArrayLike, groups: ArrayLike | None = None) -> PhysicsClassifier:
        X, y = np.asarray(X, float), np.asarray(y, int)
        if X.shape[0] != y.size or X.shape[1] != len(self.names):
            raise ValueError("X must be (n, features) with one grade per row")
        cfg = self.config
        groups = np.arange(y.size) if groups is None else np.asarray(groups)
        fold = grouped_folds(y, groups, cfg.folds, cfg.seed)
        cv = {}
        oof = {}
        for l2 in cfg.l2_grid:
            z = np.zeros((y.size, self.k))
            for f in range(cfg.folds):
                tr, te = fold != f, fold == f
                st = Standardiser().fit(X[tr], self.names, cfg)
                z[te] = logits(st.transform(X[te]), fit_softmax(st.transform(X[tr]), y[tr], l2, self.k))
            p = _softmax(z)
            cv[l2] = float(-np.mean(np.log(np.clip(p[np.arange(y.size), y], 1e-12, 1))))
            oof[l2] = z
        self.l2 = min(cv, key=cv.get)
        self.cv_logloss = cv
        self.temperature = fit_temperature(oof[self.l2], y)
        self.oof_probs = _softmax(oof[self.l2] / self.temperature)
        self.oof_fold = fold
        self.std = Standardiser().fit(X, self.names, cfg)
        self.W = fit_softmax(self.std.transform(X), y, self.l2, self.k)
        self.n_train = int(y.size)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        return _softmax(logits(self.std.transform(np.asarray(X, float)), self.W) / self.temperature)

    def coefficients(self) -> dict[str, list[float]]:
        """Standardised coefficient of each input column for each grade (bias excluded)."""
        return {c: self.W[1 + i].tolist() for i, c in enumerate(self.std.columns)}

    def summary(self) -> dict:
        return {"l2": self.l2, "cv_logloss": {str(k): v for k, v in self.cv_logloss.items()},
                "temperature": self.temperature, "n_train": self.n_train, "inputs": self.std.columns,
                "config": self.config.to_dict()}
