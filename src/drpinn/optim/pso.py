"""Particle swarm optimisation (PSO), numpy only. Maximises a function inside a box.

Global-best PSO (Kennedy & Eberhart 1995) with the constriction-equivalent
coefficients of Clerc & Kennedy (2002): inertia 0.7298, cognitive and social
weights 1.49618. Each particle i keeps a position x_i, a velocity v_i and its
own best position p_i; the swarm keeps the best position g found by anyone:

    v_i <- w v_i + c1 r1 (p_i - x_i) + c2 r2 (g - x_i)      r1, r2 ~ U(0, 1) per dimension
    x_i <- x_i + v_i

Velocities are limited to a share of each dimension's range; a particle that
leaves the box is put back on its edge and stops in that dimension.

PSO needs only function values, no gradients, so it works on step-shaped
objectives such as accuracy or F1 of a decision rule, which gradient methods
cannot optimise. With `x0` (e.g. "change nothing") as one of the starting
particles, the result is never worse than `x0` on the function it optimises.
Runs are reproducible: the same seed gives the same result.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class PSOConfig:
    particles: int = 30
    iterations: int = 150
    inertia: float = 0.7298       # Clerc & Kennedy (2002)
    cognitive: float = 1.49618    # pull towards the particle's own best
    social: float = 1.49618       # pull towards the swarm's best
    max_velocity: float = 0.2     # share of each dimension's range
    patience: int | None = 40     # stop when the swarm's best has not improved for this many iterations
    seed: int = 0

    def __post_init__(self):
        if self.particles < 2 or self.iterations < 1:
            raise ValueError("need at least 2 particles and 1 iteration")
        if not 0 < self.max_velocity <= 1:
            raise ValueError("max_velocity must be in (0, 1]")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PSOResult:
    x: NDArray[np.float64]           # best position found
    value: float                     # function value there
    history: list[float] = field(default_factory=list)  # swarm best after initialisation and each iteration
    evaluations: int = 0
    iterations: int = 0
    stopped_early: bool = False

    def to_dict(self) -> dict:
        return {"x": self.x.tolist(), "value": self.value, "history": self.history,
                "evaluations": self.evaluations, "iterations": self.iterations, "stopped_early": self.stopped_early}


def particle_swarm(fn: Callable[[NDArray[np.float64]], float], lower: ArrayLike, upper: ArrayLike,
                   config: PSOConfig = PSOConfig(), x0: ArrayLike | None = None) -> PSOResult:
    """Maximise `fn` over the box lower <= x <= upper. NaN values count as -inf."""
    lo, hi = np.atleast_1d(np.asarray(lower, float)), np.atleast_1d(np.asarray(upper, float))
    if lo.shape != hi.shape or lo.ndim != 1 or not np.all(hi > lo):
        raise ValueError("lower and upper must be 1-D arrays of the same length with upper > lower")
    rng = np.random.default_rng(config.seed)
    n, d = config.particles, lo.size
    vmax = config.max_velocity * (hi - lo)

    def f(x: NDArray) -> float:
        v = float(fn(x.copy()))
        return v if np.isfinite(v) else -np.inf

    pos = rng.uniform(lo, hi, (n, d))
    if x0 is not None:
        pos[0] = np.clip(np.asarray(x0, float), lo, hi)
    vel = rng.uniform(-vmax, vmax, (n, d))
    val = np.array([f(p) for p in pos])
    best_pos, best_val = pos.copy(), val.copy()
    g = int(np.argmax(best_val))
    g_pos, g_val = best_pos[g].copy(), float(best_val[g])
    history, evaluations, stall, it = [g_val], n, 0, 0
    for it in range(1, config.iterations + 1):
        r1, r2 = rng.random((n, d)), rng.random((n, d))
        vel = (config.inertia * vel + config.cognitive * r1 * (best_pos - pos)
               + config.social * r2 * (g_pos - pos))
        vel = np.clip(vel, -vmax, vmax)
        pos = pos + vel
        outside = (pos < lo) | (pos > hi)
        pos = np.clip(pos, lo, hi)
        vel[outside] = 0.0
        val = np.array([f(p) for p in pos])
        evaluations += n
        better = val > best_val
        best_pos[better], best_val[better] = pos[better], val[better]
        g = int(np.argmax(best_val))
        if best_val[g] > g_val:
            g_pos, g_val, stall = best_pos[g].copy(), float(best_val[g]), 0
        else:
            stall += 1
        history.append(g_val)
        if config.patience is not None and stall >= config.patience:
            return PSOResult(g_pos, g_val, history, evaluations, it, True)
    return PSOResult(g_pos, g_val, history, evaluations, it, False)
