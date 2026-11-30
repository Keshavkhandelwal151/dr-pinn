"""Milestone 14: one feature vector per eye from the vessel / artery / vein maps (numpy + scipy only).

Two groups, so the M14 ablation can ask whether the flow model adds anything
beyond vessel shape:

GEOMETRY (no flow solve)    vessel density, artery share, fractal dimension of
                            the vessel map, and per tree: segment count,
                            median radius, tortuosity, branching angle, Murray
                            deviation, calibre of the widest vessels near the
                            disc (a CRAE/CRVE-like proxy) and their A/V ratio.
HEMODYNAMIC (flow solve)    per tree: median and spread of the deterministic
                            wall shear stress, share of segments the solver
                            could use, Monte Carlo rank stability, distance of
                            the high-shear segments from the disc (weighted by
                            P(top 10 % WSS)); and the artery/vein WSS ratio.

What these numbers are: WSS comes from the same 1D steady model as M7, with
the same ASSUMED boundary conditions for every eye (population priors, no
patient vitals) and an assumed disc size. Differences between eyes therefore
come from the segmented geometry and the A/V labels, filtered through the
physics; they are model-derived, not measurements. Radii are in working-scale
pixels (field of view 540 px across), i.e. relative to the field of view.

Nothing here sees the DR grade. Lesions are not masked: haemorrhages that the
U-Net calls vessel enter the features (a stated threat to validity, docs/m14_fusion.md).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..segmentation.av import av_graphs, masks_from_probabilities
from ..uncertainty.montecarlo import MCConfig, tree_risk
from ..vessel_graph import geometry_features
from ..vessel_graph.features import tortuosity

TREES = ("artery", "vein")
_GEOM_TREE = ("segments", "radius_px_median", "tortuosity_median", "tortuosity_p90", "branch_angle_median",
              "murray_deviation_median", "caliber_big6_px")
_HEMO_TREE = ("wss_median_pa", "wss_spread", "solved_share", "rank_stability", "high_shear_dist_dd")
GEOMETRY = ("vessel_density", "artery_share", "fractal_dim", *(f"{t}_{k}" for t in TREES for k in _GEOM_TREE),
            "avr_big6")
HEMODYNAMIC = (*(f"{t}_{k}" for t in TREES for k in _HEMO_TREE), "wss_av_ratio")
FEATURES = GEOMETRY + HEMODYNAMIC
FEATURE_GROUPS = {"geometry": GEOMETRY, "full": FEATURES}


@dataclass(frozen=True)
class FeatureConfig:
    threshold: float = 0.5
    av_method: str = "vote"          # segment vote (M12); "threshold" = the M7 rule
    mc: MCConfig = field(default_factory=lambda: MCConfig(n_samples=30))
    caliber_ring_dd: tuple[float, float] = (0.5, 2.0)   # disc diameters from the disc centre
    caliber_n: int = 6               # widest vessels averaged (as the "big 6" CRAE/CRVE convention)

    def to_dict(self) -> dict:
        return asdict(self)


def fractal_dimension(mask: NDArray[np.bool_], sizes=(2, 4, 8, 16, 32, 64)) -> float:
    """Box-counting dimension of a binary map (slope of log count vs log 1/box size)."""
    m = np.asarray(mask, bool)
    if m.sum() < 50:
        return float("nan")
    rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    m = m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    side = max(m.shape)
    counts, used = [], []
    for s in sizes:
        if s > side:
            break
        h, w = -(-m.shape[0] // s) * s, -(-m.shape[1] // s) * s
        p = np.zeros((h, w), bool)
        p[:m.shape[0], :m.shape[1]] = m
        counts.append(p.reshape(h // s, s, w // s, s).any(axis=(1, 3)).sum())
        used.append(s)
    if len(used) < 3:
        return float("nan")
    return float(-np.polyfit(np.log(used), np.log(counts), 1)[0])


def _midpoints(graph) -> NDArray[np.float64]:
    return np.array([np.asarray(p, float)[len(p) // 2] for p in graph.paths_rc]) if graph.n_edges else np.empty((0, 2))


def _q(a: NDArray, q: float) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def _tree_geometry(graph, disc_rc, disc_d, cfg: FeatureConfig) -> dict:
    out = {k: float("nan") for k in _GEOM_TREE}
    if graph is None or graph.n_edges == 0:
        out["segments"] = 0.0
        return out
    out["segments"] = float(graph.n_edges)
    r = np.asarray(graph.radius_px, float)
    out["radius_px_median"] = _q(r, 50)
    tort = tortuosity(graph.paths_rc)
    out["tortuosity_median"], out["tortuosity_p90"] = _q(tort, 50), _q(tort, 90)
    try:  # branching needs the tree's flow direction: inlet = node nearest the disc in each piece
        px_um = float(np.mean(cfg.mc.disc_um_range)) / disc_d
        net = graph.to_network(px_um)
        _, comp = net.connected_components()
        dist = np.linalg.norm(graph.node_rc - np.asarray(disc_rc), axis=1)
        inlets = [int(np.flatnonzero(comp == c)[np.argmin(dist[comp == c])]) for c in np.unique(comp)]
        g = geometry_features(net, inlets, edge_paths=graph.paths_xy_m(px_um))
        out["branch_angle_median"] = _q(g["branch_angle_deg"], 50)
        out["murray_deviation_median"] = _q(g["murray_deviation"], 50)
    except ValueError:
        pass
    d_dd = np.linalg.norm(_midpoints(graph) - np.asarray(disc_rc), axis=1) / disc_d
    lo, hi = cfg.caliber_ring_dd
    ring = (d_dd >= lo) & (d_dd <= hi) & np.isfinite(r)
    if ring.sum() >= 2:
        out["caliber_big6_px"] = float(np.mean(np.sort(r[ring])[::-1][:cfg.caliber_n]))
    return out


def _tree_hemodynamics(graph, risk, disc_rc, disc_d) -> dict:
    out = {k: float("nan") for k in _HEMO_TREE}
    if graph is None or graph.n_edges == 0 or risk is None:
        if graph is not None and graph.n_edges:
            out["solved_share"] = 0.0
        return out
    w = np.asarray(risk.wss_deterministic, float)
    w = w[np.isfinite(w) & (w > 0)]
    if w.size:
        med = float(np.median(w))
        out["wss_median_pa"] = med
        out["wss_spread"] = float((np.percentile(w, 90) - np.percentile(w, 10)) / med) if med > 0 else float("nan")
    out["solved_share"] = float(np.mean(risk.solved)) if risk.solved is not None else float("nan")
    out["rank_stability"] = float(risk.rank_stability)
    p_high = np.nan_to_num(risk.p_high, nan=0.0)
    if p_high.sum() > 0:  # where the high-shear segments are: P(top 10 %)-weighted mean distance from the disc
        d_dd = np.linalg.norm(_midpoints(graph) - np.asarray(disc_rc), axis=1) / disc_d
        out["high_shear_dist_dd"] = float(np.sum(p_high * d_dd) / p_high.sum())
    return out


def eye_features(prob: NDArray, fov: NDArray[np.bool_], disc_rc: tuple[float, float], disc_d: float,
                 cfg: FeatureConfig = FeatureConfig()) -> tuple[dict[str, float], dict]:
    """(features, info). `prob` is (3, H, W) vessel / artery / vein at the working scale.

    Every name in FEATURES is present; NaN where it cannot be computed (no
    artery/vein model, empty tree, nothing solvable). `info` has QC counts.
    """
    prob = np.asarray(prob, np.float32)
    fov = np.asarray(fov, bool)
    if prob.ndim != 3 or prob.shape[0] != 3 or prob.shape[1:] != fov.shape:
        raise ValueError("prob must be (3, H, W) matching the field-of-view mask")
    if not (np.isfinite(disc_d) and disc_d > 0):
        raise ValueError("optic-disc diameter must be > 0")
    vessel, artery, vein = masks_from_probabilities(prob, cfg.threshold, cfg.av_method)
    vessel, artery, vein = vessel & fov, artery & fov, vein & fov
    f = {k: float("nan") for k in FEATURES}
    f["vessel_density"] = float(vessel[fov].mean()) if fov.any() else float("nan")
    a_px, v_px = float(artery.sum()), float(vein.sum())
    f["artery_share"] = a_px / (a_px + v_px) if a_px + v_px > 0 else float("nan")
    f["fractal_dim"] = fractal_dimension(vessel)
    graphs = av_graphs(vessel, artery, vein, fov=fov, vessel_prob=prob[0])
    info = {"fov_px": int(fov.sum()), "disc_d_px": float(disc_d),
            **{f"graph_{k}": v for k, v in graphs.summary().items()}}
    for t, g in (("artery", graphs.artery), ("vein", graphs.vein)):
        for k, v in _tree_geometry(g, disc_rc, disc_d, cfg).items():
            f[f"{t}_{k}"] = v
        risk = tree_risk(g, disc_rc, disc_d, t, cfg.mc) if g is not None and g.n_edges else None
        for k, v in _tree_hemodynamics(g, risk, disc_rc, disc_d).items():
            f[f"{t}_{k}"] = v
    if f["vein_caliber_big6_px"] > 0:
        f["avr_big6"] = f["artery_caliber_big6_px"] / f["vein_caliber_big6_px"]
    if f["vein_wss_median_pa"] > 0:
        f["wss_av_ratio"] = f["artery_wss_median_pa"] / f["vein_wss_median_pa"]
    info["features_missing"] = int(sum(not np.isfinite(v) for v in f.values()))
    return f, info


QC_COLUMNS = ("fov_px", "disc_row", "disc_col", "disc_d_px", "graph_combined_segments", "graph_artery_segments",
              "graph_vein_segments", "features_missing", "oversize_segment_warnings")


def features_job(payload: dict) -> dict:
    """One eye, for a worker process: disc estimate + eye_features. Never raises; errors go in the row.

    payload: key, rgb (H, W, 3 uint8, working scale), fov (H, W bool), prob ((3, H, W) float16/32), cfg.
    The disc is estimated exactly as in the dashboard (api.disc.estimate_disc: brightest + most
    vessel-dense region, diameter = 0.16 x field of view).
    """
    import time
    import warnings

    from ..api.disc import estimate_disc

    t0 = time.perf_counter()
    row = {"key": payload["key"], "status": "ok", "error": ""}
    try:
        prob = np.asarray(payload["prob"], np.float32)
        (dr, dc), dd = estimate_disc(payload["rgb"], payload["fov"], prob[0])
        # Blobs the U-Net calls vessel (e.g. at the disc rim) trip the units sanity check of the flow network
        # thousands of times over a run; count them as a QC number instead of flooding the output.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            f, info = eye_features(prob, payload["fov"], (dr, dc), dd, payload["cfg"])
        info.update(disc_row=dr, disc_col=dc,
                    oversize_segment_warnings=sum("segment radius > 1 mm" in str(w.message) for w in caught))
        row.update({k: info.get(k, float("nan")) for k in QC_COLUMNS}, **f)
        if all(not np.isfinite(f[k]) for k in HEMODYNAMIC):
            row["status"] = "no_physics"
    except Exception as exc:  # one bad photo must not stop a multi-hour run
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:300])
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row
