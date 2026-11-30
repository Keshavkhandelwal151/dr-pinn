"""Milestone 14a: physics features for every APTOS and IDRiD grading photo of the M6 split.

For each photo, exactly as the dashboard does (api.service): rescale so the
field of view is 540 px across -> U-Net vessel / artery / vein maps (M5 model)
-> optic disc estimated (no annotations, the same rule for every set) ->
artery and vein graphs -> 1D flow with Monte Carlo boundary conditions ->
one row of geometry + hemodynamic features (drpinn.fusion.features).

The DR grade is copied into the row for M14b but never used here. Sets come
from the same manifest rules as M6 (scripts/m6_triage.make_sets); M14b checks
them against the M6 predictions before using anything.

Long run (about 2-4 s per photo on Colab, ~3,900 photos): rows are appended to
reports/m14_features/m14_features.csv as they finish, so a stopped run resumes
where it stopped. The settings are saved next to it; a run with different
settings refuses to mix rows (use --restart to start over).

Usage:
  python scripts/m14_physics_features.py --data-dir data --model checkpoints/m5_full/final.pt
  python scripts/m14_physics_features.py --synthetic /tmp/fake_m14f --out /tmp/m14f   # software check only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drpinn import __version__  # noqa: E402
from drpinn.fusion.features import FEATURES, QC_COLUMNS, FeatureConfig, features_job  # noqa: E402
from drpinn.uncertainty.montecarlo import MCConfig  # noqa: E402

META = ("key", "set", "dataset", "image_id", "dr_grade", "dup_group", "status", "error", "seconds")
COLUMNS = (*META, *QC_COLUMNS, *FEATURES)
SET_ORDER = ("train", "val", "test_internal", "external_idrid_test", "external_idrid_train")
WORK_FOV_PX = 540
FINAL = ("ok", "no_physics", "failed")


# ----------------------------------------------------------------------------- inputs

def _m6():
    spec = importlib.util.spec_from_file_location("m6_triage", ROOT / "scripts" / "m6_triage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def manifest_rows(data_dir: Path) -> tuple[list[dict], dict]:
    """Rows (with set names) of the M6 split: same manifest filters and duplicate rule as M6."""
    m6 = _m6()
    sets, info = m6.make_sets(m6.read_manifest(data_dir))
    rows = [{**r, "set": name, "key": m6._key(r)} for name in SET_ORDER for r in sets.get(name, [])]
    return rows, {**info, "manifest_sha": m6.manifest_sha(data_dir), "set_sizes": {k: len(v) for k, v in sets.items()}}


def to_working_scale(rgb: np.ndarray):
    """(rgb_w, fov_w, scale): the dashboard's rule (api.service.Analyser._analyse)."""
    from drpinn.api.service import _resize
    from drpinn.segmentation.preprocess import estimate_fov
    from drpinn.triage.data import limit_side

    h, w = rgb.shape[:2]
    small = limit_side(rgb)
    fov_small = estimate_fov(small)
    if fov_small.sum() < 100:
        raise ValueError("no field of view found")
    fov_d_full = 2 * np.sqrt(fov_small.sum() / np.pi) * (w / small.shape[1])
    scale = WORK_FOV_PX / fov_d_full
    rgb_w = _resize(rgb, scale)
    return rgb_w, estimate_fov(rgb_w), scale


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------- bookkeeping

def finished_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {r["key"] for r in csv.DictReader(f) if r.get("status") in FINAL}


def check_settings(out_dir: Path, settings: dict, restart: bool) -> None:
    """Refuse to append rows made with different settings (the features would not be comparable)."""
    meta_path, csv_path = out_dir / "m14_features_settings.json", out_dir / "m14_features.csv"
    if restart:
        for p in (csv_path, meta_path):
            if p.exists():
                p.replace(p.with_name(p.name + f".old{int(time.time())}"))
    if csv_path.exists() and csv_path.stat().st_size:
        with open(csv_path, newline="") as f:
            header = next(csv.reader(f), [])
        if tuple(header) != COLUMNS:
            raise RuntimeError(f"{csv_path} has other columns (made by another code version). Run with --restart to "
                               "start over (the old file is kept as .old...), or use another --out.")
    if meta_path.exists() and csv_path.exists():
        old = json.loads(meta_path.read_text())
        keys = ("model_sha", "feature_config", "features", "manifest_sha", "work_fov_px")
        changed = [k for k in keys if old.get(k) != settings.get(k)]
        if changed:
            raise RuntimeError(f"{csv_path} was made with different settings ({', '.join(changed)}). Run with "
                               "--restart to start over (the old file is kept as .old...), or use another --out.")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(settings, indent=2))


class RowWriter:
    def __init__(self, path: Path):
        new = not path.exists() or path.stat().st_size == 0
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            self.w.writeheader()

    def write(self, row: dict) -> None:
        self.w.writerow({k: _fmt(row.get(k, "")) for k in COLUMNS})
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def _fmt(v):
    if isinstance(v, float):
        return "" if not math.isfinite(v) else f"{v:.6g}"
    return v


# ----------------------------------------------------------------------------- run

def run(rows: list[dict], load_eye, out_dir: Path, cfg: FeatureConfig, settings: dict, workers: int = 2,
        limit: int | None = None, restart: bool = False) -> dict:
    """`load_eye(row)` -> (rgb_w, fov_w, prob) at the working scale (U-Net in real runs)."""
    out_dir = Path(out_dir)
    check_settings(out_dir, settings, restart)
    csv_path = out_dir / "m14_features.csv"
    done = finished_keys(csv_path)
    todo = [r for r in rows if r["key"] not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"{len(rows)} photos in the M6 split; {len(done)} already done; {len(todo)} to do now "
          f"({workers} worker process{'es' if workers != 1 else ''})", flush=True)
    writer = RowWriter(csv_path)
    meta_of = {r["key"]: r for r in todo}
    counts = {s: 0 for s in FINAL}
    t0, n_done = time.perf_counter(), 0

    def finish(res: dict) -> None:
        nonlocal n_done
        r = meta_of[res["key"]]
        writer.write({**{k: r.get(k, "") for k in META}, **res, "set": r["set"], "dr_grade": r["dr_grade"]})
        counts[res["status"]] = counts.get(res["status"], 0) + 1
        n_done += 1
        if n_done % 25 == 0 or n_done == len(todo):
            rate = (time.perf_counter() - t0) / n_done
            print(f"  {n_done}/{len(todo)}  {counts}  {rate:.1f} s/photo, about "
                  f"{rate * (len(todo) - n_done) / 60:.0f} min left", flush=True)

    def payload(r):
        try:
            rgb_w, fov_w, prob = load_eye(r)
        except Exception as exc:
            return {"key": r["key"], "status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]}
        return {"key": r["key"], "rgb": rgb_w, "fov": fov_w, "prob": np.asarray(prob, np.float16), "cfg": cfg}

    try:
        if workers <= 0:
            for r in todo:
                p = payload(r)
                finish(features_job(p) if "rgb" in p else p)
        else:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                pending = set()
                for r in todo:
                    p = payload(r)
                    if "rgb" not in p:
                        finish(p)
                        continue
                    pending.add(pool.submit(features_job, p))
                    if len(pending) >= 2 * workers:
                        fin, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for fu in fin:
                            finish(fu.result())
                for fu in pending:
                    finish(fu.result())
    finally:
        writer.close()
    with open(csv_path, newline="") as f:
        all_rows = list(csv.DictReader(f))
    summary = {s: {st: sum(1 for x in all_rows if x["set"] == s and x["status"] == st) for st in FINAL}
               for s in SET_ORDER if any(x["set"] == s for x in all_rows)}
    remaining = len(rows) - len({x["key"] for x in all_rows if x["status"] in FINAL})
    status = {"complete": remaining == 0, "remaining": remaining, "by_set": summary,
              "seconds_this_run": round(time.perf_counter() - t0, 1)}
    (out_dir / "m14_features_status.json").write_text(json.dumps(status, indent=2))
    return status


# ----------------------------------------------------------------------------- synthetic

def synthetic_rows(n: int, scenario: str, seed: int = 0, size: int = 320):
    """FAKE eyes with ground-truth A/V maps as 'probabilities' (no model). Software check only.

    'planted': each DR grade adds dark blobs that the 'segmentation' marks as vessel (as real
    haemorrhages can be), so geometry features carry grade information. 'null': no link.
    """
    from scipy import ndimage

    from drpinn.datasets.synthetic import fake_fundus_av

    rng = np.random.default_rng(seed)
    names = rng.choice(SET_ORDER, n, p=[0.55, 0.15, 0.15, 0.05, 0.10])
    grades = rng.choice(5, n, p=[0.49, 0.10, 0.27, 0.05, 0.09])
    rows = [{"key": f"FAKE_{k:05d}", "set": str(s), "dataset": "FAKE", "image_id": f"{k:05d}", "dr_grade": int(g),
             "dup_group": f"g{k}"} for k, (s, g) in enumerate(zip(names, grades, strict=True))]

    def load_eye(r):
        k, g = int(r["image_id"]), int(r["dr_grade"])
        img, v, fov, a, w = fake_fundus_av(size, 20000 + seed * 7919 + k)
        prob_v = v.astype(np.float32)
        rng_k = np.random.default_rng([seed, k])  # per eye: a resumed run draws the same eyes
        if scenario == "planted" and g > 0:
            blobs = np.zeros_like(fov)
            for _ in range(4 * g):
                rr, cc = rng_k.integers(size // 5, 4 * size // 5, 2)
                blobs[rr, cc] = True
            blobs = ndimage.binary_dilation(blobs, iterations=2) & fov
            prob_v = np.maximum(prob_v, blobs.astype(np.float32))
            img = img.copy()
            img[blobs] = (img[blobs] * 0.5).astype(np.uint8)
        return img, fov, np.stack([prob_v, a, w]).astype(np.float32)

    return rows, load_eye


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "m5_full" / "final.pt"))
    ap.add_argument("--m5-results", default=None, help="m5_results.json of that model (default: guessed)")
    ap.add_argument("--out", default=str(ROOT / "reports" / "m14_features"))
    ap.add_argument("--sets", default=",".join(SET_ORDER))
    ap.add_argument("--av-method", choices=["vote", "threshold"], default="vote")
    ap.add_argument("--mc-samples", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--limit", type=int, default=None, help="only this many photos now (trial run)")
    ap.add_argument("--restart", action="store_true", help="start over (keeps the old CSV as .old...)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--synthetic", default=None, help="FAKE eyes, no model (software check only)")
    ap.add_argument("--scenario", choices=["planted", "null"], default="planted")
    ap.add_argument("--n-synthetic", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = FeatureConfig(av_method=a.av_method, mc=MCConfig(n_samples=a.mc_samples, seed=a.seed))
    wanted = set(a.sets.split(","))
    settings = {"drpinn_version": __version__, "feature_config": json.loads(json.dumps(cfg.to_dict())),
                "features": list(FEATURES), "work_fov_px": WORK_FOV_PX}
    if a.synthetic:
        rows, load_eye = synthetic_rows(a.n_synthetic, a.scenario, a.seed)
        settings.update(synthetic=True, scenario=a.scenario, model_sha="synthetic", manifest_sha="synthetic")
        print("SYNTHETIC eyes (ground-truth maps, no model) - software check only, not results", flush=True)
    else:
        import torch

        from drpinn.segmentation.infer import predict_image
        from drpinn.segmentation.preprocess import preprocess
        from drpinn.segmentation.train import load_checkpoint

        model_path = Path(a.model)
        res_path = Path(a.m5_results) if a.m5_results else Path(
            str(model_path.parent).replace("checkpoints", "reports")) / "m5_results.json"
        if res_path.exists() and not json.loads(res_path.read_text()).get("use_av", True):
            sys.exit(f"{model_path} was trained without artery/vein labels: the physics needs the A/V model "
                     "(M5 with RITE, notebook step 12)")
        device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_checkpoint(model_path, device)
        rows, info = manifest_rows(Path(a.data_dir))
        settings.update(model=str(model_path), model_sha=_sha(model_path), m5_results=str(res_path),
                        manifest_sha=info["manifest_sha"], split=info)
        print(f"U-Net {model_path} on {device}; M6 split: {info['set_sizes']}", flush=True)

        def load_eye(r):
            from PIL import Image

            with Image.open(r["path"]) as im:
                rgb = np.asarray(im.convert("RGB"))
            rgb_w, fov_w, _ = to_working_scale(rgb)
            prob = predict_image(model, preprocess(rgb_w, fov_w), fov_w, tile=256, device=device)
            return rgb_w, fov_w, prob

    rows = [r for r in rows if r["set"] in wanted]
    status = run(rows, load_eye, Path(a.out), cfg, settings, a.workers, a.limit, a.restart)
    print(json.dumps(status, indent=2))
    if not status["complete"]:
        print(f"{status['remaining']} photos still to do: run this again to continue.")


if __name__ == "__main__":
    main()
