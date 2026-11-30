"""Training samples (DRIVE vessels + optional RITE / HRF artery/vein labels) and a patch sampler."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..datasets.drive import find_drive_samples, load_binary, load_rgb
from ..datasets.rite import decode_av, find_rite
from .preprocess import preprocess


@dataclass
class SegSample:
    image_id: str                         # DRIVE/RITE photo number, e.g. "21"; HRF: "HRF_01_dr"
    split: str                            # "train" (DRIVE training 21-40, HRF 1-10) or "test" (1-20, HRF 11-15)
    image: NDArray[np.float32]            # preprocessed (4, H, W)
    rgb: NDArray[np.uint8]
    fov: NDArray[np.bool_]
    vessel: NDArray[np.bool_]
    vessel_source: str                    # "DRIVE 1st observer" / "RITE test (DRIVE 2nd observer)"
    av_labels: NDArray[np.uint8] | None = None   # 0 bg, 1 artery, 2 vein, 3 overlap, 4 uncertain

    @property
    def has_av(self) -> bool:
        return self.av_labels is not None

    def targets(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """(target, weight), each (3, H, W): vessel / artery / vein."""
        y = np.zeros((3, *self.fov.shape), np.float32)
        w = np.zeros_like(y)
        y[0] = self.vessel
        w[0] = self.fov
        if self.av_labels is not None:
            lab = self.av_labels
            y[1] = (lab == 1) | (lab == 3)
            y[2] = (lab == 2) | (lab == 3)
            known = ((lab >= 1) & (lab <= 3)) & self.fov
            w[1] = w[2] = known
        return y, w


def _fov_from_rgb(rgb):
    from .preprocess import estimate_fov
    return estimate_fov(rgb)


def load_drive_rite(drive_dir: str | Path | None, rite_dir: str | Path | None = None) -> list[SegSample]:
    """DRIVE training photos (expert vessel masks) plus RITE A/V labels where present.

    RITE test photos (1-20) are added as split 'test' with RITE's vessel
    reference (DRIVE's second observer) and A/V labels: a held-out test set.
    """
    samples: dict[str, SegSample] = {}
    if drive_dir is not None and Path(drive_dir).exists():
        for s in find_drive_samples(drive_dir):
            if s.image_path is None:
                continue
            rgb = load_rgb(s.image_path)
            fov = load_binary(s.fov_path) if s.fov_path is not None else _fov_from_rgb(rgb)
            samples[str(int(s.image_id))] = SegSample(
                str(int(s.image_id)), "train" if int(s.image_id) >= 21 else "test", preprocess(rgb, fov), rgb,
                fov, load_binary(s.manual_path) & fov, "DRIVE 1st observer")
    if rite_dir is not None and Path(rite_dir).exists():
        for r in find_rite(rite_dir).records:
            iid = str(int(r.image_id))
            av = decode_av(load_rgb(r.extra["av"]))
            if iid in samples:
                if av.shape != samples[iid].fov.shape:
                    raise ValueError(f"RITE A/V map {iid} does not match the DRIVE image size")
                samples[iid].av_labels = av
            elif int(iid) <= 20 and r.extra.get("vessel"):
                rgb = load_rgb(r.path)
                fov = _fov_from_rgb(rgb)
                samples[iid] = SegSample(iid, "test", preprocess(rgb, fov), rgb, fov,
                                         load_binary(r.extra["vessel"]) & fov,
                                         "RITE test (DRIVE 2nd observer)", av)
    return [samples[k] for k in sorted(samples, key=int)]


def is_drive_photo(image_id: str) -> bool:
    """DRIVE/RITE photos have plain numeric ids; other sources (HRF) are prefixed."""
    return str(image_id).isdigit()


def load_hrf(hrf_dir: str | Path, work_fov_px: int = 540) -> list[SegSample]:
    """HRF photos with HRF A/V labels, rescaled so the field of view is `work_fov_px` across.

    The scale uses the same rule as inference (api.service, M14): equal-area
    diameter of the field of view. HRF is 3504 x 2336 px; at the DRIVE-like
    working scale a photo is about 580 x 390 px. Split fixed by datasets.hrf.hrf_split.
    """
    from PIL import Image

    from ..datasets.hrf import decode_hrf_av, downscale_labels, find_hrf
    from .preprocess import estimate_fov

    out = []
    for r in find_hrf(hrf_dir).records:
        if r.image is None or (r.av is None and r.vessel is None):
            continue
        rgb_full = load_rgb(r.image)
        h, w = rgb_full.shape[:2]
        if r.fov is not None:
            fov_full = load_binary(r.fov)
        else:
            small = np.asarray(Image.fromarray(rgb_full).resize((w // 4, h // 4), Image.BILINEAR))
            fov_full = np.asarray(Image.fromarray(estimate_fov(small)).resize((w, h), Image.NEAREST))
        scale = work_fov_px / (2 * np.sqrt(fov_full.sum() / np.pi))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        rgb = np.asarray(Image.fromarray(rgb_full).resize(size, Image.LANCZOS))
        fov = np.asarray(Image.fromarray(fov_full.astype(np.float32)).resize(size, Image.BOX)) >= 0.5
        if r.av is not None:
            lab_full = decode_hrf_av(load_rgb(r.av))
            if lab_full.shape != (h, w):
                raise ValueError(f"HRF A/V map {r.image_id} does not match its photo size")
            av = downscale_labels(lab_full, (size[1], size[0]))
            av[~fov] = 0
            vessel = av > 0
        else:
            av = None
            vessel = downscale_labels(load_binary(r.vessel).astype(np.uint8) * 4, (size[1], size[0])) > 0
            vessel &= fov
        out.append(SegSample(f"HRF_{r.image_id}", r.split, preprocess(rgb, fov), rgb, fov, vessel,
                             "HRF manual (A/V: Hemelings 2019)", av))
    return out


def load_segmentation_samples(drive_dir, rite_dir=None, hrf_dir=None, work_fov_px: int = 540) -> list[SegSample]:
    """DRIVE + RITE (as load_drive_rite) plus HRF-AV photos when `hrf_dir` is given."""
    samples = load_drive_rite(drive_dir, rite_dir)
    if hrf_dir is not None and Path(hrf_dir).exists():
        samples += load_hrf(hrf_dir, work_fov_px)
    return samples


def augment(x: NDArray, y: NDArray, w: NDArray, rng: np.random.Generator):
    k = int(rng.integers(4))
    x, y, w = (np.rot90(a, k, axes=(1, 2)) for a in (x, y, w))
    if rng.random() < 0.5:
        x, y, w = x[:, :, ::-1], y[:, :, ::-1], w[:, :, ::-1]
    x = x * rng.uniform(0.85, 1.15, (x.shape[0], 1, 1)) + rng.uniform(-0.15, 0.15, (x.shape[0], 1, 1))
    return (np.ascontiguousarray(a, dtype=np.float32) for a in (x, y, w))


class PatchSampler:
    """Random training patches; a share of them centred on vessel pixels."""

    def __init__(self, samples: list[SegSample], patch: int = 96, vessel_fraction: float = 0.5,
                 seed: int = 0, use_av: bool = True):
        if not samples:
            raise ValueError("no training samples")
        self.samples, self.patch, self.vessel_fraction = samples, patch, vessel_fraction
        self.rng = np.random.default_rng(seed)
        self.targets = []
        for s in samples:
            y, w = s.targets()
            if not use_av:
                w[1:] = 0
            self.targets.append((y, w))
        self.fov_idx = [np.flatnonzero(s.fov.ravel()) for s in samples]
        self.vessel_idx = [np.flatnonzero(s.vessel.ravel()) for s in samples]

    def batch(self, n: int) -> tuple[NDArray, NDArray, NDArray]:
        xs, ys, ws = [], [], []
        p, half = self.patch, self.patch // 2
        for _ in range(n):
            i = int(self.rng.integers(len(self.samples)))
            s = self.samples[i]
            h, w_ = s.fov.shape
            pool = self.vessel_idx[i] if (self.rng.random() < self.vessel_fraction and self.vessel_idx[i].size) \
                else self.fov_idx[i]
            r, c = divmod(int(pool[self.rng.integers(pool.size)]), w_)
            r0 = int(np.clip(r - half, 0, max(0, h - p)))
            c0 = int(np.clip(c - half, 0, max(0, w_ - p)))
            y, wt = self.targets[i]
            sl = (slice(None), slice(r0, r0 + p), slice(c0, c0 + p))
            x, yy, ww = augment(s.image[sl], y[sl], wt[sl], self.rng)
            if x.shape[1:] != (p, p):  # image smaller than the patch: pad
                pad = ((0, 0), (0, p - x.shape[1]), (0, p - x.shape[2]))
                x, yy, ww = np.pad(x, pad), np.pad(yy, pad), np.pad(ww, pad)
            xs.append(x)
            ys.append(yy)
            ws.append(ww)
        return np.stack(xs), np.stack(ys), np.stack(ws)


def photo_number(image_id: str) -> int:
    m = re.match(r"\d+", str(image_id))
    if not m:
        raise ValueError(f"not a DRIVE/RITE photo id: {image_id!r}")
    return int(m.group())
