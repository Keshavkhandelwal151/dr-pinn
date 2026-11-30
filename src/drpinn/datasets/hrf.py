"""HRF (High-Resolution Fundus) photos with the HRF A/V ground truth of Hemelings et al. (2019).

HRF (FAU Erlangen; Budai et al. 2013, CC BY 4.0): 45 photos, 3504 x 2336 px,
15 healthy (h), 15 diabetic retinopathy (dr), 15 glaucoma (g). Official
download: images/<id>.JPG, manual1/<id>.tif (expert vessel mask),
mask/<id>_mask.tif (field of view). No official train/test split.

HRF A/V ground truth (github.com/rubenhx/av-segmentation, folder HRF_AV_GT,
<id>_AVmanual.png). Checked on the files (Nov 2026): pure colours only - red
artery, blue vein, green - and green marks BOTH artery-vein crossings AND
vessels the annotator could not classify (e.g. the whole optic-disc region in
01_dr, isolated segments in 10_g). Green is therefore decoded as "uncertain"
(vessel, A/V unknown), not as RITE's "overlap" (artery and vein). Cite:
Hemelings R. et al., Computerized Medical Imaging and Graphics 76:101636, 2019.

Files are matched by their HRF id (e.g. 01_dr) anywhere under the folder, so
the official layout, a flat folder and renamed copies all work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

CATEGORIES = {"h": "healthy", "dr": "diabetic retinopathy", "g": "glaucoma"}
_ID = re.compile(r"^(\d{1,2})_(dr|g|h)(?=[_.\s-]|$)", re.IGNORECASE)
TEST_NUMBERS = range(11, 16)  # our fixed split: photos 11-15 of each category = test (15), 1-10 = train (30)


@dataclass
class HrfRecord:
    image_id: str                    # e.g. "01_dr"
    category: str                    # "h", "dr" or "g"
    split: str                       # "train" or "test" (fixed: hrf_split)
    image: Path | None = None
    av: Path | None = None
    vessel: Path | None = None
    fov: Path | None = None


@dataclass
class HrfIndex:
    records: list[HrfRecord] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def hrf_split(image_id: str) -> str:
    """Fixed split (HRF has none): photos 11-15 of each category are test, 1-10 train."""
    m = _ID.match(image_id)
    if not m:
        raise ValueError(f"not an HRF photo id: {image_id!r}")
    return "test" if int(m.group(1)) in TEST_NUMBERS else "train"


def _kind(p: Path) -> str | None:
    name, parent = p.name.lower(), p.parent.name.lower()
    suffix = p.suffix.lower()
    if "avmanual" in name or (suffix == ".png" and "av" in parent):
        return "av"
    if "_mask" in name or parent == "mask":
        return "fov"
    if "manual" in parent or ("manual" in name and suffix in (".tif", ".tiff", ".png", ".gif")):
        return "vessel"
    if suffix in (".jpg", ".jpeg") or (parent == "images" and suffix in (".tif", ".tiff", ".png")):
        return "image"
    return None


def find_hrf(root: str | Path) -> HrfIndex:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"HRF folder not found: {root}")
    found: dict[str, dict[str, Path]] = {}
    idx = HrfIndex()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        m = _ID.match(p.name)
        kind = _kind(p) if m else None
        if kind is None:
            continue
        iid = f"{int(m.group(1)):02d}_{m.group(2).lower()}"
        slot = found.setdefault(iid, {})
        if kind in slot and slot[kind] != p:
            idx.problems.append(f"{iid}: two {kind} files ({slot[kind].name}, {p.name}); using the first")
            continue
        slot[kind] = p
    for iid in sorted(found):
        f = found[iid]
        rec = HrfRecord(iid, iid.split("_")[1], hrf_split(iid), f.get("image"), f.get("av"), f.get("vessel"),
                        f.get("fov"))
        if rec.image is None:
            idx.problems.append(f"{iid}: no photo (JPG) found")
        if rec.av is None:
            idx.problems.append(f"{iid}: no A/V map (<id>_AVmanual.png) found")
        idx.records.append(rec)
    return idx


def decode_hrf_av(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """HRF A/V map -> labels 0 background, 1 artery, 2 vein, 4 uncertain (green and any other vessel colour).

    Same label codes as datasets.rite.decode_av; HRF never yields 3 (overlap),
    because its green also covers unclassified vessels.
    """
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError("A/V map must be an RGB image")
    r, g, b = (a[..., k] > 127 for k in range(3))
    out = np.zeros(a.shape[:2], np.uint8)
    out[r | g | b] = 4
    out[r & ~g & ~b] = 1
    out[b & ~r & ~g] = 2
    return out


def downscale_labels(labels: NDArray[np.uint8], shape: tuple[int, int], vessel_threshold: float = 0.25
                     ) -> NDArray[np.uint8]:
    """Area-based downscaling of an A/V label map to `shape` (rows, cols).

    A working pixel is vessel if >= `vessel_threshold` of the full-resolution
    pixels under it are vessel; it is artery (vein) if arteries (veins) are > 2/3
    of those vessel pixels, else uncertain. Threshold 0.25 was chosen on the HRF
    A/V maps (01_dr, 05_h, 10_g at a 540 px field of view): it keeps the tree
    connected (largest piece >= 96 % of vessel pixels, as at full resolution);
    0.5 broke 10_g from 51 pieces into ~600. It uses labels only, never the photos.
    """
    from PIL import Image

    h, w = shape

    def frac(mask):
        im = Image.fromarray(mask.astype(np.float32))
        return np.asarray(im.resize((w, h), Image.BOX), np.float32)

    lab = np.asarray(labels)
    vessel = frac(lab > 0)
    art, vein = frac(lab == 1), frac(lab == 2)
    out = np.zeros((h, w), np.uint8)
    is_v = vessel >= vessel_threshold
    denom = np.maximum(vessel, 1e-6)
    out[is_v] = 4
    out[is_v & (art / denom > 2 / 3)] = 1
    out[is_v & (vein / denom > 2 / 3)] = 2
    return out


def cite() -> str:
    return ("Budai A, Bock R, Maier A, Hornegger J, Michelson G. Robust vessel segmentation in fundus images. "
            "Int J Biomed Imaging 2013:154860. A/V labels: Hemelings R, Elen B, Stalmans I, Van Keer K, "
            "De Boever P, Blaschko MB. Artery-vein segmentation in fundus images using a fully convolutional "
            "network. Comput Med Imaging Graph 2019;76:101636.")
