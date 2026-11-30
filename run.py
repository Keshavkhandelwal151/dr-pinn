"""Start the DR-PINN website on Windows, macOS or Linux.

    python run.py                          first run: makes .venv, installs packages, gets the models
    python run.py --models PATH            use a local folder or .zip with checkpoints/ and reports/
    python run.py --port 8080 --no-browser
    python run.py --data ~/Downloads/dr-data/data   browse your own datasets (needs splits/manifest.csv)

The trained models are not stored in git. If checkpoints/ is missing, run.py downloads
drpinn-models.zip from the GitHub release named in MODELS_URL (or the DRPINN_MODELS_URL
environment variable). Research prototype, not a medical device.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_URL = os.environ.get(
    "DRPINN_MODELS_URL",
    "https://github.com/HarryXengit09/dr-pinn/releases/download/models-v1/drpinn-models.zip")
NEEDED = ["checkpoints/m5_full/final.pt", "reports/m5_full/m5_results.json",
          "checkpoints/m6_full/best.pt", "reports/m6_full/m6_results.json"]
OPTIONAL = ["checkpoints/m6_m15/best.pt", "reports/m6_m15/m6_results.json"]
SAMPLES = ROOT / "src/drpinn/api/static/samples"


def venv_python() -> Path:
    return ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_env() -> None:
    py = venv_python()
    if py.exists():
        return
    print("== Making a Python environment in .venv (first run only)")
    venv.EnvBuilder(with_pip=True).create(ROOT / ".venv")
    pip = [str(py), "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.check_call(pip + ["--upgrade", "pip", "-q"])
    print("== Installing PyTorch (large download, a few minutes)")
    torch = ["torch", "torchvision"]
    if sys.platform.startswith("linux"):  # CPU build: much smaller than the CUDA one
        torch += ["--index-url", "https://download.pytorch.org/whl/cpu"]
    subprocess.check_call(pip + torch + ["-q"])
    print("== Installing the other packages")
    subprocess.check_call(pip + ["-r", str(ROOT / "requirements.txt"), "-q"])


def unpack_models(src: Path) -> None:
    """src: a folder or a .zip that holds checkpoints/, reports/ and optionally sample_photos/."""
    if src.is_dir():
        for name in ("checkpoints", "reports", "sample_photos"):
            if (src / name).exists():
                shutil.copytree(src / name, ROOT / name, dirs_exist_ok=True)
        return
    with zipfile.ZipFile(src) as z:
        for m in z.infolist():
            parts = Path(m.filename).parts
            # accept files at the top level or inside one wrapping folder (e.g. drpinn-models/)
            for i, p in enumerate(parts[:2]):
                if p in ("checkpoints", "reports", "sample_photos"):
                    rel = Path(*parts[i:])
                    break
            else:
                continue
            if m.is_dir() or ".." in rel.parts:
                continue
            dest = ROOT / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as fin, open(dest, "wb") as fout:
                shutil.copyfileobj(fin, fout)


def ensure_models(models: str | None) -> None:
    if models:
        print(f"== Copying models from {models}")
        unpack_models(Path(models).expanduser())
    elif not all((ROOT / f).exists() for f in NEEDED):
        dest = ROOT / "drpinn-models.zip"
        if not dest.exists():
            print(f"== Downloading the trained models\n   {MODELS_URL}")
            try:
                urllib.request.urlretrieve(MODELS_URL, dest)
            except Exception as exc:  # noqa: BLE001 - tell the user what to do instead
                dest.unlink(missing_ok=True)
                print(f"   download failed ({exc}).\n   Download drpinn-models.zip from the project's GitHub "
                      "Releases page and run:  python run.py --models drpinn-models.zip")
        if dest.exists():
            unpack_models(dest)
    for f in NEEDED + OPTIONAL:
        state = "ok" if (ROOT / f).exists() else ("MISSING" if f in NEEDED else "missing (optional: M15 model)")
        print(f"   {state:8s} {f}")


def ensure_samples() -> None:
    src = ROOT / "sample_photos"
    if not src.is_dir():
        return
    grades = {}
    if (src / "grades.csv").exists():
        for line in (src / "grades.csv").read_text().splitlines():
            name, _, g = line.partition(",")
            if g.strip().isdigit():
                grades[name.strip()] = int(g)
    items = []
    for f in sorted(src.glob("*")):
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
            shutil.copy2(f, SAMPLES / f.name)
            g = grades.get(f.stem)
            items.append({"file": f.name, "title": f.stem.replace("_", " "), "true_grade": g,
                          "source": "IDRiD official test photo" if g is not None else "photo"})
    items.sort(key=lambda x: (x["true_grade"] is None, x["true_grade"] or 0))
    (SAMPLES / "samples.json").write_text(json.dumps(items, indent=1))
    print(f"== {len(items)} sample photo(s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="folder or .zip with checkpoints/ and reports/")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--data", help="your datasets folder (with splits/manifest.csv), to browse them in the website")
    a = ap.parse_args()
    if sys.version_info < (3, 10):
        sys.exit(f"Python 3.10 or newer is needed (this is {sys.version.split()[0]}).")
    os.chdir(ROOT)
    ensure_env()
    ensure_models(a.models)
    ensure_samples()
    url = f"http://{a.host}:{a.port}/"
    print(f"== Starting the website: {url}   (press Ctrl+C to stop)")
    if not a.no_browser:
        def opener():
            for _ in range(60):  # open the browser once the server answers
                try:
                    urllib.request.urlopen(url + "api/samples", timeout=1)
                    webbrowser.open(url)
                    return
                except Exception:  # noqa: BLE001
                    time.sleep(1)
        threading.Thread(target=opener, daemon=True).start()
    try:
        cmd = [str(venv_python()), "scripts/m9_serve.py", "--project", ".", "--host", a.host, "--port", str(a.port)]
        if a.data:
            cmd += ["--data-dir", str(Path(a.data).expanduser().resolve())]
        subprocess.call(cmd)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
