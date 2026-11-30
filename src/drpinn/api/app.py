"""FastAPI app: GET / (website), GET /classic (original dashboard), GET /api/health, POST /api/analyse,
GET /api/metrics (real evaluation numbers), GET /api/samples, POST /api/simulate.

Run:  python scripts/m9_serve.py --project .      (or notebook step 16 on Colab)
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import DISCLAIMER, __version__
from .datasets_browser import DatasetBrowser
from .metrics import all_metrics
from .service import Analyser, ServiceConfig

STATIC = Path(__file__).parent / "static"
MIN_SIDE = 128


class SimulationRequest(BaseModel):
    stenosis_pct: float = Field(default=50.0, ge=0.0, le=95.0)
    map_mmhg: float = Field(default=93.0, ge=50.0, le=160.0)
    iop_mmhg: float = Field(default=15.0, ge=5.0, le=45.0)
    target_edge: int = Field(default=2, ge=0, le=30)


def simulate(req: SimulationRequest) -> dict:
    """What-if: narrow one segment of a synthetic Murray tree and solve the flow network before and after.

    Synthetic network and illustrative pressures (inlet = 0.45 x MAP, outlet = IOP): a teaching tool,
    not a patient-specific prediction."""
    from ..hemodynamics import BoundaryConditions, murray_tree, solve_network
    from ..hemodynamics.units import m3_s_to_ul_per_min, mmhg_to_pa

    opp = (2.0 / 3.0) * req.map_mmhg - req.iop_mmhg
    p_in, p_out = max(10.0, 0.45 * req.map_mmhg), max(5.0, req.iop_mmhg)
    if p_in <= p_out:
        p_in = p_out + 1.0
    syn = murray_tree(5, root_radius_m=60e-6, length_to_radius=20)
    mu = 3.5e-3

    def solve(tree):
        bc = BoundaryConditions.inlet_outlet_pressure(tree.inlet_nodes, mmhg_to_pa(p_in), tree.outlet_nodes,
                                                      mmhg_to_pa(p_out))
        return solve_network(tree.network, bc, mu)

    base = solve(syn)
    e = min(req.target_edge, syn.network.n_edges - 1)
    radius = syn.network.radius_m.copy()
    radius[e] *= max(0.05, 1.0 - req.stenosis_pct / 100.0)
    syn_s = type(syn)(syn.network.with_radius(radius), syn.inlet_nodes, syn.outlet_nodes, syn.edge_generation,
                      syn.parent_edge, syn.description + f" + {req.stenosis_pct:.0f}% narrowing")
    sten = solve(syn_s)
    down = syn.descendants(e)
    ratio = sten.wss_pa / np.maximum(base.wss_pa, 1e-12)
    q0, q1 = base.total_inflow_m3_s, sten.total_inflow_m3_s
    return {
        "stenosis_pct": req.stenosis_pct, "target_edge": int(e), "map_mmhg": req.map_mmhg, "iop_mmhg": req.iop_mmhg,
        "opp_mmhg": round(opp, 1), "p_in_mmhg": round(p_in, 1), "p_out_mmhg": round(p_out, 1),
        "stenosed_segment_wss_ratio": round(float(ratio[e]), 2),
        "stenosed_segment_wss_pa": round(float(sten.wss_pa[e]), 2),
        "downstream_segments": int(down.size),
        "downstream_mean_wss_ratio": round(float(ratio[down].mean()), 2) if down.size else None,
        "total_inflow_base_ul_min": round(float(m3_s_to_ul_per_min(q0)), 4),
        "total_inflow_narrowed_ul_min": round(float(m3_s_to_ul_per_min(q1)), 4),
        "inflow_reduction_pct": round(float(max(0.0, 1.0 - q1 / q0) * 100), 1),
        "n_segments": int(syn.network.n_edges),
        "note": "Synthetic Murray tree with illustrative pressures; not patient-specific.",
    }


def read_upload(data: bytes, max_bytes: int) -> np.ndarray:
    """Decoded RGB photo, or an HTTPException with a message a user can act on."""
    from PIL import Image, UnidentifiedImageError

    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > max_bytes:
        raise HTTPException(413, f"The file is larger than {max_bytes / 1e6:.0f} MB.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            rgb = np.asarray(im.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, f"Could not read the image ({type(exc).__name__}). Use a JPEG, PNG or TIFF fundus "
                                 "photo; the file may be damaged.") from None
    if min(rgb.shape[:2]) < MIN_SIDE:
        raise HTTPException(422, f"The image is {rgb.shape[1]} x {rgb.shape[0]} px; at least {MIN_SIDE} px per side "
                                 "is needed.")
    return rgb


def create_app(analyser: Analyser | None = None, config: ServiceConfig | None = None) -> FastAPI:
    app = FastAPI(title="DR-PINN research prototype", version=__version__, description=DISCLAIMER)
    config = config or (analyser.cfg if analyser else ServiceConfig())
    holder = {"analyser": analyser}

    def get() -> Analyser:
        if holder["analyser"] is None:  # load models on first use, so the app starts instantly
            holder["analyser"] = Analyser(config)
        return holder["analyser"]

    app.mount("/static", StaticFiles(directory=STATIC), name="static")  # app.js, assets/, samples/
    reports_dir = Path(config.project) / "reports"
    if reports_dir.exists():
        app.mount("/reports", StaticFiles(directory=reports_dir), name="reports")

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/classic", response_class=HTMLResponse)
    def classic_dashboard() -> str:
        return (STATIC / "index_keshav_dashboard.html").read_text(encoding="utf-8")

    @app.get("/api/metrics")
    def metrics() -> dict:
        return all_metrics(Path(config.project), config.triage_preset)

    @app.get("/api/samples")
    def samples() -> list[dict]:
        try:
            items = json.loads((STATIC / "samples" / "samples.json").read_text())
        except (OSError, ValueError):
            return []
        return [x for x in items if (STATIC / "samples" / x.get("file", "")).exists()]

    @app.post("/api/simulate")
    def simulate_route(req: SimulationRequest) -> dict:
        return simulate(req)

    browser = DatasetBrowser(config.data_root)

    @app.get("/api/datasets")
    def datasets_status() -> dict:
        return browser.status()

    @app.get("/api/datasets/photos")
    def datasets_photos(dataset: str = "", split: str = "", grade: int | None = None, offset: int = 0,
                        limit: int = 50) -> dict:
        return browser.list(dataset, split, grade, offset, limit)

    @app.get("/api/datasets/photo/{idx}")
    def datasets_photo(idx: int):
        p = browser.path(idx)
        if p is None:
            raise HTTPException(404, "No such photo in the dataset manifest, or the file is missing.")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            return FileResponse(p)
        from PIL import Image  # TIFF etc.: browsers cannot show them, so send PNG

        buf = io.BytesIO()
        with Image.open(p) as im:
            im.convert("RGB").save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png")

    @app.get("/api/datasets/info/{idx}")
    def datasets_info(idx: int) -> dict:
        it = browser.item(idx)
        if it is None:
            raise HTTPException(404, "No such photo.")
        return it

    @app.get("/api/health")
    def health() -> dict:
        return get().health()

    @app.post("/api/analyse")
    def analyse(image: UploadFile = File(...), disc_x: float | None = Form(None), disc_y: float | None = Form(None),
                disc_diameter: float | None = Form(None), mc_samples: int | None = Form(None),
                include_images: bool = Form(True)) -> JSONResponse:
        max_bytes = int(config.max_upload_mb * 1e6)
        rgb = read_upload(image.file.read(max_bytes + 1), max_bytes)
        if (disc_x is None) != (disc_y is None):
            raise HTTPException(422, "Give both disc_x and disc_y, or neither.")
        disc = None
        if disc_x is not None:
            h, w = rgb.shape[:2]
            if not (0 <= disc_x < w and 0 <= disc_y < h):
                raise HTTPException(422, f"The disc position must lie inside the {w} x {h} px photo.")
            if disc_diameter is not None and not 0 < disc_diameter < max(h, w):
                raise HTTPException(422, "disc_diameter must be a positive number of pixels.")
            disc = (disc_x, disc_y, disc_diameter)
        if mc_samples is not None and not 5 <= mc_samples <= 200:
            raise HTTPException(422, "mc_samples must be between 5 and 200.")
        return JSONResponse(get().analyse(rgb, disc, mc_samples, include_images))

    return app
