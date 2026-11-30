"""Clinical Risk & Explainability ASGI Server (Starlette + Uvicorn).

Serves:
  - GET  /api/health          -> Server & model readiness status
  - GET  /api/overview        -> Full benchmark metrics, CIs, ROC/PR curves, leakage & fairness slices
  - GET  /api/patients        -> All 275 MIMIC-IV admissions with OOF risk scores, IG, Stage α_t & TreeSHAP
  - POST /api/simulate        -> Real-time PyTorch StageAwareRetainNet + XGBoost counterfactual simulator
  - GET  /*                   -> Production React + Vite SPA bundle from frontend/dist (if built)

Run locally:
    .venv\\Scripts\\python.exe api_server.py
Then open: http://localhost:8000
"""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import CHECKPOINTS_DIR, OUTPUT_DIR, PROJECT_ROOT
from src.data_loader import load_longitudinal_cohort
from src.explainability import (
    compute_integrated_gradients,
    compute_xgboost_shap,
    decode_patient_ig_drivers,
)
from src.models.sequential_dl import StageAwareRetainNet, predict_sequential_proba


FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

_STATE: Dict[str, Any] = {}


def _ensure_loaded() -> Dict[str, Any]:
    if _STATE:
        return _STATE

    bench_path = OUTPUT_DIR / "benchmark_results.json"
    preds_path = OUTPUT_DIR / "patient_predictions.json"
    ckpt_pt = CHECKPOINTS_DIR / "stage_retain_net.pt"
    pkl_path = CHECKPOINTS_DIR / "tabular_and_preprocessor.pkl"

    if not bench_path.exists() or not preds_path.exists():
        raise RuntimeError("Missing outputs/*.json. Run `python run_pipeline.py` first.")

    with open(bench_path, "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(preds_path, "r", encoding="utf-8") as f:
        patients = json.load(f)

    sim_bundle = None
    if ckpt_pt.exists() and pkl_path.exists():
        with open(pkl_path, "rb") as f:
            bundle = pickle.load(f)
        samples = bundle["samples"] if "samples" in bundle else load_longitudinal_cohort()[0]
        prep = bundle["preprocessor"]
        Xs_probe, Xst_probe, _ = prep.transform_sequential([samples[0]])
        model = StageAwareRetainNet(
            seq_input_dim=Xs_probe.shape[-1],
            static_input_dim=Xst_probe.shape[-1],
        )
        model.load_state_dict(torch.load(ckpt_pt, map_location="cpu", weights_only=True))
        model.eval()
        sim_bundle = {
            "samples": samples,
            "preprocessor": prep,
            "retain_model": model,
            "xgb_model": bundle["xgb_model"],
            "lr_model": bundle["lr_model"],
        }

    _STATE["bench"] = bench
    _STATE["patients"] = patients
    _STATE["sim"] = sim_bundle
    return _STATE


async def health_endpoint(request: Request) -> JSONResponse:
    state = _ensure_loaded()
    return JSONResponse({
        "status": "ok",
        "patients_loaded": len(state["patients"]),
        "simulator_ready": state["sim"] is not None,
    })


async def overview_endpoint(request: Request) -> JSONResponse:
    state = _ensure_loaded()
    return JSONResponse(state["bench"])


async def patients_endpoint(request: Request) -> JSONResponse:
    state = _ensure_loaded()
    return JSONResponse(state["patients"])


async def simulate_endpoint(request: Request) -> JSONResponse:
    state = _ensure_loaded()
    sim = state["sim"]
    if sim is None:
        return JSONResponse({"error": "Model checkpoints unavailable."}, status_code=503)

    try:
        body = await request.json()
        idx = int(body.get("index", 0))
        overrides = body.get("overrides", {})
    except Exception as exc:
        return JSONResponse({"error": f"Invalid JSON payload: {exc}"}, status_code=400)

    samples = sim["samples"]
    if idx < 0 or idx >= len(samples):
        return JSONResponse({"error": "Patient admission index out of range."}, status_code=404)

    prep = sim["preprocessor"]
    retain_model = sim["retain_model"]
    xgb_model = sim["xgb_model"]
    lr_model = sim["lr_model"]

    orig_sample = samples[idx]
    Xs_orig, Xst_orig, _ = prep.transform_sequential([orig_sample])
    Xt_orig_imp, Xt_orig_sc, _ = prep.transform_tabular([orig_sample])

    orig_dl_prob_arr, _ = predict_sequential_proba(retain_model, Xs_orig, Xst_orig)
    orig_dl_prob = float(orig_dl_prob_arr[0])
    orig_xgb_prob = float(xgb_model.predict_proba(Xt_orig_imp)[0, 1])
    orig_lr_prob = float(lr_model.predict_proba(Xt_orig_sc)[0, 1])

    # Apply clinical counterfactual interventions to the final two 6-hour stages (36-48h)
    mod_sample = copy.deepcopy(orig_sample)
    # Index mapping into CORE_LAB_ITEMS:
    # 0: Lactate, 1: Arterial pH, 2: Anion Gap, 4: Creatinine, 5: BUN, 14: Platelets, 19: Bilirubin,
    # 20: Heart Rate, 21: MAP, 23: SpO2, 25: GCS Motor
    param_to_lab_idx = {
        "lactate": 0,
        "ph": 1,
        "anion_gap": 2,
        "creatinine": 4,
        "bun": 5,
        "platelets": 14,
        "bilirubin": 19,
        "heart_rate": 20,
        "map": 21,
        "spo2": 23,
        "gcs_motor": 25,
    }
    for key, l_idx in param_to_lab_idx.items():
        if key in overrides and overrides[key] is not None:
            mod_sample.seq_lab_values[-2:, l_idx] = float(overrides[key])
            mod_sample.seq_lab_masks[-2:, l_idx] = 1.0

    if "vasopressor" in overrides and overrides["vasopressor"] is not None:
        if bool(overrides["vasopressor"]):
            mod_sample.seq_rx_flags[-2:, 0] = 1.0
        else:
            mod_sample.seq_rx_flags[:, 0] = 0.0

    Xs_mod, Xst_mod, _ = prep.transform_sequential([mod_sample])
    Xt_mod_imp, Xt_mod_sc, _ = prep.transform_tabular([mod_sample])

    new_dl_prob_arr, new_attn_arr = predict_sequential_proba(retain_model, Xs_mod, Xst_mod)
    new_dl_prob = float(new_dl_prob_arr[0])
    new_xgb_prob = float(xgb_model.predict_proba(Xt_mod_imp)[0, 1])
    new_lr_prob = float(lr_model.predict_proba(Xt_mod_sc)[0, 1])

    ig_res = compute_integrated_gradients(retain_model, Xs_mod[0], Xst_mod[0], steps=30)
    ig_drivers = decode_patient_ig_drivers(mod_sample, ig_res, top_k=10)
    _, _, _, shap_top = compute_xgboost_shap(xgb_model, Xt_mod_imp, top_k=10)

    return JSONResponse({
        "index": idx,
        "original": {
            "retain": round(orig_dl_prob, 4),
            "xgboost": round(orig_xgb_prob, 4),
            "logreg": round(orig_lr_prob, 4),
        },
        "simulated": {
            "retain": round(new_dl_prob, 4),
            "xgboost": round(new_xgb_prob, 4),
            "logreg": round(new_lr_prob, 4),
        },
        "stage_attention": [round(float(x), 4) for x in new_attn_arr[0]],
        "ig_drivers": ig_drivers,
        "shap_drivers": shap_top[0],
    })


async def spa_index(request: Request):
    rel_path = request.path_params.get("path", "")
    if rel_path:
        candidate = (FRONTEND_DIST / rel_path).resolve()
        if str(candidate).startswith(str(FRONTEND_DIST.resolve())) and candidate.is_file():
            return FileResponse(candidate)
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({
        "message": "Clinical API is running. Build frontend (`cd frontend && npm run build`) for Web UI.",
        "endpoints": ["/api/health", "/api/overview", "/api/patients", "/api/simulate"],
    })


routes = [
    Route("/api/health", health_endpoint, methods=["GET"]),
    Route("/api/overview", overview_endpoint, methods=["GET"]),
    Route("/api/patients", patients_endpoint, methods=["GET"]),
    Route("/api/simulate", simulate_endpoint, methods=["POST"]),
]

if (FRONTEND_DIST / "assets").exists():
    routes.append(Mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets"))

routes.append(Route("/{path:path}", spa_index, methods=["GET"]))
routes.append(Route("/", spa_index, methods=["GET"]))

app = Starlette(
    debug=False,
    routes=routes,
    middleware=[
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ],
)


if __name__ == "__main__":
    _ensure_loaded()
    print("=" * 76)
    print(" PulseGuard ICU — Clinical Risk & Explainability Command Center")
    print(" Open in browser: http://localhost:8000")
    print("=" * 76)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
