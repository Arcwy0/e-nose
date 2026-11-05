"""Liveness, root metadata, and model introspection endpoints."""

from __future__ import annotations

import datetime
from enose import __version__

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from enose.config import (
    ENVIRONMENTAL_SENSORS,
    RESISTANCE_SENSORS,
    SMELL_MODEL_PATH,
    TRAINING_DATA_PATH,
    VLM_MODEL_PATH,
)

from .. import state
from ..jsonsafe import json_safe
from enose.utils.acquisition import model_resistance_unit

router = APIRouter()


@router.get("/")
async def root() -> dict:
    """Server status — mirrors the legacy root payload so existing clients keep working."""
    return {
        "message": "E-Nose Multimodal Server",
        "version": __version__,
        "status": "running",
        "sensor_configuration": {
            "resistance_sensors": RESISTANCE_SENSORS,
            "environmental_sensors": ENVIRONMENTAL_SENSORS,
            "total_features": 22,
            "preprocessing": {
                "resistance": "StandardScaler applied",
                "environmental": "Raw values (no scaling)",
            },
        },
        "model_paths": {
            "vlm_model": VLM_MODEL_PATH,
            "smell_model": SMELL_MODEL_PATH,
            "training_data": TRAINING_DATA_PATH,
        },
        "models": {
            "vlm_loaded": state.vlm_model is not None,
            "smell_classifier_loaded": state.smell_classifier is not None,
            "smell_classifier_fitted": (
                state.smell_classifier.is_fitted if state.smell_classifier else False
            ),
            # Exposed so the browser UI and remote clients can show which
            # backend is actually running (BalancedRF vs XGBTabular etc.) —
            # the server picks one at startup via ENOSE_CLASSIFIER.
            "smell_classifier_backend": (
                type(state.smell_classifier).__name__
                if state.smell_classifier is not None
                else None
            ),
        },
    }


@router.get("/health")
async def health_check() -> dict:
    return {
        "status": "healthy",
        "timestamp": datetime.datetime.now().isoformat(),
        "version": __version__,
        "features": {
            "total_features": 22,
            "resistance_sensors": len(RESISTANCE_SENSORS),
            "environmental_sensors": len(ENVIRONMENTAL_SENSORS),
        },
        "models": {
            "vlm": state.vlm_model is not None,
            "smell_classifier": state.smell_classifier is not None and state.smell_classifier.is_fitted,
        },
    }


# Metadata endpoints must never be served from the browser cache — after a
# retrain the UI polls these and has to see the fresh model, not a stale copy.
_NO_STORE = {"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"}


@router.get("/smell/model_info")
async def get_model_info() -> JSONResponse:
    if state.smell_classifier is None:
        return JSONResponse(
            {"model_loaded": False, "message": "Smell classifier not available"},
            headers=_NO_STORE,
        )
    try:
        info = state.smell_classifier.get_model_info()
        info["resistance_unit"] = model_resistance_unit(state.smell_classifier)
        info["baseline_context"] = getattr(state.smell_classifier, "live_baseline_context_", None)
        return JSONResponse(json_safe(info), headers=_NO_STORE)
    except Exception as e:
        print(f"[model_info] error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
