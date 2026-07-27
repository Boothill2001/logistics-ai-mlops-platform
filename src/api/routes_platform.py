"""Read-only platform evidence used by the recruiter dashboard."""
from datetime import datetime, timezone

import pandas as pd
from fastapi import APIRouter

from src.config import settings
from src.ml.drift import detect_drift
from src.ml.features import DRIFT_FEATURES
from src.ml.registry import registry

router = APIRouter(prefix="/platform", tags=["platform"])


@router.get("/summary")
def platform_summary() -> dict:
    """Return operational evidence without exposing secrets or mutable controls."""
    batch_path = settings.data_dir / "batch_output" / "predictions_latest.csv"
    batch = pd.read_csv(batch_path) if batch_path.exists() else pd.DataFrame()

    drift = []
    baseline_path = settings.data_dir / "shipments_train.csv"
    current_path = settings.data_dir / "shipments_drifted.csv"
    if baseline_path.exists() and current_path.exists():
        baseline = pd.read_csv(baseline_path, usecols=DRIFT_FEATURES)
        current = pd.read_csv(current_path, usecols=DRIFT_FEATURES)
        drift = [
            {"feature": item.feature, "psi": item.psi, "status": item.status}
            for item in detect_drift(baseline, current)
        ]

    versions = []
    for version, metadata in registry.list_versions("shipment_delay_model").items():
        versions.append(
            {
                "version": version,
                "stage": metadata["stage"],
                "metrics": metadata.get("metrics", {}),
                "trained_at": metadata.get("trained_at"),
            }
        )

    if batch.empty:
        batch_summary = {
            "rows": 0,
            "high_risk": 0,
            "average_probability": 0,
            "updated_at": None,
        }
    else:
        batch_summary = {
            "rows": int(len(batch)),
            "high_risk": int((batch["risk_level"] == "high").sum()),
            "average_probability": round(float(batch["delay_probability"].mean()), 4),
            "updated_at": datetime.fromtimestamp(
                batch_path.stat().st_mtime, tz=timezone.utc
            ).isoformat(),
        }

    return {
        "service": "ready",
        "llm_provider": settings.llm_provider,
        "canary_fraction": settings.canary_fraction,
        "risk_thresholds": {
            "medium": settings.risk_medium,
            "high": settings.risk_high,
        },
        "models": versions,
        "batch": batch_summary,
        "drift": drift,
        "controls": {
            "retrieval_security": "pre-retrieval RBAC",
            "approval_boundary": "draft only; human release",
            "routing": "deterministic by shipment_id",
        },
    }
