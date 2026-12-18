"""
MindPulse FastAPI REST API & Local Static Web Server.

Exposes endpoints for:
- Real-time neuro-emotional & cognitive-distortion analysis
- Deterministic crisis & self-harm guardrail inspection
- Encrypted local mood journal storage & longitudinal analytics
- Guided CBT session logging
- Live scientific benchmark metrics & economic ROI calculator
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from backend.database import (
    get_analytics_summary,
    init_db,
    list_mood_entries,
    log_guardrail_event,
    save_cbt_session,
    save_mood_entry,
)
from backend.nlp_engine import get_engine

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
BENCHMARK_JSON = BASE_DIR / "benchmarks" / "benchmark_results.json"
FIGURES_DIR = BASE_DIR / "docs" / "figures"


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    @field_validator("text", mode="before")
    @classmethod
    def strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value

    mood_score: int = Field(5, ge=1, le=10)
    stress_level: int = Field(5, ge=1, le=10)
    save_to_journal: bool = Field(True)
    reframe_note: str = Field("", max_length=2000)


class CbtSessionRequest(BaseModel):
    exercise_type: str = Field(..., min_length=2, max_length=120)
    duration_seconds: int = Field(..., ge=0, le=7200)
    pre_distress: int = Field(..., ge=1, le=10)
    post_distress: int = Field(..., ge=1, le=10)


class RoiRequest(BaseModel):
    num_students: int = Field(600, ge=10, le=50000)
    commercial_cost_per_student_eur: float = Field(24.0, ge=1.0, le=500.0)
    counselor_hourly_rate_eur: float = Field(6.5, ge=1.0, le=200.0)
    hours_saved_per_week: float = Field(6.0, ge=0.0, le=80.0)


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        init_db()
        get_engine().ensure_ready()
        yield

    app = FastAPI(
        title="MindPulse API",
        description="Privacy-First Youth Mental Wellness, CBT & Cognitive-Distortion Analysis Engine",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["localhost", "127.0.0.1", "[::1]"],
        www_redirect=False,
    )

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        engine = get_engine()
        return {
            "status": "ok",
            "app": "MindPulse v2.0",
            "model_ready": engine.is_trained,
            "train_time_ms": engine.train_time_ms,
            "offline_mode": True,
        }

    @app.post("/api/analyze")
    def analyze_entry(payload: AnalyzeRequest) -> Dict[str, Any]:
        engine = get_engine()
        result = engine.analyze(payload.text)
        guardrail = result["guardrail"]

        if guardrail["triggered"]:
            log_guardrail_event(
                severity=guardrail["severity"],
                matched_rules=guardrail["matched_rules"],
                latency_ms=guardrail["latency_ms"],
            )

        entry_id: Optional[int] = None
        if payload.save_to_journal:
            entry_id = save_mood_entry(
                mood_score=payload.mood_score,
                stress_level=payload.stress_level,
                predicted_label=result["predicted_label"],
                confidence=result["confidence"],
                distortion_type=result["cbt_guidance"]["distortion_detected"],
                guardrail_severity=guardrail["severity"],
                plaintext_note=payload.text,
                reframe_note=payload.reframe_note,
            )

        result["saved_entry_id"] = entry_id
        return result

    @app.get("/api/entries")
    def get_entries(limit: int = Query(30, ge=1, le=100)) -> Dict[str, Any]:
        return {"entries": list_mood_entries(limit=limit, decrypt_notes=True)}

    @app.post("/api/cbt-session")
    def record_cbt_session(payload: CbtSessionRequest) -> Dict[str, Any]:
        session_id = save_cbt_session(
            exercise_type=payload.exercise_type,
            duration_seconds=payload.duration_seconds,
            pre_distress=payload.pre_distress,
            post_distress=payload.post_distress,
        )
        return {
            "session_id": session_id,
            "distress_delta": payload.pre_distress - payload.post_distress,
        }

    @app.get("/api/analytics")
    def analytics() -> Dict[str, Any]:
        return get_analytics_summary()

    @app.get("/api/benchmarks")
    def benchmarks() -> Dict[str, Any]:
        if not BENCHMARK_JSON.exists():
            raise HTTPException(
                status_code=404,
                detail="Benchmark results not generated yet. Run python benchmarks/run_benchmarks.py.",
            )
        return json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))

    @app.post("/api/roi")
    def compute_roi(req: RoiRequest) -> Dict[str, Any]:
        annual_commercial_eur = round(req.num_students * req.commercial_cost_per_student_eur, 2)
        # Local school deployment cost: existing school PC/browser + optional 0 EUR FOSS stack (or 120 EUR maintenance/year)
        annual_mindpulse_eur = 120.0
        annual_license_savings_eur = round(max(annual_commercial_eur - annual_mindpulse_eur, 0.0), 2)
        # 36 school weeks per academic year
        annual_counselor_hours_saved = round(req.hours_saved_per_week * 36.0, 1)
        counselor_time_value_eur = round(annual_counselor_hours_saved * req.counselor_hourly_rate_eur, 2)
        total_annual_benefit_eur = round(annual_license_savings_eur + counselor_time_value_eur, 2)
        cost_reduction_pct = round(
            ((annual_commercial_eur - annual_mindpulse_eur) / max(annual_commercial_eur, 1.0)) * 100,
            2,
        )
        return {
            "num_students": req.num_students,
            "annual_commercial_cost_eur": annual_commercial_eur,
            "annual_mindpulse_cost_eur": annual_mindpulse_eur,
            "annual_license_savings_eur": annual_license_savings_eur,
            "annual_counselor_hours_saved": annual_counselor_hours_saved,
            "counselor_time_value_eur": counselor_time_value_eur,
            "total_annual_benefit_eur": total_annual_benefit_eur,
            "total_annual_benefit_mdl": round(total_annual_benefit_eur * 19.5, 0),
            "software_cost_reduction_pct": cost_reduction_pct,
            "per_student_mindpulse_cost_eur": round(annual_mindpulse_eur / req.num_students, 2),
        }

    @app.get("/api/responsible-ai")
    def responsible_ai() -> Dict[str, Any]:
        return {
            "non_clinical_disclaimer": (
                "MindPulse is a non-clinical educational mental wellness and CBT self-reflection companion. "
                "It does NOT provide medical diagnoses, clinical therapy, or psychiatric prescriptions."
            ),
            "privacy_guarantees": [
                "100% offline local CPU inference — zero external LLM API calls or cloud telemetry.",
                "At-rest authenticated encryption (Fernet AES-128-CBC + HMAC-SHA256) with local device key.",
                "Critical crisis disclosures are never persisted in raw text; only anonymized rule-audit timestamps are logged.",
            ],
            "deterministic_guardrails": (
                "Dual-language (EN/RO) regex/rule safety layer executes before ML classification "
                "to detect defined crisis language patterns and display local support resources."
            ),
            "cited_frameworks_and_licenses": [
                {"name": "Beck Cognitive Behavioral Therapy (CBT) Thought Record Framework", "type": "Clinical Methodology Reference"},
                {"name": "scikit-learn (BSD-3-Clause)", "type": "ML Feature Extraction & Linear Classifiers"},
                {"name": "FastAPI & Uvicorn (MIT / BSD-3-Clause)", "type": "Local REST API Server"},
                {"name": "cryptography / Fernet (Apache-2.0 / BSD)", "type": "Local Authenticated Encryption"},
                {"name": "Synthetic Youth Wellness Dataset v3.0 (MIT)", "type": "400 Train + 200 Unique Independent Non-PII Test Samples"},
            ],
        }

    if FIGURES_DIR.exists():
        app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_path))

    return app


app = create_app()


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    uvicorn.run(app, host=host, port=port, log_level="info")
