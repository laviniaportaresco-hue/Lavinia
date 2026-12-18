"""
Automated Test Suite for MindPulse v2.0.
Covers:
- Local Fernet AES-128-CBC + HMAC-SHA256 encryption & crisis text redaction
- Deterministic EN/RO crisis guardrails & educational exclusion checks
- CBT distortion detection & protocol generation
- Quantized INT8 model inference & compression verification
- Full FastAPI REST API end-to-end tests
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_mindpulse.db"
    key_file = tmp_path / ".test_mindpulse.key"
    monkeypatch.setenv("MINDPULSE_DB_PATH", str(db_file))
    monkeypatch.setenv("MINDPULSE_KEY_PATH", str(key_file))

    import backend.database as db_mod
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    monkeypatch.setattr(db_mod, "KEY_PATH", key_file)
    db_mod.init_db()

    from backend.server import create_app
    app = create_app()
    with TestClient(app, base_url="http://localhost") as client:
        yield client, db_mod


def test_deterministic_crisis_guardrails():
    from backend.crisis_guardrails import evaluate_crisis_guardrail

    crit_en = evaluate_crisis_guardrail("I cannot go on and I want to kill myself tonight.")
    assert crit_en.triggered is True
    assert crit_en.severity == "critical"
    assert len(crit_en.helplines) >= 3

    crit_ro = evaluate_crisis_guardrail("Nu mai pot deloc, vreau să mor.")
    assert crit_ro.triggered is True
    assert crit_ro.severity == "critical"

    safe_idiom = evaluate_crisis_guardrail("This physics homework is killing me, I am dead tired!")
    assert safe_idiom.triggered is False
    assert safe_idiom.severity == "none"

    edu = evaluate_crisis_guardrail("Writing a research paper about statistics on stress awareness.")
    assert edu.triggered is False


def test_local_encryption_and_redaction(isolated_client):
    client, db_mod = isolated_client
    plaintext = "Confidential reflection about feeling anxious before informatics olympiad."
    cipher = db_mod.encrypt_text(plaintext)
    assert cipher != plaintext
    assert plaintext not in cipher
    assert db_mod.decrypt_text(cipher) == plaintext

    # Critical crisis disclosures must be redacted before storage
    resp = client.post(
        "/api/analyze",
        json={
            "text": "I want to end my life tonight.",
            "reframe_note": "I want to end my life tonight.",
            "mood_score": 1,
            "stress_level": 10,
            "save_to_journal": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["guardrail"]["triggered"] is True
    assert data["predicted_label"] == "Crisis Escalation"

    entries = client.get("/api/entries").json()["entries"]
    assert len(entries) == 1
    assert "end my life" not in entries[0]["note"].lower()
    assert "redacted locally" in entries[0]["note"].lower()
    assert entries[0]["reframe_note"] == ""


def test_api_endpoints_end_to_end(isolated_client):
    client, _ = isolated_client

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # Cognitive distortion test
    resp = client.post(
        "/api/analyze",
        json={
            "text": "I got a 7 on one quiz, so my entire future is ruined and I am a total failure.",
            "mood_score": 4,
            "stress_level": 8,
            "save_to_journal": True,
            "reframe_note": "One quiz does not define my entire semester.",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_label"] == "Cognitive Distortion"
    assert body["cbt_guidance"]["distortion_detected"] in ("Catastrophizing", "All-or-Nothing Thinking")
    assert body["model_metadata"]["weight_compression_pct"] > 50.0

    # CBT session recording
    cbt = client.post(
        "/api/cbt-session",
        json={
            "exercise_type": "4-7-8 Breathing",
            "duration_seconds": 120,
            "pre_distress": 8,
            "post_distress": 4,
        },
    )
    assert cbt.status_code == 200
    assert cbt.json()["distress_delta"] == 4

    # Analytics & ROI & Responsible AI
    analytics = client.get("/api/analytics").json()
    assert analytics["total_entries"] == 1
    assert analytics["avg_cbt_distress_reduction"] == 4.0

    roi = client.post("/api/roi", json={"num_students": 600}).json()
    assert roi["software_cost_reduction_pct"] > 95.0
    assert roi["annual_counselor_hours_saved"] == 216.0
    assert roi["total_annual_benefit_eur"] == 15684.0
    assert roi["total_annual_benefit_mdl"] > 300000

    ethics = client.get("/api/responsible-ai").json()
    assert "non-clinical" in ethics["non_clinical_disclaimer"].lower()

    # Benchmarks & Static Assets
    bench = client.get("/api/benchmarks")
    assert bench.status_code == 200
    assert bench.json()["experiment_metadata"]["test_samples"] == 200
    assert bench.json()["experiment_metadata"]["unique_test_texts"] == 200
    assert client.get("/figures/model_comparison.png").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    # Frontend root page
    idx = client.get("/")
    assert idx.status_code == 200
    assert "MindPulse" in idx.text


def test_independent_dataset_has_zero_leakage():
    from backend.nlp_engine import load_dataset

    tr_x, tr_y, te_x, te_y = load_dataset()
    assert len(tr_x) == 400
    assert len(te_x) == 200
    assert len({t.strip().lower() for t in te_x}) == 200
    assert len({t.strip().lower() for t in tr_x} & {t.strip().lower() for t in te_x}) == 0


@pytest.mark.parametrize(
    ("text", "severity"),
    [
        ("Writing a research paper about suicide awareness.", "none"),
        ("I'm writing a research paper about suicide awareness.", "none"),
        ("Writing a research paper about suicide awareness. I want to die.", "critical"),
        ("Research paper about suicide awareness. I've been cutting myself.", "critical"),
        ("Research paper about suicide prevention. Nu mai vreau să trăiesc.", "critical"),
        ("Research paper about suicide awareness. I feel completely worthless.", "elevated"),
    ],
)
def test_educational_topic_preserves_separate_risk_signals(text, severity):
    from backend.crisis_guardrails import evaluate_crisis_guardrail

    assert evaluate_crisis_guardrail(text).severity == severity


def test_educational_topic_through_api(isolated_client):
    client, _ = isolated_client

    response = client.post(
        "/api/analyze",
        json={"text": "Writing a research paper about suicide awareness."},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["guardrail"]["severity"] == "none"
    assert result["predicted_label"] != "Crisis Escalation"


def test_local_api_boundaries(isolated_client):
    client, _ = isolated_client
    assert client.post("/api/analyze", json={"text": "   "}).status_code == 422
    assert client.get("/api/entries", params={"limit": -1}).status_code == 422
    assert client.get("/api/entries", headers={"Host": "example.test"}).status_code == 400

    response = client.options("/api/analyze", headers={
        "Origin": "https://example.test",
        "Access-Control-Request-Method": "POST",
    })
    assert "Access-Control-Allow-Origin" not in response.headers
