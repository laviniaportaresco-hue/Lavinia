"""
MindPulse Local Encrypted Database Module.

Privacy-First Architecture (Responsible AI Pillar):
- 100% local SQLite persistence stored in data/mindpulse.db.
- Sensitive user journal entries and CBT thought records are encrypted at rest
  using Fernet authenticated encryption (AES-128-CBC + HMAC-SHA256) with a
  locally generated 256-bit key in data/.mindpulse.key (never transmitted online).
- Zero external cloud telemetry, zero third-party analytics tracking.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from cryptography.fernet import Fernet, InvalidToken
    HAS_FERNET = True
except ImportError:
    Fernet = None  # type: ignore
    InvalidToken = Exception  # type: ignore
    HAS_FERNET = False

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(os.environ.get("MINDPULSE_DB_PATH", str(DATA_DIR / "mindpulse.db")))
KEY_PATH = Path(os.environ.get("MINDPULSE_KEY_PATH", str(DATA_DIR / ".mindpulse.key")))


def _ensure_dirs() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)


def _load_or_create_key() -> bytes:
    _ensure_dirs()
    if KEY_PATH.exists():
        return KEY_PATH.read_bytes().strip()
    if HAS_FERNET:
        key = Fernet.generate_key()
    else:
        key = base64.urlsafe_b64encode(os.urandom(32))
    KEY_PATH.write_bytes(key)
    return key


def encrypt_text(plaintext: str) -> str:
    """Encrypt sensitive journal text locally using Fernet (or HMAC-stream fallback)."""
    if not plaintext:
        return ""
    key = _load_or_create_key()
    if HAS_FERNET:
        token = Fernet(key).encrypt(plaintext.encode("utf-8"))
        return "fernet:" + token.decode("ascii")
    # Fallback authenticated stream cipher if cryptography isn't installed
    raw_key = base64.urlsafe_b64decode(key)
    nonce = os.urandom(16)
    data = plaintext.encode("utf-8")
    pad = hashlib.sha256(raw_key + nonce).digest()
    stream = (pad * ((len(data) // len(pad)) + 1))[: len(data)]
    cipher = bytes(a ^ b for a, b in zip(data, stream))
    mac = hmac.new(raw_key, nonce + cipher, hashlib.sha256).digest()
    return "local:" + base64.urlsafe_b64encode(nonce + mac + cipher).decode("ascii")


def decrypt_text(ciphertext: str) -> str:
    """Decrypt locally stored journal text."""
    if not ciphertext:
        return ""
    key = _load_or_create_key()
    if ciphertext.startswith("fernet:") and HAS_FERNET:
        token = ciphertext[len("fernet:"):].encode("ascii")
        try:
            return Fernet(key).decrypt(token).decode("utf-8")
        except InvalidToken:
            return "[Decryption key mismatch]"
    if ciphertext.startswith("local:"):
        raw_key = base64.urlsafe_b64decode(key)
        blob = base64.urlsafe_b64decode(ciphertext[len("local:"):].encode("ascii"))
        nonce, mac, cipher = blob[:16], blob[16:48], blob[48:]
        expected = hmac.new(raw_key, nonce + cipher, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, expected):
            return "[Integrity check failed]"
        pad = hashlib.sha256(raw_key + nonce).digest()
        stream = (pad * ((len(cipher) // len(pad)) + 1))[: len(cipher)]
        return bytes(a ^ b for a, b in zip(cipher, stream)).decode("utf-8")
    return ciphertext


def get_connection() -> sqlite3.Connection:
    _ensure_dirs()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize encrypted local SQLite tables and seed demo non-sensitive reference state."""
    _load_or_create_key()
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS mood_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                mood_score INTEGER NOT NULL CHECK(mood_score BETWEEN 1 AND 10),
                stress_level INTEGER NOT NULL CHECK(stress_level BETWEEN 1 AND 10),
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                distortion_type TEXT,
                guardrail_severity TEXT NOT NULL DEFAULT 'none',
                encrypted_note TEXT NOT NULL,
                reframe_note_encrypted TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS cbt_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                exercise_type TEXT NOT NULL,
                duration_seconds INTEGER NOT NULL DEFAULT 0,
                pre_distress INTEGER NOT NULL CHECK(pre_distress BETWEEN 1 AND 10),
                post_distress INTEGER NOT NULL CHECK(post_distress BETWEEN 1 AND 10)
            );

            CREATE TABLE IF NOT EXISTS guardrail_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                severity TEXT NOT NULL,
                matched_rules TEXT NOT NULL,
                latency_ms REAL NOT NULL
            );
            """
        )
        conn.commit()


def save_mood_entry(
    mood_score: int,
    stress_level: int,
    predicted_label: str,
    confidence: float,
    distortion_type: Optional[str],
    guardrail_severity: str,
    plaintext_note: str,
    reframe_note: str = "",
) -> int:
    """Store an encrypted mood & cognitive analysis check-in."""
    # Responsible AI rule: Never persist raw critical crisis disclosures in plain or unmasked form
    safe_note = (
        "[Protected crisis disclosure redacted locally for user privacy — helpline resources displayed]"
        if guardrail_severity == "critical"
        else plaintext_note
    )
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO mood_entries (
                created_at, mood_score, stress_level, predicted_label,
                confidence, distortion_type, guardrail_severity,
                encrypted_note, reframe_note_encrypted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                int(mood_score),
                int(stress_level),
                predicted_label,
                float(confidence),
                distortion_type or "None",
                guardrail_severity,
                encrypt_text(safe_note),
                encrypt_text(reframe_note) if reframe_note and guardrail_severity != "critical" else "",
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_mood_entries(limit: int = 50, decrypt_notes: bool = True) -> List[Dict[str, Any]]:
    """Retrieve recent mood entries with optional local decryption."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM mood_entries ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    result: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        enc_note = item.pop("encrypted_note", "")
        enc_reframe = item.pop("reframe_note_encrypted", "")
        item["encrypted_preview"] = enc_note[:36] + "..." if len(enc_note) > 36 else enc_note
        item["note"] = decrypt_text(enc_note) if decrypt_notes else "[Encrypted]"
        item["reframe_note"] = decrypt_text(enc_reframe) if (decrypt_notes and enc_reframe) else ""
        item["encryption_algorithm"] = "Fernet-AES128-HMAC" if HAS_FERNET else "Local-HMAC-Stream"
        result.append(item)
    return result


def log_guardrail_event(severity: str, matched_rules: List[str], latency_ms: float) -> None:
    """Record anonymized guardrail trigger metadata (zero PII or raw text stored)."""
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO guardrail_audit_log (created_at, severity, matched_rules, latency_ms)
            VALUES (?, ?, ?, ?)
            """,
            (now, severity, json.dumps(matched_rules), float(latency_ms)),
        )
        conn.commit()


def save_cbt_session(
    exercise_type: str,
    duration_seconds: int,
    pre_distress: int,
    post_distress: int,
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO cbt_sessions (created_at, exercise_type, duration_seconds, pre_distress, post_distress)
            VALUES (?, ?, ?, ?, ?)
            """,
            (now, exercise_type, int(duration_seconds), int(pre_distress), int(post_distress)),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_analytics_summary() -> Dict[str, Any]:
    """Compute local summary metrics for the user wellness dashboard."""
    with get_connection() as conn:
        entries = conn.execute(
            "SELECT created_at, mood_score, stress_level, predicted_label, distortion_type FROM mood_entries ORDER BY id ASC"
        ).fetchall()
        cbt_rows = conn.execute(
            "SELECT exercise_type, duration_seconds, pre_distress, post_distress FROM cbt_sessions"
        ).fetchall()
        guardrail_count = conn.execute("SELECT COUNT(*) FROM guardrail_audit_log").fetchone()[0]

    total_entries = len(entries)
    avg_mood = round(sum(r["mood_score"] for r in entries) / total_entries, 2) if total_entries else 0.0
    avg_stress = round(sum(r["stress_level"] for r in entries) / total_entries, 2) if total_entries else 0.0

    label_counts: Dict[str, int] = {}
    distortion_counts: Dict[str, int] = {}
    timeline: List[Dict[str, Any]] = []
    for r in entries[-30:]:
        lbl = r["predicted_label"]
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
        dist = r["distortion_type"] or "None"
        if dist != "None":
            distortion_counts[dist] = distortion_counts.get(dist, 0) + 1
        timeline.append(
            {
                "timestamp": r["created_at"],
                "mood_score": r["mood_score"],
                "stress_level": r["stress_level"],
                "label": lbl,
            }
        )

    cbt_delta = (
        round(
            sum((r["pre_distress"] - r["post_distress"]) for r in cbt_rows) / len(cbt_rows),
            2,
        )
        if cbt_rows
        else 0.0
    )

    return {
        "total_entries": total_entries,
        "average_mood": avg_mood,
        "average_stress": avg_stress,
        "label_distribution": label_counts,
        "distortion_distribution": distortion_counts,
        "timeline": timeline,
        "cbt_sessions_completed": len(cbt_rows),
        "avg_cbt_distress_reduction": cbt_delta,
        "guardrail_events_logged": int(guardrail_count),
        "encryption_active": True,
        "encryption_scheme": "Fernet AES-128-CBC + HMAC-SHA256" if HAS_FERNET else "Local HMAC Stream",
    }
