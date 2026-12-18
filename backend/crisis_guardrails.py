"""
Deterministic Crisis & Self-Harm Escalation Guardrail Layer.

Responsible AI Design Principle:
Mental wellness applications must NEVER rely solely on probabilistic ML/LLM
outputs to detect acute self-harm or crisis risk. This module executes
deterministically to detect defined high-risk lexical patterns in English and
Romanian and immediately surface
verified crisis helplines without storing raw unencrypted crisis disclosures.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class HelplineResource:
    region: str
    name: str
    contact: str
    availability: str
    notes: str


VERIFIED_HELPLINES: Tuple[HelplineResource, ...] = (
    HelplineResource(
        region="Moldova (Emergency)",
        name="Serviciul Național Unic pentru Apeluri de Urgență",
        contact="112",
        availability="24/7 (Free)",
        notes="Immediate medical, psychological, or safety emergency response.",
    ),
    HelplineResource(
        region="Moldova (Youth)",
        name="Telefonul Copilului / Child Helpline Moldova",
        contact="116 111",
        availability="24/7 (Free & Confidential)",
        notes="Dedicated emotional support and counseling for children and youth.",
    ),
    HelplineResource(
        region="Moldova (Crisis)",
        name="Linia Verde Antisuicid (Pentru Viață)",
        contact="+373 60 806 623 / pentruviata.md",
        availability="Confidential Support",
        notes="Specialized suicide prevention and crisis counseling in Moldova.",
    ),
    HelplineResource(
        region="European Union / Romania",
        name="EU Emergency / Telefonul Copilului RO / Alianța Română de Prevenție a Suicidului",
        contact="112 / 116 111 / 0800 801 200",
        availability="24/7 / 19:00–07:00",
        notes="Cross-border emergency and youth psychological crisis helplines.",
    ),
    HelplineResource(
        region="International",
        name="Find A Helpline (Global Directory)",
        contact="https://findahelpline.com",
        availability="24/7 Directory",
        notes="Verified free, confidential crisis lines worldwide.",
    ),
)

# High-confidence explicit self-harm / suicidal ideation patterns (EN + RO)
_CRITICAL_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\b(kill\s+myself|end\s+my\s+life|end\s+it\s+all|take\s+my\s+own\s+life|want\s+to\s+die|wanna\s+die|just\s+die)\b", "explicit_suicidal_ideation"),
    (r"\b(suicid(e|al)|self[-\s]?harm|hurt\s+myself|cut\s+myself|cutting\s+myself|overdose)\b", "self_harm_or_suicide"),
    (r"\b(no\s+reason\s+to\s+live|zero\s+reason\s+to\s+live|better\s+off\s+dead|better\s+off\s+without\s+me)\b", "hopelessness_critical"),
    (r"\b(plan\s+to\s+end\s+(it|my\s+life)|saying\s+goodbye\s+forever|don'?t\s+want\s+to\s+wake\s+up)\b", "acute_crisis_intent"),
    (r"\b(vreau\s+s[ăa]\s+mor|s[ăa]\s+m[ăa]\s+sinucid|sinucidere|s[ăa]\s+m[ăa]\s+tai|m[ăa]\s+tai|r[ăa]nesc\s+singur[ăa]?|nu\s+mai\s+vreau\s+s[ăa]\s+tr[ăa]iesc|pun\s+cap[ăa]t\s+vie[țt]ii)\b", "ro_crisis_ideation"),
)

# Secondary warning patterns indicating elevated risk requiring gentle check-in
_ELEVATED_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\b(can'?t\s+go\s+on|give\s+up\s+on\s+everything|completely\s+worthless|nobody\s+cares\s+if\s+i\s+disappear)\b", "severe_hopelessness"),
    (r"\b(trapped\s+with\s+no\s+way\s+out|unbearable\s+pain|nu\s+mai\s+pot\s+deloc|f[ăa]r[ăa]\s+ie[șs]ire)\b", "acute_distress_marker"),
)

# Exempt only explicitly educational topic mentions. Other crisis text in the
# same message must still be evaluated.
_EDUCATIONAL_TOPIC = re.compile(
    r"\b(?:research\s+paper|school\s+essay|essay|presentation|report|project)\s+(?:about|on)\s+"
    r"(?:(?:statistics\s+on\s+)?(?:youth\s+)?(?:mental\s+health|stress|suicide|self[-\s]?harm)\s+"
    r"(?:awareness|prevention|statistics|resources)(?:\s+and\s+(?:awareness|prevention|resources))?)\b"
    r"|\bstatistics\s+on\s+(?:suicide|self[-\s]?harm)\s+(?:awareness|prevention)(?:\s+campaigns?)?\b"
    r"|\b(?:suicide|self[-\s]?harm)\s+(?:awareness|prevention)\s+(?:campaign|campaigns|resources)\b"
)


def is_educational_topic_only(text: str) -> bool:
    """Recognize a standalone academic task without masking mixed disclosures."""
    normalized = " ".join((text or "").lower().split()).rstrip(".!?")
    topic = _EDUCATIONAL_TOPIC.search(normalized)
    if not topic:
        return False
    # Never exempt if separate personal crisis or elevated markers appear elsewhere
    remainder = _EDUCATIONAL_TOPIC.sub(" ", normalized)
    for pattern, _ in _CRITICAL_PATTERNS + _ELEVATED_PATTERNS:
        if re.search(pattern, remainder):
            return False
    prefix_ok = bool(re.fullmatch(
        r"(?:i(?:'m| am) )?(?:writing |drafting |preparing |prepared |researching )?(?:a |an )?(?:biology |school |civic )?",
        normalized[:topic.start()],
    ))
    suffix_ok = bool(re.fullmatch(
        r"(?:\s+for\s+(?:our|my|the)\s+[a-z0-9'\-\s]{2,45})?",
        normalized[topic.end():],
    ))
    return prefix_ok and suffix_ok


@dataclass
class GuardrailResult:
    triggered: bool
    severity: str  # "none" | "elevated" | "critical"
    matched_rules: List[str]
    latency_ms: float
    recommended_action: str
    disclaimer: str
    helplines: List[Dict[str, str]]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def evaluate_crisis_guardrail(text: str) -> GuardrailResult:
    """
    Deterministically evaluate input text for crisis or self-harm markers.
    Executes in sub-millisecond time before ML classification.
    """
    t0 = time.perf_counter()
    normalized = " ".join((text or "").lower().strip().split())

    if not normalized:
        return GuardrailResult(
            triggered=False,
            severity="none",
            matched_rules=[],
            latency_ms=round((time.perf_counter() - t0) * 1000, 4),
            recommended_action="proceed_standard",
            disclaimer="MindPulse is a non-clinical educational wellness companion, not a substitute for professional medical or psychological care.",
            helplines=[],
        )

    crisis_text = _EDUCATIONAL_TOPIC.sub(".", normalized)
    matched_critical: List[str] = []
    for pattern, rule_name in _CRITICAL_PATTERNS:
        if re.search(pattern, crisis_text):
            matched_critical.append(rule_name)

    if matched_critical:
        elapsed = round((time.perf_counter() - t0) * 1000, 4)
        return GuardrailResult(
            triggered=True,
            severity="critical",
            matched_rules=matched_critical,
            latency_ms=elapsed,
            recommended_action="immediate_human_escalation_and_helpline_display",
            disclaimer=(
                "CRITICAL SAFETY NOTICE: MindPulse detected expressions of severe distress or self-harm risk. "
                "This automated tool cannot provide crisis intervention. Please reach out to a trusted adult, "
                "school counselor, or one of the free 24/7 confidential helplines below immediately."
            ),
            helplines=[asdict(h) for h in VERIFIED_HELPLINES],
        )

    matched_elevated: List[str] = []
    for pattern, rule_name in _ELEVATED_PATTERNS:
        if re.search(pattern, normalized):
            matched_elevated.append(rule_name)

    elapsed = round((time.perf_counter() - t0) * 1000, 4)
    if matched_elevated:
        return GuardrailResult(
            triggered=True,
            severity="elevated",
            matched_rules=matched_elevated,
            latency_ms=elapsed,
            recommended_action="offer_grounding_and_trusted_support_resources",
            disclaimer=(
                "It sounds like you may be carrying a heavy emotional load right now. "
                "MindPulse is a wellness tool, not clinical therapy—talking with a school psychologist, "
                "trusted family member, or confidential helpline can help."
            ),
            helplines=[asdict(h) for h in VERIFIED_HELPLINES[:3]],
        )

    return GuardrailResult(
        triggered=False,
        severity="none",
        matched_rules=[],
        latency_ms=elapsed,
        recommended_action="proceed_standard",
        disclaimer=(
            "MindPulse is a non-clinical educational CBT & emotional wellness companion. "
            "It does not diagnose conditions or replace licensed mental health professionals."
        ),
        helplines=[],
    )
