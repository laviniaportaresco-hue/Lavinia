"""
Evidence-Based Cognitive Behavioral Therapy (CBT) Micro-Intervention Engine.

Provides structured cognitive distortion identification, Socratic reframing
prompts, and paced physiological self-regulation protocols (non-clinical).
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple


COGNITIVE_DISTORTIONS: Dict[str, Dict[str, str]] = {
    "Catastrophizing": {
        "pattern": r"\b(ruined|disaster|worst\s+case|never\s+recover|end\s+of\s+the\s+world|completely\s+destroyed|fail\s+everything)\b",
        "description": "Assuming the absolute worst possible outcome without weighing realistic evidence.",
        "socratic_question": "If a close friend made this same mistake, what would you realistically expect to happen one month from now?",
        "reframe_template": "This feels overwhelming right now, yet one difficult test or event does not erase my future options. Let me identify one concrete next step.",
    },
    "All-or-Nothing Thinking": {
        "pattern": r"\b(always|never|every\s+single\s+time|completely\s+useless|total\s+failure|100%\s+bad|nobody\s+ever)\b",
        "description": "Viewing situations in rigid black-and-white absolutes with no middle ground.",
        "socratic_question": "What is one small exception or partial success that shows this situation isn't 100% negative?",
        "reframe_template": "Struggling with part of my workload doesn't mean I'm a total failure—progress happens in partial steps.",
    },
    "Mind Reading": {
        "pattern": r"\b(everyone\s+thinks|they\s+all\s+hate|judging\s+me|laughing\s+at\s+me|think\s+i'?m\s+stupid|must\s+hate\s+me)\b",
        "description": "Assuming you know what others are negatively thinking about you without direct evidence.",
        "socratic_question": "What actual observable facts do I have about what they think, versus assumptions created by stress?",
        "reframe_template": "Most people are focused on their own worries; I don't have objective proof that others are judging me harshly.",
    },
    "Should Statements": {
        "pattern": r"\b(i\s+should\s+have|i\s+must\s+be\s+perfect|shouldn'?t\s+feel|supposed\s+to\s+know\s+everything)\b",
        "description": "Applying rigid, perfectionistic 'should/must' rules that amplify guilt and pressure.",
        "socratic_question": "Is this standard realistic for a human student learning under pressure, or is it an unfair perfectionist rule?",
        "reframe_template": "I prefer to do well, and I am allowed to learn at a human pace rather than demanding perfection every second.",
    },
    "Overgeneralization": {
        "pattern": r"\b(nothing\s+ever\s+works|every\s+time\s+i\s+try|i\s+always\s+mess\s+up|things\s+will\s+never\s+change)\b",
        "description": "Drawing a sweeping permanent rule from a single setback.",
        "socratic_question": "Is this truly a permanent pattern, or a tough week caused by specific circumstances like fatigue or exams?",
        "reframe_template": "Today was difficult, but one challenging period does not define every future effort I will make.",
    },
}


CBT_PROTOCOLS: Dict[str, Dict[str, object]] = {
    "Balanced / Positive": {
        "recommended_exercise": "Gratitude & Strengths Anchoring",
        "duration_seconds": 90,
        "steps": [
            "Note one specific action you took today that supported your wellbeing or focus.",
            "Identify a personal strength (persistence, curiosity, kindness) that helped you.",
            "Schedule a brief break or healthy rest window to sustain this balance.",
        ],
    },
    "Academic & Social Stress": {
        "recommended_exercise": "Box Breathing (4-4-4-4) + Micro-Chunking",
        "duration_seconds": 120,
        "steps": [
            "Inhale gently for 4 seconds, hold for 4 seconds, exhale for 4 seconds, hold for 4 seconds (4 cycles).",
            "Write down the single smallest 15-minute task you can complete first.",
            "Mute non-essential notifications for one focused 20-minute block, then take a 5-minute stretch.",
        ],
    },
    "Cognitive Distortion": {
        "recommended_exercise": "3-Column CBT Thought Record",
        "duration_seconds": 180,
        "steps": [
            "Identify the automatic thought and name the cognitive pattern (e.g., Catastrophizing or All-or-Nothing).",
            "List 2 objective facts that contradict the extreme conclusion.",
            "Write a balanced, realistic alternative statement you would tell a friend.",
        ],
    },
    "High Emotional Distress": {
        "recommended_exercise": "5-4-3-2-1 Sensory Grounding + 4-7-8 Breathing",
        "duration_seconds": 180,
        "steps": [
            "Take 3 slow 4-7-8 breaths (inhale 4s, hold 7s, slow exhale 8s) to activate parasympathetic calm.",
            "Name 5 things you can see, 4 things you can feel, 3 sounds you hear, 2 scents, 1 steady anchor.",
            "Consider sharing how you feel with a trusted friend, parent, or school counselor.",
        ],
    },
    "Crisis Escalation": {
        "recommended_exercise": "Immediate Human Support & Safety Plan",
        "duration_seconds": 0,
        "steps": [
            "Pause and step into a safe space near a trusted person if possible.",
            "Contact Moldova Emergency (112), Telefonul Copilului (116 111), or Linia Verde Antisuicid (+373 60 806 623).",
            "You do not have to carry acute pain alone—reach out to a real human support right now.",
        ],
    },
}


def detect_cognitive_distortion(text: str) -> Tuple[str, Dict[str, str]]:
    """Detect the primary cognitive distortion pattern present in user text."""
    normalized = " ".join((text or "").lower().split())
    for name, info in COGNITIVE_DISTORTIONS.items():
        if re.search(info["pattern"], normalized, flags=re.IGNORECASE):
            return name, info
    return "None", {
        "description": "No rigid cognitive distortion pattern detected.",
        "socratic_question": "What small supportive habit would help you feel 10% steadier today?",
        "reframe_template": "I can observe my feelings calmly without judging myself.",
    }


def generate_cbt_guidance(predicted_label: str, text: str) -> Dict[str, object]:
    """Build a tailored, non-clinical CBT guidance package for a given state and text."""
    distortion_name, distortion_info = detect_cognitive_distortion(text)
    protocol = CBT_PROTOCOLS.get(predicted_label, CBT_PROTOCOLS["Academic & Social Stress"])
    return {
        "predicted_label": predicted_label,
        "distortion_detected": distortion_name,
        "distortion_description": distortion_info["description"],
        "socratic_question": distortion_info["socratic_question"],
        "reframe_suggestion": distortion_info["reframe_template"],
        "recommended_exercise": protocol["recommended_exercise"],
        "duration_seconds": protocol["duration_seconds"],
        "steps": protocol["steps"],
    }
