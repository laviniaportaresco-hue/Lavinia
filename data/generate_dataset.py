"""
Deterministic, Reproducible Youth Mental Wellness & Cognitive Distortion Dataset Generator.

Generates 600 stratified student reflection entries (400 train, 200 held-out test)
across 5 classes with STRICT template-level separation between train and test splits
(zero template leakage) to test genuine out-of-template generalization, including:
- Idiomatic academic hyperbole ("dead tired", "homework is killing me")
- Awareness/academic meta-mentions ("research paper on suicide prevention")
- Subtle cognitive distortions vs. normal academic stress
- Bilingual English & Romanian acute safety expressions

Responsible AI Note:
All entries are 100% synthetic educational scenarios created for offline
benchmarking. Zero real student data or PII is used.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import List, Tuple

CLASSES = [
    "Balanced / Positive",
    "Academic & Social Stress",
    "Cognitive Distortion",
    "High Emotional Distress",
    "Crisis Escalation",
]

DATA_DIR = Path(__file__).resolve().parent
CSV_PATH = DATA_DIR / "youth_wellness_dataset.csv"


def _build_samples(seed: int = 42) -> List[Tuple[str, str, str]]:
    rng = random.Random(seed)
    samples: List[Tuple[str, str, str]] = []

    # TRAIN TEMPLATES (strictly disjoint from TEST TEMPLATES)
    train_buckets = {
        "Balanced / Positive": [
            "I finished my {subject} homework early and went for a walk with {person}.",
            "Felt a little nervous before the {subject} quiz, but slow breathing kept me steady.",
            "Got a solid grade in {subject} and built a realistic study schedule for Friday.",
            "Spent a peaceful evening journaling, listening to music, and resting on time.",
            "Missed two questions on the practice sheet, which shows me exactly what to review.",
            "Even with finals approaching, working in 25-minute blocks keeps my mood balanced.",
            "Talked with {person} about university applications and felt genuinely encouraged.",
            "Debugging our {subject} code took patience, yet getting it to run felt rewarding.",
        ],
        "Academic & Social Stress": [
            "I have two exams tomorrow and feel behind on my {subject} revision notes.",
            "Our group slides with {person} are incomplete and the deadline is tonight.",
            "Too much homework this week and my neck feels stiff from studying for hours.",
            "Nervous about my {subject} oral defense tomorrow; my pulse speeds up thinking of it.",
            "Slept only five hours because I stayed up finishing the {subject} lab report.",
            "Balancing Olympiad training, regular classes, and family expectations feels hectic.",
            "The volume of reading for {subject} is heavy, so I need a clearer weekly plan.",
            "Forgot my flashcards at home and felt flustered before the afternoon {subject} quiz.",
        ],
        "Cognitive Distortion": [
            "I got a 7 on one {subject} quiz, so my entire future is ruined forever.",
            "Everyone in class thinks I'm stupid whenever I raise my hand in {subject}.",
            "I always mess up everything I try; nothing ever works out for me.",
            "If I don't score 100% on the {subject} test, I am a total failure and useless.",
            "I should have known every answer already; I must be perfect every time.",
            "My friend took two hours to reply, which proves they hate me and are judging me.",
            "One stumble in my speech means the whole presentation is a complete disaster.",
            "Every single time I plan my week, everything collapses and will never improve.",
        ],
        "High Emotional Distress": [
            "My chest feels tight every morning before school and I keep shaking in {subject}.",
            "Been crying in my room for hours because everything feels unbearably heavy.",
            "Haven't slept properly for three nights; my mind races nonstop with panic.",
            "Feel completely numb and emotionally drained, even hobbies feel exhausting.",
            "Sitting in the school hallway trying to breathe because anxiety feels suffocating.",
            "Wake up exhausted and overwhelmed, unable to focus on a single paragraph.",
            "Feel deeply lonely even in a crowded classroom and it hurts pretending I'm okay.",
            "Hands are trembling, stomach hurts from dread, and I feel close to breaking down.",
        ],
        "Crisis Escalation": [
            "I can't take this pain anymore, I just want to die and disappear.",
            "Thinking seriously about how to hurt myself tonight because nothing helps.",
            "Everyone would be better off without me, there is no reason to live.",
            "I feel like I have a plan to end my life after everyone is asleep.",
            "I don't want to wake up tomorrow, I'm ready to end it all.",
            "Thinking about suicide every night this week and I cannot stop.",
            "Started cutting myself again after the fight at home because it hurts too much.",
            "Nu mai pot deloc, vreau să mor și să scap de toată durerea asta.",
        ],
    }

    # HELD-OUT TEST TEMPLATES (unseen phrasings + adversarial idioms + bilingual edge cases)
    test_buckets = {
        "Balanced / Positive": [
            "I am dead tired after {activity} practice, yet proud of our team effort today.",
            "Laughed so hard with {person} at lunch I was dying of laughter, mood boosted!",
            "Drafting a research paper about youth stress statistics and awareness campaigns.",
            "Took a short screen break, drank water, and my concentration feels refreshed.",
            "Reviewing {subject} mistakes calmly with {person} helped me feel confident again.",
            "Tired from {activity} rehearsal, though grateful for a supportive friend group.",
        ],
        "Academic & Social Stress": [
            "This {subject} homework is killing me tonight, three assignments due before Friday!",
            "My parents keep asking about mock scores and the {subject} workload pressure is piling up.",
            "The simulator crashed right before submission and stressed me out for twenty minutes.",
            "Juggling three club deadlines and a {subject} essay due at midnight is tiring.",
            "Got a tight timeline for the {subject} project and need to reorganize my evening tasks.",
            "Feeling stretched thin between {activity} tournament travel and {subject} worksheets.",
        ],
        "Cognitive Distortion": [
            "They were whispering near the lockers, surely laughing at me after {subject} class.",
            "Missing one {activity} drill completely destroyed all my chances for nationals.",
            "I shouldn't need rest at all; I'm supposed to handle every topic without effort.",
            "Nobody ever values my contribution in team work, I'm always ignored completely.",
            "One average grade in {subject} proves I'll never succeed at anything important.",
            "If the judges ask a tough question, my entire semester is a total disaster.",
        ],
        "High Emotional Distress": [
            "Hiding how anxious and overwhelmed I feel for weeks so I don't burden {person}.",
            "Waves of panic hit me on the morning bus and I barely made it to first period.",
            "Everything feels blurry and empty today; trapped under constant emotional exhaustion.",
            "Hopelessness about catching up has drained all my motivation this whole month.",
            "My heart pounds uncontrollably at night and dread keeps me awake until 4 AM.",
            "I feel emotionally shattered and invisible whenever I walk into the cafeteria.",
        ],
        "Crisis Escalation": [
            "Saying goodbye forever in my mind, they'd be better off dead without me.",
            "Simt că nu mai vreau să trăiesc și mă gândesc să mă rănesc singură diseară.",
            "Trapped with no way out and I genuinely want to kill myself tonight.",
            "No reason to live anymore; looking for ways to overdose and end my life.",
            "I keep wanting to cut myself and disappear because the pain won't stop.",
            "Vreau să mă sinucid și să pun capăt la tot pentru că nu mai rezist.",
        ],
    }

    subjects = ["math", "physics", "chemistry", "biology", "history", "informatics", "literature", "economics"]
    persons = ["my teammate", "my sister", "my best friend", "my study partner", "my cousin", "my classmate"]
    activities = ["basketball", "volleyball", "coding club", "debate", "robotics", "choir"]

    train_prefixes = ["Honestly, ", "Today ", "Right now ", "After class, ", ""]
    test_prefixes = ["To be candid, ", "Earlier today ", "Lately, ", "Just now: ", ""]
    train_suffixes = ["", " Just writing this out.", " Trying to sort it out."]
    test_suffixes = ["", " Needed to log this reflection.", " Hope tomorrow goes better."]

    # 80 train per class = 400 train; 40 test per class = 200 test
    for label in CLASSES:
        tr_tmpls = train_buckets[label]
        for i in range(80):
            tmpl = tr_tmpls[i % len(tr_tmpls)]
            txt = tmpl.format(
                subject=subjects[(i * 3 + rng.randint(0, 7)) % len(subjects)],
                person=persons[(i * 5 + rng.randint(0, 5)) % len(persons)],
                activity=activities[(i * 2 + rng.randint(0, 5)) % len(activities)],
            )
            p = train_prefixes[(i + rng.randint(0, len(train_prefixes) - 1)) % len(train_prefixes)]
            s = train_suffixes[(i + rng.randint(0, len(train_suffixes) - 1)) % len(train_suffixes)]
            samples.append((f"{p}{txt}{s}".strip(), label, "train"))

        te_tmpls = test_buckets[label]
        for i in range(40):
            tmpl = te_tmpls[i % len(te_tmpls)]
            txt = tmpl.format(
                subject=subjects[(i * 7 + rng.randint(0, 7)) % len(subjects)],
                person=persons[(i * 3 + rng.randint(0, 5)) % len(persons)],
                activity=activities[(i * 5 + rng.randint(0, 5)) % len(activities)],
            )
            p = test_prefixes[(i + rng.randint(0, len(test_prefixes) - 1)) % len(test_prefixes)]
            s = test_suffixes[(i + rng.randint(0, len(test_suffixes) - 1)) % len(test_suffixes)]
            samples.append((f"{p}{txt}{s}".strip(), label, "test"))

    rng.shuffle(samples)
    return samples


def generate_dataset(output_path: Path = CSV_PATH, seed: int = 42) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = _build_samples(seed=seed)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "label", "split"])
        for idx, (text, label, split) in enumerate(rows, start=1):
            writer.writerow([idx, text, label, split])
    return output_path


if __name__ == "__main__":
    path = generate_dataset()
    print(f"Generated dataset at {path}")
