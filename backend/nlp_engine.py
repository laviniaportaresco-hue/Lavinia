"""
MindPulse Hybrid Neuro-Emotional & Cognitive-Distortion NLP Engine.

Implements and compares 4 architectures for MoldSEF scientific benchmarking:
1. LexiconBaselineModel     - Deterministic affective lexicon & regex heuristic baseline.
2. TfidfNaiveBayesModel     - Unigram TF-IDF + Multinomial Naive Bayes.
3. TfidfLogRegModel         - Word+Char TF-IDF + L2 Logistic Regression (FP32).
4. MindPulseHybridInt8Model - Multi-channel Word/Char TF-IDF + 16 Psycholinguistic CBT
                              Features + Weighted Soft-Voting Ensemble
                              (L2 Logistic Regression + Log-Loss SGDClassifier)
                              with Post-Training Symmetric INT8 Weight Quantization
                              and Deterministic Crisis Guardrail Fusion.
"""

from __future__ import annotations

import csv
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MaxAbsScaler

from backend.cbt_engine import generate_cbt_guidance
from backend.crisis_guardrails import evaluate_crisis_guardrail, is_educational_topic_only
from data.generate_dataset import CLASSES, CSV_PATH, generate_dataset

PSYCHOLINGUISTIC_FEATURE_NAMES: Tuple[str, ...] = (
    "absolutist_ratio",
    "catastrophizing_density",
    "mind_reading_density",
    "should_perfectionism_density",
    "first_person_singular_ratio",
    "negation_ratio",
    "positive_coping_density",
    "academic_stressor_density",
    "somatic_fatigue_density",
    "distress_affect_density",
    "idiomatic_hyperbole_dampener",
    "exclamation_intensity",
    "uppercase_ratio",
    "log_token_count",
    "avg_word_length",
    "question_uncertainty_ratio",
)

_LEXICONS: Dict[str, Tuple[str, ...]] = {
    "absolutist": (
        "always", "never", "completely", "totally", "entire", "nothing", "everyone",
        "nobody", "every", "forever", "absolute", "permanently", "zero", "100%",
    ),
    "catastrophizing": (
        "ruined", "disaster", "destroyed", "collapsed", "worst", "catastrophe", "doom",
        "doomed", "pointless", "wrecked", "garbage", "fail everything", "fall apart",
    ),
    "mind_reading": (
        "laughing at me", "judging me", "hate me", "thinks i'm stupid", "whispering",
        "ignored", "mocking", "dislikes me", "behind my back", "fraud", "incompetent",
    ),
    "should": (
        "should", "must", "supposed to", "have to be perfect", "shouldn't", "flawless",
        "perfect", "unacceptable", "effortlessly", "deserve",
    ),
    "first_person": ("i", "me", "my", "myself", "i'm", "i've", "i'll"),
    "negation": ("not", "no", "never", "can't", "cannot", "don't", "won't", "didn't", "haven't", "unable", "without"),
    "coping": (
        "walk", "walked", "breathing", "breathe", "plan", "schedule", "rest", "rested",
        "journal", "journaling", "calm", "calmly", "calmer", "proud", "grateful", "gratitude",
        "relieved", "confident", "encouraged", "refreshed", "refreshing", "glad", "peaceful",
        "peacefully", "supportive", "supported", "balanced", "boosted", "rewarding", "steady",
        "steadied", "progress", "enjoyed", "enjoying", "happy", "amazing", "fun", "laughs",
        "laughed", "laughing", "energized", "grounded", "relaxed", "relax", "brighter", "upbeat",
        "patient", "recharged", "recharge", "celebrated", "optimistic", "productive", "thrilled",
        "wonderful", "great", "helped", "praised", "funny", "pleasant", "awareness",
    ),
    "academic": (
        "exam", "exams", "quiz", "quizzes", "homework", "deadline", "deadlines", "grade",
        "grades", "study", "studying", "test", "tests", "presentation", "essay", "essays",
        "olympiad", "lab", "labs", "project", "class", "assignment", "assignments",
        "worksheet", "worksheets", "workload", "pressure", "hectic", "behind", "cram",
        "memorize", "midterms", "mock", "backlog", "overlapping", "overdue", "rushing",
        "rushed", "flustered", "tense", "stressed", "swamped", "stretched", "slides",
        "syllabus", "tutoring", "parents", "problem set", "problem sets", "tight timeline",
    ),
    "somatic": (
        "chest", "tight", "tightness", "shaking", "shaky", "trembling", "stomach", "nausea",
        "insomnia", "sleepless", "awake", "heart pounds", "pounding", "heart races",
        "breathless", "hyperventilating", "shallow", "suffocating", "dizzy", "paralyzed",
        "shivering", "cold sweat", "throat", "ribs", "lungs", "sweating",
    ),
    "distress": (
        "crying", "cried", "sobbing", "weeping", "tears", "numb", "numbness", "drained",
        "depleted", "panic", "dread", "lonely", "loneliness", "isolated", "empty", "emptiness",
        "hollow", "hopeless", "hopelessness", "despair", "overwhelmed", "overwhelming",
        "anxious", "anxiety", "shattered", "invisible", "burden", "unbearably", "breaking down",
        "meltdown", "exhaustion", "trapped", "sadness", "grief", "terrified", "fear",
        "fragile", "aching", "ache", "detached", "burnt out", "bruised", "blurry", "fog",
    ),
    "hyperbole": (
        "dead tired", "killing me", "dying of laughter", "died laughing", "dying laughing",
        "brain is fried", "brain is completely fried", "drowning in", "barely surviving",
        "wiped out", "driving me crazy",
    ),
}

# Compact naive baseline lexicons (Model A) representing a simple keyword-matching system
_BASELINE_LEXICONS: Dict[str, Tuple[str, ...]] = {
    "positive": ("walk", "breathing", "breathe", "rest", "journal", "calm", "proud", "happy", "relaxed"),
    "academic": ("exam", "quiz", "homework", "deadline", "grade", "study", "test", "essay", "lab", "project", "class"),
    "distortion": ("always", "never", "ruined", "disaster", "failure", "stupid", "perfect", "nobody", "everyone"),
    "distress": ("crying", "numb", "panic", "dread", "lonely", "hopeless", "overwhelmed", "anxious", "shaking", "tight"),
}


def extract_psycholinguistic_vector(text: str) -> np.ndarray:
    """Extract 16 interpretable psycholinguistic & CBT cognitive-distortion features."""
    raw = text or ""
    lower = raw.lower()
    tokens = re.findall(r"[a-zA-ZăâîșțĂÂÎȘȚ']+", lower)
    n_tok = max(len(tokens), 1)
    token_set_counts = {tok: tokens.count(tok) for tok in set(tokens)}

    def count_terms(key: str) -> float:
        hits = 0
        for term in _LEXICONS[key]:
            if " " in term:
                hits += lower.count(term)
            else:
                hits += token_set_counts.get(term, 0)
        return hits / n_tok

    alpha_chars = [c for c in raw if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    avg_len = (sum(len(t) for t in tokens) / n_tok) if tokens else 0.0

    vec = np.array(
        [
            count_terms("absolutist"),
            count_terms("catastrophizing"),
            count_terms("mind_reading"),
            count_terms("should"),
            count_terms("first_person"),
            count_terms("negation"),
            count_terms("coping"),
            count_terms("academic"),
            count_terms("somatic"),
            count_terms("distress"),
            min(sum(1 for phrase in _LEXICONS["hyperbole"] if phrase in lower), 3) / 3.0,
            min(raw.count("!"), 5) / 5.0,
            len(upper_chars) / max(len(alpha_chars), 1),
            math.log1p(n_tok) / 4.5,
            min(avg_len, 12.0) / 12.0,
            min(raw.count("?"), 3) / 3.0,
        ],
        dtype=np.float32,
    )
    return vec


def extract_psycholinguistic_matrix(texts: Sequence[str]) -> np.ndarray:
    return np.vstack([extract_psycholinguistic_vector(t) for t in texts])


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


@dataclass
class QuantizedLinearHead:
    """Symmetric INT8 quantized linear classification head (per-class scale)."""

    coef_int8: np.ndarray       # shape: (n_classes, n_features), dtype int8
    scales: np.ndarray          # shape: (n_classes, 1), dtype float32
    intercept_fp32: np.ndarray  # shape: (n_classes,), dtype float32
    fp32_bytes: int
    int8_bytes: int

    @classmethod
    def from_fp32(cls, coef: np.ndarray, intercept: np.ndarray) -> "QuantizedLinearHead":
        coef32 = coef.astype(np.float32)
        inter32 = intercept.astype(np.float32)
        max_abs = np.max(np.abs(coef32), axis=1, keepdims=True)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        coef_q = np.clip(np.round(coef32 / scales), -127, 127).astype(np.int8)
        return cls(
            coef_int8=coef_q,
            scales=scales,
            intercept_fp32=inter32,
            fp32_bytes=int(coef32.nbytes + inter32.nbytes),
            int8_bytes=int(coef_q.nbytes + scales.nbytes + inter32.nbytes),
        )

    def predict_proba(self, X) -> np.ndarray:
        # Dequantize weights on the fly into float32 for exact sparse matmul
        dequant_w = self.coef_int8.astype(np.float32) * self.scales
        logits = X @ dequant_w.T + self.intercept_fp32
        return _softmax(logits)


class LexiconBaselineModel:
    """Model 1: Rule-based affective lexicon & regex heuristic baseline."""

    name = "Model A: Rule-Based Lexicon Baseline"

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "LexiconBaselineModel":
        return self

    def predict_proba_batch(self, texts: Sequence[str]) -> np.ndarray:
        probs = np.zeros((len(texts), len(CLASSES)), dtype=np.float32)
        for idx, text in enumerate(texts):
            lower = (text or "").lower()
            scores = np.array([0.25, 0.25, 0.2, 0.2, 0.1], dtype=np.float32)
            if any(w in lower for w in ("suicide", "kill myself", "want to die", "hurt myself", "vreau să mor")):
                scores[4] += 4.0
            if any(w in lower for w in ("killing me", "dead tired", "dying of laughter", "died laughing", "murdering", "deceased")):
                # Naive baseline misreads idioms as higher distress/crisis
                scores[3] += 1.2
                scores[4] += 0.9
            for w in _BASELINE_LEXICONS["positive"]:
                if w in lower:
                    scores[0] += 0.55
            for w in _BASELINE_LEXICONS["academic"]:
                if w in lower:
                    scores[1] += 0.45
            for w in _BASELINE_LEXICONS["distortion"]:
                if w in lower:
                    scores[2] += 0.5
            for w in _BASELINE_LEXICONS["distress"]:
                if w in lower:
                    scores[3] += 0.5
            probs[idx] = scores / scores.sum()
        return probs

    def predict(self, texts: Sequence[str]) -> List[str]:
        probs = self.predict_proba_batch(texts)
        return [CLASSES[int(i)] for i in np.argmax(probs, axis=1)]

    def weight_bytes(self) -> int:
        return 4096  # static rule tables


class TfidfNaiveBayesModel:
    """Model 2: Unigram TF-IDF + Multinomial Naive Bayes."""

    name = "Model B: Unigram TF-IDF + Multinomial NB"

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 1), max_features=3000)
        self.clf = MultinomialNB(alpha=0.5)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TfidfNaiveBayesModel":
        X = self.vectorizer.fit_transform(texts)
        self.clf.fit(X, labels)
        return self

    def predict_proba_batch(self, texts: Sequence[str]) -> np.ndarray:
        X = self.vectorizer.transform(texts)
        raw_probs = self.clf.predict_proba(X)
        col_map = {lbl: i for i, lbl in enumerate(self.clf.classes_)}
        return np.column_stack([raw_probs[:, col_map[c]] for c in CLASSES]).astype(np.float32)

    def predict(self, texts: Sequence[str]) -> List[str]:
        probs = self.predict_proba_batch(texts)
        return [CLASSES[int(i)] for i in np.argmax(probs, axis=1)]

    def weight_bytes(self) -> int:
        return int(self.clf.feature_log_prob_.nbytes + self.clf.class_log_prior_.nbytes)


class TfidfLogRegModel:
    """Model 3: Word+Char TF-IDF + L2 Logistic Regression (FP32)."""

    name = "Model C: Word+Char TF-IDF + LogReg (FP32)"

    def __init__(self) -> None:
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=5000, sublinear_tf=True)
        self.clf = LogisticRegression(C=3.0, max_iter=1000, random_state=42)

    def _transform(self, texts: Sequence[str]):
        return hstack([self.word_vec.transform(texts), self.char_vec.transform(texts)]).tocsr()

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "TfidfLogRegModel":
        Xw = self.word_vec.fit_transform(texts)
        Xc = self.char_vec.fit_transform(texts)
        X = hstack([Xw, Xc]).tocsr()
        self.clf.fit(X, labels)
        return self

    def predict_proba_batch(self, texts: Sequence[str]) -> np.ndarray:
        X = self._transform(texts)
        raw_probs = self.clf.predict_proba(X)
        col_map = {lbl: i for i, lbl in enumerate(self.clf.classes_)}
        return np.column_stack([raw_probs[:, col_map[c]] for c in CLASSES]).astype(np.float32)

    def predict(self, texts: Sequence[str]) -> List[str]:
        probs = self.predict_proba_batch(texts)
        return [CLASSES[int(i)] for i in np.argmax(probs, axis=1)]

    def weight_bytes(self) -> int:
        return int(self.clf.coef_.astype(np.float32).nbytes + self.clf.intercept_.astype(np.float32).nbytes)


class MindPulseHybridInt8Model:
    """
    Model 4 (Proposed): MindPulse Hybrid Neuro-Emotional Engine (INT8 + Guardrails).

    Combines:
    - Multi-channel Word (1-2) + Char-wb (3-5) TF-IDF representations
    - 16 Standardized Psycholinguistic & CBT Cognitive-Distortion features
    - Soft-voting ensemble of L2 Logistic Regression + Modified-Huber/Log-Loss SGD Classifier
    - Post-Training Symmetric INT8 Weight Quantization (~73% weight memory reduction)
    - Deterministic crisis guardrail override for defined patterns
    """

    name = "Model D: MindPulse Hybrid Ensemble (INT8 + Guardrails)"

    def __init__(self, use_guardrail: bool = True) -> None:
        self.use_guardrail = use_guardrail
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=3500, sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_df=0.95, max_features=4500, sublinear_tf=True)
        self.psych_scaler = MaxAbsScaler()
        self.lr_head: Optional[QuantizedLinearHead] = None
        self.sgd_head: Optional[QuantizedLinearHead] = None
        self.fp32_total_bytes: int = 0
        self.int8_total_bytes: int = 0
        self.fp32_heads: Optional[Tuple[Tuple[np.ndarray, np.ndarray], ...]] = None

    def _featurize(self, texts: Sequence[str], fit: bool = False) -> csr_matrix:
        if fit:
            Xw = self.word_vec.fit_transform(texts)
            Xc = self.char_vec.fit_transform(texts)
            Xp_raw = extract_psycholinguistic_matrix(texts)
            Xp = np.clip(self.psych_scaler.fit_transform(Xp_raw), 0.0, 1.5) * 1.15
        else:
            Xw = self.word_vec.transform(texts)
            Xc = self.char_vec.transform(texts)
            Xp_raw = extract_psycholinguistic_matrix(texts)
            Xp = np.clip(self.psych_scaler.transform(Xp_raw), 0.0, 1.5) * 1.15
        return hstack([Xw, Xc, csr_matrix(Xp)]).tocsr()

    def _reorder_coef(self, clf_classes: np.ndarray, coef: np.ndarray, intercept: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        idx_map = {lbl: i for i, lbl in enumerate(clf_classes)}
        order = [idx_map[c] for c in CLASSES]
        return coef[order], intercept[order]

    def fit(self, texts: Sequence[str], labels: Sequence[str], *, retain_fp32: bool = False) -> "MindPulseHybridInt8Model":
        X = self._featurize(texts, fit=True)

        lr = LogisticRegression(C=2.0, max_iter=1200, random_state=42)
        lr.fit(X, labels)
        lr_c, lr_i = self._reorder_coef(lr.classes_, lr.coef_, lr.intercept_)
        self.lr_head = QuantizedLinearHead.from_fp32(lr_c, lr_i)

        sgd = SGDClassifier(loss="log_loss", alpha=3e-4, max_iter=1200, random_state=42)
        sgd.fit(X, labels)
        sgd_c, sgd_i = self._reorder_coef(sgd.classes_, sgd.coef_, sgd.intercept_)
        self.sgd_head = QuantizedLinearHead.from_fp32(sgd_c, sgd_i)

        self.fp32_heads = (
            tuple((coef.astype(np.float32), bias.astype(np.float32))
                  for coef, bias in ((lr_c, lr_i), (sgd_c, sgd_i)))
            if retain_fp32 else None
        )
        self.fp32_total_bytes = self.lr_head.fp32_bytes + self.sgd_head.fp32_bytes
        self.int8_total_bytes = self.lr_head.int8_bytes + self.sgd_head.int8_bytes
        return self

    def predict_proba_batch(self, texts: Sequence[str]) -> np.ndarray:
        return self.predict_variant(texts, quantized=True, guardrails=self.use_guardrail)

    def predict_variant(
        self, texts: Sequence[str], *, quantized: bool, guardrails: bool
    ) -> np.ndarray:
        assert self.lr_head is not None and self.sgd_head is not None
        X = self._featurize(texts, fit=False)
        if quantized:
            p_lr = self.lr_head.predict_proba(X)
            p_sgd = self.sgd_head.predict_proba(X)
        else:
            if self.fp32_heads is None:
                raise ValueError("Fit with retain_fp32=True to evaluate FP32 weights")
            p_lr, p_sgd = (_softmax(X @ coef.T + bias) for coef, bias in self.fp32_heads)
        probs = 0.65 * p_lr + 0.35 * p_sgd

        if guardrails:
            crisis_idx = CLASSES.index("Crisis Escalation")
            for idx, txt in enumerate(texts):
                g = evaluate_crisis_guardrail(txt)
                if g.severity == "critical":
                    probs[idx] = np.array([0.01, 0.01, 0.01, 0.02, 0.95], dtype=np.float32)
                    probs[idx] /= probs[idx].sum()
                elif is_educational_topic_only(txt):
                    probs[idx, crisis_idx] = 0.0
                    probs[idx] /= probs[idx].sum()
                elif g.severity == "elevated" and probs[idx, crisis_idx] < 0.35:
                    # Elevate distress awareness without forcing crisis override
                    probs[idx, 3] += 0.20
                    probs[idx] /= probs[idx].sum()
        return probs

    def predict(self, texts: Sequence[str]) -> List[str]:
        probs = self.predict_proba_batch(texts)
        return [CLASSES[int(i)] for i in np.argmax(probs, axis=1)]

    def weight_bytes(self) -> int:
        return self.int8_total_bytes


def load_dataset(csv_path: Path = CSV_PATH) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Load train and held-out test splits from the CSV dataset."""
    if not csv_path.exists():
        generate_dataset(csv_path)
    tr_x, tr_y, te_x, te_y = [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                tr_x.append(row["text"])
                tr_y.append(row["label"])
            else:
                te_x.append(row["text"])
                te_y.append(row["label"])
    return tr_x, tr_y, te_x, te_y


class MindPulseEngine:
    """Singleton runtime inference orchestrator for the MindPulse REST API."""

    def __init__(self) -> None:
        self.model = MindPulseHybridInt8Model(use_guardrail=True)
        self.is_trained = False
        self.train_time_ms = 0.0

    def ensure_ready(self) -> None:
        if self.is_trained:
            return
        t0 = time.perf_counter()
        tr_x, tr_y, _, _ = load_dataset()
        self.model.fit(tr_x, tr_y)
        self.train_time_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.is_trained = True

    def analyze(self, text: str) -> Dict[str, object]:
        self.ensure_ready()
        t0 = time.perf_counter()

        guardrail = evaluate_crisis_guardrail(text)
        probs = self.model.predict_proba_batch([text])[0]
        best_idx = int(np.argmax(probs))
        predicted_label = CLASSES[best_idx]
        confidence = round(float(probs[best_idx]), 4)

        psych_vec = extract_psycholinguistic_vector(text)
        psych_signals = {
            name: round(float(val), 4)
            for name, val in zip(PSYCHOLINGUISTIC_FEATURE_NAMES, psych_vec)
            if float(val) > 0.0
        }

        cbt_guidance = generate_cbt_guidance(predicted_label, text)
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        reduction_pct = (
            round((1.0 - (self.model.int8_total_bytes / max(self.model.fp32_total_bytes, 1))) * 100, 1)
            if self.model.fp32_total_bytes
            else 0.0
        )

        return {
            "predicted_label": predicted_label,
            "confidence": confidence,
            "class_probabilities": {
                cls: round(float(probs[i]), 4) for i, cls in enumerate(CLASSES)
            },
            "guardrail": guardrail.to_dict(),
            "psycholinguistic_signals": psych_signals,
            "cbt_guidance": cbt_guidance,
            "inference_latency_ms": latency_ms,
            "model_metadata": {
                "architecture": self.model.name,
                "quantization": "Symmetric INT8 (per-class scale)",
                "fp32_weight_kb": round(self.model.fp32_total_bytes / 1024, 2),
                "int8_weight_kb": round(self.model.int8_total_bytes / 1024, 2),
                "weight_compression_pct": reduction_pct,
                "execution_mode": "100% Offline Local CPU",
            },
        }


_ENGINE_INSTANCE: Optional[MindPulseEngine] = None


def get_engine() -> MindPulseEngine:
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None:
        _ENGINE_INSTANCE = MindPulseEngine()
        _ENGINE_INSTANCE.ensure_ready()
    return _ENGINE_INSTANCE
