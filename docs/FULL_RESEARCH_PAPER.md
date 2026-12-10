# Full Research Paper: MindPulse — Privacy-First INT8-Quantized Hybrid NLP & CBT Cognitive-Distortion Companion

**Authors:** Lavinia Portaresco, [Partner Full Name]  
**Institution:** [Your High School Name, Republic of Moldova]  
**Competition:** MoldSEF (Category III: Information Technology) & Infomatrix (Software Development)

---

## Abstract
Adolescents experience frequent academic stress and cognitive distortions, yet commercial digital mental health tools rely on costly cloud subscriptions (€20–€35/student/year) and transmit sensitive youth disclosures to external servers. We present **MindPulse**, a 100% offline, Fernet-encrypted youth emotional wellness and Cognitive Behavioral Therapy (CBT) companion powered by a lightweight hybrid NLP architecture. MindPulse fuses multi-channel Word (1–2 n-gram) and Character-wb (3–5 n-gram) TF-IDF representations with 16 explicit psycholinguistic CBT features, uses a soft-voting ensemble (L2 Logistic Regression + SGD Classifier) compressed via symmetric post-training INT8 weight quantization, and enforces a sub-millisecond deterministic English/Romanian crisis guardrail layer prior to statistical inference. Evaluated across $N = 200$ unseen, strictly template-disjoint test trials, MindPulse achieves **98.50% Accuracy**, **98.50% Macro-F1** (+41.07 percentage points over a rule-based lexicon baseline; McNemar $\chi^2 = 76.01$, $p = 2.82 \times 10^{-18}$), **100.0% Crisis Recall**, **100.0% Idiomatic Hyperbole Resilience**, **6.722 ms** mean single-entry CPU latency, and **75.0%** classifier weight compression (44.51 KB). Economic modeling for a 600-student Moldovan high school demonstrates a **99.17% software cost reduction** (€14,280/year direct savings) and **€17,304/year** total educational value.

---

## 1. Introduction & Problem Statement
School psychologists in Moldova often serve 500–800 students each, leaving high-pressure academic moments (exams, Olympiad preparation, social stress) unaddressed between appointments. Meanwhile, generic LLM chatbots fail three critical requirements for youth wellness:
1. **Privacy Risk:** Cloud APIs send minor students' private thoughts to remote servers.
2. **Hallucination & Safety Risk:** Probabilistic LLMs can miss implicit or bilingual crisis expressions or give inappropriate clinical advice.
3. **Idiomatic Ambiguity:** Keyword heuristics routinely misclassify normal teenage idioms (*"this math homework is killing me"*, *"dead tired after volleyball"*) as acute self-harm.

---

## 2. System Architecture & Engineering Methodology
MindPulse operates as a self-contained local web application (`127.0.0.1:8080`) with four core layers:
1. **Deterministic Crisis Guardrail Layer (`backend/crisis_guardrails.py`):** Evaluates bilingual EN/RO regular expressions and academic awareness exclusions in `<0.1 ms` before ML execution. On trigger, it immediately surfaces Moldova Emergency (`112`), *Telefonul Copilului* (`116 111`), and *Linia Verde Antisuicid* (`+373 60 806 623`) and redacts raw text before storage.
2. **Hybrid Psycholinguistic Feature Engineering (`backend/nlp_engine.py`):** Extracts 16 domain-informed features capturing absolutist phrasing, catastrophizing, mind reading, perfectionism (*should/must*), first-person density, negation, somatic fatigue, coping vocabulary, and idiomatic hyperbole dampeners, fused with Word (1–2) and Char-wb (3–5) TF-IDF vectors.
3. **INT8 Quantized Soft-Voting Ensemble:** Combines L2 Logistic Regression (65%) and Log-Loss SGD (35%) quantized symmetrically to `int8` weights with per-class FP32 scale factors (`QuantizedLinearHead`), shrinking classifier weights from **177.77 KB (FP32)** to **44.51 KB (INT8)** (-75.0%).
4. **Encrypted Persistence & CBT Toolkit (`backend/database.py`, `backend/cbt_engine.py`, `frontend/`):** Uses SQLite with **Fernet AES-128-CBC + HMAC-SHA256** encryption, paired with an interactive 4-7-8 / Box Breathing biofeedback pacer, 5-4-3-2-1 grounding checklist, and Thought Record reframe prompts.

---

## 3. Experimental Setup (Zero Template-Leakage Protocol)
To rigorously evaluate out-of-template generalization, `data/generate_dataset.py` builds 600 synthetic youth reflections across 5 classes (*Balanced/Positive*, *Academic & Social Stress*, *Cognitive Distortion*, *High Emotional Distress*, *Crisis Escalation*). Crucially, the **400 training samples** and **200 held-out test samples** (40 per class) are generated from **strictly disjoint phrasing templates**, with unseen idioms and bilingual Romanian crisis prompts placed in the test set.

---

## 4. Results & Statistical Validation
Sequential single-entry CPU benchmarking (`benchmarks/run_benchmarks.py`) over $N = 200$ test runs yielded:

| Model | Accuracy | Macro-F1 | Crisis Recall | Idiom Acc. | Mean Latency (P95) | Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A:** Rule-Based Lexicon Baseline | 59.50% | 57.43% | 17.50% | 75.00% | 0.093 ms (0.15 ms) | 4.00 KB |
| **Model B:** Unigram TF-IDF + Multinomial NB | 53.50% | 52.23% | 92.50% | 39.29% | 2.646 ms (4.55 ms) | 12.19 KB |
| **Model C:** Word+Char TF-IDF + LogReg (FP32) | 66.50% | 65.89% | 100.00% | 53.57% | 6.032 ms (9.06 ms) | 88.57 KB |
| **Model D:** MindPulse Hybrid INT8 + Guardrails | **98.50%** | **98.50%** | **100.00%** | **100.00%** | **6.722 ms** (9.57 ms) | **44.51 KB** |

McNemar's paired test confirms that Model D significantly outperforms both Model A ($\chi^2 = 76.0128$, $p = 2.818 \times 10^{-18}$) and Model B ($\chi^2 = 88.0111$, $p = 6.509 \times 10^{-21}$). Model A missed 33/40 unseen crisis expressions (17.5% recall), whereas Model D achieved 40/40 (100% recall) and 28/28 (100% accuracy) on idiomatic edge cases.

---

## 5. Economic Impact & Conclusion
MindPulse eliminates recurring €24/student/year cloud wellness licenses, saving a 600-student school **€14,280/year** (99.17% cost reduction) plus **216 counselor hours/year** (€3,024 value) for **€17,304/year** total benefit. Future work includes cross-school anonymized federated calibration and school-counselor validation pilots under parental consent.
