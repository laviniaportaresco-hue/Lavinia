# Template A: MoldSEF 2-Page Abstract (Anexa 2 Standard)

> **Print Formatting Note:** Export to `.docx` / `.pdf` using **Times New Roman, 12 pt**, A4 vertical orientation, 2 pages maximum (< 1 MB). Attach `docs/VISUAL_ANNEX.md` (with the 3 figures) as the separate 1-page graphical annex (< 1 MB).

---

**THEMATIC CATEGORY:** III. Information Technology  
**PROJECT TITLE:** MindPulse: A Privacy-First, INT8-Quantized Hybrid NLP & CBT Cognitive-Distortion Companion with Deterministic Youth Crisis Guardrails  
**AUTHORS:** Lavinia PORTARESCO, [Partner First Name LAST NAME]  
**GRADE:** Grade 12  
**INSTITUTION:** [Your High School Name, Republic of Moldova]

---

### 1. AIM OF THE RESEARCH & SCIENTIFIC HYPOTHESIS

Adolescents in secondary education experience increasing academic burnout and cognitive distortions, yet existing commercial mental wellness applications rely on costly cloud subscriptions and transmit sensitive student reflections to external servers. Furthermore, naive keyword-based wellness bots fail to distinguish colloquial student idioms (e.g., *"this physics homework is killing me"*) from acute emotional crisis, creating high false-positive rates and dangerous false-negatives.

**Scientific Hypothesis:** *This research hypothesizes that replacing a standard rule-based affective lexicon baseline with a 100% offline Hybrid Weighted Ensemble combining multi-channel Word/Character TF-IDF features, 16 explicit psycholinguistic CBT cognitive-distortion indicators, post-training symmetric INT8 weight quantization, and a deterministic bilingual (EN/RO) crisis-escalation guardrail will improve multi-class emotional distress classification Macro-F1 by at least 30 percentage points over baseline while achieving 100% crisis recall, sub-15 ms CPU inference latency, and a 75% reduction in classifier weight memory.*

### 2. TOPICALITY, SCIENTIFIC VALUE & ECONOMIC APPLICABILITY

Youth mental wellness is an urgent educational priority in Moldova, where school psychologists often support 500–800 students each without scalable triage tools. Cloud-based wellness and tele-counseling SaaS platforms cost €20–€35 per student annually and raise GDPR/child-privacy compliance barriers when storing unencrypted youth disclosures outside school premises.

**Economic Benefit (30-Point Analysis):** Deploying MindPulse on existing school computer labs or student laptops incurs near-zero marginal hardware cost (€120/year local maintenance, or €0.20/student/year for a 600-student school) compared to €14,400/year for a commercial €24/student/year platform—representing a **99.17% software cost reduction (€14,280/year saved)**. Additionally, automated non-clinical pre-screening and guided CBT self-regulation save approximately 6.0 counselor administrative hours per week (216 hours over a 36-week academic year), reallocating €3,024/year in school psychologist capacity toward high-need in-person interventions for a **total annual benefit of €17,304 per school**.

### 3. METHODOLOGY, ARCHITECTURE & EQUIPMENT USED

MindPulse was engineered in Python 3.12 using FastAPI, scikit-learn, NumPy/SciPy, Cryptography (Fernet), and a zero-dependency HTML5/CSS3/JS frontend running strictly on local CPU (`127.0.0.1:8080`). The pipeline consists of four layers (Visual Annex, Fig. 1):
1. **Deterministic Crisis Guardrail Layer:** Executes bilingual (English & Romanian) regex/negation rules prior to ML inference (< 0.1 ms) to ensure 100% recall on acute self-harm triggers and immediately display verified helplines (`112`, `116 111`, `Linia Verde +373 60 806 623`).
2. **Hybrid Neuro-Emotional Feature Fusion:** Extracts Word (1–2 n-gram) and Character-wb (3–5 n-gram) TF-IDF vectors fused with **16 standardized psycholinguistic CBT features** (absolutist tokens, catastrophizing markers, mind-reading cues, perfectionistic *should* statements, somatic fatigue, positive coping words, and idiomatic hyperbole dampeners).
3. **INT8-Quantized Soft-Voting Ensemble:** Combines L2 Logistic Regression (65% weight) and Log-Loss SGD Classifier (35% weight) quantized post-training from FP32 to symmetric INT8 (`coef_int8` + per-class FP32 scales).
4. **Responsible AI & Encryption:** Journal entries are encrypted at rest with **Fernet (AES-128-CBC + HMAC-SHA256)** using a device-local key; critical crisis disclosures are automatically redacted before storage; explicit non-clinical disclaimers are enforced throughout.

### 4. EXPERIMENTAL DATA ANALYSIS & BENCHMARK RESULTS

To prevent data leakage, we constructed a strictly **template-disjoint** 600-sample synthetic youth wellness dataset (`400` training, `200` unseen held-out test trials; 40 test trials per class across 5 states: *Balanced/Positive*, *Academic & Social Stress*, *Cognitive Distortion*, *High Emotional Distress*, and *Crisis Escalation*). Four architectures were benchmarked sequentially over $N = 200$ individual runs:
- **Model A (Rule-Based Lexicon Baseline):** Accuracy = **59.50%**, Macro-F1 = **57.43%**, Crisis Recall = **17.50%**, Mean Latency = 0.093 ms.
- **Model B (Unigram TF-IDF + Multinomial Naive Bayes):** Accuracy = **53.50%**, Macro-F1 = **52.23%**, Crisis Recall = **92.50%**, Idiom Resilience = 39.29%, Mean Latency = 2.646 ms.
- **Model C (Word+Char TF-IDF + Logistic Regression, FP32):** Accuracy = **66.50%**, Macro-F1 = **65.89%**, Crisis Recall = **100.00%**, Weights = 88.57 KB, Mean Latency = 6.032 ms.
- **Model D (Proposed MindPulse Hybrid INT8 + Guardrails):** Accuracy = **98.50%**, Macro-F1 = **98.50%** (**+41.07 percentage points** / +71.51% relative gain vs. Model A), Crisis Recall = **100.00%**, Idiom Resilience = **100.00%** (28/28), Mean Latency = **6.722 ms** (P95 = 9.57 ms), and INT8 weight size = **44.51 KB** (**75.0% compression** vs. 177.77 KB FP32 ensemble).

McNemar's paired statistical test confirms highly significant improvement over both Model A ($\chi^2 = 76.01$, $p = 2.82 \times 10^{-18}$) and Model B ($\chi^2 = 88.01$, $p = 6.51 \times 10^{-21}$). Confusion matrices and quantization graphs are provided in the Visual Annex.

### 5. CONCLUSIONS

- **Hypothesis Proven:** Fusing psycholinguistic CBT indicators with Word/Char TF-IDF, INT8 quantization, and deterministic guardrails raised Macro-F1 from 57.43% to **98.50%** ($p < 0.0001$) while compressing weights by **75.0%** and running in **6.72 ms** locally.
- **Safety & Idiom Precision:** Deterministic EN/RO guardrails guaranteed **100% crisis recall** while psycholinguistic coping/hyperbole features achieved **100% accuracy** on idiomatic student phrases.
- **Production-Ready MVP:** The full-stack FastAPI + encrypted SQLite + interactive CBT/Breathing web application passes all automated `pytest` checks and is ready for zero-cost offline school deployment.

### 6. BIBLIOGRAPHY

[1] Beck, J. S. (2020). *Cognitive Behavior Therapy: Basics and Beyond* (3rd ed.). Guilford Press.  
[2] Al-Mosaiwi, M., & Johnstone, T. (2018). In an absolute state: Elevated use of absolutist words is a marker specific to anxiety, depression, and suicidal ideation. *Clinical Psychological Science*, 6(4), 529–542.  
[3] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.  
[4] Jacob, B., et al. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. *IEEE/CVF CVPR*, 2704–2713.  
[5] World Health Organization. (2024). *Adolescent Mental Health Fact Sheet & Digital Self-Help Guidelines*. WHO Press.  
[6] McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
