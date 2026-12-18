# Template A: MoldSEF 2-Page Abstract (Anexa 2 Standard)

> **Print Formatting Note:** Exported as `docs/MindPulse_MoldSEF_2Page_Abstract.pdf` and `docs/MindPulse_MoldSEF_2Page_Abstract.docx` using **Times New Roman, 12 pt**, A4 vertical orientation, strictly 2 pages (< 1 MB). Attach `docs/MindPulse_MoldSEF_Visual_Annex.pdf` as the separate 1-page graphical annex (< 1 MB).

---

**THEMATIC CATEGORY:** III. Information Technology  
**PROJECT TITLE:** MindPulse: A Privacy-First, INT8-Quantized Hybrid NLP & CBT Cognitive-Distortion Companion with Deterministic Youth Crisis Guardrails  
**AUTHOR:** Lavinia PORTARESCO (Solo Author)  
**GRADE:** Grade 12  
**INSTITUTION:** Theoretical Lyceum "Orizont", Republic of Moldova

---

### 1. AIM OF THE RESEARCH & SCIENTIFIC HYPOTHESIS

Adolescents in secondary education face rising academic burnout and cognitive distortions, yet commercial mental wellness platforms depend on recurring cloud subscriptions and transmit sensitive student reflections to remote servers. Meanwhile, naive keyword-based wellness bots fail to distinguish colloquial youth idioms (e.g., *"this physics homework is killing me"*, *"dead tired after volleyball, yet proud"*) from genuine emotional crisis, producing false alarms alongside dangerous missed disclosures.

**Scientific Hypothesis:** *Replacing a standard rule-based affective lexicon baseline with a 100% offline Hybrid Weighted Ensemble combining multi-channel Word/Character TF-IDF representations, 16 explicit psycholinguistic CBT cognitive-distortion features (scaled via sparsity-preserving `MaxAbsScaler`), post-training symmetric INT8 weight quantization, and a deterministic bilingual (EN/RO) crisis-escalation guardrail will improve multi-class emotional distress classification Macro-F1 by at least 30 percentage points over baseline while maintaining 100% crisis recall, sub-15 ms single-entry CPU inference latency, and a 75% reduction in classifier weight memory.*

### 2. TOPICALITY, SCIENTIFIC VALUE & ECONOMIC APPLICABILITY

Youth mental wellness is a pressing educational need in the Republic of Moldova, where 1–2 school psychologists routinely serve 400–900 students without scalable offline triage tools. Published commercial K–12 safety/SEL suites cost \$4–\$6/student/year for monitoring alone (GoGuardian Beacon) or \$3–\$5+/student/year for SEL dashboards (Panorama Education), while AI-CBT companion apps such as Wysa Premium retail at \$74.99/year (~€70/yr; ~€24/student/year under ~65% institutional school discounting) and raise GDPR and Republic of Moldova Law No. 133/2011 child-privacy concerns.

**Economic Benefit (30-Point Analysis):** Deploying MindPulse offline on existing school lab PCs incurs **€0 CapEx** and **€120/year** estimated internal IT upkeep (€0.20/student/year for a 600-student lyceum) versus **€14,400/year** for a €24/student/year commercial AI-CBT institutional tier—yielding a **99.17% software cost reduction (€14,280/year saved)**. Automated non-clinical CBT self-regulation and structured check-ins reallocate **6.0 counselor hours/week** (216 hours over a 36-week academic year). Using official National Bureau of Statistics (BNS, Q3 2026) Education salary data (13,407.4 MDL/month gross), Law No. 270/2018 didactic allowances, and Moldova's 24% employer CAS contribution (~126.75 MDL/hr $\approx$ **€6.50/hr** at 19.50 MDL/EUR), this reallocated capacity represents **€1,404/year** (~27,378 MDL), for a **total annual school benefit of €15,684/year (~305,838 MDL)**—scaling to €7,284/year under a conservative €10/student K–12 bundle and €156,840/year across a 10-school district.

### 3. METHODOLOGY, ARCHITECTURE & EQUIPMENT USED

MindPulse was independently engineered in Python 3.12 using FastAPI, scikit-learn, NumPy/SciPy, Cryptography (Fernet), and a zero-dependency HTML5/CSS3/JS frontend running strictly offline on local CPU (`127.0.0.1:8080`, hardened via `TrustedHostMiddleware`). Its four-layer pipeline (Visual Annex, Fig. 1) comprises:
1. **Deterministic Crisis Guardrail Layer (`backend/crisis_guardrails.py`):** Runs bilingual (EN/RO) regex patterns and strict standalone educational-topic exclusions in `<0.1 ms` prior to ML inference, immediately surfacing verified helplines (`112`, `116 111`, *Linia Verde Antisuicid* `+373 60 806 623`).
2. **Hybrid Psycholinguistic Feature Fusion (`backend/nlp_engine.py`):** Fuses Word (1–2 n-gram) and Character-wb (3–5 n-gram) TF-IDF (`min_df=2`, `sublinear_tf=True`) with **16 interpretable psycholinguistic CBT features** scaled via sparsity-preserving `MaxAbsScaler` (eliminating zero-feature z-score shift that caused crisis false positives under mean-centered `StandardScaler`).
3. **INT8-Quantized Soft-Voting Ensemble:** Combines L2 Logistic Regression (65% weight) and Log-Loss SGDClassifier (35% weight), compressed post-training from FP32 to symmetric INT8 (`coef_int8` + per-class FP32 scales).
4. **Encrypted Persistence & CBT Toolkit:** Encrypts journal notes and reframes at rest via **Fernet (AES-128-CBC + HMAC-SHA256)** using a device-local key, redacts critical crisis text before SQLite storage, and provides 4-7-8 / Box Breathing biofeedback and Socratic CBT Thought Records.

### 4. EXPERIMENTAL DATA ANALYSIS & BENCHMARK RESULTS

To guarantee statistical independence for paired hypothesis testing, we evaluated four architectures across **200 strictly unique, individually authored held-out student reflections** (40 per class across *Balanced/Positive*, *Academic & Social Stress*, *Cognitive Distortion*, *High Emotional Distress*, and *Crisis Escalation*; zero template repetition, zero train/test overlap, including 28 unseen idiomatic & educational edge cases; 400-sample training split):
- **Model A (Rule-Based Lexicon Baseline):** Accuracy = **43.50%**, Macro-F1 = **44.87%**, Crisis Recall = **27.50%** (11/40), Idiom Resilience = **42.86%** (12/28), Mean Latency = 0.035 ms, Weights = 4.00 KB.
- **Model B (Unigram TF-IDF + Multinomial NB):** Accuracy = **87.50%**, Macro-F1 = **87.16%**, Crisis Recall = **100.00%**, Crisis Precision = 97.56%, Idiom Resilience = **67.86%** (19/28), Mean Latency = 1.412 ms, Weights = 40.62 KB.
- **Model C (Word+Char TF-IDF + Logistic Regression, FP32):** Accuracy = **91.00%**, Macro-F1 = **91.00%**, Crisis Recall = **100.00%**, Crisis Precision = 100.00%, Idiom Resilience = **67.86%** (19/28), Mean Latency = 3.457 ms, Weights = 165.84 KB.
- **Model D (Proposed MindPulse Hybrid INT8 + Guardrails):** Accuracy = **95.00%** (190/200), Macro-F1 = **95.02%** (**+50.15 percentage points** / +111.77% relative gain vs. Model A), Crisis Recall = **100.00%** (40/40), Crisis Precision = **100.00%** (0 false positives), Idiom Resilience = **85.71%** (24/28), Mean Latency = **4.173 ms** (P95 = 4.901 ms), and INT8 weights = **74.52 KB** (**75.0% compression** vs. 297.81 KB FP32 ensemble; 55.1% smaller than Model C).

McNemar's paired test on the 200 independent trials confirms statistically significant improvement over both Model A ($\chi^2 = 97.2336$, $p = 6.161 \times 10^{-23}$) and Model B ($\chi^2 = 8.5217$, $p = 0.003509$, $p < 0.01$). Training 5-fold stratified CV reached **96.75% ± 3.49%** Macro-F1. Ablation confirms **0.00%** Macro-F1 loss from FP32 $\rightarrow$ INT8 quantization (94.52% $\rightarrow$ 94.52%) while adding deterministic guardrails lifted Crisis Recall from 97.50% to **100.00%** and Macro-F1 to **95.02%**. Error analysis of the remaining 10/200 errors identified benign boundary overlap between Balanced and Academic Stress (7/10) and negated-positive unigrams (2/10), with zero crisis errors.

### 5. CONCLUSIONS

- **Hypothesis Proven:** Fusing 16 `MaxAbsScaler` psycholinguistic CBT features with Word/Char TF-IDF, symmetric INT8 quantization, and deterministic EN/RO guardrails raised Macro-F1 by **+50.15 pts** (44.87% $\rightarrow$ **95.02%**, $p = 6.16 \times 10^{-23}$) while compressing weights by **75.0%** (`74.52 KB`) and running in **4.17 ms** offline.
- **Zero-Error Safety & Strong Idiom Resilience:** Guaranteed **100% Crisis Recall & 100% Crisis Precision** alongside **85.71%** accuracy on unseen idioms (+42.85 pts vs. baseline, +17.85 pts vs. LogReg).
- **Verified Production MVP:** All 12 automated `pytest` tests pass (covering encryption, crisis redaction, zero-leakage dataset integrity, and REST endpoints), ready for zero-CapEx Moldovan school deployment.

### 6. BIBLIOGRAPHY

[1] Beck, J. S. (2020). *Cognitive Behavior Therapy: Basics and Beyond* (3rd ed.). Guilford Press.  
[2] Al-Mosaiwi, M., & Johnstone, T. (2018). In an absolute state: Elevated use of absolutist words is a marker specific to anxiety, depression, and suicidal ideation. *Clinical Psychological Science*, 6(4), 529–542.  
[3] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.  
[4] Jacob, B., et al. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. *IEEE/CVF CVPR*, 2704–2713.  
[5] Biroul Național de Statistică al Republicii Moldova (BNS). (2026). *Câștigul salarial mediu lunar în învățământ (statistica.gov.md)* & *Legea nr. 270/2018 privind sistemul unitar de salarizare în sectorul bugetar*.  
[6] McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
