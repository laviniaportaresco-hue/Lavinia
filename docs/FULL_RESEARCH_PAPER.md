# Full Research Paper: MindPulse — Privacy-First INT8-Quantized Hybrid NLP & CBT Cognitive-Distortion Companion

**Author:** Lavinia Portaresco (Solo Author — Grade 12)  
**Institution:** Theoretical Lyceum "Orizont", Republic of Moldova  
**Competition:** MoldSEF (Category III: Information Technology) & Infomatrix (Software Development)

---

## Abstract

Adolescents experience frequent academic stress and cognitive distortions, yet commercial digital mental wellness platforms rely on recurring subscriptions (e.g., Wysa Premium at \$74.99/yr retail or ~€24/student/yr institutional tier; GoGuardian Beacon + Panorama Education bundles at ~€10+/student/yr) and transmit sensitive youth disclosures to external cloud servers. We present **MindPulse**, a 100% offline, Fernet-encrypted youth emotional wellness and Cognitive Behavioral Therapy (CBT) companion powered by a lightweight hybrid NLP architecture. MindPulse fuses multi-channel Word (1–2 n-gram) and Character-wb (3–5 n-gram) TF-IDF representations with 16 explicit psycholinguistic CBT features scaled via sparsity-preserving `MaxAbsScaler`, deploys a soft-voting ensemble (L2 Logistic Regression + Log-Loss SGDClassifier) compressed via symmetric post-training INT8 weight quantization, and enforces a sub-millisecond deterministic English/Romanian crisis guardrail layer prior to statistical inference. Evaluated across **200 strictly unique, individually authored independent held-out test trials** (zero template repetition, zero train/test overlap), MindPulse achieves **95.00% Accuracy**, **95.02% Macro-F1** (+50.15 percentage points over a rule-based lexicon baseline; McNemar $\chi^2 = 97.2336$, $p = 6.161 \times 10^{-23}$), **100.0% Crisis Recall**, **100.0% Crisis Precision** (0 false positives), **85.71% Idiomatic Hyperbole Resilience** (24/28), **4.173 ms** mean single-entry CPU latency (P95 = 4.901 ms), and **75.0%** classifier weight compression (**74.52 KB** vs. 297.81 KB FP32). Economic modeling grounded in official Moldovan BNS salary data and commercial K–12 SaaS pricing demonstrates a **99.17% software cost reduction** (€14,280/year direct savings) and **€15,684/year** (~305,838 MDL) total educational value for a 600-student Moldovan lyceum.

---

## 1. Introduction & Problem Statement

School psychologists in the Republic of Moldova routinely serve 400–900 students per institution, leaving everyday academic stress peaks (BAC/exam preparation, Olympiads, social pressure) unaddressed between appointments. Meanwhile, commercial cloud chatbots and naive rule-based bots fail three core youth-safety requirements:
1. **Privacy & Legal Risk:** Cloud APIs transmit minors' private reflections off-premise, conflicting with GDPR and Republic of Moldova Law No. 133/2011.
2. **Safety & Hallucination Risk:** Purely probabilistic classifiers or generative LLMs can miss implicit/bilingual crisis disclosures or generate unsafe non-clinical responses.
3. **Idiomatic Ambiguity:** Keyword heuristics routinely misclassify normal teenage hyperbole (*"this physics homework is killing me"*, *"dead tired after volleyball practice, yet proud"*) as acute self-harm, eroding student trust.

---

## 2. System Architecture & Engineering Methodology

MindPulse operates as a self-contained local web application (`127.0.0.1:8080`, protected by `TrustedHostMiddleware`) organized into four layers:
1. **Deterministic Crisis Guardrail Layer (`backend/crisis_guardrails.py`):** Evaluates bilingual EN/RO regular expressions and strict standalone academic-topic exclusions in `<0.1 ms` before ML execution. On critical trigger, it immediately surfaces Moldova Emergency (`112`), *Telefonul Copilului* (`116 111`), and *Linia Verde Antisuicid* (`+373 60 806 623`) while redacting raw crisis text prior to database insertion.
2. **Hybrid Psycholinguistic Feature Engineering (`backend/nlp_engine.py`):** Extracts 16 domain-general psycholinguistic indicators grounded in Beck's CBT taxonomy and LIWC affect categories (absolutist ratio, catastrophizing, mind reading, perfectionistic *should/must* statements, first-person singular ratio, negation, positive coping, academic stressors, somatic anxiety, emotional distress, idiomatic hyperbole, and stylistic features). Crucially, replacing mean-centered `StandardScaler` with sparsity-preserving **`MaxAbsScaler`** keeps absent lexicon features strictly at `0.0`, preventing negative-times-negative logit shifts from creating spurious Crisis Escalation false positives on neutral reflections.
3. **INT8-Quantized Soft-Voting Ensemble:** Combines L2 Logistic Regression (65% weight) and Log-Loss `SGDClassifier` (35% weight), quantized symmetrically post-training to `int8` weights with per-class FP32 scales (`QuantizedLinearHead`), compressing classifier weights from **297.81 KB (FP32)** to **74.52 KB (INT8)** (**-75.0%**).
4. **Encrypted Persistence & CBT Toolkit (`backend/database.py`, `backend/cbt_engine.py`, `frontend/`):** Uses local SQLite with **Fernet AES-128-CBC + HMAC-SHA256** authenticated encryption (`data/.mindpulse.key`), paired with an interactive 4-7-8 / Box Breathing pacer, 5-4-3-2-1 sensory grounding checklist, SVG mood/stress trend chart, and Thought Record reframe prompts.

---

## 3. Experimental Setup (Strictly Independent 200-Trial Protocol)

To address the statistical independence requirement of McNemar's paired test (preventing artificially inflated $p$-values from repeated word-substituted templates), `data/generate_dataset.py` constructs:
- **Training Split (`N = 400`):** 80 stratified synthetic entries per class derived from 40 diverse domain scenarios per class across 5 states (*Balanced/Positive*, *Academic & Social Stress*, *Cognitive Distortion*, *High Emotional Distress*, and *Crisis Escalation*).
- **Independent Held-Out Test Split (`N = 200`):** **200 strictly unique, individually authored student reflections** (40 per class; zero template reuse, zero exact overlap with training — enforced programmatically by assertion and verified in `tests/test_mindpulse.py`), including **28 unseen idiomatic hyperbole and educational-awareness edge cases** and bilingual EN/RO acute crisis disclosures.

---

## 4. Results, Ablation & Statistical Validation

Sequential single-entry CPU benchmarking (`benchmarks/run_benchmarks.py`) over $N = 200$ independent trials yielded:

| Model Architecture | Accuracy | Macro-F1 | Crisis Recall | Crisis Prec. | Idiom Acc. (28) | Mean Latency (P95) | Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A:** Rule-Based Lexicon Baseline | 43.50% | 44.87% | 27.50% | 84.62% | 42.86% (12/28) | 0.035 ms (0.055 ms) | 4.00 KB |
| **Model B:** Unigram TF-IDF + Multinomial NB | 87.50% | 87.16% | 100.00% | 97.56% | 67.86% (19/28) | 1.412 ms (1.544 ms) | 40.62 KB |
| **Model C:** Word+Char TF-IDF + LogReg (FP32) | 91.00% | 91.00% | 100.00% | 100.00% | 67.86% (19/28) | 3.457 ms (3.853 ms) | 165.84 KB |
| **Model D:** MindPulse Hybrid INT8 + Guardrails | **95.00%** | **95.02%** | **100.00%** | **100.00%** | **85.71%** (24/28) | **4.173 ms** (4.901 ms) | **74.52 KB** |

### 4.1 Per-Class F1 & Cross-Validation
Model D achieves strong separation across all five states: *Balanced / Positive* = **0.8889**, *Academic & Social Stress* = **0.9000**, *Cognitive Distortion* = **0.9877** (40/40 recall), *High Emotional Distress* = **0.9744** (100% precision), and *Crisis Escalation* = **1.0000** (40/40 recall, 40/40 precision). Five-fold stratified cross-validation on the 400 training entries achieves **96.75% ± 3.49%** Macro-F1.

### 4.2 Paired Statistical Significance (McNemar's Test)
On 200 strictly independent trials:
- **Model D vs. Model A (Baseline):** 105 vs. 2 discordant wins, $\chi^2 = 97.2336$, $p = 6.161 \times 10^{-23}$ ($p < 0.01$).
- **Model D vs. Model B (Naive Bayes):** 19 vs. 4 discordant wins, $\chi^2 = 8.5217$, $p = 0.003509$ ($p < 0.01$).
- **Model D vs. Model C (LogReg FP32):** 11 vs. 3 discordant wins, $\chi^2 = 3.5000$, $p = 0.06137$ — achieving **+4.02 pts Macro-F1** and **+17.85 pts Idiom Resilience** while cutting weight memory by **55.1%** (74.52 KB vs. 165.84 KB).

### 4.3 Hybrid Architecture Ablation Study

| Variant | Macro-F1 | Crisis Recall | Classifier Weights | Observation |
| :--- | :---: | :---: | :---: | :--- |
| **FP32 (No Guardrails)** | 94.52% | 97.50% (39/40) | 297.81 KB (304,960 B) | Pure statistical ensemble misses 1 unseen crisis phrasing |
| **INT8 (No Guardrails)** | 94.52% | 97.50% (39/40) | 74.52 KB (76,310 B) | **0.00% Macro-F1 degradation** at **-75.0%** weight memory |
| **INT8 + Guardrails (Model D)** | **95.02%** | **100.00%** (40/40) | **74.52 KB** (76,310 B) | Deterministic safety layer closes the final crisis recall gap with 0 FP |

---

## 5. Error Analysis & Limitations

Inspecting all **10 misclassifications out of 200** independent trials in Model D reveals zero safety failures (`0` Crisis false positives, `0` Crisis false negatives) and three interpretable linguistic patterns:
1. **Balanced vs. Academic Stress Boundary Overlap (7/10 errors):** Reflections combining academic nouns (*"revision checklist"*, *"English essay"*, *"debate team"*) with subtle positive affect (*"evening free to read"*, *"excited to polish"*) or vice-versa (*"Tight afternoon schedule"*, *"Pulled a late night finishing slides... killing me"*) sit near the decision boundary because school vocabulary dominates TF-IDF weights.
2. **Negated Positive Unigrams (2/10 errors):** Two *High Emotional Distress* reflections—such as *"Haven't felt rested or genuinely okay in weeks; every hour feels weighed down by quiet despair"* and *"My breathing turned shallow and frantic..."*—contained unigram tokens (`rested`, `breathing`) that overlap with the positive coping lexicon without syntactic negation-scope parsing.
3. **Hyperbolic Intensity Overlap (1/10 errors):** *"My sleep schedule is completely wrecked from juggling Olympiad training and regular homework"* triggered absolutist (`completely`) + catastrophizing (`wrecked`) cues, shifting an *Academic Stress* idiom into *Cognitive Distortion*.

**Resolution of Earlier Crisis False Positives:** In earlier iterations using mean-centered `StandardScaler`, non-crisis sentences lacking positive/academic hits produced negative z-scores across non-crisis features whose negative dot product with Crisis weights caused 2–3 false-positive Crisis alerts. Switching to sparsity-preserving `MaxAbsScaler` eliminated 100% of Crisis false positives (Crisis Precision: `95.24%` $\rightarrow$ **`100.00%`**).

---

## 6. Economic Impact & Conclusion

Grounded in published K–12 mental wellness pricing (Wysa Premium, GoGuardian Beacon, Panorama Education, CharacterStrong, Headspace) and official Moldovan BNS Education salary + 24% CAS employer data (€6.50/hr $\approx$ 126.75 MDL/hr), MindPulse reduces software costs by **99.17%** (€14,280/yr saved) and reallocates **216 counselor hours/yr** (€1,404/yr), delivering **€15,684/yr (~305,838 MDL)** in annual value per 600-student school (€7,284/yr under a conservative €10/student K–12 bundle). Future work includes negation-scope dependency features for bag-of-words coping terms and formal IRB/parental-consent longitudinal school counselor pilots.
