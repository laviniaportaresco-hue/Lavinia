# MindPulse — Privacy-First Youth Mental Wellness & Neuro-Emotional CBT Companion

> **Competition Track:** MoldSEF (Category III: Information Technology) & Infomatrix (Software Development) — Grade 12 Advanced R&D Track  
> **Author:** Lavinia Portaresco (Solo Author — Grade 12, Theoretical Lyceum "Orizont", Republic of Moldova)  
> **Repository:** `https://github.com/laviniaportaresco-hue/Lavinia.git`

---

## 1. Executive Summary & Scientific Hypothesis

Students face high academic stress, cognitive distortions (catastrophizing, all-or-nothing thinking, mind reading), and sleep deprivation, yet commercial cloud therapy/wellness platforms are prohibitively expensive for Moldovan schools (e.g., Wysa Premium at \$74.99/yr retail or ~€24/student/yr institutional tier; bundled K–12 safety/SEL suites at €10+/student/yr) and transmit sensitive youth reflections to external servers.

**Scientific Hypothesis (MoldSEF Format):**
> *If we replace a standard rule-based affective lexicon baseline with a 100% offline **Hybrid Weighted Ensemble** combining multi-channel Word/Character TF-IDF representations, **16 psycholinguistic & CBT cognitive-distortion features** (sparsity-preserving `MaxAbsScaler`), **symmetric INT8 post-training weight quantization**, and a **deterministic bilingual (EN/RO) crisis-escalation guardrail layer**, then multi-class youth emotional distress & cognitive-distortion classification **Macro-F1** will improve by at least **+30 percentage points** over baseline while maintaining **100% crisis recall**, **<15 ms** single-entry CPU inference latency, and **75% classifier weight compression**.*

---

## 2. System Architecture Diagram

```mermaid
flowchart TD
    UI["Frontend Web UI (HTML5/CSS3/JS)\nCheck-In • Breathing Pacer • Journal • Benchmarks • ROI"] --> API["FastAPI REST Server (backend/server.py)"]
    API --> G["Layer 1: Deterministic Crisis Guardrails (EN/RO)\nbackend/crisis_guardrails.py (< 0.1 ms)"]
    G -- "Critical Trigger" --> H["Immediate Moldova/EU Helplines\n112 • 116 111 • +373 60 806 623"]
    G -- "Standard / Elevated" --> NLP["Layer 2: MindPulse Hybrid INT8 Engine\nWord/Char TF-IDF + 16 Psycholinguistic Features (MaxAbsScaler)"]
    NLP --> CBT["Layer 3: Evidence-Based CBT Engine\nDistortion Detection + Socratic Reframing"]
    API --> DB["Layer 4: Local SQLite + Fernet Encryption\nAES-128-CBC + HMAC-SHA256 (data/mindpulse.db)"]
```

---

## 3. Authorship & Individual Responsibility (Solo-Author Track)

| Author | Track & Role | Complete Individual Contributions |
| :--- | :--- | :--- |
| **Lavinia Portaresco** *(Grade 12, Theoretical Lyceum "Orizont", Republic of Moldova)* | **Solo Author — Full-Stack, AI/NLP, UI/UX, Economics & Research Lead** | Designed and implemented the entire MindPulse system independently: FastAPI REST backend (`backend/server.py`), Fernet AES-128-CBC + HMAC-SHA256 encrypted SQLite persistence (`backend/database.py`), deterministic EN/RO crisis guardrail layer (`backend/crisis_guardrails.py`), 16-feature psycholinguistic extractor, INT8-quantized LogReg+SGD hybrid NLP ensemble (`backend/nlp_engine.py`), 200-sample strictly independent held-out evaluation suite (`data/generate_dataset.py`), automated `pytest` + statistical benchmark harness (`benchmarks/run_benchmarks.py`), responsive 6-tab dark-mode web UI with 4-7-8 / Box Breathing pacer and SVG mood/stress chart (`frontend/`), cited Moldova/EUR Economic ROI analysis (`docs/ECONOMIC_ROI_ANALYSIS.md`), and all MoldSEF/Infomatrix competition deliverables (Abstract, Visual Annex, Full Paper, Logbook, and A0 Poster). |

---

## 4. Scientific Benchmark Results ($N = 200$ Independent Held-Out Trials)

Evaluated on **200 strictly unique, individually authored held-out student reflections** (`400` training samples, `200` unique test samples across 5 classes — zero template repetition and zero train/test overlap, including **28 unseen idiomatic hyperbole & educational awareness edge cases**):

| Model Architecture | Accuracy | Macro-F1 | Crisis Recall | Crisis Precision | Idiom Resilience | Mean Latency (P95) | Weight Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A:** Rule-Based Lexicon Baseline | 43.50% | 44.87% | 27.50% | 84.62% | 42.86% (12/28) | 0.035 ms (0.055 ms) | 4.00 KB |
| **Model B:** Unigram TF-IDF + Multinomial NB | 87.50% | 87.16% | 100.00% | 97.56% | 67.86% (19/28) | 1.412 ms (1.544 ms) | 40.62 KB |
| **Model C:** Word+Char TF-IDF + LogReg (FP32) | 91.00% | 91.00% | 100.00% | 100.00% | 67.86% (19/28) | 3.457 ms (3.853 ms) | 165.84 KB |
| **Model D (Proposed):** MindPulse Hybrid INT8 + Guardrails | **95.00%** | **95.02%** | **100.00%** | **100.00%** | **85.71%** (24/28) | **4.173 ms** (4.901 ms) | **74.52 KB** (-75.0% vs FP32) |

- **Hypothesis Validation:** **+50.15 percentage points** (+111.77% relative gain) Macro-F1 over Model A — decisively exceeding the $\ge +30$ pt threshold — with **100.0% Crisis Recall**, **100.0% Crisis Precision** (0 FP / 0 FN), **4.173 ms** mean CPU latency (< 15 ms), and **75.0%** INT8 compression (`297.81 KB` FP32 $\rightarrow$ `74.52 KB` INT8, with **0.00%** quantization Macro-F1 degradation in ablation).
- **Statistical Validation (Independent Trials):** McNemar's paired test comparing Model D vs. Model A yields $\chi^2 = 97.2336$, $p = 6.161 \times 10^{-23}$ ($p < 0.01$); vs. Model B yields $\chi^2 = 8.5217$, $p = 0.003509$ ($p < 0.01$). 5-fold stratified CV on the training split achieves **96.75% ± 3.49%** Macro-F1.
- Reproduce all benchmarks and regenerate figures:
  ```bash
  python benchmarks/run_benchmarks.py
  ```

---

## 5. Economic Benefit & ROI Summary (30-Point MoldSEF Block)

For a typical **600-student Moldovan high school** (consistent across `backend/server.py`, `frontend/index.html`, and `docs/ECONOMIC_ROI_ANALYSIS.md`):
- **Commercial AI-CBT Institutional Benchmark:** €24.00 / student / year (~65% institutional discount off Wysa Premium \$74.99/yr retail) = **€14,400.00 / year** (~280,800 MDL)
- **MindPulse Offline School Deployment:** €120.00 / year local IT maintenance (€0.20 / student / year, €0 CapEx)
- **Direct Software License Savings:** **99.17% cost reduction** (**€14,280.00 / year saved**)
- **Moldovan School Psychologist Capacity Reallocated:** `6.0 hours/week × 36 weeks` = **216.0 hours / year** valued at **€6.50 / hr** (~126.75 MDL/hr total employer cost derived from BNS Q3 2026 Education gross salary 13,407.4 MDL + Law No. 270/2018 + 24% employer CAS) = **€1,404.00 / year** (~27,378 MDL)
- **Total Combined Annual School Benefit (Moldova Baseline):** **€15,684.00 / year** (~305,838 MDL / year) *(sensitivity range: €7,284/yr conservative K–12 bundle up to €17,304/yr EU/private benchmark)*.

See [docs/ECONOMIC_ROI_ANALYSIS.md](docs/ECONOMIC_ROI_ANALYSIS.md) for full market citations (GoGuardian Beacon, Panorama Education, CharacterStrong, Headspace, Wysa, BNS, Law No. 270/2018).

---

## 6. Responsible AI, Privacy & Clinical Safety

1. **Non-Clinical Boundary:** MindPulse is strictly an educational emotional-literacy and CBT self-reflection tool—never a medical diagnosis or therapy replacement.
2. **100% Local Processing & Encryption:** All inference runs offline on local CPU (`127.0.0.1:8080`, enforced via `TrustedHostMiddleware`). Journal notes and CBT reframes are encrypted at rest using **Fernet (AES-128-CBC + HMAC-SHA256)** with a local device key (`data/.mindpulse.key`).
3. **Crisis Disclosure Redaction:** Critical self-harm inputs trigger immediate verified helplines (`112`, `116 111`, `Linia Verde Antisuicid +373 60 806 623`) and are automatically redacted before database persistence.

See [docs/RESPONSIBLE_AI_AUDIT.md](docs/RESPONSIBLE_AI_AUDIT.md) for full dataset, model, and license citations.

---

## 7. Quickstart & Verification

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run scientific benchmarks & generate charts (optional; results included)
python benchmarks/run_benchmarks.py

# 3. Run automated unit, security, dataset-independence & API tests (12 tests)
pytest -v

# 4. Launch MindPulse (opens http://127.0.0.1:8080 automatically)
python main.py
```

---

## 8. Competition Documentation & Print-Ready Package

- **Print-Ready Deliverables (PDF / DOCX / A0 Poster):**
  - [MoldSEF 2-Page Abstract (PDF, A4, Times New Roman 12pt, < 1 MB)](docs/MindPulse_MoldSEF_2Page_Abstract.pdf) & [Word (.docx)](docs/MindPulse_MoldSEF_2Page_Abstract.docx)
  - [MoldSEF 1-Page Visual Annex (PDF, A4, < 1 MB)](docs/MindPulse_MoldSEF_Visual_Annex.pdf)
  - [Print-Ready A0 Stand Poster (PDF)](docs/MindPulse_A0_Poster.pdf) & [High-Res PNG](docs/MindPulse_A0_Poster.png)
- **Markdown Source Package:**
  - [MoldSEF 2-Page Abstract (Template A / Anexa 2)](docs/MOLDSEF_2PAGE_ABSTRACT.md)
  - [1-Page Visual Annex & Charts (Anexa 2 Annex)](docs/VISUAL_ANNEX.md)
  - [Dated Laboratory Logbook (Template B / Anexa 3)](docs/LABORATORY_LOGBOOK.md)
  - [Full Research Paper (with Error Analysis & Ablation)](docs/FULL_RESEARCH_PAPER.md)
  - [Economic ROI Analysis (30-Pt Block with Cited Sources)](docs/ECONOMIC_ROI_ANALYSIS.md)
  - [Responsible AI & Ethics Audit](docs/RESPONSIBLE_AI_AUDIT.md)
  - [Stand Poster & 3-Min Bilingual Pitch Guide](docs/PITCH_AND_POSTER_GUIDE.md)
