# MindPulse — Privacy-First Youth Mental Wellness & Neuro-Emotional CBT Companion

> **Competition Track:** MoldSEF (Category III: Information Technology) & Infomatrix (Software Development) — Grade 12 Advanced R&D Track  
> **Repository:** `https://github.com/laviniaportaresco-hue/Lavinia.git`

---

## 1. Executive Summary & Scientific Hypothesis

Students face high academic stress, cognitive distortions (catastrophizing, all-or-nothing thinking, mind reading), and sleep deprivation, yet commercial cloud therapy/wellness platforms are prohibitively expensive for Moldovan schools (€20–€35/student/year) and transmit sensitive youth reflections to external servers.

**Scientific Hypothesis (MoldSEF Format):**
> *If we replace a standard rule-based affective lexicon baseline with a 100% offline **Hybrid Weighted Ensemble** combining multi-channel Word/Character TF-IDF representations, **16 psycholinguistic & CBT cognitive-distortion features**, **symmetric INT8 post-training weight quantization**, and a **deterministic bilingual (EN/RO) crisis-escalation guardrail layer**, then multi-class youth emotional distress & cognitive-distortion classification **Macro-F1** will improve by at least **+30 percentage points** over baseline while maintaining **100% crisis recall**, **<15 ms** single-entry CPU inference latency, and **75% classifier weight compression**.*

---

## 2. System Architecture Diagram

```mermaid
flowchart TD
    UI["Frontend Web UI (HTML5/CSS3/JS)\nCheck-In • Breathing Pacer • Journal • Benchmarks • ROI"] --> API["FastAPI REST Server (backend/server.py)"]
    API --> G["Layer 1: Deterministic Crisis Guardrails (EN/RO)\nbackend/crisis_guardrails.py (< 0.1 ms)"]
    G -- "Critical Trigger" --> H["Immediate Moldova/EU Helplines\n112 • 116 111 • +373 60 806 623"]
    G -- "Standard / Elevated" --> NLP["Layer 2: MindPulse Hybrid INT8 Engine\nWord/Char TF-IDF + 16 Psycholinguistic Features"]
    NLP --> CBT["Layer 3: Evidence-Based CBT Engine\nDistortion Detection + Socratic Reframing"]
    API --> DB["Layer 4: Local SQLite + Fernet Encryption\nAES-128-CBC + HMAC-SHA256 (data/mindpulse.db)"]
```

---

## 3. Team Role Division (MoldSEF & Infomatrix Requirement)

| Team Member | Role | Core Contributions |
| :--- | :--- | :--- |
| **Student A** (Lavinia Portaresco) | **Tech, Architecture & AI Lead** | Designed FastAPI REST backend (`backend/server.py`), Fernet AES-128 encrypted SQLite persistence (`backend/database.py`), deterministic EN/RO crisis guardrail layer (`backend/crisis_guardrails.py`), 16-feature psycholinguistic extractor, INT8 quantized hybrid NLP ensemble (`backend/nlp_engine.py`), and automated `pytest` + `N=200` benchmark harness. |
| **Student B** (Team Partner — *fill full name before registration*) | **Research, UI/UX & Economics Lead** | Conducted CBT literature review and dataset taxonomy design (`data/generate_dataset.py`), designed the responsive MindPulse dark-mode UI (`frontend/`), implemented the 4-7-8 / Box Breathing pacer and SVG longitudinal mood/stress chart, authored the 30-point Economic ROI model (`docs/ECONOMIC_ROI_ANALYSIS.md`), and formatted the MoldSEF 2-Page Abstract, Visual Annex, and Laboratory Logbook. |

---

## 4. Scientific Benchmark Results ($N = 200$ Unseen Held-Out Trials)

Evaluated on a strictly **template-disjoint** dataset (`400` training samples, `200` unseen held-out test trials across 5 classes, including idiomatic academic hyperbole like *"dead tired"* and *"homework is killing me"*):

| Model Architecture | Accuracy | Macro-F1 | Crisis Recall | Idiom Resilience | Mean Latency | Weight Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A:** Rule-Based Lexicon Baseline | 59.50% | 57.43% | 17.50% | 75.00% | 0.093 ms | 4.00 KB |
| **Model B:** Unigram TF-IDF + Multinomial NB | 53.50% | 52.23% | 92.50% | 39.29% | 2.646 ms | 12.19 KB |
| **Model C:** Word+Char TF-IDF + LogReg (FP32) | 66.50% | 65.89% | 100.00% | 53.57% | 6.032 ms | 88.57 KB |
| **Model D (Proposed):** MindPulse Hybrid INT8 + Guardrails | **98.50%** | **98.50%** | **100.00%** | **100.00%** | **6.722 ms** | **44.51 KB** (-75.0% vs FP32) |

- **Statistical Validation:** McNemar's paired test comparing Model D vs. Model A yields $\chi^2 = 76.0128$, $p = 2.818 \times 10^{-18}$ ($p < 0.01$); vs. Model B yields $\chi^2 = 88.0111$, $p = 6.509 \times 10^{-21}$.
- Reproduce all benchmarks and regenerate figures:
  ```bash
  python benchmarks/run_benchmarks.py
  ```

---

## 5. Economic Benefit & ROI Summary (30-Point MoldSEF Block)

For a typical **600-student Moldovan high school**:
- **Commercial Youth Wellness SaaS Benchmark:** €24.00 / student / year = **€14,400.00 / year**
- **MindPulse Offline School Deployment:** €120.00 / year local maintenance (€0.20 / student / year)
- **Software License Cost Reduction:** **99.17%** (**€14,280.00 / year saved**)
- **Counselor Triage Time Reallocated:** 6.0 hours/week × 36 weeks = **216.0 hours / year** (€3,024.00/year value at €14/hr)
- **Total Combined Annual School Benefit:** **€17,304.00 / year**

See [docs/ECONOMIC_ROI_ANALYSIS.md](docs/ECONOMIC_ROI_ANALYSIS.md) for the complete financial breakdown.

---

## 6. Responsible AI, Privacy & Clinical Safety

1. **Non-Clinical Boundary:** MindPulse is strictly an educational emotional-literacy and CBT self-reflection tool—never a medical diagnosis or therapy replacement.
2. **100% Local Processing & Encryption:** All inference runs offline on local CPU. Journal notes and CBT reframes are encrypted at rest using **Fernet (AES-128-CBC + HMAC-SHA256)** with a local device key (`data/.mindpulse.key`).
3. **Crisis Disclosure Redaction:** Critical self-harm inputs trigger immediate verified helplines (`112`, `116 111`, `Linia Verde Antisuicid +373 60 806 623`) and are automatically redacted before database persistence.

See [docs/RESPONSIBLE_AI_AUDIT.md](docs/RESPONSIBLE_AI_AUDIT.md) for full dataset, model, and license citations.

---

## 7. Quickstart & Verification

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run scientific benchmarks & generate charts (optional; results included)
python benchmarks/run_benchmarks.py

# 3. Run automated unit, security & API tests
pytest -v

# 4. Launch MindPulse (opens http://127.0.0.1:8080 automatically)
python main.py
```

---

## 8. Competition Documentation Package

- [MoldSEF 2-Page Abstract (Template A / Anexa 2)](docs/MOLDSEF_2PAGE_ABSTRACT.md)
- [1-Page Visual Annex & Charts (Anexa 2 Annex)](docs/VISUAL_ANNEX.md)
- [Dated Laboratory Logbook (Template B / Anexa 3)](docs/LABORATORY_LOGBOOK.md)
- [Full Research Paper](docs/FULL_RESEARCH_PAPER.md)
- [Economic ROI Analysis (30-Pt Block)](docs/ECONOMIC_ROI_ANALYSIS.md)
- [Responsible AI & Ethics Audit](docs/RESPONSIBLE_AI_AUDIT.md)
- [Stand Poster & 3-Min Bilingual Pitch Guide](docs/PITCH_AND_POSTER_GUIDE.md)
