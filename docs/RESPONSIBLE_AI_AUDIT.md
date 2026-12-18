# Responsible AI, Ethics & Data Privacy Audit (MoldSEF & Infomatrix Criterion)

Mental wellness tools built for adolescents face strict ethical requirements. MindPulse enforces five non-negotiable engineering safeguards:

---

### 1. Non-Clinical Boundary & Anti-Diagnosis Guarantee
- MindPulse is explicitly framed in the UI, API (`/api/responsible-ai`), and documentation as a **non-clinical educational CBT and emotional-literacy companion**.
- It **never** diagnoses clinical disorders (e.g., Major Depressive Disorder, GAD), **never** recommends medication, and **never** claims to replace licensed psychologists or physicians.

### 2. Deterministic Crisis & Self-Harm Escalation Guardrails (`backend/crisis_guardrails.py`)
- Probabilistic ML/NLP classifiers must never be the sole safety net for acute crisis expressions.
- MindPulse executes a **deterministic bilingual (English & Romanian) guardrail layer** prior to ML inference in `<0.1 ms`, achieving **100% recall** on acute self-harm triggers (`N = 40/40` crisis trials) and surfacing verified Moldova & EU support channels:
  - **112** — Moldova & EU National Emergency Service (24/7)
  - **116 111** — *Telefonul Copilului* / Child Helpline Moldova (24/7 Free & Confidential)
  - **+373 60 806 623** — *Linia Verde Antisuicid* (*Pentru Viață*, Moldova)
  - **https://findahelpline.com** — Global Directory
- Educational exclusions (e.g., *"writing a research paper about suicide awareness"*) prevent false panic on academic assignments while preserving strict escalation on personal intent.

### 3. Local-Only Processing & At-Rest Encryption (`backend/database.py`)
- **Zero Cloud Leakage:** 100% of NLP inference runs locally on the user's CPU (`127.0.0.1:8080`). No journal text is ever sent to OpenAI, Gemini, or any external server.
- **Authenticated Encryption at Rest:** All stored reflections and CBT reframes are encrypted before hitting SQLite (`data/mindpulse.db`) using **Fernet (AES-128-CBC + HMAC-SHA256)** with a locally generated 256-bit key (`data/.mindpulse.key`).
- **Crisis Disclosure Redaction:** When a `critical` guardrail fires, raw user text is **redacted locally** before database insertion; only anonymized rule-trigger metadata and latency timestamps are written to `guardrail_audit_log`.

### 4. Human-in-the-Loop Validation & Interpretability
- Every prediction exposes its 5-class probability distribution, active psycholinguistic signals (e.g., `absolutist_ratio`, `catastrophizing_density`, `positive_coping_density`), and Socratic CBT questions so the user—and if shared voluntarily, a school counselor—understands *why* a suggestion appeared.

### 5. Cited Models, Frameworks, Datasets & Open-Source Licenses

| Component | Source / Author | License | Role in MindPulse |
| :--- | :--- | :--- | :--- |
| **CBT Cognitive Distortion Framework** | Beck, J. S. (2020), *Cognitive Behavior Therapy* | Academic Reference | Socratic reframing & 5 cognitive distortion categories |
| **Psycholinguistic Absolutist Markers** | Al-Mosaiwi & Johnstone (2018), *Clin. Psychol. Sci.* | Academic Reference | Feature engineering for rigid/absolutist phrasing |
| **scikit-learn & SciPy** | Pedregosa et al. (2011) | BSD-3-Clause | Word/Char TF-IDF, LogReg, SGD, metrics |
| **FastAPI & Uvicorn** | Sebastián Ramírez / Encode | MIT / BSD-3-Clause | Local REST API & static UI serving |
| **cryptography (Fernet)** | PyCA Developers | Apache-2.0 / BSD | Local AES-128-CBC + HMAC-SHA256 encryption |
| **Synthetic Youth Wellness Dataset v3.0** | Lavinia Portaresco (`data/generate_dataset.py`) | MIT | 400 train + 200 strictly unique independent non-PII test reflections |
