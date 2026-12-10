# MindPulse — 1-Page Visual Annex (MoldSEF Anexa 2 Graphical Supplement)

> **Instructions:** Print or export this document on a single A4 page (< 1 MB) alongside the 2-Page Abstract.

---

### Figure 1: MindPulse 4-Layer Privacy-First System Architecture

```mermaid
flowchart LR
    A["Student Reflection Input\n(Offline Web UI)"] --> B["Layer 1: Deterministic Crisis Guardrail\n(EN/RO Regex < 0.1 ms)"]
    B -- "Crisis Flag" --> C["Helpline Escalation\n112 / 116 111 / +373 60 806 623\n+ Auto-Redaction"]
    B -- "Safe / Elevated" --> D["Layer 2: Hybrid Feature Fusion\nWord+Char TF-IDF + 16 CBT Features"]
    D --> E["Layer 3: INT8 Quantized Ensemble\n(65% LogReg + 35% SGD, 44.5 KB)"]
    E --> F["Layer 4: CBT Protocol & Fernet DB\n(AES-128-CBC + HMAC-SHA256)"]
```

---

### Figure 2: 4-Model Performance Benchmark ($N = 200$ Unseen Held-Out Trials)

![MindPulse 4-Model Comparison](figures/model_comparison.png)

---

### Figure 3: 5-Class Confusion Matrix (Model A Baseline vs. Model D MindPulse Hybrid INT8)

![Confusion Matrix Comparison](figures/confusion_matrices.png)

---

### Figure 4: Single-Entry CPU Latency & INT8 Weight Compression (-75.0%)

![Latency and INT8 Quantization](figures/latency_and_quantization.png)
