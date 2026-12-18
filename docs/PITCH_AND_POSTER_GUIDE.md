# MindPulse — A0 Poster Blueprint & 3-Minute Bilingual Defense Script

**Author:** Lavinia Portaresco (Solo Author — Grade 12)  
**Institution:** Theoretical Lyceum "Orizont", Republic of Moldova  
**Print-Ready Poster Files:** `docs/MindPulse_A0_Poster.pdf` (A0 vertical, 841 × 1189 mm, print-ready vector/high-DPI) and `docs/MindPulse_A0_Poster.png` (high-resolution preview/print image — zero prohibited logos or competition medals).

---

## 1. A0 Poster Content Architecture (Synced to `docs/MindPulse_A0_Poster.pdf`)

1. **Header Banner:** *MindPulse: Privacy-First INT8 Hybrid NLP & CBT Youth Companion* — Lavinia Portaresco | Grade 12 | Theoretical Lyceum "Orizont", Republic of Moldova | Category III: Information Technology.
2. **Block 1 — Problem & Scientific Hypothesis:** 1–2 school psychologists per 400–900 students; commercial AI-CBT SaaS costs ~€24/student/yr (€14,400/yr) and leaks minor data to external clouds; naive bots misread teen idioms. Hypothesis: Hybrid INT8 + 16 `MaxAbsScaler` psycholinguistic CBT features + EN/RO guardrails boosts Macro-F1 by $\ge +30$ pts, 100% crisis recall, `<15 ms` CPU latency, and `-75%` weight memory.
3. **Block 2 — 4-Layer Offline System Architecture:** Layer 1 Deterministic EN/RO Crisis Guardrail (`<0.1 ms`), Layer 2 Word+Char TF-IDF + 16 Psycholinguistic CBT Features (`MaxAbsScaler`), Layer 3 INT8 Soft-Voting Ensemble (65% LogReg + 35% SGD, `74.52 KB`), Layer 4 CBT Protocol & Fernet AES-128-CBC + HMAC-SHA256 SQLite DB.
4. **Block 3 — Scientific Benchmarks ($N = 200$ Independent Trials):** Embedded `model_comparison.png`, `confusion_matrices.png`, and `latency_and_quantization.png`. Macro-F1: **44.87% $\rightarrow$ 95.02%** (**+50.15 pts**, McNemar $\chi^2 = 97.23$, $p = 6.16 \times 10^{-23}$); Crisis Recall & Precision: **100.0% / 100.0%** (0 FP / 0 FN); Idiom Resilience: **85.71%** (24/28); Mean Latency: **4.17 ms** (P95 = 4.90 ms); INT8 Compression: **-75.0%** (`297.81 KB` $\rightarrow$ `74.52 KB`, 0.00% F1 loss).
5. **Block 4 — Economic ROI (30-Point MoldSEF Block, Cited Sources):** Commercial AI-CBT institutional tier (€24/student/yr, ~65% off Wysa Premium \$74.99/yr): **€14,400/yr** vs. MindPulse offline local maintenance: **€120/yr** (**99.17% software cost cut**, €14,280/yr saved) + **216 counselor hours/yr** valued at **€6.50/hr** (~126.75 MDL/hr from BNS Q3 2026 + Law No. 270/2018 + 24% CAS) = **€1,404/yr** $\rightarrow$ **€15,684/yr (~305,838 MDL/yr)** total school value (€0 CapEx, Day-1 payback).
6. **Block 5 — Responsible AI, Error Analysis & Conclusions:** Strictly non-clinical; zero cloud calls; Fernet AES-128 encryption + local crisis redaction; verified Moldova helplines (`112`, `116 111`, `+373 60 806 623`); 12/12 `pytest` tests passing; transparent error analysis of all 10/200 benign boundary errors.

---

## 2. 3-Minute Jury Pitch Script (English)

> **[0:00–0:35 | Hook & Problem]**  
> "Good morning, esteemed jury. My name is Lavinia Portaresco, Grade 12 at Theoretical Lyceum 'Orizont'. In Moldovan high schools, one or two school psychologists often support 600 or more students. Commercial AI-CBT platforms like Wysa retail around 70 euros a year—roughly 24 euros per student even with school volume discounts, or 14,400 euros annually for one lyceum—while transmitting teenagers' private thoughts to cloud servers. Meanwhile, simple keyword bots fail dangerously on teen slang: they panic over *'this physics homework is killing me'* while missing real crisis disclosures."
>
> **[0:35–1:25 | Scientific Hypothesis & Engineering]**  
> "I independently engineered **MindPulse**—a 100% offline, Fernet-encrypted neuro-emotional and CBT companion. My scientific hypothesis was that fusing Word and Character TF-IDF with 16 psycholinguistic CBT features, post-training symmetric INT8 weight quantization, and a deterministic English/Romanian crisis guardrail would boost Macro-F1 by at least 30 percentage points while staying under 15 milliseconds on local CPU. A key engineering discovery during error analysis was replacing mean-centered `StandardScaler` with sparsity-preserving `MaxAbsScaler`, which eliminated 100% of crisis false positives."
>
> **[1:25–2:15 | Experimental Proof ($N = 200$ Independent Trials)]**  
> "To ensure valid independent statistical testing with zero template leakage, I built 200 completely unique, individually authored held-out student reflections including 28 unseen idioms and bilingual edge cases. While the rule-based baseline scored only 44.87% Macro-F1 and missed 72.5% of crisis cases, MindPulse achieved **95.02% Macro-F1**—a **+50.15 percentage-point gain**, McNemar $p = 6.16 \times 10^{-23}$—with **100% crisis recall**, **100% crisis precision**, **85.7% idiom resilience**, and **4.17 milliseconds** average latency, while INT8 quantization compressed weights by **75%** down to **74.5 kilobytes** with zero F1 loss."
>
> **[2:15–3:00 | Cited Economic ROI, Ethics & Live Demo]**  
> "Economically, MindPulse cuts school software costs by **99.17%**, saving 14,280 euros per year. Combining that with 216 reallocated counselor hours valued at Moldova's official BNS and Law 270/2018 employer rate of 6.50 euros—about 127 lei—per hour yields **15,684 euros, or over 305,000 lei per school annually** with zero hardware cost. Ethically, it is strictly non-clinical, encrypts every journal entry locally with AES-128 Fernet, redacts crisis text before storage, and immediately displays Moldova's `112`, `116 111`, and *Linia Verde* helplines. Thank you—I welcome your questions and a live demo!"

---

## 3. Rezumat Prezentare 3 Minute (Română — pentru MoldSEF)

> „Bună ziua, stimate juriu! Mă numesc Lavinia Portaresco, elevă în clasa a XII-a la Liceul Teoretic «Orizont». În școlile din Republica Moldova, un singur psiholog școlar deservește frecvent între 500 și 800 de elevi, iar platformele comerciale de tip AI-CBT costă în jur de 24 EUR per elev anual la tarif instituțional (14.400 EUR/an pentru un liceu cu 600 de elevi) și transmit reflecțiile sensibile ale minorilor în cloud. Am dezvoltat individual **MindPulse** — un asistent 100% offline de sprijin emoțional și restructurare cognitivă CBT, criptat local cu Fernet AES-128.
>
> Ipoteza mea științifică a fost confirmată pe un set independent de **200 de reflecții unice** (fără repetare de șabloane și fără scurgere de date): combinarea vectorilor TF-IDF (cuvinte și caractere) cu 16 trăsături psiholingvistice CBT scalate prin `MaxAbsScaler`, cuantizarea simetrică INT8 și stratul determinist de siguranță bilingv (RO/EN) a crescut scorul Macro-F1 de la **44,87% la 95,02%** (**+50,15 puncte procentuale**, testul McNemar $\chi^2 = 97,23$, $p = 6,16 \times 10^{-23}$), cu **100% sensibilitate și 100% precizie la criză** (zero alarme false), **85,7% reziliență la expresii idiomatice**, latență medie de **4,17 ms** și compresie a ponderilor de **75%** (74,5 KB, fără nicio pierdere de acuratețe).
>
> Din punct de vedere economic, raportat la tarifele comerciale reale și la costul salarial oficial BNS / Legea 270/2018 + 24% CAS (~127 MDL sau 6,50 EUR/oră), MindPulse reduce costurile software cu **99,17%** și generează o valoare totală estimată la **15.684 EUR/an (~305.838 MDL/an)** per liceu cu zero investiție hardware, respectând integral etica AI și confidențialitatea elevilor.”
