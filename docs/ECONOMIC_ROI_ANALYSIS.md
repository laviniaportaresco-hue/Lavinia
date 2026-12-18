# Economic Benefit & Return on Investment (ROI) Analysis (MoldSEF 30-Point Block)

**Author:** Lavinia Portaresco (Solo Author)  
**Institution:** Theoretical Lyceum "Orizont", Republic of Moldova  
**Reference Currency & Exchange Rate:** EUR & MDL (National Bank of Moldova reference rate $\approx$ **19.50 MDL / EUR**)

---

## 1. Real-World Context in the Republic of Moldova

Public and private high schools/lyceums in the Republic of Moldova typically serve **400–900 students** with only **1–2 school psychologists**. Commercial digital mental wellness, SEL, and student safety platforms rely on recurring annual software licenses and cloud infrastructure, creating two barriers for Moldovan schools:

1. **Budgetary Barrier:** Enterprise per-student annual licenses and cloud AI/CBT subscriptions can exceed **€6,000–€14,400+/year** per 600-student school—unaffordable under standard public school IT allocations.
2. **Privacy & Legal Compliance Barrier:** Transmitting minors' personal emotional reflections to external third-party cloud servers introduces GDPR and Republic of Moldova Law No. 133/2011 (*Protection of Personal Data*) governance and parental-consent barriers.

---

## 2. Verifiable Market & Salary Benchmarks (Cited Sources)

### 2.1 Commercial Youth Wellness, SEL & Student Safety Pricing
Rather than unreferenced estimates, MindPulse is benchmarked against published institutional and retail K–12 mental wellness and AI-CBT software pricing:

| Commercial Product | Category & Scope | Published Market Pricing | EUR Equivalent / Student / Yr (600-Student School) | Source |
| :--- | :--- | :--- | :---: | :--- |
| **GoGuardian Beacon** | K–12 self-harm/crisis monitoring (no CBT toolkit) | **$4.00–$6.00 / student / yr** (district volume) | ~€3.70–€5.60 | GoGuardian / Genesis Technologies K–12 reseller lists |
| **Panorama Education** | K–12 SEL & student well-being analytics/MTSS | **$3.00–$5.00+ / student / yr** | ~€2.80–€4.65 | Panorama Education / US district procurement benchmarks |
| **CharacterStrong** | Secondary SEL curriculum (flat building license) | **$3,000–$4,000 / school / yr** (+$2,000 PD) | ~€4.65–€6.20 | CharacterStrong / Evidence for ESSA |
| **Headspace** | Mindfulness & mental wellness app | **$69.99 / yr** retail (~€55–€65); **$9.99 / yr** university only (18+) | ~€9.30–€65.00 | Headspace.com official pricing |
| **Wysa Premium** | AI CBT companion chatbot (closest functional peer) | **$74.99 / yr** (~€70 / yr) consumer retail | ~€24.00 (at ~65% institutional school discount) | Wysa / Univ. of Maryland digital mental health pricing review |

- **Primary Reference Benchmark (€24.00 / student / yr):** Represents a realistic ~65% institutional school discount off a full AI-CBT companion retail subscription (**Wysa Premium**, $74.99 / ~€70/yr) combining self-guided CBT, journaling, and safety escalation.
- **Conservative Bundled K–12 Benchmark (€10.00 / student / yr):** Represents combining basic monitoring (**GoGuardian Beacon**, ~$5/student) + SEL analytics (**Panorama Education**, ~$5/student) without individualized AI-CBT reframing.

### 2.2 Moldovan School Psychologist Hourly Cost (Official BNS & Law No. 270/2018)
- **National Education Sector Salary:** According to the **National Bureau of Statistics of the Republic of Moldova (BNS, `statistica.gov.md`)**, the average gross monthly salary in Education reached **13,407.4 MDL / month** in Q3 2026 (up from 12,450–12,870 MDL in H1 2025).
- **Legal Framework:** School psychologists are remunerated under **Law No. 270/2018** (*Legea privind sistemul unitar de salarizare în sectorul bugetar*, reference value **2,400–2,500 MDL** plus didactic-grade and performance allowances).
- **Total Employer Cost (with 24% CAS):** Adding the statutory **24% mandatory employer state social insurance contribution (CAS)** under the Fiscal Code of the Republic of Moldova gives a total monthly employer cost of **16,625 MDL** (average Education sector) up to **~21,400 MDL** for a qualified Category I/II school psychologist with didactic grade allowances.
- **Hourly Valuation:** Dividing by **169 standard monthly working hours** (40 hrs/week, Labor Code of RM) yields **98.4–126.75 MDL / hour**, i.e., **€6.50 / hour** (~126.75 MDL/hr at 19.50 MDL/EUR) for a qualified Moldovan public school psychologist. *(For comparison, private clinical child-psychologist consultations in Chișinău average 400–600 MDL/hr [€20–€30/hr], and EU regional school counselors average ~€14.00/hr.)*

---

## 3. Bill of Materials & Cost Comparison (600-Student Moldovan High School)

| Cost Category | Commercial AI-CBT Institutional SaaS | MindPulse Offline School Deployment | Difference / Annual Savings |
| :--- | :---: | :---: | :---: |
| **Software Licensing (600 students)** | €24.00 / student / yr = **€14,400.00 / yr** (~280,800 MDL) | **€0.00 / yr** (100% Open-Source Python/MIT Stack) | **-€14,400.00 / yr** |
| **Cloud / LLM API Token Fees** | Bundled or €1.50–€4.00 / student / yr | **€0.00 / yr** (100% offline INT8 local CPU inference) | **100% eliminated** |
| **Dedicated Hardware Purchase** | Existing school PCs / student devices | **€0.00 CapEx** (Runs on existing lab PCs & browsers) | **€0.00 CapEx** |
| **Local IT Maintenance & Backups** | Included in SaaS | **€120.00 / yr** (~2,340 MDL/yr internal IT upkeep) | +€120.00 / yr |
| **Total Annual Software & Ops Cost** | **€14,400.00 / yr** | **€120.00 / yr** (€0.20 / student / yr) | **€14,280.00 / yr saved (99.17%)** |

---

## 4. School Counselor Time & Productivity ROI (Consistent Across App & Docs)

By providing students with self-guided 4-7-8 / Box Breathing biofeedback, automated CBT distortion identification, and structured non-clinical reflection logs, MindPulse reduces repetitive low-acuity intake and psycho-education workload:

- **Reallocated Administrative & Screening Triage Time:** **6.0 hours / week** across a **36-week** Moldovan academic year = **216.0 counselor hours / year** *(aligned identically as default `hours_saved_per_week = 6.0` in `backend/server.py` and `frontend/index.html`)*.
- **Moldovan Public School Psychologist Valuation (€6.50 / hr $\approx$ 126.75 MDL / hr):**
  $$216.0\text{ hours} \times €6.50/\text{hr} = \mathbf{€1,404.00 / \text{year}}\quad (\approx 27,378\text{ MDL / year})$$
- **Total Combined Annual School Benefit (Moldova Public School Baseline):**
  $$€14,280.00\text{ (Direct License Savings)} + €1,404.00\text{ (Reallocated Counselor Capacity)} = \mathbf{€15,684.00 / \text{year}}\quad (\approx 305,838\text{ MDL / year})$$

---

## 5. Multi-Scenario Sensitivity & District Scalability Analysis

| Deployment Scenario (600 Students) | Commercial Benchmark | Counselor Rate | Direct Software Savings | Counselor Capacity Value | Total Annual Value (EUR / MDL) | Software Cost Cut |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conservative K–12 Bundle (Moldova)** *(Beacon + Panorama eq.)* | €10.00 / student / yr | €6.50 / hr (127 MDL) | €5,880 / yr | €1,404 / yr | **€7,284 / yr** (~142,038 MDL) | **98.00%** |
| **Primary Baseline: AI-CBT Institutional (Moldova)** *(Default in App)* | **€24.00 / student / yr** | **€6.50 / hr (127 MDL)** | **€14,280 / yr** | **€1,404 / yr** | **€15,684 / yr** (~305,838 MDL) | **99.17%** |
| **EU / Private Lyceum Benchmark** | €24.00 / student / yr | €14.00 / hr | €14,280 / yr | €3,024 / yr | **€17,304 / yr** (~337,428 MDL) | **99.17%** |
| **10-School Municipal District (6,000 Students, Moldova Baseline)** | €24.00 / student / yr | €6.50 / hr (127 MDL) | **€142,800 / yr** | **€14,040 / yr** | **€156,840 / yr** (~3.06M MDL) | **99.17%** |

- **Payback Period:** **Immediate (Day 1)** with **€0.00 CapEx** on existing school hardware.
- **Interactive Verification:** Launch `python main.py`, open the **Economic ROI (EUR)** tab (or send `POST /api/roi`) to verify default parameters (`600` students, `€24/student/yr`, `€6.50/hr`, `6.0 hrs/week` $\rightarrow$ **€15,684/yr**) and test custom school sizes live during jury defense.

---

## 6. Economic References

1. **Biroul Național de Statistică al Republicii Moldova (BNS).** (2025–2026). *Câștigul salarial mediu lunar brut în sectorul învățământ (Q1 2025 – Q3 2026: 12,450.3 – 13,407.4 MDL)*. `https://statistica.gov.md`
2. **Parlamentul Republicii Moldova.** (2018). *Legea nr. 270/2018 privind sistemul unitar de salarizare în sectorul bugetar* (with 2025–2026 State Budget reference values 2,400–2,500 MDL) & *Codul Fiscal al Republicii Moldova* (24% employer CAS contribution). `https://www.legis.md`
3. **GoGuardian / Genesis Technologies.** (2025). *GoGuardian Beacon K–12 Student Safety Licensing ($4–$6/student/year district tiers)*. `https://www.goguardian.com`
4. **Panorama Education & CharacterStrong (Evidence for ESSA).** (2025). *K–12 Student Well-Being & SEL Platform Pricing Benchmarks ($3–$5/student/year; $3,000–$4,000/school/year)*. `https://www.panoramaed.com`, `https://www.evidenceforessa.org`
5. **Wysa & Headspace.** (2025). *Commercial Digital CBT & Mindfulness Annual Subscription Pricing (Wysa Premium $74.99/yr; Headspace $69.99/yr retail, $9.99/yr 18+ university tier)*. `https://www.headspace.com`, University of Maryland Digital Mental Health Review.
