# Economic Benefit & Return on Investment (ROI) Analysis (MoldSEF 30-Point Block)

## 1. Real-World Context in the Republic of Moldova
Public high schools and lyceums in Moldova typically serve **400–900 students** with **1–2 school psychologists**. Commercial youth mental wellness SaaS platforms, tele-counseling portals, and enterprise student-wellbeing monitoring tools charge per-seat recurring subscriptions (typically **€20–€35 / student / year**) and require cloud hosting, creating two barriers:
1. **Budgetary Barrier:** A 600-student school cannot afford €12,000–€21,000/year for wellness software alone.
2. **Privacy & Compliance Barrier:** Transmitting minor students' emotional journals to external third-party cloud APIs introduces severe GDPR/child-data governance costs.

---

## 2. Bill of Materials & Cost Comparison (600-Student Reference School)

| Cost Category | Commercial Cloud Youth Wellness SaaS | MindPulse Offline School Deployment | Difference / Savings |
| :--- | :---: | :---: | :---: |
| **Software Licensing (600 students)** | €24.00 / student / yr = **€14,400.00 / yr** | **€0.00 / yr** (100% Open-Source Python/MIT Stack) | **-€14,400.00 / yr** |
| **Cloud / LLM API Token Fees** | Included in SaaS or €1.50–€4.00 / student / yr | **€0.00 / yr** (44.51 KB INT8 local CPU inference) | **100% eliminated** |
| **Dedicated Hardware Purchase** | Standard school PCs / student devices | **€0.00** (Runs on existing school lab PCs/laptops) | **€0.00 CapEx** |
| **Local IT Maintenance & Backups** | Included in SaaS | **€120.00 / yr** (Estimated internal IT upkeep) | +€120.00 / yr |
| **Total Annual Software & Ops Cost** | **€14,400.00 / yr** | **€120.00 / yr** (€0.20 / student / yr) | **€14,280.00 / yr saved (99.17%)** |

---

## 3. School Counselor Time & Productivity ROI

Beyond direct software licensing savings, MindPulse reduces repetitive intake triage and psycho-education workload for school counselors (providing guided 4-7-8 breathing, cognitive distortion reframing, and non-clinical self-check logs):

- **Estimated Administrative & Screening Triage Saved:** `6.0 hours / week` across a `36-week` Moldovan academic year = **216.0 counselor hours / year**.
- **Valued Counselor Capacity Reallocated** (at an average regional specialist cost of **€14.00 / hour**):
  $$216.0\text{ hours} \times €14.00/\text{hr} = €3,024.00 / \text{year}$$
- **Total Combined Economic Value (600-Student School):**
  $$€14,280.00\text{ (Direct License Savings)} + €3,024.00\text{ (Reallocated Specialist Capacity)} = \mathbf{€17,304.00 / \text{year}}$$

---

## 4. Scalability Across 10 Municipal High Schools (6,000 Students)

| Metric | Single High School (600 Students) | 10-School District (6,000 Students) |
| :--- | :---: | :---: |
| **Commercial SaaS Cost** | €14,400 / yr | €144,000 / yr |
| **MindPulse Deployment Cost** | €120 / yr | €1,200 / yr |
| **Direct Annual Budget Saved** | **€14,280 / yr** | **€142,800 / yr** |
| **Payback Period** | **Immediate (Day 1, €0 CapEx)** | **Immediate (Day 1, €0 CapEx)** |

> Interactive verification: Launch `python main.py`, open the **Economic ROI (EUR)** tab (or call `POST /api/roi`) to adjust student counts, commercial rates, and counselor hours dynamically.
