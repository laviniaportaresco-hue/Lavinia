const TAB_META = {
  checkin: ["Emotional Check-In & Cognitive Analysis", "Real-time local NLP + Psycholinguistic CBT engine with deterministic crisis guardrails"],
  cbt: ["CBT & Physiological Regulation Lab", "Guided breathing biofeedback, sensory grounding, and distress tracking"],
  journal: ["Encrypted Mood Journal & Analytics", "100% local SQLite storage with Fernet AES-128-CBC + HMAC-SHA256 encryption"],
  benchmarks: ["Scientific Benchmarks (N = 200 Unique Trials)", "Four architectures evaluated on 200 strictly independent held-out reflections"],
  roi: ["Economic ROI & School Deployment", "30-Point MoldSEF financial cost-benefit calculator (EUR)"],
  ethics: ["Responsible AI & Clinical Boundaries", "Privacy architecture, citations, open-source licenses, and safety guardrails"],
};

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${tab}`).classList.add("active");
    document.getElementById("pageTitle").textContent = TAB_META[tab][0];
    document.getElementById("pageSubtitle").textContent = TAB_META[tab][1];
    if (tab === "journal") loadJournalAndAnalytics();
    if (tab === "benchmarks") loadBenchmarks();
    if (tab === "roi") calculateRoi();
    if (tab === "ethics") loadResponsibleAi();
  });
});

// Sliders & Presets
const moodSlider = document.getElementById("moodSlider");
const stressSlider = document.getElementById("stressSlider");
moodSlider.addEventListener("input", () => (document.getElementById("moodValue").textContent = moodSlider.value));
stressSlider.addEventListener("input", () => (document.getElementById("stressValue").textContent = stressSlider.value));

document.querySelectorAll(".quick-samples .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.getElementById("reflectionInput").value = chip.dataset.sample;
  });
});

// Analyze Endpoint
document.getElementById("analyzeBtn").addEventListener("click", async () => {
  const text = document.getElementById("reflectionInput").value.trim();
  const feedback = document.getElementById("analysisFeedback");
  feedback.textContent = "";
  if (!text) {
    feedback.textContent = "Enter a reflection first.";
    return;
  }

  const btn = document.getElementById("analyzeBtn");
  btn.disabled = true;
  btn.textContent = "Analyzing locally...";

  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        mood_score: Number(moodSlider.value),
        stress_level: Number(stressSlider.value),
        save_to_journal: document.getElementById("saveJournalToggle").checked,
        reframe_note: document.getElementById("reframeInput").value.trim(),
      }),
    });
    if (!resp.ok) throw new Error("Analysis request failed");
    const data = await resp.json();
    renderAnalysisResult(data);
  } catch {
    feedback.textContent = "Could not analyze the reflection. Check the local server and try again.";
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze & Get CBT Guidance";
  }
});

function renderAnalysisResult(data) {
  document.getElementById("emptyResultState").classList.add("hidden");
  document.getElementById("populatedResultState").classList.remove("hidden");

  document.getElementById("resLabel").textContent = data.predicted_label;
  document.getElementById("resConfidence").textContent = `${(data.confidence * 100).toFixed(1)}%`;
  document.getElementById("latencyBadge").textContent = `${data.inference_latency_ms} ms | INT8`;

  // Crisis Guardrail Banner
  const g = data.guardrail;
  const crisisBox = document.getElementById("crisisAlertBox");
  if (g.triggered) {
    crisisBox.classList.remove("hidden");
    document.getElementById("crisisSeverityBadge").textContent = g.severity.toUpperCase();
    document.getElementById("crisisDisclaimer").textContent = g.disclaimer;
    document.getElementById("crisisHelplines").innerHTML = (g.helplines || [])
      .map(
        (h) => `
        <div class="helpline-card">
          <strong>${h.region}</strong><br />
          ${h.name}<br />
          <span style="color:#fca5a5;font-weight:700;">${h.contact}</span> (${h.availability})
        </div>`
      )
      .join("");
  } else {
    crisisBox.classList.add("hidden");
  }

  // Class Probabilities
  const probBars = document.getElementById("probBars");
  probBars.innerHTML = Object.entries(data.class_probabilities)
    .sort((a, b) => b[1] - a[1])
    .map(
      ([cls, prob]) => `
      <div class="prob-item">
        <div class="prob-label-row"><span>${cls}</span><span>${(prob * 100).toFixed(1)}%</span></div>
        <div class="prob-track"><div class="prob-fill" style="width:${(prob * 100).toFixed(1)}%"></div></div>
      </div>`
    )
    .join("");

  // CBT Guidance
  const cbt = data.cbt_guidance;
  document.getElementById("resDistortion").textContent = cbt.distortion_detected;
  document.getElementById("resDistortionDesc").textContent = cbt.distortion_description;
  document.getElementById("resSocratic").textContent = cbt.socratic_question;
  document.getElementById("resReframe").textContent = cbt.reframe_suggestion;
  document.getElementById("resExercise").textContent = cbt.recommended_exercise;
  document.getElementById("resSteps").innerHTML = cbt.steps.map((s) => `<li>${s}</li>`).join("");

  // Psycholinguistic Signals & Metadata
  const sigEntries = Object.entries(data.psycholinguistic_signals || {});
  document.getElementById("psychSignals").innerHTML = sigEntries.length
    ? sigEntries.map(([k, v]) => `<span class="signal-chip">${k}: ${v}</span>`).join("")
    : `<span class="signal-chip">No high-risk psycholinguistic flags</span>`;

  const m = data.model_metadata;
  document.getElementById("modelMetaText").textContent =
    `${m.architecture} | ${m.quantization} | Weights: ${m.int8_weight_kb} KB (vs ${m.fp32_weight_kb} KB FP32, -${m.weight_compression_pct}%)`;
}

// Breathing Pacer
let breathMode = "478";
let breathInterval = null;
let breathStartedAt = null;
let breathElapsedMs = 0;

document.querySelectorAll("[data-breath]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (breathInterval) return;
    breathElapsedMs = 0;
    document.getElementById("breathCycleCount").textContent = "Completed cycles: 0";
    document.querySelectorAll("[data-breath]").forEach((b) => b.classList.remove("active-mode"));
    btn.classList.add("active-mode");
    breathMode = btn.dataset.breath;
  });
});

document.getElementById("startBreathBtn").addEventListener("click", () => {
  if (breathInterval) return;
  const phases =
    breathMode === "478"
      ? [
          { label: "Inhale", cls: "inhale", sec: 4 },
          { label: "Hold", cls: "hold", sec: 7 },
          { label: "Exhale", cls: "exhale", sec: 8 },
        ]
      : [
          { label: "Inhale", cls: "inhale", sec: 4 },
          { label: "Hold", cls: "hold", sec: 4 },
          { label: "Exhale", cls: "exhale", sec: 4 },
          { label: "Hold", cls: "hold", sec: 4 },
        ];
  const cycleSeconds = phases.reduce((total, phase) => total + phase.sec, 0);
  const circle = document.getElementById("breathCircle");
  breathStartedAt = performance.now();

  const tick = () => {
    const elapsed = Math.floor((breathElapsedMs + performance.now() - breathStartedAt) / 1000);
    let offset = elapsed % cycleSeconds;
    for (const phase of phases) {
      if (offset < phase.sec) {
        circle.className = `breath-circle ${phase.cls}`;
        document.getElementById("breathPhase").textContent = phase.label;
        document.getElementById("breathTimer").textContent = `${phase.sec - offset}s`;
        break;
      }
      offset -= phase.sec;
    }
    document.getElementById("breathCycleCount").textContent = `Completed cycles: ${Math.floor(elapsed / cycleSeconds)}`;
  };
  tick();
  breathInterval = setInterval(tick, 250);
});

document.getElementById("stopBreathBtn").addEventListener("click", () => {
  clearInterval(breathInterval);
  breathInterval = null;
  if (breathStartedAt !== null) {
    breathElapsedMs += performance.now() - breathStartedAt;
    breathStartedAt = null;
  }
  document.getElementById("breathCircle").className = "breath-circle";
  document.getElementById("breathPhase").textContent = "Paused";
});

document.getElementById("logCbtBtn").addEventListener("click", async () => {
  const button = document.getElementById("logCbtBtn");
  const feedback = document.getElementById("cbtLogFeedback");
  const pre = Number(document.getElementById("preDistress").value);
  const post = Number(document.getElementById("postDistress").value);
  if (![pre, post].every((score) => Number.isInteger(score) && score >= 1 && score <= 10)) {
    feedback.textContent = "Enter whole distress scores from 1 to 10.";
    return;
  }

  const runningMs = breathStartedAt === null ? 0 : performance.now() - breathStartedAt;
  button.disabled = true;
  try {
    const resp = await fetch("/api/cbt-session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        exercise_type: breathMode === "478" ? "4-7-8 Breathing + Grounding" : "Box Breathing + Grounding",
        duration_seconds: Math.min(7200, Math.floor((breathElapsedMs + runningMs) / 1000)),
        pre_distress: pre,
        post_distress: post,
      }),
    });
    if (!resp.ok) throw new Error("CBT session request failed");
    const result = await resp.json();
    feedback.textContent = `Saved CBT session #${result.session_id} locally.`;
  } catch {
    feedback.textContent = "Could not save the session. Check the local server and try again.";
  } finally {
    button.disabled = false;
  }
});

// Journal & Analytics
async function loadJournalAndAnalytics() {
  const [aResp, eResp] = await Promise.all([fetch("/api/analytics"), fetch("/api/entries?limit=20")]);
  const analytics = await aResp.json();
  const entriesData = await eResp.json();

  document.getElementById("kpiTotal").textContent = analytics.total_entries;
  document.getElementById("kpiMood").textContent = analytics.total_entries ? `${analytics.average_mood}/10` : "—";
  document.getElementById("kpiStress").textContent = analytics.total_entries ? `${analytics.average_stress}/10` : "—";
  document.getElementById("kpiCbtDrop").textContent = analytics.cbt_sessions_completed ? `-${analytics.avg_cbt_distress_reduction}` : "—";
  document.getElementById("kpiGuardrails").textContent = analytics.guardrail_events_logged;
  document.getElementById("encSchemeLabel").textContent = analytics.encryption_scheme;

  renderTrendSvg(analytics.timeline || []);

  const list = document.getElementById("journalList");
  const entries = entriesData.entries || [];
  list.innerHTML = entries.length
    ? entries
        .map(
          (e) => `
        <div class="journal-item">
          <div class="journal-meta">
            <span><strong>${e.predicted_label}</strong> (${(e.confidence * 100).toFixed(1)}%) | Mood: ${e.mood_score}/10 | Stress: ${e.stress_level}/10</span>
            <span>${new Date(e.created_at).toLocaleString()}</span>
          </div>
          <p style="margin:8px 0 4px;">${escapeHtml(e.note)}</p>
          ${e.reframe_note ? `<p class="small" style="color:#5eead4;margin:2px 0;">Reframe: ${escapeHtml(e.reframe_note)}</p>` : ""}
          <div class="cipher-preview">Ciphertext (${e.encryption_algorithm}): ${escapeHtml(e.encrypted_preview)}</div>
        </div>`
        )
        .join("")
    : `<p class="muted">No saved check-ins yet. Analyze an entry on the Check-In tab to create your first encrypted log.</p>`;
}

document.getElementById("refreshJournalBtn").addEventListener("click", loadJournalAndAnalytics);

function renderTrendSvg(timeline) {
  const box = document.getElementById("trendChartContainer");
  if (!timeline.length) {
    box.innerHTML = `<p class="muted">Add at least one mood check-in to render your longitudinal trend chart.</p>`;
    return;
  }
  const w = 720, h = 180, pad = 28;
  const n = timeline.length;
  const xAt = (i) => (n === 1 ? w / 2 : pad + (i / (n - 1)) * (w - 2 * pad));
  const yAt = (v) => h - pad - ((v - 1) / 9) * (h - 2 * pad);
  const moodPts = timeline.map((p, i) => `${xAt(i)},${yAt(p.mood_score)}`).join(" ");
  const stressPts = timeline.map((p, i) => `${xAt(i)},${yAt(p.stress_level)}`).join(" ");

  box.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:190px;">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#334155" />
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#334155" />
      <polyline fill="none" stroke="#14b8a6" stroke-width="2.5" points="${moodPts}" />
      <polyline fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="5,4" points="${stressPts}" />
      ${timeline.map((p, i) => `<circle cx="${xAt(i)}" cy="${yAt(p.mood_score)}" r="4" fill="#14b8a6" />`).join("")}
      <text x="${pad + 8}" y="20" fill="#14b8a6" font-size="12">● Mood (1–10)</text>
      <text x="${pad + 120}" y="20" fill="#f59e0b" font-size="12">-- Stress (1–10)</text>
    </svg>`;
}

// Benchmarks Tab
async function loadBenchmarks() {
  const resp = await fetch("/api/benchmarks");
  if (!resp.ok) return;
  const data = await resp.json();
  const hv = data.hypothesis_validation;

  document.getElementById("mcnemarBadge").textContent =
    `McNemar χ² = ${hv.mcnemar_vs_baseline.chi2}, p = ${hv.mcnemar_vs_baseline.p_value_approx}`;

  document.getElementById("benchKpis").innerHTML = `
    <div class="kpi-card"><span class="muted small">Unique Held-Out Trials</span><strong>N = ${data.experiment_metadata.test_samples}</strong></div>
    <div class="kpi-card"><span class="muted small">Hybrid Macro-F1</span><strong>${(hv.mindpulse_hybrid_int8_macro_f1 * 100).toFixed(2)}%</strong></div>
    <div class="kpi-card"><span class="muted small">Gain vs Baseline</span><strong>+${hv.absolute_f1_gain_pts} pts</strong></div>
    <div class="kpi-card"><span class="muted small">Crisis Recall</span><strong>${(hv.crisis_recall_achieved * 100).toFixed(1)}%</strong></div>
    <div class="kpi-card"><span class="muted small">INT8 Compression</span><strong>-${hv.quantization_compression_pct}%</strong></div>
  `;

  const tbody = document.querySelector("#benchmarkTable tbody");
  tbody.innerHTML = data.models
    .map(
      (m, idx) => `
      <tr class="${idx === 3 ? "row-highlight" : ""}">
        <td><strong>${m.model_name}</strong></td>
        <td>${(m.accuracy * 100).toFixed(2)}%</td>
        <td>${(m.macro_f1 * 100).toFixed(2)}%</td>
        <td>${(m.crisis_recall * 100).toFixed(1)}%</td>
        <td>${(m.idiom_accuracy * 100).toFixed(1)}%</td>
        <td>${m.latency_mean_ms} ms</td>
        <td>${m.latency_p95_ms} ms</td>
        <td>${m.weight_footprint_kb} KB</td>
      </tr>`
    )
    .join("");
}

// Economic ROI Tab
async function calculateRoi() {
  const resp = await fetch("/api/roi", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      num_students: Number(document.getElementById("roiStudents").value),
      commercial_cost_per_student_eur: Number(document.getElementById("roiCommercialCost").value),
      counselor_hourly_rate_eur: Number(document.getElementById("roiHourlyRate").value),
      hours_saved_per_week: Number(document.getElementById("roiHoursSaved").value),
    }),
  });
  if (!resp.ok) {
    document.getElementById("roiBreakdown").textContent = "Check the calculator values and try again.";
    return;
  }
  const r = await resp.json();
  document.getElementById("roiCommVal").textContent = `€${r.annual_commercial_cost_eur.toLocaleString()}/yr`;
  document.getElementById("roiMpVal").textContent = `€${r.annual_mindpulse_cost_eur.toLocaleString()}/yr (€${r.per_student_mindpulse_cost_eur}/student)`;
  document.getElementById("roiPctVal").textContent = `${r.software_cost_reduction_pct}%`;
  document.getElementById("roiTotalVal").textContent = `€${r.total_annual_benefit_eur.toLocaleString()}/yr`;
  document.getElementById("roiBreakdown").innerHTML = `
    <li>Direct Software License Savings: <strong>€${r.annual_license_savings_eur.toLocaleString()} / year</strong></li>
    <li>Counselor Administrative Triage Time Saved: <strong>${r.annual_counselor_hours_saved} hours / academic year</strong></li>
    <li>Counselor Capacity Reallocated Value: <strong>€${r.counselor_time_value_eur.toLocaleString()} / year</strong></li>
    <li>Estimated Total Moldovan Lei Equivalent (~19.5 MDL/EUR): <strong>~${Number(r.total_annual_benefit_mdl || 0).toLocaleString()} MDL / year</strong></li>
  `;
}
document.getElementById("calcRoiBtn").addEventListener("click", calculateRoi);

// Responsible AI Tab
async function loadResponsibleAi() {
  const resp = await fetch("/api/responsible-ai");
  const d = await resp.json();
  document.getElementById("ethicsDisclaimer").textContent = d.non_clinical_disclaimer;
  document.getElementById("ethicsPrivacy").innerHTML = d.privacy_guarantees.map((p) => `<li>${p}</li>`).join("");
  document.getElementById("ethicsGuardrails").textContent = d.deterministic_guardrails;
  document.getElementById("ethicsCitations").innerHTML = d.cited_frameworks_and_licenses
    .map((c) => `<li><strong>${c.name}</strong> — ${c.type}</li>`)
    .join("");
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

// Health check on load
fetch("/api/health")
  .then((r) => r.json())
  .then((h) => {
    document.getElementById("engineStatusPill").innerHTML =
      `<span class="dot"></span><span>Ready (${h.train_time_ms} ms startup)</span>`;
  })
  .catch(() => {});
