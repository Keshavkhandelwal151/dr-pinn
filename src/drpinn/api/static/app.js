// DR-PINN website controller. Every grade, probability, map and metric shown here comes from the
// server (/api/analyse, /api/metrics, /api/simulate); nothing is typed in by hand.
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v, d = 1) => (v == null ? "—" : (100 * v).toFixed(d) + " %");
  const num = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));
  const GRADE_NAMES = ["0 · No DR", "1 · Mild", "2 · Moderate", "3 · Severe", "4 · Proliferative"];

  // ---------------------------------------------------------------- tabs
  const switchTab = (tabId) => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".view-section").forEach((s) => s.classList.toggle("active", s.id === tabId));
    window.scrollTo({ top: 0, behavior: "smooth" });
  };
  document.querySelectorAll(".tab-btn").forEach((btn) => (btn.onclick = () => switchTab(btn.dataset.tab)));
  if ($("btnGoToWorkstation")) $("btnGoToWorkstation").onclick = () => switchTab("tab-workstation");

  // ---------------------------------------------------------------- layers
  let activeOverlay = "fundus";
  const overlayIds = ["viewVesselOverlay", "viewWssOverlay", "viewGradcamOverlay"];
  const maskIds = ["viewVesselMask", "viewWssMask", "viewGradcamMask"];
  const setImg = (id, b64) => {
    const el = $(id);
    if (!el) return;
    if (b64) { el.src = "data:image/png;base64," + b64; el.dataset.ready = "1"; }
    else { el.removeAttribute("src"); el.dataset.ready = ""; }
  };
  const LEGENDS = {
    fundus: ["Original photo. Pick U-Net Vessels, WSS Heatmap or Grad-CAM to see the model layers.", "② Model layer only (pick a layer above)"],
    vessels: [`<b>U-Net vessels:</b> <span style="color:#ef4444;font-weight:bold;">● arteries</span> &nbsp;|&nbsp; <span style="color:#3b82f6;font-weight:bold;">● veins</span> &nbsp;|&nbsp; white = vessel, type unsure &nbsp;|&nbsp; <span style="color:#22c55e;font-weight:bold;">○ optic disc (estimated)</span>`,
      "② Vessel map only"],
    wss: [`<b>Wall-shear-stress ranking:</b> brighter = a vessel segment in this patch was more often among the 10 % highest-stress segments of its tree, over the Monte Carlo samples. A research ranking under assumed boundary conditions, not a measurement.`,
      "② Shear ranking only"],
    gradcam: [`<b>Grad-CAM:</b> warm areas raised the model's probability of referable DR (grade ≥ 2) the most.`, "② Grad-CAM only"],
  };
  function setLayer(layer) {
    activeOverlay = layer;
    document.querySelectorAll(".layer-pill").forEach((p) => p.classList.remove("active"));
    [...overlayIds, ...maskIds].forEach((id) => $(id) && ($(id).style.display = "none"));
    const btn = { fundus: "btnLayerFundus", vessels: "btnLayerVessels", wss: "btnLayerWSS", gradcam: "btnLayerGradCAM" }[layer];
    $(btn).classList.add("active");
    const idx = { vessels: 0, wss: 1, gradcam: 2 }[layer];
    let missing = false;
    if (idx !== undefined) {
      [overlayIds[idx], maskIds[idx]].forEach((id) => {
        const el = $(id);
        if (el && el.dataset.ready) el.style.display = "block"; else missing = true;
      });
    }
    const [legend, title] = LEGENDS[layer];
    $("viewportLegendBar").innerHTML = `<span>${legend}</span>` +
      (missing && lastResult ? `<br><span style="color:#b91c1c;">Not available for this photo: ${esc(layerDetail(layer))}</span>` :
       missing ? `<br><span style="color:var(--ink-muted);">Run the analysis to see this layer.</span>` : "");
    if ($("lblIsolatedTitle")) $("lblIsolatedTitle").textContent = title;
  }
  function layerDetail(layer) {
    const d = lastResult || {};
    const part = { vessels: d.vessels, wss: d.shear, gradcam: d.triage }[layer] || {};
    return part.detail || "no output";
  }
  $("btnLayerFundus").onclick = () => setLayer("fundus");
  $("btnLayerVessels").onclick = () => setLayer("vessels");
  $("btnLayerWSS").onclick = () => setLayer("wss");
  $("btnLayerGradCAM").onclick = () => setLayer("gradcam");
  $("maskBgSlider").oninput = (e) => ($("viewMaskPlaceholder").style.opacity = e.target.value / 100);
  $("canvasOpacitySlider").oninput = (e) => overlayIds.forEach((id) => ($(id).style.opacity = e.target.value / 100));

  // ---------------------------------------------------------------- vitals (not used by the models)
  function recalcVitals() {
    const sys = Number($("inpPatientSys").value) || 120;
    const dia = Number($("inpPatientDia").value) || 80;
    const iop = Number($("inpPatientIOP").value) || 15;
    const map = dia + (sys - dia) / 3.0;
    const opp = (2.0 / 3.0) * map - iop;
    $("liveOppValue").textContent = opp.toFixed(1) + " mmHg";
    const b = $("liveOppStatus");
    b.textContent = `Mean arterial pressure ${map.toFixed(1)} mmHg; OPP = ⅔ × MAP − IOP`;
    b.style.color = "var(--ink-muted)";
    if ($("rngMap")) { $("rngMap").value = Math.round(map); $("rngIop").value = Math.round(iop); }
  }
  ["inpPatientAge", "inpPatientSys", "inpPatientDia", "inpPatientHbA1c", "inpPatientIOP"].forEach((id) => {
    if ($(id)) $(id).addEventListener("input", recalcVitals);
  });

  // ---------------------------------------------------------------- results
  let lastResult = null;
  let currentFile = null;
  let currentName = "";
  let currentTruth = null;  // {grade, role} when the photo comes with a dataset label

  function clearResults(msg) {
    lastResult = null;
    [...overlayIds, ...maskIds].forEach((id) => setImg(id, null));
    $("triageVerdictTitle").textContent = msg || "No photo analysed yet";
    $("triageActionBadge").textContent = "—";
    $("triageActionBadge").className = "badge badge-normal";
    $("pReferableVal").textContent = "—";
    $("pReferableFill").style.width = "0%";
    $("detailScorecard").style.display = "none";
  }

  function showResult(d) {
    lastResult = d;
    const t = d.triage || {};
    if (t.available) {
      $("triageVerdictTitle").textContent = "Grade " + t.grade + " · " + (t.grade_name || "");
      const thr = t.operating_point?.referral_threshold;
      const refer = t.priority === "higher priority";
      $("triageActionBadge").textContent = t.priority?.startsWith("not assessed") ? "Not assessed" : refer ? "Refer: higher priority" : "Lower priority";
      $("triageActionBadge").className = "badge " + (refer ? "badge-urgent" : t.notes?.length ? "badge-warn" : "badge-normal");
      $("pReferableVal").textContent = num(t.p_referable, 2);
      $("pReferableFill").style.width = Math.min(100, Math.round(100 * t.p_referable)) + "%";
      $("pReferableThreshold").textContent = thr != null ? `Referral threshold ${num(thr, 2)} (fixed on validation for ≥ ${pct(t.operating_point.target_sensitivity, 0)} sensitivity)` : "";
      setImg("viewGradcamOverlay", t.gradcam_png);
      setImg("viewGradcamMask", t.gradcam_mask_png);
      const probs = t.grade_probabilities || [];
      $("gradeProbBars").innerHTML = probs.map((p, g) => `
        <div style="display:flex;align-items:center;gap:8px;margin:3px 0;">
          <span style="width:110px;${g === t.grade ? "font-weight:600;" : ""}">${GRADE_NAMES[g]}</span>
          <div class="progress-track" style="flex:1;margin:0;"><div class="progress-fill" style="width:${(100 * p).toFixed(1)}%;"></div></div>
          <span style="width:52px;text-align:right;font-family:var(--font-mono);">${pct(p)}</span>
        </div>`).join("");
    } else {
      $("triageVerdictTitle").textContent = "Grading not available";
      $("triageActionBadge").textContent = "No model";
      $("triageActionBadge").className = "badge badge-warn";
      $("gradeProbBars").innerHTML = `<span style="color:#b91c1c;">${esc(t.detail)}</span>`;
    }
    const v = d.vessels || {}, sh = d.shear || {};
    setImg("viewVesselOverlay", v.overlay_png);
    setImg("viewVesselMask", v.mask_png);
    setImg("viewWssOverlay", sh.overlay_png);
    setImg("viewWssMask", sh.heatmap_png);

    const notes = [];
    if (currentTruth) {
      const g = currentTruth.grade;
      const verdict = g == null || !t.available ? "" : (g === t.grade ? " ✓ same as predicted" :
        ` ✗ predicted ${t.grade}` + ((g >= 2) === (t.priority === "higher priority") ? " (referral decision still right)" : " (referral decision wrong)"));
      notes.push(`<b>Dataset label:</b> ${g == null ? "no DR grade" : "grade " + g}${verdict}` +
        (currentTruth.role ? `<br><span style="color:var(--ink-muted);">${esc(currentTruth.role)}</span>` : ""));
    }
    if (t.available) {
      notes.push(`Uncertainty (normalised entropy): <b>${num(t.uncertainty, 2)}</b>` +
        (t.operating_point?.uncertainty_limit != null ? ` (limit ${num(t.operating_point.uncertainty_limit, 2)})` : ""));
      (t.notes || []).forEach((n) => notes.push(`<span style="color:#7d5e1f;">⚠ ${esc(n)}</span>`));
    }
    if (d.quality?.flags?.length) notes.push(`Photo quality flags: ${esc(d.quality.flags.join(", "))}`);
    if (v.available) notes.push(`Vessels cover ${pct(v.vessel_fraction_of_fov)} of the field of view`);
    else notes.push(`Vessels: ${esc(v.detail || "not available")}`);
    if (sh.available) {
      const tr = sh.trees || {};
      notes.push(`Shear ranking: ${sh.patches_analysed} patches; artery tree ${tr.artery?.solved}/${tr.artery?.segments} segments solved, vein tree ${tr.vein?.solved}/${tr.vein?.segments}`);
    } else notes.push(`Shear ranking: ${esc(sh.detail || "not available")}`);
    if (d.disc?.available) notes.push(`Optic disc: ${esc(d.disc.source)}`);
    if (d.seconds) notes.push(`Time: ${num(d.seconds.total, 1)} s`);
    $("triageNotes").innerHTML = notes.map((n) => `<div>${n}</div>`).join("");
    $("detailScorecard").style.display = "";
    // after an analysis, show a model layer straight away rather than the bare photo
    setLayer(activeOverlay === "fundus" && v.overlay_png ? "vessels" : activeOverlay);
  }

  let requestId = 0;  // only the newest request may update the page (clicking photos quickly)
  async function analyse(file, name) {
    const my = ++requestId;
    const btn = $("btnExecuteAnalysis");
    btn.disabled = true;
    btn.textContent = "Running analysis…";
    $("viewportLegendBar").innerHTML = `<span style="color:var(--brand-accent);font-weight:600;">Running the models on ${esc(name)}: grading, vessel segmentation and the blood-flow Monte Carlo (about 10–60 s on a CPU)…</span>`;
    const fd = new FormData();
    fd.append("image", file);
    try {
      const res = await fetch("/api/analyse", { method: "POST", body: fd });
      const d = await res.json();
      if (my !== requestId) return;  // a newer photo was chosen meanwhile
      if (!res.ok) throw new Error(d.detail || "server error " + res.status);
      showResult(d);
    } catch (err) {
      if (my !== requestId) return;
      console.error(err);
      clearResults("Analysis failed");
      $("viewportLegendBar").innerHTML = `<span style="color:#b91c1c;">The analysis failed: ${esc(err.message)}</span>`;
    } finally {
      if (my === requestId) {
        btn.disabled = false;
        btn.textContent = "Run Physics & Triage Analysis";
      }
    }
  }

  function loadPhoto(file, name, url, truth = null) {
    currentTruth = truth;
    currentFile = file;
    currentName = name;
    $("viewFundusBase").src = url;
    if ($("viewMaskPlaceholder")) $("viewMaskPlaceholder").src = url;
    clearResults("Press “Run” to analyse this photo");
    setLayer("fundus");
  }

  // upload
  const dz = $("mainDropzone"), fi = $("mainFileInput");
  dz.onclick = () => fi.click();
  fi.onchange = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    document.querySelectorAll(".sample-chip-card").forEach((c) => c.classList.remove("active"));
    loadPhoto(f, f.name, URL.createObjectURL(f));
    analyse(f, f.name);
  };
  ["dragenter", "dragover"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((n) => dz.addEventListener(n, (e) => { e.preventDefault(); dz.classList.remove("dragover"); }));
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (!f) return;
    document.querySelectorAll(".sample-chip-card").forEach((c) => c.classList.remove("active"));
    loadPhoto(f, f.name, URL.createObjectURL(f));
    analyse(f, f.name);
  });

  $("btnExecuteAnalysis").onclick = () => {
    if (currentFile) analyse(currentFile, currentName);
    else $("viewportLegendBar").innerHTML = `<span style="color:#b91c1c;">Upload a photo or pick a sample first.</span>`;
  };

  // samples: real photos listed by /api/samples, analysed live
  async function loadSamples() {
    const row = $("sampleChipsRow");
    let items = [];
    try { items = await (await fetch("/api/samples")).json(); } catch (e) { /* none */ }
    if (!items.length) { row.innerHTML = `<div style="font-size:12px;color:var(--ink-muted);">No sample photos installed; upload your own.</div>`; return; }
    row.innerHTML = "";
    items.forEach((it) => {
      const card = document.createElement("div");
      card.className = "sample-chip-card";
      const g = it.true_grade;
      const cls = g == null ? "badge-normal" : g >= 3 ? "badge-urgent" : g >= 2 ? "badge-warn" : "badge-normal";
      card.innerHTML = `<div class="sample-chip-info"><span class="sample-mini-dot" style="background:#7d5e1f;"></span>
        <div><div class="sample-mini-title">${esc(it.title)}</div><div class="sample-mini-tag">${esc(it.source || "")}</div></div></div>
        ${g == null ? "" : `<span class="badge ${cls}" title="Grade given by the dataset's graders">True grade ${g}</span>`}`;
      card.onclick = async () => {
        document.querySelectorAll(".sample-chip-card").forEach((c) => c.classList.remove("active"));
        card.classList.add("active");
        const url = "/static/samples/" + it.file;
        const blob = await (await fetch(url)).blob();
        const f = new File([blob], it.file, { type: blob.type || "image/jpeg" });
        loadPhoto(f, it.title, url, it.true_grade == null ? null : { grade: it.true_grade, role: it.source });
        analyse(f, it.title);
      };
      row.appendChild(card);
    });
  }


  // ---------------------------------------------------------------- your datasets (data/splits/manifest.csv)
  const ds = { offset: 0, limit: 30, total: 0 };
  async function loadDatasets() {
    let st;
    try { st = await (await fetch("/api/datasets")).json(); } catch (e) { return; }
    if (!st.available) { $("datasetStatus").textContent = st.detail; return; }
    $("datasetStatus").textContent = `${st.photos} photos in ${st.data_dir}`;
    $("datasetControls").style.display = "";
    const names = Object.keys(st.counts);
    $("dsDataset").innerHTML = `<option value="">all datasets</option>` + names.map((n) => `<option>${esc(n)}</option>`).join("");
    const splits = [...new Set(names.flatMap((n) => Object.keys(st.counts[n])))];
    $("dsSplit").innerHTML = `<option value="">any split</option>` + splits.map((n) => `<option>${esc(n)}</option>`).join("");
    if (names.includes("IDRiD")) { $("dsDataset").value = "IDRiD"; }
    ["dsDataset", "dsSplit", "dsGrade"].forEach((id) => ($(id).onchange = () => { ds.offset = 0; listDataset(); }));
    $("dsPrev").onclick = () => { ds.offset = Math.max(0, ds.offset - ds.limit); listDataset(); };
    $("dsNext").onclick = () => { if (ds.offset + ds.limit < ds.total) { ds.offset += ds.limit; listDataset(); } };
    $("dsRandom").onclick = async () => {
      if (!ds.total) return;
      const r = await (await fetch(dsQuery(Math.floor(Math.random() * ds.total), 1))).json();
      if (r.items[0]) openDatasetPhoto(r.items[0]);
    };
    listDataset();
  }
  function dsQuery(offset, limit) {
    const q = new URLSearchParams({ dataset: $("dsDataset").value, split: $("dsSplit").value, offset, limit });
    if ($("dsGrade").value !== "") q.set("grade", $("dsGrade").value);
    return "/api/datasets/photos?" + q;
  }
  async function listDataset() {
    const r = await (await fetch(dsQuery(ds.offset, ds.limit))).json();
    ds.total = r.total;
    $("dsPage").textContent = r.total ? `${ds.offset + 1}–${Math.min(ds.offset + ds.limit, r.total)} of ${r.total}` : "no photos";
    $("dsList").innerHTML = "";
    r.items.forEach((it) => {
      const row = document.createElement("div");
      row.style.cssText = "display:flex;justify-content:space-between;gap:8px;padding:5px 8px;font-size:12px;cursor:pointer;border-bottom:1px solid var(--border);" + (it.exists ? "" : "opacity:.45;");
      row.innerHTML = `<span>${esc(it.dataset)} · ${esc(it.image_id)} <span style="color:var(--ink-muted);">(${esc(it.split)})</span></span>` +
        `<span style="font-family:var(--font-mono);">${it.dr_grade == null ? "—" : "grade " + it.dr_grade}</span>`;
      row.title = it.exists ? it.role : "file missing on this computer";
      if (it.exists) row.onclick = () => openDatasetPhoto(it);
      $("dsList").appendChild(row);
    });
  }
  async function openDatasetPhoto(it) {
    document.querySelectorAll(".sample-chip-card").forEach((c) => c.classList.remove("active"));
    const url = "/api/datasets/photo/" + it.id;
    const blob = await (await fetch(url)).blob();
    const name = `${it.dataset} ${it.image_id}`;
    const f = new File([blob], it.image_id + (blob.type === "image/png" ? ".png" : ".jpg"), { type: blob.type });
    loadPhoto(f, name, URL.createObjectURL(blob), { grade: it.dr_grade, role: it.role });
    analyse(f, name);
  }
  // ---------------------------------------------------------------- what-if simulator (server solves it)
  let simTimer = null;
  async function updateSim() {
    const s = Number($("rngStenosis").value), m = Number($("rngMap").value), i = Number($("rngIop").value);
    $("dspSimStenosis").textContent = s + " %";
    $("dspSimMap").textContent = m + " mmHg";
    $("dspSimIop").textContent = i + " mmHg";
    clearTimeout(simTimer);
    simTimer = setTimeout(async () => {
      try {
        const res = await fetch("/api/simulate", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ stenosis_pct: s, map_mmhg: m, iop_mmhg: i }) });
        const r = await res.json();
        if (!res.ok) throw new Error(JSON.stringify(r.detail));
        $("dspSimOpp").innerHTML = `${r.opp_mmhg} <span style="font-size:13px;font-weight:400;color:var(--ink-muted);">mmHg</span>`;
        $("simFeedbackText").innerHTML =
          `Narrowing one branch by <b>${r.stenosis_pct}%</b> changes the wall shear stress in that segment to <b>${r.stenosed_segment_wss_ratio}×</b> its value before ` +
          `(${r.stenosed_segment_wss_pa} Pa). Total inflow drops by <b>${r.inflow_reduction_pct}%</b>, and the ${r.downstream_segments} downstream segments carry ` +
          `${r.downstream_mean_wss_ratio ?? "—"}× their previous shear on average.<br><span style="font-size:11.5px;color:var(--ink-muted);">` +
          `${esc(r.note)} Inlet ${r.p_in_mmhg} mmHg, outlet ${r.p_out_mmhg} mmHg, ${r.n_segments} segments.</span>`;
      } catch (e) {
        $("simFeedbackText").innerHTML = `<span style="color:#b91c1c;">Solver error: ${esc(e.message)}</span>`;
      }
    }, 150);
  }
  ["rngStenosis", "rngMap", "rngIop"].forEach((id) => $(id) && $(id).addEventListener("input", updateSim));

  // ---------------------------------------------------------------- metrics tab (from reports/)
  const ci = (m, d = 3) => (m?.value == null ? "—" : `${num(m.value, d)}` + (m.ci ? ` <span style="color:var(--ink-muted);font-size:11px;">[${num(m.ci[0], d)}, ${num(m.ci[1], d)}]</span>` : ""));
  async function loadMetrics() {
    const box = $("metricsContainer");
    let M;
    try { M = await (await fetch("/api/metrics")).json(); } catch (e) { box.textContent = "Could not load the metrics."; return; }
    let html = "";
    const order = ["m15", "full"];
    order.forEach((k) => {
      const t = M.triage?.[k];
      if (!t) return;
      const active = (M.active_triage === k) ? ` <span class="badge badge-normal">used by this website</span>` : "";
      html += `<h3 style="margin:18px 0 6px;color:var(--espresso);">DR grading · ${esc(t.label)}${active}</h3>`;
      if (!t.available) { html += `<div style="color:var(--ink-muted);">${esc(t.detail)}</div>`; return; }
      html += `<div style="font-size:12px;color:var(--ink-muted);margin-bottom:6px;">${esc(t.arch)}, ${t.image_size} px, preprocessing ${esc(t.preprocess)}${t.tta ? ", flip averaging" : ""}</div>`;
      html += `<div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;font-size:12.5px;">
        <tr style="text-align:left;border-bottom:1px solid var(--border);"><th>Photo set</th><th>Photos</th><th>Accuracy</th><th>Macro-F1</th><th>QWK</th><th>Referable AUC</th><th>Sensitivity</th><th>Specificity</th></tr>`;
      Object.entries(t.sets || {}).forEach(([sk, s]) => {
        html += `<tr style="border-bottom:1px solid var(--border);${sk === "val" ? "color:var(--ink-muted);" : ""}"><td>${esc(s.label)}</td><td>${s.photos ?? "—"}</td>
          <td>${ci(s.accuracy)}</td><td>${ci(s.macro_f1)}</td><td>${ci(s.qwk)}</td><td>${ci(s.referable_auc)}</td><td>${ci(s.sensitivity)}</td><td>${ci(s.specificity)}</td></tr>`;
      });
      html += `</table></div>`;
      const ti = t.sets?.test_internal;
      if (ti?.per_class_recall) html += `<div style="font-size:12px;margin-top:6px;">Recall per grade on the APTOS test: ${ti.per_class_recall.map((r, g) => `grade ${g} <b>${pct(r, 0)}</b>`).join(" · ")}</div>`;
      if (t.figures?.length) html += `<div class="benchmarks-grid" style="margin-top:10px;">${t.figures.map((f) => `<div class="plot-box"><img src="${esc(f)}" alt="${esc(f)}" loading="lazy"></div>`).join("")}</div>`;
    });
    const v = M.vessels;
    html += `<h3 style="margin:22px 0 6px;color:var(--espresso);">Vessel segmentation · ${esc(v?.label || "M5")}</h3>`;
    if (v?.available) {
      const T = v.test || {};
      const cell = (k, d = 3) => (T[k] ? `${num(T[k].mean, d)} <span style="color:var(--ink-muted);font-size:11px;">± ${num(T[k].sd, d)}</span>` : "—");
      html += `<table style="width:100%;border-collapse:collapse;font-size:12.5px;"><tr style="text-align:left;border-bottom:1px solid var(--border);">
        <th>Test photos</th><th>Pixel accuracy</th><th>Dice (F1)</th><th>Sensitivity</th><th>Specificity</th><th>AUC</th></tr>
        <tr><td>${T.dice?.n ?? "—"}</td><td>${cell("accuracy")}</td><td>${cell("dice")}</td><td>${cell("sensitivity")}</td><td>${cell("specificity")}</td><td>${cell("auc")}</td></tr></table>
        <div style="font-size:12px;color:var(--ink-muted);margin-top:4px;">Mean ± SD over the test photos. Pixel accuracy is high for any model because most pixels are background; Dice is the number to compare.</div>`;
    } else html += `<div style="color:var(--ink-muted);">${esc(v?.detail)}</div>`;
    box.innerHTML = html;
  }

  // ---------------------------------------------------------------- export & print
  $("btnExportJson").onclick = () => {
    if (!lastResult) { $("viewportLegendBar").innerHTML = `<span style="color:#b91c1c;">Analyse a photo first.</span>`; return; }
    const strip = (o) => JSON.parse(JSON.stringify(o, (k, val) => (k.endsWith("_png") ? undefined : val)));
    const report = {
      photo: currentName, exported: new Date().toISOString(),
      vitals_entered: { age: $("inpPatientAge").value, bp: `${$("inpPatientSys").value}/${$("inpPatientDia").value}`,
        hba1c: $("inpPatientHbA1c").value, iop: $("inpPatientIOP").value, note: "not used by the models" },
      result: strip(lastResult),
    };
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
    a.download = `drpinn_result_${Date.now()}.json`;
    a.click();
  };
  $("btnExportPdf").onclick = () => window.print();

  // ---------------------------------------------------------------- health
  async function checkHealth() {
    try {
      const h = await (await fetch("/api/health")).json();
      if (h.device) $("navDeviceText").textContent = `Device: ${h.device.toUpperCase()}`;
      if (h.version) $("versionTag").textContent = "drpinn v" + h.version;
      const tri = h.components?.triage;
      $("triageModelName").textContent = tri?.available ? (tri.detail || "").split(",")[0] : "no grading model";
      const missing = Object.entries(h.components || {}).filter(([, c]) => !c.available).map(([k, c]) => `${k}: ${c.detail}`);
      if (missing.length) $("viewportLegendBar").innerHTML = `<span style="color:#7d5e1f;">Some parts are unavailable on this server — ${esc(missing.join("; "))}</span>`;
    } catch (e) { /* server not reachable */ }
  }

  recalcVitals();
  setLayer("fundus");
  loadSamples();
  loadDatasets();
  loadMetrics();
  updateSim();
  checkHealth();
})();
