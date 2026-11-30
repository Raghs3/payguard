"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

// Builds elements with text content only, so data can never become markup.
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "onclick") node.addEventListener("click", value);
    else if (key === "style") node.style.cssText = value;
    else if (value !== false && value !== null && value !== undefined) node.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}
const fill = (selector, ...children) => $(selector).replaceChildren(...children.flat(Infinity).filter(Boolean));

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-PayGuard-Console": "1" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || response.statusText);
    throw new Error(detail);
  }
  return data;
}

let toastTimer;
function toast(text, error = false) {
  const box = $("#toast");
  box.textContent = text;
  box.className = error ? "error" : "";
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, error ? 8000 : 4000);
}
// Runs a button action and shows any failure.
const act = (work) => async () => {
  try { await work(); } catch (error) { toast(error.message, true); }
};

const number = (value, digits = 0) =>
  value === null || value === undefined ? "–" : Number(value).toLocaleString("en-IN", { maximumFractionDigits: digits, minimumFractionDigits: digits });
const percent = (value) => value === null || value === undefined ? "–" : (value * 100).toFixed(value < 0.1 ? 2 : 1) + "%";
const badge = (text, kind = "") => el("span", { class: "badge " + kind }, text);
const tile = (label, value, note) => el("div", { class: "tile" }, el("span", {}, label), el("b", {}, value), note ? el("small", {}, note) : null);
const table = (headings, rows) => el("table", {},
  el("thead", {}, el("tr", {}, headings.map((h) => el("th", {}, h)))),
  el("tbody", {}, rows));
const bar = (label, share, text, bad = false, markAt = null) => [
  el("div", {}, label),
  el("div", { class: "track" },
    el("div", { class: "fill" + (bad ? " bad" : ""), style: `width:${Math.min(100, Math.max(0, share * 100))}%`, title: `${label}: ${text}` }),
    markAt === null ? null : el("div", { class: "mark", style: `left:${markAt * 100}%`, title: "limit" })),
  el("div", {}, text),
];

// ---------- tabs ----------
let tab = "overview";
const loaders = { overview: loadStatus, models: loadModels, payments: () => {}, live: loadLive, history: loadHistory, drift: loadDrift, lab: loadLab };
function show(name) {
  tab = name;
  history.replaceState(null, "", "#" + name);
  $$("main section").forEach((s) => { s.hidden = s.id !== name; });
  $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  act(loaders[name])();
}
$$("#tabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));

// ---------- overview ----------
async function loadStatus() {
  const status = await api("/api/status");
  $("#link-mlflow").href = status.links.mlflow;
  $("#link-airflow").href = status.links.airflow;
  fill("#services", Object.entries(status.services).map(([name, s]) =>
    el("div", { class: "tile", title: s.detail }, el("span", {}, name),
      el("b", {}, badge(s.ok ? "✓ Running" : "✕ Not available", s.ok ? "good" : "bad")))));
  const m = status.model;
  fill("#model-tiles",
    tile("Algorithm", "LightGBM"),
    tile("Input features", number(m.features)),
    tile("Trees", number(m.trees), `${number(m.leaves)} leaves each`),
    tile("Holdout PR-AUC", "0.571", "baseline 0.494"),
    tile("Model file", (m.hash || "–").slice(0, 8), m.copy_matches ? "Airflow copy is identical" : "Airflow copy differs"),
    tile("Redis keys", number(status.redis_keys)));
}

// ---------- models ----------
async function loadModels() {
  const data = await api("/api/models");
  const best = Math.max(...data.benchmark.map((r) => r.pr_auc), 0.0001);
  fill("#benchmark", el("div", { class: "bars" },
    data.benchmark.map((r) => bar(r.model.replaceAll("_", " "), r.pr_auc / best, r.pr_auc.toFixed(3)))));
  fill("#versions", data.mlflow_error ? el("p", {}, data.mlflow_error) : table(["Model", "Version", "Created"],
    data.versions.map((v) => el("tr", {}, el("td", {}, v.name), el("td", {}, v.version),
      el("td", {}, new Date(Number(v.creation_timestamp)).toLocaleString())))));
  const select = $("#experiment");
  const chosen = select.value;
  select.replaceChildren(...data.experiments.filter((e) => e.name !== "Default")
    .map((e) => el("option", { value: e.experiment_id }, e.name)));
  const final = data.experiments.find((e) => e.name === "payguard-final");
  select.value = chosen || (final ? final.experiment_id : select.value);
  if (select.value) await loadRuns();
}
async function loadRuns() {
  const { runs } = await api("/api/models/runs?experiment_id=" + encodeURIComponent($("#experiment").value));
  const keys = [...new Set(runs.flatMap((r) => Object.keys(r.metrics)))].sort()
    .sort((a, b) => b.includes("pr_auc") - a.includes("pr_auc")).slice(0, 5);
  fill("#runs", runs.length ? table(["Run", "Started", ...keys, "Decision"], runs.map((r) => el("tr", {},
    el("td", {}, r.name), el("td", {}, new Date(Number(r.start_time)).toLocaleString()),
    keys.map((k) => el("td", {}, r.metrics[k] === undefined ? "–" : number(r.metrics[k], Number.isInteger(r.metrics[k]) ? 0 : 4))),
    el("td", {}, r.decision || "")))) : el("p", {}, "No runs yet."));
}
$("#experiment").addEventListener("change", act(loadRuns));

// ---------- one payment ----------
let payment = null;
$$("[data-sample]").forEach((button) => button.addEventListener("click", act(async () => {
  payment = await api("/api/payments/sample?kind=" + button.dataset.sample);
  $("#payment-title").textContent = `Payment ${payment.transaction.TransactionID} · ${payment.actual === 1 ? "really fraud" : "really genuine"}`;
  fill("#fields", payment.editable.map((name) => el("label", {}, name,
    el("input", { name, value: payment.transaction[name] ?? "", "data-original": payment.transaction[name] ?? "" }))));
  $("#score-actions").hidden = false;
  fill("#verdict", el("span", { class: "muted" }, "Press “Score it”."));
})));
$("#fields").addEventListener("submit", (event) => event.preventDefault());
$("#score").addEventListener("click", act(async () => {
  const transaction = { ...payment.transaction };
  let edited = false;
  for (const input of $$("#fields input")) {
    if (input.value === input.dataset.original) continue;
    edited = true;
    const text = input.value.trim();
    const wasText = typeof payment.transaction[input.name] === "string";
    if (text === "") transaction[input.name] = null;
    else if (wasText || Number.isNaN(Number(text))) transaction[input.name] = text;
    else transaction[input.name] = Number(text);
  }
  const result = await api("/api/payments/score", { transaction, via_kafka: $("#via-kafka").checked });
  const p = result.fraud_probability;
  fill("#verdict",
    badge(result.fraud_prediction ? "⚠ FRAUD ALERT" : "✓ Allowed", result.fraud_prediction ? "bad" : "good"),
    el("div", { class: "score" }, percent(p)),
    el("div", { class: "muted" }, "probability of fraud · alert at 50% or more"),
    el("div", { class: "meter" }, el("em", { class: result.fraud_prediction ? "bad" : "", style: `width:${(p || 0) * 100}%` })),
    el("p", {}, `Answered in ${result.latency_ms} ms.`),
    el("p", {}, edited ? "You changed values, so there is no known true answer for this payment."
      : `True outcome in the dataset: ${payment.actual === 1 ? "fraud" : "genuine"}.`),
    result.sent_to_kafka ? el("p", {}, "Also sent through Kafka: see the Live stream tab.") : null);
}));

// ---------- live ----------
async function loadLive() {
  const live = await api("/api/live");
  const c = live.counts;
  const s = live.stream;
  $("#stream-state").textContent = s.load_error ? s.load_error
    : !s.ready ? "Loading payments…" : s.message || `Ready · ${s.available} unseen payments`;
  $("#start").disabled = !s.ready || s.running;
  $("#stop").disabled = !s.running;
  fill("#live-tiles",
    tile("Scored", number(c.scored), `${live.per_second} per second now`),
    tile("Fraud alerts", number(c.alerts)),
    tile("Latency p50", number(live.latency.p50, 0) + " ms", `p99 ${number(live.latency.p99, 0)} ms`),
    tile("Dead-lettered", number(c.dead_lettered), "rejected messages"),
    tile("Frauds caught", `${c.caught} of ${c.frauds}`, "frauds seen since the last clear"),
    tile("False alarms", number(c.false_alarms), "genuine payments flagged"),
    tile("Redis keys", number(live.redis_keys)));
  const top = Math.max(...live.histogram, 1);
  fill("#histogram",
    el("div", { class: "histogram" }, live.histogram.map((count, i) =>
      el("div", { title: `${i * 10}–${(i + 1) * 10}%: ${count} payments` }, count || "",
        el("em", { style: `height:${count ? Math.max(2, (count / top) * 140) : 0}px` })))),
    el("div", { class: "axis" }, el("span", {}, "0%"), el("span", {}, "50% = alert line"), el("span", {}, "100%")));
  const rows = $("#only-alerts").checked ? live.alerts : live.recent;
  fill("#events", el("thead", {}, el("tr", {}, ["Result", "Payment", "Card", "Amount", "Fraud probability", "Latency", "True outcome"].map((h) => el("th", {}, h)))),
    el("tbody", {}, rows.map((e) => el("tr", { class: e.fraud_prediction ? "alert" : "" },
      el("td", {}, e.fraud_prediction ? "⚠ ALERT" : "ok"),
      el("td", {}, e.TransactionID),
      el("td", {}, e.card_key ? el("button", { class: "link", onclick: act(() => showCard(e.card_key)) }, e.card_key) : "–"),
      el("td", {}, number(e.TransactionAmt, 2)),
      el("td", {}, percent(e.fraud_probability)),
      el("td", {}, number(e.latency_ms, 0) + " ms"),
      el("td", {}, e.actual === 1 ? "fraud" : e.actual === 0 ? "genuine" : "–")))));
}
async function showCard(card) {
  const data = await api("/api/card/" + encodeURIComponent(card));
  $("#card-state").textContent = `card ${data.card}\n` + JSON.stringify(data.state, null, 2).slice(0, 4000);
}
$("#start").addEventListener("click", act(async () => {
  await api("/api/stream/start", { count: Number($("#count").value), rate: Number($("#rate").value) });
  await loadLive();
}));
$("#stop").addEventListener("click", act(() => api("/api/stream/stop", {})));
$("#clear").addEventListener("click", act(async () => { await api("/api/live/reset", {}); await loadLive(); }));
$("#only-alerts").addEventListener("change", act(loadLive));

function jobBox(selector, job) {
  const box = $(selector);
  box.hidden = !job.running && !job.error;
  box.className = "progress" + (job.error ? " error" : "");
  box.textContent = job.error ? job.error : `⏳ ${job.message}…`;
}

// ---------- card history ----------
async function loadHistory() {
  const state = await api("/api/history");
  jobBox("#history-job", state.job);
  $("#history-run").disabled = state.job.running;
  const s = state.summary;
  fill("#history-verdict", s ? el("div", { class: "banner" + (s.helps ? "" : " bad") },
    el("strong", {}, `Card history improved ${s.better} of ${s.total} comparisons`),
    el("div", {}, s.helps ? "It helps in most comparisons." : "It does not help yet, so the model does not use it.")) : null);
  fill("#history-results", state.results.length ? table(
    ["Training window", "Payments", "PR-AUC without", "PR-AUC with", "Change"],
    state.results.map((r) => el("tr", {}, el("td", {}, r.window), el("td", {}, number(r.payments)),
      el("td", {}, r.without.toFixed(4)), el("td", {}, r.with.toFixed(4)),
      el("td", {}, badge(`${r.change > 0 ? "▲ +" : "▼ "}${r.change.toFixed(4)}`, r.change > 0 ? "good" : "bad")))))
    : el("p", {}, "No results yet."));
  $("#history-features").textContent = state.features.join(", ");
}
$("#history-run").addEventListener("click", act(async () => { await api("/api/history/run", {}); await loadHistory(); }));

// ---------- drift and Airflow ----------
let selectedRun = null;
function driftView(r) {
  if (!r) return [];
  const data = r.data, perf = r.performance, limit = r.psi_threshold;
  const features = Object.values(data.features);
  const scale = Math.max(limit * 2, ...features.map((f) => f.psi));
  return [
    el("div", { class: "banner" + (r.retrain ? " bad" : "") },
      el("strong", {}, r.retrain ? "⚠ Retraining needed" : "✓ No retraining needed"),
      el("div", {}, r.mode === "drift" ? "Drift was injected by us into this window." : "Real traffic, unchanged."),
      el("ul", {}, r.reasons.map((reason) => el("li", {}, reason)))),
    el("div", { class: "tiles" },
      tile("Columns drifted", `${data.drifted_features_count} of ${data.total_features_count}`),
      tile("PR-AUC now", perf.cur_pr_auc.toFixed(3), `earlier window ${perf.ref_pr_auc.toFixed(3)}`),
      tile("Alert rate", percent(r.prediction.cur_alert_rate), `earlier ${percent(r.prediction.ref_alert_rate)}`),
      tile("Payments checked", number(r.rows))),
    el("h3", { style: "margin-top:16px" }, `Distribution shift per column (PSI). The black line is the limit, ${limit}.`),
    el("div", { class: "bars" }, features.map((f) =>
      bar(`${f.feature}${f.is_drifted ? " · drifted" : ""}`, f.psi / scale, f.psi.toFixed(3), f.is_drifted, limit / scale))),
    el("p", {}, el("a", { href: "/api/drift/report", target: "_blank", rel: "noopener" }, "Open the full monitoring report ↗")),
    el("p", { class: "muted" }, `This demo calls the model degraded when PR-AUC falls by more than ${r.pr_auc_drop_threshold}.`),
  ];
}
async function loadDrift() {
  const state = await api("/api/drift");
  for (const input of $$("#drift-settings input")) if (!input.value) input.value = state.defaults[input.name];
  jobBox("#drift-job", state.job);
  $("#check-normal").disabled = $("#check-drift").disabled = state.job.running;
  fill("#drift-result", driftView(state.result));
  $("#saved-trigger").textContent = state.saved_trigger === null ? "No saved report: the DAG would train."
    : state.saved_trigger ? "Latest report says: drift → the DAG will train." : "Latest report says: no drift → the DAG will skip training.";
  await loadDag();
}
const stateKind = (state) => state === "success" ? "good" : state === "failed" ? "bad" : state === "skipped" ? "" : "wait";
async function loadDag() {
  const { runs } = await api("/api/airflow/runs");
  if (!selectedRun && runs.length) selectedRun = runs[0].dag_run_id;
  $("#trigger").disabled = runs.some((r) => r.state === "running" || r.state === "queued");
  fill("#dag-runs", runs.length ? table(["Run", "State", "Started"], runs.map((r) => el("tr", {},
    el("td", {}, el("button", { class: "link", onclick: act(async () => { selectedRun = r.dag_run_id; $("#task-log").hidden = true; await loadDag(); }) }, r.dag_run_id)),
    el("td", {}, badge(r.state, stateKind(r.state))),
    el("td", {}, r.start_date ? new Date(r.start_date).toLocaleString() : "–")))) : el("p", {}, "No runs yet."));
  if (!selectedRun) return;
  const { run, manifest } = await api("/api/airflow/run?run_id=" + encodeURIComponent(selectedRun));
  fill("#tasks", run.tasks.map((t) => el("div", { class: "task" },
    el("b", {}, t.task_id),
    badge(t.state || "waiting", stateKind(t.state)),
    t.duration ? el("small", {}, ` ${t.duration.toFixed(1)} s`) : null,
    t.try_number && t.state !== "skipped" ? el("div", {}, el("button", { class: "link", onclick: act(() => showLog(t)) }, "show log")) : null)));
  const skipped = run.state === "success" && run.tasks.some((t) => t.task_id === "train_and_gate_challenger" && t.state === "skipped");
  const m = manifest;
  fill("#decision",
    el("p", { class: "muted" }, `Showing run ${run.dag_run_id} (${run.state}).`),
    skipped ? el("div", { class: "banner" }, "✓ No drift reported, so no model was trained.") : null,
    m ? el("div", { class: "banner" + (m.promoted ? "" : " bad") },
      el("strong", {}, m.promoted ? "Challenger PROMOTED (in the Airflow copy)" : "Challenger REJECTED: the current model is kept"),
      el("div", {}, m.reason),
      table(["", "PR-AUC", "ROC-AUC", "Precision at top 1%"], [["Current model", m.champion_metrics], ["New challenger", m.challenger_metrics]]
        .filter(([, v]) => v).map(([name, v]) => el("tr", {}, el("td", {}, name), el("td", {}, v.pr_auc.toFixed(4)),
          el("td", {}, v.roc_auc.toFixed(4)), el("td", {}, v.precision_at_k.toFixed(4)))))) : null);
}
async function showLog(task) {
  const { log } = await api(`/api/airflow/log?run_id=${encodeURIComponent(selectedRun)}&task_id=${task.task_id}&try_number=${task.try_number || 1}`);
  const box = $("#task-log");
  box.textContent = log;
  box.hidden = false;
  box.scrollTop = box.scrollHeight;
}
async function check(mode) {
  const settings = {};
  for (const input of $$("#drift-settings input")) if (input.value !== "") settings[input.name] = Number(input.value);
  await api("/api/drift/run", { mode, ...settings });
  await loadDrift();
}
$("#check-normal").addEventListener("click", act(() => check("normal")));
$("#check-drift").addEventListener("click", act(() => check("drift")));
$("#trigger").addEventListener("click", act(async () => {
  $("#trigger").disabled = true;
  try {
    selectedRun = (await api("/api/airflow/trigger", {})).run_id;
    $("#task-log").hidden = true;
    toast("DAG triggered");
  } finally { await loadDag(); }
}));

// ---------- promotion ----------
async function loadLab() {
  const state = await api("/api/lab");
  jobBox("#lab-job", state.job);
  const done = state.results.length;
  $("#lab-step").disabled = $("#lab-all").disabled = state.job.running || done >= state.steps.length;
  $("#lab-reset").disabled = state.job.running;
  fill("#lab-steps", state.steps.map((step, i) => {
    const r = state.results[i] && state.results[i].result;
    let verdict = badge(i === done && state.job.running ? "running" : "not run yet", i === done && state.job.running ? "wait" : "");
    let detail = null;
    if (r && r.skipped) { verdict = badge("skipped"); detail = r.reason; }
    else if (r && step.kind === "retrain") {
      verdict = badge(r.promoted ? "✓ PROMOTED" : "✕ REJECTED", r.promoted ? "good" : "bad");
      detail = `New model PR-AUC ${r.pr_auc.toFixed(3)}` +
        (r.champion_pr_auc === null ? "" : `, current model ${r.champion_pr_auc.toFixed(3)} on the same data`) + `. ${r.reason}`;
    } else if (r) {
      verdict = badge(r.retrain ? "⚠ DRIFT: retrain" : "✓ Healthy", r.retrain ? "bad" : "good");
      detail = `PR-AUC ${r.pr_auc.toFixed(3)} (when deployed ${r.reference_pr_auc.toFixed(3)}). ${r.drifted} of ${r.monitored} columns drifted.`;
    }
    return el("div", { class: "card lab-step" }, el("div", { class: "number" }, i + 1),
      el("div", {}, el("strong", {}, step.title), detail ? el("div", {}, detail) : null), verdict);
  }));
}
$("#lab-step").addEventListener("click", act(async () => { await api("/api/lab/step", {}); await loadLab(); }));
$("#lab-all").addEventListener("click", act(async () => { await api("/api/lab/all", {}); await loadLab(); }));
$("#lab-reset").addEventListener("click", act(async () => { await api("/api/lab/reset", {}); await loadLab(); }));

// ---------- reset and refresh ----------
$("#reset").addEventListener("click", act(async () => {
  const { done } = await api("/api/reset", {});
  selectedRun = null;
  payment = null;
  $("#task-log").hidden = true;
  $("#card-state").textContent = "No card selected.";
  for (const input of $$("#drift-settings input")) input.value = "";
  toast("Demo reset. " + done.join(". ") + ".");
  show(tab);
}));

// Refreshes only the open tab, one request cycle at a time.
const every = { live: 1000, history: 2000, drift: 3000, lab: 2000, overview: 10000 };
let last = 0, busy = false;
setInterval(async () => {
  if (busy || document.hidden || !every[tab] || Date.now() - last < every[tab]) return;
  busy = true;
  try { await loaders[tab](); } catch (error) { console.warn(error); }
  finally { busy = false; last = Date.now(); }
}, 500);

// A reload keeps the open tab. The status call also fills the header links.
const opened = location.hash.slice(1);
if (loaders[opened] && opened !== "overview") { act(loadStatus)(); show(opened); }
else act(loadStatus)();
