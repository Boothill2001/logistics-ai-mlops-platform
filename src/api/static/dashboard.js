const state = {
  user: "ops_001",
  summary: null,
  currentPage: "overview",
};

const identities = {
  ops_001: { initials: "OP", name: "Operations user", scope: "CUS_A and CUS_B access" },
  sales_001: { initials: "SA", name: "Sales user", scope: "CUS_A access only" },
  intern_001: { initials: "IN", name: "Intern user", scope: "Public documents only" },
  admin_001: { initials: "AD", name: "Administrator", scope: "All customer access" },
};

const pageMeta = {
  overview: ["OPERATIONS / LIVE EVIDENCE", "Logistics control room"],
  copilot: ["AGENTIC OPERATIONS / CONTROLLED ACTIONS", "Operations copilot"],
  risk: ["ONLINE INFERENCE / DECISION SUPPORT", "Shipment delay risk lab"],
  models: ["MLOPS / RELEASE & RELIABILITY", "Model operations"],
};

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

function showPage(page) {
  state.currentPage = page;
  $$(".page").forEach((item) => item.classList.toggle("active", item.id === `page-${page}`));
  $$(".nav-item").forEach((item) => {
    const active = item.dataset.page === page;
    item.classList.toggle("active", active);
    active ? item.setAttribute("aria-current", "page") : item.removeAttribute("aria-current");
  });
  const [kicker, title] = pageMeta[page];
  $("#pageKicker").textContent = kicker;
  $("#pageTitle").textContent = title;
  $(".rail").classList.remove("open");
  $("#menuButton").setAttribute("aria-expanded", "false");
  if (page === "models") loadOperations();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function toast(message) {
  const element = $("#toast");
  element.textContent = message;
  element.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => element.classList.remove("show"), 2800);
}

function setUser(userId) {
  state.user = userId;
  const identity = identities[userId];
  $("#identityAvatar").textContent = identity.initials;
  $("#identityName").textContent = identity.name;
  $("#identityScope").textContent = identity.scope;
  toast(`Identity changed: ${identity.name}. Access controls now reflect this role.`);
}

async function requestJson(url, options) {
  const response = await fetch(url, options);
  let data;
  try {
    data = await response.json();
  } catch {
    data = { detail: `HTTP ${response.status}` };
  }
  if (!response.ok) {
    const message = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data);
    throw new Error(message);
  }
  return data;
}

async function checkHealth() {
  try {
    const ready = await requestJson("/ready");
    $("#railStatus").textContent = "Serving model ready";
    $("#overviewReady").textContent = ready.status.toUpperCase();
    $("#opsReady").textContent = ready.status.toUpperCase();
  } catch {
    $("#railStatus").textContent = "Serving unavailable";
    $("#overviewReady").textContent = "OFFLINE";
    $("#opsReady").textContent = "OFFLINE";
  }
}

async function loadSummary() {
  try {
    state.summary = await requestJson("/platform/summary");
    const batch = state.summary.batch;
    $("#overviewRows").textContent = batch.rows.toLocaleString();
    $("#overviewHighRisk").textContent = batch.high_risk.toLocaleString();
    $("#overviewCanary").textContent = `${Math.round(state.summary.canary_fraction * 100)}%`;
    $("#opsBatchRisk").textContent = `${(batch.average_probability * 100).toFixed(1)}%`;
    renderModels(state.summary.models);
    renderDrift(state.summary.drift);
  } catch (error) {
    $("#overviewRows").textContent = "—";
    $("#overviewHighRisk").textContent = "—";
    $("#overviewCanary").textContent = "—";
    if (state.currentPage === "models") toast(`Platform evidence unavailable: ${error.message}`);
  }
}

function renderModels(models) {
  const root = $("#modelVersions");
  if (!models?.length) {
    root.innerHTML = '<p class="caption">No registered model artifacts.</p>';
    return;
  }
  root.replaceChildren(...models.map((model) => {
    const row = document.createElement("div");
    row.className = "model-row";
    const auc = model.metrics?.roc_auc;
    const f1 = model.metrics?.f1;
    row.innerHTML = `
      <strong class="version-name"></strong>
      <span class="stage-chip"></span>
      <div class="model-stat"><span>ROC AUC</span><strong></strong></div>
      <div class="model-stat"><span>F1 SCORE</span><strong></strong></div>`;
    $(".version-name", row).textContent = model.version;
    const stage = $(".stage-chip", row);
    stage.textContent = model.stage;
    stage.classList.toggle("canary", model.stage === "canary");
    $$(".model-stat strong", row)[0].textContent = Number.isFinite(auc) ? auc.toFixed(3) : "—";
    $$(".model-stat strong", row)[1].textContent = Number.isFinite(f1) ? f1.toFixed(3) : "—";
    return row;
  }));
}

function renderDrift(items) {
  const root = $("#driftList");
  if (!items?.length) {
    root.innerHTML = '<p class="caption">No comparison dataset available.</p>';
    return;
  }
  root.replaceChildren(...items.map((item) => {
    const row = document.createElement("div");
    row.className = `drift-item ${item.status}`;
    const label = document.createElement("span");
    label.textContent = item.feature.replaceAll("_", " ");
    const track = document.createElement("i");
    track.className = "drift-track";
    const fill = document.createElement("b");
    fill.style.width = `${Math.min(100, (item.psi / 0.35) * 100)}%`;
    track.append(fill);
    const value = document.createElement("strong");
    value.textContent = item.psi.toFixed(3);
    row.append(label, track, value);
    return row;
  }));
}

function appendMessage(role, text, details = {}) {
  const stream = $("#chatStream");
  const message = document.createElement("div");
  message.className = `message ${role}`;
  const label = document.createElement("span");
  label.className = "message-label";
  label.textContent = role === "user" ? identities[state.user].name.toUpperCase() : "COPILOT";
  const body = document.createElement("p");
  body.textContent = text;
  message.append(label, body);

  if (details.status) {
    const chip = document.createElement("span");
    chip.className = `status-chip ${details.status}`;
    chip.textContent = details.status.replaceAll("_", " ");
    message.append(chip);
  }

  if (details.intent) {
    const trace = document.createElement("div");
    trace.className = "trace-row";
    const traceLabel = document.createElement("span");
    traceLabel.textContent = "ROUTE";
    const traceValue = document.createElement("b");
    traceValue.textContent = `${details.intent} · request ${details.requestId?.slice(0, 8) || "n/a"}`;
    trace.append(traceLabel, traceValue);
    message.append(trace);
  }

  if (details.sources?.length) {
    const source = document.createElement("div");
    source.className = "source-row";
    const sourceLabel = document.createElement("span");
    sourceLabel.textContent = "SOURCES";
    const sourceValue = document.createElement("b");
    sourceValue.textContent = details.sources.join(" · ");
    source.append(sourceLabel, sourceValue);
    message.append(source);
  }

  if (details.draftId && details.status === "pending_approval") {
    const actions = document.createElement("div");
    actions.className = "approval-actions";
    const canApprove = ["ops_001", "admin_001"].includes(state.user);
    if (canApprove) {
      const approve = document.createElement("button");
      approve.className = "approve";
      approve.textContent = "Approve draft";
      approve.addEventListener("click", () => resolveDraft(details.draftId, true, actions));
      const reject = document.createElement("button");
      reject.className = "reject";
      reject.textContent = "Reject";
      reject.addEventListener("click", () => resolveDraft(details.draftId, false, actions));
      actions.append(approve, reject);
    } else {
      const note = document.createElement("span");
      note.className = "status-chip denied";
      note.textContent = "Ops or admin approval required";
      actions.append(note);
    }
    message.append(actions);
  }

  stream.append(message);
  stream.scrollTop = stream.scrollHeight;
  return message;
}

function addTyping() {
  const message = document.createElement("div");
  message.className = "message assistant";
  message.id = "typingMessage";
  message.innerHTML = '<div class="typing-dots" aria-label="Copilot is working"><i></i><i></i><i></i></div>';
  $("#chatStream").append(message);
  $("#chatStream").scrollTop = $("#chatStream").scrollHeight;
}

async function sendChat(text) {
  if (!text.trim()) return;
  appendMessage("user", text.trim());
  $("#sendButton").disabled = true;
  addTyping();
  try {
    const data = await requestJson("/copilot/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-User-Id": state.user },
      body: JSON.stringify({ message: text.trim() }),
    });
    appendMessage("assistant", data.response, {
      status: data.status,
      intent: data.intent,
      requestId: data.request_id,
      sources: data.sources,
      draftId: data.draft_id,
    });
  } catch (error) {
    appendMessage("assistant", error.message, { status: "error" });
  } finally {
    $("#typingMessage")?.remove();
    $("#sendButton").disabled = false;
    $("#chatInput").focus();
  }
}

async function resolveDraft(draftId, approve, root) {
  root.replaceChildren();
  const pending = document.createElement("span");
  pending.className = "status-chip";
  pending.textContent = "Resolving approval…";
  root.append(pending);
  try {
    const data = await requestJson("/copilot/approve", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-User-Id": state.user },
      body: JSON.stringify({ draft_id: draftId, approve }),
    });
    pending.textContent = data.status;
    pending.className = `status-chip ${data.status === "rejected" ? "denied" : ""}`;
    toast(data.detail);
  } catch (error) {
    pending.className = "status-chip error";
    pending.textContent = error.message;
  }
}

function predictionBody() {
  const numeric = [
    "booking_lead_days", "transshipment_count", "port_congestion_score",
    "weather_risk_score", "historical_delay_rate", "carrier_reliability_score",
  ];
  const names = [
    "shipment_id", "customer_id", "origin_port", "destination_port", "container_type",
    ...numeric,
  ];
  return Object.fromEntries(names.map((name) => {
    const value = $(`#f_${name}`).value;
    return [name, numeric.includes(name) ? Number(value) : value];
  }));
}

function renderRisk(data, input) {
  const root = $("#riskResult");
  const probability = data.delay_probability * 100;
  root.innerHTML = `
    <div class="result-content">
      <div class="result-top"><div><span class="eyebrow">SERVING DECISION</span><h3></h3></div><span class="risk-badge"></span></div>
      <strong class="probability"></strong><span class="probability-label">PREDICTED DELAY PROBABILITY</span>
      <div class="result-divider"></div>
      <div class="result-meta">
        <div><span>MODEL ARTIFACT</span><strong id="resultModel"></strong></div>
        <div><span>LATENCY</span><strong id="resultLatency"></strong></div>
        <div><span>REQUEST TRACE</span><strong id="resultTrace"></strong></div>
      </div>
      <div class="signal-board"><span>INPUT SIGNALS TO INVESTIGATE · NOT SHAP ATTRIBUTIONS</span><div class="signal-bars" id="signalBars"></div></div>
    </div>`;
  $(".result-top h3", root).textContent = `${data.shipment_id} · ${input.origin_port} → ${input.destination_port}`;
  const badge = $(".risk-badge", root);
  badge.textContent = `${data.risk_level.toUpperCase()} RISK`;
  badge.classList.add(data.risk_level);
  $(".probability", root).textContent = `${probability.toFixed(1)}%`;
  $("#resultModel").textContent = `${data.model_name} / ${data.model_version}`;
  $("#resultLatency").textContent = `${data.latency_ms.toFixed(2)} ms`;
  $("#resultTrace").textContent = data.request_id.slice(0, 13);

  const signals = [
    ["Port congestion", input.port_congestion_score],
    ["Weather risk", input.weather_risk_score],
    ["Historical delay", input.historical_delay_rate],
    ["Carrier weakness", 1 - input.carrier_reliability_score],
  ];
  const signalRoot = $("#signalBars");
  signals.forEach(([name, value]) => {
    const row = document.createElement("div");
    const label = document.createElement("span");
    label.textContent = name;
    const track = document.createElement("i");
    const fill = document.createElement("b");
    fill.style.width = `${value * 100}%`;
    track.append(fill);
    const number = document.createElement("strong");
    number.textContent = value.toFixed(2);
    row.append(label, track, number);
    signalRoot.append(row);
  });
}

async function runPrediction() {
  const button = $("#predictButton");
  button.disabled = true;
  button.textContent = "Scoring…";
  const body = predictionBody();
  try {
    const data = await requestJson("/predict/delay", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    renderRisk(data, body);
    toast(`Scored with ${data.model_version} in ${data.latency_ms.toFixed(2)} ms.`);
    await loadOperations();
  } catch (error) {
    toast(`Prediction failed: ${error.message}`);
  } finally {
    button.disabled = false;
    button.innerHTML = "Score shipment <span>→</span>";
  }
}

function parseMetric(text, metric) {
  const expression = new RegExp(`^${metric}(?:\\{[^}]*\\})?\\s+([\\d.eE+-]+)$`, "gm");
  let total = 0;
  let match;
  while ((match = expression.exec(text)) !== null) total += Number(match[1]);
  return total;
}

async function loadOperations() {
  await Promise.all([checkHealth(), loadSummary()]);
  try {
    const response = await fetch("/metrics/");
    const text = await response.text();
    $("#opsRequests").textContent = parseMetric(text, "api_requests_total").toFixed(0);
    $("#opsErrors").textContent = parseMetric(text, "api_errors_total").toFixed(0);
  } catch {
    $("#opsRequests").textContent = "—";
    $("#opsErrors").textContent = "—";
  }
}

function bindEvents() {
  $$(".nav-item").forEach((item) => item.addEventListener("click", () => showPage(item.dataset.page)));
  $$("[data-go]").forEach((item) => item.addEventListener("click", () => showPage(item.dataset.go)));
  $("#menuButton").addEventListener("click", () => {
    const open = $(".rail").classList.toggle("open");
    $("#menuButton").setAttribute("aria-expanded", String(open));
  });
  $("#globalUser").addEventListener("change", (event) => setUser(event.target.value));
  $$(".scenario-list button").forEach((item) => item.addEventListener("click", () => {
    $("#chatInput").value = item.dataset.prompt;
    sendChat(item.dataset.prompt);
  }));
  $("#chatForm").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = $("#chatInput");
    const value = input.value;
    input.value = "";
    sendChat(value);
  });
  $("#chatInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      $("#chatForm").requestSubmit();
    }
  });
  $("#clearChat").addEventListener("click", () => {
    $("#chatStream").innerHTML = '<div class="message assistant"><span class="message-label">COPILOT</span><p>Conversation cleared. Choose a guided request or ask a new operations question.</p></div>';
  });
  $$('input[type="range"]').forEach((input) => input.addEventListener("input", () => {
    $(`#o_${input.id.slice(2)}`).textContent = Number(input.value).toFixed(2);
  }));
  $("#loadStress").addEventListener("click", () => {
    const values = {
      port_congestion_score: 0.91,
      weather_risk_score: 0.78,
      historical_delay_rate: 0.62,
      carrier_reliability_score: 0.31,
    };
    Object.entries(values).forEach(([name, value]) => {
      $(`#f_${name}`).value = value;
      $(`#o_${name}`).textContent = value.toFixed(2);
    });
    $("#f_booking_lead_days").value = 2;
    $("#f_transshipment_count").value = 3;
    toast("Stress case loaded: congestion, weather and carrier risk elevated.");
  });
  $("#riskForm").addEventListener("submit", (event) => {
    event.preventDefault();
    runPrediction();
  });
  $("#refreshOps").addEventListener("click", () => {
    loadOperations();
    toast("Operational evidence refreshed.");
  });
}

bindEvents();
setUser(state.user);
loadOperations();
setInterval(checkHealth, 30000);
