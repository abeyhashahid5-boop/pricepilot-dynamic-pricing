/*
 * PricePilot backend connector
 * ----------------------------
 * Reads the inputs of the existing PricePilot form (index.html / app.js are NOT
 * changed) and shows the trained neural network's market price in an extra
 * panel above "Episode decisions".
 *
 * When you open the site through the backend (http://127.0.0.1:8000/), the
 * backend adds this script automatically. To use it from another address,
 * add this line before </body> in index.html:
 *   <script src="http://127.0.0.1:8000/backend-connector.js" defer></script>
 */
(() => {
  "use strict";

  const script = document.currentScript;
  const API_BASE = (script && script.dataset.api)
    || (script && script.src ? new URL(script.src, window.location.href).origin : "http://127.0.0.1:8000");
  const FIELD_IDS = ["productName", "productCategory", "unitCost", "labourSalary", "availableStock",
    "restockDays", "marketing", "competitorPrice"];
  const DEMAND_STYLE = {
    Low: "color:#9b5c56;background:#fff1ef",
    Medium: "color:#94712f;background:#fff8e8",
    High: "color:#347a58;background:#eaf7ef",
  };

  const el = (id) => document.getElementById(id);
  const money = (v) => `Rs ${new Intl.NumberFormat("en-PK", { maximumFractionDigits: 0 }).format(Number(v) || 0)}`;
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (id) => {
    const field = el(id);
    if (!field || String(field.value).trim() === "") return null;
    const value = Number(field.value);
    return Number.isFinite(value) ? value : null;
  };

  let weeklySales = null;   // from the uploaded sales file, same rule as app.js
  let timer = null;
  let requestId = 0;

  // ---------------------------------------------------------------- panel
  function buildPanel() {
    if (el("mlPricePanel")) return;
    const panel = document.createElement("section");
    panel.className = "panel";
    panel.id = "mlPricePanel";
    panel.style.marginBottom = "14px";
    panel.innerHTML = `
      <div class="panel-heading">
        <div><div class="section-kicker">TRAINED NEURAL NETWORK · PAKISTAN MARKET DATA</div><h2>Market-supported price</h2></div>
        <div style="display:flex;align-items:center;gap:8px">
          <button class="text-button" id="mlRefreshButton" type="button">Refresh</button>
          <span class="activity-count" id="mlStatusTag">Connecting…</span>
        </div>
      </div>
      <div id="mlPriceBody" style="margin-top:12px"></div>`;
    const anchor = document.querySelector(".activity-panel");
    if (anchor && anchor.parentNode) anchor.parentNode.insertBefore(panel, anchor);
    else (document.querySelector(".main-content") || document.body).appendChild(panel);
    el("mlRefreshButton").addEventListener("click", () => update());
  }

  const body = () => el("mlPriceBody");
  const setTag = (text) => { if (el("mlStatusTag")) el("mlStatusTag").textContent = text; };

  function demandPill(level) {
    return `<span style="padding:3px 7px;border-radius:4px;font-size:9px;font-weight:700;${DEMAND_STYLE[level] || "color:#849087;background:#f0f3f0"}">${esc(level)}</span>`;
  }

  function warningsHtml(list) {
    if (!list || !list.length) return "";
    return `<ul style="margin:10px 0 0;padding-left:16px;color:#94712f;font-size:9px;line-height:1.5">${list.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>`;
  }

  function sourcesHtml(r) {
    const chips = ["Model: TensorFlow/Keras MLP", "Training data: Pakistan e-commerce orders 2016-18"];
    if (r.model && r.model.test_range_coverage !== undefined) {
      chips.push(`Range held ${Math.round(r.model.test_range_coverage * 100)}% of real prices in test months`);
    }
    if (r.competitor_summary && r.competitor_summary.count) chips.push(`Competitor prices used: ${r.competitor_summary.count}`);
    return `<div class="market-sources" style="margin-top:10px">${chips.map((c) => `<span>${esc(c)}</span>`).join("")}</div>`;
  }

  function renderOk(r) {
    const range = r.market_price_range || {};
    body().innerHTML = `
      <div style="display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:10px">
        <div><div class="rec-action-label">RECOMMENDED SELLING PRICE</div><div class="rec-price">${money(r.recommended_selling_price)}</div></div>
        <div style="text-align:right"><div class="rec-action-label">MARKET STATUS</div><div class="rec-direction">${esc(r.market_status)}</div></div>
      </div>
      <p class="rec-explanation" style="font-size:10px">${esc(r.explanation)}</p>
      <div class="rec-metrics" style="flex-wrap:wrap">
        <div class="rec-metric"><span>Predicted market price</span><strong>${money(r.predicted_market_price)}</strong></div>
        <div class="rec-metric"><span>Market range (80%)</span><strong>${money(range.low)} – ${money(range.high)}</strong></div>
        <div class="rec-metric"><span>Profit per unit</span><strong>${money(r.profit_estimate)} (${esc(r.profit_margin_percent)}%)</strong></div>
        <div class="rec-metric"><span>Effective unit cost</span><strong>${money(r.cost_breakdown.effective_unit_cost)}</strong></div>
        <div class="rec-metric" title="${esc(r.demand_basis)}"><span>Demand · ${esc(r.month)}</span><strong>${demandPill(r.demand_level)}</strong></div>
      </div>
      ${warningsHtml(r.warnings)}
      ${sourcesHtml(r)}`;
    setTag("Model price ready");
  }

  function renderInsufficient(r) {
    body().innerHTML = `
      <div class="rec-action-label">NOT ENOUGH MARKET DATA</div>
      <p class="rec-explanation" style="font-size:10px;max-width:640px">${esc(r.explanation)}</p>
      <div class="rec-metrics" style="flex-wrap:wrap">
        <div class="rec-metric"><span>Minimum viable price</span><strong>${money(r.cost_breakdown.minimum_viable_price)}</strong></div>
        <div class="rec-metric"><span>Effective unit cost</span><strong>${money(r.cost_breakdown.effective_unit_cost)}</strong></div>
        <div class="rec-metric" title="${esc(r.demand_basis)}"><span>Demand · ${esc(r.month)}</span><strong>${demandPill(r.demand_level)}</strong></div>
      </div>
      ${warningsHtml(r.warnings)}
      ${sourcesHtml(r)}`;
    setTag("Add a competitor price");
  }

  function renderMessage(text, tag) {
    body().innerHTML = `<p class="rec-explanation" style="font-size:10px">${esc(text)}</p>`;
    setTag(tag);
  }

  function errorText(data) {
    if (data && Array.isArray(data.detail)) {
      return data.detail.map((d) => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join("; ");
    }
    return (data && data.detail) || "unknown error";
  }

  // -------------------------------------------------------------- request
  function buildRequest() {
    const competitor = num("competitorPrice");
    return {
      product_name: ((el("productName") && el("productName").value) || "").trim().slice(0, 120) || "Unnamed product",
      product_category: (el("productCategory") && el("productCategory").value) || "Other",
      unit_cost: num("unitCost"),
      labour_salary: Math.max(0, num("labourSalary") || 0),
      available_stock: Math.max(0, num("availableStock") || 0),
      restock_days: Math.max(1, num("restockDays") || 14),
      marketing_active: Boolean(el("marketing") && el("marketing").value === "1"),
      competitor_price: competitor && competitor > 0 ? competitor : null,
      weekly_sales: weeklySales,
    };
  }

  async function update() {
    const payload = buildRequest();
    if (!(payload.unit_cost > 0)) {
      renderMessage("Enter a positive unit production cost to get a model-based price.", "Waiting for inputs");
      return;
    }
    const id = ++requestId;
    setTag("Updating…");
    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json().catch(() => ({}));
      if (id !== requestId) return;                 // a newer request is on its way
      if (!response.ok) {
        renderMessage(`The backend could not use these inputs: ${errorText(data)}`, "Input error");
        return;
      }
      if (data.status === "ok") renderOk(data);
      else renderInsufficient(data);
    } catch (error) {
      if (id !== requestId) return;
      renderMessage(`Cannot reach the backend at ${API_BASE}. Start it from the backend folder with: uvicorn api.main:app`, "Backend offline");
    }
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(update, 450);
  }

  // ---------------------------------------------------------- sales file
  function readFile(file, asText) {
    if (asText && typeof file.text === "function") return file.text();
    if (!asText && typeof file.arrayBuffer === "function") return file.arrayBuffer();
    return new Promise((resolve, reject) => {          // fallback for older browsers
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error);
      if (asText) reader.readAsText(file); else reader.readAsArrayBuffer(file);
    });
  }

  async function averageWeeklySales(file) {
    let rows;
    if (/\.csv$/i.test(file.name)) {
      const text = await readFile(file, true);
      rows = text.trim().split(/\r?\n/).map((line) => line.split(",").map((v) => v.replace(/^"|"$/g, "").trim()));
    } else if (window.XLSX) {
      const workbook = window.XLSX.read(await readFile(file, false), { type: "array" });
      rows = window.XLSX.utils.sheet_to_json(workbook.Sheets[workbook.SheetNames[0]], { header: 1 });
    } else {
      return null;
    }
    const header = (rows[0] || []).map((v) => String(v).toLowerCase());
    let col = header.findIndex((v) => /units|quantity|sales|sold/.test(v));
    if (col < 0) col = Math.max(0, header.length - 1);
    const values = rows.slice(1)
      .map((r) => Number(String(r[col] ?? "").replace(/[^0-9.]/g, "")))
      .filter((v) => Number.isFinite(v) && v >= 0);
    if (!values.length) return null;
    return Math.max(1, values.reduce((a, b) => a + b, 0) / values.length);
  }

  // ---------------------------------------------------------------- start
  function start() {
    buildPanel();
    FIELD_IDS.forEach((id) => {
      const field = el(id);
      if (!field) return;
      field.addEventListener("input", schedule);
      field.addEventListener("change", schedule);
    });
    const salesFile = el("salesFile");
    if (salesFile) {
      salesFile.addEventListener("change", async (event) => {
        const file = event.target.files && event.target.files[0];
        if (!file) return;
        try { weeklySales = await averageWeeklySales(file); } catch (error) { weeklySales = null; }
        schedule();
      });
    }
    window.PricePilotBackend = { apiBase: API_BASE, refresh: update };
    update();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
