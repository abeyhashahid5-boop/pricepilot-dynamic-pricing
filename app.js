(() => {
  "use strict";

  const PRICE_LEVELS = [0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2];
  const ACTIONS = [
    { name: "KEEP", short: "Keep price", delta: 0 },
    { name: "LOWER", short: "Lower", delta: -1 },
    { name: "RAISE", short: "Raise", delta: 1 },
    { name: "LOWER_BIG", short: "Lower significantly", delta: -2 },
    { name: "RAISE_BIG", short: "Raise significantly", delta: 2 },
  ];
  const SEASONS = [
    { name: "Winter", factor: 0.9 },
    { name: "Spring", factor: 1 },
    { name: "Summer", factor: 1.2 },
    { name: "Fall", factor: 1.08 },
  ];
  const DEMAND_LEVELS = ["Low", "Medium", "High"];
  const DEMAND_FACTORS = [0.65, 1, 1.45];
  const MARKETING_FACTORS = [1, 1.2];
  const STATE_COUNT = 4 * 3 * PRICE_LEVELS.length * 2;
  const ALPHA = 0.16;
  const GAMMA = 0.9;
  const EPISODE_WEEKS = 12;

  const el = (id) => document.getElementById(id);
  const fields = {
    regular: el("regularPrice"),
    cost: el("unitCost"),
    demand: el("baseDemand"),
    season: el("season"),
    demandLevel: el("demand"),
    marketing: el("marketing"),
  };
  let lastValidCoreInputs = {
    regular: fields.regular.value,
    cost: fields.cost.value,
    demand: fields.demand.value,
  };
  let qTable = Array.from({ length: STATE_COUNT }, () => Array(ACTIONS.length).fill(0));
  let trained = false;
  let episode = { week: 1, profit: 0, history: [], priceIndex: 4, pending: null };
  let toastTimer;

  let importedWeeklySales = null;
  function updateBusinessModel() {
    const unitCost = Math.max(0, Number(fields.cost.value) || 0);
    const salary = Math.max(0, Number(el("labourSalary").value) || 0);
    const stock = Math.max(0, Number(el("availableStock").value) || 0);
    const restockDays = Math.max(1, Number(el("restockDays").value) || 14);
    const month = new Date().getMonth();
    const season = month === 11 || month <= 1 ? 0 : month <= 4 ? 1 : month <= 7 ? 2 : 3;
    const category = el("productCategory").value;
    const categoryFactor = category === "Clothing" ? ([0.9, 1.05, 0.92, 1.15][season])
      : category === "Food & Beverage" ? ([1.05, 1.02, 1.12, 1.0][season])
      : category === "Beauty & Personal Care" ? 1.04 : 1;
    const weeklySales = importedWeeklySales || Math.max(1, stock * 7 / restockDays * 0.7);
    const coverage = stock / Math.max(1, weeklySales);
    const inventoryRisk = coverage < 0.5 ? "High stockout risk" : coverage > 4 ? "Slow-moving stock risk" : "Stock coverage looks balanced";
    const marketingFactor = Number(fields.marketing.value) ? 1.12 : 1;
    const trendIndex = category === "Clothing" && (season === 0 || season === 3) ? 1.12 : 1.0;
    const demandScore = categoryFactor * marketingFactor * trendIndex;
    const demandLevel = demandScore < 0.94 ? 0 : demandScore > 1.12 ? 2 : 1;
    const estimatedWeeklyDemand = Math.max(1, Math.round(weeklySales * categoryFactor * marketingFactor * trendIndex));
    const labourPerUnit = salary / Math.max(1, estimatedWeeklyDemand * 4.33);
    const effectiveUnitCost = unitCost + labourPerUnit;
    let baselinePrice = effectiveUnitCost * 1.55;
    const competitor = Number(el("competitorPrice").value);
    if (competitor > effectiveUnitCost) baselinePrice = baselinePrice * 0.75 + competitor * 0.25;
    fields.regular.value = String(Math.max(effectiveUnitCost * 1.08, baselinePrice));
    fields.demand.value = String(estimatedWeeklyDemand);
    fields.season.value = String(season);
    fields.demandLevel.value = String(demandLevel);
    el("marketSeason").textContent = ["Winter", "Spring", "Summer", "Autumn"][season] + " outlook";
    ["low", "medium", "high"].forEach((level, index) => el(level + "DemandCard").classList.toggle("active", index === demandLevel));
    el("marketExplanation").textContent = `${DEMAND_LEVELS[demandLevel]} demand estimate for ${el("productName").value || "this product"}. Based on category seasonality, ${importedWeeklySales ? "uploaded sales history" : "a stock/restocking-based sales estimate"}, and marketing status. ${inventoryRisk}. Trend signal is illustrative, not a live social-media feed.`;
    return { unitCost, salary, stock, restockDays, labourPerUnit, effectiveUnitCost, weeklySales, demandScore };
  }

  function settings() {
    const profile = updateBusinessModel();
    return {
      regular: Number(fields.regular.value),
      cost: profile.effectiveUnitCost,
      unitCost: profile.unitCost,
      labourPerUnit: profile.labourPerUnit,
      stock: profile.stock,
      restockDays: profile.restockDays,
      baseDemand: Number(fields.demand.value),
      season: Number(fields.season.value),
      demand: Number(fields.demandLevel.value),
      marketing: Number(fields.marketing.value),
    };
  }

  function validateSettings() {
    const config = settings();
    const inputsValid = Number.isFinite(config.regular) && config.regular > 0
      && Number.isFinite(config.cost) && config.cost >= 0
      && Number.isFinite(config.baseDemand) && config.baseDemand > 0;
    if (!inputsValid) return "Enter a positive unit cost and valid stock or sales-history information.";
    const minAllowed = Math.max(config.regular * 0.8, config.cost + 0.01);
    if (minAllowed > config.regular * 1.2) return "Unit cost is too high: no price can satisfy both the cost and 120% price limit.";
    return "";
  }

  function safeIndexRange(config = settings()) {
    const minimum = Math.max(config.regular * 0.8, config.cost + Math.max(0.01, config.regular * 0.0001));
    const minIndex = PRICE_LEVELS.findIndex((level) => config.regular * level >= minimum - 1e-8);
    return { min: Math.max(0, minIndex), max: PRICE_LEVELS.length - 1 };
  }

  function priceFor(index, config = settings()) {
    return config.regular * PRICE_LEVELS[index];
  }

  function stateIndex(season, demand, priceIndex, marketing) {
    return (((season * 3 + demand) * PRICE_LEVELS.length + priceIndex) * 2 + marketing);
  }

  function legalActions(priceIndex, config = settings()) {
    const range = safeIndexRange(config);
    return ACTIONS.map((action, index) => ({ action, index, target: priceIndex + action.delta }))
      .filter(({ target }) => target >= range.min && target <= range.max);
  }

  function chooseAction(state, priceIndex, explore = false, config = settings()) {
    const available = legalActions(priceIndex, config);
    if (explore && Math.random() < explore) {
      return available[Math.floor(Math.random() * available.length)];
    }
    return available.reduce((best, candidate) =>
      qTable[state][candidate.index] > qTable[state][best.index] ? candidate : best, available[0]);
  }

  function estimateUnits(config, demand, season, marketing, priceIndex, randomFactor = 1) {
    const relativePrice = PRICE_LEVELS[priceIndex];
    const elasticity = 1.7;
    const units = config.baseDemand * DEMAND_FACTORS[demand] * SEASONS[season].factor
      * MARKETING_FACTORS[marketing] * Math.pow(relativePrice, -elasticity) * randomFactor;
    const replenished = config.stock + config.baseDemand * Math.min(7, config.restockDays) / Math.max(1, config.restockDays);
    return Math.max(0, Math.min(Math.round(units), Math.max(0, Math.round(replenished))));
  }

  function expectedProfit(config, demand, season, marketing, priceIndex) {
    return (priceFor(priceIndex, config) - config.cost)
      * estimateUnits(config, demand, season, marketing, priceIndex);
  }

  function nextDemand(currentDemand, priceDelta, marketing, season) {
    const adjustment = (marketing ? 0.18 : 0) + (priceDelta < 0 ? 0.12 : priceDelta > 0 ? -0.1 : 0)
      + (SEASONS[season].factor > 1.05 ? 0.08 : 0);
    const draw = Math.random();
    const central = currentDemand + adjustment;
    if (draw < 0.19) return Math.max(0, Math.min(2, Math.round(central - 1)));
    if (draw < 0.81) return Math.max(0, Math.min(2, Math.round(central)));
    return Math.max(0, Math.min(2, Math.round(central + 1)));
  }

  function trainAgent(episodes = 450) {
    const config = settings();
    const range = safeIndexRange(config);
    if (range.min > range.max) return;
    for (let run = 0; run < episodes; run += 1) {
      let season = Math.floor(Math.random() * SEASONS.length);
      let demand = Math.floor(Math.random() * DEMAND_LEVELS.length);
      let marketing = Math.floor(Math.random() * 2);
      let priceIndex = range.min + Math.floor(Math.random() * (range.max - range.min + 1));
      for (let week = 0; week < EPISODE_WEEKS; week += 1) {
        const state = stateIndex(season, demand, priceIndex, marketing);
        const exploration = Math.max(0.04, 0.75 * (1 - run / episodes));
        const selected = chooseAction(state, priceIndex, exploration, config);
        const target = selected.target;
        const priceDelta = target - priceIndex;
        const units = estimateUnits(config, demand, season, marketing, target, 0.86 + Math.random() * 0.28);
        const profit = (priceFor(target, config) - config.cost) * units;
        const reward = profit / Math.max(1, config.regular * config.baseDemand);
        const nextSeason = (season + (week === 2 || week === 5 || week === 8 ? 1 : 0)) % SEASONS.length;
        const nextMkt = Math.random() < 0.14 ? 1 - marketing : marketing;
        const nextDem = nextDemand(demand, priceDelta, nextMkt, nextSeason);
        const nextState = stateIndex(nextSeason, nextDem, target, nextMkt);
        const nextOptions = legalActions(target, config);
        const bestNext = Math.max(...nextOptions.map((option) => qTable[nextState][option.index]));
        const old = qTable[state][selected.index];
        qTable[state][selected.index] = old + ALPHA * (reward + GAMMA * bestNext - old);
        season = nextSeason;
        demand = nextDem;
        marketing = nextMkt;
        priceIndex = target;
      }
    }
    trained = true;
  }

  function resetEpisode(keepPrice = false) {
    episode = {
      week: 1,
      profit: 0,
      history: [],
      priceIndex: keepPrice ? episode.priceIndex : 4,
      pending: null,
    };
    const range = safeIndexRange();
    episode.priceIndex = Math.max(range.min, Math.min(range.max, episode.priceIndex));
    el("activityBody").innerHTML = '<tr class="empty-row"><td colspan="7">No decisions yet. Train the agent or simulate your current price to begin.</td></tr>';
    el("activityCount").textContent = "0 decisions";
    renderAll();
    toast("Episode reset. Your trained Q-table is preserved.");
  }

  function formatMoney(value, digits = 0) {
    return `Rs ${new Intl.NumberFormat("en-PK", { maximumFractionDigits: digits, minimumFractionDigits: digits }).format(Number(value) || 0)}`;
  }

  function contextLabel(demand = Number(fields.demandLevel.value), marketing = Number(fields.marketing.value), season = Number(fields.season.value)) {
    return `${DEMAND_LEVELS[demand]} demand · ${SEASONS[season].name} · Marketing ${marketing ? "on" : "off"}`;
  }

  function currentRecommendation() {
    const issue = validateSettings();
    if (issue) {
      toast(issue);
      return null;
    }
    const config = settings();
    const season = config.season;
    const demand = config.demand;
    const marketing = config.marketing;
    const state = stateIndex(season, demand, episode.priceIndex, marketing);
    return chooseAction(state, episode.priceIndex, false, config);
  }

  function renderRecommendation() {
    const body = el("recommendationBody");
    const button = el("recommendButton");
    const approval = el("approvalInline");
    if (episode.pending) {
      const rec = episode.pending;
      const newPrice = priceFor(rec.target);
      body.innerHTML = recommendationMarkup(rec, newPrice, "Manager approval required before this price can take effect.");
      button.textContent = "Waiting for approval";
      button.disabled = true;
      approval.classList.remove("hidden");
      approval.innerHTML = `<strong>Manager review · ${rec.action.name}</strong><p>This two-level move changes the price from ${formatMoney(priceFor(episode.priceIndex))} to ${formatMoney(newPrice)}. Review the change before applying it.</p><div class="approval-buttons"><button class="button button-approve" id="approveButton">Approve & apply</button><button class="button button-reject" id="rejectButton">Reject</button></div>`;
      el("approveButton").addEventListener("click", () => commitRecommendation(true));
      el("rejectButton").addEventListener("click", rejectRecommendation);
      return;
    }
    approval.classList.add("hidden");
    if (!episode.lastRecommendation) {
      body.innerHTML = `<div class="empty-state-icon">↗</div><h3>${trained ? "Your agent is ready" : "Train your pricing agent"}</h3><p>${trained ? "The Q-table is trained. Get a recommendation for the current shop situation." : "Run a quick 12-week simulation so the Q-learning agent can explore price actions and estimate long-term profit."}</p>`;
      button.disabled = !trained;
      button.innerHTML = 'Get recommendation <span>→</span>';
      return;
    }
    const rec = episode.lastRecommendation;
    body.innerHTML = recommendationMarkup(rec, priceFor(rec.target));
    button.disabled = !trained;
    if (rec.action.delta === 0) button.innerHTML = 'Keep this price <span>✓</span>';
    else if (Math.abs(rec.action.delta) === 2) button.innerHTML = 'Request manager approval <span>→</span>';
    else button.innerHTML = 'Apply recommendation <span>→</span>';
  }

  function recommendationMarkup(rec, price, message = "") {
    const direction = rec.action.delta === 0 ? "No change" : `${rec.action.delta > 0 ? "+" : "−"}${Math.abs(rec.action.delta)} price level${Math.abs(rec.action.delta) === 1 ? "" : "s"}`;
    const expected = expectedProfit(settings(), Number(fields.demandLevel.value), Number(fields.season.value), Number(fields.marketing.value), rec.target);
    const currentExpected = expectedProfit(settings(), Number(fields.demandLevel.value), Number(fields.season.value), Number(fields.marketing.value), episode.priceIndex);
    const change = expected - currentExpected;
    const reason = rec.action.delta === 0
      ? "Based on the learned Q-values, holding this price has the strongest estimated long-term return in this situation."
      : `The agent estimates ${formatMoney(Math.abs(change), 0)} ${change >= 0 ? "more" : "less"} weekly profit than holding, based on the configured demand response.`;
    return `<div class="recommendation-result"><div class="rec-action-line"><span class="rec-action-label">${rec.action.name.replace("_", " ")}</span><span class="rec-direction">${direction}</span></div><div class="rec-price">${formatMoney(price)}</div><p class="rec-explanation">${message || reason}</p><div class="rec-metrics"><div class="rec-metric"><span>Expected units</span><strong>${estimateUnits(settings(), Number(fields.demandLevel.value), Number(fields.season.value), Number(fields.marketing.value), rec.target)}</strong></div><div class="rec-metric"><span>Est. weekly profit</span><strong>${formatMoney(expected, 0)}</strong></div><div class="rec-metric"><span>Price vs regular</span><strong>${Math.round(PRICE_LEVELS[rec.target] * 100)}%</strong></div></div></div>`;
  }

  function setRecommendation() {
    if (!trained) {
      toast("Train the agent before requesting a recommendation.");
      return;
    }
    const rec = currentRecommendation();
    if (!rec) return;
    episode.lastRecommendation = rec;
    renderRecommendation();
  }

  function commitRecommendation(approved = false) {
    const rec = episode.pending || episode.lastRecommendation;
    if (!rec) return;
    if (Math.abs(rec.action.delta) === 2 && !approved) {
      episode.pending = rec;
      renderRecommendation();
      toast("Manager approval is required for a two-level price change.");
      return;
    }
    episode.pending = null;
    simulateWeek(rec.target, rec.action.name, approved ? "Approved" : "Applied", true);
  }

  function rejectRecommendation() {
    const rejected = episode.pending;
    episode.pending = null;
    episode.lastRecommendation = null;
    addActivity({
      week: episode.week, context: contextLabel(), action: rejected.action.name,
      price: priceFor(episode.priceIndex), units: "—", profit: null, status: "Rejected",
    });
    renderRecommendation();
    toast("Recommendation rejected. No price change was made.");
  }

  function simulateWeek(priceIndex = episode.priceIndex, actionName = "KEEP", status = "Simulated", advance = true) {
    const issue = validateSettings();
    if (issue) {
      toast(issue);
      return;
    }
    const config = settings();
    const previousPriceIndex = episode.priceIndex;
    const demand = config.demand;
    const season = config.season;
    const marketing = config.marketing;
    const units = estimateUnits(config, demand, season, marketing, priceIndex, 0.88 + Math.random() * 0.24);
    const profit = (priceFor(priceIndex, config) - config.cost) * units;
    episode.priceIndex = priceIndex;
    episode.profit += profit;
    const record = {
      week: episode.week, context: contextLabel(demand, marketing, season), action: actionName,
      price: priceFor(priceIndex, config), units, profit, status,
    };
    episode.history.push(record);
    addActivity(record);
    if (advance) {
      const nextWeek = episode.week + 1;
      if (nextWeek > EPISODE_WEEKS) {
        episode.week = EPISODE_WEEKS;
        episode.finished = true;
      } else {
        episode.week = nextWeek;
        if (episode.week === 4 || episode.week === 7 || episode.week === 10) {
          fields.season.value = String((config.season + 1) % SEASONS.length);
        }
        fields.demandLevel.value = String(nextDemand(demand, priceIndex - previousPriceIndex, marketing, Number(fields.season.value)));
      }
    }
    episode.lastRecommendation = null;
    episode.pending = null;
    renderAll();
    toast(`${status === "Approved" ? "Approved price" : "Week simulated"} at ${formatMoney(priceFor(priceIndex))}.`);
  }

  function simulateCurrentPrice() {
    if (episode.finished) {
      toast("This 12-week episode is complete. Reset the episode to continue.");
      return;
    }
    simulateWeek(episode.priceIndex, "KEEP", "Simulated", true);
  }

  function addActivity(record) {
    const body = el("activityBody");
    const empty = body.querySelector(".empty-row");
    if (empty) empty.remove();
    const row = document.createElement("tr");
    const statusClass = record.status === "Approved" ? "approved" : record.status === "Simulated" ? "simulated" : "";
    row.innerHTML = `<td>Week ${record.week}</td><td>${escapeHtml(record.context)}</td><td><span class="action-pill">${escapeHtml(record.action)}</span></td><td>${formatMoney(record.price)}</td><td>${record.units}</td><td class="${record.profit === null ? "" : "profit-positive"}">${record.profit === null ? "—" : formatMoney(record.profit, 0)}</td><td><span class="status-pill ${statusClass}">${escapeHtml(record.status)}</span></td>`;
    body.prepend(row);
    el("activityCount").textContent = `${body.querySelectorAll("tr").length} decision${body.querySelectorAll("tr").length === 1 ? "" : "s"}`;
  }

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
  }

  function drawChart() {
    const svg = el("profitChart");
    const w = 640, h = 166, left = 5, right = 635, top = 8, bottom = 153;
    const points = episode.history.map((item, index) => {
      const x = episode.history.length < 2 ? left + 18 : left + 18 + index * ((right - left - 36) / (EPISODE_WEEKS - 1));
      return { x, y: bottom - Math.max(0, Math.min(item.profit, 700)) / 700 * (bottom - top) };
    });
    const line = points.map((point) => `${point.x},${point.y}`).join(" ");
    const area = points.length ? `${points[0].x},${bottom} ${line} ${points[points.length - 1].x},${bottom}` : "";
    svg.innerHTML = `<defs><linearGradient id="profitGradient" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#55b582" stop-opacity=".22"/><stop offset="1" stop-color="#55b582" stop-opacity="0"/></linearGradient></defs>
      <line class="grid-line" x1="0" y1="8" x2="640" y2="8"/><line class="grid-line" x1="0" y1="52" x2="640" y2="52"/><line class="grid-line" x1="0" y1="97" x2="640" y2="97"/><line class="grid-line" x1="0" y1="153" x2="640" y2="153"/>
      ${points.length ? `<polygon class="area" points="${area}"/><polyline class="profit-line" points="${line}"/>${points.map((point) => `<circle class="profit-point" cx="${point.x}" cy="${point.y}" r="3"/>`).join("")}` : `<line x1="0" y1="149" x2="640" y2="149" stroke="#d7e8dd" stroke-dasharray="4 5"/>`}`;
    if (episode.history.length) {
      const average = episode.history.reduce((total, item) => total + item.profit, 0) / episode.history.length;
      el("chartSummary").textContent = `${episode.history.length} week${episode.history.length === 1 ? "" : "s"} simulated · ${formatMoney(average, 0)} average weekly profit`;
    } else {
      el("chartSummary").textContent = "Simulate a week to start tracking profit.";
    }
  }

  function renderAll() {
    const config = settings();
    el("weekLabel").textContent = episode.finished ? "Episode complete" : `Week ${episode.week} of ${EPISODE_WEEKS}`;
    el("seasonLabel").textContent = SEASONS[config.season].name;
    el("profitValue").textContent = formatMoney(episode.profit, 0);
    el("priceValue").textContent = formatMoney(priceFor(episode.priceIndex));
    el("regularPriceLabel").textContent = formatMoney(config.regular);
    el("pricePosition").textContent = `${Math.round(PRICE_LEVELS[episode.priceIndex] * 100)}% of model baseline`;
    const last = episode.history[episode.history.length - 1];
    el("unitsValue").textContent = last ? last.units : "—";
    el("demandLabel").textContent = `${DEMAND_LEVELS[config.demand]} demand`;
    el("modelStatus").textContent = episode.finished ? "Episode complete" : trained ? "Agent trained" : "Ready to learn";
    el("trainingBadge").textContent = trained ? "Trained" : "Untrained";
    el("trainingMeta").textContent = trained ? "Q-table · 216 states" : "Q-table · 216 states";
    el("profitDelta").textContent = episode.history.length ? `${episode.history.length} / 12 weeks` : "Start fresh";
    drawChart();
    renderRecommendation();
    el("recommendButton").disabled = !trained || episode.finished || Boolean(episode.pending);
    el("simulateCurrentButton").disabled = episode.finished;
  }

  function showToast(message) {
    const toast = el("toast");
    toast.textContent = message;
    toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.add("hidden"), 3000);
  }
  const toast = showToast;

  function trainFromButton() {
    const issue = validateSettings();
    if (issue) return toast(issue);
    const button = el("trainButton");
    if (button) button.disabled = true;
    trainAgent();
    renderAll();
    toast("Q-learning complete: 450 simulated episodes × 12 weeks.");
    if (button) button.disabled = false;
  }

  el("recommendButton").addEventListener("click", () => {
    if (episode.lastRecommendation) commitRecommendation(false);
    else setRecommendation();
  });
  el("trainButton").addEventListener("click", trainFromButton);
  el("simulateCurrentButton").addEventListener("click", simulateCurrentPrice);
  el("resetButton").addEventListener("click", () => resetEpisode(false));
  for (const input of Object.values(fields)) {
    input.addEventListener("change", () => {
      if (input === fields.regular || input === fields.cost || input === fields.demand) {
        const issue = validateSettings();
        if (issue) {
          input.value = lastValidCoreInputs[input === fields.regular ? "regular" : input === fields.cost ? "cost" : "demand"];
          toast(issue);
          return;
        }
        lastValidCoreInputs = {
          regular: fields.regular.value,
          cost: fields.cost.value,
          demand: fields.demand.value,
        };
        qTable = Array.from({ length: STATE_COUNT }, () => Array(ACTIONS.length).fill(0));
        trained = false;
        resetEpisode(false);
      }
      if (input === fields.regular || input === fields.cost) {
        const range = safeIndexRange();
        episode.priceIndex = Math.max(range.min, Math.min(range.max, episode.priceIndex));
      }
      episode.lastRecommendation = null;
      renderAll();
    });
  }
  for (const link of document.querySelectorAll(".side-nav a")) {
    link.addEventListener("click", () => {
      document.querySelectorAll(".side-nav a").forEach((item) => item.classList.remove("active"));
      link.classList.add("active");
    });
  }

  // Recalculate the model whenever a business-owner input changes.
  ["productName", "productCategory", "unitCost", "labourSalary", "availableStock", "restockDays", "marketing", "competitorPrice"].forEach((id) => {
    el(id).addEventListener("input", () => {
      qTable = Array.from({ length: STATE_COUNT }, () => Array(ACTIONS.length).fill(0));
      trained = false;
      resetEpisode(false);
      updateBusinessModel();
    });
    el(id).addEventListener("change", () => { updateBusinessModel(); renderAll(); });
  });
  el("salesFile").addEventListener("change", async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    try {
      let rows;
      if (/\.csv$/i.test(file.name)) {
        const text = await file.text();
        rows = text.trim().split(/\r?\n/).map((line) => line.split(",").map((v) => v.replace(/^\"|\"$/g, "").trim()));
      } else if (window.XLSX) {
        const data = await file.arrayBuffer();
        const workbook = XLSX.read(data, { type: "array" });
        rows = XLSX.utils.sheet_to_json(workbook.Sheets[workbook.SheetNames[0]], { header: 1 });
      } else throw new Error("Excel reader could not load. Please export the file as CSV.");
      const header = (rows[0] || []).map((v) => String(v).toLowerCase());
      let col = header.findIndex((v) => /units|quantity|sales|sold/.test(v));
      if (col < 0) col = Math.max(0, header.length - 1);
      const values = rows.slice(1).map((r) => Number(String(r[col] ?? "").replace(/[^0-9.]/g, ""))).filter((v) => Number.isFinite(v) && v >= 0);
      if (!values.length) throw new Error("No numeric sales or quantity column found.");
      importedWeeklySales = Math.max(1, values.reduce((a, b) => a + b, 0) / values.length);
      el("salesFileStatus").textContent = `${file.name} · ${values.length} sales records loaded`;
      updateBusinessModel();
      qTable = Array.from({ length: STATE_COUNT }, () => Array(ACTIONS.length).fill(0));
      trained = false;
      resetEpisode(false);
      toast("Sales history imported. Demand estimate updated.");
    } catch (error) { toast(error.message || "Could not read this sales file."); }
  });

  // Start with a learned policy so the prototype can be explored immediately.
  updateBusinessModel();
  trainAgent(450);
  renderAll();
})();
