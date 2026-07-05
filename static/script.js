(function () {
  "use strict";

  // ---- Tabs ----
  const tabs = document.querySelectorAll(".tab");
  const panels = document.querySelectorAll(".tab-panel");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => { t.classList.remove("active"); t.setAttribute("aria-selected", "false"); });
      panels.forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");
      document.querySelector(`.tab-panel[data-panel="${tab.dataset.tab}"]`).classList.add("active");
    });
  });

  // ---- Range <-> number mirroring ----
  document.querySelectorAll(".range-row").forEach((row) => {
    const range = row.querySelector('input[type="range"]');
    const number = row.querySelector(".mirror-input");
    if (!range || !number) return;
    range.addEventListener("input", () => { number.value = range.value; });
    number.addEventListener("input", () => {
      let v = Number(number.value);
      if (Number.isNaN(v)) return;
      v = Math.min(Number(range.max), Math.max(Number(range.min), v));
      range.value = v;
    });
  });

  // ---- Variant toggle (full vs early) ----
  const toggle = document.getElementById("variant-toggle");
  const variantInput = document.getElementById("variant-input");
  const labelFull = document.getElementById("variant-label-full");
  const labelEarly = document.getElementById("variant-label-early");
  const leakageFields = document.querySelectorAll('[data-leakage="true"]');

  function setVariant(isEarly) {
    toggle.setAttribute("aria-checked", String(isEarly));
    variantInput.value = isEarly ? "early" : "full";
    labelFull.classList.toggle("active-variant", !isEarly);
    labelEarly.classList.toggle("active-variant", isEarly);
    leakageFields.forEach((f) => { f.style.opacity = isEarly ? 0.35 : 1; });
    leakageFields.forEach((f) => {
      f.querySelectorAll("input, select").forEach((el) => { el.disabled = isEarly; });
    });
  }
  setVariant(false);
  toggle.addEventListener("click", () => setVariant(toggle.getAttribute("aria-checked") !== "true"));

  // ---- Gauge helpers ----
  const GAUGE_ARC_LENGTH = 298; // approximate path length of the semicircle
  function updateGauge(score) {
    const pct = Math.min(1, Math.max(0, score / 20));
    const fill = document.getElementById("gauge-fill");
    const needle = document.getElementById("gauge-needle");
    fill.style.strokeDashoffset = String(GAUGE_ARC_LENGTH * (1 - pct));
    const angle = -90 + pct * 180; // -90deg (left) to +90deg (right)
    needle.style.transform = `rotate(${angle}deg)`;

    let color = "#A6362A";
    if (score > 14) color = "#3E6B4C";
    else if (score > 9) color = "#96701F";
    fill.style.stroke = color;
  }

  // ---- Submit handler ----
  const form = document.getElementById("predict-form");
  const emptyBox = document.getElementById("report-empty");
  const resultBox = document.getElementById("report-result");
  const errorBox = document.getElementById("report-errors");
  const errorList = document.getElementById("error-list");
  const modelBadge = document.getElementById("report-model-badge");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const formData = new FormData(form);
    const payload = {};
    formData.forEach((value, key) => { payload[key] = value; });

    let response, data;
    try {
      response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      data = await response.json();
    } catch (err) {
      showErrors(["Could not reach the server. Please try again."]);
      return;
    }

    if (!response.ok) {
      showErrors(data.errors || ["Something went wrong."]);
      return;
    }

    showResult(data);
  });

  function showErrors(errors) {
    emptyBox.classList.add("hidden");
    resultBox.classList.add("hidden");
    errorBox.classList.remove("hidden");
    errorList.innerHTML = "";
    errors.forEach((msg) => {
      const li = document.createElement("li");
      li.textContent = msg;
      errorList.appendChild(li);
    });
  }

  function showResult(data) {
    emptyBox.classList.add("hidden");
    errorBox.classList.add("hidden");
    resultBox.classList.remove("hidden");

    modelBadge.textContent = `${data.model_type} \u00B7 R\u00B2 ${data.model_r2}`;

    const stamp = document.getElementById("result-stamp");
    stamp.className = "stamp level-" + data.category.level;
    document.getElementById("result-score").textContent = data.score;
    document.getElementById("result-verdict").textContent = `${data.category.emoji} ${data.category.label}`;
    document.getElementById("result-range").textContent =
      `Likely range: ${data.range.low} to ${data.range.high} / 20`;

    updateGauge(data.score);

    const list = document.getElementById("feature-list");
    list.innerHTML = "";
    const maxImportance = Math.max(...data.top_features.map((f) => f.importance), 0.0001);
    data.top_features.forEach((f) => {
      const li = document.createElement("li");
      const pct = Math.max(4, Math.round((f.importance / maxImportance) * 100));
      li.innerHTML = `
        <span class="feature-name">${f.feature}</span>
        <span class="feature-bar-track"><span class="feature-bar-fill" style="width:${pct}%"></span></span>
      `;
      list.appendChild(li);
    });
  }
})();
