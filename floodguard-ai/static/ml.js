/* =====================================================================
   FloodGuard AI – machine-learning river model card
   Train a gradient-boosting model on 10 years of this river's history,
   show its backtest scores, what it relies on, and its forecast.
   ===================================================================== */
"use strict";

const mlState = { locationId: null, info: null, poll: null };

function pct(value, digits = 0) {
  return value == null ? "–" : `${(value * 100).toLocaleString(locale(), { maximumFractionDigits: digits })}%`;
}

async function loadModel() {
  const id = state.selectedId;
  if (!id) return;
  mlState.locationId = id;
  let res;
  try { res = await api(`/api/locations/${id}/model`); } catch (err) {
    $("#ml-body").innerHTML = `<p class="muted small">${esc(err.message)}</p>`;
    return;
  }
  if (id !== state.selectedId) return;
  mlState.info = res;
  renderModel(res);
  const training = res.job?.state === "training";
  clearTimeout(mlState.poll);
  if (training) mlState.poll = setTimeout(loadModel, 2000);
  else if (res.job?.state === "done" && mlState.wasTraining) {
    toast(t("ml.ready"), "success");
    loadAnalysis({ quiet: true });   // show the new forecast line on the river chart
  }
  mlState.wasTraining = training;
}

function renderModel(res) {
  const body = $("#ml-body");
  const trainBtn = $("#ml-train");
  const delBtn = $("#ml-delete");
  const info = res.info;
  const job = res.job;
  trainBtn.hidden = !FG.can("operator") || !res.significant;
  trainBtn.disabled = job?.state === "training";
  trainBtn.textContent = info ? t("ml.retrain") : t("ml.train");
  delBtn.hidden = !FG.can("admin") || !info;

  if (!res.significant) {
    body.innerHTML = `<p class="muted">${t("ml.noRiver")}</p>`;
    return;
  }
  let html = "";
  if (job?.state === "training") {
    html += `<div class="ml-progress"><div class="ml-progress-head"><span>${esc(job.message || t("ml.training"))}</span>
      <b>${Math.round((job.progress || 0) * 100)}%</b></div>
      <div class="progress"><span style="width:${Math.round((job.progress || 0) * 100)}%"></span></div>
      <p class="muted small">${t("ml.trainingHint")}</p></div>`;
  } else if (job?.state === "error") {
    html += `<p class="form-error">${esc(job.message)}</p>`;
  }
  if (!info) {
    if (job?.state !== "training") {
      html += `<div class="ml-empty"><p>${t("ml.explain")}</p>
        <ul class="muted small"><li>${t("ml.bullet1")}</li><li>${t("ml.bullet2")}</li><li>${t("ml.bullet3")}</li></ul>
        ${FG.can("operator") ? "" : `<p class="muted small">${t("ml.askOperator")}</p>`}</div>`;
    }
    body.innerHTML = html;
    return;
  }

  const m3 = info.metrics["3"];
  const skill = m3.skill;
  const verdict = skill == null ? "" : skill >= 0.3 ? t("ml.verdictGood") : skill > 0 ? t("ml.verdictOk") : t("ml.verdictPoor");
  html += `
    <div class="ml-metrics">
      <div class="kpi"><div class="k-label">${t("ml.skill")}</div><div class="k-value">${skill == null ? "–" : (skill > 0 ? "+" : "") + pct(skill)}</div>
        <div class="k-sub">${t("ml.skillSub")}</div></div>
      <div class="kpi"><div class="k-label">${t("ml.nse")}</div><div class="k-value">${m3.nse.toFixed(2)}</div>
        <div class="k-sub">${t("ml.nseSub", { p: m3.nse_persistence.toFixed(2) })}</div></div>
      <div class="kpi"><div class="k-label">${t("ml.detect")}</div><div class="k-value">${pct(m3.detection_rate)}</div>
        <div class="k-sub">${t("ml.detectSub", { n: m3.high_flow_days })}</div></div>
    </div>
    <p class="small">${verdict}</p>
    <div class="ml-grid">
      <div>
        <h4>${t("ml.byHorizon")}</h4>
        <table class="table compact">
          <thead><tr><th>${t("ml.ahead")}</th><th>NSE</th><th>${t("ml.vsPersist")}</th><th>${t("ml.mae")}</th></tr></thead>
          <tbody>${info.horizons.map((h) => {
            const m = info.metrics[String(h)];
            return `<tr><td>${t("ml.days", { n: h })}</td><td class="num">${m.nse.toFixed(3)}</td>
              <td class="num">${m.skill == null ? "–" : (m.skill > 0 ? "+" : "") + pct(m.skill)}</td>
              <td class="num">${m.mae.toLocaleString(locale(), { maximumFractionDigits: 1 })}</td></tr>`;
          }).join("")}</tbody>
        </table>
      </div>
      <div>
        <h4>${t("ml.reliesOn")}</h4>
        <ul class="importance">${info.importance.slice(0, 6).map((f) => `
          <li><span class="imp-label">${esc(t(`feat.${f.feature}`) || f.label)}</span>
            <span class="imp-bar"><span style="width:${Math.max(2, f.share / info.importance[0].share * 100)}%"></span></span>
            <span class="imp-val">${pct(f.share)}</span></li>`).join("")}</ul>
      </div>
    </div>
    ${info.backtest ? `<h4>${t("ml.backtest")}</h4><div class="chart-box short"><canvas id="ml-chart" role="img" aria-label="${t("ml.backtest")}"></canvas></div>` : ""}
    <p class="muted small">${t("ml.footer", {
      when: new Date(info.trained_at).toLocaleString(locale(), { day: "numeric", month: "short", year: "numeric" }),
      from: info.data_start.slice(0, 4), to: info.data_end.slice(0, 4), test: info.test_start, s: info.duration_s,
    })}</p>`;
  body.innerHTML = html;
  if (info.backtest) renderBacktest(info.backtest);
}

function renderBacktest(bt) {
  if (!window.Chart) return;
  const theme = chartTheme();
  makeChart("ml", "#ml-chart", {
    type: "line",
    data: {
      labels: bt.dates.map((d) => parseDay(d).toLocaleDateString(locale(), { day: "numeric", month: "short" })),
      datasets: [
        { label: t("ml.observed"), data: bt.observed, borderColor: theme.accent, backgroundColor: theme.accent, borderWidth: 2, pointRadius: 0, tension: 0.2 },
        { label: t("ml.predicted"), data: bt.predicted, borderColor: theme.ml, backgroundColor: theme.ml, borderWidth: 2, borderDash: [6, 4], pointRadius: 0, tension: 0.2 },
      ],
    },
    options: baseOptions(theme, {
      plugins: {
        ...baseOptions(theme).plugins,
        legend: { display: true, position: "bottom", labels: baseOptions(theme).plugins.legend.labels },
        tooltip: {
          ...baseOptions(theme).plugins.tooltip,
          callbacks: {
            title: (items) => dateLong(bt.dates[items[0].dataIndex]),
            label: (item) => ` ${item.dataset.label}: ${fmt(item.raw, item.raw < 10 ? 1 : 0)} m³/s`,
          },
        },
      },
      scales: {
        x: { ...baseOptions(theme).scales.x, ticks: { color: theme.text, maxRotation: 0, autoSkip: true, maxTicksLimit: 8 } },
        y: baseOptions(theme).scales.y,
      },
    }),
  });
}

async function trainModel() {
  const id = state.selectedId;
  $("#ml-train").disabled = true;
  try {
    await api(`/api/locations/${id}/model/train`, { method: "POST" });
    toast(t("ml.started"), "info", 5000);
    mlState.wasTraining = true;
    loadModel();
  } catch (err) {
    toast(err.message, "error", 7000);
    $("#ml-train").disabled = false;
  }
}

async function deleteModel() {
  if (!confirm(t("ml.deleteConfirm"))) return;
  try {
    await api(`/api/locations/${state.selectedId}/model`, { method: "DELETE" });
    toast(t("ml.deleted"));
    loadAnalysis({ quiet: true });
    loadModel();
  } catch (err) { toast(err.message, "error"); }
}

FG.on("analysis", (payload) => {
  if (payload.location.id !== mlState.locationId || !mlState.info) loadModel();
  else if (mlState.info) renderModel(mlState.info);
});
FG.on("select", () => {
  clearTimeout(mlState.poll);
  mlState.info = null;
  mlState.wasTraining = false;
  $("#ml-body").innerHTML = '<span class="skeleton"></span><span class="skeleton" style="width:70%"></span>';
});
FG.on("lang", () => { if (mlState.info) renderModel(mlState.info); });
FG.on("boot", () => {
  $("#ml-train").addEventListener("click", trainModel);
  $("#ml-delete").addEventListener("click", deleteModel);
});
