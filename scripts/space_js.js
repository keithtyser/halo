let lbSort = { key: "pos", dir: 1 }, dsSort = { key: null, dir: 1 };

function jumpTo(id) {
  const el = document.getElementById(id);
  if (el) el.scrollIntoView({ behavior: "smooth" });
}

function esc(s) {
  return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function rowClass(name) {
  if (name.includes("MLR-Elite")) return "hl-mlr";
  if (name.includes("GPT-6.2")) return "hl-gpt";
  if (name.includes("Phase-2") || name.includes("R2-128")) return "hl-mid";
  if (name.startsWith("Base (")) return "hl-base";
  return "";
}

function sortRows(rows, st) {
  if (!st.key) return rows;
  return rows.slice().sort((a, b) => {
    const x = a[st.key], y = b[st.key];
    if (x === null || x === undefined) return 1;
    if (y === null || y === undefined) return -1;
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * st.dir;
  });
}

function setSort(which, key) {
  const st = which === "lb" ? lbSort : dsSort;
  st.dir = st.key === key ? -st.dir : 1;
  st.key = key;
  if (which === "lb") renderLB(); else renderDS();
}

function renderLB() {
  const q = document.getElementById("lb-search").value.trim().toLowerCase();
  const focus = document.getElementById("lb-focus").checked;
  const rows = sortRows(
    DATA.leaderboard_all.filter(r => (!focus || r.is_landmark) && (!q || r.method.toLowerCase().includes(q))),
    lbSort
  );
  document.getElementById("lb-count").textContent = `Showing ${rows.length} of ${DATA.leaderboard_all.length} methods`;
  document.getElementById("lb-body").innerHTML = rows.map(r => `
    <tr class="${rowClass(r.method)}">
      <td>${r.pos}</td>
      <td>${esc(r.method)}</td>
      <td>${Number(r.elo).toFixed(1)}</td>
      <td>+${Number(r.elo_plus).toFixed(0)} / -${Number(r.elo_minus).toFixed(0)}</td>
      <td>${Number(r.rank).toFixed(1)}</td>
      <td>${(Number(r.winrate) * 100).toFixed(1)}%</td>
      <td>${(Number(r.improvability) * 100).toFixed(1)}%</td>
    </tr>`).join("");
}

function fmtErr(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  const n = Number(v);
  if (Math.abs(n) >= 100) return n.toFixed(1);
  if (Math.abs(n) >= 10) return n.toFixed(2);
  return n.toFixed(4);
}

function metricLabel(r) {
  if (r.metric === "roc_auc") return "binary (1 - ROC AUC)";
  return `${r.problem_type} (${r.metric})`;
}

function renderDS() {
  const q = document.getElementById("ds-search").value.trim().toLowerCase();
  const pt = document.getElementById("ds-type").value;
  const cmp = document.getElementById("ds-cmp").value;
  const all = DATA.per_dataset_51;
  const wins = (a, b) => all.filter(r => r[a] < r[b]).length;
  const big = all.filter(r => r.n_train >= 10000);
  const bigWins = big.filter(r => r.mlr_k4 < r.base_k4).length;
  document.getElementById("ds-summary").textContent =
    `Lower error over all ${all.length} datasets at 4 attempts. MLR-Elite vs Base: ${wins("mlr_k4", "base_k4")} to ${wins("base_k4", "mlr_k4")} overall (${bigWins} of ${big.length} on datasets with >= 10,000 training rows). ` +
    `MLR-Elite vs CatBoost tuned + ensembled: ${wins("mlr_k4", "cat_te")} to ${wins("cat_te", "mlr_k4")}. ` +
    `GPT-6.2 Sol vs AutoGluon 1.6 extreme: ${wins("gpt_k4", "ag16_4h")} to ${wins("ag16_4h", "gpt_k4")}.`;

  const rows = sortRows(all.filter(r => {
    if (pt !== "all" && r.problem_type !== pt) return false;
    if (q && !r.dataset.toLowerCase().includes(q)) return false;
    if (cmp === "mlr_wins" && !(r.mlr_k4 < r.base_k4)) return false;
    if (cmp === "base_wins" && !(r.base_k4 < r.mlr_k4)) return false;
    if (cmp === "big10k" && !(r.n_train >= 10000)) return false;
    return true;
  }), dsSort);

  document.getElementById("ds-count").textContent = `Showing ${rows.length} of ${all.length} datasets`;
  const b = (v, other) => v < other ? ` style="font-weight:700;color:#f8fafc;"` : "";
  document.getElementById("ds-body").innerHTML = rows.map(r => `
    <tr>
      <td><code>${esc(r.dataset)}</code></td>
      <td>${esc(metricLabel(r))}</td>
      <td>${r.n_train.toLocaleString()} / ${r.n_test.toLocaleString()}</td>
      <td${b(r.base_k4, r.mlr_k4)}>${fmtErr(r.base_k4)}</td>
      <td${b(r.mlr_k4, r.base_k4)}>${fmtErr(r.mlr_k4)}</td>
      <td>${fmtErr(r.gpt_k4)}</td>
      <td>${fmtErr(r.gbm_def)}</td>
      <td>${fmtErr(r.cat_te)}</td>
      <td>${fmtErr(r.ag16_4h)}</td>
      <td>${fmtErr(r.causilo)}</td>
    </tr>`).join("");
}

renderLB();
renderDS();
