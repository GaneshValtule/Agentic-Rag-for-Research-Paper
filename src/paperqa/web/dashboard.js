// PaperQA dashboard: /dashboard/data (traces), /metrics (eval results), /health. Text via textContent only.
"use strict";

(() => {
  const $ = (s) => document.querySelector(s);

  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else n.setAttribute(k, String(v));
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      n.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return n;
  }

  const isNum = (x) => typeof x === "number" && isFinite(x);
  const pct = (x) => (isNum(x) ? (x * 100).toFixed(1) + "%" : "—");
  const sec = (x) => (isNum(x) ? x.toFixed(1) + " s" : "—");
  const num = (x, d = 2) => (isNum(x) ? x.toFixed(d) : "—");
  const usd = (x) => (!isNum(x) ? "—" : x === 0 ? "$0" : "$" + (x < 0.01 ? x.toFixed(4) : x.toFixed(3)));

  // A single-measure bar: one sequential hue, scaled to the column max, value always printed.
  function bar(value, max, fmt, label) {
    const w = isNum(value) && max > 0 ? Math.max(2, (value / max) * 100) : 0;
    const fill = el("div", { class: "fill" });
    fill.style.width = w.toFixed(1) + "%"; // CSSOM, allowed by the CSP (style attributes are not)
    return el("div", { class: "bar", title: label ? label + ": " + fmt(value) : fmt(value) },
      el("div", { class: "track", "aria-hidden": "true" }, fill),
      el("span", { class: "val", text: fmt(value) }));
  }

  function table(node, cols, rows, empty) {
    const head = el("thead", {}, el("tr", {}, cols.map((c) => el("th", { scope: "col", class: c.num ? "num" : null, text: c.label }))));
    const body = el("tbody");
    if (!rows.length) {
      body.append(el("tr", {}, el("td", { colspan: cols.length, class: "wrap", text: empty })));
    }
    for (const r of rows) {
      body.append(el("tr", {}, cols.map((c, i) => {
        const v = c.render(r);
        const cell = el(i === 0 ? "th" : "td", { class: [c.num ? "num" : "", c.cls || ""].join(" ").trim() || null, scope: i === 0 ? "row" : null });
        cell.append(v instanceof Node ? v : document.createTextNode(v));
        return cell;
      })));
    }
    node.replaceChildren(head, body);
  }

  const maxOf = (rows, k) => Math.max(0, ...rows.map((r) => (isNum(r[k]) ? r[k] : 0)));

  function tiles(t) {
    const items = [
      ["Questions", isNum(t.questions) ? String(t.questions) : "—"],
      ["Avg cost / answer", usd(t.cost_avg_usd)],
      ["Latency p50", sec(t.latency_p50_s)],
      ["Latency p95", sec(t.latency_p95_s)],
      ["Cache hit rate", pct(t.cache_hit_rate)],
      ["Abstained", pct(t.abstain_rate)],
      ["Used web", pct(t.web_rate)],
      ["Feedback", `▲ ${t.feedback_up ?? 0}  ▼ ${t.feedback_down ?? 0}`],
    ];
    $("#tiles").replaceChildren(...items.map(([k, v]) => el("div", { class: "tile" }, el("div", { class: "k", text: k }), el("div", { class: "v", text: v }))));
  }

  function routes(rows) {
    const m50 = maxOf(rows, "latency_p50_s"), m95 = maxOf(rows, "latency_p95_s"), mc = maxOf(rows, "cost_avg_usd");
    table($("#routes"), [
      { label: "Route", render: (r) => r.route },
      { label: "Questions", num: true, render: (r) => String(r.n) },
      { label: "Latency p50", cls: "barcell", render: (r) => bar(r.latency_p50_s, m95 || m50, sec, "p50") },
      { label: "Latency p95", cls: "barcell", render: (r) => bar(r.latency_p95_s, m95, sec, "p95") },
      { label: "Avg cost", cls: "barcell", render: (r) => bar(r.cost_avg_usd, mc, usd, "avg cost") },
      { label: "Model calls", num: true, render: (r) => num(r.llm_calls_avg, 1) },
      { label: "Abstain", num: true, render: (r) => pct(r.abstain_rate) },
      { label: "Web", num: true, render: (r) => pct(r.web_rate) },
    ], rows, "No answered questions in this period yet.");
  }

  function evals(m) {
    const rows = Object.entries(m.answers || {}).map(([key, v]) => ({ key, ...v, ...(v.summary || {}) }));
    const fmtTs = (ts) => (ts ? ts.replace(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2}).*/, "$1-$2-$3 $4:$5") : "—");
    table($("#evals"), [
      { label: "System", render: (r) => r.key },
      { label: "Run", render: (r) => fmtTs(r.timestamp) },
      { label: "n", num: true, render: (r) => String(r.n ?? "—") },
      { label: "Correct", cls: "barcell", render: (r) => bar(r.correctness, 1, pct, "correctness") },
      { label: "Faithful", num: true, render: (r) => pct(r.faithfulness) },
      { label: "Citation acc.", num: true, render: (r) => pct(r.citation_accuracy) },
      { label: "Abstention acc.", num: true, render: (r) => pct(r.abstention_accuracy) },
      { label: "False abstain", num: true, render: (r) => pct(r.false_abstention_rate) },
      { label: "Routing", num: true, render: (r) => pct(r.routing_accuracy) },
      { label: "p50", num: true, render: (r) => sec(r.latency_p50_s) },
      { label: "p95", num: true, render: (r) => sec(r.latency_p95_s) },
      { label: "Cost / q", num: true, render: (r) => usd(r.cost_per_question_usd) },
    ], rows, "No answer evaluation results yet (run python -m paperqa.eval.answers).");
    $("#eval-note").textContent = "Newest summary per system from " + (m.results_dir || "results") + "/. “_subN” rows are CI subset runs.";

    const ret = Object.entries(m.retrieval || {}).map(([mode, v]) => ({ mode, ...v }));
    table($("#retrieval"), [
      { label: "Retrieval", render: (r) => r.mode },
      { label: "Recall@5", cls: "barcell", render: (r) => bar(r["recall@5"], 1, (x) => num(x, 3), "recall@5") },
      { label: "MRR@10", cls: "barcell", render: (r) => bar(r["mrr@10"], 1, (x) => num(x, 3), "MRR@10") },
      { label: "Questions", num: true, render: (r) => String(r.n ?? "—") },
      { label: "s / query", num: true, render: (r) => num(r.sec_per_query, 2) },
    ], ret, "No retrieval evaluation yet (run python -m paperqa.eval.retrieval).");
  }

  function recent(rows) {
    table($("#recent"), [
      { label: "When", render: (r) => new Date(r.created_at).toLocaleString() },
      { label: "Question", cls: "wrap", render: (r) => {
        const b = el("button", { type: "button", class: "linklike", title: "Show the trace", text: r.question || r.trace_id });
        b.addEventListener("click", () => showTrace(r.trace_id, b));
        return b;
      } },
      { label: "Route", render: (r) => r.route },
      { label: "Latency", num: true, render: (r) => sec(r.latency_s) },
      { label: "Cost", num: true, render: (r) => usd(r.cost_usd) },
      { label: "Flags", render: (r) => [r.abstained && "abstained", r.used_web && "web", r.cached && "cached"].filter(Boolean).join(", ") || "—" },
    ], rows, "No questions yet.");
  }

  function health(h) {
    const box = $("#health");
    if (!h || !h.checks) { box.replaceChildren(); return; }
    box.replaceChildren(...Object.entries(h.checks).map(([name, c]) => {
      let extra = "";
      if (name === "ollama" && c.ok && c.models_ready === false) extra = " (models missing)";
      if (name === "qdrant" && c.ok && c.collection_exists === false) extra = " (no collection)";
      return el("span", { class: "pill " + (c.ok ? "ok" : "bad"), title: c.error || "" }, (c.ok ? "● " : "○ ") + name + (c.ok ? " ok" : " down") + extra);
    }));
  }

  // Admin data (/dashboard/data, /trace/*, /feedback/export) needs a Bearer token on the
  // serverless deployment, so it is fetched, never linked. The token is kept for this tab only.
  const TOKEN_KEY = "paperqa-admin-token";
  function token() {
    try { return sessionStorage.getItem(TOKEN_KEY) || ""; } catch { return ""; }
  }
  function askToken() {
    const entered = window.prompt("Admin token for the dashboard:");
    if (!entered) return false;
    try { sessionStorage.setItem(TOKEN_KEY, entered.trim()); } catch { /* storage blocked */ }
    return true;
  }

  // retryOn: statuses that mean "no or wrong token" for this URL (asks once, then retries).
  async function adminFetch(url, accept, retryOn = [401]) {
    const headers = { Accept: accept };
    const t = token();
    if (t) headers.Authorization = "Bearer " + t;
    const r = await fetch(url, { headers });
    if (retryOn.includes(r.status) && askToken()) return adminFetch(url, accept, []);
    return r;
  }

  async function getJSON(url) {
    const r = await adminFetch(url, "application/json", url.startsWith("/dashboard/data") ? [401, 404] : []);
    const body = await r.json().catch(() => null);
    return { ok: r.ok, status: r.status, body };
  }

  let lastTrigger = null; // element to return focus to when the trace view closes

  async function showTrace(traceId, trigger) {
    const sec = $("#trace"), pre = $("#trace-json");
    $("#trace-h").textContent = "Trace " + traceId;
    pre.textContent = "Loading…";
    sec.hidden = false;
    sec.scrollIntoView({ block: "start" });
    lastTrigger = trigger || null;
    try {
      const r = await adminFetch("/trace/" + encodeURIComponent(traceId), "application/json");
      if (!r.ok) {
        pre.textContent = r.status === 404 ? "Trace not found (it may have expired)." : "Could not load the trace (HTTP " + r.status + ").";
        return;
      }
      const body = await r.json();
      pre.textContent = JSON.stringify(body, null, 2);
    } catch {
      pre.textContent = "Could not load the trace (network).";
    }
    pre.focus();
  }

  $("#trace-close").addEventListener("click", () => {
    $("#trace").hidden = true;
    $("#trace-json").textContent = "";
    if (lastTrigger && document.body.contains(lastTrigger)) lastTrigger.focus();
  });

  async function downloadExport() {
    const status = $("#export-status");
    status.textContent = "Preparing…";
    try {
      const r = await adminFetch("/feedback/export?include_feedback=true", "application/x-ndjson");
      if (!r.ok) { status.textContent = "Export failed (HTTP " + r.status + ")."; return; }
      const url = URL.createObjectURL(await r.blob());
      const a = el("a", { href: url, download: "feedback_testset.jsonl" });
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      status.textContent = "Downloaded.";
    } catch {
      status.textContent = "Export failed (network).";
    }
  }
  $("#export").addEventListener("click", downloadExport);

  async function load() {
    const days = $("#days").value;
    $("#status").textContent = "Loading…";
    const [d, m, h] = await Promise.allSettled([getJSON("/dashboard/data?days=" + days), getJSON("/metrics"), getJSON("/health")]);
    const problems = [];
    if (d.status === "fulfilled" && d.value.ok) {
      tiles(d.value.body.totals || {});
      routes(d.value.body.by_route || []);
      recent(d.value.body.recent || []);
    } else {
      problems.push("usage data unavailable (database down?)");
      tiles({}); routes([]); recent([]);
    }
    if (m.status === "fulfilled" && m.value.ok) evals(m.value.body);
    else { problems.push("evaluation metrics unavailable"); evals({}); }
    health(h.status === "fulfilled" ? h.value.body : null);
    $("#status").textContent = problems.length ? "Note: " + problems.join("; ") + "." : "Updated " + new Date().toLocaleTimeString() + ".";
  }

  $("#days").addEventListener("change", load);
  load();
})();
