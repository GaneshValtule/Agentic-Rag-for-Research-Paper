// PaperQA chat page. Streams NDJSON from POST /ask and renders the agent path, answer,
// citations and feedback. All model/web text is inserted with textContent, never innerHTML.
"use strict";

(() => {
  const $ = (sel) => document.querySelector(sel);
  const thread = $("#thread");
  const form = $("#ask-form");
  const input = $("#question");
  const sendBtn = $("#send");
  const checkBox = $("#check-answer");
  const count = $("#count");
  const panel = $("#panel");
  const panelTitle = $("#panel-title");
  const panelBody = $("#panel-body");
  const scrim = $("#scrim");
  const MAX = 1000;

  let busy = false;
  let lastTrigger = null; // element to return focus to when the panel closes

  // ---------- tiny DOM helper (text only) ----------
  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? "" : String(v));
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      n.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return n;
  }

  // Only http(s) links from model/web output become hrefs.
  function safeUrl(u) {
    if (!u || typeof u !== "string") return null;
    try {
      const url = new URL(u, location.href);
      return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
    } catch { return null; }
  }
  function hostOf(u) { try { return new URL(u).hostname.replace(/^www\./, ""); } catch { return ""; } }
  function arxivUrl(c) {
    if (c.source === "paper" || c.source === "metadata") {
      return safeUrl(c.url) || (c.arxiv_id ? "https://arxiv.org/abs/" + encodeURIComponent(c.arxiv_id) : null);
    }
    return null;
  }

  // ---------- step vocabulary ----------
  const STATUS = {
    route: "Deciding where to look…",
    retrieve: "Searching the papers…",
    grade: "Checking that the passages are relevant…",
    rewrite: "Rewording the search…",
    web_search: "Searching the web…",
    web: "Searching the web…",
    metadata: "Looking up paper metadata…",
    write: "Writing the answer…",
    check: "Checking each claim against its source…",
    abstain: "Preparing the closest passages…",
    return: "Finishing…",
  };

  function failed(detail) {
    if (!detail || typeof detail !== "object") return false;
    if (detail.pass === false || detail.passed === false || detail.ok === false || detail.supported === false) return true;
    const v = String(detail.verdict || detail.result || "").toLowerCase();
    return v === "fail" || v === "failed" || v === "unsupported";
  }

  function stepLabel(name, detail) {
    // The agent reports what the step added to the path, e.g. ["route:papers"] or ["grade:fail"].
    if (detail && Array.isArray(detail.path) && detail.path.length) return detail.path.map(String).join(" + ");
    if (name === "route" && detail && detail.route) return "route:" + detail.route;
    if ((name === "grade" || name === "check") && detail && typeof detail === "object") {
      if (failed(detail)) return name + ":fail";
      if (detail.pass === true || detail.passed === true || detail.ok === true || detail.supported === true) return name + ":pass";
    }
    return name;
  }

  function chipClass(label) {
    if (/:fail$|^abstain/.test(label)) return "fail";
    if (/^web/.test(label)) return "web";
    return "done";
  }

  // ---------- one question/answer turn ----------
  function newTurn(question) {
    const intro = $("#intro");
    if (intro) intro.remove();
    const trail = el("ol", { class: "trail", "aria-label": "Agent path" });
    const statusText = el("span", { text: "Sending…" });
    const elapsed = el("span", { class: "elapsed", "aria-hidden": "true" });
    const status = el("p", { class: "status" },
      el("span", { role: "status", "aria-live": "polite" }, statusText), " ", elapsed);
    const body = el("div");
    const card = el("div", { class: "card" }, trail, status, body);
    const turn = el("article", { class: "turn", "aria-label": "Question and answer" },
      el("h2", { class: "q", text: question }), card);
    thread.append(turn);
    turn.scrollIntoView({ behavior: "smooth", block: "start" });
    return { turn, card, trail, status, statusText, elapsed, body, chips: [] };
  }

  function addChip(t, name) {
    const li = el("li", { class: "running" }, el("span", { class: "chip", text: name }));
    t.trail.append(li);
    t.chips.push({ name, li });
    return li;
  }

  function onStep(t, ev) {
    const name = String(ev.name || "step");
    const detail = ev.detail || {};
    if (ev.status === "start") {
      addChip(t, name);
      t.statusText.textContent = STATUS[name] || name + "…";
    } else {
      let chip = [...t.chips].reverse().find((c) => c.name === name && c.li.classList.contains("running"));
      if (!chip) chip = { name, li: addChip(t, name) };
      const label = stepLabel(name, detail);
      chip.li.className = chipClass(label);
      chip.li.firstChild.textContent = label;
    }
  }

  function finalTrail(t, path) {
    if (!Array.isArray(path) || !path.length) {
      t.trail.querySelectorAll(".running").forEach((li) => (li.className = "done"));
      return;
    }
    t.trail.replaceChildren(...path.map((p) => el("li", { class: chipClass(String(p)) },
      el("span", { class: "chip", text: String(p) }))));
  }

  // ---------- answer rendering ----------
  const CITE_RE = /\[(\d+(?:\s*[,;–-]\s*\d+)*)\]/g;

  function citeNumbers(group) {
    const out = [];
    for (const part of group.split(/\s*[,;]\s*/)) {
      const m = part.match(/^(\d+)\s*[–-]\s*(\d+)$/);
      if (m) {
        const a = +m[1], b = +m[2];
        if (b >= a && b - a < 20) for (let i = a; i <= b; i++) out.push(i);
      } else if (/^\d+$/.test(part)) out.push(+part);
    }
    return out;
  }

  function sourceLabel(c) {
    if (c.source === "web") return "Web source — not from the papers";
    if (c.source === "metadata") return "Paper metadata";
    return "Paper passage";
  }

  function citeButton(c, n, group) {
    const title = c.title || hostOf(c.url) || "source";
    return el("button", {
      type: "button", class: "cite " + (c.source || "paper"), "aria-controls": "panel", "aria-expanded": "false",
      "aria-label": `Source ${n}: ${title} (${sourceLabel(c)})`, "data-group": group,
      onclick: (e) => openPanel(c, e.currentTarget),
    }, String(n));
  }

  function renderAnswer(text, byN, group) {
    const p = el("div", { class: "answer" });
    let last = 0;
    for (const m of text.matchAll(CITE_RE)) {
      const nums = citeNumbers(m[1]);
      if (!nums.length || !nums.every((n) => byN.has(n))) continue; // leave unknown markers as text
      p.append(text.slice(last, m.index));
      nums.forEach((n) => p.append(citeButton(byN.get(n), n, group)));
      last = m.index + m[0].length;
    }
    p.append(text.slice(last));
    return p;
  }

  function sourceRow(c, label, group) {
    const sub = [];
    if (c.source === "paper" && c.section_path && c.section_path.length) sub.push(c.section_path.join(" › "));
    if (c.arxiv_id) sub.push("arXiv:" + c.arxiv_id);
    if (c.source === "web" && c.url) sub.push(hostOf(c.url));
    return el("li", {}, el("button", {
      type: "button", class: "src", "aria-controls": "panel", "aria-expanded": "false", "data-group": group,
      onclick: (e) => openPanel(c, e.currentTarget),
    },
    el("span", { class: "n", text: label }),
    el("span", { class: "t" },
      el("span", { class: "tag " + (c.source || "paper"), text: c.source === "web" ? "Web" : c.source === "metadata" ? "Metadata" : "Paper" }),
      c.title || hostOf(c.url) || (c.text || "").slice(0, 80),
      sub.length ? el("span", { class: "sub", text: sub.join(" · ") }) : null)));
  }

  function fmtCost(x) {
    if (typeof x !== "number" || !isFinite(x)) return null;
    if (x === 0) return "$0";
    return "$" + (x < 0.01 ? x.toFixed(4) : x.toFixed(3));
  }

  let turnSeq = 0;

  function renderResult(t, r) {
    finalTrail(t, r.path);
    const group = "t" + ++turnSeq;
    const cits = Array.isArray(r.citations) ? r.citations : [];
    const byN = new Map(cits.map((c) => [Number(c.n), c]));
    const web = cits.filter((c) => c.source === "web");
    const nonWeb = cits.filter((c) => c.source !== "web");
    const parts = [];

    if (r.abstained) {
      parts.push(el("div", { class: "banner abstain" },
        el("span", {}, el("strong", { text: "Not answered from the papers. " }),
          "The collection does not seem to cover this question; the closest passages are listed below.")));
    }
    if (web.length || r.used_web) {
      parts.push(el("div", { class: "banner web", role: "note" },
        el("span", {}, el("strong", { text: "Web source — not from the papers. " }),
          web.length && !nonWeb.length
            ? "This answer is based on web search results, not on the paper collection."
            : "Parts of this answer come from web search results; those citations are marked.")));
    }
    if (cits.some((c) => c.source === "metadata")) {
      parts.push(el("div", { class: "banner abstain", role: "note" },
        el("span", {}, el("strong", { text: "From paper metadata. " }),
          "Answered from titles, authors, dates and abstracts in the collection.")));
    }

    parts.push(renderAnswer(String(r.answer || ""), byN, group));

    if (cits.length) {
      const sorted = [...cits].sort((a, b) => a.n - b.n);
      parts.push(el("section", { class: "sources", "aria-label": "Sources" },
        el("h3", { text: "Sources" }), el("ol", {}, sorted.map((c) => sourceRow(c, "[" + c.n + "]", group)))));
    }
    const closest = Array.isArray(r.closest_passages) ? r.closest_passages : [];
    if (r.abstained && closest.length) {
      parts.push(el("section", { class: "sources", "aria-label": "Closest passages" },
        el("h3", { text: "Closest passages in the papers" }),
        el("ol", {}, closest.map((c, i) => sourceRow({ ...c, source: c.source || "paper" }, String(i + 1), group)))));
    }

    parts.push(footer(r));
    t.body.replaceChildren(...parts);
  }

  function footer(r) {
    const bits = [];
    if (typeof r.latency_s === "number") bits.push(r.latency_s.toFixed(1) + " s");
    const cost = fmtCost(r.cost_usd);
    if (cost) bits.push(cost);
    if (r.n_llm_calls) bits.push(r.n_llm_calls + " model call" + (r.n_llm_calls === 1 ? "" : "s"));
    if (r.cached) bits.push("cached");
    if (r.route) bits.push("route: " + r.route);
    // Traces are admin-only (they hold every step's inputs), so the public page doesn't link them.
    const meta = el("div", { class: "meta" }, bits.join(" · "));
    return el("div", { class: "foot" }, meta, r.trace_id ? voteBox(r.trace_id) : null);
  }

  function voteBox(traceId) {
    const thanks = el("span", { class: "thanks", role: "status", "aria-live": "polite" });
    const up = el("button", { type: "button", "aria-pressed": "false", "aria-label": "Good answer", title: "Good answer" }, "▲ Helpful");
    const down = el("button", { type: "button", "aria-pressed": "false", "aria-label": "Bad answer", title: "Bad answer" }, "▼ Not helpful");
    const wrap = el("div", { class: "vote" }, up, down, thanks);
    const box = el("div", {}, wrap);

    // One vote per answer (the server keeps the first rating; a comment can be added once).
    function lock(on) { up.disabled = on; down.disabled = on; }

    async function send(rating, comment) {
      up.setAttribute("aria-pressed", String(rating === "up"));
      down.setAttribute("aria-pressed", String(rating === "down"));
      lock(true);
      thanks.textContent = "Saving…";
      try {
        const res = await fetch("/feedback", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ trace_id: traceId, rating, comment: comment || null }),
        });
        if (res.ok) thanks.textContent = "Thanks for the feedback.";
        else if (res.status === 409) thanks.textContent = "Feedback for this answer was already recorded.";
        else {
          thanks.textContent = "Could not save feedback (" + res.status + ").";
          if (!comment) lock(false);
        }
        return res.ok;
      } catch {
        thanks.textContent = "Could not save feedback (network).";
        if (!comment) lock(false);
        return false;
      }
    }

    up.addEventListener("click", () => { send("up"); });
    down.addEventListener("click", async () => {
      if (!(await send("down"))) return;
      if (box.querySelector(".comment")) return;
      const id = "c-" + traceId;
      const field = el("input", { id, type: "text", maxlength: "500", placeholder: "What was wrong? (optional)" });
      const f = el("form", { class: "comment" },
        el("label", { for: id, class: "sr-only", text: "What was wrong with the answer?" }), field,
        el("button", { type: "submit", text: "Send" }));
      f.addEventListener("submit", async (e) => {
        e.preventDefault();
        const text = field.value.trim();
        if (!text) return;
        if (await send("down", text)) f.remove();
      });
      box.append(f);
      field.focus();
    });
    return box;
  }

  // ---------- passage panel ----------
  function openPanel(c, trigger) {
    document.querySelectorAll('[aria-controls="panel"][aria-expanded="true"]')
      .forEach((b) => b.setAttribute("aria-expanded", "false"));
    if (trigger) trigger.setAttribute("aria-expanded", "true");
    lastTrigger = trigger || null;

    const kids = [];
    if (c.source === "web") {
      kids.push(el("p", { class: "notice web", text: "Web source — not from the papers. This text comes from a web search result and was not checked against the paper collection." }));
    } else if (c.source === "metadata") {
      kids.push(el("p", { class: "notice metadata", text: "Paper metadata — title, authors, dates or abstract, not a passage from the full text." }));
    }
    const where = [];
    if (c.arxiv_id) where.push("arXiv:" + c.arxiv_id);
    if (c.section_path && c.section_path.length) where.push(c.section_path.join(" › "));
    if (c.source === "web" && c.url) where.push(hostOf(c.url));
    if (where.length) kids.push(el("p", { class: "where", text: where.join("  ·  ") }));

    const passage = el("div", { class: "passage" });
    if (c.before) passage.append(el("span", { class: "ctx", text: c.before.trim() + "\n\n" }));
    passage.append(el("mark", { text: String(c.text || "").trim() }));
    if (c.after) passage.append(el("span", { class: "ctx", text: "\n\n" + c.after.trim() }));
    kids.push(passage);

    const links = el("p", { class: "links" });
    const ax = arxivUrl(c);
    if (ax) links.append(el("a", { href: ax, target: "_blank", rel: "noopener noreferrer", text: "Open on arXiv ↗" }));
    if (c.arxiv_id) links.append(el("a", { href: "https://arxiv.org/pdf/" + encodeURIComponent(c.arxiv_id), target: "_blank", rel: "noopener noreferrer", text: "PDF ↗" }));
    const wu = c.source === "web" ? safeUrl(c.url) : null;
    if (wu) links.append(el("a", { href: wu, target: "_blank", rel: "noopener noreferrer nofollow", text: "Open web page ↗" }));
    if (links.childNodes.length) kids.push(links);

    panelTitle.textContent = (c.n ? "[" + c.n + "] " : "") + (c.title || hostOf(c.url) || "Passage");
    panelBody.replaceChildren(...kids);
    panel.classList.add("open");
    scrim.classList.add("open");
    panel.scrollTop = 0;
    if (window.matchMedia("(max-width: 960px)").matches) panel.focus();
  }

  function closePanel() {
    panel.classList.remove("open");
    scrim.classList.remove("open");
    if (!window.matchMedia("(max-width: 960px)").matches) {
      panelTitle.textContent = "Sources";
      panelBody.replaceChildren(el("p", { class: "empty", text: "Click a citation marker in an answer to see the passage it points to." }));
    }
    document.querySelectorAll('[aria-controls="panel"][aria-expanded="true"]')
      .forEach((b) => b.setAttribute("aria-expanded", "false"));
    if (lastTrigger && document.contains(lastTrigger)) lastTrigger.focus();
  }
  $("#panel-close").addEventListener("click", closePanel);
  scrim.addEventListener("click", closePanel);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && panel.classList.contains("open")) closePanel(); });

  // ---------- asking ----------
  function showError(t, message) {
    t.trail.querySelectorAll(".running").forEach((li) => (li.className = "fail"));
    t.body.replaceChildren(el("div", { class: "banner error", role: "alert" },
      el("span", {}, el("strong", { text: "Something went wrong. " }), String(message || "Unknown error"))));
  }

  async function ask(question) {
    busy = true;
    sendBtn.disabled = true;
    const t = newTurn(question);
    const t0 = performance.now();
    const timer = setInterval(() => { t.elapsed.textContent = ((performance.now() - t0) / 1000).toFixed(0) + " s"; }, 1000);
    let gotFinal = false;

    const handle = (ev) => {
      if (!ev || typeof ev !== "object") return;
      if (ev.type === "step") onStep(t, ev);
      else if (ev.type === "queued") t.statusText.textContent = `Waiting for the model — position ${ev.position || 1} in line…`;
      else if (ev.type === "result" && ev.result) {
        gotFinal = true;
        t.statusText.textContent = ev.result.abstained ? "Done — not answered from the papers." : "Answer ready.";
        renderResult(t, ev.result);
      } else if (ev.type === "error") {
        gotFinal = true;
        t.statusText.textContent = "Failed.";
        showError(t, ev.message);
      }
    };

    try {
      const res = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/x-ndjson" },
        body: JSON.stringify({ question, check_answer: checkBox.checked }),
      });
      if (!res.ok) {
        let msg = "HTTP " + res.status;
        let serverText = false;
        try {
          const j = await res.json();
          if (typeof j.detail === "string" && j.detail.trim()) { msg = j.detail; serverText = true; }
          else if (Array.isArray(j.detail) && j.detail[0] && j.detail[0].msg) msg = j.detail[0].msg;
        } catch { /* not JSON */ }
        // 429 is either the queue (busy) or the daily limit / pause: show the server's own words.
        if (res.status === 429 && !serverText) msg = "The assistant is busy with other questions. Please try again in a minute.";
        handle({ type: "error", message: msg });
        return;
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          const ln = buf.slice(0, i).trim();
          buf = buf.slice(i + 1);
          if (ln) { try { handle(JSON.parse(ln)); } catch { /* skip malformed line */ } }
        }
      }
      if (buf.trim()) { try { handle(JSON.parse(buf)); } catch { /* ignore */ } }
      if (!gotFinal) handle({ type: "error", message: "The connection closed before the answer arrived." });
    } catch (e) {
      handle({ type: "error", message: "Network error: " + (e && e.message ? e.message : e) });
    } finally {
      clearInterval(timer);
      t.elapsed.textContent = ((performance.now() - t0) / 1000).toFixed(1) + " s";
      busy = false;
      sendBtn.disabled = false;
    }
  }

  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, window.innerHeight * 0.4) + "px";
    count.textContent = String(input.value.length);
  }
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); }
  });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q || busy) return;
    if (q.length > MAX) return;
    input.value = "";
    autosize();
    ask(q);
  });
  document.querySelectorAll(".examples button").forEach((b) =>
    b.addEventListener("click", () => { input.value = b.textContent; autosize(); input.focus(); }));
})();
