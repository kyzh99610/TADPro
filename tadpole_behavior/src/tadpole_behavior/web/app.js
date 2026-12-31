"use strict";
/* TADPro's window (webapp.py serves this page; window.pywebview.api is the Python side).
   Views: home, join, analyze, database, review (check unsure times), help. Each view is built once and kept,
   so switching views keeps what is on it (a running analysis, a joined folder, the table's selection). */

let api = null;
const S = { init: null, dbDir: "", view: "", views: {}, help: null, dbStale: true };

// ------------------------------------------------------------------ small helpers
const ICONS = {
  edit: "M4 20h4L19 9l-4-4L4 16zM14 6l4 4",
  home: "M3 11l9-7 9 7v9a1 1 0 0 1-1 1h-5v-6h-6v6H4a1 1 0 0 1-1-1z",
  film: "M4 5h16v14H4z M8 5v14 M16 5v14 M4 9h4 M4 15h4 M16 9h4 M16 15h4",
  play: "M7 4v16l13-8z",
  db: "M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3z M4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6 M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6",
  help: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z M9.5 9a2.5 2.5 0 1 1 3.5 2.3c-.6.3-1 .9-1 1.7v.5 M12 17h.01",
  tools: "M14.7 6.3a4 4 0 0 0-5.4 5.4L3 18l3 3 6.3-6.3a4 4 0 0 0 5.4-5.4l-2.5 2.5-2.4-.6-.6-2.4z",
  check: "M5 12l5 5L20 7", x: "M6 6l12 12M18 6L6 18",
  folder: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
  upload: "M12 16V4 M7 9l5-5 5 5 M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3",
  file: "M14 3H6a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V8z M14 3v5h5",
  external: "M14 4h6v6 M20 4l-9 9 M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5",
  refresh: "M20 11a8 8 0 1 0-2.3 5.7 M20 4v7h-7",
  eye: "M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
  chart: "M4 20V10 M10 20V4 M16 20v-7 M22 20H2",
  sheet: "M4 4h16v16H4z M4 10h16 M10 4v16",
  stop: "M6 6h12v12H6z", left: "M15 6l-6 6 6 6", right: "M9 6l6 6-6 6",
  report: "M6 3h9l4 4v14H6z M9 12h7 M9 16h7 M9 8h3",
  camera: "M4 7h3l2-3h6l2 3h3a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z M12 17a4 4 0 1 0 0-8 4 4 0 0 0 0 8z",
  plus: "M12 5v14 M5 12h14", trash: "M4 7h16 M9 7V4h6v3 M6 7l1 13h10l1-13",
};

function icon(name, cls = "") {
  const s = document.createElement("span");
  s.className = "ic " + cls;
  s.innerHTML = `<svg viewBox="0 0 24 24"><path d="${ICONS[name] || ""}"/></svg>`;
  return s;
}

/** el("div.card", {onclick}, child, "text", ...): a DOM element; text children are set as text, never as HTML. */
// A drag on a resize handle, with a mouse, a touchpad, a pen or a finger (pointer events; mouse-only events miss pen
// and touch). The handle keeps the pointer until it is let go, so the drag goes on when the pointer leaves the
// handle or the window, and it always ends. move(ev) on every move; end() once at the end.
function dragPointer(e, cls, move, end) {
  if (e.button !== 0) return;
  e.preventDefault(); e.stopPropagation();
  const h = e.currentTarget, id = e.pointerId;
  let over = false;
  try { h.setPointerCapture(id); } catch (_) { /* without capture the drag still works over the page */ }
  document.body.classList.add(cls);
  const mv = (ev) => { if (ev.pointerId === id) { ev.preventDefault(); move(ev); } };
  const stop = (ev) => {
    if (over || ev.pointerId !== id) return;
    over = true;
    removeEventListener("pointermove", mv, true); removeEventListener("pointerup", stop, true); removeEventListener("pointercancel", stop, true);
    h.removeEventListener("lostpointercapture", stop);
    document.body.classList.remove(cls);
    if (end) end();
  };
  addEventListener("pointermove", mv, true); addEventListener("pointerup", stop, true); addEventListener("pointercancel", stop, true);
  h.addEventListener("lostpointercapture", stop);
}

function el(spec, props, ...kids) {
  const [tag, ...cls] = spec.split(".");
  const e = document.createElement(tag || "div");
  if (cls.length) e.className = cls.join(" ");
  if (props) for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style") e.style.cssText = v;
    else if (k in e && k !== "list") e[k] = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) e.append(k instanceof Node ? k : String(k));
  return e;
}
const btn = (label, onclick, opts = {}) =>
  el("button.btn" + (opts.cls ? "." + opts.cls : ""), { onclick, title: opts.title, disabled: opts.disabled },
     opts.icon ? icon(opts.icon) : null, label);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const num = (v, d) => (v === null || v === undefined || v === "" || !isFinite(+v)) ? "" : (+v).toFixed(d);
function cell(v) {
  if (v === null || v === undefined) return "";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(+v.toFixed(3));
  return String(v);
}
const prefClass = (p) => "pill p-" + String(p || "").trim().replace(/\s+/g, "-");
const field = (key) => (S.init && S.init.fields[key]) || "";

function toast(text, err = false, action = null) {
  const t = el("div.toast" + (err ? ".err" : ""), null, el("span", null, text),
    action ? el("button.toastbtn", { onclick: () => { t.remove(); action.fn(); } }, action.label) : null);
  document.getElementById("toasts").append(t);
  setTimeout(() => t.remove(), action ? 20000 : err ? 9000 : 6000);
}
function copyText(text) {
  const ta = el("textarea", { style: "position:fixed;left:-9999px;top:0" });
  ta.value = text; document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove();
}

/** A dialog: resolves with the clicked button's value (null on Esc / backdrop). */
function modal({ title, body, buttons = [{ label: "OK", value: true, primary: true }], onOpen, wide = false }) {
  return new Promise((resolve) => {
    const root = document.getElementById("modalroot");
    const close = (v) => { bd.remove(); document.removeEventListener("keydown", key, true); resolve(v); };
    const key = (e) => {
      if (e.key === "Escape") { e.stopPropagation(); close(null); }
      else if (e.key === "Enter" && box.contains(e.target) && e.target.matches("input[type=text], input:not([type])")) {  // Enter in a field = the main button
        const p = box.querySelector(".btns .primary"); if (p) { e.preventDefault(); e.stopPropagation(); p.click(); }
      }
    };
    const box = el("div.modal" + (wide ? ".wide" : ""), { tabIndex: -1 }, el("h2", null, title),
      el("div.body", null, body instanceof Node ? body : String(body || "")),
      el("div.btns", null, buttons.map((b) => el("button.btn" + (b.primary ? ".primary" : ""), {
        onclick: async () => { if (b.check) { const ok = await b.check(); if (!ok) return; } close(b.value); },
      }, b.label))));
    const bd = el("div.backdrop", { onclick: (e) => { if (e.target === bd) close(null); } }, box);
    root.append(bd);
    document.addEventListener("keydown", key, true);
    if (onOpen) onOpen(box);
    // never left on the button behind the box, where Enter would open the box a second time
    (box.querySelector("input, select") || (buttons.length === 1 ? box.querySelector(".btns button") : box)).focus();
  });
}
/** A card that works like a button, with the keyboard too (Tab, then Enter or Space). */
const clickable = (fn) => ({ onclick: fn, tabIndex: 0, role: "button",
  onkeydown: (e) => { if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); fn(e); } } });
const alertBox = (title, message) => modal({ title, body: message });

/** A note box: quick phrases that add a line, the text, and how it is saved.
 *  save(text) -> Promise of {message} | null. auto: saved a moment after typing stops (one trial). */
function noteEditor({ text = "", save, auto = true, rows = 4, placeholder = "e.g. incubator door opened at about 6 min; light came in" }) {
  const ta = el("textarea.note", { rows, placeholder, maxlength: 2000 });
  ta.value = text;
  const state = el("span.muted.small");
  let timer = null, saved = text, busy = Promise.resolve();
  const flush = async () => {
    clearTimeout(timer); timer = null;
    const t = ta.value;
    if (t.trim() === saved.trim()) return true;
    state.textContent = "Saving…";
    busy = busy.then(() => save(t));
    const r = await busy;
    if (r) { saved = t; state.textContent = t.trim() ? "Saved" : "Note removed"; }
    else state.textContent = "Not saved";
    return !!r;
  };
  if (auto) {
    ta.addEventListener("input", () => { state.textContent = "…"; clearTimeout(timer); timer = setTimeout(flush, 900); });
    ta.addEventListener("blur", () => { if (timer) flush(); });
  }
  const add = (phrase) => {
    ta.value = ta.value.trim() ? ta.value.replace(/\s+$/, "") + "\n" + phrase : phrase;
    ta.focus(); ta.dispatchEvent(new Event("input"));
  };
  const chips = el("div.notechips", null, (S.init.note_quick || []).map((q) => el("button.chip", { onclick: () => add(q), title: "Add this line to the note" }, "+ " + q)));
  const box = el("div.noteed", null, chips, ta, el("div.row.tight", null, state));
  box.ta = ta; box.flush = flush; box.state = state;
  return box;
}

/** Edit one trial's note in a dialog (from a tadpole card). */
async function editNote(key, text, run, after) {
  let result = null;
  const ed = noteEditor({ text, auto: false, rows: 6, save: async (t) => { result = await call("db_note", [key], t, S.dbDir, run || ""); return result; } });
  const ok = await modal({ title: "Note on " + key.split("|").pop(), body: el("div", null,
      el("div.muted", { style: "margin-bottom:8px" }, "For anything that was not as usual: a video cut off, light coming in, a disturbance. It shows on the report pages and in the database. It never leaves the trial out of anything."), ed),
    buttons: [{ label: "Cancel", value: false }, { label: "Save", value: true, primary: true, check: () => ed.flush() }],
    onOpen: () => ed.ta.focus() });
  if (ok && result) { toast(result.message); if (after) after(result.notes[key] || ""); }
}
const confirmBox = (title, message, yes = "Yes") =>
  modal({ title, body: message, buttons: [{ label: "Cancel", value: false }, { label: yes, value: true, primary: true }] });

/** Ask Python; an answer with .error is shown and gives null. */
async function call(name, ...args) {
  try {
    const r = await api[name](...args);
    if (r && r.error) { await alertBox(r.error.title, r.error.message); return null; }
    return r;
  } catch (e) {
    await alertBox("Something went wrong", String((e && (e.message || e.name)) || e));
    return null;
  }
}

/** What a long job is doing, for people: a sentence, one bar with the time left, its steps, and a row per video with
 *  its own bar and result. follow(jid, {view}) keeps it up to date; end() leaves the results standing. */
function jobView() {
  const v = { data: new Map(), seconds: 0 };
  const took = (s) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min` : `${Math.round(s)} s`);
  v.line = el("div.jobline"); v.pct = el("div.jobpct"); v.fill = el("div"); v.left = el("span"); v.since = el("span.muted");
  v.steps = el("div.jobsteps"); v.rows = el("div.jobrows");
  v.box = el("div.jobview", { hidden: true }, el("div.jobtop", null, v.line, v.pct), v.bar = el("div.bar.big", { role: "progressbar" }, v.fill),
    el("div.jobleft", null, v.left, v.since), v.steps, v.rows);
  v.clear = () => {
    v.data.clear(); v.rows.textContent = ""; v.steps.textContent = ""; v.line.textContent = "Starting…"; v.pct.textContent = ""; v.left.textContent = ""; v.since.textContent = "";
    v.fill.style.width = "0%"; v.box.hidden = false; v.box.className = "jobview"; v.stepKey = ""; v.seconds = 0;
  };
  const drawRow = (d) => {
    if (!d.el) {
      d.ic = el("span.jic"); d.nm = el("span.jname"); d.tg = el("span.jtag"); d.tx = el("span.jtext"); d.f = el("div"); d.b = el("div.bar", null, d.f); d.pc = el("span.jpct");
      d.el = el("div.jobrow", null, d.ic, d.nm, d.tg, d.tx, d.b, d.pc);
      v.rows.append(d.el);
    }
    const st = d.state || "wait";
    if (d.shown !== st) {
      if (st === "work") v.rows.scrollTop = d.el.offsetTop - v.rows.offsetTop - v.rows.clientHeight / 2;  // (a long list)
      d.shown = st; d.el.className = "jobrow " + st; d.ic.textContent = ""; d.ic.append(st === "work" ? el("span.spin") : st === "done" ? icon("check", "small") : st === "fail" ? icon("x", "small") : el("span.dot"));
    }
    d.nm.textContent = ""; d.nm.title = d.name || d.id;
    d.nm.append(d.page && st === "done" ? el("button.linkbtn", { onclick: () => openPath(d.page), title: "Open its report" }, d.name) : d.name || d.id);
    d.tg.textContent = ""; if (d.test) d.tg.append(el("span.tag." + d.test, null, d.test));
    d.tx.textContent = d.text || ""; d.tx.title = d.text || "";
    if (d.pref) d.tx.append(" ", el("span." + prefClass(d.pref).replace(/ /g, "."), null, d.pref));
    if (d.warn) d.tx.append(" ", el("span.pill.p-check", null, "to check"));
    if (d.warn || d.note) d.tx.append(el("div.jwarn", null, d.warn || d.note));
    const pc = 100 * (d.fraction || 0), run = st === "work" || (st === "wait" && pc > 0);
    d.f.style.width = pc.toFixed(1) + "%"; d.b.style.visibility = run ? "" : "hidden"; d.pc.textContent = run ? Math.floor(pc) + "%" : "";
  };
  v.update = (r) => {
    if (r.status) v.line.textContent = r.status;
    if (r.fraction !== null && r.fraction !== undefined) { const p = 100 * r.fraction; v.fill.style.width = p.toFixed(1) + "%"; v.pct.textContent = Math.floor(p) + "%"; v.bar.setAttribute("aria-valuenow", Math.floor(p)); }
    const i = r.info || {};
    if (i.left) v.left.textContent = i.left;
    v.seconds = r.seconds || v.seconds;
    if (v.seconds >= 60) v.since.textContent = `Running for ${took(v.seconds)}`;
    const key = JSON.stringify([i.steps, i.step]);
    if (i.steps && key !== v.stepKey) {
      v.stepKey = key; v.steps.textContent = "";
      i.steps.forEach((s, k) => v.steps.append(el("span.jstep" + (k < i.step ? ".done" : k === i.step ? ".on" : ""), null, k < i.step ? icon("check", "small") : el("span.n", null, String(k + 1)), s)));
    }
    for (const x of r.items || []) { const d = Object.assign(v.data.get(x.id) || {}, x); v.data.set(x.id, d); drawRow(d); }
  };
  /** The last word: text, and whether all went well. */
  v.end = (text, ok) => {
    v.box.classList.add(ok ? "ok" : "bad"); v.line.textContent = text; v.since.textContent = ""; v.pct.textContent = ""; v.steps.textContent = "";
    v.left.textContent = `${ok ? "Finished" : "Ended"} at ${new Date().toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" })}, after ${took(v.seconds)}`;
    if (ok) v.fill.style.width = "100%";
    for (const d of v.data.values()) if (d.state === "work" || (d.state === "wait" && !ok)) { d.state = "wait"; d.fraction = 0; d.text = d.shown === "work" ? "Stopped here" : "Not reached"; drawRow(d); }
  };
  return v;
}

/** Follow a job until it is done: new log lines, status line, progress and rows (items) as they come. */
async function follow(jid, { console: con, status, bar, nav, title, view, items } = {}) {
  let since = 0, seen = 0, shown = null;
  const t0 = Date.now();
  if (nav) navBadge(nav, "…");
  try {
    for (;;) {
      let r;
      try { r = await api.poll(jid, since, seen); } catch (e) { await sleep(500); continue; }
      if (con && r.lines.length) con.add(r.lines);
      since = r.next; seen = r.seen;
      if (view) view.update(r);
      if (items && r.items.length) items(r.items);
      if (status && r.status) status.textContent = r.status;
      const has = r.fraction !== null && r.fraction !== undefined;
      if (bar && has) bar.style.width = (100 * r.fraction).toFixed(1) + "%";
      const pct = has ? Math.floor(100 * r.fraction) + "%" : "…";
      if ((nav || title) && pct !== shown) { shown = pct; if (nav) navBadge(nav, pct); if (title) api.set_title(`${title} ${pct}`); }
      if (r.done) {
        if (!document.hasFocus() && Date.now() - t0 > 15000) api.attention();  // long work done while away
        return r;
      }
      await sleep(350);
    }
  } finally {
    if (nav) navBadge(nav, "");
    if (title) api.set_title("");
  }
}
/** A small progress label beside a page's name in the sidebar ('' = none). */
function navBadge(view, text) {
  const b = document.querySelector(`.nav[data-view="${view}"]`);
  if (!b) return;
  let s = b.querySelector(".badge");
  if (!s) { s = el("span.badge"); b.append(s); }
  s.textContent = text; s.hidden = !text;
}

function makeConsole() {
  const c = el("div.console");
  c.add = (lines) => {
    const atEnd = c.scrollTop + c.clientHeight >= c.scrollHeight - 30;
    for (const s of lines) {
      const low = s.toLowerCase();
      const cls = /error|traceback|failed/.test(low) ? "err" : s.startsWith("===") ? "head" : /finished|\] ok/.test(low) ? "ok" : "";
      c.append(el("div" + (cls ? "." + cls : ""), null, s));
    }
    while (c.childNodes.length > 6000) c.firstChild.remove();
    if (atEnd) c.scrollTop = c.scrollHeight;
  };
  c.clear = () => { c.textContent = ""; };
  return c;
}

async function pick(kind, title, start = "", types = null, saveName = "") {
  try { return await api.pick(kind, title, start, types, saveName); } catch (e) { return ""; }
}
async function openPath(p) { if (p) await call("open", p); }

/** Text with the search word marked (text nodes and <mark>, never HTML). */
function hl(text, q) {
  text = String(text === null || text === undefined ? "" : text);
  if (!q) return [text];
  const out = [], low = text.toLowerCase();
  let i = 0, j;
  while ((j = low.indexOf(q, i)) >= 0) { out.push(text.slice(i, j), el("mark", null, text.slice(j, j + q.length))); i = j + q.length; }
  out.push(text.slice(i));
  return out;
}
function helpBlocks(blocks, q = "") {
  const box = el("div.help");
  let dl = null;
  for (const b of blocks) {
    if (b.t !== "dt") dl = null;
    if (b.t === "h") box.append(el("h4", null, hl(b.text, q)));
    else if (b.t === "li") box.append(el("div.li", { style: `--d:${b.depth}` }, el("b", null, b.mark.replace(/^-$/, "•")), " ", hl(b.text, q)));
    else if (b.t === "dt") {
      if (!dl) { dl = el("div.dl"); box.append(dl); }
      dl.append(el("div.term", null, hl(b.term, q)), el("div.mean", null, hl(b.text, q)));
    } else box.append(el("p", null, hl(b.text, q)));
  }
  return box;
}
const topicById = (id) => S.help.topics.find((t) => t.id === id);
function topicText(t) {
  if (!t._text) t._text = [t.title, t.summary, ...(t.steps || []), ...(t.tips || []), ...(t.qa || []).flat(),
    ...(t.rows || []).flat(), ...(t.table || []).flat(),
    ...t.more.flatMap((m) => [m.title, ...m.blocks.map((b) => (b.term || "") + " " + b.text)])].join("\n").toLowerCase();
  return t._text;
}
async function goTo(view) {
  document.getElementById("helpdrawer").hidden = true;
  if (view === "expert") {
    if (await call("open_classic")) toast("Opening the expert tools (label, train, track, dish and zones, analyze step by step) in the classic window…");
    return;
  }
  if (view === "reports") { show("database"); DB.tab(true); return; }
  show(view);
}
/** One help topic: In short, the steps, good to know, a button to its page, and (not in the panel) More detail. */
function topicCard(t, { q = "", compact = false } = {}) {
  const c = el("article.topic");
  c.append(el("div.topic-head", null, el("span.topic-ic", null, icon(t.icon || "help")), el("h2", null, hl(t.title, q))),
    el("div.inshort", null, el("div.lab", null, "In short"), el("div", null, hl(t.summary, q))));
  if (t.steps && t.steps.length) c.append(el("h3", null, "How to do it"), el("ol.steps", null, t.steps.map((s) => el("li", null, hl(s, q)))));
  if (t.table) {
    const [h, ...rows] = t.table;
    c.append(el("table.t.ctable", null, el("thead", null, el("tr", null, h.map((x) => el("th", null, x)))),
      el("tbody", null, rows.map((r) => el("tr", null, r.map((x, i) =>
        el("td", null, i === 0 ? el("span." + prefClass(x).replace(/ /g, "."), null, x) : x)))))));
  }
  if (t.rows) c.append(el("div.dl.keys", null, t.rows.flatMap(([k, v]) => [el("div.term", null, el("span.kbd", null, k)), el("div.mean", null, hl(v, q))])));
  if (t.qa) c.append(el("div", null, t.qa.map(([qq, a]) => el("details.qa", { open: !!q && (qq + " " + a).toLowerCase().includes(q) },
    el("summary", null, hl(qq, q)), el("p", null, hl(a, q))))));
  if (t.tips && t.tips.length) c.append(el("h3", null, "Good to know"), el("ul.tips", null, t.tips.map((s) => el("li", null, hl(s, q)))));
  if (t.go && !compact) c.append(el("div.row", { style: "margin-top:16px" }, btn(t.go[1], () => goTo(t.go[0]), { cls: "primary", icon: "right" })));
  if (!compact && t.more.length) {
    c.append(el("h3", { style: "margin-top:24px" }, "More detail"));
    for (const m of t.more) {
      const hit = !!q && m.blocks.some((b) => ((b.term || "") + " " + b.text).toLowerCase().includes(q));
      c.append(el("details.more", { open: !!t.open || hit }, el("summary", null, m.title || "The full text"), helpBlocks(m.blocks, q)));
    }
  }
  return c;
}
/** The help panel beside a page: its topic in short, and a way to all the detail. */
function showHelp(key) {
  const id = S.help.page[key] || key;
  const t = topicById(id);
  if (!t) return;
  const d = document.getElementById("helpdrawer");
  if (!d.hidden && d.dataset.key === id) { d.hidden = true; return; }
  const body = document.getElementById("helpbody");
  body.textContent = "";
  body.append(topicCard(t, { compact: true }),
    el("div.row", { style: "margin-top:16px" }, btn("All the detail in Help", () => { d.hidden = true; HELP.open(id); }, { icon: "help" })));
  d.hidden = false; d.dataset.key = id;
}
function helpKeyNow() {
  if (S.view === "analyze") return "quick";
  if (S.view === "database") return DB.repPane && !DB.repPane.hidden ? "reports" : "database";
  return S.view;
}
function head(title, sub, helpKey, ...extra) {
  return el("div.view-head", null,
    el("div", { style: "flex:1" }, el("h1", null, title), sub ? el("div.sub", null, sub) : null),
    ...extra,
    helpKey ? el("button.ghost", { title: "What to do here (F1)", onclick: () => showHelp(typeof helpKey === "function" ? helpKey() : helpKey) },
      icon("help"), " Help") : null);
}

// ------------------------------------------------------------------ navigation
function show(view) {
  for (const b of document.querySelectorAll(".nav[data-view]")) b.classList.toggle("on", b.dataset.view === view ||
    (view === "review" && b.dataset.view === "analyze"));
  const main = document.getElementById("main");
  const wait = main.querySelector(".starting"); if (wait) wait.remove();
  if (!S.views[view]) { const v = el("section"); S.views[view] = v; main.append(v); BUILD[view](v); }
  for (const [k, v] of Object.entries(S.views)) v.hidden = k !== view;
  S.view = view;
  document.getElementById("helpdrawer").hidden = true;
  if (view === "database" && S.dbStale) DB.load();
  if (view === "home") HOME.refresh();
  main.scrollTop = 0;
}

// ================================================================== home
/** Said on Home and on the Results database page while the database's folder cannot be reached. */
function dbNotice() {
  const n = el("div.warnbox.notice", { hidden: !S.init.db_missing });
  n.append(el("span", { style: "flex:1" }, "The results database cannot be reached: ", el("span.path", null, S.init.db_missing || ""),
    ". Its drive is probably not connected. Until it is back, nothing can be analyzed or looked up."),
    btn("Look again", () => checkDb(true), { icon: "refresh" }), btn("Choose another folder…", () => { show("database"); DB.chooseDir(); }, { icon: "folder" }));
  (S.dbNotices || (S.dbNotices = [])).push(n);
  return n;
}
async function checkDb(asked = false) {
  const gone = await api.db_there(S.dbDir);
  const was = S.init.db_missing;
  S.init.db_missing = gone;
  for (const n of S.dbNotices || []) { n.hidden = !gone; n.querySelector(".path").textContent = gone; }
  if (was && !gone) { toast("The results database is back."); S.dbStale = true; HOME.refresh(); if (DB.box) DB.load(); }
  else if (asked && gone) toast("Still not there. Plug in its drive, wait a few seconds, then look again.", true);
}

const HOME = {
  bk: null, bkJob: null,
  build(v) {
    this.stTrials = el("div.val", null, "–"); this.stTests = el("div.extra"); this.stReports = el("div.extra");
    this.stPc = el("div.val.small", null, "Checking…"); this.stPcExtra = el("div.extra");
    this.recent = el("div"); this.env = el("div"); this.msg = el("div.msg");
    const step = (n, t, d, view) => el("button.step", { onclick: () => show(view) }, el("div.n", null, n), el("div.t", null, t), el("div.d", null, d));
    v.append(
      el("div.hero", null, el("img", { src: S.init.logo, alt: "" }),
        el("div", { style: "flex:1" }, el("h1", null, "TADPro"),
          el("div.sub", null, "Visual preference assay of single Xenopus tadpoles: SLEAP tracking and the lab's readouts, all on this computer.")),
        el("button.ghost", { title: "How TADPro works", onclick: () => showHelp("start") }, icon("help"), " How it works")),
      dbNotice(),
      el("div.grid3", { style: "margin-bottom:18px" },
        el("div.stat", null, el("div.lab", null, "Trials in the results database"), this.stTrials, this.stTests, this.stReports),
        this.backupCard(),
        el("div.stat", null, el("div.lab", null, "This computer"), this.stPc, this.stPcExtra,
          this.envLink = el("button.linkbtn", { onclick: () => { this.envCard.hidden = !this.envCard.hidden; this.envWords(); } }, "Show what was checked"))),
      this.envCard = el("div.card", { hidden: true }, el("div.row", null, el("h2", { style: "flex:1;margin:0" }, "This computer"),
        btn("Check again", () => this.checkEnv(), { icon: "refresh" })), el("div", { style: "margin-top:8px" }, this.env)),
      el("h2", null, "Start here"),
      el("div.grid3", { style: "margin-bottom:18px" },
        step("1", "Join video pieces", "A GoPro cuts each recording into 2-3 pieces: join them into one named video per tadpole.", "join"),
        step("2", "Analyze videos", "Choose the videos, click once: PI, swimming bouts and swimming, per tadpole.", "analyze"),
        step("3", "Results database", "Every trial analyzed so far: add information, compare groups, open reports.", "database")),
      el("div.card", null, el("h2", null, "Recent runs"), this.recent),
      el("div.card", null, el("h2", null, "More"), el("div.row", null,
        btn("Run demo (simulated tadpole)", () => this.demo(), { icon: "play", title: "Simulates a tadpole in a light/dark dish, runs the complete analysis and opens the report (about 20 s)." }),
        btn("Import a tracking model…", () => this.importModel(), { icon: "upload", title: "Install a trained model shared by another computer (a .model.zip file). No training needed." }),
        btn("HOW-TO guide (text)", () => call("open_guide"), { icon: "file" }),
        btn("Project folder", () => openPath(S.init.project), { icon: "folder" })), this.msg));
    this.checkEnv();
  },
  async refresh() {
    this.refreshBackup();  // (apart: a drive that sleeps takes a few seconds to answer)
    const h = await call("home", S.dbDir);
    if (!h) return;
    this.stTrials.textContent = h.trials;
    this.stTests.textContent = Object.entries(h.by_test).map(([k, n]) => `${k} ${n}`).join(" · ") || "No trials yet";
    this.stReports.textContent = "";
    const rp = h.reports;
    if (rp && rp.n) {
      const behind = rp.old.length + rp.unknown.length;
      this.stReports.append(behind
        ? el("button.linkbtn", { style: "color:var(--warn)", title: rp.message, onclick: () => { show("database"); DB.tab(true); } }, rp.remaking ? "Reports: being updated…" : `Reports: ${behind} to ${rp.auto ? "update" : "remake"}`)
        : el("button.linkbtn", { title: rp.message, onclick: () => { show("database"); DB.tab(true); } }, `Reports: all ${rp.n} up to date`));
    }
    this.recent.textContent = "";
    if (!h.recent.length) this.recent.append(el("div.muted", null, "No runs yet: analyze videos to make the first."));
    for (const r of h.recent) this.recent.append(el("div.list-row", null,
      el("button.linkbtn.name", { title: `Show its tadpoles\n${r.path}`, onclick: () => AN.showRun(r.path) }, r.name),
      el("span.muted", null, r.n ? plural(r.n, "tadpole") : ""),
      r.check ? el("span.pill.p-check", { title: r.why }, `${r.check} to check`) : null,
      r.failed ? el("span.pill.p-fail", { title: r.why_failed }, `${r.failed} not analyzed`) : null,
      el("button.ghost", { title: "Results page", onclick: () => openPath(r.page) }, icon("report")),
      el("button.ghost", { title: "Folder", onclick: () => openPath(r.path) }, icon("folder"))));
  },
  envWords() { this.envLink.textContent = this.envCard.hidden ? "Show what was checked" : "Hide what was checked"; },
  async checkEnv() {
    this.env.textContent = "Checking…";
    const rows = await api.env_check();
    this.env.textContent = "";
    rows.sort((a, b) => a.ok - b.ok);  // what is missing first
    for (const r of rows) this.env.append(el("div.list-row", null, icon(r.ok ? "check" : "x", r.ok ? "okmark" : "badmark"),
      el("span", { style: "flex:1" }, r.name, !r.ok && r.detail ? el("div.muted", null, r.detail) : null)));
    const bad = rows.filter((r) => !r.ok);
    this.stPc.textContent = bad.length ? `${bad.length} thing${bad.length > 1 ? "s" : ""} to fix` : "Ready";
    this.stPc.style.color = bad.length ? "var(--bad)" : "var(--ok)";
    this.stPcExtra.textContent = bad.length ? bad.map((r) => r.name).join(", ") : "SLEAP, graphics card, tracking models and ffmpeg found";
    if (bad.length) this.envCard.hidden = false;
    this.envWords();
  },
  async demo() {
    if (this.demoOn) { toast("The demo is already running."); return; }
    this.demoOn = true;
    try { await this.demoRun(); } finally { this.demoOn = false; }
  },
  async demoRun() {
    this.msg.textContent = "Running the demo… (simulating 16 min of a tadpole, then analyzing; about 20 s)";
    const r = await follow(await api.demo(), { status: this.msg, nav: "home" });
    this.msg.textContent = r.error ? `The demo failed: ${r.error.message}` : `Demo report (opened in your browser): ${r.result}`;
    if (r.error) toast("The demo failed: " + r.error.message, true);
  },

  // ---------------------------------------------------------------- the backup
  backupCard() {
    this.bkVal = el("div.val.small", null, "…"); this.bkTo = el("div.extra");
    this.bkBar = el("div.bar", { hidden: true, style: "margin:7px 0 5px;background:#E0DCD0" }, this.bkFill = el("div"));
    this.bkNow = el("button.linkbtn", { onclick: () => this.backup() }, "Back up now");
    this.bkStop = el("button.linkbtn", { hidden: true, title: "Ends between two files; the next backup goes on from there", onclick: () => { if (this.bkJob !== null) api.stop(this.bkJob); } }, "Stop");
    this.bkPlace = el("button.linkbtn", { title: "Another drive or folder for the backup", onclick: () => this.backupPlace() }, "Change place…");
    this.bkAuto = el("input", { type: "checkbox", onchange: async () => { await api.set_setting("auto_backup", this.bkAuto.checked); this.refreshBackup(); } });
    return el("div.stat", { title: field("home_backup") }, el("div.lab", null, "Last backup"), this.bkVal, this.bkBar, this.bkTo,
      el("div.row", { style: "gap:4px 14px;font-size:12.5px" }, this.bkNow, this.bkStop, this.bkPlace,
        el("label.check", { title: "Once a day, and after new results, while TADPro is open and the backup drive is connected. It makes room for analyses." }, this.bkAuto, "Once a day by itself")));
  },
  async refreshBackup() {
    if (this.bkJob !== null) return;
    const b = await api.backup_status();
    if (this.bkJob !== null) return;
    if (b.error) { this.bkVal.textContent = "Not known"; this.bkTo.textContent = b.error.message; return; }
    this.bk = b;
    if (b.job !== null) this.followBackup(b.job, false); else this.drawBackup();
  },
  drawBackup() {
    const b = this.bk;
    this.bkBar.hidden = this.bkStop.hidden = true; this.bkNow.hidden = this.bkPlace.hidden = false;
    this.bkVal.textContent = b.text; this.bkVal.style.color = b.days == null || b.days > 7 ? "var(--warn)" : "";
    this.bkTo.textContent = `${b.to}${!b.connected ? " · drive not connected" : b.when && !b.there ? " · not found on this drive" : ""}`;
    this.bkAuto.checked = b.auto;
  },
  async followBackup(jid, asked) {
    this.bkJob = jid;
    this.bkBar.hidden = this.bkStop.hidden = false; this.bkNow.hidden = this.bkPlace.hidden = true; this.bkFill.style.width = "0%";
    this.bkVal.style.color = ""; this.bkVal.textContent = "Backing up…";
    const r = await follow(jid, { ...(asked ? { nav: "home", title: "Backing up" } : {}), view: { update: (x) => {
      const p = Math.floor(100 * (x.fraction || 0)), waits = /^Waiting/.test(x.status || "");
      this.bkVal.textContent = waits ? "Backup waiting" : `Backing up… ${p}%`; this.bkFill.style.width = p + "%";
      this.bkTo.textContent = (!waits && (x.info || {}).left) || x.status || ""; this.bkTo.title = x.status || "";
    } } });
    this.bkJob = null; this.bkTo.title = "";
    if (asked && r.error) alertBox(r.error.title, r.error.message);
    else if (asked) { this.damaged(r.result) || toast(r.result.text); }
    this.refreshBackup();
  },
  /** A database that does not pass its own check is serious: said in a box, not in passing. */
  damaged(r) {
    if (!r || !(r.damaged || []).length) return false;
    alertBox("The results database looks damaged", r.text + "\n\nDo not analyze more videos into it before this is looked at.");
    return true;
  },
  async backup(anew = false) {
    if (this.bkJob !== null) return;
    let jid = await call("backup", anew);
    if (jid && jid.ask) jid = await confirmBox("A new backup?", jid.ask, "Back up there") ? await call("backup", true) : null;
    if (jid !== null) this.followBackup(jid, true);
  },
  async backupPlace() {
    const p = await pick("folder", "Back up into this folder (best on an external drive)", this.bk && this.bk.connected ? this.bk.to : "");
    if (!p) return;
    let r = await call("backup_to", p, false);
    if (r && r.ask) r = await confirmBox("On the same drive", r.ask, "Use it anyway") ? await call("backup_to", p, true) : null;
    if (!r) return;
    this.bk = r; this.drawBackup();
    if (!r.there && await confirmBox("Back up now?", `Backups go to ${r.to} from now on. The first one copies everything and can take half an hour; you can go on working.`, "Back up now")) this.backup(true);
  },
  async importModel() {
    const f = await pick("file", "Tracking model file", "", ["Tadpole model (*.model.zip)", "Zip files (*.zip)"]);
    if (!f) return;
    let r = await call("import_model", f, false);
    if (r && r.exists) {
      if (!await confirmBox("Model already installed", "A model with this name is already installed. Replace it with the one in this file?", "Replace")) return;
      r = await call("import_model", f, true);
    }
    if (!r) return;
    this.msg.textContent = r.message; toast(r.message);
    S.init.models = r.models; S.init.model = r.model;
    AN.setModels(r.models, r.model);
    this.checkEnv();
  },
};

// ================================================================== join video pieces
const gb = (n) => (n >= 9.5e7 ? (n / 1e9).toFixed(1) + " GB" : (n / 1e6).toFixed(0) + " MB");
/** A Stop button once it was clicked: the work in hand is finished first, so say that the click was taken. */
function stopping(b, on) { b.disabled = on; b.lastChild.textContent = on ? "Stopping…" : "Stop"; }
const plural = (n, what) => `${n} ${what}${n === 1 ? "" : "s"}`;
const JOIN = {
  build(v) {
    this.folder = ""; this.out = ""; this.recs = []; this.data = null; this.jid = null; this.outChosen = false; this.sess = new Map();
    const st = S.init.settings;
    // step 1: which session
    this.folderTxt = el("span.muted", null, "or drop the folder here");
    this.sessBox = el("div.sessions"); this.sessSum = el("div.row", { style: "margin-top:10px" });
    this.status = el("div.sub", { style: "margin-top:10px" });
    this.warn = el("div.warnbox", { hidden: true, style: "margin-top:8px" });
    // step 2: the recordings
    this.nameRow = el("div.optrow", { hidden: true }, el("span.optlab", null, "Session name"),
      el("div.row.tight", null, this.nameInp = el("input", { type: "text", style: "width:380px", onchange: () => this.rename() }),
        el("span.muted", null, "The recordings are on the camera's card: they are joined straight from it, no need to copy them first.")));
    this.list = el("div");
    this.extra = el("div.muted", { style: "margin-top:8px" });
    // step 3: what happens
    this.outTxt = el("span", { style: "font-family:var(--mono);font-size:12.5px;overflow-wrap:anywhere" }, "–");
    this.free = el("input", { type: "checkbox", checked: st.join_free !== false, onchange: () => { api.set_setting("join_free", this.free.checked); this.refreshOut(); this.check(); } });
    this.freeTxt = el("span", null, "Delete the camera pieces once each joined video is checked");
    this.freeRow = el("label.check", { title: field("join_free") }, this.free, this.freeTxt);
    this.then = el("input", { type: "checkbox", checked: !!st.join_analyze, onchange: () => api.set_setting("join_analyze", this.then.checked) });
    this.joinBtn = btn("Join the videos", () => this.join(), { cls: "primary.big", disabled: true, icon: "film" });
    this.stopBtn = btn("Stop", async () => {
      if (this.jid === null || !await confirmBox("Stop joining", "Stop now? Videos already joined are kept; the one being made is deleted. Its pieces are still there.", "Stop")) return;
      if (this.jid !== null) { api.stop(this.jid); stopping(this.stopBtn, true); }  // (not finished while the question was open)
    }, { cls: "danger", icon: "stop" });
    this.hint = el("span.muted");
    this.con = makeConsole();
    this.view = jobView();
    this.after = el("div.row", { style: "margin-top:12px", hidden: true });
    this.details = el("details", { style: "margin-top:10px" }, el("summary.muted", null, "Show the full messages"), this.con);
    this.jobCard = el("div.card", { hidden: true }, this.view.box, el("div.row", { style: "margin-top:12px" }, this.stopBtn), this.after, this.details);
    this.step2 = el("div.card", null, el("h3", null, "Step 2: check each name against its whiteboard"), this.nameRow, this.status, this.warn, this.list, this.extra);
    this.step3 = el("div.card", null, el("h3", null, "Step 3: join"),
      el("div.optrow", null, el("span.optlab", null, "Save the videos in"), el("div.row.tight", null, this.outTxt, btn("Change…", () => this.chooseOut(), { icon: "folder" }))),
      el("div.optrow", null, el("span.optlab", null, "Then"), el("div", { style: "display:flex;flex-direction:column;gap:6px" }, this.freeRow,
        el("label.check", null, this.then, "Analyze the joined videos right away"))),
      el("div.row", { style: "margin-top:14px" }, this.joinBtn, this.hint));
    this.intro = el("div.muted", { style: "padding:0 4px" }, "Open a session: TADPro shows each recording with its whiteboard and proposes its name, with the test the video shows. " +
      "It then joins the pieces, compares every joined video with them, and deletes them to free the space.");
    v.append(head("Join video pieces", "One named video per tadpole from the camera's pieces.", "join"),
      el("div.card", null, el("h3", null, "Step 1: the recording session"),
        el("div.row", null, btn("Choose folder…", () => this.choose(), { cls: "primary", icon: "folder", title: field("join_folder") }), this.folderTxt,
          el("span.spacer"), this.againBtn = btn("Look again", () => { this.loadSessions(); if (this.folder && this.jid === null) this.open(this.folder); }, { icon: "refresh", title: "Look for camera pieces again, e.g. after copying more of them" })),
        this.sessBox, this.sessSum),
      this.jobCard, this.step2, this.step3, this.intro);
    this.layout(); this.loadSessions();
  },
  /** Only what is of use now: steps 2 and 3 belong to an open session, and are in the way while videos are joined. */
  layout() {
    const busy = this.jid !== null;
    this.step2.hidden = busy || !this.folder;
    this.step3.hidden = busy || !(this.data && this.data.recordings.length);
    this.intro.hidden = busy || !!this.folder || !this.jobCard.hidden;
    this.stopBtn.hidden = !busy; this.againBtn.disabled = busy; stopping(this.stopBtn, false);
  },
  // ---------------------------------------------------------------- the sessions there are
  async loadSessions() {
    const token = (this.sessToken = (this.sessToken || 0) + 1);
    this.sess = new Map();
    if (!this.sessBox.childNodes.length) this.sessBox.append(el("div.muted", null, "Looking for folders with camera pieces…"));
    const jid = await api.join_sessions();
    const r = await follow(jid, { items: (rows) => { if (token === this.sessToken) this.drawSessions(rows); } });
    if (token !== this.sessToken) return;
    if (r.error || !this.sess.size) { this.sessBox.textContent = ""; this.sessSum.textContent = ""; this.sessBox.append(el("div.muted", null, r.error ? `The session folders could not be looked through: ${r.error.message} Choose the folder of a session yourself.` : "No camera pieces in your session folders. Choose the folder of a new session.")); }
  },
  drawSessions(rows) {
    if (!this.sess.size && rows.length) this.sessBox.textContent = "";
    for (const r of rows) {
      const old = this.sess.get(r.id) || {}, s = Object.assign(old, r);
      this.sess.set(r.id, s);
      if (!s.el) {
        s.stateEl = el("span.sstate");
        s.el = el("div.sess" + (s.card ? ".card-in" : ""), { onclick: () => this.open(s.id), title: s.id }, icon(s.card ? "camera" : "folder"),
          el("span.name", null, s.name), el("span.muted.fig", null, `${plural(s.n, "recording")}`), el("span.muted.fig", null, gb(s.bytes)), s.stateEl,
          el("button.linkbtn", { onclick: (e) => { e.stopPropagation(); this.open(s.id); } }, "Open"));
        this.sessBox.append(s.el);
      }
      s.stateEl.textContent = ""; s.stateEl.className = "sstate";
      if (!s.ready) { s.stateEl.append(el("span.spin"), " looking…"); continue; }
      if (s.trouble) { s.stateEl.classList.add("bad"); s.stateEl.title = s.trouble; s.stateEl.append("could not be looked at: " + s.trouble); continue; }
      const open = s.n - s.joined - s.away;
      if (s.joined === s.n) { s.stateEl.classList.add("ok"); s.stateEl.append(icon("check", "small"), " all joined"); if (!s.card) s.stateEl.title = "Every recording in this folder has its joined video. The pieces only take space; once they are deleted, the joined videos are the only copy."; }
      else if (s.joined || s.away) s.stateEl.append(`${s.joined} joined` + (s.away ? `, ${s.away} on a drive that is not connected` : "") + (open ? `, ${open} to join` : ""));
      else { s.stateEl.classList.add("todo"); s.stateEl.append("to join" + (s.copied ? ` (copied to ${s.copied})` : "")); }
      if (s.half) s.stateEl.append(el("span.pill.p-check", { title: `A joining that was cut off left ${s.half} behind (${gb(s.half_bytes)}). It is not a usable video: join this recording again and it is replaced.` }, "one is half joined"));
    }
    const all = [...this.sess.values()].filter((s) => !s.card), ready = all.filter((s) => s.ready);
    this.sessSum.textContent = "";
    if (!all.length) return;
    const total = all.reduce((a, s) => a + s.bytes, 0), can = ready.filter((s) => s.joined), room = can.reduce((a, s) => a + s.bytes_joined, 0);
    this.sessSum.append(el("span", null, `${gb(total)} of camera pieces in ${plural(all.length, "folder")}` + (room ? `, ${gb(room)} of them joined already.` : ".")));
    if (room && ready.length === all.length) this.sessSum.append(btn(`Check and delete joined pieces (${gb(room)})…`, () => this.freeAll(can.map((s) => s.id)), { icon: "trash", disabled: this.jid !== null }));
    this.markSession();
  },
  markSession() { for (const s of this.sess.values()) if (s.el) s.el.classList.toggle("on", s.id === this.folder); },
  async freeAll(folders) {
    if (this.busyNow()) return;
    const p = await call("join_free_plan", folders);
    if (!p || !await confirmBox(p.title, p.text, p.yes)) return;
    const jid = await call("join_free", folders);
    if (jid !== null) this.run(jid, false);
  },
  // ---------------------------------------------------------------- one session
  async choose(given = "") {
    const d = given || await pick("folder", "Choose the folder with the video pieces", this.folder || S.init.settings.last_join || "");
    if (d) this.open(d);
  },
  busyNow() {
    if (this.jid === null) return false;
    alertBox("Still working", "Videos are being joined. Wait until that is finished (or Stop it), then try again.");
    return true;
  },
  async open(d) {
    if (this.busyNow()) return;
    const token = (this.openToken = (this.openToken || 0) + 1);
    if (d !== this.folder) this.outChosen = false;
    this.folder = d; this.folderTxt.textContent = d; this.folderTxt.classList.remove("muted"); this.markSession();
    this.recs = []; this.data = null; this.list.textContent = ""; this.extra.textContent = ""; this.warn.hidden = true; this.nameRow.hidden = true; this.joinBtn.disabled = true;
    this.jobCard.hidden = true; this.hint.textContent = ""; this.layout();
    if (this.lookJid !== undefined && this.lookJid !== null) api.stop(this.lookJid);
    this.status.textContent = "Looking for the pieces of each recording…";
    const s = await call("join_open", d);
    if (token !== this.openToken) return;  // another folder was chosen meanwhile
    if (!s) { this.folder = ""; this.folderTxt.textContent = "or drop the folder here"; this.folderTxt.classList.add("muted"); this.markSession(); this.layout(); return; }
    if (!s.card) { S.init.settings.last_join = d; api.set_setting("last_join", d); }
    this.folder = s.folder; this.markSession();
    this.data = s; this.extra.textContent = s.extra; this.layout();
    if (!s.recordings.length) {
      this.status.textContent = "No recording in this folder is split into pieces, so there is nothing to join. (A GoPro splits a recording into pieces named GX01xxxx, GX02xxxx, …)";
      return;
    }
    this.nameRow.hidden = !s.card; this.nameInp.value = s.session; this.freeRow.hidden = s.card;
    this.recs = s.recordings.map((r, i) => this.row(r, i, s.recordings.length));
    this.setSession(s); this.refreshOut();
    this.status.textContent = `${plural(s.recordings.length, "recording")}, in the order they were filmed. Looking at each whiteboard and dish…`;
    this.check();
    const jid = await call("join_look", this.folder);
    if (jid === null || token !== this.openToken) return;
    this.lookJid = jid;
    const r = await follow(jid, { items: (rows) => { if (token === this.openToken) this.found(rows); } });
    if (token !== this.openToken) return;
    this.lookJid = null;
    this.status.textContent = `${plural(s.recordings.length, "recording")}, in the order they were filmed. ` +
      (r.error ? "The videos could not be looked at, so the names are a guess from the folder name." : "The test in each name is what its video shows, the tadpole numbers come from the folder name.") + " Compare each name with its whiteboard.";
    if (!r.error) { this.data.warning = r.result.warning; this.setSession(r.result); }
    for (const x of this.recs) x.looking = false;
    this.recs.forEach((x) => this.draw(x)); this.check();
  },
  row(r, i, n) {
    const x = { ...r, guess: r.name, use: !r.doubt, looking: true, turn: 0 };
    x.pic = el("div.board", { title: "Click to see it larger", onclick: () => this.enlarge(x) }, el("span.spin"));
    x.inp = el("input", { type: "text", value: r.name, spellcheck: false, oninput: () => { this.draw(x); this.check(); } });
    x.tag = el("span"); x.note = el("div.muted", null, r.note); x.state = el("div.recstate");
    x.box = el("input", { type: "checkbox", checked: x.use, onchange: () => { x.use = x.box.checked; x.el.classList.toggle("off", !x.use); this.check(); } });
    x.boxTxt = el("span", null, "Join it");
    x.el = el("div.rec" + (x.use ? "" : ".off"), null, el("div.boardwrap", null, x.pic, el("button.ghost.turn", { title: "Turn the picture", onclick: () => { x.turn = (x.turn + 90) % 360; this.drawPic(x); } }, icon("refresh", "small"))),
      el("div", null, el("div.row", null, el("b", null, `${i + 1} of ${n}`), x.tag, el("span.spacer"), el("label.check", null, x.box, x.boxTxt)),
        el("div.row.tight", { style: "margin:7px 0" }, x.inp, el("span.muted", null, ".mp4")), x.note, x.state));
    this.list.append(x.el);
    this.draw(x);
    return x;
  },
  found(rows) {
    for (const r of rows) {
      const x = this.recs[+r.id]; if (!x) continue;
      const own = x.inp.value.trim() !== x.guess;  // a name typed here is never changed
      if (r.name !== undefined) { if (!own) x.inp.value = r.name; x.guess = r.name; }
      if (r.test !== undefined) x.test = r.test;
      if (r.joined && !x.joined && x.doubt) { x.use = x.box.checked = true; x.el.classList.remove("off"); }  // complete after all
      if (r.joined !== undefined) { x.joined = r.joined; x.joined_name = r.joined_name; x.away = r.away; }
      if (r.picture !== undefined) { x.picture = r.picture; this.drawPic(x); }
      this.draw(x);
    }
    this.check();
  },
  drawPic(x) {
    x.pic.textContent = "";
    if (!x.picture) { x.pic.append(el("span.muted", null, "no picture")); return; }
    x.pic.append(el("img", { src: x.picture, alt: "Whiteboard", style: x.turn ? `transform:rotate(${x.turn}deg)${x.turn % 180 ? " scale(.56)" : ""}` : "" }));
  },
  /** The whiteboard large, with the other moments it is held up to choose from. */
  async enlarge(x) {
    if (!x.picture) return;
    const big = el("img.bigboard", { alt: "Whiteboard" }), strip = el("div.moments", null, el("span.spin"));
    const show = (src) => {
      x.picture = big.src = src; this.drawPic(x);
      big.style.transform = `rotate(${x.turn}deg)${x.turn % 180 ? " scale(.52)" : ""}`;
      for (const s of strip.querySelectorAll("img")) s.classList.toggle("on", s.src === src);
    };
    show(x.picture);
    call("join_moments", this.folder, x.id).then((pics) => {
      strip.textContent = "";
      if (!pics || pics.length < 2) return;
      strip.append(...pics.map((p) => el("img", { src: p, alt: "Another moment", title: "Show this moment", onclick: () => show(p) })));
      show(x.picture);
    });
    await modal({ title: x.inp.value, wide: true, body: el("div", null, big, strip), buttons: [{ label: "Turn", check: () => { x.turn = (x.turn + 90) % 360; show(x.picture); } }, { label: "Close", value: true, primary: true }] });
  },
  /** One recording's row: its test, and what there is to know about it. */
  draw(x) {
    x.tag.textContent = "";
    if (x.test && x.test !== "?") x.tag.append(el("span.tag." + x.test, { title: "The test the video shows" }, x.test));
    else if (x.test !== "?" && x.looking) x.tag.append(el("span.muted", null, el("span.spin"), " looking at the dish…"));
    x.state.textContent = ""; x.state.className = "recstate";
    const said = (x.inp.value.match(/(^|[^A-Za-z])(LvD|GvL)(?![A-Za-z])/i) || [])[2];
    x.inp.disabled = !!x.joined;
    if (x.joined && x.inp.value !== x.joined_name) x.inp.value = x.guess = x.joined_name;
    x.boxTxt.textContent = x.joined ? "Delete its pieces" : "Join it";
    if (x.problem) { x.state.classList.add("bad"); x.state.append(x.problem); x.box.checked = x.use = false; x.box.disabled = true; x.el.classList.add("off"); }
    else if (x.joined) { x.state.classList.add("ok"); x.state.append(icon("check", "small"), " Joined already: ", el("button.linkbtn", { onclick: () => openPath(x.joined.replace(/[\\/][^\\/]*$/, "")), title: "Open its folder" }, x.joined)); }
    else if (x.doubt) { x.state.classList.add("warn"); x.state.append(x.doubt); }
    else if (x.away) { x.state.classList.add("warn"); x.state.append(`This recording was ${x.away}. Connect that drive to be able to delete these pieces.`); }
    else if (x.test === "?") { x.state.classList.add("warn"); x.state.append("The test was not recognized from the dish: check it, and write LvD or GvL in the name."); }
    else if (x.test && said && said.toLowerCase() !== x.test.toLowerCase()) {
      x.state.classList.add("warn");
      x.state.append(`The video shows ${x.test}, but the name says ${said}. `, el("button.linkbtn", { onclick: () => { x.inp.value = x.inp.value.replace(said, x.test); this.draw(x); this.check(); } }, `Write ${x.test}`));
    }
  },
  setSession(s) {
    this.data = { ...this.data, ...s };
    this.warn.textContent = s.warning; this.warn.hidden = !s.warning;
    s.recordings.forEach((r, i) => { const x = this.recs[i]; if (x) { x.note.textContent = r.note; if (!x.joined && x.inp.value.trim() === x.guess) x.inp.value = r.name; x.guess = x.joined ? x.guess : r.name; this.draw(x); } });
  },
  async rename() {
    const s = await call("join_rename", this.folder, this.nameInp.value);
    if (!s) { this.nameInp.value = this.data.session; return; }
    this.setSession(s); this.refreshOut(); this.check();
  },
  refreshOut() {
    if (this.data && !this.outChosen) this.out = this.free.checked || this.data.card ? this.data.out_free : this.data.out_keep;
    this.outTxt.textContent = this.out || "–";
  },
  chosen() { return this.recs.filter((x) => x.use && !x.problem); },
  async check() {
    const free = this.free.checked && !(this.data && this.data.card), rows = this.chosen();
    const fresh = rows.filter((x) => !x.joined), old = rows.filter((x) => x.joined), sum = (a) => a.reduce((t, x) => t + x.bytes, 0);
    this.freeTxt.textContent = "Delete the camera pieces once each joined video is checked" + (rows.length ? ` (frees ${gb(sum(rows))})` : "");
    let label = "Join the videos", ok = false;
    if (fresh.length) { label = `Join ${plural(fresh.length, "video")}` + (free && old.length ? ` and delete the pieces of all ${rows.length}` : ""); ok = true; }
    else if (old.length) { label = `Check and delete the pieces of ${plural(old.length, "recording")}`; ok = free; }
    const token = (this.checkToken = (this.checkToken || 0) + 1);
    const problem = fresh.length ? await api.join_check(fresh.map((x) => x.inp.value)) : null;
    if (token !== this.checkToken) return;
    this.joinBtn.lastChild.textContent = label;
    this.joinBtn.disabled = !ok || !!problem || this.jid !== null;
    this.hint.textContent = problem || (!fresh.length && old.length && !free && !(this.data && this.data.card) ? "All of them are joined already. Check 'Delete the camera pieces' to free their space." : "");
    this.hint.classList.toggle("bad", !!problem);
  },
  async chooseOut() {
    const d = await pick("folder", "Where should the joined videos go?", this.out);
    if (d) { this.out = d; this.outTxt.textContent = d; this.outChosen = true; }
  },
  async join() {
    if (this.busyNow()) return;
    const rows = this.chosen().map((x) => ({ id: x.id, name: x.inp.value.trim() }));
    const free = this.free.checked && !this.data.card;
    const p = await call("join_plan", this.folder, rows, this.out, free);
    if (!p || !await confirmBox(p.title, p.text, p.yes)) return;
    const jid = await call("join_run", this.folder, rows, this.out, free, S.dbDir);
    if (jid !== null) this.run(jid, this.then.checked);
  },
  async run(jid, analyze) {
    this.jid = jid; this.after.hidden = true; this.after.textContent = ""; this.details.open = false;
    this.con.clear(); this.view.clear(); this.jobCard.hidden = false; this.layout(); this.view.box.scrollIntoView({ block: "nearest", behavior: "smooth" });
    const r = await follow(jid, { console: this.con, view: this.view, nav: "join", title: "Joining" });
    this.jid = null;
    const res = r.result, bad = !!r.error || (res && res.failed.length > 0);
    this.view.end(r.error ? r.error.message : res.note, !bad);
    if (bad && !(r.error && r.error.title === "Stopped")) this.details.open = true;
    if (S.view !== "join") toast(r.error ? "Joining did not finish." : bad ? "Not every video could be joined." : res.made.length ? "The videos are joined." : "The camera pieces are checked.", bad, { label: "Show", fn: () => show("join") });
    this.recs = []; this.folder = ""; this.data = null; this.folderTxt.textContent = "or drop the folder here"; this.folderTxt.classList.add("muted");
    this.layout(); this.loadSessions();
    if (r.error || !res.made.length) return;
    this.after.hidden = false;
    const n = res.new.length, old = res.made.length - n, go = analyze && !bad && n > 0;
    if (go) this.after.append(btn("Show the analysis", () => show("analyze"), { icon: "play" }));
    else if (n) this.after.append(btn(`Analyze ${old ? `the ${plural(n, "new video")}` : n === 1 ? "this video" : `these ${n} videos`}`, () => AN.startWith(res.out, res.new), { cls: "primary", icon: "play" }));
    this.after.append(btn("Open their folder", () => openPath(res.out), { icon: "folder" }));
    if (old) this.after.append(el("span.muted", null, `${n ? plural(old, "video") : "All of them"} analyzed before: in the results database already.`));
    if (go) AN.startWith(res.out, res.new, true);
  },
};

// ================================================================== analyze videos
const AN = {
  jid: null, starting: false, next: [],  // (used before the page is first shown: the Join page starts an analysis)
  build(v) {
    this.src = ""; this.out = ""; this.runs = [];
    this.chosen = el("div.chosen", null, "");
    this.drop = el("div.drop", null, icon("upload", "big"), el("div", { style: "font-weight:600;font-size:15px;margin-top:4px" }, "Drop a video or a folder of videos here"),
      el("div.row", { style: "justify-content:center;margin-top:8px" },
        btn("Choose a video…", () => this.chooseSrc("file"), { icon: "file" }), btn("Choose a folder…", () => this.chooseSrc("folder"), { icon: "folder" })),
      this.chosen);
    for (const ev of ["dragenter", "dragover"]) this.drop.addEventListener(ev, (e) => { e.preventDefault(); this.drop.classList.add("over"); });
    for (const ev of ["dragleave", "drop"]) this.drop.addEventListener(ev, () => this.drop.classList.remove("over"));
    this.diam = el("input.num", { type: "text", value: S.init.settings.dish_mm || "138", title: field("quick_diam"),
      oninput: () => this.diamNote(), onchange: () => { const v = this.diam.value.trim(); if (+v > 0) api.set_setting("dish_mm", v); } });
    this.diamTxt = el("span.muted");
    this.outTxt = el("span", { style: "font-family:var(--mono);font-size:12.5px" });
    this.model = el("select", { title: field("quick_model") });
    this.setModels(S.init.models, S.init.model);
    this.moreRow = el("div.optrow", { hidden: true }, el("span.optlab", null, "Tracking model"),
      el("div.row.tight", null, this.model, el("span.muted", null, "Leave it on the recommended one unless you are testing a model.")));
    this.where = el("div.muted", { style: "margin-top:10px" });
    this.startBtn = btn("Analyze videos", () => this.start(false), { cls: "primary.big", icon: "play" });
    this.stopBtn = btn("Stop", () => this.stop(), { icon: "stop", cls: "danger" });
    this.againBtn = btn("Continue", () => this.start(true), { cls: "primary", icon: "play" });
    this.otherBtn = btn("Analyze other videos", () => { this.choose(); this.setup.scrollIntoView({ block: "nearest", behavior: "smooth" }); }, { icon: "film" });
    this.stopRow = el("div.row", { style: "margin-top:12px", hidden: true }, this.stopBtn, this.againBtn, this.otherBtn, this.what = el("span.muted"));
    this.status = el("div.status", null, "Choose your videos, then click 'Analyze videos'.");
    this.view = jobView(); this.only = null;
    this.con = makeConsole();
    this.details = el("details", { style: "margin-top:10px" }, el("summary.muted", null, "Show the full messages"), this.con);
    this.runSel = el("select", { style: "flex:1;min-width:260px", onchange: () => this.loadCards(), title: field("quick_runs") });
    this.cards = el("div.cards");
    this.cardNote = el("div.muted", { style: "margin-top:8px" });
    v.append(head("Analyze videos", "Videos in, results out: the test is recognized from each dish, the tadpole tracked, the lab protocol measured.", "quick"),
      this.setup = el("div.card", null, this.drop,
        el("div.optrow", null, el("span.optlab", null, "Dish inside diameter"),
          el("div.row.tight", null, this.diam, this.diamTxt, el("span.spacer"),
            el("label.check", null, el("input", { type: "checkbox", onchange: (e) => { this.moreRow.hidden = !e.target.checked; } }), "More options"))),
        el("div.optrow", null, el("span.optlab", null, "Results go to"),
          el("div.row.tight", null, this.outTxt, btn("Change…", () => this.chooseOut(), { icon: "folder" }),
            this.defLink = el("button.linkbtn", { onclick: () => this.setOut(""), title: "The project's results folder" }, "Use the default"))),
        this.moreRow, this.where),
      this.startRow = el("div.row", { style: "margin-bottom:12px" }, this.startBtn),
      el("div.card", null, this.status, this.view.box, this.stopRow, this.details),
      this.resCard = el("div.card", null, el("div.row", null, el("h2", { style: "margin:0" }, "Results"), this.runSel),
        this.runBtns = el("div.row", { style: "margin-top:10px" },
          btn("Results page", () => this.openRun("overview.html"), { icon: "report" }),
          btn("Excel", () => this.openRun("results.xlsx"), { icon: "sheet" }),
          btn("Folder", () => this.openRun(""), { icon: "folder" }),
          this.reviewBtn = btn("Check unsure times", () => this.review(), { icon: "eye", title: field("review") }),
          btn("Plain report", () => this.plainReport(), { icon: "chart", title: field("plain_report") })),
        this.cardNote, this.cards));
    this.diamNote();
    this.setOut(S.init.settings.results_dir || "", false);
  },
  /** Every distance and speed is measured with this number: said clearly when it is not the lab's dish. */
  diamNote() {
    const v = +this.diam.value.trim(), usual = v === 138;
    this.diamTxt.textContent = ""; this.diamTxt.className = usual ? "muted" : "warntext";
    this.diamTxt.append(...(usual ? ["mm  (the lab's standard dish)"] : [v > 0 ? "mm: not the lab's standard dish (138 mm). Every distance and speed is measured with it. " : "Type the diameter in mm. ",
      el("button.linkbtn", { onclick: () => { this.diam.value = "138"; api.set_setting("dish_mm", "138"); this.diamNote(); } }, "Use 138")]));
  },
  /** A run's tadpoles under Results (from the Home page). */
  async showRun(path) {
    show("analyze");
    if (!this.runs.some((r) => r.path === path)) await this.refreshRuns(path);
    if (this.runs.some((r) => r.path === path)) { this.runSel.value = path; await this.loadCards(); }
    this.resCard.scrollIntoView({ block: "start", behavior: "smooth" });
  },
  setModels(models, chosen) {
    if (!this.model) return;
    this.model.textContent = "";
    for (const m of models) this.model.append(el("option", { value: m }, m));
    if (!models.length) this.model.append(el("option", { value: "" }, "none installed yet (Home page: Import a tracking model)"));
    if (chosen) this.model.value = chosen;
  },
  async setOut(p, remember = true) {
    this.out = p;
    if (remember) api.set_setting("results_dir", p);
    this.outTxt.textContent = p || S.init.results;
    this.defLink.hidden = !p || p.replace(/[\\/]+$/, "").toLowerCase() === String(S.init.results).replace(/[\\/]+$/, "").toLowerCase();
    this.updateWhere(); this.refreshRuns();
  },
  async updateWhere() { this.where.textContent = await api.where(this.src, this.out); },
  setSrc(p) { if (this.jid === null) this.choose(); this.only = null; this.src = p; this.chosen.textContent = p; this.updateWhere(); S.init.settings.last_videos = p; api.set_setting("last_videos", p); },
  async chooseSrc(kind) {
    const p = await pick(kind, kind === "file" ? "Choose a video" : "Choose the folder of videos", this.src || S.init.settings.last_videos || "", kind === "file" ? ["Videos (*.mp4;*.avi;*.mov;*.mkv;*.m4v)", "All files (*.*)"] : null);
    if (p) this.setSrc(p);
  },
  async chooseOut() {
    const p = await pick("folder", "Put the results in", this.out || this.src);
    if (p) this.setOut(p);
  },
  async refreshRuns(select = null) {
    this.runs = await api.runs(this.out);
    const cur = select || this.runSel.value;
    this.runSel.textContent = "";
    if (!this.runs.length) this.runSel.append(el("option", { value: "" }, "(no results here yet)"));
    for (const r of this.runs) this.runSel.append(el("option", { value: r.path }, r.label));
    if (cur && this.runs.some((r) => r.path === cur)) this.runSel.value = cur;
    this.loadCards();
  },
  run() { return this.runSel.value || ""; },
  openRun(name) { const r = this.run(); if (r) openPath(name ? r + "\\" + name : r); },
  cardNoteEl(c, run) {
    const box = el("div.tadnote");
    const draw = (txt) => {
      box.textContent = "";
      if (txt) box.append(el("div.txt", { title: txt }, txt));
      if (c.key) box.append(el("button.linkbtn", { onclick: (e) => { e.stopPropagation(); editNote(c.key, c.note, run, (n) => { c.note = n; draw(n); }); },
        title: "A note on this trial: shown on its report pages and in the database" }, txt ? "Edit note" : "+ Note"));
    };
    draw(c.note);
    return box;
  },
  async loadCards() {
    const r = this.run(), token = (this.cardsToken = (this.cardsToken || 0) + 1);
    this.cards.textContent = ""; this.cardNote.textContent = r ? "" : "No results yet: analyze videos first.";
    for (const b of this.runBtns.children) b.disabled = !r;
    if (!r) return;
    const res = await call("run_cards", r, S.dbDir);
    if (!res || token !== this.cardsToken) return;  // another run was chosen meanwhile
    this.reviewBtn.disabled = !res.has_review;
    this.reviewBtn.title = res.has_review ? field("review") : "Nothing to check in this run: the computer was sure about every trial.";
    this.cardNote.textContent = res.cards.length ? "Click a tadpole for its report page." : "No trials in this folder yet.";
    for (const c of res.cards) {
      this.cards.append(el("div.tad" + (c.ok ? "" : ".failed"), { ...clickable(() => openPath(c.report)), title: c.trial },
        c.heatmap ? el("img", { src: c.heatmap, alt: "" }) : el("img", { alt: "" }),
        el("div.body", null, el("div.nm", null, c.trial),
          c.ok ? el("div.row.tight", null, el("span.tag." + (c.test || "x"), null, c.test || "?"), el("span.pi", null, `PI ${num(c.pi, 3)}`),
            el("span.pi", null, `· ${cell(c.visits)} bout${c.visits === 1 ? "" : "s"}`)) : el("div.pi", null, c.status),
          c.pref || (c.ok && c.check) ? el("div.row.tight", { style: "margin-top:4px" }, c.pref ? el("span." + prefClass(c.pref).replace(/ /g, "."), null, c.pref) : null,
            c.ok && c.check ? el("span.pill.p-check", { title: c.check.split("; ").join("\n") }, "to check") : null) : null,
          this.cardNoteEl(c, r))));
    }
  },
  /** While it runs, the page shows how far it is instead of what to choose, and then the results (again: it did not
      get to the end, and can go on), until other videos are wanted. */
  busy(on, what = "", again = false) {
    this.setup.hidden = this.startRow.hidden = true; this.stopRow.hidden = false;
    this.startBtn.disabled = this.againBtn.disabled = on;
    stopping(this.stopBtn, false); this.stopBtn.hidden = !on; this.otherBtn.hidden = on; this.againBtn.hidden = !again; this.what.textContent = what;
  },
  choose() { this.setup.hidden = this.startRow.hidden = false; this.stopRow.hidden = true; },
  busyNow() {
    if (this.jid === null && !this.starting) return false;
    alertBox("Still working", "An analysis is running. Wait until it is finished (or Stop it), then try again.");
    return true;
  },
  /** The videos that were joined just now (go: without asking first, "Analyze the joined videos right away"). */
  startWith(folder, videos, go = false) {
    if (go && (this.jid !== null || this.starting)) {  // it goes on by itself after the one that is running
      this.next.push([folder, videos]);
      toast(`${plural(videos.length, "joined video")} will be analyzed after the analysis that is running.`);
      return;
    }
    show("analyze");
    if (this.busyNow()) return;
    this.setSrc(folder); this.only = videos;
    this.chosen.textContent = `${plural(videos.length, "joined video")} in ${folder}`;
    this.start(go);
  },
  async start(go = false) {
    if (this.busyNow()) return;
    this.starting = true; this.startBtn.disabled = this.againBtn.disabled = true;  // (checking the videos can take a few seconds)
    let jid = null;
    try {
      const plan = await call("plan", this.src, this.out, this.diam.value, this.model.value, this.only);
      if (!plan) return;
      if (plan.question && go !== true && !await confirmBox("Start the analysis?", plan.question, "Start")) return;
      this.con.clear(); this.con.add(plan.note.split("\n"));
      jid = await api.analyze(plan.plan, S.dbDir);
    } finally { this.starting = false; if (jid === null) this.startBtn.disabled = this.againBtn.disabled = false; }
    this.follow(jid);
  },
  async reanalyse(run, only = null) {
    if (this.busyNow()) return;
    this.starting = true;
    let jid;
    try { show("analyze"); jid = await api.reanalyse(run, this.diam.value, S.dbDir, only); } finally { this.starting = false; }
    this.follow(jid, run);
  },
  async follow(jid, run = null) {
    this.jid = jid; this.stopped = false; this.again = !!run; this.busy(true, run ? run.split(/[\\/]/).pop() : this.chosen.textContent); this.view.clear(); this.status.hidden = true; this.details.open = false;
    this.view.box.scrollIntoView({ block: "nearest", behavior: "smooth" });
    const r = await follow(jid, { console: this.con, view: this.view, nav: "analyze", title: "Analyzing" });
    this.busy(false, "", (!!r.error || !!(r.result && r.result.stopped)) && !run); this.jid = null; S.dbStale = true;
    const next = this.next; this.next = [];
    if (next.length && (r.error || r.result.stopped)) toast(`Not analyzed: ${next.map(([, v]) => plural(v.length, "joined video")).join(" and ")} that waited for this analysis. Choose their folder on the Analyze videos page to analyze them.`, true);
    if (S.view !== "analyze" && !(r.error && this.stopped))
      toast(r.error ? "The analysis did not finish." : "The analysis is finished.", !!r.error, { label: "Show", fn: () => show("analyze") });
    if (r.error && this.stopped) { this.view.end(r.error.title === "Stopped" ? r.error.message : "Stopped. Videos that were finished are kept.", false); return; }
    if (r.error) {
      this.view.end("Not finished: " + r.error.message, false);
      this.details.open = true;
      alertBox(r.error.title === "Something went wrong" ? "The analysis did not finish" : r.error.title, r.error.message + "\n\nThe full messages on the page say more (red lines).");
      return;
    }
    this.view.end(r.result.note, r.result.ok);
    await this.refreshRuns(r.result.runs[0] || run);
    if (next.length && !r.result.stopped) { this.next = next.slice(1); this.startWith(next[0][0], next[0][1], true); }
  },
  async stop() {
    if (this.jid === null) return;
    if (!await confirmBox("Stop", this.again ? "Stop now? The tadpoles not measured again yet keep their earlier results."
      : "Stop now? Videos that are finished are kept, and 'Continue' goes on where it stopped.", "Stop")) return;
    if (this.jid === null) return;  // finished while the question was open
    this.stopped = true; api.stop(this.jid); stopping(this.stopBtn, true);
    toast("Stopping: the video being measured is finished first (up to a minute).");
  },
  review() { const r = this.run(); if (r) RV.open(r); },
  async plainReport() {
    const r = this.run(); if (!r) return;
    const o = await call("plain_report_options", r);
    if (!o) return;
    const list = el("select", { multiple: true });
    for (const t of o.trials) list.append(el("option", { value: t.trial, selected: o.trials.length <= o.max },
      t.trial + (t.tadpole !== null && t.tadpole !== undefined ? `  (tadpole ${cell(t.tadpole)})` : "")));
    const lab = el("select", { title: field("plain_label") });
    for (const c of o.columns) lab.append(el("option", { value: c }, c || "(the trial name)"));
    lab.value = o.label;
    const err = el("div.msg.err");
    const body = el("div", null, el("p", { style: "margin-top:0" }, `Choose up to ${o.max} trials (Ctrl+click for several). You get heat maps, swim paths, time in the ROI minute by minute, swimming measures, and how the preference showed in swimming, all with axes in cm, mm per second and minutes.`),
      list, el("div.row", { style: "margin-top:10px" }, el("span", null, "Name the tadpoles by column"), lab), err);
    const chosen = () => [...list.selectedOptions].map((x) => x.value);
    const ok = await modal({ title: "Plain-language report for a few tadpoles", body, buttons: [{ label: "Cancel", value: false },
      { label: "Make report", value: true, primary: true, check: () => {
        const n = chosen().length;
        err.textContent = !n ? "Select at least one trial." : n > o.max ? `Choose at most ${o.max} trials (for whole groups use the results database's reports).` : "";
        return n >= 1 && n <= o.max; } }] });
    if (!ok) return;
    toast("Making the plain-language report…");
    const res = await follow(await api.plain_report(r, chosen(), lab.value));
    if (res.error) alertBox("Could not make the report", res.error.message); else toast("The plain report is ready (opened in your browser).");
  },
};

// ================================================================== results database
/** A small menu at the mouse (right-click on a column heading): [label, action] items; closes on any click or Esc. */
function popMenu(x, y, items) {
  document.querySelectorAll(".menu").forEach((m) => m.remove());
  const m = el("div.menu", null, items.map(([label, fn]) => el("button", { onclick: () => { close(); fn(); } }, label)));
  const close = () => { m.remove(); removeEventListener("mousedown", away, true); removeEventListener("keydown", esc, true); };
  const away = (e) => { if (!m.contains(e.target)) close(); };
  const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } };
  document.body.append(m);
  const r = m.getBoundingClientRect();
  m.style.left = Math.min(x, innerWidth - r.width - 8) + "px"; m.style.top = Math.min(y, innerHeight - r.height - 8) + "px";
  addEventListener("mousedown", away, true); addEventListener("keydown", esc, true);
}

const DB = {
  data: null, sel: new Set(), sort: { col: null, desc: false }, test: "All", q: "", last: null, shown: [], repTest: "LvD",
  allCols: [], colById: new Map(), autoW: {}, colEls: {},
  // ready-made sets of columns: [name, the report-measure groups shown (null = the usual columns)]
  PRESETS: {
    basic: ["The usual columns", null],
    pref: ["Preference in detail", ["PI and swimming bouts", "How the preference showed"]],
    swim: ["Swimming", ["Swimming"]],
    size: ["Body size", ["Body size"], ["f:dpf"]],
    main: ["All report measures", ["PI and swimming bouts", "How the preference showed", "Swimming", "Body size"]],
  },
  build(v) {
    this.loadLay();
    this.search = el("input", { type: "search", placeholder: "Find a trial, tadpole, group…", title: field("db_search"), style: "width:240px",
      oninput: () => { clearTimeout(this.t); this.t = setTimeout(() => { this.q = this.search.value.trim().toLowerCase(); this.fill(); }, 150); } });
    this.chips = el("span.chips", { title: field("db_test") }, ["All", "LvD", "GvL", "Other"].map((t) =>
      el("button.chip" + (t === "All" ? ".on" : ""), { onclick: (e) => { this.test = t; for (const c of this.chips.children) c.classList.toggle("on", c === e.target); this.fill(); } }, t)));
    this.count = el("span.muted");
    this.checkBtn = el("button.linkbtn", { onclick: () => { this.onlyCheck = !this.onlyCheck; this.fill(); } });
    this.dirTxt = el("span", { style: "font-family:var(--mono);font-size:12.5px" });
    this.tbl = el("table.t.grid"); this.box = el("div.tablebox", null, this.tbl);
    this.detail = el("div.card.detail", null, el("div.muted", null, "Click a trial to see it here. Double-click opens its report."));
    this.split = el("div.splitter", { title: "Drag: a wider or narrower panel. Double-click: its usual width.",
      onpointerdown: (e) => this.dragSplit(e), ondblclick: () => { this.lay.panel = 330; this.applyPanel(); this.saveLay(); } });
    this.wrap = el("div.dbwrap", null, this.box, this.split, this.detail);
    this.hsplit = el("div.hsplit", { title: "Drag: a taller or shorter table. Double-click: its usual height.",
      onpointerdown: (e) => this.dragHeight(e), ondblclick: () => { this.lay.height = 0; this.applyPanel(); this.saveLay(); } });
    this.msg = el("div.msg");
    this.presetSel = el("select", { onchange: () => this.preset(this.presetSel.value) },
      Object.entries(this.PRESETS).map(([id, [name]]) => el("option", { value: id }, name)), el("option", { value: "own", disabled: true }, "Your own choice"));
    this.sumChk = el("input", { type: "checkbox", checked: this.lay.summary, onchange: () => { this.lay.summary = this.sumChk.checked; this.saveLay(); this.fill(); } });
    this.cmpBtn = btn("Compare selected", () => this.compare(), { icon: "chart", disabled: true,
      title: "The selected trials side by side (2 to 8): every measure in a row, the highest and lowest of each marked" });
    this.panelBtn = btn("Hide panel", () => { this.lay.panelOpen = !this.lay.panelOpen; this.applyPanel(); this.saveLay(); },
      { icon: "right", title: "The panel on the right (the clicked trial): hide it for a wider table, or show it again" });
    const bar = el("div.row.tbar", null,
      btn("Columns…", () => this.chooseColumns(), { icon: "sheet", title: "Choose which measures and trial information are columns (every number of the results can be one)" }),
      el("label.check", { title: "Ready-made sets of columns" }, "Column set", this.presetSel),
      btn("Fit widths", () => this.fitAll(), { title: "Every column as wide as its contents. Drag a column's right edge for a wider or narrower column; double-click the edge to fit that one." }),
      el("label.check", { title: "A row at the bottom: mean ± SEM and lowest – highest of each measure, for the trials shown, or for the selected ones when several are selected (hover a cell for n, SD and median)" }, this.sumChk, "Summary row"),
      el("span.spacer"), this.cmpBtn, this.panelBtn);
    this.trialsPane = el("div", null, bar, this.wrap, this.hsplit,
      el("div.muted", { style: "margin:6px 0 10px" }, "Click a heading to sort; drag a heading to move its column, its right edge to resize it; right-click a heading for more. Drag the line under the table for a taller table. Ctrl+click or Shift+click selects several trials; Ctrl+A selects all shown, Ctrl+C copies them (the columns shown) for Excel or Prism."),
      el("div.card", null, el("h3", null, "Information about the trials (social group, drug, your own groups…)"),
        el("div.row", null,
          btn("Add information to the selected trials…", () => this.setFactor(), { icon: "plus", title: field("db_set") }),
          btn("Edit all of it in Excel", () => this.editExcel(), { icon: "sheet", title: field("db_excel") }),
          btn("Read it back from Excel", () => this.readExcel(), { title: field("db_import") }),
          btn("Read social groups from the scoring workbook…", () => this.readWorkbook(), { title: field("db_workbook") })),
        el("div.row", { style: "margin-top:8px" },
          btn("Add a results folder…", () => this.addFolder(), { icon: "folder", title: field("db_add") }),
          btn("Copy the selected trials", () => this.copy(), { icon: "sheet", title: "Copy the selected trials (Ctrl+C) with the columns shown, ready to paste into Excel or Prism. Ctrl+A selects every trial shown." }),
          btn("Take the selected trials out", () => this.remove(), { icon: "trash", cls: "danger", title: field("db_remove") }),
          el("span.spacer"), btn("Whole database to Excel", () => this.export(), { icon: "sheet", title: field("db_export") }))));
    this.repPane = this.buildReports(); this.repPane.hidden = true;
    const tabs = this.tabsEl = el("div.tabs", null,
      el("button.tab.on", { onclick: () => this.tab(false) }, "The trials"),
      this.repTab = el("button.tab", { onclick: () => this.tab(true) }, "Reports"));
    v.append(head("Results database", null, () => (this.repPane.hidden ? "database" : "reports"), this.search, this.chips, this.count, this.checkBtn, btn("Refresh", () => this.load(), { icon: "refresh" })),
      el("div.row", { style: "margin:-6px 0 12px" }, el("span.muted", null, "Database:"), this.dirTxt,
        el("button.linkbtn", { onclick: () => this.chooseDir(), title: field("db_dir") }, "Change…")),
      dbNotice(), tabs, this.trialsPane, this.repPane, this.msg);
    this.dirTxt.textContent = S.dbDir;
    this.applyPanel();
  },
  tab(reports) {
    [...this.tabsEl.children].forEach((t, i) => t.classList.toggle("on", i === (reports ? 1 : 0)));
    this.trialsPane.hidden = reports; this.repPane.hidden = !reports;
    if (reports) this.updateSelNote();
  },
  async chooseDir() {
    const d = await pick("folder", "The results database folder", S.dbDir);
    if (!d) return;
    S.dbDir = d; this.dirTxt.textContent = d; await api.set_setting("db_dir", d); checkDb(); this.load();
  },
  say(text, err = false) { this.msg.textContent = text; toast(text, err); },

  // ---------------------------------------------------------------- the table's layout (kept in the settings)
  loadLay() {
    const s = (S.init.settings || {}).db_table || {};
    this.lay = { order: Array.isArray(s.order) ? s.order : null, widths: s.widths || {}, panel: +s.panel || 330,
      panelOpen: s.panelOpen !== false, summary: s.summary !== false, preset: s.preset || "basic", known: s.known || [],
      height: +s.height || 0 };
  },
  saveLay() {
    clearTimeout(this.layT);
    this.layT = setTimeout(() => {
      const v = { ...this.lay, known: this.allCols.map((c) => c.id) };
      S.init.settings.db_table = v; api.set_setting("db_table", v);
    }, 400);
  },
  get cols() { return (this.lay.order || []).map((id) => this.colById.get(id)).filter(Boolean); },
  makeCols(d) {
    const piBar = (i) => (r) => r.v[i] === null || r.v[i] === undefined ? "" : el("span.pibar", null,
      el("span.track", null, el("span.fill." + r.test, { style: `width:${Math.max(0, Math.min(1, r.v[i])) * 100}%` }), el("span.chance")), num(r.v[i], 3));
    const cols = [
      { id: "trial", head: "Trial", label: "Trial name", group: "The trial", cls: "c-trial", v: (r) => r.trial, show: (r) => el("span.trialcell", { title: r.trial }, r.trial) },
      { id: "test", head: "Test", label: "Test (light vs dark, green vs light)", group: "The trial", v: (r) => r.test, show: (r) => el("span.tag." + r.test, null, r.test) },
      { id: "pref", head: "Preference", label: "Preference class (from the PI)", group: "PI and swimming bouts", v: (r) => r.pref,
        show: (r) => r.pref ? el("span." + prefClass(r.pref).replace(/ /g, "."), null, r.pref) : "" },
      { id: "check", head: "Check?", label: "Something to look at?", group: "The trial", usual: true,
        help: "Empty = nothing unusual. To check = something to look at: hover for the reason. Left out = the camera missed more than 20 s, so group comparisons do not use the trial.",
        v: (r) => r.left ? "Left out" : r.check ? "To check" : "",
        show: (r) => r.check || r.left ? el("span.pill." + (r.left ? "p-fail" : "p-check"), { title: r.check.split("; ").join("\n") }, r.left ? "Left out" : "To check") : "" },
      { id: "note", head: "Note", label: "Your note", group: "The trial", v: (r) => r.note || "", show: (r) => r.note ? el("span.notecell", { title: r.note }, r.note) : "" },
      { id: "analysed", head: "Analyzed on", label: "When it was analyzed", group: "The trial", v: (r) => r.analysed },
    ];
    (d.measures || []).forEach((m, i) => cols.push({ id: m.id, head: m.head, label: m.label + (m.unit && !m.label.includes(`(${m.unit})`) ? ` (${m.unit})` : ""),
      group: m.group, main: m.main, help: m.help, num: true, dec: m.dec, cls: m.col === "roi_frac_time" ? null : "num",
      v: (r) => r.v[i], show: m.col === "roi_frac_time" ? piBar(i) : (r) => num(r.v[i], m.dec) }));
    for (const f of d.all_factors || d.factors) cols.push({ id: "f:" + f.name, head: f.head, label: f.head, group: "Trial information",
      usual: f.shown !== false, num: f.name === "dpf", dec: 1, v: (r) => r.f[f.name] });
    this.allCols = cols; this.colById = new Map(cols.map((c) => [c.id, c]));
  },
  usualOrder(measures = null, extra = []) {
    const f = this.allCols.filter((c) => c.usual).map((c) => c.id);
    const ms = measures ? this.allCols.filter((c) => c.main && measures.includes(c.group) && c.id !== "m:roi_frac_time").map((c) => c.id)
      : ["m:roi_n_visits", "m:roi_mean_visit_s"];
    return [...new Set(["trial", "test", "m:roi_frac_time", "pref", "check", ...ms, ...(extra || []), "note", ...f, ...(measures ? [] : ["analysed"])])]
      .filter((id) => this.colById.has(id));
  },
  preset(id) {
    const p = this.PRESETS[id]; if (!p) return;
    this.lay.order = this.usualOrder(p[1], p[2]); this.lay.preset = id; this.saveLay(); this.fill();
  },
  fitOrder() {  // the saved columns that still exist; trial information new since last time joins at the end
    if (!this.lay.order) { this.lay.order = this.usualOrder(); return; }
    const known = new Set(this.lay.known || []);
    let o = this.lay.order.filter((id) => this.colById.has(id) && id !== "trial");
    for (const c of this.allCols) if (c.usual && !known.has(c.id) && !o.includes(c.id)) {
      if (c.id === "check" && o.includes("pref")) o.splice(o.indexOf("pref") + 1, 0, c.id); else o.push(c.id);
    }
    this.lay.order = ["trial", ...o];
  },
  applyPanel() {
    const open = this.lay.panelOpen;
    this.wrap.style.gridTemplateColumns = open ? `minmax(0, 1fr) 14px ${this.lay.panel}px` : "minmax(0, 1fr)";
    this.split.hidden = this.detail.hidden = !open;
    this.panelBtn.lastChild.textContent = open ? "Hide panel" : "Show panel";
    this.panelBtn.firstChild.replaceWith(icon(open ? "right" : "left"));
    const h = this.lay.height;  // 0 = the usual height (fits the window)
    this.box.style.height = h ? h + "px" : ""; this.box.style.maxHeight = h ? "none" : "";
    this.detail.style.maxHeight = h ? h + "px" : "";
  },
  dragHeight(e) {  // the table and the panel beside it
    const y0 = e.clientY, h0 = this.box.getBoundingClientRect().height;
    dragPointer(e, "rowresize", (ev) => { this.lay.height = Math.max(200, Math.min(4000, Math.round(h0 + ev.clientY - y0))); this.applyPanel(); },
      () => this.saveLay());
  },
  dragSplit(e) {
    const x0 = e.clientX, w0 = this.lay.panel;
    dragPointer(e, "colresize", (ev) => { this.lay.panel = Math.max(240, Math.min(Math.round(innerWidth * 0.6), w0 - (ev.clientX - x0))); this.applyPanel(); },
      () => this.saveLay());
  },

  // ---------------------------------------------------------------- column widths
  textW(t, bold = false) {
    const ctx = this.ctx || (this.ctx = document.createElement("canvas").getContext("2d"));
    ctx.font = `${bold ? 600 : 400} 13px ${getComputedStyle(document.body).fontFamily}`;
    return ctx.measureText(String(t)).width;
  },
  fitWidth(c) {
    let w = this.textW(c.head, true) + 34;  // padding and the sort arrow
    for (const r of this.data.rows) w = Math.max(w, this.textW(c.show && c.num ? num(c.v(r), c.dec) : cell(c.v(r))) + 24);
    if (c.id === "m:roi_frac_time") w = Math.max(w, 132);
    if (c.id === "test") w = Math.max(w, 64);
    if (c.id === "check") w = Math.max(w, 92);
    if (c.id === "pref") {  // the labels measured as they are drawn (their font, padding and rounded ends), so none is cut off
      const probe = el("span", { style: "position:absolute;left:-9999px;top:0;visibility:hidden" });
      document.body.append(probe);
      for (const p of new Set(this.data.rows.map((r) => r.pref).filter(Boolean))) {
        probe.className = prefClass(p); probe.textContent = p;
        w = Math.max(w, Math.ceil(probe.getBoundingClientRect().width) + 20 + 8);  // + the cell's padding and a little room
      }
      probe.remove();
    }
    if (c.id === "note") w = Math.min(w, 220);
    if (c.id === "trial") w = Math.max(this.lay.summary ? 170 : 0, Math.min(w, 230));  // "mean ± SEM · low – high" fits
    return Math.round(Math.max(52, Math.min(c.num ? 190 : 320, w)));
  },
  width(c) {
    if (this.lay.widths[c.id]) return this.lay.widths[c.id];
    if (!(c.id in this.autoW)) this.autoW[c.id] = this.fitWidth(c);
    return this.autoW[c.id];
  },
  totalW() { return this.cols.reduce((s, c) => s + this.width(c), 0); },
  fitOne(c) { delete this.lay.widths[c.id]; delete this.autoW[c.id]; this.saveLay(); this.fill(); },
  fitAll() { this.lay.widths = {}; this.autoW = {}; this.saveLay(); this.fill(); },
  startResize(e, c) {
    if (e.button !== 0) return;
    const x0 = e.clientX, w0 = this.width(c), col = this.colEls[c.id];
    const th = e.currentTarget.closest("th"), drag = th && th.draggable;
    if (th) th.draggable = false;  // a resize never turns into moving the column
    this.resizing = true;
    dragPointer(e, "colresize", (ev) => {
      this.lay.widths[c.id] = Math.max(40, Math.min(900, Math.round(w0 + ev.clientX - x0)));
      col.style.width = this.lay.widths[c.id] + "px"; this.tbl.style.width = this.totalW() + "px";
    }, () => {
      if (th) th.draggable = drag;
      this.saveLay();
      setTimeout(() => { this.resizing = false; }, 0);  // the click that ends a resize does not sort
    });
  },

  // ---------------------------------------------------------------- moving, hiding and choosing columns
  dropSide(e, th, c) { const r = th.getBoundingClientRect(); return c.id === "trial" || e.clientX > r.left + r.width / 2; },
  headCell(c) {
    const arrow = this.sort.col === c.id ? (this.sort.desc ? " ▼" : " ▲") : "";
    const th = el("th" + (c.cls ? "." + c.cls : ""), {
      title: (c.help || c.label || c.head) + "\n\nClick: sort. Drag: move the column. Right edge: wider or narrower (double-click: fit). Right-click: more.",
      draggable: c.id !== "trial",
      onclick: () => { if (this.resizing) return; this.sort = { col: c.id, desc: this.sort.col === c.id ? !this.sort.desc : false }; this.fill(); },
      oncontextmenu: (e) => this.headMenu(e, c),
      ondragstart: (e) => { if (this.resizing) { e.preventDefault(); return; } this.dragId = c.id; e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", c.id); },
      ondragend: () => { this.dragId = null; this.tbl.querySelectorAll("th.dropl, th.dropr").forEach((x) => x.classList.remove("dropl", "dropr")); },
      ondragover: (e) => {
        if (!this.dragId || this.dragId === c.id) return;
        e.preventDefault(); const right = this.dropSide(e, th, c);
        th.classList.toggle("dropr", right); th.classList.toggle("dropl", !right);
      },
      ondragleave: () => th.classList.remove("dropl", "dropr"),
      ondrop: (e) => {
        e.preventDefault(); e.stopPropagation(); th.classList.remove("dropl", "dropr");
        const id = this.dragId; this.dragId = null;
        if (!id || id === c.id) return;
        const o = this.lay.order.filter((x) => x !== id);
        o.splice(o.indexOf(c.id) + (this.dropSide(e, th, c) ? 1 : 0), 0, id);
        this.lay.order = o; this.lay.preset = "own"; this.saveLay(); this.fill();
      } },
      el("span.thc", null, c.head + arrow),
      el("span.grip", { onpointerdown: (e) => this.startResize(e, c), onclick: (e) => e.stopPropagation(),
        ondblclick: (e) => { e.stopPropagation(); this.fitOne(c); } }));
    return th;
  },
  headMenu(e, c) {
    e.preventDefault();
    popMenu(e.clientX, e.clientY, [
      ["Sort low to high", () => { this.sort = { col: c.id, desc: false }; this.fill(); }],
      ["Sort high to low", () => { this.sort = { col: c.id, desc: true }; this.fill(); }],
      ["Fit this column's width", () => this.fitOne(c)],
      ["Fit every column's width", () => this.fitAll()],
      ...(c.id === "trial" ? [] : [["Hide this column", () => this.toggleCol(c.id, false)]]),
      ["Choose columns…", () => this.chooseColumns()],
    ]);
  },
  toggleCol(id, on) {
    const o = this.lay.order.filter((x) => x !== id);
    if (on) o.push(id);
    if (!on && this.sort.col === id) this.sort = { col: null, desc: false };
    this.lay.order = o; this.lay.preset = "own"; this.saveLay(); this.fill();
  },
  chooseColumns() {
    const q = el("input", { type: "search", placeholder: "Find a measure (e.g. speed, wall, eye)…", style: "width:100%;margin-bottom:10px" });
    const list = el("div.colpick");
    const draw = () => {
      list.textContent = "";
      const s = q.value.trim().toLowerCase(), on = new Set(this.lay.order), groups = new Map();
      for (const c of this.allCols) {
        if (c.id === "trial" || (s && !`${c.head} ${c.label || ""} ${c.help || ""}`.toLowerCase().includes(s))) continue;
        if (!groups.has(c.group)) groups.set(c.group, []);
        groups.get(c.group).push(c);
      }
      for (const [g, cs] of groups) {
        const boxes = el("div.colgrid", null, cs.map((c) => el("label.colopt", { title: c.help || c.label || c.head },
          el("input", { type: "checkbox", checked: on.has(c.id), onchange: (e) => this.toggleCol(c.id, e.target.checked) }),
          el("span", null, c.label || c.head))));
        const head = `${g}  ·  ${cs.filter((c) => on.has(c.id)).length} of ${cs.length} shown`;
        list.append(g.startsWith("More") && !s ? el("details.colgrp", null, el("summary", null, head), boxes)
          : el("div.colgrp", null, el("h4", null, head), boxes));
      }
      if (!groups.size) list.append(el("div.muted", null, "No measure matches."));
    };
    q.addEventListener("input", draw); draw();
    modal({ title: "Columns of the table", wide: true,
      body: el("div", { style: "white-space:normal" }, el("div.muted", { style: "margin-bottom:10px" },
        "Check a measure to make it a column: it joins at the right end (drag its heading to move it). Hover for what it means. The 'More' groups hold every other number of the results. Light/dark swimming measures are in the light only."), q, list),
      buttons: [{ label: "The usual columns", value: "basic" }, { label: "Done", value: true, primary: true }] })
      .then((v) => { if (v === "basic") this.preset("basic"); });
  },

  // ---------------------------------------------------------------- loading and drawing
  async load() {
    const keep = new Set(this.sel);
    if (!this.data) { this.tbl.textContent = ""; this.tbl.append(el("tbody", null, el("tr", null, el("td.muted", { style: "width:300px" }, "Loading the trials…")))); }
    const d = await call("db", S.dbDir);
    S.dbStale = false;
    if (!d) return;
    this.data = d; this.autoW = {};
    this.msg.textContent = d.exists ? "" : d.message;
    this.sel = new Set([...keep].filter((k) => d.rows.some((r) => r.key === k)));
    this.makeCols(d); this.fitOrder();
    this.fillReportChoices();
    this.fill();
    this.checkReports();
  },
  rowsShown() {
    if (!this.data) return [];
    let rows = this.data.rows;
    if (this.test !== "All") rows = rows.filter((r) => r.test === this.test);
    if (this.q) rows = rows.filter((r) => (r.trial + " " + Object.values(r.f).map(cell).join(" ")).toLowerCase().includes(this.q));
    const toCheck = rows.filter((r) => r.check || r.left);
    this.checkBtn.hidden = !toCheck.length && !this.onlyCheck;
    this.checkBtn.textContent = this.onlyCheck ? "Show all" : `${toCheck.length} to check`;
    this.checkBtn.title = this.onlyCheck ? "Show the trials with nothing unusual, too" : "Show only the trials with something to look at (the reason is in the Check? column and in the panel)";
    if (this.onlyCheck) rows = toCheck;
    const { col, desc } = this.sort;
    const c = this.colById.get(col);
    if (c) {  // numbers by value, then text; empty cells last; ties in the order the tests were made
      const key = (v) => { const s = cell(v).trim(); const n = Number(s); return s === "" ? null : (s !== "" && isFinite(n)) ? [0, n, ""] : [1, 0, s.toLowerCase()]; };
      const cmp = (a, b) => a[0] - b[0] || (a[1] - b[1]) || (a[2] < b[2] ? -1 : a[2] > b[2] ? 1 : 0);
      rows = rows.map((r) => ({ r, k: key(c.v(r)) })).sort((x, y) => {
        if (x.k === null || y.k === null) return (x.k === null) - (y.k === null) || x.r.made - y.r.made;
        return (desc ? -cmp(x.k, y.k) : cmp(x.k, y.k)) || x.r.made - y.r.made;
      }).map((x) => x.r);
    }
    return rows;
  },
  fill() {
    if (!this.data) return;
    const rows = this.shown = this.rowsShown(), cols = this.cols;
    this.count.textContent = `${rows.length} of ${this.data.rows.length} trials`;
    this.presetSel.value = this.PRESETS[this.lay.preset] ? this.lay.preset : "own";
    const colgroup = el("colgroup", null, cols.map((c) => el("col", { style: `width:${this.width(c)}px` })));
    this.colEls = {}; cols.forEach((c, i) => { this.colEls[c.id] = colgroup.children[i]; });
    const thead = el("thead", null, el("tr", null, cols.map((c) => this.headCell(c))));
    const tbody = el("tbody");
    for (const r of rows) {
      tbody.append(el("tr" + (this.sel.has(r.key) ? ".sel" : ""), { "data-key": r.key,
        onclick: (e) => this.click(e, r.key), ondblclick: () => call("db_open_trial", r.key, S.dbDir) },
        cols.map((c) => el("td" + (c.cls ? "." + c.cls : ""), null, c.show ? c.show(r) : cell(c.v(r))))));
    }
    if (!rows.length) tbody.append(el("tr.none", null, el("td", { colSpan: Math.max(1, cols.length) }, this.data.rows.length
      ? "No trial matches. Clear the search, or choose All." : "No trials yet: analyze videos, or click 'Add a results folder…' below.")));
    this.tbl.textContent = ""; this.tbl.append(colgroup, thead, tbody);
    if (this.lay.summary) this.tbl.append(this.footer());
    this.tbl.style.width = this.totalW() + "px";
    this.cmpBtn.disabled = this.sel.size < 2;
  },

  // ---------------------------------------------------------------- the summary row (as in HWiNFO: mean, lowest, highest)
  footer() {
    const sel = this.sel.size > 1 ? this.shown.filter((r) => this.sel.has(r.key)) : null, rows = sel || this.shown;
    const tds = this.cols.map((c) => {
      if (c.id === "trial") return el("td.c-trial", { title: "Each measure's mean ± SEM, and its lowest – highest value. Hover a cell for n, SD and median." },
        el("div", null, sel ? `Selected: ${rows.length}` : `Shown: ${rows.length}`), el("div.sumsub", null, "mean ± SEM · low – high"));
      if (!c.num) return el("td" + (c.cls ? "." + c.cls : ""));
      const xs = rows.map((r) => c.v(r)).filter((v) => v !== null && v !== undefined && v !== "" && isFinite(+v)).map(Number);
      if (!xs.length) return el("td" + (c.cls ? "." + c.cls : ""));
      const n = xs.length, mean = xs.reduce((a, b) => a + b, 0) / n;
      const sd = n > 1 ? Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : NaN, sem = sd / Math.sqrt(n);
      const srt = [...xs].sort((a, b) => a - b), med = n % 2 ? srt[(n - 1) / 2] : (srt[n / 2 - 1] + srt[n / 2]) / 2;
      const d = c.dec ?? 2, f = (x) => (isFinite(x) ? num(x, d) : "–");
      return el("td.sum" + (c.cls ? "." + c.cls : ""), { title: `${c.label || c.head}\nn ${n}\nmean ${f(mean)} ± SEM ${f(sem)}\nSD ${f(sd)}\nmedian ${f(med)}\nlowest ${f(srt[0])}, highest ${f(srt[n - 1])}` },
        el("div", null, `${f(mean)} ± ${f(sem)}`), el("div.sumsub", null, `${f(srt[0])} – ${f(srt[n - 1])}`));
    });
    return el("tfoot", null, el("tr", null, tds));
  },
  updateFooter() {
    this.cmpBtn.disabled = this.sel.size < 2;
    if (!this.lay.summary || !this.data) return;
    const old = this.tbl.querySelector("tfoot"), f = this.footer();
    if (old) old.replaceWith(f); else this.tbl.append(f);
  },

  // ---------------------------------------------------------------- selecting
  click(e, key) {
    const keys = this.shown.map((r) => r.key);
    if (e.shiftKey && this.last && keys.includes(this.last)) {
      const [a, b] = [keys.indexOf(this.last), keys.indexOf(key)].sort((x, y) => x - y);
      if (!e.ctrlKey) this.sel.clear();
      keys.slice(a, b + 1).forEach((k) => this.sel.add(k));
    } else if (e.ctrlKey) { this.sel.has(key) ? this.sel.delete(key) : this.sel.add(key); this.last = key; }
    else { this.sel = new Set([key]); this.last = key; }
    for (const tr of this.tbl.querySelectorAll("tbody tr")) tr.classList.toggle("sel", this.sel.has(tr.dataset.key));
    this.updateSelNote(); this.updateFooter();
    this.showDetail();
  },
  step(d) {  // the previous / next trial shown (arrow keys), kept in view
    const keys = this.shown.map((r) => r.key);
    if (!keys.length) return;
    const cur = this.last && keys.includes(this.last) ? keys.indexOf(this.last) : (d > 0 ? -1 : keys.length);
    const key = keys[Math.max(0, Math.min(keys.length - 1, cur + d))];
    this.click({}, key);
    const tr = [...this.tbl.querySelectorAll("tbody tr")].find((x) => x.dataset.key === key);
    if (tr) tr.scrollIntoView({ block: "nearest" });
  },
  async showDetail() {
    const d = this.detail; d.textContent = "";
    if (this.sel.size !== 1) {
      d.append(el("h3", null, this.sel.size ? `${this.sel.size} trials selected` : "No trial selected"),
        el("div.muted", null, this.sel.size ? "Their mean ± SEM is in the summary row. Add information to them, take them out, or make a report of only them (Reports, 'Use only the trials I selected')." : "Click a trial to see it here."));
      if (this.sel.size > 1) {
        const keys = [...this.sel];
        d.append(el("div.row.tight", { style: "margin-top:10px" }, btn("Compare side by side", () => this.compare(), { icon: "chart", disabled: keys.length > 8,
          title: keys.length > 8 ? "Select 8 trials or fewer to compare them side by side" : "Every measure of these trials in a row, the highest and lowest marked" })));
        const ed = noteEditor({ auto: false, rows: 3, placeholder: "e.g. incubator door opened during these trials", save: (t) => call("db_note", keys, t, S.dbDir, "", true) });
        d.append(el("h4", { style: "margin:16px 0 6px" }, `A note for these ${keys.length} trials`), ed,
          el("div.row.tight", { style: "margin-top:6px" }, btn(`Add to their notes`, async () => {
            if (!ed.ta.value.trim()) return;
            const r = await call("db_note", keys, ed.ta.value, S.dbDir, "", true);
            if (r) { this.say(r.message); ed.ta.value = ""; this.load(); }
          }, { icon: "edit", title: "Added under each trial's own note; nothing is replaced" })));
      }
      return;
    }
    const key = [...this.sel][0];
    d.append(el("div.muted", null, "Loading…"));
    const t = await call("db_trial", key, S.dbDir);
    if (!this.sel.has(key) || this.sel.size !== 1) return;
    d.textContent = "";
    if (!t) { d.append(el("div.muted", null, "This trial could not be loaded. Click it again, or click Refresh.")); return; }
    const kv = el("div.kv");
    for (const [k, v] of Object.entries(t.info).slice(0, 14)) kv.append(el("div", null, this.headOf(k)), el("div", null, cell(v)));
    const ms = (t.measures || []).length ? el("div.mstats", null, t.measures.map((m) => el("div.mstat", { title: m.help },
      el("div.v", null, m.label === "Preference" ? el("span." + prefClass(m.value).replace(/ /g, "."), null, m.value) : m.value),
      el("div.k", null, m.label)))) : null;
    const ed = noteEditor({ text: t.note, save: async (txt) => {
      const r = await call("db_note", [key], txt, S.dbDir);
      if (r) { const row = this.data.rows.find((x) => x.key === key); if (row) { row.note = r.notes[key] || ""; this.fill(); } }
      return r;
    } });
    const parts = [el("h3", { style: "word-break:break-all" }, t.trial),
      el("div.row.tight", null, btn("Open report", () => openPath(t.report), { icon: "report" }), btn("Folder", () => openPath(t.folder), { icon: "folder" })),
      t.check || t.left ? el("div.warnbox.checks", null, el("b", null, t.left ? "Left out of group comparisons" : "To check"),
        el("ul", null, t.check.split("; ").map((x) => el("li", null, x.replace(/\. Left out of group comparisons$/, ""))))) : null,
      ms,
      el("h4", { style: "margin:14px 0 6px" }, "Your note", el("span.muted.small", { style: "font-weight:400;margin-left:8px" }, "saved as you type; shown on its report pages")), ed,
      t.heatmap ? el("img", { src: t.heatmap, alt: "Heatmap", style: "margin-top:10px" }) : null,
      t.path ? el("img", { src: t.path, alt: "Swim path", style: "margin-top:8px" }) : null, kv];
    d.append(...parts.filter(Boolean));  // (append writes "null" for a part this trial does not have)
  },
  selectAll() {
    this.sel = new Set(this.shown.map((r) => r.key));
    for (const tr of this.tbl.querySelectorAll("tbody tr")) tr.classList.add("sel");
    this.updateSelNote(); this.updateFooter(); this.showDetail();
  },
  copy() {
    const rows = this.shown.filter((r) => this.sel.has(r.key));
    if (!rows.length) { toast("Select trials first: click, Ctrl+click, Shift+click, or Ctrl+A for every trial shown.", true); return; }
    const raw = (v) => (v === null || v === undefined ? "" : String(v).replace(/[\t\r\n]+/g, " "));
    const cols = this.cols;
    copyText([cols.map((c) => c.label && c.num ? c.label : c.head).join("\t"), ...rows.map((r) => cols.map((c) => raw(c.v(r))).join("\t"))].join("\r\n"));
    toast(`Copied ${rows.length} trial${rows.length > 1 ? "s" : ""} (${cols.length} columns): paste ${rows.length > 1 ? "them" : "it"} into Excel or Prism.`);
  },

  // ---------------------------------------------------------------- side by side
  async compare() {
    const keys = this.shown.filter((r) => this.sel.has(r.key)).map((r) => r.key);
    if (keys.length < 2) { toast("Select 2 to 8 trials first (Ctrl+click or Shift+click).", true); return; }
    if (keys.length > 8) { toast(`Select 8 trials or fewer to compare them side by side (${keys.length} are selected).`, true); return; }
    const rows = keys.map((k) => this.data.rows.find((r) => r.key === k));
    const body = el("div", { style: "white-space:normal" }, el("div.muted", null, "Loading the trials…"));
    modal({ title: `${rows.length} trials side by side`, wide: true, body, buttons: [{ label: "Close", value: true, primary: true }] });
    const infos = await Promise.all(keys.map((k) => api.db_trial(k, S.dbDir).catch(() => null)));
    const sections = [["PI and swimming bouts", this.allCols.filter((c) => c.main && c.group === "PI and swimming bouts")]];
    sections[0][1].splice(1, 0, this.colById.get("pref"));
    for (const g of ["How the preference showed", "Swimming", "Body size"]) sections.push([g, this.allCols.filter((c) => c.main && c.group === g)]);
    const extra = this.cols.filter((c) => c.num && !c.main && !c.id.startsWith("f:"));
    if (extra.length) sections.push(["Other columns in the table", extra]);
    sections.push(["Trial information", this.allCols.filter((c) => c.id.startsWith("f:") && rows.some((r) => cell(c.v(r)).trim() !== ""))]);
    const t = el("table.t.cmpt"), tsv = [["", ...rows.map((r) => r.trial)].join("\t")];
    t.append(el("thead", null, el("tr", null, el("th", null, ""), rows.map((r) => el("th", { title: r.trial }, el("span.trialcell", null, r.trial), " ", el("span.tag." + r.test, null, r.test))))));
    const tb = el("tbody");
    tb.append(el("tr", null, el("td.lab", null, "Heatmap"), infos.map((x) => el("td", null, x && x.heatmap ? el("img", { src: x.heatmap, alt: "" }) : ""))));
    for (const [g, cs] of sections) {
      if (!cs.length) continue;
      tb.append(el("tr.grp", null, el("td", { colSpan: rows.length + 1 }, g)));
      for (const c of cs) {
        const vs = rows.map((r) => c.v(r)), xs = vs.map((v) => (c.num && v !== null && v !== "" && isFinite(+v) ? +v : null));
        const fin = xs.filter((x) => x !== null), hi = Math.max(...fin), lo = Math.min(...fin), mark = fin.length > 1 && hi > lo;
        tb.append(el("tr", null, el("td.lab", { title: c.help || c.label || c.head }, c.label || c.head),
          vs.map((v, i) => {
            const cls = mark && xs[i] === hi ? ".hi" : mark && xs[i] === lo ? ".lo" : "";
            if (c.id === "pref") return el("td", null, v ? el("span." + prefClass(v).replace(/ /g, "."), null, v) : "");
            return el("td" + cls + (c.num ? ".num" : ""), null, c.num ? num(v, c.dec) : cell(v));
          })));
        tsv.push([c.label || c.head, ...vs.map((v) => (v === null || v === undefined ? "" : String(v)))].join("\t"));
      }
    }
    t.append(tb);
    body.textContent = "";
    body.append(el("div.row", { style: "margin-bottom:10px" },
      el("span.muted", null, "Highest of each measure in orange, lowest in blue (no judgment: higher is not better). Hover a measure for what it means."),
      el("span.spacer"), btn("Copy", () => { copyText(tsv.join("\r\n")); toast("Copied: paste it into Excel or Prism."); }, { icon: "sheet" })),
      el("div.cmpbox", null, t));
  },
  need() {
    if (!this.sel.size) { alertBox("Select trials", "Select one or more trials in the table first (Ctrl+click or Shift+click for several)."); return null; }
    return [...this.sel];
  },
  async setFactor() {
    const keys = this.need(); if (!keys) return;
    const dl = el("datalist", { id: "factornames" }, (this.data.names || []).map((n) => el("option", { value: n })));
    const name = el("input", { type: "text", list: "factornames", style: "width:100%" });
    name.setAttribute("list", "factornames");
    const value = el("input", { type: "text", style: "width:100%" });
    const body = el("div", null, dl, el("label.field", null, "Column (e.g. group, clutch, exclude)", name),
      el("label.field", { style: "margin-top:10px" }, "Value (e.g. control, 3, yes; empty = remove)", value));
    if (!await modal({ title: `Add information to ${keys.length === 1 ? "the selected trial" : `the ${keys.length} selected trials`}`, body,
      buttons: [{ label: "Cancel", value: false }, { label: "Set", value: true, primary: true, check: () => {
        if (name.value.trim()) return true;
        name.placeholder = "Type a column name first"; name.focus(); return false;
      } }] })) return;
    const r = await call("db_set_factor", keys, name.value.trim(), value.value, S.dbDir);
    if (r) { this.say(r.message); this.load(); }
  },
  async editExcel() {
    let r = await call("db_edit_excel", S.dbDir);
    if (r && r.unread) {
      const c = await modal({ title: "Changes not read back yet", body: "factors.xlsx has changes made in Excel that are not in the database yet. Read them back first?",
        buttons: [{ label: "Read them back, then open", value: "read", primary: true }, { label: "Start a new sheet (lose them)", value: "fresh" }, { label: "Cancel", value: null }] });
      if (!c) return;
      if (c === "read") { const g = await call("db_read_excel", S.dbDir); if (!g || g.need_file) return; this.say(g.message); this.load(); }
      r = await call("db_edit_excel", S.dbDir, true);
    }
    if (r && r.message) this.say(r.message);
  },
  async readExcel(path = "") {
    const r = await call("db_read_excel", S.dbDir, path);
    if (!r) return;
    if (r.need_file) {
      const f = await pick("file", "The trial information sheet (factors.xlsx)", S.dbDir, ["Excel (*.xlsx)"]);
      if (f) this.readExcel(f);
      return;
    }
    this.say(r.message); this.load();
  },
  async readWorkbook() {
    const start = await api.db_workbook_start(S.dbDir);
    const f = await pick("file", "The lab's scoring workbook (one sheet per social group)", start, ["Excel (*.xlsx;*.xlsm)", "All files (*.*)"]);
    if (!f) return;
    this.say("Reading the workbook…");
    const r = await call("db_read_workbook", S.dbDir, f);
    if (!r) return;
    this.load(); this.say(r.message);
    alertBox("Social groups", r.details.join("\n\n"));
  },
  async addFolder() {
    const f = await pick("folder", "A results folder (with summary.csv), or a folder of run folders", S.init.results);
    if (!f) return;
    this.say("Adding the trials… (this can take a minute)");
    const r = await call("db_add_folder", S.dbDir, f);
    if (r) { this.say(r.message); this.load(); }
  },
  async remove() {
    const keys = this.need(); if (!keys) return;
    if (!await confirmBox("Take out of the database", `Take ${plural(keys.length, "trial")} out of the database? Their results folders are not touched. Right after, 'Undo' puts them back with the information you typed.`, "Take out")) return;
    const r = await call("db_remove", keys, S.dbDir);
    if (!r) return;
    this.msg.textContent = r.message;
    toast(r.message, false, r.undo ? { label: "Undo", fn: () => this.undoRemove() } : null);
    this.sel.clear(); this.load(); this.showDetail();
  },
  async undoRemove() {
    const r = await call("db_undo_remove", S.dbDir);
    if (r) { this.say(r.message); this.load(); }
  },
  async export() {
    const p = await pick("save", "Save the whole database as", S.dbDir, ["Excel (*.xlsx)"], "tadpole_results.xlsx");
    if (!p) return;
    this.say("Writing the Excel file…");
    const r = await call("db_export", S.dbDir, p.toLowerCase().endsWith(".xlsx") ? p : p + ".xlsx");
    if (r) this.say(r.message);
  },
  // ---------------------------------------------------------------- reports
  buildReports() {
    this.onlySel = el("input", { type: "checkbox", onchange: () => this.updateSelNote() });
    this.selNote = el("span.muted");
    this.factorSel = el("select", { title: field("db_cmp_factor") }); this.pairSel = el("select", { title: field("db_cmp_pair") });
    const testChips = el("span.chips", { title: field("db_test") }, ["LvD", "GvL", "Other"].map((t) =>
      el("button.chip" + (t === "LvD" ? ".on" : ""), { onclick: (e) => { this.repTest = t; for (const c of testChips.children) c.classList.toggle("on", c === e.target); this.drawReports(); } }, t)));
    this.repList = el("div");
    this.repState = el("div.sub", null, "Checking the reports…");
    this.remakeBtn = btn("Remake all reports", () => this.remakeAll(), { icon: "refresh", title: "Make every standing report again from the database as it is now: both tests, the time course and the 'All data per tadpole' Excel files. Takes a few minutes; your own selections are left as they are." });
    this.drawReports();
    return el("div", null,
      this.repCard = el("div.card", null, el("div.row", null, el("b", null, "Are the reports up to date?"), this.repState, el("span.spacer"),
        el("label.check", { title: "After an analysis, or when you change the database, TADPro makes the reports that are out of date again in the background. A report open in Excel waits until you close it. A report file you changed yourself is first copied to 'Your edited copies'." },
          this.autoBox = el("input", { type: "checkbox", onchange: async () => { await api.set_setting("auto_reports", this.autoBox.checked); this.checkReports(); } }), "Keep them up to date automatically"),
        this.remakeBtn)),
      el("div.card", null, el("div.row", null, el("b", null, "Report for the test:"), testChips, el("span.spacer"),
        el("label.check", { title: field("db_only_sel") }, this.onlySel, "Use only the trials I selected"), this.selNote),
        el("div.muted", { style: "margin-top:8px" }, "Each report is a web page and an Excel file (one sheet per group, one row per tadpole, ready for graphs) in the database's reports folder.")),
      el("div.card", null, this.repList),
      el("div.card", null, el("h3", null, "Your own comparison"),
        el("div.row", null, el("span", null, "Compare the groups in the column"), this.factorSel,
          el("span", null, "Same tadpoles in every group? Pair them by"), this.pairSel, el("span.spacer"),
          btn("Make report", () => this.report("compare", [this.factorSel.value, this.pairSel.value]), { cls: "primary", icon: "chart" }))),
      btn("Open the list of reports", () => call("db_open_reports", S.dbDir), { icon: "external" }));
  },
  /** One line per report: when it was made, Open, and make it again; a report of selected trials is always made new. */
  drawReports() {
    if (!this.repList) return;
    const all = (this.repInfo && this.repInfo.made) || {};
    this.repList.textContent = "";
    for (const r of S.init.reports) {
      const one = r.buttons.length === 1, there = [], sel = this.onlySel.checked, made = sel && !r.whole ? {} : all;
      const buttons = r.buttons.map((b) => {
        const m = made[`${this.repTest}|${b.folder}`], again = () => this.report(b.kind, b.args, r.whole);
        if (!m) return btn(b.label, again, { title: sel && !r.whole ? r.help : `Not made yet: click to make it. ${r.help}` });
        there.push([one ? "" : b.label, m]);
        return el("span.split", null, btn(one ? "Open" : b.label, () => openPath(m.page), { icon: "report", title: `Open the report made ${m.when}` }),
          el("button.btn", { onclick: again, title: "Make it again now", "aria-label": "Make it again" }, icon("refresh", "small")));
      });
      const old = there.filter(([, m]) => m.state !== "current");
      this.repList.append(el("div.rep", null, el("div", { style: "font-weight:600" }, r.title),
        el("div.sub", null, r.text, sel && r.whole ? el("div.made", null, "Always made from every trial, not from a selection.") : null, there.length ? el("div.made", null, one ? `Made ${there[0][1].when}` : "Made: " + there.map(([n, m]) => `${n} ${m.when.split(",")[0]}`).join(" · "),
          old.length ? el("span.warntext", null, one ? " · the database changed after it" : ` · older than the database: ${old.map(([n]) => n).join(", ")}`) : null) : null),
        el("div.row.tight", { style: "justify-content:flex-end" }, buttons)));
    }
  },
  /** The heading the table gives a piece of trial information (social_group -> Social group). */
  headOf(name) { const c = this.colById.get("f:" + name); return c ? c.head : name.replace(/_/g, " "); },
  fillReportChoices() {
    const names = (this.data && this.data.names) || [];
    const keepF = this.factorSel.value, keepP = this.pairSel.value;
    this.factorSel.textContent = ""; this.pairSel.textContent = "";
    for (const n of names) this.factorSel.append(el("option", { value: n }, this.headOf(n)));
    this.pairSel.append(el("option", { value: "" }, "(not paired)"));
    for (const n of [...names.filter((n) => n === "tadpole"), ...names.filter((n) => n !== "tadpole")]) this.pairSel.append(el("option", { value: n }, this.headOf(n)));
    if (names.includes(keepF)) this.factorSel.value = keepF;
    if (keepP === "" || names.includes(keepP)) this.pairSel.value = keepP;
  },
  async checkReports() {
    if (!this.repState) return;
    const r = await call("db_reports_status", S.dbDir);
    if (!r) return;
    this.repInfo = r; this.drawReports();
    const behind = r.old.length + r.unknown.length, auto = !!r.auto;
    this.autoBox.checked = auto;
    S.remaking = !!r.remaking;
    if (!this.remakeBtn.disabled)  // else the remake shows its progress there
      this.repState.textContent = r.remaking ? "Bringing the reports up to date…" : behind && auto
        ? `${behind} of ${plural(r.n, "report")} ${behind === 1 ? "is" : "are"} older than the database: TADPro brings ${behind === 1 ? "it" : "them"} up to date by itself in a moment.` : r.message;
    this.repState.title = behind ? [...r.old.map((n) => `${n}: the database changed after it was made`), ...r.unknown.map((n) => `${n}: made before TADPro checked this`)].join("\n") : "";
    this.repCard.classList.toggle("warnbox", behind > 0);
    this.remakeBtn.classList.toggle("primary", behind > 0 || !r.n);
    this.repTab.textContent = behind && !auto ? `Reports (${behind} to remake)` : "Reports";
    if (this.lastBehind === 0 && behind > 0 && !auto && !this.remakeBtn.disabled)  // the database just changed
      toast(`The database changed: ${plural(behind, "report")} ${behind === 1 ? "is" : "are"} now older than it.`, false, { label: "Remake all", fn: () => this.remakeAll() });
    this.lastBehind = behind;
  },
  async remakeAll() {
    const jid = await call("db_remake_reports", S.dbDir);
    if (jid === null) return;
    this.remakeBtn.disabled = true;
    this.msg.textContent = "Remaking every report…";
    toast("Remaking every report… this takes a few minutes; keep working meanwhile.");
    const r = await follow(jid, { status: this.repState, nav: "database", title: "Remaking reports" });
    this.remakeBtn.disabled = false;
    if (r.error) { this.msg.textContent = `Not done: ${r.error.message}`; alertBox("Reports not remade", r.error.message); }
    else {
      const { made, failed } = r.result;
      this.msg.textContent = `${plural(made.length, "report")} remade.` + (failed.length ? ` Not made: ${failed.join("; ")}` : "");
      if (failed.length) alertBox("Some reports were not made", failed.join("\n\n") + "\n\nThe others were made. A report open in Excel cannot be replaced: close it and remake.");
      else toast(`${plural(made.length, "report")} remade from the database as it is now.`, false, { label: "All reports", fn: () => call("db_open_reports", S.dbDir) });
    }
    this.checkReports();
  },
  updateSelNote() { this.selNote.textContent = this.onlySel.checked ? `(${this.sel.size} selected)` : ""; this.drawReports(); },
  async report(kind, args, whole = false) {
    const id = JSON.stringify([kind, args, this.repTest]), making = this.making || (this.making = new Set());
    if (making.has(id)) { toast("This report is being made already."); return; }
    making.add(id);
    try { await this.reportRun(kind, args, whole); } finally { making.delete(id); }
  },
  async reportRun(kind, args, whole) {
    let keys = null;
    if (this.onlySel.checked && !whole) { keys = this.need(); if (!keys) return; }
    const jid = await call("db_report", kind, args, this.repTest, S.dbDir, keys);
    if (jid === null) return;
    this.msg.textContent = "Making the report…";
    toast(kind === "pertadpole" ? "Making the Excel files… their folder opens when they are ready." : "Making the report… it opens in your browser when ready.");
    const r = await follow(jid, { status: this.msg, nav: "database" });
    if (r.error) { this.msg.textContent = `No report: ${r.error.message}`; alertBox(r.error.title === "Something went wrong" ? "No report" : r.error.title, r.error.message); }
    else { this.msg.textContent = `Report: ${r.result}`; toast(kind === "pertadpole" ? "The Excel files are ready (their folder is open)." : "The report is ready (opened in your browser).", false, { label: "All reports", fn: () => call("db_open_reports", S.dbDir) }); }
    this.checkReports();
  },
};

// ================================================================== check unsure times
const RV = {
  run: "", rows: [], i: -1, sortCol: null, token: 0,
  build(v) {
    this.title = el("div.sub");
    this.tbl = el("table.t.rvt"); this.box = el("div.tablebox", null, this.tbl);
    this.info = el("div", { style: "white-space:pre-wrap;font-size:14px" });
    this.status = el("div.msg");
    this.pics = el("div.pics");
    const dec = S.init.labels.map((lab, k) => btn(lab, () => this.decide(lab), { cls: k === 0 ? "primary" : "" }));
    dec.forEach((b, k) => b.append(el("span.kbd", null, String(k + 1))));
    const keep = btn("Keep the computer's result", () => this.decide("")); keep.append(el("span.kbd", null, "0"));
    v.append(el("div.view-head", null, el("button.ghost", { onclick: () => show("analyze"), title: "Back to Analyze videos" }, icon("left"), "Back"),
        el("div", { style: "flex:1" }, el("h1", null, "Check unsure times"), this.title),
        el("button.ghost", { onclick: () => showHelp("review"), title: "What to do here (F1)" }, icon("help"), " Help")),
      el("div.muted", { style: "margin:-6px 0 12px;max-width:1100px" }, "Pick a row (longest first is a good order). Look at the pictures (the ROI is outlined in yellow) and click what the tadpole's head was doing during that time. Each click is saved in times_to_check.xlsx. When done, click 'Use my decisions' to recompute the results. Not sure? 'Leave out' takes those seconds out of the ROI share."),
      this.rvEl = el("div.rv", null, this.box, el("div.splitter", { title: "Drag: a wider or narrower list. Double-click: its usual width.",
        onpointerdown: (e) => this.dragSplit(e), ondblclick: () => { this.lay.list = 0; this.applyLay(); this.saveLay(); } }),
        el("div", null, el("div.card", null, this.info,
        el("div.row", { style: "margin-top:10px" }, dec, keep),
        el("div.row", { style: "margin-top:8px" }, btn("Previous", () => this.step(-1), { icon: "left" }), btn("Next", () => this.step(1), { icon: "right" }),
          btn("Play in VLC", () => this.play(), { icon: "play" }), btn("Open the list in Excel", () => openPath(this.file), { icon: "sheet" }),
          el("span.spacer"), btn("Use my decisions", () => this.apply(), { cls: "primary", icon: "refresh" })),
        this.status), this.pics)));
    const s = (S.init.settings || {}).review_table || {};
    this.lay = { widths: s.widths || {}, list: +s.list || 0 };
    this.applyLay();
    document.addEventListener("keydown", (e) => {
      if (S.view !== "review" || e.repeat || e.ctrlKey || e.altKey || e.metaKey || document.querySelector(".backdrop") || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
      const k = S.init.labels[Number(e.key) - 1];
      if (k) this.decide(k); else if (e.key === "0") this.decide("");
      else if (e.key === "ArrowDown" || e.key === "ArrowRight") { e.preventDefault(); this.step(1); }
      else if (e.key === "ArrowUp" || e.key === "ArrowLeft") { e.preventDefault(); this.step(-1); }
    });
  },
  async open(run) {
    const r = await call("review_rows", run);
    if (!r) return;
    show("review");
    this.run = run; this.file = r.file; this.title.textContent = run.split(/[\\/]/).pop();
    this.rows = r.rows; this.i = -1; this.fill(); this.select(0);
  },
  same(a, b) { return a && b && String(a.Trial) === String(b.Trial) && Math.trunc(+a.video_frame_from) === Math.trunc(+b.video_frame_from)
    && (a["What happened"] == null || b["What happened"] == null || String(a["What happened"]) === String(b["What happened"])); },
  COLS: [["trial", "Trial", 190], ["what", "What happened", 170], ["from", "Video time", 92], ["secs", "Seconds", 84], ["dec", "Your decision", 130]],
  saveLay() {
    clearTimeout(this.layT);
    this.layT = setTimeout(() => { S.init.settings.review_table = { ...this.lay }; api.set_setting("review_table", { ...this.lay }); }, 400);
  },
  applyLay() { if (this.rvEl) this.rvEl.style.gridTemplateColumns = this.lay.list ? `minmax(0, ${this.lay.list}px) 14px minmax(380px, 1fr)` : ""; },
  dragSplit(e) {
    const x0 = e.clientX, w0 = this.box.getBoundingClientRect().width;
    const most = this.rvEl.getBoundingClientRect().width - 14 - 380;  // the pictures and buttons keep 380 px
    dragPointer(e, "colresize", (ev) => { this.lay.list = Math.max(260, Math.min(most, Math.round(w0 + ev.clientX - x0))); this.applyLay(); },
      () => this.saveLay());
  },
  colW(id) { return this.lay.widths[id] || this.COLS.find((c) => c[0] === id)[2]; },
  fixed() { return Object.keys(this.lay.widths).length > 0; },  // until a column is resized, the table fits the list
  fitCol(id, head) {
    const ctx = this.ctx || (this.ctx = document.createElement("canvas").getContext("2d"));
    ctx.font = `400 13px ${getComputedStyle(document.body).fontFamily}`;
    const key = { trial: "Trial", what: "What happened", from: "Video time from", secs: "Seconds", dec: "Your decision" }[id];
    let w = ctx.measureText(head).width + 40;
    for (const v of this.rows) w = Math.max(w, ctx.measureText(String(v[key] ?? "")).width + 26);
    this.lay.widths[id] = Math.round(Math.max(60, Math.min(400, w))); this.saveLay(); this.fill();
  },
  startResize(e, id, colEl) {
    if (e.button !== 0) return;
    if (!this.fixed()) {  // from now on each column keeps its own width, starting from what it shows now
      this.tbl.querySelectorAll("thead th").forEach((th, k) => { this.lay.widths[this.COLS[k][0]] = Math.round(th.getBoundingClientRect().width); });
      this.fill();
      colEl = this.tbl.querySelectorAll("col")[this.COLS.findIndex((c) => c[0] === id)];
    }
    const x0 = e.clientX, w0 = this.colW(id);
    this.resizing = true;
    dragPointer(e, "colresize", (ev) => { this.lay.widths[id] = Math.max(50, Math.min(700, Math.round(w0 + ev.clientX - x0))); colEl.style.width = this.lay.widths[id] + "px";
      this.tbl.style.width = this.COLS.reduce((t, c) => t + this.colW(c[0]), 0) + "px"; },
    () => { this.saveLay(); setTimeout(() => { this.resizing = false; }, 0); });
  },
  fill() {
    if (this.sortCol) {
      const [key, rev0] = { trial: ["Trial", false], what: ["What happened", false], from: ["video_frame_from", false], secs: ["Seconds", true], dec: ["Your decision", false] }[this.sortCol];
      const rev = this.sortFlip ? !rev0 : rev0;
      const val = (v) => v[key] === null || v[key] === undefined ? null : typeof v[key] === "string" ? v[key].toLowerCase() : v[key];
      this.rows.sort((a, b) => { const x = val(a), y = val(b); if (x === null || y === null) return (x === null) - (y === null);
        return (x < y ? -1 : x > y ? 1 : 0) * (rev ? -1 : 1); });
    }
    const fixed = this.fixed(), colEls = {};
    const cg = el("colgroup", null, this.COLS.map(([id]) => (colEls[id] = el("col", { style: fixed ? `width:${this.colW(id)}px` : "" }))));
    const thead = el("thead", null, el("tr", null, this.COLS.map(([id, h]) => el("th", {
      title: "Click: sort (again: the other way). Right edge: wider or narrower (double-click: fit).",
      onclick: () => { if (this.resizing) return; const cur = this.rows[this.i]; this.sortFlip = this.sortCol === id ? !this.sortFlip : false; this.sortCol = id; this.fill(); this.reselect(cur); } },
      h + (this.sortCol === id ? (((id === "secs") !== !!this.sortFlip) ? " ▼" : " ▲") : ""),
      el("span.grip", { onpointerdown: (e) => this.startResize(e, id, this.tbl.querySelectorAll("col")[this.COLS.findIndex((c) => c[0] === id)]), onclick: (e) => e.stopPropagation(), ondblclick: (e) => { e.stopPropagation(); this.fitCol(id, h); } })))));
    const tbody = el("tbody");
    this.rows.forEach((v, k) => tbody.append(el("tr" + (k === this.i ? ".sel" : ""), { onclick: () => this.select(k) },
      el("td", { title: String(v.Trial ?? "") }, cell(v.Trial)), el("td", null, cell(v["What happened"])), el("td", null, cell(v["Video time from"])),
      el("td", null, num(v.Seconds || 0, 1)), el("td", null, v["Your decision"] ? el("b", null, v["Your decision"]) : ""))));
    this.tbl.textContent = ""; this.tbl.append(cg, thead, tbody);
    this.tbl.style.width = fixed ? this.COLS.reduce((t, c) => t + this.colW(c[0]), 0) + "px" : "";
    this.tbl.classList.toggle("fixed", fixed);
    const n = this.rows.filter((v) => v["Your decision"]).length;
    this.status.textContent = `${this.rows.length} stretch${this.rows.length === 1 ? "" : "es"}, ${n} decided.`;
  },
  reselect(row, step = 0) {
    const k = this.rows.findIndex((w) => this.same(row, w));
    this.i = -1; if (k >= 0) this.select(Math.min(this.rows.length - 1, Math.max(0, k + step)));
  },
  async select(k) {
    if (!this.rows.length) { this.info.textContent = "Nothing to check."; return; }
    k = Math.min(this.rows.length - 1, Math.max(0, k));
    if (k === this.i) return;
    this.i = k;
    const trs = this.tbl.querySelectorAll("tbody tr");
    trs.forEach((tr, j) => tr.classList.toggle("sel", j === k));
    if (trs[k]) trs[k].scrollIntoView({ block: "nearest" });
    const v = this.rows[k];
    this.info.textContent = `${v.Trial}  ·  ${v["What happened"]}, video time ${v["Video time from"]} to ${v.to} (${num(v.Seconds || 0, 1)} s)\nCounted as: ${v["Counted as"]}.  ${v.Details || ""}`;
    const tok = ++this.token;
    this.pics.textContent = "";
    this.pics.append(el("div.muted", null, "Reading the video…"));
    const r = await call("review_pictures", this.run, v);
    if (!r || tok !== this.token) return;
    this.pics.textContent = "";
    r.pictures.forEach((p, j) => this.pics.append(el("figure" + (j === 4 ? ".dish" : ""), null,
      p.img ? el("img", { src: p.img, alt: p.caption }) : el("div.muted", null, "(no picture)"), el("figcaption", null, p.caption))));
  },
  step(d) { this.select((this.i < 0 ? 0 : this.i + d)); },
  async decide(label) {
    const v = this.rows[this.i]; if (!v || this.saving) return;
    this.saving = true;
    let r;
    try { r = await call("review_decide", this.run, v, label); } finally { this.saving = false; }
    if (!r) { const again = await api.review_rows(this.run); if (again && again.rows) { this.rows = again.rows; this.fill(); this.reselect(v); } return; }
    this.rows = r.rows; this.fill(); this.reselect(v, 1);
    const n = this.rows.filter((x) => x["Your decision"]).length;
    this.status.textContent = `Saved. ${this.rows.length} stretch${this.rows.length === 1 ? "" : "es"}, ${n} decided.`;
  },
  async play() { const v = this.rows[this.i]; if (!v) return; const r = await call("review_play", this.run, v); if (r && r.message) alertBox("Video", r.message); },
  async apply() {
    const again = await call("review_rows", this.run); if (!again) return;
    this.rows = again.rows; this.fill();
    const p = await call("reanalysis_plan", this.run); if (!p) return;
    const k = p.changed.length, rest = p.n - k, all = { label: p.n === 1 ? "Measure it again" : `Measure all ${p.n} again (${p.time_all})`, value: "all" };
    const what = await modal({ title: "Use my decisions", body: el("div", null,
      k ? el("p", { style: "margin-top:0" }, `New decisions for ${plural(k, "tadpole")}: ${p.changed.join(", ")}. ${k === 1 ? "It is" : "They are"} measured again, which takes ${p.time_changed}` +
          (rest === 1 ? "; the other one keeps its results." : rest ? `; the other ${rest} keep their results.` : "."))
        : el("p", { style: "margin-top:0" }, "The results use all of your decisions already: there is nothing new to measure."),
      el("p.muted", { style: "margin-bottom:0" }, "The tracking is not repeated. The results page, the Excel file, the results database and the reports follow by themselves.")),
      buttons: [{ label: "Cancel", value: null }, ...(rest || !k ? [all] : []), ...(k ? [{ label: k === 1 ? "Measure it again" : `Measure these ${k} again`, value: "some", primary: true }] : [])] });
    if (what) AN.reanalyse(this.run, what === "some" ? p.changed : null);
  },
};

// ================================================================== help
const HELP = {
  cur: "what", q: "",
  build(v) {
    this.search = el("input", { type: "search", placeholder: "Search the help (e.g. PI, Excel)", style: "width:100%",
      oninput: () => { clearTimeout(this.t); this.t = setTimeout(() => { this.q = this.search.value.trim().toLowerCase(); this.fillNav(true); }, 150); } });
    this.nav = el("nav.topics"); this.body = el("div"); this.hits = el("div.muted", { style: "margin:6px 2px 0" });
    v.append(head("Help", "Pick a topic, or search. Each topic starts with the short answer; the full text is under 'More detail'.", null,
        btn("HOW-TO guide (text)", () => call("open_guide"), { icon: "file" }),
        btn("Docs folder", () => openPath(S.init.project + "\\docs"), { icon: "folder" })),
      el("div.helpwrap", null, el("div.helpside", null, this.search, this.hits, this.nav), this.body));
    this.fillNav(false);
    this.select(this.cur);
  },
  fillNav(pick) {
    const q = this.q, shown = [];
    this.nav.textContent = "";
    for (const g of S.help.groups) {
      const ts = S.help.topics.filter((t) => t.group === g.id && (!q || topicText(t).includes(q)));
      if (!ts.length) continue;
      shown.push(...ts);
      this.nav.append(el("div.navgroup", null, g.title),
        ...ts.map((t) => el("button.topicbtn" + (t.id === this.cur ? ".on" : ""), { "data-id": t.id, onclick: () => this.select(t.id) }, t.title)));
    }
    const word = this.search.value.trim();
    this.hits.textContent = !q ? "" : shown.length ? `${shown.length} topic${shown.length > 1 ? "s" : ""} mention "${word}".` : `Nothing found for "${word}". Try another word.`;
    if (pick) this.select(shown.some((t) => t.id === this.cur) || !shown.length ? this.cur : shown[0].id);
  },
  select(id) {
    const t = topicById(id);
    if (!t) return;
    this.cur = id;
    for (const b of this.nav.querySelectorAll(".topicbtn")) b.classList.toggle("on", b.dataset.id === id);
    const all = S.help.topics, i = all.indexOf(t);
    this.body.textContent = "";
    this.body.append(topicCard(t, { q: this.q }), el("div.row.pager", null,
      i > 0 ? el("button.linkbtn", { onclick: () => this.select(all[i - 1].id) }, "← " + all[i - 1].title) : null, el("span.spacer"),
      i < all.length - 1 ? el("button.linkbtn", { onclick: () => this.select(all[i + 1].id) }, all[i + 1].title + " →") : null));
    document.getElementById("main").scrollTop = 0;
  },
  open(id) { show("help"); this.select(id); },
};

const BUILD = { home: (v) => HOME.build(v), join: (v) => JOIN.build(v), analyze: (v) => AN.build(v),
  database: (v) => DB.build(v), review: (v) => RV.build(v), help: (v) => HELP.build(v) };

// ------------------------------------------------------------------ start
window.tadproDropped = (paths) => {
  if (paths.length !== 1) { toast("Drop one video or one folder of videos.", true); return; }
  if (S.view === "join") { JOIN.open(paths[0]); return; }
  if (S.view !== "analyze") show("analyze");
  if (!AN.busyNow()) AN.setSrc(paths[0]);
};
/** TADPro makes the reports that are out of date again by itself (webapp.KeepReports): said here, never in the way. */
window.tadproReports = (e) => {
  if (e.state === "done") {
    const open = () => call("db_open_reports", S.dbDir);
    if (e.made) toast(`${e.made} report${e.made > 1 ? "s" : ""} brought up to date with the newest data.`, false, { label: "All reports", fn: open });
    if (e.open.length) toast(`Open in Excel: ${e.open.join(", ")}. Close ${e.open.length > 1 ? "them" : "it"}, and TADPro brings ${e.open.length > 1 ? "those reports" : "that report"} up to date by itself.`);
    if (e.kept.length) toast(`You had changed ${e.kept.slice(0, 3).join(", ")}${e.kept.length > 3 ? ` and ${e.kept.length - 3} more files` : ""}. Your version is kept in 'Your edited copies' in the reports folder.`, false, { label: "All reports", fn: open });
    if (e.error) toast(`The reports could not be brought up to date: ${e.error}`, true);
  }
  if (HOME.stReports) HOME.refresh();
  DB.checkReports();
};
/** TADPro backs up by itself (webapp.KeepBackup): shown in the Home page's card; only trouble is said aloud. */
window.tadproBackup = (e) => {
  if (e.error) toast(`The backup could not be made: ${e.error}`, true, { label: "Show", fn: () => show("home") });
  else HOME.damaged(e);
  if (HOME.bkVal) HOME.refreshBackup();
};
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => e.preventDefault());

async function start() {
  api = window.pywebview.api;
  try { S.init = await api.init(); S.help = await api.help(); }
  catch (e) { alertBox("TADPro could not start", `Close TADPro and start it again.\n\nFor whoever looks after TADPro: ${(e && e.message) || e}`); return; }
  S.dbDir = S.init.db_dir;
  document.getElementById("logo").src = S.init.logo;
  for (const s of document.querySelectorAll("[data-icon]")) s.replaceWith(icon(s.dataset.icon, s.className.replace("ic", "").trim()));
  for (const b of document.querySelectorAll(".nav[data-view]")) b.addEventListener("click", () => show(b.dataset.view));
  document.getElementById("expert").addEventListener("click", async () => {
    if (await call("open_classic")) toast("Opening the expert tools (label, train, track, dish and zones, analyze step by step) in the classic window…");
  });
  document.getElementById("helpclose").addEventListener("click", () => { document.getElementById("helpdrawer").hidden = true; });
  document.addEventListener("keydown", shortcut);
  show("home");
}
const PAGE_KEYS = ["home", "join", "analyze", "database"];
function shortcut(e) {
  if (document.querySelector(".backdrop")) return;
  const k = e.key.toLowerCase(), typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName);
  if (e.ctrlKey && !e.altKey && /^[1-4]$/.test(e.key)) { e.preventDefault(); show(PAGE_KEYS[+e.key - 1]); }
  else if (e.key === "F1") { e.preventDefault(); showHelp(helpKeyNow()); }
  else if (e.key === "Escape") document.getElementById("helpdrawer").hidden = true;
  else if (e.ctrlKey && k === "f") {
    if (S.view !== "database") show("help");
    const box = S.view === "database" ? DB.search : HELP.search;
    e.preventDefault(); box.focus(); box.select();
  } else if (S.view === "database" && !typing && e.ctrlKey && k === "a" && !DB.trialsPane.hidden) { e.preventDefault(); DB.selectAll(); }
  else if (S.view === "database" && !typing && e.ctrlKey && k === "c" && !String(window.getSelection())) { e.preventDefault(); DB.copy(); }
  else if (S.view === "database" && !typing && !DB.trialsPane.hidden && !e.ctrlKey && !e.altKey && !e.shiftKey && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
    e.preventDefault(); DB.step(e.key === "ArrowDown" ? 1 : -1);
  } else if (S.view === "database" && !typing && !DB.trialsPane.hidden && e.key === "Enter" && DB.sel.size === 1 &&
             !/^(BUTTON|A|SUMMARY)$/.test(document.activeElement.tagName)) { e.preventDefault(); call("db_open_trial", [...DB.sel][0], S.dbDir); }
}
if (window.pywebview && window.pywebview.api) start(); else window.addEventListener("pywebviewready", start);
