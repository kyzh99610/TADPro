"""Tables in the report pages that work like the app's results table.

Every report page (a trial's report, a run's overview, the group reports, each tadpole, what goes with the
preference, the start page) gets the same small block of style and script, so that in any of its tables:

  - a click on a heading sorts by that column (again: the other way; a third time: the order it came in);
  - dragging a heading's right edge makes the column wider or narrower (double-click the edge: as wide as its
    contents);
  - a right-click on a heading offers sort, fit, hide this column, show all columns and copy for Excel;
  - the heading row stays in view while scrolling; a wide table scrolls sideways with its first column pinned;
  - a click on a row marks it (again: unmarks it), to follow a trial or a measure across a wide table;
  - longer tables get a line above them: find in this table (shows only the rows with every word typed),
    how many rows are shown, copy for Excel and undo all changes;
  - a page of measure lists (a trial's report) gets 'Find a measure' and a longer page 'Go to...' (a part of the
    page), in the bottom right corner.

What you change is kept in the browser for that page and table (until the table's columns change). Nothing is
sent anywhere: the block is plain text inside the page and works with no internet.

`add(page)` puts the block into a page as it is written; `upgrade_file(path)` puts it into (or renews it in)
a page written earlier, so that pages made before the kit existed get it without making them again.
"""
from __future__ import annotations

from pathlib import Path

START, END = "<!--tablekit-->", "<!--/tablekit-->"

_CSS = r"""
table.tk-on { border-collapse: collapse; }
table.tk-on > * > tr.tk-hr > th { position: sticky; top: 0; z-index: 3; background: #F1F0EC; background-clip: padding-box;
  box-shadow: inset 0 -2px 0 #CFCDC4; cursor: pointer; user-select: none; }
table.tk-on > * > tr.tk-hr > th:hover { background: #E8E6DF; }
table.tk-on > * > tr.tk-hr > th.tk-asc::after { content: " \25B2"; font-size: 9px; color: #C15F3C; }
table.tk-on > * > tr.tk-hr > th.tk-desc::after { content: " \25BC"; font-size: 9px; color: #C15F3C; }
table.tk-on.tk-fixed { table-layout: fixed; }
table.tk-on.tk-fixed td, table.tk-on.tk-fixed th { overflow-wrap: anywhere; overflow: hidden; }
table.tk-on > tbody > tr:not(.tk-hr):hover > td { background-color: rgba(193, 95, 60, .07); }
table.tk-on > tbody > tr.tk-mark > td, table.tk-on > tbody > tr.tk-mark > th { background-color: rgba(193, 95, 60, .17) !important; }
table.tk-on > tbody > tr.tk-mark > td:first-child { box-shadow: inset 3px 0 0 #C15F3C; }
body.tk-resizing, body.tk-resizing * { cursor: col-resize !important; user-select: none !important; }
th.tk-edge { cursor: col-resize !important; }
.tk-scroll { overflow: auto; max-height: 82vh; max-width: 100%; border: 1px solid #E1E0D9; border-radius: 6px; margin: 8px 0; }
.tk-scroll > table.tk-on { margin: 0 !important; }
.tk-scroll > table.tk-on > * > tr > :first-child { position: sticky; left: 0; z-index: 1; box-shadow: inset -1px 0 0 #E1E0D9; }
.tk-scroll > table.tk-on > tbody > tr.tk-mark > :first-child { background-color: #F3DED4 !important; }
.tk-scroll > table.tk-on > * > tr.tk-hr > th:first-child { z-index: 4; background: #F1F0EC; }
.tk-bar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin: 10px 0 2px; font: 12.5px "Segoe UI", system-ui, sans-serif; color: #6B6A64; }
.tk-bar input { font: inherit; padding: 3px 8px; border: 1px solid #CFCDC4; border-radius: 6px; width: 190px; color: #222; background: #fff; }
.tk-bar button, .tk-menu button { font: inherit; border: 1px solid #CFCDC4; background: #fff; border-radius: 6px; padding: 3px 9px; cursor: pointer; color: #333; }
.tk-bar button:hover { border-color: #C15F3C; color: #C15F3C; }
.tk-bar .tk-tip { margin-left: auto; color: #9A9890; }
.tk-menu { position: fixed; z-index: 99; background: #fff; border: 1px solid #CFCDC4; border-radius: 8px; padding: 4px;
  box-shadow: 0 6px 24px rgba(0,0,0,.16); font: 13px "Segoe UI", system-ui, sans-serif; min-width: 210px; }
.tk-menu button { display: block; width: 100%; text-align: left; border: 0; border-radius: 5px; padding: 6px 10px; }
.tk-menu button:hover { background: #F4EDE8; color: #C15F3C; }
.tk-menu hr { border: 0; border-top: 1px solid #E8E6DF; margin: 3px 0; }
.tk-toast { position: fixed; bottom: 64px; left: 50%; transform: translateX(-50%); background: #2B2A27; color: #fff; padding: 7px 14px;
  border-radius: 8px; font: 13px "Segoe UI", system-ui, sans-serif; z-index: 100; }
table.tk-kv > tbody > tr:hover > td { background-color: rgba(193, 95, 60, .07); }
table.tk-kv > tbody > tr.tk-mark > td { background-color: rgba(193, 95, 60, .17) !important; }
table.tk-kv > tbody > tr.tk-mark > td:first-child { box-shadow: inset 3px 0 0 #C15F3C; }
.tk-page { position: fixed; bottom: 12px; right: 14px; z-index: 50; display: flex; gap: 6px; align-items: center; background: rgba(255,255,255,.96);
  border: 1px solid #CFCDC4; border-radius: 9px; padding: 5px 7px; box-shadow: 0 3px 14px rgba(0,0,0,.10); font: 12.5px "Segoe UI", system-ui, sans-serif; color: #6B6A64; }
.tk-page input, .tk-page select { font: inherit; padding: 3px 7px; border: 1px solid #CFCDC4; border-radius: 6px; background: #fff; color: #222; }
.tk-page input { width: 170px; }
.tk-page select { max-width: 170px; }
@media print { .tk-bar, .tk-menu, .tk-toast, .tk-page { display: none !important; } .tk-scroll { max-height: none; overflow: visible; border: 0; }
  table.tk-on > * > tr.tk-hr > th { position: static; } }
"""

_JS = r"""
(function () {
  "use strict";
  if (window.__tablekit) return; window.__tablekit = 1;
  var EDGE = 6, BAR_ROWS = 15, KEYP = "tk|" + location.pathname + "|", seq = 0;
  // the preference classes sort in their own order, from avoiding to preferring
  var CLASSES = { "extreme avoider": 0, "avoider": 1, "indifferent": 2, "preferrer": 3, "extreme preferrer": 4 };
  function txt(c) { return (c.innerText || c.textContent || "").replace(/\s+/g, " ").trim(); }
  function headRows(t) {  // the heading rows: the rows at the top whose cells are all headings
    var out = [];
    for (var i = 0; i < t.rows.length; i++) {
      var r = t.rows[i], all = r.cells.length > 0;
      for (var j = 0; j < r.cells.length; j++) if (r.cells[j].tagName !== "TH") { all = false; break; }
      if (!all) break; out.push(r);
    }
    return out;
  }
  function info(t) {  // what the kit knows about a table; made the first time it is needed
    if (t.__tk) return t.__tk;
    var hr = headRows(t); if (!hr.length) return null;
    var head = hr[hr.length - 1], body = [], spans = false, foot = t.tFoot;
    for (var i = hr.length; i < t.rows.length; i++) {
      var r = t.rows[i]; if (foot && r.parentNode === foot) continue;
      body.push(r);
      for (var j = 0; j < r.cells.length; j++) if (r.cells[j].colSpan > 1 || r.cells[j].rowSpan > 1) spans = true;
    }
    for (var k = 0; k < head.cells.length; k++) if (head.cells[k].colSpan > 1) spans = true;
    if (!t.dataset.tk) t.dataset.tk = "x" + (++seq);
    t.__tk = { head: head, hr: hr, rows: body, order: body.slice(), spans: spans, n: head.cells.length,
               sort: null, hide: [], widths: null, key: null };
    hr.forEach(function (r) { r.classList.add("tk-hr"); });
    t.classList.add("tk-on");
    return t.__tk;
  }
  function sig(I) { var s = ""; for (var i = 0; i < I.n; i++) s += txt(I.head.cells[i]).slice(0, 40) + "|"; return s; }
  function save(t) {
    var I = t.__tk; if (!I || !I.key) return;
    try { localStorage.setItem(I.key, JSON.stringify({ s: sig(I), sort: I.sort, hide: I.hide, w: I.widths })); } catch (e) {}
  }
  // ------------------------------------------------------------------ sorting
  function val(c) {
    if (!c) return null;
    if (c.dataset && c.dataset.v !== undefined) return c.dataset.v === "" ? null : +c.dataset.v;
    var s = txt(c);
    if (!s || /^[–—-]$/.test(s) || /^(n\/?a|nan|none)$/i.test(s)) return null;
    var cls = CLASSES[s.toLowerCase()]; if (cls !== undefined) return cls;
    var tm = s.match(/^(\d+):(\d\d)(?::(\d\d))?\b/);
    if (tm) return tm[3] ? (+tm[1]) * 3600 + (+tm[2]) * 60 + (+tm[3]) : (+tm[1]) * 60 + (+tm[2]);
    var m = s.replace(/−/g, "-").replace(/(\d),(?=\d{3}\b)/g, "$1").match(/^([<>≤≥]=?)?\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)/i);
    if (!m) return s.toLowerCase();
    var x = parseFloat(m[2]);
    if (m[1]) x += /[<≤]/.test(m[1]) ? -1e-9 : 1e-9;
    return x;
  }
  function numericCol(I, col) {
    var n = 0, k = 0;
    for (var i = 0; i < I.order.length && k < 400; i++) {
      var v = val(I.order[i].cells[col]); if (v === null) continue; k++; if (typeof v === "number") n++;
    }
    return k > 0 && n / k >= 0.6;
  }
  var coll = (window.Intl && Intl.Collator) ? new Intl.Collator(undefined, { numeric: true, sensitivity: "base" }) : null;
  function sortBy(t, col, dir) {  // dir 1 = low to high, -1 = high to low, 0 = as it came
    var I = info(t); if (!I || I.spans) { if (I && I.spans) toast("This table is in sections: it keeps its order."); return; }
    var parent = I.order.length ? I.order[0].parentNode : null; if (!parent) return;
    var rows = I.order.slice();
    if (dir) {
      var num = numericCol(I, col);
      var keyed = rows.map(function (r, i) { return [val(r.cells[col]), i, r]; });
      keyed.sort(function (a, b) {
        var x = a[0], y = b[0];
        if (x === null || y === null) return (x === null) - (y === null) || a[1] - b[1];
        var nx = typeof x === "number", ny = typeof y === "number", d;
        if (num && nx !== ny) return nx ? -1 : 1;
        if (nx && ny) d = x - y; else d = coll ? coll.compare(String(x), String(y)) : (String(x) < String(y) ? -1 : String(x) > String(y) ? 1 : 0);
        return d * dir || a[1] - b[1];
      });
      rows = keyed.map(function (a) { return a[2]; });
    }
    var frag = document.createDocumentFragment(); rows.forEach(function (r) { frag.appendChild(r); }); parent.appendChild(frag);
    for (var i = 0; i < I.n; i++) I.head.cells[i].classList.remove("tk-asc", "tk-desc");
    if (dir) I.head.cells[col].classList.add(dir > 0 ? "tk-asc" : "tk-desc");
    I.sort = dir ? [col, dir] : null; save(t);
  }
  // ------------------------------------------------------------------ widths
  function freeze(t) {  // fixed widths, as the table shows them now: from here each column keeps its own
    var I = info(t); if (I.widths) return true; if (I.spans && I.head.cells.length !== I.n) return false;
    var w = []; for (var i = 0; i < I.n; i++) w.push(Math.round(I.head.cells[i].getBoundingClientRect().width));
    I.widths = w; applyWidths(t); return true;
  }
  function applyWidths(t) {
    var I = t.__tk, cg = t.querySelector(":scope > colgroup.tk-cols");
    if (!I.widths) { if (cg) cg.remove(); t.classList.remove("tk-fixed"); t.style.width = ""; return; }
    if (!cg) { cg = document.createElement("colgroup"); cg.className = "tk-cols"; t.insertBefore(cg, t.firstChild); }
    while (cg.children.length < I.n) cg.appendChild(document.createElement("col"));
    var total = 0;
    for (var i = 0; i < I.n; i++) { var hid = I.hide.indexOf(i) >= 0; cg.children[i].style.width = I.widths[i] + "px"; if (!hid) total += I.widths[i]; }
    t.classList.add("tk-fixed"); t.style.width = total + "px";
  }
  function natural(t, col) {  // as wide as the column's contents, each on one line (at most 520 px)
    var I = info(t), box = document.createElement("div"), w = 40;
    box.style.cssText = "position:absolute;left:-99999px;top:0;visibility:hidden;white-space:nowrap;width:max-content";
    document.body.appendChild(box);
    var cells = [I.head.cells[col]]; I.order.forEach(function (r) { if (r.cells[col] && r.style.display !== "none") cells.push(r.cells[col]); });
    cells.slice(0, 600).forEach(function (c) {
      var cs = getComputedStyle(c), d = document.createElement("div");
      d.style.cssText = "display:inline-block;width:max-content;font:" + cs.font + ";letter-spacing:" + cs.letterSpacing;
      d.innerHTML = c.innerHTML; box.appendChild(d);
      w = Math.max(w, d.getBoundingClientRect().width + parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight) + 14);
      box.removeChild(d);
    });
    box.remove(); return Math.min(520, Math.ceil(w));
  }
  function fit(t, col) { if (!freeze(t)) return; t.__tk.widths[col] = natural(t, col); applyWidths(t); save(t); }
  function edgeOf(e) {
    var th = e.target.closest && e.target.closest("th"); if (!th) return null;
    var tr = th.parentNode, t = tr && tr.closest("table"); if (!t || !t.__tk || t.__tk.head !== tr) {
      if (!t || !info(t) || t.__tk.head !== tr) return null;
    }
    var r = th.getBoundingClientRect(); return e.clientX > r.right - EDGE ? th : null;
  }
  var drag = null, justResized = 0;
  document.addEventListener("mousemove", function (e) {
    if (drag) {
      var I = drag.t.__tk; I.widths[drag.col] = Math.max(36, Math.round(drag.w0 + e.clientX - drag.x0)); applyWidths(drag.t); return;
    }
    if (e.target.tagName === "TH" || (e.target.closest && e.target.closest("th"))) {
      var th = e.target.closest("th"), on = !!edgeOf(e);
      if (th.__edge !== on) { th.classList.toggle("tk-edge", on); th.__edge = on; }
    }
  }, true);
  document.addEventListener("mousedown", function (e) {
    if (e.button !== 0) return;
    var th = edgeOf(e); if (!th) return;
    var t = th.closest("table"); if (!freeze(t)) return;
    e.preventDefault(); e.stopPropagation();
    drag = { t: t, col: th.cellIndex, x0: e.clientX, w0: t.__tk.widths[th.cellIndex] };
    document.body.classList.add("tk-resizing");
  }, true);
  document.addEventListener("mouseup", function () {
    if (!drag) return; save(drag.t); drag = null; justResized = Date.now(); document.body.classList.remove("tk-resizing");
  }, true);
  document.addEventListener("dblclick", function (e) {
    var th = edgeOf(e); if (!th) return; e.preventDefault(); fit(th.closest("table"), th.cellIndex);
  }, true);
  // ------------------------------------------------------------------ click: sort, mark a row
  document.addEventListener("click", function (e) {
    if (Date.now() - justResized < 250 || e.defaultPrevented) return;
    var th = e.target.closest && e.target.closest("th"), t;
    if (th && (t = th.closest("table")) && info(t) && t.__tk.head === th.parentNode) {
      if (e.target.closest("a,button,input,select,summary")) return;
      var I = t.__tk, col = th.cellIndex, cur = I.sort && I.sort[0] === col ? I.sort[1] : 0;
      sortBy(t, col, cur === 0 ? 1 : cur === 1 ? -1 : 0); return;
    }
    var tr = e.target.closest && e.target.closest("tr");
    if (!tr || e.target.closest("a,button,input,select,summary,details,img,svg")) return;
    t = tr.closest("table"); if (!t) return;
    if (!t.classList.contains("tk-kv") && (!info(t) || t.__tk.rows.indexOf(tr) < 0)) return;
    if (String(window.getSelection && window.getSelection()).length) return;
    tr.classList.toggle("tk-mark");
  });
  // ------------------------------------------------------------------ hide, copy, the menu
  function setHide(t) {
    var I = t.__tk, st = document.getElementById("tk-hide-" + t.dataset.tk);
    if (!st) { st = document.createElement("style"); st.id = "tk-hide-" + t.dataset.tk; document.head.appendChild(st); }
    st.textContent = I.hide.map(function (i) { return 'table[data-tk="' + t.dataset.tk + '"] > * > tr > :nth-child(' + (i + 1) + "){display:none}"; }).join("\n");
    if (I.widths) applyWidths(t); updateBar(t); save(t);
  }
  function copy(t) {
    var I = info(t), lines = [];
    var cols = []; for (var i = 0; i < I.n; i++) if (I.hide.indexOf(i) < 0) cols.push(i);
    var row = function (r) { return cols.map(function (i) { return r.cells[i] ? txt(r.cells[i]).replace(/\t/g, " ") : ""; }).join("\t"); };
    lines.push(row(I.head));
    Array.prototype.forEach.call(t.rows, function (r) { if (I.rows.indexOf(r) >= 0 && r.style.display !== "none") lines.push(row(r)); });
    var s = lines.join("\n"), done = function () { toast("Copied " + (lines.length - 1) + (lines.length === 2 ? " row: paste it" : " rows: paste them") + " into Excel or Prism."); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(s).then(done, function () { copyOld(s); done(); });
    else { copyOld(s); done(); }
  }
  function copyOld(s) { var a = document.createElement("textarea"); a.value = s; document.body.appendChild(a); a.select(); try { document.execCommand("copy"); } catch (e) {} a.remove(); }
  function reset(t) {
    var I = info(t); I.widths = null; I.hide = []; applyWidths(t); setHide(t); sortBy(t, 0, 0);
    Array.prototype.forEach.call(t.querySelectorAll("tr.tk-mark"), function (r) { r.classList.remove("tk-mark"); });
    if (I.find) { I.find.value = ""; filter(t, ""); }
    try { localStorage.removeItem(I.key); } catch (e) {}
  }
  var menu = null;
  function closeMenu() { if (menu) { menu.remove(); menu = null; } }
  document.addEventListener("contextmenu", function (e) {
    var th = e.target.closest && e.target.closest("th"), t = th && th.closest("table");
    if (!t || !info(t) || t.__tk.head !== th.parentNode) return;
    e.preventDefault(); closeMenu();
    var I = t.__tk, col = th.cellIndex, items = [];
    if (!I.spans) items.push(["Sort low to high", function () { sortBy(t, col, 1); }], ["Sort high to low", function () { sortBy(t, col, -1); }],
      ["The order it came in", function () { sortBy(t, col, 0); }], null);
    items.push(["Fit this column to its contents", function () { fit(t, col); }]);
    if (!I.spans) items.push(["Hide this column", function () { I.hide.push(col); setHide(t); }]);
    if (I.hide.length) items.push(["Show all columns (" + I.hide.length + " hidden)", function () { I.hide = []; setHide(t); }]);
    items.push(null, ["Copy the table for Excel", function () { copy(t); }], ["Undo all changes to this table", function () { reset(t); }]);
    menu = document.createElement("div"); menu.className = "tk-menu";
    items.forEach(function (it) {
      if (!it) { menu.appendChild(document.createElement("hr")); return; }
      var b = document.createElement("button"); b.type = "button"; b.textContent = it[0];
      b.onclick = function () { closeMenu(); it[1](); }; menu.appendChild(b);
    });
    document.body.appendChild(menu);
    var r = menu.getBoundingClientRect();
    menu.style.left = Math.min(e.clientX, innerWidth - r.width - 8) + "px"; menu.style.top = Math.min(e.clientY, innerHeight - r.height - 8) + "px";
  });
  document.addEventListener("mousedown", function (e) { if (menu && !menu.contains(e.target)) closeMenu(); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeMenu(); });
  addEventListener("scroll", closeMenu, true);
  var toastT = null;
  function toast(s) {
    var d = document.querySelector(".tk-toast"); if (!d) { d = document.createElement("div"); d.className = "tk-toast"; document.body.appendChild(d); }
    d.textContent = s; clearTimeout(toastT); toastT = setTimeout(function () { d.remove(); }, 2600);
  }
  // ------------------------------------------------------------------ the line above longer tables
  function filter(t, q) {
    var I = t.__tk, words = q.toLowerCase().split(/\s+/).filter(Boolean), n = 0;
    I.rows.forEach(function (r) {
      var ok = !words.length || words.every(function (w) { return (r.__t || (r.__t = txt(r).toLowerCase())).indexOf(w) >= 0; });
      r.style.display = ok ? "" : "none"; if (ok) n++;
    });
    I.shown = n; updateBar(t);
  }
  function updateBar(t) {
    var I = t.__tk; if (!I.count) return;
    var n = I.shown === undefined ? I.rows.length : I.shown;
    I.count.textContent = (n === I.rows.length ? I.rows.length + " rows" : n + " of " + I.rows.length + " rows") +
      (I.hide.length ? " · " + I.hide.length + " column" + (I.hide.length > 1 ? "s" : "") + " hidden" : "");
  }
  function bar(t) {
    var I = t.__tk, b = document.createElement("div"); b.className = "tk-bar";
    var f = document.createElement("input"); f.type = "search"; f.placeholder = "Find in this table…";
    f.title = "Shows only the rows with every word you type"; f.oninput = function () { filter(t, f.value); };
    var c = document.createElement("span"), cp = document.createElement("button"), rs = document.createElement("button"), tip = document.createElement("span");
    cp.type = rs.type = "button"; cp.textContent = "Copy for Excel"; cp.title = "Copies the rows shown, with the columns shown"; cp.onclick = function () { copy(t); };
    rs.textContent = "Undo changes"; rs.title = "Back to the table as it was made: order, widths, hidden columns, marked rows"; rs.onclick = function () { reset(t); };
    tip.className = "tk-tip"; tip.textContent = "Click a heading to sort · drag its edge to resize · right-click for more · click a row to mark it";
    b.append(f, c, cp, rs, tip); I.find = f; I.count = c;
    var anchor = t.parentNode.classList.contains("tk-scroll") ? t.parentNode : t;
    anchor.parentNode.insertBefore(b, anchor); updateBar(t);
  }
  function opaque(c) {  // a pinned first cell needs a solid color: its own, else white (rows scroll under it)
    var m = String(c).match(/rgba?\(([^)]+)\)/); if (!m) return "#fff";
    var p = m[1].split(",").map(parseFloat), a = p.length > 3 ? p[3] : 1;
    if (a >= 1) return c; if (a <= 0) return "#fff";
    return "rgb(" + p.slice(0, 3).map(function (x) { return Math.round(x * a + 255 * (1 - a)); }).join(",") + ")";
  }
  // ------------------------------------------------------------------ setting up the page
  function setup() {
    var saved = {}; try { for (var i = 0; i < localStorage.length; i++) { var k = localStorage.key(i); if (k.indexOf(KEYP) === 0) saved[k] = 1; } } catch (e) {}
    var tables = document.querySelectorAll("table"), idx = 0;
    Array.prototype.forEach.call(tables, function (t) {
      if (t.closest(".tk-off")) return;
      var hr = headRows(t); if (!hr.length || t.rows.length - hr.length < 2) return;
      var I = info(t); I.key = KEYP + (idx++);
      var host = t.parentNode;
      if (host && t.scrollWidth > host.clientWidth + 4 && !host.classList.contains("tk-scroll") && I.rows.length > 1) {
        I.rows.forEach(function (r) { var c = r.cells[0]; if (c) c.style.backgroundColor = opaque(getComputedStyle(c).backgroundColor); });
        var tw = Math.ceil(t.getBoundingClientRect().width);  // keep the table as wide as it was: it scrolls instead
        var w = document.createElement("div"); w.className = "tk-scroll"; host.insertBefore(w, t); w.appendChild(t);
        if (!t.style.minWidth) t.style.minWidth = tw + "px";
      }
      if (I.rows.length >= BAR_ROWS) bar(t);
      if (saved[I.key]) {
        try {
          var s = JSON.parse(localStorage.getItem(I.key));
          if (s && s.s === sig(I)) {
            if (s.w && s.w.length === I.n) { I.widths = s.w; applyWidths(t); }
            if (s.hide && s.hide.length && !I.spans) { I.hide = s.hide; setHide(t); }
            if (s.sort && !I.spans) sortBy(t, s.sort[0], s.sort[1]);
          }
        } catch (e) {}
      }
      Array.prototype.forEach.call(I.head.cells, function (c) {
        if (!c.title) c.title = "Click: sort · drag the right edge: wider or narrower · right-click: more";
      });
    });
  }
  // ------------------------------------------------------------------ pages of measure lists (a trial's report)
  function pageBar() {
    var kv = Array.prototype.filter.call(document.querySelectorAll("table"), function (t) {
      if (t.closest(".tk-off") || headRows(t).length || t.rows.length < 3) return false;
      for (var i = 0; i < t.rows.length; i++) if (t.rows[i].cells.length < 2) return false;
      return true;
    });
    var heads = Array.prototype.filter.call(document.querySelectorAll("h2"), function (h) { return txt(h) && !h.closest(".tk-off"); });
    if (kv.length < 2 && heads.length < 5) return;
    kv.forEach(function (t) { t.classList.add("tk-kv"); });
    var b = document.createElement("div"); b.className = "tk-page";
    if (kv.length >= 2) {
      var f = document.createElement("input"); f.type = "search"; f.placeholder = "Find a measure\u2026";
      f.title = "Shows only the measures with every word you type, in all the lists on this page";
      var n = document.createElement("span");
      f.oninput = function () {
        var words = f.value.toLowerCase().split(/\s+/).filter(Boolean), hit = 0;
        kv.forEach(function (t) {
          var any = false;
          Array.prototype.forEach.call(t.rows, function (r) {
            var ok = !words.length || words.every(function (w) { return (r.__t || (r.__t = txt(r).toLowerCase())).indexOf(w) >= 0; });
            r.style.display = ok ? "" : "none"; if (ok) { any = true; hit++; }
          });
          var card = t.closest(".card"); if (card) card.style.display = any || !words.length ? "" : "none";
        });
        n.textContent = words.length ? hit + " found" : "";
      };
      b.append(f, n);
    }
    if (heads.length >= 3) {
      var sel = document.createElement("select"); sel.title = "Jump to a part of this page";
      var o = document.createElement("option"); o.textContent = "Go to\u2026"; o.value = ""; sel.appendChild(o);
      heads.forEach(function (h, i) { var op = document.createElement("option"); op.value = i; op.textContent = txt(h).slice(0, 60); sel.appendChild(op); });
      sel.onchange = function () { if (sel.value !== "") heads[+sel.value].scrollIntoView({ behavior: "smooth", block: "start" }); sel.value = ""; };
      b.appendChild(sel);
    }
    document.body.appendChild(b);
  }
  function start() { setup(); pageBar(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
"""

BLOCK = f"{START}<style>{_CSS.strip()}</style><script>{_JS.strip()}</script>{END}"


def add(page: str) -> str:
    """The page with the table kit in it, just before </body> (or at the end); an older kit is replaced."""
    page = strip(page)
    i = page.lower().rfind("</body>")
    return page + BLOCK if i < 0 else page[:i] + BLOCK + page[i:]


def strip(page: str) -> str:
    """The page without the table kit."""
    a = page.find(START)
    while a >= 0:
        b = page.find(END, a)
        if b < 0:
            break
        page = page[:a] + page[b + len(END):]
        a = page.find(START)
    return page


def upgrade_file(path: str | Path) -> bool:
    """Put the current table kit into a report page written earlier. True when the page changed."""
    p = Path(path)
    try:
        old = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    if "<table" not in old.lower():
        return False
    new = add(old)
    if new == old:
        return False
    p.write_text(new, encoding="utf-8")
    return True
