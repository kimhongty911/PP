// Car Part Finder: small helpers for the pages. Everything also works without this file
// (then: no photo preview, no crop box, tables instead of charts).
"use strict";
const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";

/* ---------------------------------------------------------------- "working…" on slow forms */
function showWorking(form, note, text) {
  const button = form.querySelector("button[type=submit]"), old = button.textContent, start = Date.now();
  const say = () => { const s = Math.round((Date.now() - start) / 1000); note.textContent = s < 2 ? text : `${text} ${s} s`; };
  button.disabled = true; say();
  const timer = setInterval(say, 1000);
  // back button: the browser may show the old page again, so make it usable
  window.addEventListener("pageshow", () => { clearInterval(timer); button.disabled = false; button.textContent = old; note.textContent = ""; }, { once: true });
}
$("text-form")?.addEventListener("submit", (e) => showWorking(e.target, $("text-working"), "Searching…"));
for (const form of document.querySelectorAll("form[data-working]")) {
  form.addEventListener("submit", () => {
    const note = document.createElement("p"); note.className = "working"; note.setAttribute("role", "status");
    form.append(note); showWorking(form, note, form.dataset.working);
  });
}
for (const form of document.querySelectorAll("form[data-confirm]")) {
  form.addEventListener("submit", (e) => { if (!confirm(form.dataset.confirm)) e.preventDefault(); });
}

/* ---------------------------------------------------------------- photo: preview and crop box */
const input = $("photo");
if (input) {
  const [drop, cropper, stage, preview, box, field] = ["drop", "cropper", "stage", "preview", "cropbox", "crop"].map($);
  const MAX_MB = Number(/up to (\d+) MB/.exec($("photo-hint").textContent)?.[1] || 10);
  let crop = null, drag = null;                                // crop: {x, y, w, h}, each from 0 to 1

  const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
  function drawBox() {
    box.hidden = !crop; $("crop-clear").hidden = !crop; $("crop-add").hidden = Boolean(crop);
    stage.classList.toggle("cropping", Boolean(crop));
    field.value = crop ? [crop.x, crop.y, crop.w, crop.h].map((v) => v.toFixed(4)).join(",") : "";
    $("crop-text").textContent = crop ? "We search only what is in the box. Drag it, or pull the round corner."
      : "Other things in the photo? Draw a box around the part with your finger or mouse.";
    if (crop) for (const [css, v] of [["left", crop.x], ["top", crop.y], ["width", crop.w], ["height", crop.h]]) box.style[css] = `${100 * v}%`;
  }
  function problem(text) {
    let p = $("photo-problem");
    if (!p) { p = document.createElement("p"); p.id = "photo-problem"; p.className = "alert critical"; p.setAttribute("role", "alert"); drop.before(p); }
    p.textContent = text; p.hidden = !text;
  }
  function choose() {
    const file = input.files[0];
    problem("");
    if (!file) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) { input.value = ""; return problem("Please choose a JPG, PNG or WebP photo."); }
    if (file.size > MAX_MB * 1024 * 1024) { input.value = ""; return problem(`This photo is too big. The limit is ${MAX_MB} MB.`); }
    URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(file);
    crop = null; drawBox();
    drop.hidden = true; cropper.hidden = false;
  }
  input.addEventListener("change", choose);
  $("photo-change").addEventListener("click", () => { cropper.hidden = true; drop.hidden = false; input.value = ""; crop = null; drawBox(); input.focus(); input.click(); });
  $("crop-add").addEventListener("click", () => { crop = { x: .2, y: .2, w: .6, h: .6 }; drawBox(); box.focus(); });
  $("crop-clear").addEventListener("click", () => { crop = null; drawBox(); $("crop-add").focus(); });

  // drag and drop, and paste, on a computer
  for (const name of ["dragenter", "dragover"]) drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.add("over"); });
  for (const name of ["dragleave", "drop"]) drop.addEventListener(name, () => drop.classList.remove("over"));
  function take(files, e) { if (files?.length) { e.preventDefault(); input.files = files; choose(); } }
  drop.addEventListener("drop", (e) => take(e.dataTransfer.files, e));
  document.addEventListener("paste", (e) => { if (!cropper.hidden || e.target.matches("input[type=search]")) return; take(e.clipboardData?.files, e); });

  // the box: draw a new one, move it, or pull its corner (mouse, finger and pen)
  const at = (e) => { const r = stage.getBoundingClientRect(); return { x: clamp((e.clientX - r.left) / r.width, 0, 1), y: clamp((e.clientY - r.top) / r.height, 0, 1), px: 1 / r.width, py: 1 / r.height }; };
  stage.addEventListener("pointerdown", (e) => {
    if (e.button) return;
    const p = at(e);
    if (crop) {
      const corner = Math.abs(p.x - crop.x - crop.w) < 24 * p.px && Math.abs(p.y - crop.y - crop.h) < 24 * p.py;
      const inside = p.x >= crop.x && p.x <= crop.x + crop.w && p.y >= crop.y && p.y <= crop.y + crop.h;
      drag = corner ? { mode: "size" } : inside ? { mode: "move", dx: p.x - crop.x, dy: p.y - crop.y } : { mode: "new", from: p, old: crop };
    } else drag = { mode: "new", from: p, old: null };
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const p = at(e);
    if (drag.mode === "move") { crop.x = clamp(p.x - drag.dx, 0, 1 - crop.w); crop.y = clamp(p.y - drag.dy, 0, 1 - crop.h); }
    else if (drag.mode === "size") { crop.w = clamp(p.x - crop.x, .05, 1 - crop.x); crop.h = clamp(p.y - crop.y, .05, 1 - crop.y); }
    else crop = { x: Math.min(p.x, drag.from.x), y: Math.min(p.y, drag.from.y), w: Math.abs(p.x - drag.from.x), h: Math.abs(p.y - drag.from.y) };
    drawBox();
  });
  const drop_box = () => { if (drag?.mode === "new" && crop && (crop.w < .05 || crop.h < .05)) { crop = drag.old; drawBox(); } drag = null; };
  stage.addEventListener("pointerup", drop_box);
  stage.addEventListener("pointercancel", () => { if (drag?.mode === "new") { crop = drag.old; drawBox(); } drag = null; });
  box.addEventListener("keydown", (e) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!step || !crop) return;
    e.preventDefault();
    const [dx, dy] = step.map((v) => v * .02);
    if (e.shiftKey) { crop.w = clamp(crop.w + dx, .05, 1 - crop.x); crop.h = clamp(crop.h + dy, .05, 1 - crop.y); }
    else { crop.x = clamp(crop.x + dx, 0, 1 - crop.w); crop.y = clamp(crop.y + dy, 0, 1 - crop.h); }
    drawBox();
  });

  // the server does not keep the photo, so this tab remembers a small copy for the answer page
  $("photo-form").addEventListener("submit", (e) => {
    try {
      const scale = Math.min(1, 480 / Math.max(preview.naturalWidth, preview.naturalHeight)), c = document.createElement("canvas");
      c.width = Math.round(preview.naturalWidth * scale); c.height = Math.round(preview.naturalHeight * scale);
      const g = c.getContext("2d"); g.drawImage(preview, 0, 0, c.width, c.height);
      if (crop) { g.strokeStyle = "#f2a93b"; g.lineWidth = 4; g.strokeRect(crop.x * c.width, crop.y * c.height, crop.w * c.width, crop.h * c.height); }
      sessionStorage.setItem("photo:new", c.toDataURL("image/jpeg", .8));
    } catch { /* private mode or no preview: the answer page works without it */ }
    showWorking(e.target, $("photo-working"), "Looking at the photo and reading the label…");
  });
  if (input.files.length) choose();                            // the browser kept the file after "back"
}

const mine = $("my-photo");
if (mine) {
  try {
    const key = `photo:${mine.dataset.search}`, fresh = sessionStorage.getItem("photo:new");
    if (fresh && !sessionStorage.getItem(key)) {
      for (const old of Object.keys(sessionStorage)) if (old.startsWith("photo:")) sessionStorage.removeItem(old);
      sessionStorage.setItem(key, fresh);
    }
    const src = sessionStorage.getItem(key);
    if (src) { mine.querySelector("img").src = src; mine.hidden = false; }
    if (src && mine.dataset.box) {                             // the part that YOLOv8 found
      const [x, y, w, h] = mine.dataset.box.split(",").map(Number), box = document.createElement("div");
      box.className = "found-box";
      Object.assign(box.style, { left: `${100 * x}%`, top: `${100 * y}%`, width: `${100 * w}%`, height: `${100 * h}%` });
      mine.append(box);
    }
  } catch { /* no storage: no picture */ }
}

/* ---------------------------------------------------------------- live alerts for the staff */
if (document.body.dataset.staff !== undefined) {
  setInterval(async () => {
    if (document.hidden) return;
    try {
      const r = await fetch("/staff/alerts.json", { headers: { Accept: "application/json" } });
      if (!r.ok) return;
      const rows = (await r.json()).map((a) => {
        const p = document.createElement("p"), b = document.createElement("strong");
        p.className = `alert ${a.level === "critical" ? "critical" : "warning"}`;
        b.textContent = a.level === "critical" ? "Problem:" : "Warning:"; p.append(b, ` ${a.message}`);
        return p;
      });
      const old = $("alerts"), same = [...old.children].map((x) => x.textContent).join() === rows.map((x) => x.textContent).join();
      if (!same) old.replaceChildren(...rows);                 // only on a change, so screen readers do not repeat it
    } catch { /* the server restarts: ask again next time */ }
  }, 15000);
}

/* ---------------------------------------------------------------- charts from the tables */
function el(name, attrs = {}, text = "") {
  const e = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== "") e.textContent = text;
  return e;
}
const roundTop = (x, y, w, h, r) => { r = Math.min(r, w / 2, h); return `M${x} ${y + h}v${-(h - r)}q0 ${-r} ${r} ${-r}h${w - 2 * r}q${r} 0 ${r} ${r}v${h - r}z`; };
const roundRight = (x, y, w, h, r) => { r = Math.min(r, h / 2, w); return `M${x} ${y}h${w - r}q${r} 0 ${r} ${r}v${h - 2 * r}q0 ${r} ${-r} ${r}h${-(w - r)}z`; };
function niceStep(max, ticks = 4) {
  const raw = Math.max(max, 1) / ticks, p = 10 ** Math.floor(Math.log10(raw));
  return Math.max(1, [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw));
}
function readTable(figure) {
  const [head, ...rows] = [...figure.querySelectorAll("tr")].map((tr) => [...tr.children].map((c) => c.textContent.trim()));
  return { names: head.slice(1), rows: rows.map(([label, ...v]) => ({ label, values: v.map(Number) })) };
}
function hover(figure, svg, target, lines) {
  let tip = figure.querySelector(".tooltip");
  if (!tip) { tip = document.createElement("div"); tip.className = "tooltip"; tip.hidden = true; figure.append(tip); }
  const show = () => {
    tip.textContent = lines.join("\n"); tip.hidden = false;
    const f = figure.getBoundingClientRect(), r = target.getBoundingClientRect();
    tip.style.left = `${clampNumber(r.left - f.left + r.width / 2 - tip.offsetWidth / 2, 4, f.width - tip.offsetWidth - 4)}px`;
    tip.style.top = `${Math.max(4, r.top - f.top - tip.offsetHeight + 14)}px`;
  };
  target.addEventListener("pointerenter", show);
  target.addEventListener("pointerdown", show);
  target.addEventListener("pointerleave", () => { tip.hidden = true; });
}
const clampNumber = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

function columns(figure, plot, data) {
  const W = plot.clientWidth, H = 230, left = 34, bottom = 26, top = 10, n = data.rows.length;
  const totals = data.rows.map((r) => r.values.reduce((a, b) => a + b, 0)), step = niceStep(Math.max(...totals));
  const max = Math.max(step, Math.ceil(Math.max(...totals) / step) * step), y = (v) => top + (H - top - bottom) * (1 - v / max);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": `${figure.querySelector("h2").textContent}. The numbers are in the table below.` });
  for (let v = 0; v <= max; v += step) {
    svg.append(el("line", { x1: left, x2: W, y1: y(v), y2: y(v), class: v ? "grid" : "base" }), el("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, v));
  }
  const slot = (W - left) / n, w = clampNumber(slot * .62, 2, 24), every = Math.ceil(n / Math.max(2, Math.floor((W - left) / 70)));
  data.rows.forEach((r, i) => {
    const x = left + slot * i + (slot - w) / 2;
    let base = 0;
    r.values.forEach((v, k) => {
      if (!v) return;
      const last = r.values.slice(k + 1).every((u) => !u), gap = base ? 2 : 0;
      const y1 = y(base + v), h = Math.max(1, y(base) - y1 - gap);
      svg.append(last ? el("path", { d: roundTop(x, y1, w, h, 4), class: `s${k + 1}` }) : el("rect", { x, y: y1, width: w, height: h, class: `s${k + 1}` }));
      base += v;
    });
    if ((n - 1 - i) % every === 0) {
      const day = new Date(`${r.label}T00:00`).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
      svg.append(el("text", { x: Math.min(x + w / 2, W - 20), y: H - 7, "text-anchor": "middle" }, day));
    }
    const hit = el("rect", { x: left + slot * i, y: top, width: slot, height: H - top - bottom, class: "hit" });
    svg.append(hit);
    hover(figure, svg, hit, [r.label, ...r.values.map((v, k) => `${data.names[k]}: ${v}`)]);
  });
  const legend = document.createElement("ul"); legend.className = "legend";
  data.names.forEach((name, k) => {
    const li = document.createElement("li"), key = el("svg", { viewBox: "0 0 12 12", "aria-hidden": "true" });
    key.append(el("rect", { width: 12, height: 12, rx: 3, class: `s${k + 1}` })); li.append(key, name); legend.append(li);
  });
  plot.replaceChildren(legend, svg);
}

function bars(figure, plot, data) {
  const W = plot.clientWidth, rowH = 34, max = Math.max(...data.rows.map((r) => r.values[0]), 1), total = data.rows.reduce((a, r) => a + r.values[0], 0);
  const probe = el("svg"); plot.replaceChildren(probe);        // measure the labels first
  const width = (t) => { const e = el("text", {}, t); probe.append(e); return e.getComputedTextLength(); };
  const left = Math.min(W * .55, Math.max(...data.rows.map((r) => width(r.label))) + 12), right = 44;
  const svg = el("svg", { viewBox: `0 0 ${W} ${rowH * data.rows.length}`, height: rowH * data.rows.length, role: "img", "aria-label": `${figure.querySelector("h2").textContent}. The numbers are in the table below.` });
  data.rows.forEach((r, i) => {
    const w = Math.max(2, (W - left - right) * r.values[0] / max), y = rowH * i + 8;
    let label = r.label;
    while (label.length > 6 && width(label === r.label ? label : `${label}…`) > left - 12) label = label.slice(0, -1);
    svg.append(el("text", { x: 0, y: y + 13 }, label === r.label ? label : `${label.trim()}…`), el("path", { d: roundRight(left, y, w, 18, 4), class: "s1" }),
      el("text", { x: left + w + 8, y: y + 13, class: "value" }, r.values[0]));
    const hit = el("rect", { x: 0, y: rowH * i, width: W, height: rowH, class: "hit" });
    svg.append(hit);
    hover(figure, svg, hit, [r.label, `${r.values[0]} searches, ${Math.round(100 * r.values[0] / total)}%`]);
  });
  plot.replaceChildren(svg);
}

const figures = [...document.querySelectorAll(".chart")].map((f) => ({ f, plot: f.querySelector(".plot"), data: readTable(f), width: 0 }));
function drawCharts() {
  for (const c of figures) {
    if (!c.data.rows.length || c.plot.clientWidth === c.width) continue;
    c.width = c.plot.clientWidth;
    ({ columns, bars })[c.f.dataset.chart](c.f, c.plot, c.data);
  }
}
if (figures.length) {
  document.fonts.ready.then(drawCharts);
  new ResizeObserver(() => requestAnimationFrame(drawCharts)).observe(document.body);
}
