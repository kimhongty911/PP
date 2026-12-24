// The charts. All numbers come from data/results.json, which code/scripts/28_webapp_charts.py makes from the result files.
import { $, el, svg, table } from './dom.js';

const PAD = { left: 34, right: 12, top: 26, bottom: 30 };
const pct = (x) => `${x.toFixed(1)}%`;

// Draws again when the width changes, so the text keeps its size on every screen.
function responsive(box, height, draw) {
  let last = 0;
  const redraw = () => {
    const width = Math.round(box.clientWidth);
    if (!width || width === last) return;
    last = width;
    const picture = svg('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img' });
    box.querySelector('svg')?.remove();
    box.prepend(picture);
    draw(picture, width, height);
  };
  new ResizeObserver(redraw).observe(box);
  redraw();
}

function tooltip(box) {
  const tip = el('div', { class: 'tip', hidden: true });
  box.append(tip);
  return {
    show(x, y, text) {
      tip.textContent = text;
      tip.hidden = false;
      const half = tip.offsetWidth / 2;
      tip.style.left = `${Math.min(Math.max(x, half), box.clientWidth - half)}px`;
      tip.style.top = `${y}px`;
    },
    hide() { tip.hidden = true; },
  };
}

function yAxis(picture, width, y, ticks, unit = '') {
  for (const t of ticks) {
    picture.append(svg('line', { class: t ? 'grid' : 'axis', x1: PAD.left, x2: width - PAD.right, y1: y(t), y2: y(t) }),
      svg('text', { x: PAD.left - 7, y: y(t) + 5, 'text-anchor': 'end' }, t + unit));
  }
}

export function copies(data) {
  const kept = data.photos - data.copies;
  $('copies-text').textContent = `${data.copies} of the ${data.photos} public test photos are almost the same as a training photo. We removed them and kept ${kept}.`;
  const box = $('copies-chart'); const tip = tooltip(box);
  const bins = data.bins.filter((b) => b.photos); const from = bins[0].from; const to = data.bins.at(-1).to;
  const range = (b) => `${b.from.toFixed(2)} to ${b.to.toFixed(2)}`;
  responsive(box, 290, (picture, width, height) => {
    picture.setAttribute('aria-label', `Histogram. ${kept} photos are kept, ${data.copies} near copies are removed.`);
    const x = (v) => PAD.left + ((v - from) / (to - from)) * (width - PAD.left - PAD.right);
    const y = (v) => height - PAD.bottom - (v / 40) * (height - PAD.top - PAD.bottom);
    yAxis(picture, width, y, [0, 10, 20, 30, 40]);
    for (const b of bins) {
      const bar = svg('rect', { class: b.copy ? 'fill-removed' : 'fill-right', x: x(b.from) + 1, width: x(b.to) - x(b.from) - 2, y: y(b.photos), height: y(0) - y(b.photos), rx: 2 });
      const hit = svg('rect', { fill: 'transparent', x: x(b.from), width: x(b.to) - x(b.from), y: PAD.top, height: y(0) - PAD.top });
      hit.addEventListener('pointerenter', () => tip.show((x(b.from) + x(b.to)) / 2, y(b.photos), `${b.photos} photos, similarity ${range(b)}`));
      hit.addEventListener('pointerleave', tip.hide);
      picture.append(bar, hit);
    }
    const cut = x(data.line);
    picture.append(svg('line', { class: 'cut', x1: cut, x2: cut, y1: 4, y2: y(0) }),
      svg('text', { class: 'strong', x: cut - 8, y: 16, 'text-anchor': 'end' }, `${kept} kept`), svg('text', { class: 'strong', x: cut + 8, y: 16 }, `${data.copies} removed`));
    for (const t of [0.8, 0.85, 0.9, 0.95, 1]) picture.append(svg('text', { x: x(Math.max(t, from)), y: height - 8, 'text-anchor': t === 1 ? 'end' : 'middle' }, t.toFixed(2)));
  });
  $('copies-table').append(table(['Similarity', 'Photos', 'What we did'], bins.map((b) => [range(b), b.photos, b.copy ? 'removed' : 'kept'])));
}

export function limitExplorer(curve, limits) {
  const LINES = [['right', 'right'], ['wrong', 'wrong'], ['false_answers', 'missing']];
  const slider = $('limit'); const box = $('limit-chart');
  let move = () => {};
  const at = (limit) => curve.reduce((best, p) => (Math.abs(p.limit - limit) < Math.abs(best.limit - limit) ? p : best));
  const presets = [[0.4, 'Very low: 0.400'], [limits.lower, `“Probably”: ${limits.lower.toFixed(3)}`], [limits.strict, `“Looks like”: ${limits.strict.toFixed(3)}`]]
    .map(([value, name]) => el('button', { type: 'button', value: String(value), onclick: () => set(value) }, name));
  $('presets').append(...presets);

  function set(value) {
    const p = at(value);
    slider.value = p.limit;
    slider.setAttribute('aria-valuetext', `Limit ${p.limit.toFixed(3)}`);
    const count = (v) => (v > 0 && v < 1 ? '<1' : String(Math.round(v)));
    const row = (v, text) => [el('b', {}, count(v)), el('span', {}, text)];
    $('readout').replaceChildren(el('p', { class: 'now' }, `Limit ${p.limit.toFixed(3)}`),
      el('div', { class: 'group' }, ...row(p.right, 'get the right part type'), ...row(p.wrong, 'get a wrong one'), ...row(p.none, 'get no answer')),
      el('div', { class: 'group other' }, ...row(p.false_answers, 'of 100 photos still get an answer when the shop does not have the part')));
    for (const b of presets) b.setAttribute('aria-pressed', String(Math.abs(Number(b.value) - p.limit) < 0.001));
    move(p);
  }

  responsive(box, 320, (picture, width, height) => {
    picture.setAttribute('aria-label', 'Line chart. A higher limit gives fewer wrong answers, but also fewer right ones.');
    const low = curve[0].limit; const high = curve.at(-1).limit;
    const x = (v) => PAD.left + ((v - low) / (high - low)) * (width - PAD.left - PAD.right);
    const y = (v) => height - PAD.bottom - (v / 100) * (height - PAD.top - PAD.bottom);
    yAxis(picture, width, y, [0, 25, 50, 75, 100]);
    picture.append(svg('text', { x: 0, y: 12 }, 'Photos in %'));
    for (const t of [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) picture.append(svg('text', { x: x(t), y: height - 8, 'text-anchor': 'middle' }, t.toFixed(1)));
    for (const [name, look] of LINES) picture.append(svg('path', { class: `line ${look}`, d: curve.map((p, i) => `${i ? 'L' : 'M'}${x(p.limit).toFixed(1)} ${y(p[name]).toFixed(1)}`).join('') }));
    const cut = svg('line', { class: 'cut', y1: PAD.top - 6, y2: y(0) });
    const dots = LINES.map(([name, look]) => [name, svg('circle', { class: `dot ${look}`, r: 6 })]);
    picture.append(cut, ...dots.map(([, dot]) => dot));
    move = (p) => {
      cut.setAttribute('x1', x(p.limit)); cut.setAttribute('x2', x(p.limit));
      for (const [name, dot] of dots) { dot.setAttribute('cx', x(p.limit)); dot.setAttribute('cy', y(p[name])); }
    };
    const drag = (e) => { if (e.buttons || e.type === 'pointerdown') { const r = picture.getBoundingClientRect(); set(low + ((e.clientX - r.left - PAD.left) / (width - PAD.left - PAD.right)) * (high - low)); } };
    picture.addEventListener('pointerdown', drag); picture.addEventListener('pointermove', drag);
    move(at(Number(slider.value)));
  });
  slider.addEventListener('input', () => set(Number(slider.value)));
  set(limits.lower);
}

export function beforeAndAfter(data) {
  const names = { number: 'exact part number', right: 'right part type', wrong: 'wrong answer', none: 'no answer' };
  const row = (label, b) => {
    const parts = Object.keys(names).filter((k) => b[k] > 0);
    const bar = el('div', { class: 'bar', role: 'img', 'aria-label': `${label}: ${parts.map((k) => `${names[k]} ${pct(b[k])}`).join(', ')}` });
    for (const k of parts) {
      const piece = el('span', { class: b[k] < 15 ? `${k} small` : k, title: `${names[k]}: ${pct(b[k])}` }, b[k] >= 4 ? pct(b[k]) : '');
      piece.style.flex = `${b[k]} 1 0`;
      bar.append(piece);
    }
    const small = parts.filter((k) => b[k] < 15); // too narrow for a number on a phone
    return el('div', { class: 'bar-row' }, el('span', {}, label), bar,
      small.length ? el('span', { class: 'bar-values', 'aria-hidden': 'true' }, small.map((k) => `${names[k]} ${pct(b[k])}`).join(', ')) : null);
  };
  const block = (title, d) => el('div', {}, el('h3', {}, title), row('Existing pipeline', d.before), row('Our system', d.after));
  $('bars').append(block(`${data.clean.photos} clean photos, with our strict limit`, data.clean), block(`${data.phone.photos} phone photos from real customers`, data.phone));
  const { clean, phone, readable_number: readable } = data;
  const t = table(['Measure', 'Existing pipeline', 'Our system'], [
    ['Clean photos: the right part type is first in the list', pct(clean.first_before), pct(clean.first_after)],
    ['Clean photos, strict limit: answer for a part the shop does not have', pct(clean.before.false_answers), pct(clean.after.false_answers)],
    ['Phone photos: wrong answers', pct(phone.before.wrong), pct(phone.after.wrong)],
    ['Phone photos: answer for a part the shop does not have (our goal: 10 to 12%)', pct(phone.before.false_answers), pct(phone.after.false_answers)],
    [`Phone photos with a readable part number (${readable.photos}): exact part found`, pct(readable.before), pct(readable.after)],
  ]);
  for (const r of t.tBodies[0].rows) r.cells[2].className = 'after';
  $('numbers').replaceWith(Object.assign(t, { id: 'numbers', className: 'numbers' }));
}

export function workflow({ street, label }) {
  $('workflow-text').textContent = `What the new steps bring: on ${street.photos} street photos of cars, the YOLOv8 step raises the right answers from `
    + `${street.before} to ${street.after}. On phone photos with a label, the customer's own part is on the answer page in `
    + `${pct(label.after)} of the searches instead of ${pct(label.before)}, because the words on the label are used and the closest parts come first.`;
}
