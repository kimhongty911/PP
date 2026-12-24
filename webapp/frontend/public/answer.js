// Turns one answer of the AI into words and pictures: what was found, how sure it is, and why.
import { el } from './dom.js';

const TYPE_NAMES = { CARBERATOR: 'Carburetor', HEADLIGHTS: 'Headlight', TAILLIGHTS: 'Taillight', 'GAS CAP': 'Fuel cap' };
export const typeName = (code) => TYPE_NAMES[code] ?? code.charAt(0) + code.slice(1).toLowerCase();
const key = (text) => text.toUpperCase().replace(/[^A-Z0-9]/g, '');

// { kind: 'photo', src } or { kind: 'text', text }  ->  the picture or the words of the question
// found: what YOLOv8 found in the photo; its box is drawn when only this part was searched
function asked(question, found) {
  if (question.kind !== 'photo') return el('div', { class: 'asked' }, el('q', {}, question.text));
  const photo = el('span', { class: 'photo' }, el('img', { src: question.src, alt: 'The photo of this question' }));
  if (found?.used) {
    const box = el('i', { class: 'box' });
    const [left, top, width, height] = found.box.map((v) => `${v * 100}%`);
    Object.assign(box.style, { left, top, width, height });
    photo.append(box);
  }
  return el('div', { class: 'asked' }, photo);
}

function verdict(question, look, kind, title, text, extra, found) {
  return el('div', { class: `verdict ${look}` }, asked(question, found),
    el('div', {}, el('p', { class: 'kind' }, kind), el('h2', {}, title), el('p', { class: 'said' }, text), extra));
}

// One line for the page "Test": what the AI said, and how sure it is
export function shortAnswer(a) {
  if (a.status !== 'MATCH') return 'No match';
  if (a.route.includes('part number')) return a.parts[0]?.part_number ?? typeName(a.part_type);
  return `${typeName(a.part_type)}${a.score === null || a.route === 'part name' ? '' : ` (${a.score.toFixed(3)})`}`;
}

export function working(question) {
  return [verdict(question, '', 'One moment', 'Searching …', 'The AI looks at your question.')];
}

export function problem(question, message) {
  return [verdict(question, 'problem', 'This did not work', 'No answer yet', message)];
}

function words(question, a) {
  const photo = question.kind === 'photo';
  const first = a.parts[0]?.part_number;
  if (a.status !== 'MATCH') {
    const why = photo ? 'No part in the catalogue looks enough like this photo.' : 'Nothing in the catalogue fits these words well enough.';
    const next = photo ? 'Take a new photo of one part, or of its label.' : 'Try the part number, or a photo of the part.';
    return ['', 'No match', 'We do not guess', `${why} ${next}`];
  }
  const type = typeName(a.part_type);
  if (a.route.startsWith('close')) return ['maybe', 'Did you mean this one?', first ?? type, 'No part has exactly this number. This one differs by one character. Please compare it with your part.'];
  if (a.route === 'exact part number') {
    const text = `${photo ? 'We read this number in the photo.' : 'This number is in the catalogue.'} Type of part: ${type.toLowerCase()}.`;
    return [a.needs_check ? 'maybe' : 'yes', a.needs_check ? 'Exact part number, please check' : 'Exact part number', first ?? type, text];
  }
  if (a.route === 'image, not sure') return ['maybe', 'Probably', type, `${a.found_part?.used ? 'We searched only the part in the box. ' : ''}We are not fully sure. Please compare your part with the pictures below.`];
  if (a.route === 'label words + image') return ['maybe', 'Probably', type, 'The look alone is not enough, but the words on the label mean the same. Please compare your part with the pictures below.'];
  return ['yes', photo ? 'Looks like' : 'Part type', type, `This is the type of part. ${photo ? 'A photo of the label' : 'The number on the old part'} gives the exact one.`];
}

// ---- the evidence, strongest first
function step(name, state, detail, look = '') {
  const item = el('li', { class: look }, el('div', { class: 'name' }, name, el('span', { class: 'state' }, state)), el('div', {}, detail));
  if (look === 'decided') item.setAttribute('aria-current', 'step');
  return item;
}

function looks(a) {
  const list = el('dl', { class: 'look' });
  for (const c of a.candidates.slice(0, 3)) {
    const fill = el('i'); const limit = el('b'); // the widths are set by script: inline styles are not allowed on this page
    fill.style.width = `${Math.max(0, c.similarity) * 100}%`;
    limit.style.left = `${a.limit * 100}%`;
    list.append(el('dt', {}, typeName(c.part_type)),
      el('dd', { class: c.similarity >= a.limit ? 'gauge enough' : 'gauge', 'aria-hidden': 'true' }, fill, limit),
      el('dd', { class: 'value' }, c.similarity.toFixed(3)));
  }
  return [list, el('p', {}, `The line is the limit: an answer needs ${a.limit.toFixed(3)} or more.`)];
}

// The four steps of the workflow. The two branches of step 2 search side by side.
function photoSteps(a) {
  const byNumber = a.route.includes('part number'); const byLook = a.route.startsWith('image');
  const both = a.route === 'label words + image';
  const known = new Set((byNumber ? a.parts.slice(0, 1) : []).map((p) => key(p.part_number)));
  const texts = [...new Set(a.label_text)];
  const isHit = (t) => [...known].some((k) => key(t).includes(k));
  const clear = (t) => /^[ -~]{4,}$/.test(t); // the reader also returns single signs that it could hardly see
  const shown = [...texts.filter(isHit), ...texts.filter((t) => !isHit(t) && clear(t))].slice(0, 7);
  const label = texts.length && !shown.length ? 'PaddleOCR could not read any clear text in this photo.' : texts.length
    ? el('div', {}, ...shown.map((t) => el('span', { class: isHit(t) ? 'read hit' : 'read' }, t)), texts.length > shown.length ? `and ${texts.length - shown.length} more` : null)
    : 'PaddleOCR found no text in this photo.';
  const pictures = el('div', {}, ...looks(a));
  const meaning = a.label_meaning && !byNumber
    ? el('p', { class: 'mean' }, `BGE-M3: the words are closest to “${typeName(a.label_meaning.part_type).toLowerCase()}” (${a.label_meaning.similarity.toFixed(3)}).`) : null;
  const f = a.found_part;
  const part = !f ? 'YOLOv8 found no light, mirror or wheel, so the whole photo is searched.'
    : f.used ? `YOLOv8 found this: ${typeName(f.part_type).toLowerCase()}, ${Math.round(100 * f.confidence)}% sure. Only this part is searched.`
      : `YOLOv8 found this: ${typeName(f.part_type).toLowerCase()}. But the whole photo gives the clearer view, so it is searched.`;
  const end = a.status !== 'MATCH' ? 'No branch is sure enough, so there is no answer.'
    : byNumber ? 'A part number that was read is the strongest evidence.'
      : `The ${typeName(a.part_type).toLowerCase()} parts are put in order: the closest photo${a.label_meaning ? ' and text come' : ' comes'} first.`;
  return [
    step('Find the part', f?.used ? 'Cut out by YOLOv8' : 'Whole photo', part),
    step('Image branch: the look', byLook ? 'This decided' : both ? 'Decided together' : byNumber ? 'Checked too' : 'Below the limit', pictures, byLook || both ? 'decided' : ''),
    step('Text branch: the label', byNumber ? 'This decided' : both ? 'Decided together' : 'No part number found', el('div', {}, label, meaning), byNumber || both ? 'decided' : ''),
    step('Combine and rank', a.status === 'MATCH' ? 'Answer' : 'No match', end),
  ];
}

function textSteps(a) {
  const decided = a.route.includes('part number') ? 0 : a.route === 'part name' ? 1 : a.route.startsWith('meaning') ? 2 : 3;
  const state = (i) => (i === decided ? 'This decided' : i < decided ? 'Nothing found' : 'Not needed');
  const look = (i) => (i === decided ? 'decided' : i > decided ? 'skipped' : '');
  const score = a.score !== null && a.limit !== null && decided >= 2 ? ` The best part reached ${a.score.toFixed(3)}. An answer needs ${a.limit.toFixed(3)}.` : '';
  return [
    step('Part number', state(0), a.route.startsWith('close') ? 'One character is different from a real number.' : '1,892 part numbers of the catalogue.', look(0)),
    step('Name of a part', state(1), '280 known names in English and French.', look(1)),
    step('Meaning of the words', decided === 3 ? 'Below the limit' : state(2), `The description of every part.${score}`, look(2)),
  ];
}

function why(question, a) {
  return el('div', { class: 'why' }, el('h3', {}, 'Why this answer'), el('ol', { class: 'steps' }, ...(question.kind === 'photo' ? photoSteps(a) : textSteps(a))));
}

function card(p) {
  const price = p.price_usd === null ? 'No price' : p.price_usd.toLocaleString('en-US', { style: 'currency', currency: 'USD' });
  return el('li', {}, el('img', { src: `/api/parts/${p.part_id}/photo`, alt: '', loading: 'lazy' }),
    el('div', {}, el('p', { class: 'number' }, p.part_number), el('p', { class: 'name', title: p.name }, p.name), el('p', { class: 'price' }, price)));
}

function found(question, a) {
  const parts = a.route.includes('part number') ? a.parts.slice(0, 1) : a.parts.slice(0, 3);
  if (!parts.length) return null;
  const title = a.route.includes('part number') ? 'In the catalogue' : `${question.kind === 'photo' ? 'Closest' : 'Most popular'} in the catalogue: ${typeName(a.part_type).toLowerCase()}`;
  return el('div', { class: 'found' }, el('h3', {}, title), el('ul', { class: 'cards' }, ...parts.map(card)));
}

export function answer(question, a) {
  const time = el('p', { class: 'time' }, `Answered in ${a.duration_ms < 100 ? 'less than 0.1' : (a.duration_ms / 1000).toFixed(1)} seconds on this computer`);
  return [verdict(question, ...words(question, a), time, a.found_part), found(question, a), why(question, a)].filter(Boolean);
}

export function start() {
  return [
    el('div', { class: 'idle' }, el('h2', {}, 'Choose a demo, or ask your own question'), el('p', {}, 'The answer comes here, with the reason for it.')),
    el('div', { class: 'why' }, el('h3', {}, 'What happens with a photo'),
      el('ol', { class: 'steps' },
        step('Find the part', 'YOLOv8', 'Finds a light, a mirror or a wheel in a big photo and cuts it out.'),
        step('Image branch', 'CLIP and FAISS', 'Compares the look with 8,739 known photos of 50 part types.'),
        step('Text branch', 'PaddleOCR, BGE-M3 and FAISS', 'Reads the label: a part number, or words and their meaning.'),
        step('Combine and rank', 'Part number, part type or “No match”', 'A number that was read wins. When nothing is safe enough, the system says so.'))),
  ];
}
