// Page "Test": asks many questions with a known answer, one after the other, and counts.
import { shortAnswer, typeName } from './answer.js';
import { ai, getJson, whenReady } from './api.js';
import { photoOf } from './demo.js';
import { $, el } from './dom.js';

const COUNTS = [5, 10, 20, 50];
const VERDICTS = { right: ['✓', 'Right'], wrong: ['✕', 'Wrong'], none: ['–', 'No answer'] };
let running = 0; // the number of the current test, 0 = none
let tests = 0;
let study = '';

const expected = (e) => (e.no_match ? 'No match' : e.part_number ?? typeName(e.part_type));
const what = () => $('test-form').elements.what.value;

function shuffled(list) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function tile(c) {
  const picture = c.kind === 'photo' ? el('img', { src: photoOf(c.id), alt: '', loading: 'lazy' }) : el('q', {}, c.text);
  const verdict = el('p', { class: 'verdict-line' }, 'Searching …');
  const said = el('dd', {}, '…');
  const button = el('button', { type: 'button', disabled: true }, el('span', { class: 'picture' }, picture), verdict,
    el('dl', {}, el('dt', {}, 'Right answer'), el('dd', {}, expected(c.expect)), el('dt', {}, 'The AI says'), said));
  const item = el('li', { class: 'waiting' }, button);
  return {
    item,
    done({ answer, verdict: v }, open) {
      const [sign, word] = VERDICTS[v];
      item.className = v;
      verdict.replaceChildren(el('span', { 'aria-hidden': 'true' }, sign), word);
      said.textContent = shortAnswer(answer);
      Object.assign(button, { disabled: false, title: 'Show why', onclick: () => open(c, answer) });
    },
    failed(message) { item.className = 'wrong'; verdict.textContent = message; },
  };
}

function score(got, total, seconds, finished) {
  const n = got.right + got.wrong + got.none;
  $('score').hidden = false;
  $('score-now').textContent = finished ? `${got.right} of ${n} right` : `Question ${Math.min(n + 1, total)} of ${total}: ${got.right} right so far`;
  for (const bar of $('score-bar').children) bar.style.width = `${(100 * got[bar.className]) / total}%`;
  $('score-text').textContent = `${got.right} right, ${got.wrong} wrong, ${got.none} without an answer.${n ? ` ${(seconds / n).toFixed(1)} seconds for each question.` : ''}`;
  $('score-study').textContent = finished && what() === 'photos' ? study : '';
}

async function run(cases, open) {
  const mine = running = ++tests;
  const got = { right: 0, wrong: 0, none: 0 };
  let seconds = 0;
  $('test-start').textContent = 'Stop';
  $('test-empty').hidden = true;
  $('tiles').replaceChildren();
  score(got, cases.length, 0, false);
  if (!ai.ready) $('score-now').textContent = 'The AI models are still loading. The test starts as soon as they are ready.';
  await whenReady();
  for (const c of cases) {
    if (running !== mine) break;
    const t = tile(c);
    $('tiles').prepend(t.item); // the newest answer is always in view
    try {
      const result = await getJson(`/api/cases/${c.id}`, { method: 'POST' });
      got[result.verdict] += 1;
      seconds += result.answer.duration_ms / 1000;
      t.done(result, open);
    } catch (error) {
      t.failed(error.message);
      break;
    }
    if (running === mine) score(got, cases.length, seconds, false);
  }
  if (tests !== mine) return; // a newer test is on the page
  score(got, got.right + got.wrong + got.none || 1, seconds, true);
  running = 0;
  $('test-start').textContent = 'Start the test';
}

export function setStudy({ photos, right, wrong, none }) {
  study = `With all ${photos} test photos: ${right.toFixed(1)}% right, ${wrong.toFixed(1)}% wrong and ${none.toFixed(1)}% without an answer.`;
}

export function startTest({ demos, photos }, open) {
  const types = Map.groupBy(photos, (p) => p.expect.part_type);
  const form = $('test-form');
  $('test-type').append(...[...types].sort().map(([type, list]) => el('option', { value: type }, `${typeName(type)} (${list.length})`)));
  const chosen = () => types.get($('test-type').value) ?? photos;
  const update = () => {
    const all = chosen().length;
    const counts = [...COUNTS.filter((n) => n < all), all];
    $('test-count').replaceChildren(...counts.map((n) => el('option', { value: String(n), selected: n === Math.min(10, all) }, n === all ? `All ${n}` : String(n))));
    for (const id of ['test-type', 'test-count']) $(id).disabled = what() === 'demos';
  };
  if (!photos.length) { // the dataset is too big for GitHub
    $('test-lead').textContent = 'The test photos are not on this computer (data/raw). You can still check the eight demos.';
    form.elements.what[0].disabled = true;
    form.elements.what[1].checked = true;
  }
  form.addEventListener('change', (e) => { if (e.target.id !== 'test-count') update(); });
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    if (running) { running = 0; return; } // the button says "Stop"
    run(what() === 'demos' ? demos : shuffled(chosen()).slice(0, Number($('test-count').value)), open);
  });
  update();
}
