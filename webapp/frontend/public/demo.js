// Page "Demo": own questions and the eight demos.
import * as show from './answer.js';
import { ai, getJson, whenReady } from './api.js';
import { $, el } from './dom.js';

const MAX_MB = 10;
const TYPES = ['image/jpeg', 'image/png', 'image/webp'];
let asking = 0; // only the newest question may write its answer
let ownPhoto = null;

function put(nodes, busy = false) {
  $('answer').replaceChildren(...nodes);
  $('answer').setAttribute('aria-busy', String(busy));
}

export const photoOf = (id) => `/api/cases/${id}/photo`;
export const questionOf = (c) => (c.kind === 'photo' ? { kind: 'photo', src: photoOf(c.id) } : { kind: 'text', text: c.text });

function mark(id) {
  for (const b of document.querySelectorAll('.demos button')) b.setAttribute('aria-current', String(b.value === id));
}

async function ask(question, request, id = '') {
  const mine = ++asking;
  mark(id);
  put(show.working(question), true);
  if (matchMedia('(max-width: 1000px)').matches) $('answer').scrollIntoView({ block: 'start' });
  try {
    if (!ai.ready) {
      $('answer').querySelector('.said').textContent = 'The AI models are still loading. Your answer comes as soon as they are ready.';
      await whenReady();
    }
    if (mine !== asking) return;
    const result = await request();
    if (mine === asking) put(show.answer(question, result));
  } catch (error) {
    if (mine === asking) put(show.problem(question, error.message));
  }
}

// An answer of the page "Test", with its reasons
export function showAnswer(c, result) {
  asking += 1;
  mark(c.id);
  put(show.answer(questionOf(c), result));
}

export function showProblem(message) {
  asking += 1;
  put(show.problem({ kind: 'text', text: 'Start' }, message));
}

function askPhoto(file) {
  if (ownPhoto) URL.revokeObjectURL(ownPhoto);
  ownPhoto = URL.createObjectURL(file);
  const question = { kind: 'photo', src: ownPhoto };
  asking += 1; // an older question must not write over this one
  if (!TYPES.includes(file.type)) put(show.problem(question, 'Please choose a JPG, PNG or WebP photo.'));
  else if (file.size > MAX_MB * 1024 * 1024) put(show.problem(question, `The photo is too big. The limit is ${MAX_MB} MB.`));
  else ask(question, () => getJson('/api/search/photo', { method: 'POST', headers: { 'Content-Type': file.type }, body: file }));
}

function askDemo(demo) {
  $('q').value = demo.text ?? '';
  ask(questionOf(demo), async () => (await getJson(`/api/cases/${demo.id}`, { method: 'POST' })).answer, demo.id);
}

export function startDemo(demos) {
  put(show.start());
  $('demos').append(...demos.map((d, i) => el('li', {}, el('button', { type: 'button', value: d.id, title: d.point, onclick: () => askDemo(d) },
    el('span', { class: 'no' }, String(i + 1)),
    el('span', { class: 'what' }, d.title, d.text ? el('span', { class: 'words' }, `“${d.text}”`) : null),
    d.kind === 'photo' ? el('img', { src: photoOf(d.id), alt: '' }) : null))));

  $('text-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const text = $('q').value.trim();
    ask({ kind: 'text', text }, () => getJson(`/api/search?${new URLSearchParams({ q: text })}`));
  });
  $('photo').addEventListener('change', (e) => {
    if (e.target.files[0]) askPhoto(e.target.files[0]);
    e.target.value = ''; // the same photo can be chosen again
  });
  for (const [type, over] of [['dragover', true], ['dragleave', false], ['drop', false]]) $('drop').addEventListener(type, () => $('drop').classList.toggle('over', over));
}
