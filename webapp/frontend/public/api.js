// Talks to the website: questions, answers, and whether the AI is ready.
import { $ } from './dom.js';

export const ai = { ready: false, problem: '' };
let waiting = [];

export async function getJson(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error('The web app does not answer. Please start it again.');
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error ?? 'Something went wrong. Please try again.');
  return data;
}

// Ends when the AI models are loaded. A question that was asked too early waits here.
export function whenReady() {
  return ai.ready ? Promise.resolve() : new Promise((go) => { waiting.push(go); });
}

export async function watchEngine(onProblem) {
  let wait = 700;
  const box = $('engine');
  try {
    const s = await getJson('/api/status');
    ai.ready = s.state === 'ready';
    box.dataset.state = s.state;
    box.textContent = { ready: 'The AI is ready', failed: 'The AI could not start' }[s.state] ?? `The AI is loading, ${s.seconds} s`;
    if (s.state === 'failed' && ai.problem !== s.message) onProblem(ai.problem = s.message);
    if (ai.ready) {
      wait = 5000;
      waiting.splice(0).forEach((go) => go());
      if (['localhost', '127.0.0.1'].includes(location.hostname)) Object.assign($('staff'), { href: s.staff, hidden: false });
    }
  } catch {
    ai.ready = false;
    box.dataset.state = 'failed';
    box.textContent = 'The web app was stopped';
    wait = 2000;
  }
  setTimeout(watchEngine, wait, onProblem);
}
