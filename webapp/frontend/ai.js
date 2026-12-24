// Asks the AI engine over HTTP. Used by the website (app.js) and by the check in the terminal (check.js).
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { judge } from './cases.js';

export class Problem extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export class Ai {
  constructor(engine) {
    this.engine = engine;
  }

  async get(page, options) {
    if (this.engine.state !== 'ready') throw new Problem(503, this.engine.message);
    let answer;
    try {
      answer = await fetch(this.engine.url + page, { signal: AbortSignal.timeout(60_000), ...options });
    } catch {
      throw new Problem(503, 'The AI does not answer. Please start the web app again.');
    }
    if (!answer.ok) {
      const { error, detail } = await answer.json().catch(() => ({}));
      throw new Problem(answer.status < 500 ? answer.status : 502, detail || error || 'The AI could not answer this.');
    }
    return answer;
  }

  async searchPhoto(bytes, type) {
    const form = new FormData();
    form.set('photo', new Blob([bytes], { type }), 'photo');
    return (await this.get('/api/v1/search/photo', { method: 'POST', body: form })).json();
  }

  async searchText(words) {
    return (await this.get(`/api/v1/search/text?${new URLSearchParams({ q: words })}`)).json();
  }

  // Asks one question with a known answer, and says if the AI was right.
  async run(question) {
    const answer = question.kind === 'photo' ? await this.searchPhoto(await photoOf(question), 'image/jpeg') : await this.searchText(question.text);
    return { answer, expect: question.expect, verdict: judge(question.expect, answer) };
  }
}

export async function photoOf(question) {
  try {
    return await readFile(question.path);
  } catch {
    throw new Problem(404, `This photo is not on this computer: ${path.basename(question.path)}`);
  }
}
