// The AI engine: the Python program with the trained models. This file starts it, waits until its models are
// loaded, and stops it again. It has its own port and its own data folder, so DEV, UAT and PROD are never touched.
import { spawn } from 'node:child_process';
import { closeSync, existsSync, mkdirSync, openSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';
import { PROJECT } from './cases.js';

const WEBAPP = path.join(PROJECT, 'webapp');
const DATA = path.join(WEBAPP, 'var', 'website');
const LOG = path.join(DATA, 'engine.log');
const CATALOGUE_READY = path.join(DATA, 'catalogue-is-ready');

function findPython() {
  const places = [
    process.env.PYTHON,
    path.join(PROJECT, '..', '.venv', 'Scripts', 'python.exe'),
    path.join(PROJECT, '.venv', 'Scripts', 'python.exe'),
    path.join(PROJECT, '.venv', 'bin', 'python'),
  ];
  return places.find((p) => p && existsSync(p)) ?? 'python';
}

export class Engine {
  constructor(port = 8010) {
    this.url = `http://127.0.0.1:${port}`;
    this.settings = {
      CPF_PORT: String(port),
      CPF_VAR_DIR: DATA,
      CPF_CLIP_TAG: 'vitl14', // the model of the report
      CPF_DEBUG: 'false',
      CPF_LOG_LEVEL: 'INFO',
      CPF_BACKUP_HOURS: '0',
      CPF_PHOTO_SEARCHES_PER_MINUTE: '600', // for the engine, all visitors of this website are one visitor
      CPF_TEXT_SEARCHES_PER_MINUTE: '600',
      PYTHONUTF8: '1',
    };
    this.child = null;
    this.stopping = false;
    this.since = Date.now();
    this.set('starting', 'The AI is starting.');
  }

  set(state, message) {
    this.state = state; // starting, loading, ready or failed
    this.message = message;
  }

  status() {
    return { state: this.state, message: this.message, staff: `${this.url}/staff`, seconds: Math.round((Date.now() - this.since) / 1000) };
  }

  async start() {
    try {
      if (!(await this.answers('/healthz'))) {
        await this.makeCatalogue();
        this.python(['run']).then(() => { throw new Error('The AI engine was stopped. Please start the web app again.'); })
          .catch((e) => this.stopping || this.set('failed', e.message));
      }
      this.set('loading', 'The AI models are loading.');
      while (this.state === 'loading' && !this.stopping) {
        if (await this.answers('/readyz')) this.set('ready', 'The AI is ready.');
        else await wait(400);
      }
    } catch (e) {
      this.set('failed', e.message);
    }
    return this.state;
  }

  async makeCatalogue() {
    mkdirSync(DATA, { recursive: true });
    if (existsSync(CATALOGUE_READY)) return;
    this.set('starting', 'First start: the catalogue is being made. This happens only once.');
    await this.python(['setup']);
    writeFileSync(CATALOGUE_READY, '');
  }

  async answers(page) {
    try {
      return (await fetch(this.url + page, { signal: AbortSignal.timeout(5000) })).ok;
    } catch {
      return false;
    }
  }

  // Runs one command of the Python program (backend/manage.py). The promise ends when the program ends.
  python(command, output = 'log') {
    return new Promise((resolve, reject) => {
      const log = openSync(LOG, 'a');
      const child = spawn(findPython(), ['-m', 'backend.manage', ...command, '--env', 'dev'], {
        cwd: WEBAPP, env: { ...process.env, ...this.settings }, stdio: ['ignore', output === 'log' ? log : output, log],
      });
      closeSync(log);
      this.child = child;
      child.once('error', () => reject(new Error('Python was not found. See webapp/README.md.')));
      child.once('exit', (code) => {
        this.child = null;
        if (code === 0) resolve();
        else reject(new Error(`The AI engine stopped. The reason is in ${path.relative(PROJECT, LOG).replaceAll('\\', '/')}.`));
      });
    });
  }

  // The engine looks for this file, finishes its last answer and ends.
  async stop() {
    if (this.stopping) return;
    this.stopping = true;
    const folder = path.join(DATA, 'dev');
    if (existsSync(folder) && (await this.answers('/healthz'))) writeFileSync(path.join(folder, 'stop.request'), '');
    for (let i = 0; i < 40 && (this.child || (await this.answers('/healthz'))); i += 1) await wait(150);
    this.child?.kill();
  }
}
