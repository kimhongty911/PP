// The website: its pages, and a small API between the browser and the AI engine.
import path from 'node:path';
import express from 'express';
import { Ai, photoOf, Problem } from './ai.js';
import { loadCases } from './cases.js';

const PHOTO_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const HEADERS = {
  'Content-Security-Policy': "default-src 'self'; img-src 'self' blob:; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'",
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'same-origin',
};

export function createApp(engine, cases = loadCases()) {
  const app = express();
  const ai = new Ai(engine);
  const all = new Map([...cases.demos, ...cases.photos].map((c) => [c.id, c]));
  app.disable('x-powered-by');
  app.use((req, res, next) => {
    res.set(HEADERS);
    next();
  });

  function findCase(id, kind) {
    const found = all.get(id);
    if (!found || (kind && found.kind !== kind)) throw new Problem(404, 'There is no question with this number.');
    return found;
  }

  app.get('/api/status', (req, res) => res.json(engine.status()));

  // the eight demos, and the test photos with their part type
  app.get('/api/cases', (req, res) => res.json({
    demos: cases.demos.map(({ path: _, ...demo }) => demo),
    photos: cases.photos.map((c) => ({ id: c.id, kind: c.kind, expect: c.expect })),
  }));

  app.get('/api/cases/:id/photo', async (req, res) => {
    res.type('image/jpeg').set('Cache-Control', 'max-age=3600').send(await photoOf(findCase(req.params.id, 'photo')));
  });

  app.post('/api/cases/:id', async (req, res) => res.json(await ai.run(findCase(req.params.id))));

  app.get('/api/search', async (req, res) => {
    const words = String(req.query.q ?? '').trim();
    if (words.length < 2 || words.length > 200) throw new Problem(400, 'Please type 2 to 200 letters or digits.');
    res.json(await ai.searchText(words));
  });

  app.post('/api/search/photo', express.raw({ type: PHOTO_TYPES, limit: '10mb' }), async (req, res) => {
    if (!Buffer.isBuffer(req.body) || !req.body.length) throw new Problem(415, 'Please choose a JPG, PNG or WebP photo.');
    res.json(await ai.searchPhoto(req.body, req.get('content-type')));
  });

  app.get('/api/parts/:id/photo', async (req, res) => {
    if (!/^\d{1,9}$/.test(req.params.id)) throw new Problem(404, 'There is no part with this number.');
    const photo = await ai.get(`/parts/${req.params.id}/photo`);
    res.type(photo.headers.get('content-type')).set('Cache-Control', 'max-age=3600').send(Buffer.from(await photo.arrayBuffer()));
  });

  app.use(express.static(path.join(import.meta.dirname, 'public')));
  app.use(() => {
    throw new Problem(404, 'This page does not exist.');
  });
  app.use((error, req, res, next) => {
    if (res.headersSent) return next(error);
    const status = error.status ?? 500;
    if (status === 500) console.error(error);
    const message = status === 413 ? 'The photo is too big. The limit is 10 MB.' : status === 500 ? 'Something went wrong. Please try again.' : error.message;
    return res.status(status).json({ error: message });
  });
  return app;
}
