// Tests of the website with a small stand-in for the AI engine: npm test
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { after, before, beforeEach, test } from 'node:test';
import { createApp } from '../app.js';
import { judge, loadCases } from '../cases.js';

const ANSWER = { status: 'MATCH', route: 'exact part number', part_type: 'OIL FILTER', duration_ms: 5, parts: [{ part_id: 7, part_number: 'PH4967' }] };
const engine = { state: 'ready', message: 'The AI models are loading.', status() { return { state: this.state, message: this.message, seconds: 1 }; } };
const asked = [];
let standIn; let site; let url; let folder; let cases;

const listen = (server) => new Promise((done) => { server.listen(0, '127.0.0.1', () => done(`http://127.0.0.1:${server.address().port}`)); });
const post = (page, type, body) => fetch(url + page, { method: 'POST', headers: type ? { 'Content-Type': type } : {}, body });

before(async () => {
  standIn = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    asked.push({ method: req.method, url: req.url, body: Buffer.concat(chunks).toString('latin1') });
    if (req.url.startsWith('/parts/')) return res.writeHead(200, { 'Content-Type': 'image/jpeg' }).end('a picture');
    if (req.url.includes('q=broken')) return res.writeHead(500, { 'Content-Type': 'application/json' }).end('{"error":"Something went wrong on our side"}');
    if (req.url.includes('q=slow-down')) return res.writeHead(429, { 'Content-Type': 'application/json' }).end('{"detail":"Please wait a moment."}');
    return res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(ANSWER));
  });
  engine.url = await listen(standIn);
  folder = await mkdtemp(path.join(os.tmpdir(), 'car-part-finder-'));
  await mkdir(path.join(folder, 'OIL FILTER'));
  await writeFile(path.join(folder, '1_battery.jpg'), 'battery photo');
  await writeFile(path.join(folder, 'OIL FILTER', '3.jpg'), 'filter photo');
  // the list of the study: a path of another computer, and a photo that is not here
  await writeFile(path.join(folder, 'list.csv'), 'test_idx,path,cls,best\r\n12,D:\\old\\test\\OIL FILTER\\3.jpg,OIL FILTER,0.9\r\n13,D:\\old\\test\\BATTERY\\4.jpg,BATTERY,0.9\r\n');
  cases = loadCases({ demoPhotos: folder, testPhotos: folder, testList: path.join(folder, 'list.csv') });
  site = http.createServer(createApp(engine, cases));
  url = await listen(site);
});
after(async () => {
  for (const s of [site, standIn]) { s.closeAllConnections(); s.close(); }
  await rm(folder, { recursive: true });
});
beforeEach(() => { asked.length = 0; engine.state = 'ready'; });

test('the page has the project title and only allows its own scripts', async () => {
  const r = await fetch(url);
  assert.equal(r.status, 200);
  assert.match(await r.text(), /<h1 id="title">Data Analysis and Machine Learning for Car Part Retrieval<\/h1>/);
  assert.match(r.headers.get('content-security-policy'), /default-src 'self'/);
  assert.equal(r.headers.get('x-powered-by'), null);
});

test('there are eight demos and the test photos that are here, without any file name', async () => {
  const { demos, photos } = await (await fetch(`${url}/api/cases`)).json();
  assert.deepEqual(demos.map((d) => d.id), [1, 2, 3, 4, 5, 6, 7, 8].map((n) => `demo-${n}`));
  assert.ok(demos.every((d) => d.title && d.point && d.expect && !('path' in d)));
  assert.deepEqual(photos, [{ id: 'test-12', kind: 'photo', expect: { part_type: 'OIL FILTER' } }]);
});

test('without the dataset there are no test photos, and the demos still work', () => {
  const without = loadCases({ testList: path.join(folder, 'nothing.csv') });
  assert.equal(without.photos.length, 0);
  assert.equal(without.demos.length, 8);
});

test('a photo question sends its photo to the AI and checks the answer', async () => {
  const demo = await (await post('/api/cases/demo-1')).json();
  assert.deepEqual(demo, { answer: ANSWER, expect: { part_type: 'BATTERY' }, verdict: 'wrong' }); // the stand-in always says oil filter
  assert.equal(asked[0].url, '/api/v1/search/photo');
  assert.match(asked[0].body, /name="photo"[\s\S]*battery photo/);
  assert.equal(await (await fetch(`${url}/api/cases/demo-1/photo`)).text(), 'battery photo');
  assert.equal((await (await post('/api/cases/test-12')).json()).verdict, 'right');
  assert.match(asked[1].body, /filter photo/);
});

test('a text demo sends its words', async () => {
  await post('/api/cases/demo-5');
  assert.equal(asked[0].url, '/api/v1/search/text?q=front+brake+pads');
});

test('the check knows right, wrong and no answer', () => {
  const none = { status: 'NO MATCH', parts: [] };
  assert.equal(judge({ part_type: 'OIL FILTER' }, ANSWER), 'right');
  assert.equal(judge({ part_type: 'BATTERY' }, ANSWER), 'wrong');
  assert.equal(judge({ part_number: 'PH4967' }, ANSWER), 'right');
  assert.equal(judge({ part_number: 'PH3614' }, ANSWER), 'wrong');
  assert.equal(judge({ part_type: 'OIL FILTER' }, none), 'none');
  assert.equal(judge({ no_match: true }, none), 'right');
  assert.equal(judge({ no_match: true }, ANSWER), 'wrong');
});

test('a missing photo is said clearly', async () => {
  const r = await post('/api/cases/demo-2');
  assert.equal(r.status, 404);
  assert.match((await r.json()).error, /not on this computer: 2_oil_filter_label\.jpg/);
});

test('own words and own photos reach the AI, signs in the words too', async () => {
  assert.equal((await fetch(`${url}/api/search?${new URLSearchParams({ q: ' filtre à huile & co ' })}`)).status, 200);
  assert.equal(new URL(asked[0].url, engine.url).searchParams.get('q'), 'filtre à huile & co');
  assert.equal((await post('/api/search/photo', 'image/png', 'my own photo')).status, 200);
  assert.match(asked[1].body, /image\/png[\s\S]*my own photo/);
});

test('bad questions never reach the AI', async () => {
  const requests = [[fetch(`${url}/api/search?q=a`), 400], [fetch(`${url}/api/search?q=${'a'.repeat(201)}`), 400], [post('/api/search/photo', 'text/html', '<p>'), 415],
    [post('/api/search/photo', 'image/png', ''), 415], [post('/api/search/photo', 'image/png', Buffer.alloc(11 * 1024 * 1024)), 413], [post('/api/cases/demo-99'), 404],
    [fetch(`${url}/api/cases/demo-5/photo`), 404], [fetch(`${url}/api/parts/..%2Fstaff/photo`), 404], [fetch(`${url}/server.js`), 404], [fetch(`${url}/..%2Fpackage.json`), 404]];
  for (const [request, status] of requests) {
    const r = await request;
    assert.equal(r.status, status, r.url);
    assert.ok((await r.json()).error);
  }
  assert.equal(asked.length, 0);
});

test('pictures of parts come from the AI engine', async () => {
  const r = await fetch(`${url}/api/parts/7/photo`);
  assert.equal(r.headers.get('content-type'), 'image/jpeg');
  assert.equal(asked[0].url, '/parts/7/photo');
});

test('while the AI is loading, the answer says so', async () => {
  engine.state = 'loading';
  const r = await post('/api/cases/demo-5');
  assert.equal(r.status, 503);
  assert.equal((await r.json()).error, 'The AI models are loading.');
  assert.equal((await (await fetch(`${url}/api/status`)).json()).state, 'loading');
});

test('problems of the AI engine become a clear sentence', async () => {
  const broken = await fetch(`${url}/api/search?q=broken`);
  assert.deepEqual([broken.status, (await broken.json()).error], [502, 'Something went wrong on our side']);
  const busy = await fetch(`${url}/api/search?q=slow-down`);
  assert.deepEqual([busy.status, (await busy.json()).error], [429, 'Please wait a moment.']);
  const lost = http.createServer(createApp({ ...engine, state: 'ready', url: 'http://127.0.0.1:9' }, cases));
  const r = await fetch(`${await listen(lost)}/api/search?q=battery`);
  assert.equal(r.status, 503);
  assert.match((await r.json()).error, /start the web app again/);
  lost.closeAllConnections(); lost.close();
});
