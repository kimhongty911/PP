// Start the web app: npm start
import { spawn } from 'node:child_process';
import { createApp } from './app.js';
import { Engine } from './engine.js';

const port = Number(process.env.PORT ?? 3000);
const host = process.env.HOST ?? '127.0.0.1'; // only this computer; HOST=0.0.0.0 also lets phones on the same Wi-Fi in
const address = `http://localhost:${port}`;
const engine = new Engine();
const server = createApp(engine).listen(port, host);

server.once('listening', async () => {
  console.log(`\n  Car Part Finder: ${address}\n  The AI models are loading. This takes about 15 to 60 seconds ...`);
  openBrowser(address);
  const state = await engine.start();
  if (state === 'ready') console.log(`  Ready after ${engine.status().seconds} seconds. To stop: press Ctrl+C here.\n`);
  else if (state === 'failed') console.error(`  PROBLEM: ${engine.message}\n`);
});

server.once('error', (error) => {
  if (error.code === 'EADDRINUSE') {
    console.error(`\n  Port ${port} is already in use. Maybe the web app is open already: ${address}\n`);
    openBrowser(address);
  } else console.error(error);
  process.exitCode = 1;
});

function openBrowser(url) {
  if (process.env.BROWSER === 'none') return;
  const [command, ...rest] = { win32: ['cmd', '/c', 'start', '', url], darwin: ['open', url] }[process.platform] ?? ['xdg-open', url];
  spawn(command, rest, { stdio: 'ignore' }).once('error', () => {});
}

async function stop() {
  if (engine.stopping) return;
  console.log('  Stopping ...');
  server.close();
  server.closeAllConnections();
  await engine.stop();
  process.exit(0);
}
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP', 'SIGBREAK']) process.on(signal, stop);
