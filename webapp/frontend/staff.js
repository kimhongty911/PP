// An account for the staff pages: npm run staff -- sokha      (an existing name gets a new password)
import { Engine } from './engine.js';

const name = process.argv[2];
if (!name) {
  console.error('\n  Give a name, for example: npm run staff -- sokha\n');
  process.exit(2);
}
try {
  const engine = new Engine();
  await engine.makeCatalogue();
  await engine.python(['add-user', '--name', name, '--role', 'admin'], 'inherit');
  console.log(`  Sign in: ${engine.url}/staff   (the web app must be running: npm start)\n`);
} catch (error) {
  console.error(`  PROBLEM: ${error.message}`);
  process.exitCode = 1;
}
