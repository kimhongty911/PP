// Before a presentation: ask the real AI the eight demos and some test photos, and say what is right.
//   npm run check            eight demos and 10 test photos
//   npm run check -- 185     eight demos and all test photos; the result is saved in outputs/live_test/
import { mkdirSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { Ai } from './ai.js';
import { loadCases, PROJECT } from './cases.js';
import { Engine } from './engine.js';

const count = Number(process.argv[2] ?? 10);
const WORDS = { right: 'right', wrong: 'WRONG', none: 'no answer' };

const engine = new Engine();
const { demos, photos } = loadCases();
if (!Number.isInteger(count) || count < 0) {
  console.error('  Give the number of test photos, for example: npm run check -- 20');
  process.exit(2);
}
console.log('\n  The AI models are loading ...');
process.exitCode = 1;
if ((await engine.start()) === 'ready') process.exitCode = await check();
else console.error(`  PROBLEM: ${engine.message}`);
if (engine.child) await engine.stop(); // a web app that was open already stays open

function save(rows) {
  const folder = path.join(PROJECT, 'outputs', 'live_test');
  mkdirSync(folder, { recursive: true });
  writeFileSync(path.join(folder, 'all_test_photos.csv'), `${rows.join('\n')}\n`);
}

async function check() {
  const ai = new Ai(engine);
  const sum = async (title, cases) => {
    const got = { right: 0, wrong: 0, none: 0 };
    const rows = ['question,right answer,the AI says,score,verdict,seconds'];
    let time = 0;
    console.log(`\n  ${title}`);
    for (const c of cases) {
      const { answer, verdict } = await ai.run(c);
      got[verdict] += 1;
      time += answer.duration_ms;
      const said = answer.status === 'MATCH' ? (answer.route.includes('number') ? answer.parts[0]?.part_number : answer.part_type) : 'No match';
      rows.push([c.id, c.expect.part_type ?? '', said, answer.score ?? '', verdict, answer.duration_ms / 1000].join(','));
      console.log(`    ${(c.title ?? c.expect.part_type).padEnd(34)}${said.padEnd(20)}${WORDS[verdict]}`);
    }
    console.log(`  ${got.right} of ${cases.length} right, ${got.wrong} wrong, ${got.none} without an answer. ${(time / cases.length / 1000).toFixed(1)} s each.`);
    return { ...got, rows };
  };
  const demo = await sum('The eight demos', demos);
  const step = photos.length / Math.min(count, photos.length); // spread over all part types, the same photos every time
  if (count && photos.length) {
    const { rows } = await sum('Test photos of the study', photos.filter((_, i) => Math.floor(i / step) !== Math.floor((i - 1) / step)));
    if (step === 1) save(rows);
  }
  console.log(demo.right === demos.length ? '\n  READY for the demo.\n' : '\n  NOT READY: a demo gave another answer than expected.\n');
  return demo.right === demos.length ? 0 : 1;
}
