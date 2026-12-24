// Questions with a known right answer: the eight demos, and the test photos of the study (never used for training).
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';

export const PROJECT = path.resolve(import.meta.dirname, '..', '..');

const FOLDERS = {
  demos: path.join(import.meta.dirname, 'demos.json'),
  demoPhotos: path.join(PROJECT, 'demo', 'photos'),
  testList: path.join(PROJECT, 'data', 'clean_test_ids.csv'),
  testPhotos: path.join(PROJECT, 'data', 'raw', 'kaggle_50_car_parts', 'test'),
};

// The list of step 09 has one line for each photo: number, path, part type. Without the photos the list is empty.
function readTestPhotos(list, folder) {
  if (!existsSync(list)) return [];
  return readFileSync(list, 'utf8').trim().split(/\r?\n/).slice(1).map((line) => {
    const [id, file, type] = line.split(',');
    return { id: `test-${id}`, kind: 'photo', path: path.join(folder, type, file.split(/[\\/]/).at(-1)), expect: { part_type: type } };
  }).filter((c) => existsSync(c.path));
}

export function loadCases(folders = {}) {
  const at = { ...FOLDERS, ...folders };
  const demos = JSON.parse(readFileSync(at.demos, 'utf8'))
    .map(({ file, ...demo }) => ({ ...demo, id: `demo-${demo.id}`, ...(file && { path: path.join(at.demoPhotos, file) }) }));
  return { demos, photos: readTestPhotos(at.testList, at.testPhotos) };
}

// right, wrong, or none (the system gave no answer, but there is one)
export function judge(expect, answer) {
  const found = answer.status === 'MATCH';
  if (expect.no_match) return found ? 'wrong' : 'right';
  if (!found) return 'none';
  const same = expect.part_number ? answer.parts[0]?.part_number === expect.part_number : answer.part_type === expect.part_type;
  return same ? 'right' : 'wrong';
}
