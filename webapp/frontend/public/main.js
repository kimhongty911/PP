// Start of the page: the four tabs, the AI light, the demo, the test and the charts.
import { getJson, watchEngine } from './api.js';
import * as charts from './charts.js';
import { showAnswer, showProblem, startDemo } from './demo.js';
import { $, el } from './dom.js';
import { setStudy, startTest } from './test.js';

const TABS = [...document.querySelectorAll('#tabs a')];

function openTab() {
  const tab = TABS.find((a) => a.hash === location.hash) ?? TABS[0];
  if (location.hash === '#main') return; // the link "Skip to the content"
  for (const a of TABS) {
    a.toggleAttribute('aria-current', a === tab);
    if (a === tab) a.setAttribute('aria-current', 'page');
    $(`view-${a.hash.slice(1)}`).hidden = a !== tab;
  }
  document.title = `${tab.textContent} · Car Part Finder`;
  scrollTo(0, 0);
}
addEventListener('hashchange', openTab);
openTab();

getJson('/api/cases').then((cases) => {
  startDemo(cases.demos);
  startTest(cases, (question, answer) => {
    showAnswer(question, answer);
    location.hash = '#demo';
  });
}).catch((error) => showProblem(error.message));
watchEngine(showProblem);

getJson('/data/results.json').then((r) => {
  charts.copies(r.near_copies);
  charts.limitExplorer(r.limit_curve, r.limits);
  charts.beforeAndAfter(r.before_and_after);
  charts.workflow(r.workflow);
  setStudy(r.live_test);
}).catch((error) => $('bars').before(el('p', {}, `The charts could not be loaded. ${error.message}`)));
