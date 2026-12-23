// The words while riding, in a page without graphics (about ten seconds): do all calls fit and break where they may, and does only one voice speak at a time?
//   node tools/try/words.mjs [360x640,412x915,915x412]      ends with 1 when something is wrong
import { createRequire } from 'node:module';
import { startServer } from '../serve.mjs';
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), { port } = await startServer(0), b = await chromium.launch(), c = await b.newContext({ hasTouch: true, isMobile: true, viewport: { width: 412, height: 915 } }), p = await c.newPage();
let bad = 0; const ok = (name, good, note = '') => { if (!good) bad++; console.log(good ? 'ok  ' : '!!  ', name, note); };
p.on('pageerror', (e) => ok('error in the page', false, e.message));
// The display alone, with a game that does nothing
const PAGE = `<!DOCTYPE html><html lang="tr"><head><base href="/"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="stylesheet" href="/src/ui/fonts.css"><link rel="stylesheet" href="/src/ui/style.css">
<script type="importmap">{"imports":{"three":"/vendor/three/three.module.min.js","three/addons/":"/vendor/three/addons/"}}</script></head><body><div id="ui"></div><script type="module">
import { UI } from '/src/ui/ui.js'; import { Ways } from '/src/ways.js'; import { Save } from '/src/core/save.js'; import { Market } from '/src/game/market.js'; import { Input } from '/src/core/input.js'; import { LEVELS, levelById, scanLevels } from '/src/game/levels/index.js';
await scanLevels(); const save = new Save(), no = () => {}, g = { save, sfx: no, unlocked: () => true, stage: { W: 1080, H: 2340, quality: 'medium' }, input: new Input(), play: no, garage: no, restart: no, quit: no, next: no, pause: no, fullscreen: no, set: no, trails: () => ['balat'], riders: ['kaan'], state: 'menu', levelById, LEVELS, world: {}, def: levelById('balat'), run: null };
g.ways = new Ways(g); g.market = new Market(save); const ui = g.ui = window.__ui = new UI(document.getElementById('ui'), g); await ui.init(); await document.fonts.load('italic 800 40px ' + getComputedStyle(document.documentElement).getPropertyValue('--cond')); window.ready = true;
</script></body></html>`;
await p.route('**/words.html', (r) => r.fulfill({ contentType: 'text/html', body: PAGE })); await p.goto(`http://127.0.0.1:${port}/words.html`); await p.waitForFunction('window.ready', null, { timeout: 60000 });
await p.evaluate(() => { window.clean = () => { __ui._quiet(); __ui._hush(); __ui.just = null; __ui.sayEnd = __ui.flagT = 0; __ui.tip = __ui.big = null; __ui.e.pts.replaceChildren(); __ui.over.replaceChildren(); document.querySelector('.hud').hidden = false; }; });

// ---- calls: the trick, below it the name of the jump; the name never breaks, everything stays in the picture ----------------
const CALLS = [['Barspin', 1, 'Merdiven Uçuşu', 1200], ['360', 1, 'Pazar Duvarı', 5600], ['Superman', 1, 'Balon Atlayışı', 3200], ['Takla + Superman', 2, 'Güvercin Uçuşu', 3200], ['Tailwhip + 360', 2, 'Çatı Transferi', 14170], ['Geri takla + Superman + Tailwhip', 3, 'Çift Teker Köprüsü', 9600], ['No-Hander + İleri takla + 360', 3, 'Yüksek Kaldırım', 14170]];
for (const size of (process.argv[2] || '360x640,412x915,915x412').split(',')) {
  const [width, height] = size.split('x').map(Number); await p.setViewportSize({ width, height });
  for (const [trick, tricks, jump, points] of [...CALLS, ['Geri takla + Superman + Tailwhip', 3, '', 8000]]) {
    const r = await p.evaluate(async ([name, tricks, jump, points]) => {
      clean(); __ui.landed({ scored: { points: 28420, tricks, name }, grade: 'perfect' }); if (jump) __ui.bonus({ name: jump, points }); else { __ui.toast('Köpekten kaçtın!', 'perfect', 1500); __ui.bonus({ name: 'Köpekten kaçtın!', points }); }
      await new Promise((r) => setTimeout(r, 260)); const T = document.querySelector('.toast'), rects = (n) => { const g = document.createRange(); g.selectNodeContents(n); return [...g.getClientRects()].filter((q) => q.width > 1); }, all = rects(T);
      return { left: Math.round(Math.min(...all.map((q) => q.left))), right: Math.round(Math.max(...all.map((q) => q.right))), rows: Math.max(...[...T.querySelectorAll('i')].map((i) => new Set(rects(i).map((q) => Math.round(q.top / 6))).size)), text: T.innerText.replace(/\s*\n\s*/g, ' / ') };
    }, [trick, tricks, jump, points]);
    ok(`${size} ${r.text}`, r.left >= 4 && r.right <= width - 4 && (!jump || r.rows === 1), `${r.left}…${r.right}, second line in ${r.rows}`);
  }
}

// ---- neighbours: one voice at a time (`shout` in src/ui/ui.js) ----------------------------------------------------------------
const say = async (name, want, f) => { const r = await p.evaluate((f) => { clean(); (0, eval)(`(${f})()`); return document.querySelector('.say')?.textContent || ''; }, f.toString()); ok(name, want === !!r || (typeof want === 'string' && r.startsWith(want)), r && `“${r}”`); };
await say('goodbye when it is quiet', true, () => __ui.shout('dayi', 'escape'));
await say('no goodbye into a call', false, () => { __ui.toast('Tailwhip', 'perfect', 1300); __ui.shout('dayi', 'escape'); });
await say('she calls after her slipper', 'Terliğimi', () => __ui.shout('teyze', 'miss'));
await say('but not right after another sentence', 'Saks', () => { do { clean(); __ui.shout('teyze', 'shout'); } while (!__ui.say.textContent.startsWith('Saks')); __ui.shout('teyze', 'miss'); });
await say('he has the bike: always heard', true, () => { __ui.toast('Tailwhip', 'perfect', 1300); __ui.shout('dayi', 'take'); });

// ---- one message on the whole screen, whatever comes after whatever (`_word` in src/ui/ui.js) ----------------------------------
const both = await p.evaluate(async () => {
  const U = __ui, wait = (ms) => new Promise((r) => setTimeout(r, ms)), on = () => [...document.querySelectorAll('.over > :not(.count), .pts > *')].map((n) => n.className.split(' ')[0]), out = [];
  const ALL = { landing: () => U.landed({ scored: { points: 1200, tricks: 1, name: 'Barspin' }, grade: 'perfect' }), escape: () => U.toast('Köpekten kaçtın!', 'perfect', 1500), grab: () => U.toast('Kaç!<small>Hızlan ya da zıpla</small>', 'sketchy', 1150), rush: () => U.crazy(true), fall: () => U.crashed({ reason: 'head' }), tip: () => U.hint('jump'), followed: () => { if (U.hint('trick')) U._followed(); }, timed: () => U.bonus({ name: 'Tam zamanında', points: 150, timed: true }), neighbour: () => U.shout('dayi', 'throw'), take: () => U.shout('dayi', 'take'), edge: () => U.bonus({ name: 'Dam', points: 300 }), jump: () => U.landed({ air: 2, scored: { points: 700, name: 'Uçuş' } }) };
  for (const [a, f] of Object.entries(ALL)) for (const [b, h] of Object.entries(ALL)) { clean(); if (U.tip) U._noTip(); U.slip = null; U.s.taught = {}; f(); await wait(b === 'edge' ? 30 : 8); h(); let l = on(); if (l.length > 1) out.push(`${a} + ${b}: ${l}`); if (b === 'edge') { await wait(950); l = on(); if (l.length > 1) out.push(`${a} + ${b} later: ${l}`); } }
  clean(); if (U.tip) U._noTip(); clearTimeout(U._nextT); return out;
});
ok('one message at a time, every kind after every other', !both.length, both.join(' | '));
const clock = await p.evaluate(async () => { const { clockText } = await import('/src/ui/ui.js'); return [9.96, 10, 52.96, 53, 59.96, 60].map(clockText).join(' '); }); ok('the clock at full seconds', clock === '0:09,9 0:10,0 0:52,9 0:53,0 0:59,9 1:00,0', clock);
console.log(bad ? `${bad} PROBLEMS` : 'all right'); await b.close(); process.exit(bad ? 1 : 0);
