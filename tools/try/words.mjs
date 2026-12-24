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
  const [width, height] = size.split('x').map(Number); await p.setViewportSize({ width, height }); await p.waitForFunction((w) => innerWidth === w, width); await p.waitForTimeout(150);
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

// ---- nothing stands on his helmet or trunk (`_hit` in src/ui/ui.js): in the middle while there is room, else beside him, and never back ----
for (const size of ['360x640', '393x852', '412x915', '820x1180']) {
  const [width, height] = size.split('x').map(Number); await p.setViewportSize({ width, height }); await p.waitForFunction((w) => innerWidth === w, width); await p.waitForTimeout(150);      // (src/core/screen.js hears of a new size with the event)
  const bad = await p.evaluate(async (CALLS) => {
    const U = __ui, G = U.g, H = innerHeight, W = innerWidth, out = [], hud = document.querySelector('.hud'), he = { left: W / 2 - 0.036 * H, right: W / 2 + 0.036 * H, vy: 0 }, box = (n) => n.getBoundingClientRect(); G.state = 'ride'; G.stage.pace ||= { T: 16 };
    G.track = Object.assign(G.track || {}, { startX: 0, finishX: 93, total: 93, length: 93, x0: 0, marks: [], hints: [], features: [], checkpoints: [], top: (x) => -x * 0.2 }); G.run = { time: 12, metres: 113, crashes: 0, hand: true, free: true, tricks: { score: 0, queue: 0, cur: null, live: '', fits: () => true, left: () => 1 }, sim: { x: 10, y: 5, grounded: false, speed: 9, airTime: 0.8, ch: { vx: 9, vy: 0 }, flip: 0, input: {} } }; G.run.track = G.track;
    for (const rear of [false, true]) { hud.classList.toggle('rear', rear);
      for (const [name, tricks, jump, points] of CALLS) { clean(); U.at = { ...he, top: H }; const T = U.toast(`${name}<small>Kusursuz! +${points}<i>${jump} +${points}</i></small>`, 'perfect', 5000); T.style.animation = 'none'; if (T.classList.contains('low')) out.push(`${name}: aside although there is room`); const end = U.big.end; U.at = { ...he, top: end - 12 }; U._quiet(); const S = U.toast(T.innerHTML, 'perfect', 5000); S.style.animation = 'none'; const q = box(S); if (!S.classList.contains('low') || q.right > he.left || q.left < 0 || S.scrollWidth > S.clientWidth + 1) out.push(`${name}${rear ? ' (mirror)' : ''}: ${Math.round(q.left)}…${Math.round(q.right)} at ${Math.round(he.left)}, he begins at ${Math.round(end - 12)}`); U._quiet(); }
      const D = { speed: 44, time: 21.4, score: 5250, lives: -1, mult: 3, flow: 0.6, crazy: 0, progress: 0.4, gears: 30, gearsTotal: 93, air: 0.8, manual: 0, charge: 0, ghost: null, whoGap: 4, who: '', way: '', ...he }, say = (live, livePts, top, vy = 0) => { U.hud({ ...D, live, livePts, top, vy }); return U.e.live.classList.contains('low'); };
      clean(); hud.classList.toggle('rear', rear); say('', 0, H); const way = [say('Tailwhip', 0, 0.7 * H), say('Tailwhip', 400, 0.7 * H), say('Tailwhip', 400, 0.2 * H), say('Tailwhip', 400, 0.7 * H), say('', 0, 0.7 * H), say('Superman', 0, 0.7 * H), say('', 0, 0.7 * H), say('Superman', 0, 0.52 * H, 40)].map(Number).join(''); if (way !== '00110001') out.push(`word in the air${rear ? ' (mirror)' : ''}: ${way}`);
      const lean = (live, left) => { U.hud({ ...D, live, livePts: 0, top: 0.12 * H, base: 0.45 * H, left, right: left + 0.07 * H }); return U.e.live.classList.contains('gone'); }, gone = [lean('', he.left), lean('Tabletop', he.left), lean('Tabletop', 30), lean('Tabletop', he.left), lean('', he.left), lean('Barspin', he.left)].map(Number).join(''); if (gone !== '001100') out.push(`he leans into the word${rear ? ' (mirror)' : ''}: ${gone}`); }
    { const D = { speed: 44, time: 21.4, score: 5250, lives: -1, mult: 3, flow: 0.6, crazy: 0, progress: 0.4, gears: 30, gearsTotal: 93, air: 0, manual: 0, charge: 0, ghost: null, whoGap: 4, who: '', way: '', live: '', livePts: 0, ...he }; clean(); hud.classList.remove('rear'); U.hud({ ...D, top: 0.9 * H, base: H }); const n = U.toast('Barspin<small>+400</small>', 'perfect', 5000), a = U.big.end; U.hud({ ...D, who: 'dayi', top: 0.9 * H, base: H }); hud.classList.add('rear'); U.moved(); const b = U.big.end; U.hud({ ...D, who: 'dayi', top: (a + b) / 2, base: 0.9 * H }); if (b < a + 20 || !n.classList.contains('low')) out.push(`the mirror opens under a call: ${Math.round(a)} → ${Math.round(b)}, ${n.className}`); }
    hud.classList.remove('rear'); clean(); return out;
  }, CALLS); ok(`nothing on his helmet or trunk at ${size}`, !bad.length, bad.join(' | '));
}
const clock = await p.evaluate(async () => { const { clockText } = await import('/src/ui/ui.js'); return [9.96, 10, 52.96, 53, 59.96, 60].map(clockText).join(' '); }); ok('the clock at full seconds', clock === '0:09,9 0:10,0 0:52,9 0:53,0 0:59,9 1:00,0', clock);
console.log(bad ? `${bad} PROBLEMS` : 'all right'); await b.close(); process.exit(bad ? 1 : 0);
