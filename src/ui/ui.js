// Interface: menu, riding display, touch buttons, pause, results, settings. Plain DOM over the canvas.
import { icon, lineIcon, trickIcon } from './icons.js';
import { STAGES, LEVELS, levelById, profileOf } from '../game/levels/index.js';
import { garageScreen } from './garage.js';
import { lent, shopBadge, tried } from './shop.js';
import { goalsBadge, goalsPay, goalsScreen, goalsWon, taskAims } from './goals.js';
import { WayHud, bestLine, wayBest, wayList, wayPause, wayPick, wayResults } from './ways.js';
import { platform } from '../core/platform.js';
import { view } from '../core/screen.js';
import { LIVES, NEED } from '../game/tour.js';
import { clamp, dots } from '../core/math.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = dots, dec = (n) => n.toFixed(1).replace('.', ',');
// (tenths are cut off and not rounded, like on every stop watch: otherwise 9.96 s reads 0:010,0, and 52.96 s looks as if the star for "under 0:53,0" had been a gift)
export const clockText = (t) => { const n = Math.floor(t * 10 + 1e-4), m = Math.floor(n / 600), s = (n - m * 600) / 10; return `${m}:${s < 10 ? '0' : ''}${dec(s)}`; };
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const pick = (a) => a[Math.floor(Math.random() * a.length)], calmly = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
// The large picture of a trail (tools/heroes.mjs): upright for phones, wide for everything else
export const heroOf = (id) => `./assets/ui/hero/${id}${innerHeight > innerWidth ? '' : '_w'}.webp`, stripOf = (id, wide) => `./assets/ui/hero/${id}_${wide ? 'w' : 's'}.webp`;

// The jumps of a row are called after their place in it: spoken as one counts them, or nobody understands "Bir +400"
const COUNTED = { Bir: 'Bir…', İki: '… iki …', Üç: '… üç!' }, said = (name) => COUNTED[name] || name;
const GRADE = { perfect: 'Kusursuz! ', sketchy: 'Zor toparladın! ' };
// A fall: what happened, and what helps the next time. Who has read the advice twice gets a joke instead
const OUCH = { head: ['Kafa üstü!', 'Taklaya rampanın ucunda başla'], body: ['Yere kapaklandın!', 'Taklaya rampanın ucunda başla'], nose: ['Burun üstü!', 'İki teker birden yere değsin'], backwards: ['Sırtüstü!', 'Fazla döndün, daha erken bırak'], trick: ['Hareket yarım kaldı!', 'Yere yaklaşınca yeni harekete başlama'], hard: ['Çok sert indin!', 'Rampaya biraz yavaş gir'], wall: ['Tosladın!', 'Yanından geç ya da üstünden zıpla'], fall: ['Aşağı uçtun!', 'Boşluktan önce hızlan'], avalanche: ['Çığ yuttu!', 'Yavaşlama, hep hızlan'], default: ['Devrildin!', 'Hızını kesme'] };
const JOKE = ['Kask işe yaradı!', 'Yıldızları gördün mü?', 'Eller gidona!', 'Toz yuttun!', 'Olur öyle', 'Geçmiş olsun'];
// The buttons for the air: name and trick, in the order of the grid
const MOVES = [['flipb', 'Geri takla'], ['flipf', 'İleri takla'], ['super', 'Superman'], ['whip', 'Tailwhip'], ['spin', '360'], ['nohand', 'No-Hander']];
// One of these stands under the name while a map is loading, one after the other
const TIPS = ['Zıplamak için basılı tut, rampanın ucunda bırak.', 'Hareketi yere değmeden bitir, yoksa düşersin.', 'Hareket yap, Deli Mod’u doldur: puanlar ×8 olur.', 'Merdivende sola gidersen duvara, sağa gidersen çatıya çıkarsın.', 'Dişlilerin hepsi şart değil: kaç tane lazım, üstte yazar.', 'Dayı peşindeyse fren yok, hızlan!', 'Rampadan önce bir hareketi basılı tut: uçta onunla zıplarsın.', 'İki teker aynı anda yere değerse hızlanırsın.'];
// What to press, right where it is pressed (at: l the left thumb, r the jump button, m the tricks). then: what comes after it, while the button is held
export const HINTS = {
  steer: { at: 'l', key: ['left', 'right'], text: 'Sağa sola git,|dişlileri topla', keys: '← →' }, jump: { at: 'r', key: 'action', text: 'Basılı tut', then: 'Rampanın|ucunda bırak', keys: 'Boşluk' }, flipB: { at: 'l', air: true, key: 'left', text: 'Havada bas:|geri takla', keys: '←' }, flipF: { at: 'l', air: true, key: 'right', text: 'Havada bas:|ileri takla', keys: '→' },
  trick: { at: 'r', air: true, key: 'action', text: 'Havadayken|bir daha bas', keys: 'Boşluk' }, fast: { at: 'l', key: 'right', text: 'Basılı tut, hızlan', keys: '→' }, manual: { at: 'l', key: 'left', text: 'Yerde basılı tut:|tek teker', keys: '←' }, crazy: { at: 'r', text: 'Hareket yaptıkça|halka dolar. Dolunca|Deli Mod: puanlar ×8', bar: 'Hareket yaptıkça üstteki çubuk dolar. Dolunca Deli Mod: puanlar ×8' }, dayi: { at: 'l', text: 'Dayı geliyor!|Düşme, kaç!' },
};
// The same tips for riders who steer with the stick
const FREE = {
  steer: { text: 'Yana it,|dişlileri topla' }, flipB: { at: 'm', key: 'flipb', text: 'Havada dokun:|geri takla', keys: 'Q' }, flipF: { at: 'm', key: 'flipf', text: 'Havada dokun:|ileri takla', keys: 'E' }, fast: { key: 'up', text: 'Yukarı it, hızlan', keys: '↑' }, dayi: { key: 'up', text: 'Dayı geliyor!|Yukarı it, hızlan', keys: '↑' },
  brake: { at: 'l', key: 'brake', text: 'Aşağı çek: fren', keys: '↓' }, transfer: { at: 'l', key: 'left', text: 'Merdivende sola it:|duvara çık', keys: '←' },
};
let first = false;                                                    // the very first ride: one thing after the other, the way up the wall comes later
export const hintOf = (id, free) => (first && id === 'transfer' ? undefined : free && FREE[id] ? { ...HINTS[id], ...FREE[id] } : HINTS[id]);
const SHOUT = {
  dayi: { start: ['Heey! Yavaş evladım!', 'Hop hop hop!', 'Çayımı döktün!'], shout: ['Gel buraya!', 'Dur, kaçma!', 'Burası yarış pisti mi?', 'Babanı tanıyorum!', 'Merdivenden inilir mi öyle?', 'O bisikleti alırım!'], throw: ['Al sana terlik!', 'Tut bunu!'], caught: ['Yakaladım!'], take: ['Yakaladım! Ver o bisikleti!', 'Bitti bu iş! İn bakayım!', 'Eve yürüyerek gidersin!', 'Bu bisiklet artık benim!'], escape: ['Eve de mi gitmeyeceksin!', 'Yarın yine geç buradan!', 'Dizlerim, dizlerim…'], hit: ['Oh olsun!', 'Nasıl nişan ama!', 'Bir tane daha var!'] },
  teyze: { shout: ['Saksılarım!', 'Aaa, terbiyesiz!', 'Yeni sildim orayı!'], hit: ['İyi mi oldu?', 'Terlik şaşmaz!'], miss: ['Terliğimi geri getir!'] }, kopek: {},
};
// Nobody says the same thing twice before everything has been said
const DECK = {}, lineOf = (kind, what) => { const L = SHOUT[kind]?.[what], k = kind + what; if (!L) return ''; if (!DECK[k]?.length) { DECK[k] = L.slice().sort(() => Math.random() - 0.5); if (L.length > 1 && DECK[k].at(-1) === DECK[k + 1]) DECK[k].reverse(); } return (DECK[k + 1] = DECK[k].pop()); };
// Two lines of about the same length, when a text has more letters than there is room for (a number stays with its word)
const fold = (s, n) => { if (s.length <= n) return esc(s); let at = -1; for (let i = s.indexOf(' '); i > 0; i = s.indexOf(' ', i + 1)) if (!/\d/.test(s[i - 1]) && (at < 0 || Math.abs(i - s.length / 2) < Math.abs(at - s.length / 2))) at = i; return at < 0 ? esc(s) : `${esc(s.slice(0, at))}<br>${esc(s.slice(at + 1))}`; };

export class UI {
  constructor(root, game) { this.root = root; this.g = game; this.scr = null; this.name = ''; this.last = {}; this.news = []; this.touch = false; this.ts = 1; this._hud(); }
  get s() { return this.g.save.d; }
  // Nobody has seen a finish line yet: such a player gets the first tips and is spared everything else
  get rookie() { return !Object.keys(this.s.best).length; }
  async init() {
    const g = this.g, on = () => { if (!this.touch) this._setTouch(true); }, skip = () => g.hurry();
    this._setTouch(); g.input.listen('press', () => { if (g.input.kind === 'touch') on(); skip(); }); addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch') on(); skip(); }, true); addEventListener('keydown', () => { if (this.touch && this.s.set.touch !== 'on') this._setTouch(false); }, true); addEventListener('resize', () => this._setTouch(this.touch));
  }
  _setTouch(v = null) { const S = this.s.set, m = S.touch, r = this.root; this.touch = m === 'on' ? true : m === 'off' ? false : v ?? matchMedia('(pointer: coarse)').matches; r.classList.toggle('touch', this.touch); r.classList.toggle('swap', !!S.swap); this.ts = (S.touchSize || 1) * (Math.min(innerWidth, innerHeight) >= 700 ? 1.25 : 1); r.style.setProperty('--ts', this.ts); if (this.g.rig && calmly()) this.g.rig.reduce = true; }

  // ---- riding display ------------------------------------------------------------------------------------------------------
  _hud() {
    const line = '<svg preserveAspectRatio="none"><path/></svg>', h = this.h = el(`<div class="hud" hidden><div class="tl"><div class="l1"><div class="score">0</div><span class="mult"></span></div><div class="flow"><i></i></div><div class="l2"><div class="speed"><span>0</span><small>km/sa</small></div><span class="lives" hidden></span><span class="state"></span></div></div>
      <div class="map">${line}${line.replace('<svg', '<svg class="done"')}<i class="ghost" hidden></i><i class="me"></i></div><div class="tr"><div class="time">0:00,0</div><div class="gears">${icon('gear')}<span>0</span>${icon('star')}</div></div><button class="pausebtn" aria-label="Duraklat">${icon('pause')}</button>
      <div class="live" hidden></div><div class="pts"></div></div>`);
    const teeth = Array.from({ length: 24 }, (_, i) => `<rect x="60.500" y="0" width="7" height="7" rx="1" transform="rotate(${i * 15 + 7.5} 64 64)"/>`).join('');
    this.pads = el(`<div class="pads"><div class="zone zl"></div><div class="zone zr"></div><div class="btn b1">${icon('back')}${icon('goleft')}</div><div class="btn b2">${icon('front')}${icon('goright')}</div><div class="stick"><i class="up">${icon('goright')}</i><i class="dn">${icon('goright')}</i><b></b></div><div class="btn b3"><svg class="ring" viewBox="0 0 128 128" aria-hidden="true">${teeth}</svg><span>ZIPLA</span></div><div class="moves">${MOVES.map(([k, n]) => `<i data-k="${k}">${trickIcon(k)}<b>${n}</b></i>`).join('')}</div></div>`); this.moves = [...this.pads.querySelectorAll('.moves i')]; this.over = el('<div class="over"></div>'); this.root.append(h, this.pads, this.over);
    const q = (s) => h.querySelector(s), b3 = this.pads.querySelector('.b3'); this.e = { score: q('.score'), flow: q('.flow i'), mult: q('.mult'), lives: q('.lives'), state: q('.state'), time: q('.time'), gears: q('.gears span'), gbox: q('.gears'), speed: q('.speed span'), live: q('.live'), pts: q('.pts'), map: q('.map svg'), done: q('.map .done'), p0: q('.map path'), p1: q('.map .done path'), dot: q('.map .me'), ghost: q('.map .ghost'), b3, act: b3.querySelector('span'), teeth: [...b3.querySelectorAll('rect')] };
    q('.pausebtn').addEventListener('click', () => this.g.pause()); this.way = new WayHud(this); this._touchZones();
  }
  _touchZones() {
    const I = this.g.input, [zl, zr] = this.pads.querySelectorAll('.zone'), [b1, b2, b3] = this.pads.querySelectorAll('.btn'), ptr = new Map();
    const side = (e) => { const a = b1.getBoundingClientRect(), b = b2.getBoundingClientRect(); return e.clientX < (Math.min(a.left, b.left) + Math.max(a.right, b.right)) / 2 ? 'left' : 'right'; };
    // the stick: it appears under the thumb; its way from there is the steering (sideways), pedal and brake (up and down), flips in the air
    const st = this.pads.querySelector('.stick'), knob = st.querySelector('b'), T = { id: null, x: 0, y: 0 }, R = () => 44 * this.ts, free = () => this.root.classList.contains('free'), curve = (v) => Math.sign(v) * Math.min(1, Math.abs(v)) ** 1.25;
    const move = (e) => { const r = R(); let dx = (e.clientX - T.x) / r, dy = (e.clientY - T.y) / r; const l = Math.hypot(dx, dy); if (l > 1.5) { T.x += (dx - dx / l * 1.5) * r; T.y += (dy - dy / l * 1.5) * r; dx *= 1.5 / l; dy *= 1.5 / l; } const m = Math.max(1, Math.hypot(dx, dy)); I.held.x = curve(dx); I.held.y = Math.abs(dy) < 0.3 ? 0 : curve(-dy); knob.style.transform = `translate(${dx / m * r}px, ${dy / m * r}px)`; };
    const down = (e) => { T.id = e.pointerId; T.x = e.clientX; T.y = e.clientY; const q = this.pads.getBoundingClientRect(); st.style.left = `${e.clientX - q.left}px`; st.style.top = `${e.clientY - q.top}px`; st.style.bottom = 'auto'; st.classList.add('on'); I.kind = 'touch'; I.emit('press', 'stick'); move(e); };
    const off = () => { T.id = null; I.held.x = I.held.y = 0; knob.style.transform = ''; st.classList.remove('on'); st.style.left = st.style.top = st.style.bottom = ''; };
    // the right thumb: the jump button, over it one button for every trick. The nearest one counts, so a thumb that is a little off still hits
    const slide = new Map(), near = (e, now) => { let best = null, d = 1e9; for (const n of [b3, ...(this.pads.classList.contains('new') ? [] : this.moves)]) { const r = n.getBoundingClientRect(), k = n === b3 ? 'action' : n.dataset.k, q = Math.hypot(Math.max(r.left - e.clientX, 0, e.clientX - r.right), Math.max(r.top - e.clientY, 0, e.clientY - r.bottom)) - (k === now ? 8 : 0); if (q < d) { d = q; best = k; } } return best; };
    const put = (id, k) => { const o = ptr.get(id); if (o === k) return; if (o) I.set(o, false, 'touch' + id); if (k) { ptr.set(id, k); I.set(k, true, 'touch' + id); } else ptr.delete(id); b1.classList.toggle('on', !!I.held.left); b2.classList.toggle('on', !!I.held.right); b3.classList.toggle('on', !!I.held.action); };
    zl.addEventListener('pointerdown', (e) => { e.preventDefault(); try { zl.setPointerCapture(e.pointerId); } catch { /* synthetic */ } if (free()) { if (T.id === null) down(e); return; } put(e.pointerId, side(e)); }); zl.addEventListener('pointermove', (e) => { if (T.id === e.pointerId) move(e); else if (ptr.has(e.pointerId)) put(e.pointerId, side(e)); });
    zr.addEventListener('pointerdown', (e) => { e.preventDefault(); try { zr.setPointerCapture(e.pointerId); } catch { /* synthetic */ } slide.set(e.pointerId, this.pads.classList.contains('air')); put(e.pointerId, near(e)); }); zr.addEventListener('pointermove', (e) => { if (ptr.has(e.pointerId) && slide.get(e.pointerId)) put(e.pointerId, near(e, ptr.get(e.pointerId))); });
    for (const z of [zl, zr]) for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) z.addEventListener(t, (e) => { if (e.pointerId === T.id) off(); slide.delete(e.pointerId); put(e.pointerId, null); }); this.pads.addEventListener('contextmenu', (e) => e.preventDefault());
    this._releasePads = () => { ptr.clear(); slide.clear(); off(); for (const b of [b1, b2, b3]) b.classList.remove('on'); };
  }
  _map() { const t = this.g.track, e = this.e, P = this.prof = profileOf(t, 100); for (const v of [e.map, e.done]) v.setAttribute('viewBox', '0 0 100 40'); const d = P.map((p, i) => `${i ? 'L' : 'M'}${(p[0] * 100).toFixed(2)} ${(4 + p[1] * 32).toFixed(2)}`).join(''); e.p0.setAttribute('d', d); e.p1.setAttribute('d', d); this.last.map = t; }
  _dot(n, pr) { const q = this.prof[Math.round(pr)] || [0, 0]; n.style.left = pr + '%'; n.style.top = `${(4 + q[1] * 32) * 2.5}%`; }
  // Writes only what has changed, into the text that is there already
  put(L, k, n, v) { if (L[k] === v) return; L[k] = v; const t = n.firstChild; if (t && t.nodeType === 3) t.data = v; else n.textContent = v; }
  // Every change of a number makes the browser lay out, paint and send a piece of the page: a quarter of the time a picture may take on a phone. Nobody reads faster than 15 numbers per
  // second, so all of them change together in every fourth picture, and the pictures between cost nothing (every: 1 for tests)
  hud(d) {
    const e = this.e, L = this.last, g = this.g, W = d.way || '', far = W === 'last' || W === 'chase', put = (k, n, v) => this.put(L, k, n, v), flip = (k, n, c, v) => { if (L[k] !== v) { L[k] = v; n.classList.toggle(c, v); } }, now = performance.now(), T = this.s.taught, read = (L.n || 0) % (this.every ?? (g.stage?.pace.T > 25 ? 2 : 4)) === 0;
    if (L.map !== g.track) this._map(); if (L.way !== W) { L.way = W; L.score = L.time = L.state = null; this.root.dataset.way = W; }
    { const had = L.shown ?? 0, ds = d.score - had; L.shown = Math.abs(ds) < 8 ? d.score : had + ds * 0.18; L.n = (L.n || 0) + 1; if (!far && read) { const s = num(L.shown); put('score', e.score, s); flip('wide', e.score, 'wide', s.length > 8); } }
    put('mult', e.mult, d.mult > 1 ? '×' + d.mult : far ? '' : 'puan'); flip('x', e.mult, 'x', d.mult > 1); if (read) { if (!far && W !== 'free') put('time', e.time, clockText(d.time)); put('speed', e.speed, String(Math.round(d.speed))); }
    // the gears count up to the star; once that is reached only their number is left, with the star beside it (there are more to be had than the trail shows)
    { const need = W || g.tour ? 0 : Math.ceil(d.gearsTotal * 0.9), full = need > 0 && d.gears >= need; put('gears', e.gears, need && !full ? `${d.gears}/${need}` : String(d.gears)); if (L.full !== full) { if (full && L.full === false) { this._star(2, 'Dişli yıldızı'); this._pop(e.gbox); } flip('full', e.gbox, 'full', full); }
      const top = !W && !g.tour && g.def?.goals.score > 0 && d.score >= g.def.goals.score; if (L.top !== top) { if (top && L.top === false) this._star(0, 'Puan yıldızı'); L.top = top; } }
    if (L.lives !== d.lives) { L.lives = d.lives; e.lives.hidden = d.lives < 0; e.lives.innerHTML = d.lives < 0 ? '' : [0, 1, 2].map((i) => icon('heart', i < d.lives ? 'on' : '')).join(''); }
    const cz = d.crazy > 0; if (this.touch) { const f = Math.round(clamp(d.flow, 0, 1) * 24); if (L.f24 !== f) { const a = L.f24 ?? 0; for (let i = Math.min(a, f); i < Math.max(a, f); i++) e.teeth[i].classList.toggle('on', i < f); L.f24 = f; } } else { const f = Math.round(clamp(d.flow, 0, 1) * 200) / 200; if (L.flow !== f) { L.flow = f; e.flow.style.transform = `scaleX(${f})`; } }
    flip('cz', this.h, 'crazy', cz); if (read) put('state', e.state, cz ? 'Deli Mod' : d.manual > 0.3 ? `Tek teker ${dec(d.manual)} sn` : W === 'last' && d.mark ? `Rekor ${num(d.mark)} m` : ''); if (read || L.way0 !== W) { L.way0 = W; this.way.draw(d); }
    const pr = read ? Math.round(d.progress * 500) / 5 : L.pr; if (L.pr !== pr) { L.pr = pr; e.done.style.clipPath = `inset(-10px ${100 - pr}% -10px -10px)`; this._dot(e.dot, pr); }
    if (read || d.ghost == null) { const gh = d.ghost == null ? null : Math.round(clamp(d.ghost, 0, 1) * 500) / 5; if (L.gh !== gh) { L.gh = gh; e.ghost.hidden = gh === null; if (gh !== null) this._dot(e.ghost, gh); } }
    // (the dayı has him: no more buttons and messages, only the two of them)
    { const halt = !!g.run?.halt; if (L.halt !== halt) { L.halt = halt; if (halt) { this.pads.classList.remove('on'); this._releasePads(); this._noTip(); this._quiet(); this.news.length = 0; clearTimeout(this._nextT); } this.h.classList.toggle('halt', halt); } }
    // (the middle belongs to one: a new trick takes it from the call before, a call that comes later keeps it)
    { const raw = d.live || ''; if (L.raw !== raw) { L.raw = raw; if (raw && this.big && !(this.big.crazy && now - this.big.t < 900)) this._quiet(); } }
    const lv = this.big ? '' : d.live || ''; if (L.live !== lv) { L.live = lv; e.live.hidden = !lv; e.live.classList.toggle('long', lv.length > 15); if (lv) { this._word(); e.live.innerHTML = `${esc(lv)}<small></small>`; } L.lp = null; } if (lv && L.lp !== d.livePts) { L.lp = d.livePts; e.live.lastElementChild.textContent = d.livePts ? '+' + num(d.livePts) : ''; }
    // nothing that is written stands on his helmet or trunk: a word in the middle that he reaches with them hangs from the left edge beside him from then on, as long as it lasts
    this.at = d; if (!lv) { L.side = L.gone = false; L.of = ''; } else { const k = d.livePts ? lv + '+' : lv, fresh = L.of !== k; if (fresh) { L.of = k; L.box = this._box(e.live, L.box); } if (L.side) L.gone ||= this._over(L.box); else if (this._hit(L.box, 6, fresh)) { L.side = true; e.live.classList.add('low'); this._box(e.live, L.box); } }
    { const B = this.big; if (B?.side) { if (!B.gone && this._over(B)) { B.gone = true; B.n.classList.add('gone'); } } else if (B && this._hit(B, 2)) this._aside(B); }
    flip('low', e.live, 'low', !!L.side); flip('away', e.live, 'gone', !!L.gone); flip('lo', this.h, 'lo', !!L.side); flip('free', this.root, 'free', !!g.run?.free);
    // one thing at a time: what has been won waits until nothing else is being read
    { const busy = !!(lv || this.big || this.cnt), told = !!this.tip; flip('busy', this.h, 'busy', busy); flip('told', this.h, 'told', told); if (busy || told || this.say) this.calm = now + 450; else if (this.news.length && now > (this.calm || 0) && now > (this.flagT || 0) && this.name === 'hud' && !e.pts.firstChild && this._calm(1.2, false)) { this.flag = { html: this.news[0], t: now }; this._slip(this.news.shift(), 'flag', 2600); this.flagT = now + 2700; }
      if (this.tip?.then && !g.input.is('action')) this._followed(); if (!told && !busy && !cz && !first && d.flow > 0.5 && d.air === 0 && !T.crazy && !this.say && !g.teach && this.s.set.help !== 'expert' && g.state === 'ride' && this._calm(3.4)) this.hint('crazy'); }
    if (this.touch) { const air = d.air > 0.12; if (L.b3 !== air) { L.b3 = air; this.pads.classList.toggle('air', air); e.act.textContent = air ? (g.run.assist ? 'HAREKET' : 'BARSPIN') : 'ZIPLA'; e.b3.classList.toggle('small', air); } flip('new', this.pads, 'new', !!this.fresh && !(T.trick >= 1));
      // lit: going on now or under the thumb; faded: no room for it any more before the landing
      const R = g.run, K = R.tricks, S = R.sim; for (const n of this.moves) { const k = n.dataset.k, on = g.input.held[k] || K.cur === k || (S.flip && (S.flip.dir > 0 ? 'flipb' : 'flipf') === k), c = on ? 'on' : air && !K.fits(k, 0.07) ? 'no' : ''; if (n.className !== c && !n.classList.contains('want')) n.className = c; } }
  }

  // ---- what is said while riding: every kind of message has one place, and only ONE message stands on the whole screen ----
  // Who may speak: fall, rush, finish > trick in the air and what it has brought > tip > neighbour > left edge. Whoever takes the word silences all below him;
  // a pennant that nobody could have read yet comes back when it is quiet again (tip: false for a tip, which only has to silence the neighbour and the edge)
  _word(tip = true) {
    const F = this.flag, t = performance.now(); if (tip && this.tip) this._noTip(); this._hush(); clearTimeout(this._nextT); clearTimeout(this._slipT); this.slip = this.flag = null;
    if (F && t < (this.flagT || 0) && t - F.t < 1200) this.news.unshift(F.html); this.flagT = 0; if (this.e.pts.firstChild) this.e.pts.replaceChildren();
  }
  // Where a word in the middle ends, and how far it reaches to both sides
  _box(n, B = {}) { B.from = n.offsetTop; B.end = B.from + n.offsetHeight; B.half = n.offsetWidth / 2; return B; }
  // The mirror opens or closes: the words have another place now
  moved() { this.last.of = ''; if (this.big) this._box(this.big.n, this.big); }
  // Does he reach it? rising: he is still on his way up, so the place where he is going to be counts (measured over seven trails: 0.8 % of the height of the screen for every metre a second, and a little more to be sure)
  _hit(B, gap, rising) { const d = this.at, m = view.w / 2; return !!d && B.end > 0 && d.top - (rising ? 0.011 * Math.max(0, d.vy || 0) * view.h : 0) < B.end + gap && d.right > m - B.half && d.left < m + B.half; }
  _aside(B) { B.side = true; B.n.classList.add('low'); this._box(B.n, B); }
  // He leans into it even there (a trick with his whole body): then it goes, the call after the landing says it all
  _over(B) { const d = this.at; return !!d && d.left < B.half * 2 && d.top < B.end && d.base > B.from; }
  // The middle: the trick, an escape, a fall. Its size comes from the number of its letters
  toast(html, cls = '', ms = 1350) {
    const was = cls === 'crash' || cls === 'crazyt' ? '' : this._unread(); this._quiet(); const key = html.split('<')[0].replace(/[!?]$/, ''), up = innerHeight > innerWidth, own = cls === 'crash' || cls === 'crazyt', long = !own && key.length > 15, t = el(`<div class="toast ${cls}${long && !/long/.test(cls) ? ' long' : ''}" style="animation-duration:${ms}ms">${html}</div>`), size = Math.min(up ? innerWidth * 0.14 : innerWidth * 0.1, 64), fit = innerWidth * 0.94 / (key.length * 0.46);
    if (!own && !long && key && fit < size) t.style.fontSize = Math.floor(fit) + 'px'; if (was) { let q = t.querySelector('small'); if (!q) t.append(q = document.createElement('small')); q.insertAdjacentHTML('beforeend', was); ms += 400; t.style.animationDuration = ms + 'ms'; if (this.just) this.just.n = t; }
    if (this.tip && !this.tip.ok && this.g.teach?.id === this.tip.id) this.g.teach = null; this._word();
    this.over.append(t); this.big = { n: t, key, t: performance.now(), crazy: cls === 'crazyt', crash: cls === 'crash' }; t.addEventListener('animationend', () => t.remove()); clearTimeout(this._bigT); this._bigT = setTimeout(() => this._quiet(), ms); if (this._hit(this._box(t, this.big), 2, true)) this._aside(this.big); return t;
  }
  // Points in the middle that nobody could have read yet (a trick, and at once the escape or the rush that came with it): their name and number, for the second line of the next call
  _unread() { const B = this.big, p = B && !B.crash && !B.crazy && performance.now() - B.t < 650 && B.n.querySelector('small')?.firstChild?.data?.match(/\+[\d.]+/); return p ? `<i>${esc(B.key)} ${p[0]}</i>` : ''; }
  _quiet() { clearTimeout(this._bigT); this.big?.n.remove(); this.big = null; }
  // The left edge: what is paid, one line; a white pennant for what has been won
  // key: the same once more (×3, ×4) only changes its number. Everything stands long enough to be read: what comes sooner waits, and only the last of them
  _slip(html, cls = 'ln', ms = 1700, key = '') {
    const t = performance.now(), S = this.slip, on = !!key && S?.key === key && t < S.t + 1600; if (cls !== 'flag' && (t < (this.flagT || 0) || this.tip || this.big || this.last.live)) return; clearTimeout(this._nextT);
    const until = Math.max(S && !on ? S.t + 700 : 0, this.say ? this.sayT + 900 : 0); if (cls !== 'flag' && t < until) { this._nextT = setTimeout(() => this._slip(html, cls, ms, key), until - t); return; } this._hush();
    const n = el(`<div class="${cls}" style="animation-duration:${ms}ms${on ? `;animation-delay:-${ms * 0.12}ms` : ''}">${html}</div>`); this.e.pts.replaceChildren(n); this.slip = { key, t }; clearTimeout(this._slipT); this._slipT = setTimeout(() => n.remove(), ms * (on ? 0.88 : 1));
  }
  _paid(name, pts) { const t = performance.now(), P = this.pay?.name === name && t - this.pay.t < 1400 ? this.pay : (this.pay = { name, n: 0, sum: 0 }); P.n++; P.sum += pts; P.t = t; return P; }
  _star(i, text) { if (!this.g.save.best(this.g.def.id)?.stars[i]) this.news.push(`${icon('star')}<span>${text}</span>`); }
  // just: what this landing has brought a moment ago. The name of the jump joins it, so that a landing is one message and not two
  landed(e) { const s = e.scored; this.just = null; if (!s?.points) return; if (s.tricks) this.just = { n: this.toast(`${esc(s.name)}<small>${GRADE[e.grade] || ''}+${num(s.points)}</small>`, e.grade), t: performance.now() }; else if (e.air >= 1.5) { this.just = { t: performance.now(), pts: s.points }; this._slip(`<span>${esc(said(s.name))}</span><b>+${num(s.points)}</b>`); } }
  crashed(e, lives) {
    const T = this.s.taught, k = 'fall:' + e.reason, [head, help] = OUCH[e.reason] || OUCH.default; let sub = help; if (lives > 0) sub = `${lives} can kaldı`; else if ((T[k] || 0) >= 2) sub = pick(JOKE); this._noTip(); if (lives === 0) { this.toast('Yolun sonu!', 'crash'); return; }
    T[k] = (T[k] || 0) + 1; T.fall = (T.fall || 0) + 1; this.g.save.write(); this.toast(`${head}<small>${sub}${T.fall < 3 ? `<br>${this.touch ? 'Dokun' : 'Boşluğa bas'}, devam et` : ''}</small>`, 'crash', 2300);
  }
  bonus(e) {
    const T = this.s.taught, B = this.big, name = said((e.name || 'Kırdın').replace(/!$/, '')); if (e.timed) { this._ring(); if (T.timed >= 3) return; T.timed = (T.timed || 0) + 1; if (this.tip?.id === 'jump') { this._answer(`Tam zamanında<br>+${num(e.points)}`); return; } }
    // its name stands in the middle already (a transfer, an escape): then the points go there as well
    if (B && B.key === name) { let s = B.n.querySelector('small'); if (!s) B.n.append(s = document.createElement('small')); if (s.firstChild?.nodeType === 3) s.firstChild.data = '+' + num(e.points); else s.prepend('+' + num(e.points)); return; }
    const J = this.just, now = J && !e.timed && !e.smash && performance.now() - J.t < 100; this.just = null; if (now && J.n?.isConnected) { J.n.lastElementChild.insertAdjacentHTML('beforeend', `<i>${esc(name)} +${num(e.points)}</i>`); if (this.big?.n === J.n) this._box(J.n, this.big); return; } if (now && J.pts) { this.slip = null; this._slip(`<span>${esc(name)}</span><b>+${num(e.points + J.pts)}</b>`); return; }
    // (one crate is no news, a row of them is)
    const P = this._paid(name, e.points); if (e.smash && P.n < 3) return; this._slip(`<span>${esc(name)}${P.n > 1 ? ' ×' + P.n : ''}</span><b>+${num(P.sum)}</b>`, 'ln', 1700, name);
  }
  _ring() { this.e.b3.classList.add('hit'); clearTimeout(this._ringT); this._ringT = setTimeout(() => this.e.b3.classList.remove('hit'), 420); }
  _pop(n) { if (!calmly()) n.animate?.([{ transform: 'none' }, { transform: 'scale(1.3)', offset: 0.35 }, { transform: 'none' }], { duration: 420, easing: 'ease-out' }); }
  gear() {}
  // (who has read three times what it does sees the trick that has brought it)
  crazy(on) { if (!on) return; const T = this.s.taught, was = this._unread(); T.rush = (T.rush || 0) + 1; const know = T.rush > 3; this.toast(`<span>DELİ MOD</span>${know && !was ? '' : `<small>${know ? was : 'Puanlar ×8, dişliler sana uçuyor'}</small>`}`, 'crazyt', know ? 1200 : 1700); }
  // Only in a race against one's own best run there is something to say: ahead (−) or behind (+)
  checkpoint(e) { const t = e.gap; if (typeof t !== 'number' || !isFinite(t)) return; this._slip(`<b>${Math.abs(t) < 0.05 ? '0,0' : (t > 0 ? '+' : '−') + dec(Math.abs(t))} sn</b><span>Ara nokta ${e.index + 1}</span>`, 'ln split', 2000); }
  respawned() { if (this.big?.crash) this._quiet(); }
  finished(r, tour) {
    this.pads.classList.remove('on'); this._releasePads(); this._noTip(); this._hush(); this.news.length = 0; clearTimeout(this._nextT); if (r?.way === 'duel') { this.toast(r.r.win ? `Kazandın!<small>${esc(r.r.foe)} geride kaldı</small>` : `${esc(r.r.foe)} kazandı<small>Bir daha dene</small>`, '', 2200); return; }
    const T = tour, why = T && { full: 'Üç canın da duruyor', back: 'Düşmedin: bir can geri geldi', fell: `${T.lives} can kaldı`, lazy: T.done ? 'Hareket yok, son can da gitti' : `${NEED} hareket yapmadın: bir can gitti` }[T.why]; this.toast(T ? `${T.stage + 1}. parkur bitti<small>${why}</small>` : 'Finiş!', '', T ? 2500 : 1900);
  }
  countdown(n) {
    this.cnt?.remove(); const g = this.g, T = g.tour, c = this.cnt = el(`<div class="count">${n || 'Sür!'}</div>`); this.over.append(c); setTimeout(() => { c.remove(); if (this.cnt === c) this.cnt = null; }, 760);
    // before the start: a newcomer learns the stick, everybody else sees what the trail still has to give
    if (g.state === 'count' && !g.run.time && n) { if (this.fresh && g.run.hand && !this.s.taught.steer) this.hint('steer'); else if (!T && !this.fresh && !this.e.pts.firstChild) { this.e.pts.innerHTML = this.aims(3); this.h.classList.toggle('aim', !!this.e.pts.firstChild); } }
    if (!n) { setTimeout(() => { this.h.classList.remove('aim'); for (const q of this.e.pts.querySelectorAll('.aims')) q.remove(); if (T && !g.run.crashes && g.run.time < 2 && this.name === 'hud') this.toast(`${T.stage + 1}. parkur<small>${T.stage ? 'Daha hızlı, daha zor' : `Düşme, her parkurda ${NEED} hareket yap`}</small>`, '', 1700); }, 780); }
  }
  // The three stars of the trail and what they want. open: only while one of them is missing
  // Side by side in one line, as long as one of them is missing
  row3(l) { const G = l?.goals, own = this.g.save.best(l?.id)?.stars || []; if (!G?.score || l.endless || (own.length && own.every(Boolean))) return ''; return `<div class="aims row3">${[`${num(G.score)} puan`, `${clockText(G.time)} altı`, `${l.gears || Math.ceil(this.g.track.total * 0.9)} dişli`].map((t, i) => `<div${own[i] ? ' class="ok"' : ''}>${icon('star', own[i] ? 'on' : '')}<span>${t}</span></div>`).join('')}</div>`; }
  // What can be won on this ride: the stars (only a race has them), the open tasks of the trail, the aim of the week. lines: at most so many
  aims(lines = 9, l = this.g.def) { const g = this.g, way = g.ways.mode?.id || 'race', s = way === 'race' ? this.row3(l) : ''; return s + (this.fresh || first ? '' : taskAims(g.ways.goals, l.id, way, lines - (s ? 1 : 0))); }
  // What the neighbours have to say, in a bubble over their heads (place(x, y): from the game, every frame)
  // One voice at a time: nobody talks into a tip, a call in the middle or a pennant, not even to say goodbye; what the dayı mutters while he runs comes only after a pause,
  // and who has just said something does not call after the slipper as well (only the warning before a slipper cuts off the sentence before it)
  shout(kind, what) {
    const t = performance.now(), end = what === 'take' || what === 'caught', rest = kind === 'dayi' && what === 'shout' ? 2400 : what === 'miss' ? 600 : -1e9; if (!end && (this.tip || this.big || this.last.live || (what !== 'throw' && what !== 'start' && this.e.pts.firstChild) || t < (this.flagT || 0) || t < (this.sayEnd || 0) + rest)) return; const s = lineOf(kind, what); if (!s) return;
    if (end) this._quiet(); this._word(); this.sayT = t; const n = this.say = el(`<div class="say${end ? ' end' : ''}">${s}</div>`), ms = what === 'take' ? 3200 : 1700; this.over.append(n); this.sayW = n.offsetWidth; this.sayAt = 0; this.sayEnd = t + ms; this._sayT = setTimeout(() => this._hush(), ms);
  }
  _hush() { clearTimeout(this._sayT); this.say?.remove(); this.say = null; }
  // The same words for the small line of a call: “Oh olsun!”
  quote(kind, what) { const s = lineOf(kind, what); this._hush(); return s && `<small><i>“${s}”</i></small>`; }
  place(x, y) { if (this.say) this.say.style.transform = `translate(-50%, -100%) translate(${Math.round(x)}px, ${Math.round(y)}px)`; }
  // A goal has been reached in the middle of the ride
  goal(q) { this.news.push(`${lineIcon('check')}<span>${fold(q.text, (Math.min(innerWidth * 0.86, 420) - 150) / 8.2)}</span><b>${icon('gear')}+${q.pay}</b>`); }
  hint(id) {
    const g = this.g, F = g.run?.free, T = this.s.taught, H = hintOf(id, F), stay = () => { clearTimeout(this._tipT); this._tipT = setTimeout(() => this._noTip(), H.key ? 4600 : 3600); }; if (!H) return false; if (this.tip?.id === id && !this.tip.ok) { stay(); return true; }
    // (nobody reads it over a fall, a rush, a trick or a call that has only just come: it is given again at the next place)
    if (this.last.live || (this.big && (this.big.crash || this.big.crazy || performance.now() - this.big.t < 450))) return false; this._noTip(); this._quiet(); this._word(false); if (H.at === 'm') this.fresh = false;
    const n = el(`<div class="tip ${H.at}${H.key === 'flipb' ? ' fb' : ''}" role="status">${this.touch || !H.keys ? '' : `<kbd>${H.keys}</kbd>`}<span>${this._lines(!this.touch && H.bar || H.text)}</span></div>`); this.over.append(n); this.tip = { id, H, n, had: T[id] || 0, t: performance.now() }; stay();
    if (!H.key) { T[id] = (T[id] || 0) + 1; g.save.write(); } for (const k of [].concat(H.key || (id === 'crazy' ? 'action' : []))) this.pads.querySelector(k === 'action' ? '.b3' : k.startsWith('flip') ? `.moves [data-k=${k}]` : F ? '.stick' : k === 'left' ? '.b1' : '.b2')?.classList.add('want');
    return true;
  }
  // ('|' in a tip: a new line on the phone, where it stands beside the thumb)
  _lines(s) { return s.replaceAll('|', this.touch ? '<br>' : ' '); }
  // Nothing to do for so many seconds: no ramp, no tip and nobody who waits (then there is time to explain something)
  // (all: false asks only for ramps and tips)
  _calm(sec, all = true) { const R = this.g.run, T = R.track, x = R.sim.x, to = x + sec * Math.max(7, R.sim.speed); if (all && R.hunter) return false; for (const q of T.marks) if (q.type === 'lip' && q.x > x && q.x < to) return false; for (const q of T.hints) if (q.x > x && q.x < to) return false; if (!all) return true; for (const q of T.hunts || []) if (q.x - 20 < to && q.x1 > x) return false; for (const q of T.people || []) if (q.x > x && q.x < to) return false; return true; }
  // From the game: the tip has been followed, or its time is up
  clearHint() { const t = this.tip; if (!t || t.ok) return; if ((this.s.taught[t.id] || 0) <= t.had && this.g.flipTip !== t.id) { this._noTip(); return; } if (t.H.then && this.g.input.is('action')) { t.then = true; t.n.lastElementChild.innerHTML = this._lines(t.H.then); t.n.querySelector('kbd')?.remove(); return; } this._followed(); }
  _followed() { const t = this.tip; t.then = false; t.ok = true; this._still(); t.n.querySelector('kbd')?.remove(); t.n.prepend(el(lineIcon('check'))); clearTimeout(this._tipT); this._tipT = setTimeout(() => this._noTip(), Math.max(700, 1500 - performance.now() + t.t)); }
  // The stick rings while a hand is at the saddle: push on now
  urge(on) { this.pads.querySelector('.stick')?.classList.toggle('want', on); }
  // What the tip was about has worked: it says so itself
  _answer(html) { const t = this.tip; if (!t.ok) this._followed(); t.n.lastElementChild.innerHTML = html; clearTimeout(this._tipT); this._tipT = setTimeout(() => this._noTip(), 1150); }
  _still() { for (const b of this.pads.querySelectorAll('.want')) b.classList.remove('want'); }
  _noTip() { clearTimeout(this._tipT); this.tip?.n.remove(); this.tip = null; this._still(); }

  // ---- screens -------------------------------------------------------------------------------------------------------------
  show(name, data) {
    this.born = performance.now();
    this.name = this.root.dataset.scr = name; this.shut(); this.scr?.remove(); this.scr = null; const ride = name === 'hud'; this.h.hidden = !(ride || name === 'pause'); this.pads.classList.toggle('on', ride); if (!ride) { this._releasePads(); this._noTip(); } if (name === 'menu' || name === 'results') { this._quiet(); this._hush(); clearTimeout(this._nextT); this.slip = this.just = null; this.cnt = null; this.over.replaceChildren(); this.e.pts.replaceChildren(); this.news.length = 0; this.last = { f24: this.last.f24 }; }
    if (ride) { const R = this.g.run; this.last.shown = R.tricks.score; this.last.full = this.last.top = undefined; if (!R.time) { this.fresh = first = this.rookie && this.s.set.help !== 'expert'; this.news.length = 0; } return; } const f = this['_' + name]; if (f) { this.scr = f.call(this, data); this.root.append(this.scr); this.scr.ready?.(); if (!this.touch) this.scr.querySelector('[data-first]')?.focus({ preventScroll: true }); }
  }
  refresh() { this._setTouch(); }
  back() { const n = this.name; if (this.shut()) return; if (n === 'privacy' || n === 'info') this.show('settings'); else if (n === 'garage') this.g.leaveGarage(); else if (n === 'goals') this.show('menu'); else if (n === 'help' && this.sub) { this.sub = false; this.show('settings'); } else if (n === 'settings' || n === 'help') this.show(this.from || 'menu'); else if (n === 'results') this.g.quit(); else if (n === 'trouble') this.scr.querySelector('[data-a=menu]')?.click(); }
  // (whoever taps twice behind the finish line means the ride, not the button of the last screen that has come up under his thumb: it listens a moment later)
  _early(e) { return e.isTrusted && this.name === 'results' && performance.now() - this.born < 450; }
  // The second tap of a double tap never presses another button that has come up where the first one was (bought, and off down the hill in the same second)
  _twice(e, b) { const l = this.tapped, t = performance.now(), a = b.dataset.a; this.tapped = { t, a, x: e.clientX, y: e.clientY }; return e.isTrusted && !!l && t - l.t < 350 && l.a !== a && Math.hypot(e.clientX - l.x, e.clientY - l.y) < 24; }
  _on(root, map) { root.addEventListener('click', (e) => { const b = e.target.closest('[data-a]'); if (!b || b.disabled || this._early(e) || this._twice(e, b)) return; const [a, v] = b.dataset.a.split(':'); this.g.sfx(a === 'back' ? 'uiBack' : 'ui'); map[a]?.(v, b, e); }); return root; }
  // A sheet over the screen that is open. shut(): closes it again → true: there was one (back button of the phone)
  sheet(title, html, map, cls = '') {
    this.shut(); const v = el('<div class="veil"></div>'), n = this._on(el(`<div class="sheet ${cls}" role="dialog" aria-modal="true" aria-label="${title.split('<')[0]}" tabindex="-1"><h2>${title}</h2>${html}</div>`), map), was = document.activeElement; v.addEventListener('click', () => { this.g.sfx('uiBack'); this.shut(); }); this.root.append(v, n); this.open = [v, n, was]; if (this.scr) this.scr.inert = true;
    n.querySelector('.on')?.scrollIntoView({ block: 'nearest' }); (this.touch ? n : n.querySelector('.on') || n).focus({ preventScroll: true }); return n;
  }
  shut() { const o = this.open; if (!o) return false; this.open = null; o[0].remove(); o[1].remove(); if (this.scr) this.scr.inert = false; if (!this.touch && o[2]?.isConnected) o[2].focus({ preventScroll: true }); return true; }

  // ---- loading: the picture of the trail, its name, and its hill that fills up on the way down ----
  // A word in the place of a picture that is still being made; → the element, to be taken away
  waits(text) { const e = el(`<div class="waits">${esc(text)}</div>`); this.scr?.append(e); return e; }
  loading(id, p) { const L = levelById(id); if (this.name !== 'loading') { this.show('loading', L); } const b = this.scr?.querySelector('.run'); if (b) b.style.clipPath = `inset(0 ${(100 - p * 100).toFixed(1)}% 0 0)`; }
  _hill(path = '', cls = '') { return `<svg class="${cls}" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"${cls === 'run' ? ' style="clip-path:inset(0 100% 0 0)"' : ''}><path d="${path || 'M0 4'}L100 101L0 101Z"/><path class="rim" d="${path}"/></svg>`; }
  _loading(L) { const T = this.g.tour, S = this.s.taught, tip = TIPS[(S.tip || 0) % TIPS.length], all = (S.tip || 0) >= TIPS.length, want = T ? '' : this.aims(all ? 9 : 1, L); if (!T) { S.tip = (S.tip || 0) + 1; this.g.save.write(); } return el(`<div class="scr home load"><div class="hero"><i class="on" style="background-image:url(${heroOf(L.id)})"></i></div><div class="top"><h1>Dik İniş</h1></div><div class="bottom">${T ? `<b>${T.stage + 1}. parkur${T.stage ? ', daha hızlı' : ''}</b>` : ''}<h2>${esc(L.name)}</h2>${want}<p class="info">${all && want ? '' : T ? (T.lives < LIVES ? 'Düşmeden bitir, bir can geri gelsin.' : 'Üç canın var, her düşüş bir can götürür.') : tip}</p><div class="hill">${this._hill(L.path, 'rest')}${this._hill(L.path, 'run')}<span>Yükleniyor</span></div></div></div>`); }
  _purse(more = '') { const n = this.g.save.stars(); return `<div class="purse"><span role="img" aria-label="${num(this.s.gears)} dişli">${icon('gear')}${num(this.s.gears)}</span><span role="img" aria-label="${n} yıldız">${icon('star')}${n}</span>${more}</div>`; }
  _stars(id) { const b = this.g.save.best(id), s = b?.stars || [], n = s.filter(Boolean).length; return `<span class="stars" role="img" aria-label="3 yıldızdan ${n} tanesi senin">${[0, 1, 2].map((i) => icon('star', s[i] ? 'on' : '')).join('')}${b && b.score >= levelById(id)?.goals.gold ? '<em>Altın</em>' : ''}</span>`; }
  // Where to go from here: the first open trail nobody has ridden yet, in riding order (stars come faster than trails: nobody is led past one), then the first one after this that
  // still has stars to give, then from the top, else just the next one
  nextFor(id) { const g = this.g, L = LEVELS.filter((l) => l.ready && !l.endless && g.unlocked(l)), i = L.findIndex((l) => l.id === id), R = [...L.slice(i + 1), ...L.slice(0, Math.max(0, i))], n = (l) => (g.save.best(l.id)?.stars || []).filter(Boolean).length; return L.find((l) => l.id !== id && !g.save.best(l.id)) || R.find((l) => n(l) < 3) || R.find((l) => g.ways.goals.next(l.id)) || R[0] || null; }
  // What the trail still wants for its stars, in a few words
  wants(l) { const b = this.g.save.best(l.id), G = l.goals, s = b?.stars || []; return [G.score && !s[0] && `${num(G.score)} puan`, G.time && !s[1] && `${clockText(G.time)} altı`, !s[2] && l.gears && `${l.gears} dişli`].filter(Boolean); }

  // ---- the first screen: one trail at a time; the next one is a swipe away ----
  _menu() {
    const g = this.g, W = g.ways, fresh = this.rookie, list = () => LEVELS.filter((l) => !l.endless && (W.fixed ? l.id === W.fixed : l.ready)), sel = () => { const L = list(); return L.find((l) => l.id === this.s.level) || L[0] || LEVELS[0]; };
    const info = (l) => {
      if (!W.open(l)) return `${lineIcon('lock')}<span>${esc(l.line)}</span>`; const race = W.pick.id === 'race' || W.pick.id === 'tour', b = g.save.best(l.id); if (!race) return `<span>${wayBest(W, l.id) || esc(l.line)}</span>`; if (!b) return `${fresh ? '' : this._stars(l.id)}<span>${esc(l.line)}</span>`;
      const w = this.wants(l), gold = b.score >= l.goals.gold, t = w.length ? null : W.goals.next(l.id); if (t) return `${this._stars(l.id)}${lineIcon('goals')}<span>${esc(t.text)}</span>`;
      return `${this._stars(l.id)}<span>${w.length && w.length < 3 ? `Eksik: ${w.join(', ')}` : `${gold || w.length ? '' : 'En iyi '}${num(b.score)} puan, ${clockText(b.time)}`}</span>`;
    };
    const n = el(`<div class="scr home"><div class="hero"></div><div class="top"><h1>Dik İniş</h1>${this._purse(`<button data-a="full" aria-label="Tam ekran">${lineIcon('full')}</button>`)}</div><div class="bottom"><div class="at"><span></span><button data-a="all"><b></b>${lineIcon('right')}</button></div><div class="names" role="tablist" aria-label="Parkur"></div><div class="info"></div><div class="wp"></div><button class="go hill" data-a="play" data-first>${this._hill()}<span></span></button><div class="nav">${g.hasGarage ? `<button data-a="garage">${lineIcon('bike')}Garaj${fresh ? '' : shopBadge(g)}</button>` : ''}<button data-a="goals">${lineIcon('goals')}Görevler${fresh ? '' : goalsBadge(W.goals)}</button><button data-a="settings">${lineIcon('set')}Ayarlar</button></div></div></div>`);
    const q = (s) => n.querySelector(s), row = q('.names'), hero = q('.hero'), go = q('.go'), [hill, rim] = go.querySelectorAll('path'); let wait = 0, late = 0;
    // the map that is loaded shows itself; every other one has a picture
    const look = (l) => { const live = g.world && !g.flat && g.def?.id === l.id; let i = [...hero.children].find((c) => c.dataset.id === l.id); if (!live && !i) { i = document.createElement('i'); i.dataset.id = l.id; i.style.backgroundImage = `url(${heroOf(l.id)})`; hero.append(i); void i.offsetWidth; } for (const c of hero.children) c.classList.toggle('on', c === i && !live); };
    const draw = () => {
      const l = sel(), need = W.open(l) ? 0 : l.need - g.save.stars(); for (const b of row.children) { const on = b.dataset.a === 'pick:' + l.id; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); } q('.at span').textContent = l.place; q('.info').innerHTML = info(l); q('.wp').innerHTML = wayPick(W, need > 0 ? 'shut' : fresh ? '' : 'day');
      const p = l.path || 'M0 4L100 30'; rim.setAttribute('d', p); hill.setAttribute('d', p + 'L100 101L0 101Z'); go.classList.toggle('shut', need > 0); go.lastElementChild.textContent = need > 0 ? `Önce ${need} yıldız topla` : 'Sür'; look(l);
    };
    const to = (b, smooth = true) => { if (!b) return; smooth = smooth && !calmly(); wait = performance.now() + (smooth ? 700 : 60); row.scrollTo({ left: b.offsetLeft - row.firstElementChild.offsetLeft, behavior: smooth ? 'smooth' : 'auto' }); clearTimeout(late); if (smooth) late = setTimeout(() => to(row.querySelector('.on'), false), 720); };
    const fill = () => { const L = list(); row.innerHTML = L.map((l) => `<button role="tab" data-a="pick:${l.id}">${esc(l.name)}</button>`).join(''); row.classList.toggle('one', L.length < 2); q('.at button').hidden = L.length < 2; q('.at b').textContent = `${L.length} parkur`; draw(); to(row.querySelector('.on'), false); };
    const choose = (id) => { if (sel().id === id) return; this.s.level = id; g.save.write(); draw(); }, step = (d) => { const b = row.querySelector('.on'), t = d > 0 ? b?.nextElementSibling : b?.previousElementSibling; if (!t) return; g.sfx('ui'); choose(t.dataset.a.slice(5)); to(t); }, jump = (id) => { choose(id); to(row.querySelector('.on')); };
    row.addEventListener('scroll', () => { if (performance.now() < wait) return; const x = row.scrollLeft, x0 = row.firstElementChild?.offsetLeft || 0; let best = null, d = 1e9; for (const b of row.children) { const e = Math.abs(b.offsetLeft - x0 - x); if (e < d) { d = e; best = b; } } if (best && d < 60) choose(best.dataset.a.slice(5)); }, { passive: true });
    let sx = null; n.addEventListener('pointerdown', (e) => { sx = e.target.closest('button, .names') ? null : [e.clientX, e.clientY]; }); n.addEventListener('pointerup', (e) => { if (!sx) return; const dx = e.clientX - sx[0], dy = e.clientY - sx[1]; sx = null; if (Math.abs(dx) > 42 && Math.abs(dx) > 1.4 * Math.abs(dy)) step(dx < 0 ? 1 : -1); }); n.addEventListener('keydown', (e) => { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') step(e.key === 'ArrowRight' ? 1 : -1); });
    fill(); document.fonts?.load('italic 800 66px "Barlow Condensed"').then(() => to(row.querySelector('.on'), false)).catch(() => {}); n.ready = () => { to(row.querySelector('.on'), false); setTimeout(async () => { const L = list(), at = L.indexOf(sel()); for (const l of [L[at + 1], L[at - 1], ...L]) if (l && n.isConnected) { const i = new Image(); i.src = heroOf(l.id); await i.decode?.().catch(() => {}); await new Promise((r) => setTimeout(r, 120)); } }, 600); };
    // a trail that still waits for its stars leads to the one where they can be had
    const play = () => { const l = sel(); if (W.open(l)) { g.play(l.id); return; } const t = this.nextFor(''); if (t) jump(t.id); };
    return this._on(n, { pick: (id, b) => { if (b.classList.contains('on')) { play(); return; } choose(id); to(b); }, play, settings: () => { this.from = 'menu'; this.show('settings'); }, goals: () => this.show('goals'), garage: () => g.garage(), full: () => g.fullscreen(),
      foe: (i) => { W.S.foe = +i; g.save.write(); draw(); }, opt: (k) => { W.S.opt[k] = !W.S.opt[k]; g.save.write(); draw(); },
      // every trail at once: a strip of its picture, its stars, what it still wants; the chosen one shows more
      all: () => { const s = g.save.stars(), nx = fresh ? null : this.nextFor(''), at = sel().id; this.sheet(`Parkurlar<small>${s - (g.save.best('sonsuz')?.stars || []).filter(Boolean).length} / ${list().length * 3} yıldız</small>`, `<div class="strips">${list().map((l) => { const open = W.open(l), on = l.id === at, need = l.need - s; return `<button data-a="spot:${l.id}" class="${on ? 'on' : ''}${open ? '' : ' shut'}" style="background-image:url(${stripOf(l.id, on)})"${on ? ' aria-current="true"' : ''}><span><b>${esc(l.name)}</b><small>${esc(l.place)}${l === nx ? '<i class="spot"></i>Sıradaki' : ''}</small></span>${!open ? `<span class="wants">${need} yıldız daha${lineIcon('lock')}</span>` : fresh || g.save.best(l.id) ? this._stars(l.id) : '<span class="wants">Yeni</span>'}${on ? `<svg class="ln" viewBox="0 0 100 34" preserveAspectRatio="none" aria-hidden="true"><path d="${l.path || ''}"/></svg>` : ''}</button>`; }).join('')}</div>`, { spot: (id) => { this.shut(); choose(id); to(row.querySelector(`[data-a="pick:${id}"]`), false); } }); },
      ways: () => this.sheet('Nasıl süreceksin?', wayList(W, sel().id, g.save.stars()), { way: (id) => { W.choose(id); this.shut(); fill(); } }, 'broad') });
  }
  _goals() { return goalsScreen(this); }
  _garage() { return garageScreen(this); }

  // ---- pages: what is read is above, the button to press is always at the bottom ----
  page(cls, html, acts, map) { return this._on(el(`<div class="scr page ${cls}"><div class="in">${html}</div>${acts ? `<div class="acts">${acts}</div>` : ''}</div>`), map); }
  head(t) { return `<div class="head"><h2>${t}</h2><button class="x" data-a="back" aria-label="Kapat">${lineIcon('x')}</button></div>`; }
  _pause() {
    // (nothing drawn yet: the phone had closed the game in the middle of a ride)
    const g = this.g, line = (a, t) => `<button data-a="${a}">${t}</button>`;
    // (on a borrowed bike it says so, and there is a way back to it in the shop)
    const B = g.tour ? null : lent(g); if (B) return this.page('low', `<h2>Deneme sürüşü</h2><p class="know">${esc(B.name)}, dükkânda ${num(g.market.price(B.id))} dişli</p>${wayPause(g.ways)}<div class="list">${line('shop', 'Bitir, dükkâna dön')}${line('re', 'Baştan, kendi bisikletinle')}${line('settings', 'Ayarlar')}${line('quit', 'Bitir, menüye dön')}</div>`, '<button class="go" data-a="go" data-first>Devam et</button>',
      { go: () => g.resume(), to: (x) => g.from(+x), re: () => { g.audio?.resume?.(); g.restart(); }, shop: () => g.shop(), quit: () => g.quit(), settings: () => { this.from = 'pause'; this.show('settings'); } });
    return this.page('low', `<h2>Mola</h2>${this.last.map ? '' : `<p>Yarım kalan sürüşün: ${esc(g.def.name)}, ${clockText(g.run.time)}</p>`}${wayPause(g.ways)}${g.tour ? '' : this.aims()}<div class="list">${g.tour ? '' : line('re', 'Baştan başla')}${line('settings', 'Ayarlar')}${line('help', 'Nasıl oynanır')}${line('quit', g.tour ? 'Turu bitir' : g.ways.mode?.loop && (g.ways.mode.far ?? g.run.metres) >= 150 ? 'Burada bitir' : 'Menüye dön')}</div>`, '<button class="go" data-a="go" data-first>Devam et</button>',
      { go: () => g.resume(), to: (x) => g.from(+x), re: () => { g.audio?.resume?.(); g.restart(); }, quit: () => g.quit(), settings: () => { this.from = 'pause'; this.show('settings'); }, help: () => { this.from = 'pause'; this.show('help'); } });
  }
  _help() {
    const t = this.touch, K = (...k) => `<span>${k.map((x) => `<kbd>${x}</kbd>`).join('')}</span>`, B = (x, c = '') => `<span><i class="big ${c}">${x}</i></span>`, easy = this.s.set.help === 'easy', jump = 'Basılı tut, rampanın ucunda bırak.', any = 'Havada bas: oyun bir hareket seçer.';
    const rows = t ? [easy ? [K(icon('goleft'), icon('goright')), 'Yerde sağa sola git, havada takla at.'] : ['<span><kbd class="st"><b></b></kbd></span>', 'Yana it: yön. Yukarı: hızlan. Aşağı: fren.'], [B('ZIPLA'), jump], [B('HAREKET'), any], [B(trickIcon('super'), 'one'), 'Kendi hareketini seç: düğmesine dokun. Soluksa yere az kalmış.']]
      : [[K('Boşluk'), `${jump} ${any}`], [K('←', '→'), easy ? 'Yerde sağa sola git, havada takla at.' : 'Yön.'], easy ? [K('↓'), 'Fren.'] : [K('↑', '↓'), 'Hızlan, fren. Havada ileri ve geri takla.'], ...(easy ? [] : [[K('Q', 'E'), 'Geri takla, ileri takla.']]), [K('1', '–', '6'), 'Kendi hareketini seç.'], [K('P', 'R'), 'Mola, baştan başla.']];
    return this.page('', `<h2>Nasıl oynanır</h2><div class="keys">${rows.map(([k, d]) => `${k}<div>${d}</div>`).join('')}</div><p class="know">Hareket yaptıkça ${t ? 'ZIPLA’nın çevresindeki halka' : 'üstteki çubuk'} dolar. Dolunca Deli Mod: puanlar ×8, dişliler sana uçar.</p><p class="know">Her parkurda üç yıldız var: puan, süre, dişli. Yıldızlar yeni parkur açar.</p>`, '<button class="go" data-a="back" data-first>Anladım</button>', { back: () => this.back() });
  }
  _settings() {
    const S = this.s.set, g = this.g, HELP = { easy: 'Pedalı oyun çevirir, takla yarım kalmaz. Puan yarım.', normal: 'Her şey sende, inişte biraz yardım var.', expert: 'Bisiklet kendi düzelmez, her iniş sana kalır.' };
    const seg = (k, t, o, small = '') => `<div class="row"><div id="s-${k}">${t}${small}</div><div class="seg seg-${k}" role="group" aria-labelledby="s-${k}">${o.map(([v, n]) => { const on = String(S[k]) === String(v); return `<button data-a="set:${k}=${v}" class="${on ? 'on' : ''}" aria-pressed="${on}">${n}</button>`; }).join('')}</div></div>`;
    // one of two: the whole row is the button
    const two = (k, t, a = 'Açık', b = 'Kapalı') => `<button class="row side" role="switch" aria-checked="${!!S[k]}" data-a="set:${k}=${!S[k]}" data-w="${a},${b}"><span>${t}</span><b class="${S[k] || a !== 'Açık' ? 'on' : ''}">${S[k] ? a : b}</b></button>`, range = (id, k, t) => `<label class="row side" for="${id}"><span>${t}</span><input id="${id}" type="range" min="0" max="1" step="0.05" value="${S[k]}" style="--v:${S[k]}" data-k="${k}"></label>`;
    const n = this.page('', `<h2>Ayarlar</h2>
      <h3>Ses</h3>${range('v1', 'sfx', 'Efektler')}${range('v2', 'music', 'Müzik')}
      <h3>Oynanış</h3>${seg('help', 'Kontrol', [['easy', 'Kolay'], ['normal', 'Normal'], ['expert', 'Uzman']], `<small class="k-now">${HELP[S.help] || ''}</small>`)}${two('swap', 'Zıpla düğmesi', 'Solda', 'Sağda')}${seg('touchSize', 'Düğme boyu', [[0.85, 'Küçük'], [1, 'Orta'], [1.2, 'Büyük']])}${two('vibrate', 'Titreşim')}${matchMedia('(pointer: coarse)').matches ? '' : seg('touch', 'Ekranda düğmeler', [['auto', 'Otomatik'], ['on', 'Açık'], ['off', 'Kapalı']])}
      <h3>Görüntü</h3>${seg('quality', 'Kalite', [['auto', 'Otomatik'], ['low', 'Düşük'], ['medium', 'Orta'], ['high', 'Yüksek'], ['ultra', 'Ultra']], `<small class="q-now">${this._now()}</small>`)}${seg('view', 'Kamera', [['auto', 'Otomatik'], ['behind', 'Arkadan'], ['side', 'Yandan']])}${seg('dist', 'Kamera uzaklığı', [['near', 'Yakın'], ['mid', 'Orta'], ['far', 'Uzak']])}${two('shake', 'Kamera sarsıntısı')}
      <div class="list sub"><button data-a="help">Nasıl oynanır</button><button data-a="privacy">Gizlilik</button><button data-a="info">Oyun bilgisi</button>${g.market?.provider ? '<button data-a="restore">Satın almaları geri yükle</button>' : ''}<button data-a="wipe">İlerlemeyi sıfırla</button></div>`, '<button class="go" data-a="back" data-first>Tamam</button>',
    { back: () => this.back(), help: () => { this.sub = true; this.show('help'); }, privacy: () => this.show('privacy'), info: () => this.show('info'), restore: async (v, b) => { if (b.disabled) return; b.disabled = true; b.textContent = 'Mağazaya soruluyor…'; const n = await g.market.again(); b.disabled = false; b.textContent = n < 0 ? 'Mağazaya ulaşılamadı. Tekrar dene' : n ? `${n} bisiklet geri geldi` : 'Geri yüklenecek bir şey yok'; }, wipe: (v, b) => { if (b.dataset.sure) { if (performance.now() - b.dataset.sure < 700) return; /* (a double tap is no answer) */ b.disabled = true; g.wipe(); } else { b.dataset.sure = performance.now(); b.textContent = 'Emin misin? Her şey silinir. Tekrar bas'; b.scrollIntoView({ block: 'nearest' }); } }, set: (kv, b) => {
      const [k, raw] = kv.split('='), v = raw === 'true' ? true : raw === 'false' ? false : isNaN(+raw) ? raw : +raw; g.set(k, v); if (k === 'help') n.querySelector('.k-now').textContent = HELP[v]; if (k === 'quality') this.quality();
      if (b.dataset.w) { const [a, z] = b.dataset.w.split(','), e = b.lastElementChild; b.dataset.a = `set:${k}=${!v}`; b.setAttribute('aria-checked', v); e.textContent = v ? a : z; e.classList.toggle('on', v || a !== 'Açık'); } else for (const c of b.parentNode.children) { c.classList.toggle('on', c === b); c.setAttribute('aria-pressed', c === b); } } });
    n.addEventListener('input', (e) => { const k = e.target.dataset.k; if (k) { e.target.style.setProperty('--v', e.target.value); g.set(k, +e.target.value); } }); return n;
  }
  // What is really drawn when the game chooses by itself. Changing it takes a moment
  _now() { const S = this.g.stage, w = { low: 'düşük', medium: 'orta', high: 'yüksek', ultra: 'ultra' }[S?.quality]; return this.s.set.quality === 'auto' && w ? `Cihazına göre seçilir, şu an ${w}.` : 'Oyun takılırsa bir alttakini seç.'; }
  quality(busy = false) { const e = this.scr?.querySelector('.q-now'); if (e) e.textContent = busy ? 'Hazırlanıyor…' : this._now(); }
  // The same facts as store/privacy/index.html in short; the shops want them inside the game too
  _privacy() { return this.page('', `<h2>Gizlilik</h2><p>Oyun senden hiçbir veri toplamaz ve hiçbir yere veri göndermez. ${this.g.market?.provider ? 'Hesap, reklam ve kullanım ölçümü yoktur. Satın almayı telefonunun mağazası yapar, kart bilgilerini biz görmeyiz.' : 'Hesap, reklam, satın alma ve kullanım ölçümü yoktur.'}</p><p>Puanların, yıldızların, dişlilerin, seçtiğin sürücü ve ayarların yalnız bu cihazda durur. Biz bunları göremeyiz.</p><p>Silmek için Ayarlar’da “İlerlemeyi sıfırla”ya bas ya da oyunu kaldır.</p><p>Politikanın tamamı ve iletişim adresi, oyunun mağaza sayfasında.</p>`, '<button class="go" data-a="back" data-first>Tamam</button>', { back: () => this.back() }); }
  // How the game runs on this phone, and where it got stuck (core/diary.js). For a player who asks for help
  _info() {
    const D = this.g.diary, A = platform.app || {}, L = D.late().slice(0, 8), E = D.events().slice(0, 5), line = ([a, b, c = '']) => `<div class="row side"><span>${esc(a)}${c ? `<small>${esc(c)}</small>` : ''}</span><b>${esc(b)}</b></div>`;
    return this.page('', `<h2>Oyun bilgisi</h2><p>Oyun takılıyorsa bunları kopyalayıp yardım isterken gönder.</p>${D.rows(this.g, A).map(line).join('')}<h3>Takıldığı yerler</h3>${L.length ? L.map(line).join('') : '<p>Son sürüşlerde takılma yok.</p>'}${E.length ? `<h3>Oyunun başına gelenler</h3>${E.map(line).join('')}` : ''}<div class="list sub"><button data-a="copy">Hepsini kopyala</button><button data-a="clear">Listeyi temizle</button></div>`, '<button class="go" data-a="back" data-first>Tamam</button>', { back: () => this.back(), clear: () => { D.clear(); this.show('info'); }, copy: async (v, b) => {
      const t = D.text(this.g, A); let ok = false; try { await navigator.clipboard.writeText(t); ok = true; } catch { const e = document.createElement('textarea'); e.value = t; e.style.cssText = 'position:fixed;opacity:0'; document.body.append(e); e.select(); try { ok = document.execCommand('copy'); } catch { /* */ } e.remove(); } b.textContent = ok ? 'Kopyalandı' : 'Kopyalanamadı. Ekran görüntüsü al'; } });
  }
  _trouble(o) { return this.page('low', `<h2>Parkur açılamadı</h2><p>Tekrar dene, olmazsa oyunu kapatıp aç. Yıldızların duruyor.</p>${o.menu ? '<div class="list"><button data-a="menu">Menüye dön</button></div>' : ''}`, '<button class="go" data-a="re" data-first>Tekrar dene</button>', { re: () => o.retry(), menu: () => o.menu() }); }

  // ---- the last screen: above what was done, below what it brought, one button for what comes next ----
  // The one line about it, the most important first: a new trail, the bike that was tried, a new piece of equipment, a new rank, or what is nearest
  _toNext({ def, r, unlocked, goals }) {
    const g = this.g, G = def.goals, won = goalsWon(goals), line = (t, i = '') => `<div class="nx">${i}<span>${t}</span></div>`; 
    // (what is new is never swallowed by something else that is new: at most two lines)
    { const L = [unlocked?.length ? line(`Yeni açıldı: ${esc(unlocked.map((l) => l.name).join(', '))}`) : '', tried(g), won ? line(won) : ''].filter(Boolean); if (L.length) return L.slice(0, 2).join(''); }
    const S = g.save.best(def.id)?.stars || [], open = []; if (def.endless) return ''; if (G.gold && r.score >= G.gold) return line('Altın derece senin!');
    if (G.time && !S[1]) open.push([(r.time / G.time - 1) * 6, `Süre yıldızına ${dec(Math.max(0.1, r.time - G.time))} saniye kaldı. ${this.touch && this.s.set.help !== 'easy' ? 'Yukarı it, hep hızlı git' : 'Hep hızlı git' /* (Kolay has no stick) */}`]); if (G.score && !S[0]) open.push([1 - r.score / G.score, `Puan yıldızına ${num(Math.max(10, G.score - r.score))} puan kaldı. Her atlayışta bir hareket yap`]);
    if (!S[2]) { const n = Math.ceil(r.gearsTotal * 0.9) - r.gears; open.push([n / r.gearsTotal * 3, `Dişli yıldızına ${Math.max(1, n)} dişli kaldı`]); } open.sort((a, b) => a[0] - b[0]); if (open.length) return line(open[0][1]);
    const t = g.tour || g.ways.mode ? null : g.ways.goals.next(def.id); if (t) return line(`Görev: ${esc(t.text)}`);
    const L = LEVELS.filter((l) => l.ready && !l.endless && !g.unlocked(l)).sort((a, b) => a.need - b.need)[0]; return L ? line(`${esc(L.name)} için ${L.need - g.save.stars()} yıldız daha`) : G.gold ? line(`Altın derece için ${num(G.gold)} puan`) : '';
  }
  // The big number runs up to what was reached
  count(n, v, unit = '') { const e = n.querySelector('.sum'); if (!e || v < 20 || calmly()) return; let t0 = 0; const go = (t) => { t0 ||= t; const k = Math.min(1, (t - t0) / 650); e.textContent = num(v * (1 - (1 - k) ** 3)) + unit; if (k < 1 && e.isConnected) requestAnimationFrame(go); }; e.textContent = 0 + unit; requestAnimationFrame(go); }
  // The page itself, for the race and for the other ways (ui/ways.js). o: { where, big, did: [lines], flag, say: words for a friend, stars, pay, next, go: button, side: buttons below }
  won(o, map) {
    const g = this.g, can = o.say && (platform.native || !!navigator.share), side = [['re', 'undo', 'Tekrar sür'], ['garage', 'bike', 'Garaj'], ['quit', 'left', 'Menü']].filter(([a]) => (a === 're' ? o.again : a !== 'garage' || g.hasGarage));
    return this.page('win' + (o.cls || ''), `<p class="where">${o.where}</p><b class="sum${String(o.big).length > 8 ? ' wide' : String(o.big).length > 6 ? ' six' : ''}${/[gjpqyçş]/.test(o.big) ? ' tail' : ''}">${o.big}</b>${o.did.filter(Boolean).map((t) => `<p class="did">${t}</p>`).join('')}${o.flag || can ? `<div class="won">${o.flag ? `<div class="flag go">${o.flag}</div>` : '<i></i>'}${can ? `<button data-a="share">Meydan oku${lineIcon('right')}</button>` : ''}</div>` : ''}${o.stars || '<div class="st3"></div>'}${o.pay}${o.next || ''}`,
      `${o.go}<div class="nav">${side.map(([a, i, t]) => `<button data-a="${a}">${lineIcon(i)}${t}</button>`).join('')}</div>`, { re: () => g.restart(), quit: () => g.quit(), garage: () => g.garage(), share: () => platform.share(`Dik İniş: ${o.say} Geçebilir misin?`), ...map });
  }
  // The button of the next ride: the hill it goes down is its upper edge, as on the first screen
  rideButton(a, text, L) { return `<button class="go${L?.path ? ' hill' : ''}" data-a="${a}" data-first>${L?.path ? this._hill(L.path) : ''}<span>${text}</span></button>`; }
  _results(R) {
    if (R.way) return wayResults(this, R);
    const g = this.g, { def, r, stars, news, earn, unlocked, was } = R, G = def.goals, S = g.save.best(def.id)?.stars || stars, need = Math.ceil(r.gearsTotal * 0.9), d = was ? r.time - was : 0;
    const st = def.endless ? STAGES.map((n, i) => [stars[i], `${n} parkur`, `${Math.min(r.stages, n)}/${n} parkur`]) : [[stars[0], `${num(G.score)} puan`, `${num(Math.max(10, G.score - r.score))} puan eksik`], [stars[1], `${clockText(G.time)} altı`, `${dec(Math.max(0.1, r.time - G.time))} sn fazla`], [stars[2], `${need} dişli`, `${Math.max(1, need - r.gears)} dişli eksik`]];
    // red: earned today or long ago; only the new ones jump in and pay
    const html = `<div class="st3">${st.map(([ok, yes, no], i) => { const fresh = news.stars?.[i], mine = ok || S[i]; return `<div class="${mine ? 'ok' : ''}${fresh ? ' new' : ''}">${icon('spider', fresh ? `" style="animation-delay:${(0.3 + i * 0.2).toFixed(1)}s` : '')}<span>${ok ? yes : mine ? 'Zaten senin' : no}${fresh ? '<i>+25</i>' : ''}</span></div>`; }).join('')}</div>`;
    const nx = def.endless ? null : this.nextFor(def.id), on = nx && nx.id !== def.id && S.some(Boolean), flag = news.first ? (def.endless ? '' : 'Parkur tamam') : G.gold && r.score >= G.gold && news.score ? 'Altın derece' : news.score ? 'Yeni rekor' : '';
    const n = this.won({ where: esc(def.name), big: num(r.score), flag, say: news.score && !news.first ? `${def.name} parkurunda ${num(r.score)} puan yaptım.` : '', stars: html, pay: goalsPay(R.goals, earn, this.s.gears), next: this._toNext(R), again: on,
      did: def.endless ? [`${r.stages} parkur<small>${clockText(r.time)}</small>`] : [`${clockText(r.time)}${was ? `<small>${Math.abs(d) < 0.05 ? 'En iyi sürenle aynı' : d < 0 ? `En iyi sürenden ${dec(-d)} sn hızlı` : `${dec(d)} sn geride`}</small>` : ''}`, bestLine(r)],
      go: on ? this.rideButton('next', `Sıradaki: ${esc(nx.name)}`, nx) : this.rideButton('re', 'Tekrar sür', def) }, { next: () => { g.save.trial = null; g.play(nx.id); } }); this.count(n, r.score); return n;
  }
}
