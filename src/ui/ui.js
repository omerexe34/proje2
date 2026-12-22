// Interface: menu, riding display, touch buttons, pause, results, settings. Plain DOM over the canvas.
import { icon } from './icons.js';
import { STAGES, LEVELS, levelById, profileOf } from '../game/levels/index.js';
import { garageScreen } from './garage.js';
import { LIVES, NEED } from '../game/tour.js';
import { clamp } from '../core/math.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (n) => Math.round(n).toLocaleString('tr-TR');
export const clockText = (t) => { const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1).replace('.', ',')}`; };
const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const pick = (a) => a[Math.floor(Math.random() * a.length)];

const GRADE = { perfect: ['Mükemmel!', 'Pürüzsüz!', 'Tereyağı gibi!'], good: ['Temiz', 'Güzel iniş', 'Tamamdır'], sketchy: ['Kıl payı!', 'Ucuz atlattın!', 'Zor tuttun!'] };
const OUCH = { head: ['Kask işe yaradı!', 'Yıldızları gördün mü?'], nose: ['Burun üstü!', 'Fazla öne yattın'], backwards: ['Fazla geri yattın', 'Sırtüstü yayla'], trick: ['Hareket yarım kaldı!', 'Eller gidona!'], hard: ['Çok sert indin!'], wall: ['Duvara tosladın!', 'O yamaç oradaydı'], fall: ['Uçurum!', 'Çok uzun yol'], avalanche: ['Çığ yuttu!', 'Kar her yerde!'], default: ['Toz yuttun!', 'Olur öyle', 'Geçmiş olsun'] };
export const HINTS = {
  steer: { key: ['left', 'right'], text: 'Sağa sola kay, dişlileri topla', keys: '← →', touch: ['goleft', 'goright'] }, jump: { key: 'action', text: 'Basılı tut, tepenin ucunda bırak', keys: 'Boşluk', touch: 'ZIPLA' }, flipB: { air: true, key: 'left', text: 'Havadayken bas: geri takla', keys: '←', touch: 'back' }, flipF: { air: true, key: 'right', text: 'Havadayken bas: ileri takla', keys: '→', touch: 'front' },
  trick: { air: true, key: 'action', text: 'Havada bas: hareket. Basılı tut: poz', keys: 'Boşluk', touch: 'HAREKET' }, fast: { key: 'right', text: 'Yerde basılı tut: daha hızlı pedal', keys: '→', touch: 'front' }, manual: { key: 'left', text: 'Yerde basılı tut: tek teker', keys: '←', touch: 'back' }, crazy: { text: 'Çubuk dolunca Deli Mod açılır' },
};

export class UI {
  constructor(root, game) { this.root = root; this.g = game; this.scr = null; this.name = ''; this.last = {}; this.toasts = 0; this.touch = false; this._hud(); }
  get s() { return this.g.save.d; }
  async init() { this._setTouch(); this.g.input.listen('press', () => { if (this.g.input.kind === 'touch' && !this.touch) this._setTouch(true); }); addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch' && !this.touch) this._setTouch(true); }, true); addEventListener('keydown', () => { if (this.touch && this.s.set.touch !== 'on') this._setTouch(false); }, true); }
  _setTouch(v = null) { const m = this.s.set.touch; this.touch = m === 'on' ? true : m === 'off' ? false : v ?? matchMedia('(pointer: coarse)').matches; this.root.classList.toggle('touch', this.touch); this.root.classList.toggle('swap', !!this.s.set.swap); this.root.style.setProperty('--ts', this.s.set.touchSize || 1); }

  // ---- riding display ------------------------------------------------------------------------------------------------------
  _hud() {
    const h = this.h = el(`<div class="hud" hidden><div class="tl"><div class="score">0</div><div class="flow"><i></i></div><div class="under"><span class="mult">×1</span><span class="lives" hidden></span><span class="state"></span></div></div>
      <div class="map"><svg preserveAspectRatio="none"><path/></svg><svg class="done" preserveAspectRatio="none"><path/></svg><i></i></div><div class="tr"><div class="time">0:00,0</div><div class="gears">${icon('gear')}<span>0</span></div></div><button class="quiet pausebtn" aria-label="Duraklat">${icon('pause')}</button>
      <div class="live" hidden></div><div class="pts"></div><div class="speed"><span>0</span><small>km/sa</small></div></div>`);
    this.pads = el(`<div class="pads"><div class="zone zl"></div><div class="zone zr"></div><div class="btn b1">${icon('back')}${icon('goleft')}</div><div class="btn b2">${icon('front')}${icon('goright')}</div><div class="btn b3">ZIPLA</div></div>`); this.over = el('<div class="over"></div>'); this.root.append(h, this.pads, this.over);
    const q = (s) => h.querySelector(s); this.e = { score: q('.score'), flow: q('.flow i'), mult: q('.mult'), lives: q('.lives'), state: q('.state'), time: q('.time'), gears: q('.gears span'), gbox: q('.gears'), speed: q('.speed span'), live: q('.live'), pts: q('.pts'), map: q('.map svg'), done: q('.map .done'), p0: q('.map path'), p1: q('.map .done path'), dot: q('.map i'), b3: this.pads.querySelector('.b3') };
    q('.pausebtn').addEventListener('click', () => this.g.pause()); this._touchZones();
  }
  _touchZones() {
    const I = this.g.input, [zl, zr] = this.pads.querySelectorAll('.zone'), [b1, b2, b3] = this.pads.querySelectorAll('.btn'), ptr = new Map();
    const side = (e) => { const a = b1.getBoundingClientRect(), b = b2.getBoundingClientRect(); return e.clientX < (Math.min(a.left, b.left) + Math.max(a.right, b.right)) / 2 ? 'left' : 'right'; };
    const put = (id, k) => { const o = ptr.get(id); if (o === k) return; if (o) I.set(o, false, 'touch' + id); if (k) { ptr.set(id, k); I.set(k, true, 'touch' + id); } else ptr.delete(id); b1.classList.toggle('on', !!I.held.left); b2.classList.toggle('on', !!I.held.right); b3.classList.toggle('on', !!I.held.action); };
    zl.addEventListener('pointerdown', (e) => { e.preventDefault(); try { zl.setPointerCapture(e.pointerId); } catch { /* synthetic */ } put(e.pointerId, side(e)); }); zl.addEventListener('pointermove', (e) => { if (ptr.has(e.pointerId)) put(e.pointerId, side(e)); });
    zr.addEventListener('pointerdown', (e) => { e.preventDefault(); try { zr.setPointerCapture(e.pointerId); } catch { /* synthetic */ } put(e.pointerId, 'action'); });
    for (const z of [zl, zr]) for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) z.addEventListener(t, (e) => put(e.pointerId, null)); this.pads.addEventListener('contextmenu', (e) => e.preventDefault());
    this._releasePads = () => { ptr.clear(); for (const b of [b1, b2, b3]) b.classList.remove('on'); };
  }
  _map() { const t = this.g.track, e = this.e, P = this.prof = profileOf(t, 100); for (const v of [e.map, e.done]) v.setAttribute('viewBox', '0 0 100 40'); const d = P.map((p, i) => `${i ? 'L' : 'M'}${(p[0] * 100).toFixed(2)} ${(4 + p[1] * 32).toFixed(2)}`).join(''); e.p0.setAttribute('d', d); e.p1.setAttribute('d', d); this.last.map = t; }
  hud(d) {
    const e = this.e, L = this.last, put = (k, n, v) => { if (L[k] !== v) { L[k] = v; n.textContent = v; } }; if (L.map !== this.g.track) this._map();
    L.shown = L.shown ?? 0; const ds = d.score - L.shown; L.shown = Math.abs(ds) < 8 ? d.score : L.shown + ds * 0.18; { const s = num(L.shown); put('score', e.score, s); if (L.wide !== s.length > 8) { L.wide = s.length > 8; e.score.classList.toggle('wide', L.wide); } } put('mult', e.mult, '×' + d.mult); put('time', e.time, clockText(d.time)); put('gears', e.gears, `${d.gears}/${d.gearsTotal}`); put('speed', e.speed, String(Math.round(d.speed)));
    if (L.lives !== d.lives) { L.lives = d.lives; e.lives.hidden = d.lives < 0; e.lives.innerHTML = d.lives < 0 ? '' : [0, 1, 2].map((i) => icon('heart', i < d.lives ? 'on' : '')).join(''); }
    const f = Math.round(clamp(d.flow, 0, 1) * 200) / 200; if (L.flow !== f) { L.flow = f; e.flow.style.transform = `scaleX(${f})`; } const cz = d.crazy > 0; if (L.cz !== cz) { L.cz = cz; this.h.classList.toggle('crazy', cz); } put('state', e.state, cz ? 'Deli Mod' : d.manual > 0.3 ? `Tek teker ${d.manual.toFixed(1).replace('.', ',')} sn` : '');
    const pr = Math.round(d.progress * 500) / 5; if (L.pr !== pr) { L.pr = pr; e.done.style.clipPath = `inset(-10px ${100 - pr}% -10px -10px)`; const q = this.prof[Math.round(pr)] || [0, 0]; e.dot.style.left = pr + '%'; e.dot.style.top = `${(4 + q[1] * 32) * 2.5}%`; }
    const lv = d.live || ''; if (L.live !== lv) { L.live = lv; e.live.hidden = !lv; e.live.classList.toggle('long', lv.length > 15); e.live.classList.toggle('low', !!d.low); L.low = !!d.low; if (lv) { const t = this.over.querySelector('.toast:not(.crazyt)'); if (t) t.remove(); } if (lv) e.live.innerHTML = `${esc(lv)}<small></small>`; L.lp = null; } if (lv && L.lp !== d.livePts) { L.lp = d.livePts; e.live.lastElementChild.textContent = d.livePts ? '+' + num(d.livePts) : ''; }
    if (lv && L.low !== !!d.low) { L.low = !!d.low; e.live.classList.toggle('low', L.low); }
    if (this.touch) { const air = d.air > 0.12; if (L.b3 !== air) { L.b3 = air; this.pads.classList.toggle('air', air); e.b3.textContent = air ? 'HAREKET' : 'ZIPLA'; e.b3.style.fontSize = air ? '21px' : ''; } }
  }
  toast(html, cls = '', ms = 1350) { const old = this.over.querySelectorAll('.toast'); for (const o of old) o.remove(); const t = el(`<div class="toast ${cls}" style="animation-duration:${ms}ms">${html}</div>`); this.over.append(t); setTimeout(() => t.remove(), ms); }
  _points(name, pts, cls = '') { const n = el(`<div class="${cls}">${esc(name)}${pts ? ` <b>+${num(pts)}</b>` : ''}</div>`); this.e.pts.append(n); while (this.e.pts.children.length > (this.root.classList.contains('behind') ? 2 : 4)) this.e.pts.firstChild.remove(); setTimeout(() => n.remove(), 1700); }
  landed(e) { const s = e.scored; if (!s?.points && e.air < 0.75) return; if (s?.points && s.name) this.toast(`${esc(s.name)}<small>${pick(GRADE[e.grade])} +${num(s.points)}</small>`, e.grade + (s.name.length > 17 ? ' long' : ''), 1350); else if (e.grade !== 'good') this.toast(`<small>${pick(GRADE[e.grade])}</small>`, e.grade, 1000); if (s?.points) this._points(s.name || 'Hava', s.points); }
  crashed(e, lives) { this.toast(lives === 0 ? 'Yolun sonu!' : pick(OUCH[e.reason] || OUCH.default) + (lives > 0 ? `<small>${lives} can kaldı</small>` : ''), 'crash', 1350); }
  bonus(e) { this._points(e.name || 'Kırdın', e.points, e.timed ? 'timed' : ''); if (e.timed) this._flash('hit', this.e.b3, 420); }
  _flash(cls, n, ms) { n.classList.remove(cls); void n.offsetWidth; n.classList.add(cls); setTimeout(() => n.classList.remove(cls), ms); }
  gear() { const g = this.e.gbox; g.classList.remove('pop'); void g.offsetWidth; g.classList.add('pop'); }
  crazy(on) { if (on) this.toast('<span>DELİ MOD</span><small>Puanlar ikiye katlandı</small>', 'crazyt', 1700); }
  checkpoint(e) { this._points(`Ara nokta ${e.index + 1}`, 0); }
  respawned() {}
  finished(r, tour) {
    this.pads.classList.remove('on'); this._releasePads(); const T = tour, why = T && { full: 'Üç canın da duruyor', back: 'Düşmedin: bir can geri geldi', fell: `${T.lives} can kaldı`, lazy: T.done ? 'Hareket yok, son can da gitti' : `${NEED} hareket yapmadın: bir can gitti` }[T.why];
    this.toast(T ? `${T.stage + 1}. harita bitti<small>${why}</small>` : 'Finiş!', T?.why === 'lazy' ? 'sketchy' : 'perfect', T ? 2500 : 1900);
  }
  countdown(n) { this.over.querySelector('.count')?.remove(); const c = el(`<div class="count">${n || 'Sür!'}</div>`); this.over.append(c); setTimeout(() => c.remove(), 760); const T = this.g.tour; if (!n && T && !this.g.run.time) setTimeout(() => { if (this.name === 'hud') this.toast(`${T.stage + 1}. harita<small>${T.stage ? 'Daha hızlı, daha zor' : `Düşme, her haritada ${NEED} hareket yap`}</small>`, '', 1700); }, 780); }
  hint(id) { const H = HINTS[id]; if (!H) return; this.clearHint(); const key = this.touch ? [].concat(H.touch || []).map((t) => `<kbd>${/^[a-z]/.test(t) ? icon(t) : t}</kbd>`).join('') : H.keys ? `<kbd>${H.keys}</kbd>` : ''; this.tip = el(`<div class="tip">${key}<span>${H.text}</span></div>`); this.over.append(this.tip); for (const k of [].concat(H.key || [])) this.pads.querySelector({ left: '.b1', right: '.b2', action: '.b3' }[k]).classList.add('want'); clearTimeout(this._tipT); this._tipT = setTimeout(() => this.clearHint(), 4200); }
  clearHint() { this.tip?.remove(); this.tip = null; for (const b of this.pads.querySelectorAll('.want')) b.classList.remove('want'); }

  // ---- screens -------------------------------------------------------------------------------------------------------------
  show(name, data) {
    this.name = name; this.scr?.remove(); this.scr = null; const ride = name === 'hud'; this.h.hidden = !(ride || name === 'pause'); this.pads.classList.toggle('on', ride); if (!ride) { this._releasePads(); this.clearHint(); } if (name === 'menu' || name === 'results') { this.over.replaceChildren(); this.last = {}; }
    if (ride) { this.last.shown = this.g.run.tricks.score; return; } const f = this['_' + name]; if (f) { this.scr = f.call(this, data); this.root.append(this.scr); this.scr.querySelector('.trail.sel')?.scrollIntoView({ block: 'nearest', inline: 'center' }); this.scr.querySelector('[data-first]')?.focus({ preventScroll: true }); }
  }
  refresh() { this._setTouch(); }
  back() { if (this.name === 'garage') this.g.leaveGarage(); else if (this.name === 'settings' || this.name === 'help') this.show(this.from || 'menu'); else if (this.name === 'results') this.g.quit(); }
  _on(root, map) { root.addEventListener('click', (e) => { const b = e.target.closest('[data-a]'); if (!b || b.disabled) return; const [a, v] = b.dataset.a.split(':'); this.g.sfx(a === 'back' ? 'uiBack' : 'ui'); map[a]?.(v, b, e); }); return root; }
  loading(id, p) { const L = levelById(id); if (this.name !== 'loading') { this.show('loading', L); } const b = this.scr?.querySelector('.bar i'); if (b) b.style.transform = `scaleX(${p})`; }
  _loading(L) { const T = this.g.tour; return el(`<div class="scr load">${T ? `<b>${T.stage + 1}. harita${T.stage ? ': daha hızlı' : ''}</b>` : ''}<h2>${esc(L.name)}</h2><p>${T ? (T.lives < LIVES ? 'Düşmeden bitir, bir can geri gelsin' : 'Üç can: her düşüş bir can götürür') : esc(L.line)}</p><div class="bar"><i style="transform:scaleX(0)"></i></div></div>`); }
  _purse() { return `<div class="purse"><span>${icon('gear')}${num(this.s.gears)}</span><span>${icon('star')}${this.g.save.stars()}</span></div>`; }
  _stars(id) { const b = this.g.save.best(id), s = b?.stars || []; return `<span class="stars ${b && b.score >= levelById(id)?.goals.gold ? 'gold' : ''}">${[0, 1, 2].map((i) => icon('star', s[i] ? 'on' : '')).join('')}</span>`; }

  _menu() {
    const g = this.g, sel = this.s.level, list = LEVELS.filter((l) => l.ready || l.soon); const card = (l) => { if (l.soon) return `<button class="trail soon" disabled><strong>${esc(l.name)}</strong><em>${esc(l.line)}</em><i>Yakında</i></button>`; const open = g.unlocked(l), b = g.save.best(l.id); return `<button class="trail ${l.id === sel ? 'sel' : ''} ${open ? '' : 'lock'}" data-a="pick:${l.id}"><i class="pic" style="background-position:0 ${LEVELS.indexOf(l) * 100 / (LEVELS.length - 1)}%"></i>${this._stars(l.id)}<strong>${esc(l.name)}</strong><em>${open ? (b ? (l.endless ? `En iyi ${num(b.score)}` : `En iyi ${num(b.score)}, ${clockText(b.time)}`) : esc(l.line)) : `${l.need} yıldızla açılır`}</em><svg class="prof" viewBox="0 0 100 34" preserveAspectRatio="none"><path d="${l.path || ''}"/></svg></button>`; };
    const n = el(`<div class="scr menu"><div class="top"><div><h1>Dik İniş</h1><p>Downhill ve freeride. Yokuş aşağı, tek nefeste.</p></div>${this._purse()}</div><div></div><div class="bottom"><div class="trails">${list.map(card).join('')}</div><div class="acts"><button class="go" data-a="play" data-first>Sür: ${esc(levelById(sel)?.name || 'Balat')}</button>${g.hasGarage ? `<button data-a="garage">${icon('helmet')}Garaj</button>` : ''}<button data-a="settings">${icon('set')}Ayarlar</button><button data-a="help">${icon('help')}Nasıl oynanır</button><button data-a="full" aria-label="Tam ekran">${icon('full')}</button></div></div></div>`);
    return this._on(n, { pick: (id, b) => { const L = levelById(id); if (!g.unlocked(L)) { g.sfx('uiDeny'); b.classList.remove('no'); void b.offsetWidth; b.classList.add('no'); b.querySelector('em').textContent = `${L.need - g.save.stars()} yıldız daha gerekli`; return; } if (this.s.level === id && b.classList.contains('sel')) { g.play(id); return; } this.s.level = id; g.save.write(); n.querySelector('.go').textContent = `Sür: ${L.name}`; for (const c of n.querySelectorAll('.trail')) c.classList.toggle('sel', c === b); b.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' }); }, play: () => g.play(this.s.level), settings: () => { this.from = 'menu'; this.show('settings'); }, help: () => { this.from = 'menu'; this.show('help'); }, garage: () => g.garage(), full: () => g.fullscreen() });
  }
  _garage() { return garageScreen(this); }
  _pause() { const g = this.g, got = g.run.taken.size + (g.tour?.sum.gears || 0); return this._on(el(`<div class="scr panel"><div class="card"><h2>Mola</h2>${got ? `<p class="got">${icon('gear')}<span>Topladığın <b>${got}</b> dişli senin</span></p>` : ''}<div class="acts col"><button class="go" data-a="go" data-first>${icon('play')}Devam et</button>${g.tour ? '' : '<button data-a="re">Baştan başla</button>'}<button data-a="settings">Ayarlar</button><button data-a="help">Nasıl oynanır</button><button data-a="quit">${g.tour ? 'Turu bitir' : 'Menüye dön'}</button></div></div></div>`), { go: () => g.resume(), re: () => { g.audio?.resume?.(); g.restart(); }, quit: () => g.quit(), settings: () => { this.from = 'pause'; this.show('settings'); }, help: () => { this.from = 'pause'; this.show('help'); } }); }
  _help() {
    const t = this.touch, K = (...k) => `<span>${k.map((x) => `<kbd>${x}</kbd>`).join('')}</span>`;
    const rows = t ? [[K('ZIPLA'), 'Basılı tut, tepenin ucunda bırak: zıplarsın'], [K('HAREKET'), 'Aynı düğme havada hareket yapar. Basılı tutarsan poz uzar'], [K(icon('goleft'), icon('goright')), 'Yerde sola ve sağa kayarsın'], [K(icon('back'), icon('front')), 'Havada aynı düğmeler geri ve ileri takla atar']]
      : [[K('Boşluk'), 'Basılı tut, tepenin ucunda bırak: zıplarsın'], [K('Boşluk'), 'Havada hareket yapar. Basılı tutarsan poz uzar'], [K('←', '→'), 'Yerde sola ve sağa, havada geri ve ileri takla'], [K('↓'), 'Fren'], [K('1', '2', '3', '4', '5', '6'), 'İstersen belirli bir hareketi kendin seç'], [K('P'), 'Mola'], [K('R'), 'Baştan']];
    return this._on(el(`<div class="scr panel"><div class="card"><button class="x" data-a="back" aria-label="Kapat">×</button><h2>Nasıl oynanır</h2><p>Bisiklet kendi pedal çeviriyor. Senin işin havada gösteri yapmak.</p><div class="keys">${rows.map(([k, d]) => `${k}<div>${d}</div>`).join('')}</div><p style="margin-top:16px">Hareketler sarı çubuğu doldurur. Dolunca <b>Deli Mod</b> açılır: hızlanırsın, puanlar ikiye katlanır, dişliler sana uçar.</p><p>Her haritada üç yıldız var: puan, süre ve dişlilerin %90’ı. Yıldızlar yeni haritaları açar.</p><div class="acts"><button class="go" data-a="back" data-first>Anladım</button></div></div></div>`), { back: () => this.back() });
  }
  _settings() {
    const S = this.s.set, g = this.g, seg = (k, o) => `<div class="seg">${o.map(([v, n]) => `<button data-a="set:${k}=${v}" class="${String(S[k]) === String(v) ? 'on' : ''}">${n}</button>`).join('')}</div>`;
    const n = el(`<div class="scr panel"><div class="card"><button class="x" data-a="back" aria-label="Kapat">×</button><h2>Ayarlar</h2><div style="margin-top:12px">
      <div class="row"><div>Zorluk<small>Kolay: oyun sana yardım eder. Usta: yardım yok, düşersen ara noktadan.</small></div>${seg('help', [['easy', 'Kolay'], ['normal', 'Normal'], ['expert', 'Usta']])}</div>
      <label class="row" for="v1"><span>Efekt sesi</span><input id="v1" type="range" min="0" max="1" step="0.05" value="${S.sfx}" data-k="sfx"></label><label class="row" for="v2"><span>Müzik</span><input id="v2" type="range" min="0" max="1" step="0.05" value="${S.music}" data-k="music"></label>
      <div class="row"><div>Görüntü kalitesi</div>${seg('quality', [['auto', 'Otomatik'], ['low', 'Düşük'], ['medium', 'Orta'], ['high', 'Yüksek']])}</div><div class="row"><div>Kamera sarsıntısı</div>${seg('shake', [[true, 'Açık'], [false, 'Kapalı']])}</div>
      <div class="row"><div>Kamera<small>Otomatik: telefon dikse arkadan, yatıksa yandan.</small></div>${seg('view', [['auto', 'Otomatik'], ['behind', 'Arkadan'], ['side', 'Yandan']])}</div><div class="row"><div>Dokunmatik düğmeler</div>${seg('touch', [['auto', 'Otomatik'], ['on', 'Açık'], ['off', 'Kapalı']])}</div><div class="row"><div>Düğme boyu</div>${seg('touchSize', [[0.85, 'Küçük'], [1, 'Orta'], [1.2, 'Büyük']])}</div><div class="row"><div>Düğme yeri</div>${seg('swap', [[false, 'Zıpla sağda'], [true, 'Zıpla solda']])}</div><div class="row"><div>Titreşim</div>${seg('vibrate', [[true, 'Açık'], [false, 'Kapalı']])}</div>
      </div><div class="acts"><button class="go" data-a="back" data-first>Tamam</button><button data-a="wipe">İlerlemeyi sıfırla</button></div></div></div>`);
    n.addEventListener('input', (e) => { const k = e.target.dataset.k; if (k) g.set(k, +e.target.value); });
    return this._on(n, { back: () => this.back(), wipe: (v, b) => { if (b.dataset.sure) { b.disabled = true; g.wipe(); } else { b.dataset.sure = 1; b.textContent = 'Emin misin? Tekrar bas'; b.scrollIntoView({ block: 'nearest' }); } }, set: (kv, b) => { const [k, raw] = kv.split('='), v = raw === 'true' ? true : raw === 'false' ? false : isNaN(+raw) ? raw : +raw; g.set(k, v); for (const c of b.parentNode.children) c.classList.toggle('on', c === b); } });
  }
  _trouble(o) { return this._on(el(`<div class="scr panel"><div class="card"><h2>Harita yüklenemedi</h2><p>Bağlantı kopmuş olabilir. İlerlemen kayıtlı.</p><div class="acts col"><button class="go" data-a="re" data-first>Tekrar dene</button>${o.menu ? '<button data-a="menu">Menüye dön</button>' : ''}</div></div></div>`), { re: () => o.retry(), menu: () => o.menu() }); }
  // One line about what to do next: the locked trail that needs the fewest stars, and the open goal of this ride that was missed by the least
  _toNext({ def, r }) {
    const g = this.g, G = def.goals, line = (t) => `<div class="unl soft">${icon('star')}<span>${t}</span></div>`; if (G.gold && r.score >= G.gold) return line('<b>Altın yıldızlar senin!</b>');
    const L = LEVELS.filter((l) => l.ready && !g.unlocked(l)).sort((a, b) => a.need - b.need)[0], S = g.save.best(def.id)?.stars || [], open = [];
    if (G.score && !S[0]) open.push([1 - r.score / G.score, `${num(Math.max(10, G.score - r.score))} puan kaldı`]); if (G.time && !S[1]) open.push([(r.time / G.time - 1) * 6, `${Math.max(0.1, r.time - G.time).toFixed(1).replace('.', ',')} saniye daha hızlı ol`]);
    if (!def.endless && !S[2]) { const n = Math.ceil(r.gearsTotal * 0.9) - r.gears; open.push([n / r.gearsTotal * 3, `${Math.max(1, n)} dişli kaldı`]); } open.sort((a, b) => a[0] - b[0]);
    if (!L) return open.length ? '' : G.gold ? line(`Altın yıldızlar için <b>${num(G.gold)}</b> puan`) : ''; const other = LEVELS.find((l) => l.ready && !l.endless && l !== def && g.unlocked(l) && (g.save.best(l.id)?.stars || []).filter(Boolean).length < 3);
    return line(`<b>${esc(L.name)}</b> için ${L.need - g.save.stars()} yıldız daha${open.length ? ': ' + open[0][1] : other ? `: ${esc(other.name)} haritasını dene` : ''}`);
  }
  _results(R) {
    const g = this.g, { def, r, stars, news, earn, unlocked } = R, G = def.goals, goals = [[num(G.score) + ' puan', stars[0], num(r.score)], [clockText(G.time) + ' altı', stars[1], clockText(r.time)], ['Dişlilerin %90’ı', stars[2], `${r.gears}/${r.gearsTotal}`]];
    if (def.endless) goals.splice(0, 3, ...STAGES.map((n, i) => [n + ' harita', stars[i], `${Math.min(r.stages, n)}/${n}`]));
    const next = LEVELS[LEVELS.indexOf(def) + 1], canNext = next?.ready && !next.endless && g.unlocked(next); const facts = [['En iyi hareket', r.bestTrickName ? `${r.bestTrickName}` : 'Yok'], ['Hareket', r.tricks], ['En uzun hava', `${(r.maxAir || 0).toFixed(1).replace('.', ',')} sn`], ['En yüksek hız', `${Math.round(r.maxSpeed * 3.6)} km/sa`], ['Mükemmel iniş', r.perfect ?? 0], ['Düşüş', r.crashes]];
    return this._on(el(`<div class="scr panel"><div class="card res"><div class="tape"></div><div class="big"><div><h2>${esc(def.name)}</h2><b>${num(r.score)}</b></div><div>${news.score && !news.first ? '<span class="new">Yeni rekor</span>' : ''}<div class="purse" style="background:none;padding:8px 0 0">${`<span>${icon('gear')}+${num(earn)}</span>`}</div></div></div><div class="goals">${goals.map(([t, ok, v], i) => `<div class="goal ${ok ? 'ok' : ''}">${icon('star', '" style="animation-delay:' + (0.25 + i * 0.22) + 's')}<b>${v}</b><span>Hedef: ${t}</span></div>`).join('')}</div>${unlocked.length ? `<div class="unl">Yeni parkur açıldı: ${esc(unlocked.map((l) => l.name).join(', '))}</div>` : this._toNext(R)}<div class="facts">${facts.map(([k, v]) => `<div><b>${esc(v)}</b>${k}</div>`).join('')}</div><div class="acts">${canNext ? '<button class="go" data-a="next" data-first>Sonraki parkur</button><button data-a="re">Tekrar</button>' : '<button class="go" data-a="re" data-first>Tekrar sür</button>'}${g.hasGarage ? '<button data-a="garage">Garaj</button>' : ''}<button data-a="quit">Menü</button></div></div></div>`), { re: () => g.restart(), next: () => g.next(), quit: () => g.quit(), garage: () => g.garage() });
  }
}
