// The diary of late pictures: when the screen stood still for a moment, on which trail, at which metre and why. It stays on this phone and is sent nowhere; the player can look at it
// and copy it (Ayarlar, Oyun bilgisi), so that somebody can help him. Writes nothing while riding, only when the ride is over.
//   picture()       after every picture of the game, wait() after every refresh of the screen while something is loading
//   note()          what happens in the ride, event() what happens to the game: another quality level, a lost graphics chip, a mistake in the code
//   load(), loaded()  a map begins to load, and is there
const KEY = 'dik-inis-tani', HERE = 'dik-inis-acik', LONG = 55, KEEP = 12, BOX = [10, 14, 20, 28, 40, 55, 100, 250];      // BOX: pictures are counted by how long they stood, in ms; one more box for the rest
const WHY = { yeni: 'yeni model ya da gölge hazırlandı', oyun: 'oyunun hesabı uzun sürdü', yazi: 'ekrandaki yazılar hazırlandı', temizlik: 'bellek temizlendi', cip: 'grafik çipi yetişemedi', telefon: 'telefon resmi geç gösterdi' };
const NAMES = { low: 'Düşük', medium: 'Orta', high: 'Yüksek', ultra: 'Ultra' }, dec = (v, n = 2) => v.toFixed(n).replace('.', ','), sec = (ms) => `${dec(ms / 1000)} sn`, when = () => new Date(Date.now() - new Date().getTimezoneOffset() * 6e4).toISOString().slice(5, 16).replace('T', ' ');
const blank = () => ({ n: 0, ms: 0, late: 0, worst: 0, h: new Array(BOX.length + 1).fill(0), list: [], other: [], loads: [], ev: [] });
export class Diary {
  constructor() {
    this.d = blank(); try { Object.assign(this.d, JSON.parse(localStorage.getItem(KEY)) || {}); } catch { /* nothing kept */ } this.on = this.dirty = false; this.t = this.js = 0; this.c = [0, 0, 0]; this.o = [0, 0, 0]; this.k = [0, 0, 0]; this.did = ''; this.didT = 0; this.last = null; this.lastT = -1e9; this.L = null; this.mist = new Set();
    // what the page itself knows about a long picture arrives a little later: how long its scripts and its layout took, and that the memory has been swept (a thing nobody holds is gone)
    const see = (type, f) => { try { if (PerformanceObserver.supportedEntryTypes.includes(type)) { new PerformanceObserver((L) => { for (const x of L.getEntries()) f(x); }).observe({ type }); return true; } } catch { /* an older web view */ } return false; };
    see('long-animation-frame', (x) => this._page(x.startTime, x.duration, x)) || see('longtask', (x) => this._page(x.startTime, x.duration, null));
    try { const R = this.sweep = new FinalizationRegistry(() => { R.register({}, 0); const e = this.last; if (e && performance.now() - this.lastT < 400 && (e.why === 'oyun' || e.why === 'telefon')) e.why = 'temizlik'; }); R.register({}, 0); } catch { /* the same */ }
    try { addEventListener('error', (e) => this.wrong(e.error || e.message)); addEventListener('unhandledrejection', (e) => this.wrong(e.reason)); addEventListener('visibilitychange', () => this._here()); addEventListener('pagehide', () => this._here(true)); } catch { /* not in a page */ }
    // the mark is taken away whenever the player leaves the game: when it is still there, the game has been closed from under his hands
    try { const s = localStorage.getItem(HERE); if (s) this.event('kapandı', `Oyun açıkken kapandı (${s})`); this.place = 'açılış'; this._here(); } catch { /* */ }
  }
  _here(gone = document.hidden) { try { if (gone) localStorage.removeItem(HERE); else localStorage.setItem(HERE, this.place); } catch { /* */ } }
  // Where the player is now ('menü', 'Balat, sürüş' …); never called while riding
  at(place) { if (place !== this.place) { this.place = place; this._here(); } }
  // An event of the ride (a gate, a landing, a tip …): what was going on when it got stuck
  note(what, now) { this.did = what; this.didT = now; }
  // Something that happened to the game. now: write it down at once, the page may be gone in a moment
  event(k, t, now = false) { const E = this.d.ev; E.unshift({ k, t, d: when() }); if (E.length > 16) E.pop(); this.dirty = true; if (now) this._keep(); }
  // A mistake in the code, each one once
  wrong(e) { const t = `${e?.message || e} ${(e?.stack || '').split('\n').find((l) => /\.js/.test(l))?.trim().replace(/^at |https?:\/\/[^/]+\//g, '') || ''}`.trim().slice(0, 160); if (this.mist.has(t) || this.mist.size > 4) return; this.mist.add(t); this.event('hata', t); }
  // After every picture. riding: only then it counts; now: start of this picture, end: when our own work for it was done; I: renderer.info; g: the game
  picture(riding, now, end, I, g) {
    const c = this.c, dt = now - this.t, was = this.on, P = g.stage.pace; this.t = now; this.on = riding; c[0] = I.programs?.length || 0; c[1] = I.memory.textures; c[2] = I.memory.geometries;
    if (riding && was && dt < 6e4) {
      // the rhythm of the screen: a phone that saves its battery shows 30 pictures per second, and none of them is late
      const d = this.d, T = Math.max(16.7, P.T, P.steady > P.T * 1.2 && P.gpu > 0 && P.gpu < P.T * 0.85 ? P.steady : 0); d.n++; d.ms += dt; this.dirty = true; let b = 0; while (b < BOX.length && dt > BOX[b]) b++; d.h[b]++; if (dt > T * 1.6) d.late++; if (dt > d.worst) d.worst = Math.round(dt);
      if (dt > Math.max(LONG, T * 2.4)) this._long(d.list, KEEP, dt, now, g);
    } else if (!riding) { if (dt > 120 && dt < 1e4 && !was && this.t0 === g.state) this._long(this.d.other, 5, dt, now, g); if (this.dirty) this._keep(); }
    this.t0 = g.state; for (let i = 0; i < 3; i++) { this.o[i] = was === riding ? Math.max(0, c[i] - this.k[i]) : 0; this.k[i] = c[i]; } this.js = end - now;
  }
  // The picture before was the slow one: its own work, and what was new in it. The list keeps the longest ones
  _long(L, keep, dt, now, g) {
    const o = this.o, S = g.stage, P = S.pace, R = g.run, gpu = P.gpu, ride = L === this.d.list, e = this.last = { l: ride ? g.def?.name || '' : `${g.def?.name || ''} ${{ menu: 'menü', garage: 'garaj', pause: 'durak', finish: 'bitiş', results: 'sonuç' }[g.state] || g.state}`, x: Math.round(R?.sim.x || 0), ms: Math.round(dt), js: Math.round(this.js), why: o[0] + o[1] + o[2] > 0 ? 'yeni' : this.js > dt * 0.55 ? 'oyun' : gpu > P.T ? 'cip' : 'telefon', n: o.join('/'), q: S.quality, s: Math.round(P.scale * 100), g: Math.round(gpu), hz: Math.round(1000 / P.D), a: now - this.didT < 1200 ? this.did : '', d: when() };
    this.lastT = now; L.unshift(e); this.dirty = true; if (L.length > keep) { let k = 0; L.forEach((q, i) => { if (q.ms <= L[k].ms) k = i; }); L.splice(k, 1); }
  }
  // The page's own report of a long picture: x.scripts, layout. It belongs to the entry whose time it covers
  _page(t, ms, x) {
    const e = this.last; if (!e || t > this.lastT || t + ms < this.lastT - e.ms) return; if (!x) { e.p = `sayfa ${Math.round(ms)}`; return; }
    const S = [...(x.scripts || [])].sort((a, b) => b.duration - a.duration), js = S.reduce((a, s) => a + s.duration, 0), look = x.styleAndLayoutStart ? t + ms - x.styleAndLayoutStart : 0, m = S[0]; e.p = `sayfa ${Math.round(ms)}: betik ${Math.round(js)}${m && m.duration > 5 ? ` (${m.sourceFunctionName || m.invoker || '?'})` : ''}, yazı ${Math.round(look)}`;
    if (e.why === 'telefon' || e.why === 'cip') e.why = look > e.ms * 0.45 ? 'yazi' : js > e.ms * 0.55 ? 'oyun' : e.why;
  }
  // Loading: how long, and how long the screen stood still at the worst
  load(name) { this.L = { l: name, t: performance.now(), still: 0 }; }
  wait(now) { const L = this.L, dt = now - this.t; this.t = now; this.on = false; this.t0 = ''; if (L && dt < 15e3 && dt > L.still && now - dt > L.t) L.still = dt; }
  loaded(g) { const L = this.L, b = g.benchLog?.at(-1)?.[1]; this.L = null; if (!L) return; const D = this.d.loads; D.unshift({ l: L.l, ms: Math.round(performance.now() - L.t), still: Math.round(L.still), q: g.level, s: Math.round(g.stage.pace.scale * 100), c: b ? Math.round(b.chip * 10) / 10 : 0, d: when() }); if (D.length > 6) D.pop(); this.dirty = true; }
  _keep() { this.dirty = false; const d = this.d; if (d.n > 40000) { d.n *= 0.5; d.ms *= 0.5; d.late *= 0.5; d.h = d.h.map((v) => v * 0.5); } try { localStorage.setItem(KEY, JSON.stringify(d)); } catch { /* full */ } }
  clear() { this.d = blank(); this.last = null; this.dirty = false; try { localStorage.removeItem(KEY); } catch { /* */ } }
  // What the page shows: [[name, value]…] and the late pictures in words
  rows(g, app) {
    const d = this.d, S = g.stage, R = S.renderer, x = R.getContext(), e = x.getExtension('WEBGL_debug_renderer_info'), U = navigator.userAgent, c = R.domElement, i = /iPhone|iPad/.exec(U), v = /OS (\d+)[_.](\d+)/.exec(U), a = /Android (\d+)[^;)]*;\s*([^;)]+?)(?: Build|[;)])/.exec(U), n = d.loads[0];
    const chip = String((e ? x.getParameter(e.UNMASKED_RENDERER_WEBGL) : x.getParameter(x.RENDERER)) || '?').replace(/^ANGLE \((.*)\)$/, '$1').split(', '), name = (chip[1] || chip[0]).replace(/\((TM|R)\)\s*/g, '').slice(0, 26);
    return [['Sürüm', app.version ? `${app.version} (${app.build})` : 'Tarayıcı'], ['Telefon', a ? `${a[2]}, Android ${a[1]}` : i ? `${i[0]}, iOS ${v ? v[1] + '.' + v[2] : ''}` : navigator.platform || '?'], ['Grafik çipi', name], ['Ekran', `${Math.round(screen.width * devicePixelRatio)} × ${Math.round(screen.height * devicePixelRatio)}, ${Math.round(1000 / S.pace.D)} Hz`], ['Çizilen resim', `${S.W || c.width} × ${S.H || c.height}, ${NAMES[S.quality]}`],
      ['Ortalama hız', d.n ? `${Math.round(d.n / d.ms * 1000)} kare/sn` : 'Henüz sürüş yok'], ['Geç kalan kareler', d.n ? `%${dec(d.late / d.n * 100, 1)}` : '0'], ['En uzun bekleme', sec(d.worst)], ...(n ? [['Son yükleme', sec(n.ms)]] : [])];
  }
  late() { return this.d.list.map((e) => [`${e.l} ${e.x} m`, sec(e.ms), WHY[e.why], e]); }
  events() { return this.d.ev.filter((e) => e.k !== 'hata').map((e) => [e.t, e.d]); }
  text(g, app) {
    const d = this.d, S = g.stage, U = navigator.userAgent, n = Math.max(1, d.n), more = (e) => `[${e.js} ms, ${e.n}, ${e.q} %${e.s}${e.g ? `, çip ${e.g} ms` : ''}${e.hz ? `, ${e.hz} Hz` : ''}${e.p ? ', ' + e.p : ''}${e.a ? ', ' + e.a : ''}]`, part = (t, L) => (L.length ? `\n${t}:\n${L.join('\n')}` : '');
    return `Dik İniş, oyun bilgisi\n${this.rows(g, app).map((r) => r.join(': ')).join('\n')}\nTarayıcı: ${/(?:Chrome|Version)\/[\d.]+/.exec(U)?.[0] || U.slice(0, 80)}, ${navigator.hardwareConcurrency || '?'} çekirdek, ${navigator.deviceMemory || '?'} GB\nBoyut: %${Math.round(S.pace.scale * 100)} (en çok ${S.full?.join(' × ')})\nDüzen: ${S.pace.every > 1 ? `${S.pace.every} yenilemede bir kare` : 'her yenilemede bir kare'}, çip ${dec(S.pace.gpu || 0, 1)} ms, sayfa ${dec(S.pace.J || 0, 1)} ms\nResimler: ${S.pics.packs ? 'sıkıştırılmış' : 'düz'}, ${Math.round(S.pics.bytes / 1e6)} MB${S.quick?.block.off ? ', sayılar tek tek' : ''}\nHazır modeller: ${((t) => (t ? `${t.found} / ${t.found + t.made}, ${Math.round(t.ms)} ms` : 'yok'))(globalThis.__told)}\nKareler: ${d.h.map((v, i) => (v ? `${i < BOX.length ? '≤' + BOX[i] : '>' + BOX.at(-1)} ms %${dec(v / n * 100, v / n < 0.01 ? 2 : 0)}` : '')).filter(Boolean).join(', ') || 'yok'}`
      + (part('Takılmalar', this.late().map(([w, t, y, e]) => `${e.d} ${w}: ${t}, ${y} ${more(e)}`)) || '\nTakılmalar: yok') + part('Sürüş dışında', d.other.map((e) => `${e.d} ${e.l}: ${sec(e.ms)}, ${WHY[e.why]} ${more(e)}`)) + part('Yüklemeler', d.loads.map((e) => `${e.d} ${e.l}: ${sec(e.ms)}, en uzun duruş ${sec(e.still)} [${e.q} %${e.s}${e.c ? `, çip ${dec(e.c, 1)} ms` : ''}]`)) + part('Olaylar', d.ev.map((e) => `${e.d} ${e.t}`));
  }
}
