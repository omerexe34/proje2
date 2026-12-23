// The diary of late pictures: when the screen stood still for a moment, on which trail, at which metre and why. It stays on this phone and is sent nowhere; the player can look at it
// and copy it (Ayarlar, Oyun bilgisi), so that somebody can help him. Writes nothing while riding, only when the ride is over.
const KEY = 'dik-inis-tani', LATE = 28, LONG = 55, KEEP = 12, WHY = { yeni: 'yeni model ya da gölge hazırlandı', oyun: 'oyunun hesabı uzun sürdü', temizlik: 'bellek temizlendi', telefon: 'telefon resmi geç gösterdi' };
export class Diary {
  constructor() { this.d = { n: 0, ms: 0, late: 0, worst: 0, list: [] }; try { Object.assign(this.d, JSON.parse(localStorage.getItem(KEY)) || {}); } catch { /* nothing kept */ } this.on = this.dirty = false; this.t = this.js = this.heap = 0; this.c = [0, 0, 0]; this.o = [0, 0, 0]; this.k = [0, 0, 0]; this.did = ''; this.didT = 0; }
  // An event of the ride (a gate, a landing, a tip …): what was going on when it got stuck
  note(what, now) { this.did = what; this.didT = now; }
  // After every picture. riding: only then it counts; now: start of this picture, end: when our own work for it was done; I: renderer.info; g: the game
  picture(riding, now, end, I, g) {
    const c = this.c, dt = now - this.t, m = performance.memory?.usedJSHeapSize || 0, was = this.on; this.t = now; this.on = riding; c[0] = I.programs?.length || 0; c[1] = I.memory.textures; c[2] = I.memory.geometries;
    if (riding && was && dt < 5000) {
      const d = this.d, o = this.o; d.n++; d.ms += dt; this.dirty = true; if (dt > LATE) d.late++; if (dt > d.worst) d.worst = Math.round(dt);
      // the picture before was the slow one: its own work, and what was new in it
      if (dt > LONG) { const fresh = o[0] + o[1] + o[2] > 0, why = fresh ? 'yeni' : this.js > dt * 0.55 ? (m && m < this.heap - 2e6 ? 'temizlik' : 'oyun') : 'telefon', e = { l: g.def?.name || '', x: Math.round(g.run?.sim.x || 0), ms: Math.round(dt), js: Math.round(this.js), why, n: o.join('/'), q: g.stage.quality, s: Math.round(g.stage.pace.scale * 100), a: now - this.didT < 1200 ? this.did : '', d: new Date().toISOString().slice(5, 16).replace('T', ' ') }; d.list.unshift(e); if (d.list.length > KEEP) { let k = 0; d.list.forEach((q, i) => { if (q.ms <= d.list[k].ms) k = i; }); d.list.splice(k, 1); } }
    } else if (!riding && this.dirty) { this.dirty = false; if (this.d.n > 40000) { const k = 0.5; this.d.n *= k; this.d.ms *= k; this.d.late *= k; } try { localStorage.setItem(KEY, JSON.stringify(this.d)); } catch { /* full */ } }
    for (let i = 0; i < 3; i++) { this.o[i] = was && riding ? Math.max(0, c[i] - this.k[i]) : 0; this.k[i] = c[i]; } this.js = end - now; this.heap = m;
  }
  clear() { this.d = { n: 0, ms: 0, late: 0, worst: 0, list: [] }; this.dirty = false; try { localStorage.removeItem(KEY); } catch { /* */ } }
  // What the page shows: [[name, value]…] and the late pictures in words
  rows(g, app) {
    const d = this.d, S = g.stage, R = S.renderer, x = R.getContext(), e = x.getExtension('WEBGL_debug_renderer_info'), U = navigator.userAgent, c = R.domElement, i = /iPhone|iPad/.exec(U), v = /OS (\d+)[_.](\d+)/.exec(U), a = /Android (\d+)[^;)]*;\s*([^;)]+?)(?: Build|[;)])/.exec(U), q = { low: 'Düşük', medium: 'Orta', high: 'Yüksek', ultra: 'Ultra' }[S.quality];
    const chip = String(e ? x.getParameter(e.UNMASKED_RENDERER_WEBGL) : x.getParameter(x.RENDERER)).replace(/^ANGLE \((.*)\)$/, '$1').split(', '), name = (chip[1] || chip[0]).replace(/\((TM|R)\)\s*/g, '').slice(0, 26);
    return [['Sürüm', app.version ? `${app.version} (${app.build})` : 'Tarayıcı'], ['Telefon', a ? `${a[2]}, Android ${a[1]}` : i ? `${i[0]}, iOS ${v ? v[1] + '.' + v[2] : ''}` : navigator.platform || '?'], ['Grafik çipi', name], ['Ekran', `${Math.round(screen.width * devicePixelRatio)} × ${Math.round(screen.height * devicePixelRatio)}, ${Math.round(1000 / S.pace.D)} Hz`], ['Çizilen resim', `${c.width} × ${c.height}, ${q}`],
      ['Ortalama hız', d.n ? `${Math.round(d.n / d.ms * 1000)} kare/sn` : 'Henüz sürüş yok'], ['Geç kalan kareler', d.n ? `%${(d.late / d.n * 100).toFixed(1).replace('.', ',')}` : '0'], ['En uzun bekleme', `${(d.worst / 1000).toFixed(2).replace('.', ',')} sn`]];
  }
  late() { return this.d.list.map((e) => [`${e.l} ${e.x} m`, `${(e.ms / 1000).toFixed(2).replace('.', ',')} sn`, WHY[e.why], e]); }
  text(g, app) { return `Dik İniş, oyun bilgisi\n${this.rows(g, app).map((r) => r.join(': ')).join('\n')}\nTakılmalar:\n${this.late().map(([w, t, y, e]) => `${e.d} ${w}: ${t}, ${y} [${e.js} ms, ${e.n}, ${e.q} %${e.s}${e.a ? ', ' + e.a : ''}]`).join('\n') || 'yok'}`; }
}
