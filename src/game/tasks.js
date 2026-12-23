// Three tasks of its own for every trail: a trick at its big jump, one that asks for another look at it, and one in another way of playing. Nobody has to do them and
// none runs out. Each brings gears once; all three of a trail bring its paint for the bike (garage.js, TRAIL_PAINT). Pure logic, kept in save.d.goals.own[trail] as bits.
// at: at the jump of this name, in one flight (all: at each of these in one ride) · flip: turned over · tricks: so many different ones · trick: this one (tricks.js) · perfect: landed perfectly
// up: so often onto a wall, a roof or a box in one ride · sum: so many tricks in one ride · easy: this one instead for those who ride with the help "Kolay" (walls and roofs are out of reach then) · way: in another way of playing, m: so many metres, otherwise won
export const TASK_PAY = 60, TASK_XP = 150;
const T = (text, o) => ({ text, ...o });
export const TASKS = {
  balat: [T('Haliç Uçuşu’nda takla at', { at: 'Haliç Uçuşu', flip: 1 }), T('Bir sürüşte 3 kez duvara ya da çatıya çık', { up: 3, easy: T('Bir sürüşte 8 hareket yap', { sum: 8 }) }), T('Dayıdan Kaç’ta 800 m git', { way: 'chase', m: 800 })],
  mardin: [T('Ovaya Uçuş’ta 2 hareket yap', { at: 'Ovaya Uçuş', tricks: 2 }), T('Taş Merdiven’de takla at', { at: 'Taş Merdiven', flip: 1 }), T('Mardin’de bir düello kazan', { way: 'duel' })],
  fener: [T('Tramvay Üstü’nde Superman yap', { at: 'Tramvay Üstü', trick: 'super' }), T('Damdan Dolmuşa atlarken hareket yap', { at: 'Damdan Dolmuşa', tricks: 1 }), T('Ölene Kadar’da 500 m git', { way: 'last', m: 500 })],
  liman: [T('Kamyon Üstü’nde takla at', { at: 'Kamyon Üstü', flip: 1 }), T('Havuz Uçuşu’nda 360 at', { at: 'Havuz Uçuşu', trick: 'spin' }), T('Dayıdan Kaç’ta 1.000 m git', { way: 'chase', m: 1000 })],
  kapadokya: [T('Vadi Uçuşu’nda 2 hareket yap', { at: 'Vadi Uçuşu', tricks: 2 }), T('Balon Atlayışı’nda Tailwhip yap', { at: 'Balon Atlayışı', trick: 'whip' }), T('Kapadokya’da bir düello kazan', { way: 'duel' })],
  uludag: [T('Vadi Uçuşu’nda No-Hander yap', { at: 'Vadi Uçuşu', trick: 'nohand' }), T('Ahır Transferi’nde takla at', { at: 'Ahır Transferi', flip: 1 }), T('Ölene Kadar’da 700 m git', { way: 'last', m: 700 })],
  midyat: [T('Mezopotamya’da takla at', { at: 'Mezopotamya', flip: 1 }), T('Altmış Basamak’ta 2 hareket yap', { at: 'Altmış Basamak', tricks: 2 }), T('Dayıdan Kaç’ta 1.200 m git', { way: 'chase', m: 1200 })],
  karadeniz: [T('Dere Uçuşu’nda Superman yap', { at: 'Dere Uçuşu', trick: 'super' }), T('Sepet Yarışı’nda 3 hareket yap', { at: 'Sepet Yarışı', tricks: 3 }), T('Karadeniz’de bir düello kazan', { way: 'duel' })],
  galata: [T('Haliç Uçuşu’nda 360 at', { at: 'Haliç Uçuşu', trick: 'spin' }), T('Yüksek Kaldırım’da takla at', { at: 'Yüksek Kaldırım', flip: 1 }), T('Ölene Kadar’da 700 m git', { way: 'last', m: 700 })],
  tersane: [T('Vinç Altı’nda 3 hareket yap', { at: 'Vinç Altı', tricks: 3 }), T('Dubaya Uçuş’ta Tailwhip yap', { at: 'Dubaya Uçuş', trick: 'whip' }), T('Dayıdan Kaç’ta 1.500 m git', { way: 'chase', m: 1500 })],
  sarialan: [T('Sarı Vadi’de takla at, kusursuz in', { at: 'Sarı Vadi', flip: 1, perfect: true }), T('Bir, İki, Üç ve Dört Dörtlük’te hareket yap', { all: ['Bir', 'İki', 'Üç', 'Dört Dörtlük'], tricks: 1 }), T('Sarıalan’da bir düello kazan', { way: 'duel' })],
  karakoy: [T('Vapura Uçuş’ta 3 hareket yap', { at: 'Vapura Uçuş', tricks: 3 }), T('Do, Re ve Mi’de hareket yap', { all: ['Do', 'Re', 'Mi'], tricks: 1 }), T('Ölene Kadar’da 900 m git', { way: 'last', m: 900 })],
};
export const tasksOf = (id, easy = false) => (TASKS[id] || []).map((t) => (easy && t.easy) || t);
export const FULL = 7;                                               // all three bits

export class TrailTasks {
  constructor() { this.keys = []; this.begin('', ''); }
  // had: what this player has done on the trail before
  begin(id, way, had = 0, easy = false) { this.L = tasksOf(id, easy); this.sum = 0; this.way = way; this.had = had; this.got = 0; this.up = 0; this.keys.length = 0; this.J = null; this.seen = {}; }
  open(i) { return !((this.had | this.got) >> i & 1); }
  _won(i) { this.got |= 1 << i; return { text: this.L[i].text, pay: TASK_PAY }; }
  // → the task that has just been done, or null. The landing says from where to where, `scored` comes after it and after the last trick
  on(e, run) {
    switch (e.type) {
      case 'trickDone': this.keys.push(e.id); return null;
      case 'crash': this.keys.length = 0; this.J = null; return null;
      case 'land': this.J = e; return null;
      case 'scored': { const J = this.J, K = this.keys; this.J = null; const q = J?.from ? this._flight(J, e, K, run.track.features) : null; K.length = 0; this.sum += e.tricks || 0; if (!q) for (let i = 0; i < this.L.length; i++) if (this.L[i].sum && this.open(i) && this.sum >= this.L[i].sum) return this._won(i); return q; }
      case 'transfer': if (e.name === 'Sokağa dönüş') return null; this.up++; for (let i = 0; i < this.L.length; i++) if (this.L[i].up && this.open(i) && this.up >= this.L[i].up) return this._won(i); return null;
    } return null;
  }
  _flight(J, s, keys, features) {
    let q = null; for (const f of features) {
      if (!f.title || J.from.x > f.lipX + 1.5 || J.x < (f.clearX ?? f.lipX + (f.gap || 0) * 0.92)) continue;
      for (let i = 0; i < this.L.length; i++) { const t = this.L[i]; if (!this.open(i) || !(t.at === f.title || t.all?.includes(f.title)) || (t.flip && Math.abs(s.flips || 0) < t.flip) || (t.tricks && (s.tricks || 0) < t.tricks) || (t.trick && !(t.trick === 'super' ? /Superman/.test(s.name) : keys.includes(t.trick) || (t.trick === 'nohand' && keys.includes('tuck')))) || (t.perfect && s.grade !== 'perfect')) continue; if (t.all) { const S = (this.seen[i] ||= new Set()); S.add(f.title); if (S.size < t.all.length) continue; } q ||= this._won(i); }
    } return q;
  }
  watch(run) { for (let i = 0; i < this.L.length; i++) { const t = this.L[i]; if (t.m && t.way === this.way && this.open(i) && run.metres >= t.m) return this._won(i); } return null; }
  // At the end of the ride; r.win: the duel is won
  finish(r, way) { for (let i = 0; i < this.L.length; i++) { const t = this.L[i]; if (t.way === way && this.open(i) && (t.m ? (r.metres || 0) >= t.m : r.win)) this.got |= 1 << i; } return this.got; }
}
