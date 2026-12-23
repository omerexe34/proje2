// Joins the ways to play (game/modes.js) with the game: fetches what they need, sets up the ride, says aloud what happens in it and keeps the records.
// `mode` is null in the ordinary race and in the tour, so that nothing is different there.
import { platform } from './core/platform.js';
import { bring } from './core/late.js';
import { MODES, modeById, makeMode } from './game/modes.js';
import { levelById, mapOf } from './game/levels/index.js';
import { RIDERS } from './game/garage.js';
import { Goals, both } from './game/goals.js';
import { dots } from './core/math.js';

const WILD = new Set(['uludag', 'kapadokya', 'karadeniz']), PAY = { last: 25, chase: 22, free: 60 };      // metres that bring one gear on top of those picked up
const num = dots, said = {}, STOP = { brake: true };
const AWAY = 40, KEYS = ['left', 'right', 'up', 'brake', 'action', 'bar', 'whip', 'spin', 'super', 'nohand', 'table', 'flipb', 'flipf'];
const WIN = [40, 70, 120];                                          // gears for the first victory over each rival; later ones bring a fifth
export class Ways {
  constructor(game) { this.g = game; this.mode = null; this.set = this.foe = null; this.goals = new Goals(game.save); this.look = 0; }
  get S() { return this.g.save.d.modes; }
  get pick() { return modeById(this.S.pick); }
  choose(id) { this.S.pick = modeById(id).id; this.g.save.write(); }
  // Trails that wait for their stars are open to everybody in some of the ways
  open(l) { return !!this.pick.open || this.g.unlocked(l); }
  // The trail of the day: { level, rule, name, line, pay, done, best }; fixed: this way of playing says which trail it is
  get day() { return this.goals.trail(this.g.trails()); }
  get fixed() { return this.pick.id === 'day' ? this.day.level : ''; }
  // The rider one meets in the duel: every rival is somebody else, and never the player's own
  rivalOf(i = this.S.foe) { const L = RIDERS.filter((r) => r.id !== this.g.save.d.look.rider && this.g.riders.includes(r.id)); return L[i % L.length] || RIDERS[0]; }
  best(id, way = this.S.pick) { return this.g.save.mode(way, id); }

  // The ride that is about to begin, or null
  make(demo = false) {
    const g = this.g, d = this.pick, T = g.track; if (T?.own) { T.gears = T.own; T.own = null; } this.mode = null; if (!demo && !g.tour && d.id !== 'race' && d.id !== 'tour' && g.def && !this.missing) this.mode = makeMode(d.id, { level: g.def.id, wild: WILD.has(mapOf(g.def.id)), best: this.best(g.def.id), seed: 1 + (Date.now() & 0xfff), opt: this.S.opt, foe: this.S.foe, who: this.rivalOf().name, day: d.id === 'day' ? this.day : null }); return this.mode;
  }
  begin(run) { const M = this.mode; M?.begin(run); this.set?.show(M?.loop || M?.hazards ? run : null, M); this.foe?.show(M?.rival || null); this.paid = false; if (!this.g.demo) this.goals.begin(this.id, this.g.def?.id); }
  // Name of the way that is being ridden
  get id() { return this.mode?.id || (this.g.tour ? 'tour' : 'race'); }

  // ---- what a way needs besides the trail: the tunnel and the things in the way, the rival, the dayı on his moped. Fetched when it is first wanted, gone with the map
  get _things() { const d = this.pick; return !!d.loop || (d.id === 'day' && this.day.rule === 'busy'); }
  // Who the rival is, and what the player rides: when one of the two has changed there must be a new rival, or both would look the same
  get _pair() { const b = this.g.save.d.look.bike; return `${this.rivalOf().id}|${b?.model}|${b?.paint}`; }
  get missing() { const d = this.pick, g = this.g; return !g.tour && ((this._things && !this.set) || (d.id === 'duel' && this.foe?.who !== this._pair) || (d.id === 'chase' && !g.folk?.pool.dayi)); }
  async prepare(w, old = () => w.disposed) {
    const d = this.pick, g = this.g; if (g.tour || !this.missing) return;
    if (this._things && !this.set) { await bring('render/playset.js'); const { Playset } = await import('./render/playset.js'), s = await Playset.create(w, { wild: WILD.has(w.biome.id) }); if (old()) { s.dispose(); return; } this.set = s; }
    if (d.id === 'chase' && !g.folk?.pool.dayi) { const { Folk } = await import('./render/folk.js'), n = { dayi: 1 }; for (const p of [...(w.track.hunts || []), ...(w.track.people || [])]) n[p.kind] = p.kind === 'teyze' ? 2 : 1; const f = await Folk.create(w, n); if (old()) { f.dispose(); return; } if (g.folk) { g.folk.dispose(); w.folkShadow?.(true); /* (those who go take the shadows of people with them) */ } g.folk = f; }
    if (d.id === 'duel' && this.foe?.who !== this._pair) { this.foe?.dispose(); this.foe = null; await bring('render/foe.js'); const { Foe } = await import('./render/foe.js'), who = this._pair, f = await Foe.create(w, this.rivalOf().id, g.save.d.look.bike); if (old()) { f.dispose(); return; } this.foe = f; f.who = who; }
  }
  // The same while the map is there already: the loading screen comes back for a moment. → false: something newer has come in between
  async fetch() {
    const g = this.g, w = g.world, id = g.def.id, old = () => g.world !== w || w.disposed; g.state = 'loading'; g.ui.loading(id, 0.15); g.busy++;
    try { await this.prepare(w, old); if (old()) return false; g._rear(); g.ui.loading(id, 0.6); await g._fit(); if (old() || !(await g.stage.compile(w.scene, w.scene, { stop: old, on: (k) => g.ui.loading(id, 0.6 + 0.35 * k) }))) return false; g.stage.prime(w.scene, w.sun); return !old(); } catch (e) { console.warn('ways: ' + e.message); this.sorry = this.pick.name; this.S.pick = 'race'; return !old(); } finally { g.busy--; }
  }
  drop() { this.set?.dispose(); this.foe?.dispose(); this.set = this.foe = null; }

  // ---- while riding --------------------------------------------------------------------------------------------------------
  // What the player does. In the ways without an end the ride would go on all night when nobody touches anything any more, and the gears would come by themselves: after AWAY seconds it waits
  seen(I, dt) {
    if (!this.mode?.loop || this.g.state !== 'ride') { this.idle = 0; return I; } let k = (I.x || 0) * 3 + (I.y || 0) * 7; for (let i = 0; i < KEYS.length; i++) if (I[KEYS[i]]) k += 16 << i;
    if (k !== this._did) { this._did = k; this.idle = 0; } else if ((this.idle += dt) > AWAY) { this.idle = 0; this.g.pause(); } return I;
  }
  update(dt) { this.mode?.update(dt); if ((this.look -= dt) < 0) { this.look = 0.3; if (!this.g.demo && this.g.state === 'ride') this._goal(this.goals.watch(this.g.run)); } }
  on(e) { this.mode?.on(e); this._goal(this.goals.on(e, this.g.run)); }
  _goal(q) { if (!q) return; const g = this.g; g.ui.goal(q); g.sfx('medal', { gain: 0.8 }); if (g.mobile && g.save.d.set.vibrate) platform.haptic('land', 0.8); }
  // What the game does with the bike when the ride is over: nobody steers any more, it rolls to a stop
  get stop() { return this.mode?.over ? STOP : null; }
  // The camera stays below the vault of the tunnel
  get roof() { return this.mode?.loop && this.set ? (this._roof || (this._roof = (x, z) => this.set?.roof(x, z) ?? 1e9)) : null; }
  draw(dt, cam) { const M = this.mode; if (this.set) this.set.update(dt, cam, M?.loop || M?.hazards ? M : null); if (this.foe && M?.rival) this.foe.update(M.rival, dt, cam, this.g); }
  hud(h) { const M = this.mode; h.way = M ? M.id : ''; if (M) M.hud(h); }
  says(e, { sfx, ui, buzz }) {
    const g = this.g, fx = g.fx, S = g.run.sim, z = g.hero.look.z, M = this.mode; switch (e.type) {
      case 'hazard': {
        const d = this.set?.look(e.kind); if (e.what === 'roll') { sfx(d?.roll || 'whoosh', { gain: 0.8, pitch: 0.6 }); return; } if (e.what === 'near') { sfx('whoosh', { gain: 0.7, pitch: 1.25 }); return; }
        fx.bits(e.x, e.y, e.z || 0, d?.colors || ['#b98a55', '#8a6238', '#d9b27c'], e.what === 'crash' ? 30 : 18, Math.min(1.6, Math.max(0.6, (e.speed || 8) / 12))); if (d?.puff) fx.burst(e.x, e.y, e.z || 0, d.puff, 0.9, S.ch.vx * 0.5); sfx(d?.sound || 'crate', { gain: e.what === 'bump' ? 0.7 : 1 });
        if (e.what === 'treat') ui.bonus({ name: d?.name || 'Karpuz', points: e.points, smash: true }); else if (e.what === 'bump') { g.rig.addShake(0.3); buzz('land', 0.6); } return;
      }
      case 'arch': fx.confetti(e.x + 2, g.track.top(e.x) + 0.3, -1.7, 40, -0.1); fx.confetti(e.x + 2, g.track.top(e.x) + 0.3, 1.7, 40, -0.1); sfx('cheer'); sfx('checkpoint'); return;
      case 'lap': this._lap(e); if (M.id !== 'free') ui.toast(`${e.lap + 1}. tur<small>${M.id === 'chase' ? 'Dayı da hızlandı!' : M.fresh?.(e.lap) || 'Daha hızlı!'}</small>`, 'perfect', 1700); sfx('flow'); return;
      case 'record': ui.toast(`Yeni rekor!<small>${num(e.metres)} m geçildi</small>`, 'perfect', 1900); sfx('medal'); sfx('cheer', { gain: 0.6 }); fx.confetti(S.x + 3, g.track.top(S.x + 3) + 0.4, -1.6, 50, 0); fx.confetti(S.x + 3, g.track.top(S.x + 3) + 0.4, 1.6, 50, 0); buzz('crazy'); return;
      case 'pass': if (g.time - (said.pass || -9) < 2) return; said.pass = g.time; ui.toast(e.ahead ? 'Öne geçtin!' : `${M.foe.name} önde!`, e.ahead ? 'perfect' : 'sketchy', 1100); sfx(e.ahead ? 'flow' : 'whoosh', { gain: 0.8 }); return;
      case 'foeDone': ui.toast(`${M.foe.name} finişte!<small>Yine de bitir</small>`, 'sketchy', 1500); return;
      case 'caught': sfx('dayiHey'); buzz('crash'); g.rig.addShake(0.35); void z; return;
    }
  }
  // The move from the end of one round to the beginning of the next: whatever follows the rider with a delay moves along
  _lap({ dx, dy }) { const g = this.g, o = g.rig.o; o.x += dx; o.y += dy; if (g.rig.low !== undefined) g.rig.low += dy; g.fx.p.clear(); g.fx.tr.last = null; if (g.fx.tf) g.fx.tf.last = null; if (g.world.gy !== undefined) g.world.gy += dy; g.world.emit('restart'); }

  // ---- the end -------------------------------------------------------------------------------------------------------------
  // over: the ride has ended without a finish line, and the picture has had its moment
  get over() { const M = this.mode, R = this.g.run; return !!M?.over && (M.caught ? M.C?.t > 3.9 : R.crashT > 1.0); }
  // Settles the ride: gears, record, what the last screen shows
  finish(r) {
    const g = this.g, M = this.mode, id = g.def.id; r = M.end(r); const D = M.id === 'day' ? M.o.day : null, old = D ? { score: D.best } : M.best /* (not what note() has kept of this very ride) */, rec = M.record(r); g.save.keep(M.id, id, rec); let earn = r.gears; if (PAY[M.id]) earn += Math.floor(r.metres / PAY[M.id]); if (D) { M.news = r.score > D.best; r.prize = this.goals.daily(r, D, D.day); } if (M.id === 'duel' && r.win) { const w = WIN[this.S.foe] || 40; earn += M.news ? w : Math.round(w / 5); if (M.news && this.S.foe < 2) { r.next = this.S.foe + 1; } }
    g.save.earn(earn); earn += r.prize || 0 /* (already in the purse) */; this.paid = true; g.results = { way: M.id, def: g.def, r, earn, best: rec, old, news: { score: M.news, first: D ? !D.best : !old }, day: D, stars: [], unlocked: [], goals: this.news(this.goals.finish(r, M.id, id)) }; return g.results;
  }
  // What a ride has brought that was left without a last screen (a level and its present, a paint) is said on the next one. R: what this ride has brought
  news(R = { done: [], level: null, paint: '' }) { const A = this.unsaid; this.unsaid = null; return A ? both(A, R) : R; }
  // Leaving or starting again in the middle: gears and record count all the same. show: there is room for a last screen → true: there is something to show
  settle(show = false) { const g = this.g, M = this.mode, r = g.run; if (this.paid || g.demo || !r || r.state === 'ready') return false; if (!M) { if (g.state !== 'results' && g.state !== 'finish') this.unsaid = this.news(this.goals.finish({ ...r.result(), crashes: 1, score: 0 }, 'left', g.def.id)); this.paid = true; return false; } if (!M.loop) { this.unsaid = this.news(this.goals.finish({ ...r.result(), crashes: 1, score: 0 }, 'left', g.def.id)); g.part(r.got); this.paid = true; return false; } const far = M.far ?? r.metres; if (far < 60 && !r.got) return false; this.finish(r.result()); if (show && far >= 150) return true; this.unsaid = g.results.goals; return false; }
  // The app goes to the background: such a ride cannot be taken up again later, but its record is kept. → gears that leaving now would bring (see settle())
  note() {
    const g = this.g, M = this.mode, r = g.run; if (!M || g.demo || this.paid || r.state === 'ready') return 0; if (!M.loop) return r.got; const e = M.end(r.result());
    g.save.keep(M.id, g.def.id, { ...M.record(e), runs: this.best(g.def.id, M.id)?.runs || 0 }); g.save.flush(); return e.gears + Math.floor(e.metres / PAY[M.id]);
  }
}
export { MODES, levelById };
