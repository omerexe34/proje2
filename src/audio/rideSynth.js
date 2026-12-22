// Real-time synthesis of everything that sounds continuously while riding: tyres on thirteen kinds of ground, stairs, tread buzz,
// freehub, chain, brakes, skids, wind, suspension and the avalanche. One class, no allocations while running.
//
// It runs in three places with the same code: as an AudioWorkletProcessor ('ride-synth', registered at the bottom), as
// the main-thread fallback through a ScriptProcessorNode, and offline in tests. This file must stay free of imports,
// because worklet modules cannot rely on them everywhere.

export const SURFACES = ['dirt', 'grass', 'rock', 'wood', 'sand', 'snow', 'ice', 'cobble', 'metal', 'tile', 'asphalt', 'concrete', 'stone'];
// steps: depth of a stair tread in metres while the bike rides down stairs, else 0.
// 'tick' has to change with every update: when it stands still for 0.4 s (no more updates) the synth fades out by itself.
export const RIDE_PARAMS = ['speed', 'grounded', 'wheels', 'surface', 'pedaling', 'braking', 'skid', 'compression', 'airTime', 'paused', 'slowmo', 'avalanche', 'tick', 'steps'];
const MOST = [45, 1, 2, 99, 1, 1, 1, 1.5, 10, 1, 1, 1, 1e9, 1.5];                    // largest value of each; NaN and negative numbers count as 0

// Columns of the surface table: LV overall level, RL RF rumble level and pitch, ML MF MQ middle noise band, HL HF high noise
// band, GR GF GT GL loose grains (per metre, pitch, ring time in ms, level), KN tread buzz, BD BF BT BL regular bumps (spacing in
// metres, pitch, ring ms, level), RO chain and frame rattle, SF SQ SL skid noise (pitch, Q, level), TF TL rubber squeal,
// ED EL single obstacles: roots, stones, ruts (mean distance in metres, level)
const LV = 0, RL = 1, RF = 2, ML = 3, MF = 4, MQ = 5, HL = 6, HF = 7, GR = 8, GF = 9, GT = 10, GL = 11, KN = 12, BD = 13, BF = 14, BT = 15, BL = 16, RO = 17, SF = 18, SQ = 19, SL = 20, TF = 21, TL = 22, ED = 23, EL = 24, N = 25;
const TABLE = {
  //        LV    RL    RF   ML    MF    MQ   HL    HF    GR  GF    GT   GL    KN    BD     BF   BT  BL    RO    SF    SQ   SL    TF    TL   ED   EL
  dirt:   [0.80, 0.95, 135, 0.42, 420, 0.7, 0.110, 2700, 16, 1500, 3.0, 0.62, 0.04, 0.62, 105, 42, 0.26, 0.50, 780, 0.6, 1.00, 700, 0.00, 2.6, 0.80],
  grass:  [0.76, 0.62, 110, 0.30, 560, 0.6, 0.340, 4300, 9, 3000, 1.6, 0.18, 0.02, 0.80, 95, 45, 0.18, 0.28, 1500, 0.6, 0.75, 700, 0.00, 3.4, 0.55],
  rock:   [0.88, 0.80, 165, 0.42, 760, 0.8, 0.120, 3200, 9, 1900, 4.5, 0.85, 0.12, 0.42, 170, 36, 0.55, 1.00, 1150, 0.8, 0.95, 820, 0.12, 1.1, 1.00],
  wood:   [0.86, 0.50, 175, 0.34, 330, 1.1, 0.055, 2600, 2, 1200, 6.0, 0.22, 0.42, 0.145, 235, 52, 0.95, 0.40, 640, 1.2, 0.70, 640, 0.40, 3.8, 0.45],
  sand:   [0.80, 0.42, 100, 0.30, 900, 0.5, 0.400, 3900, 42, 4200, 0.9, 0.16, 0.00, 0.90, 80, 50, 0.10, 0.12, 2100, 0.5, 0.85, 700, 0.00, 4.5, 0.25],
  snow:   [0.72, 0.42, 110, 0.52, 1150, 0.7, 0.160, 3600, 34, 1750, 2.2, 0.50, 0.00, 0.70, 95, 55, 0.12, 0.12, 1650, 0.5, 0.80, 700, 0.00, 4.0, 0.30],
  ice:    [0.84, 0.30, 190, 0.13, 2100, 1.0, 0.230, 6400, 5, 5200, 9.0, 0.26, 0.20, 0.55, 220, 60, 0.18, 0.24, 3400, 1.4, 0.55, 1900, 0.10, 5.0, 0.25],
  cobble: [0.84, 0.75, 150, 0.32, 540, 0.8, 0.080, 3000, 5, 2100, 3.0, 0.45, 0.20, 0.115, 180, 28, 1.00, 0.95, 900, 0.9, 0.80, 780, 0.35, 2.2, 0.60],
  metal:  [0.84, 0.32, 210, 0.18, 950, 1.2, 0.120, 4600, 3, 3100, 16., 0.34, 0.45, 0.060, 430, 62, 0.55, 0.45, 1300, 1.4, 0.60, 1150, 0.55, 4.5, 0.35],
  tile:   [0.80, 0.42, 180, 0.24, 820, 1.0, 0.130, 4200, 6, 2900, 9.0, 0.46, 0.20, 0.230, 930, 42, 0.95, 0.75, 1250, 1.2, 0.75, 900, 0.40, 2.8, 0.45],
  asphalt:[0.80, 0.42, 120, 0.30, 980, 0.6, 0.170, 3300, 3, 3600, 1.4, 0.16, 0.62, 2.900, 120, 40, 0.16, 0.20, 1000, 0.9, 0.60, 860, 0.85, 7.0, 0.35],
  concrete:[0.80, 0.42, 150, 0.28, 720, 0.7, 0.120, 3000, 2, 3000, 2.0, 0.14, 0.50, 1.500, 150, 38, 0.62, 0.26, 950, 0.9, 0.62, 900, 0.75, 8.0, 0.30],
  stone:  [0.82, 0.50, 165, 0.30, 640, 0.8, 0.095, 3200, 3, 2400, 2.5, 0.24, 0.40, 0.620, 185, 32, 0.90, 0.45, 950, 0.9, 0.72, 820, 0.50, 4.0, 0.45],
};
const LOG = new Uint8Array(N); for (const i of [RF, MF, HF, GF, BD, BF, SF, TF]) LOG[i] = 1;      // columns that glide on a logarithmic scale

const WHEEL = 2.262, RATCHET = 36, WHEELBASE = 1.255, KNOB = 0.033;   // wheel circumference in m, hub engagement points, m, m between tread blocks
const TAU = Math.PI * 2;

class SVF {                                            // state variable filter, stable under modulation
  constructor(sr) { this.sr = sr; this.a1 = this.a2 = this.a3 = this.k = 0; this.s1 = this.s2 = 0; this.set(1000, 0.7); }
  set(f, q) { const g = Math.tan(Math.PI * Math.min(f, this.sr * 0.45) / this.sr); this.k = 1 / q; this.a1 = 1 / (1 + g * (g + this.k)); this.a2 = g * this.a1; this.a3 = g * this.a2; }
  lp(x) { const v3 = x - this.s2, v1 = this.a1 * this.s1 + this.a2 * v3, v2 = this.s2 + this.a2 * this.s1 + this.a3 * v3; this.s1 = 2 * v1 - this.s1; this.s2 = 2 * v2 - this.s2; return v2; }
  bp(x) { const v3 = x - this.s2, v1 = this.a1 * this.s1 + this.a2 * v3, v2 = this.s2 + this.a2 * this.s1 + this.a3 * v3; this.s1 = 2 * v1 - this.s1; this.s2 = 2 * v2 - this.s2; return v1 * this.k; }
  hp(x) { const v3 = x - this.s2, v1 = this.a1 * this.s1 + this.a2 * v3, v2 = this.s2 + this.a2 * this.s1 + this.a3 * v3; this.s1 = 2 * v1 - this.s1; this.s2 = 2 * v2 - this.s2; return x - this.k * v1 - v2; }
}
class Reso {                                           // damped resonator, struck by its input
  constructor(sr) { this.sr = sr; this.c1 = this.c2 = this.y1 = this.y2 = this.g = 0; }
  tune(f, ms) { const d = Math.exp(-6.9 / (ms * 0.001 * this.sr)), w = TAU * Math.min(f, this.sr * 0.45) / this.sr; this.c1 = 2 * d * Math.cos(w); this.c2 = -d * d; this.g = Math.sin(w); }
  tick(x) { const y = this.c1 * this.y1 + this.c2 * this.y2 + x * this.g; this.y2 = this.y1; this.y1 = y; return y; }
}

export class RideSynth {
  constructor(sampleRate) {
    const sr = this.sr = sampleRate, F = () => new SVF(sr), R = () => new Reso(sr); this.seed = 0x1a2b3c4d;
    this.in = new Float32Array(RIDE_PARAMS.length); this.in[2] = 2;          // latest input values, see RIDE_PARAMS
    this.tab = SURFACES.map((s) => Float64Array.from(TABLE[s])); this.c = Float64Array.from(this.tab[0]); this.lfo = new Float64Array(8); this.lfoT = new Float64Array(8);
    this.fRum = F(); this.fRum2 = F(); this.fMid = F(); this.fHiL = F(); this.fHiR = F(); this.fKnob = F(); this.fBr = F(); this.fSkL = F(); this.fSkR = F(); this.fSus = F(); this.fDr = F(); this.fRat = F();
    this.fWl = F(); this.fWr = F(); this.fWl2 = F(); this.fWr2 = F(); this.fWh = F(); this.fAv = F(); this.fAv2 = F(); this.fAv3 = F(); this.fOL = F(); this.fOR = F(); this.fHL = F(); this.fHR = F(); this.fHL.set(52, 0.7); this.fHR.set(52, 0.7);
    this.gr = [R(), R(), R(), R()]; this.e1 = [R(), R()]; this.e2 = [R(), R()]; this.rq = new Float64Array(6).fill(-1); this.ra = new Float64Array(6); this.b1 = [R(), R()]; this.b2 = [R(), R()]; this.hub = [R(), R(), R(), R()]; this.ch = [R(), R(), R()]; this.av = [R(), R()];
    this.v = this.wv = this.gnd = this.air = this.brk = this.skd = this.sm = this.ava = this.sus = this.live = this.ped = this.whl = this.squeal = this.pc = this.st = this.slF = this.slR = 0; this.sd = 0.4;                   // smoothed controls
    this.hubPh = this.hubN = this.hubT = this.kPh = this.bPh = this.rot = this.sqPh = this.skPh = this.drPh = this.tPh = this.pPh = this.ed = this.en1 = this.en2 = this.hot = 0; this.p0 = this.p1 = 0.5;                                                       // phases
    this.kA = this.kJ = this.b1v = this.b2v = 1; this.pfB = 100; this.gi = this.gx = this.gs = this.b1n = this.b2n = this.chQ = this.chT = this.am = this.am2 = this.t0 = this.t1 = this.tick = this.stale = this.dt = 0;
  }

  set(name, value) { this.in[RIDE_PARAMS.indexOf(name)] = +value || 0; }
  rnd() { let s = this.seed; s ^= s << 13; s ^= s >>> 17; s ^= s << 5; this.seed = s; return s * 4.656612873077393e-10; }   // -1..1
  k(tau) { return 1 - Math.exp(-this.dt / tau); }
  ring(pair, vary, ratio, ms) { const f = this.pfB * vary; pair[0].tune(f, ms); pair[1].tune(f * ratio, ms * 0.6); }

  // Renders n samples into L and R (overwrites them).
  process(L, R, n) { for (let at = 0; at < n; at += 128) this.block(L, R, at, Math.min(128, n - at)); }

  block(L, R, at, n) {
    const p = this.in, sr = this.sr, dt = this.dt = n / sr, c = this.c, lf = this.lfo; for (let i = 0; i < p.length; i++) if (!(p[i] >= 0)) p[i] = 0; else if (p[i] > MOST[i]) p[i] = MOST[i];
    // ---------------------------------------------------------------- control values, smoothed
    if (p[12] !== this.tick) { this.tick = p[12]; this.stale = 0; } else this.stale += dt;
    const paused = p[9] > 0.5 || this.stale > 0.4, onGround = p[1] > 0.5, V = Math.min(45, Math.max(0, p[0]));
    this.live += ((paused ? 0 : 1) - this.live) * this.k(paused ? 0.05 : 0.12);
    if (this.live < 0.0005 && paused) { L.fill(0, at, at + n); R.fill(0, at, at + n); return; }
    const sm = this.sm += (p[10] - this.sm) * this.k(0.09), pf = 1 - 0.45 * sm;                              // pitch factor of slow motion
    const v = this.v += (V - this.v) * this.k(0.06);
    this.gnd += ((onGround ? 1 : 0) - this.gnd) * this.k(onGround ? 0.012 : 0.03); this.whl += (Math.max(0, Math.min(2, p[2])) - this.whl) * this.k(0.04);
    this.air += ((onGround ? 0 : Math.min(1, 0.35 + p[8] * 0.65)) - this.air) * this.k(onGround ? 0.18 : 0.30);
    this.brk += (p[5] - this.brk) * this.k(0.05); this.skd += (p[6] - this.skd) * this.k(p[6] > this.skd ? 0.025 : 0.08); this.ped += (p[4] * (onGround ? Math.max(0, Math.min(1, (12.5 - V) / 4)) : 0) - this.ped) * this.k(0.06); this.ava += (p[11] - this.ava) * this.k(0.35);
    // rear wheel speed: follows the ground, keeps spinning in the air, stops quickly when braked there
    if (onGround) this.wv += (V * (1 - Math.min(1, p[6] * p[5] * 1.2)) - this.wv) * this.k(0.05); else this.wv += (0 - this.wv) * this.k(p[5] > 0.4 ? 0.12 : 9);
    const dc = Math.min(1, Math.abs(p[7] - this.pc) / dt * 0.0045); this.pc += (p[7] - this.pc) * this.k(0.02); this.sus += (dc - this.sus) * this.k(dc > this.sus ? 0.012 : 0.07);
    const T = this.tab[Math.max(0, Math.min(this.tab.length - 1, p[3] | 0))], ks = this.k(0.045), st = this.st += ((p[13] > 0.05 ? 1 : 0) - this.st) * this.k(p[13] > 0.05 ? 0.02 : 0.05); if (p[13] > 0.05) this.sd = Math.max(0.15, Math.min(1.5, p[13]));
    for (let i = 0; i < N; i++) c[i] = LOG[i] ? c[i] * Math.pow(T[i] / c[i], ks) : c[i] + (T[i] - c[i]) * ks;
    for (let i = 0; i < 8; i++) { if (this.rnd() > 1 - 2 * dt * (2.2 + i * 1.7)) this.lfoT[i] = this.rnd(); lf[i] += (this.lfoT[i] - lf[i]) * this.k(0.12 / (1 + i * 0.35)); }
    // the trail changes every few metres: hard-packed and quiet, then loose and rough
    const rate = pf * v; this.pPh += rate * dt / 4.5; if (this.pPh >= 1) { this.pPh -= Math.floor(this.pPh); this.p0 = this.p1; this.p1 = 0.5 + 0.5 * this.rnd(); } const pu = this.pPh, pat = this.p0 + (this.p1 - this.p0) * pu * pu * (3 - 2 * pu);
    // roots, stones and ruts: the front wheel meets them first, the rear wheel one wheelbase later
    let a1 = 0, a2 = 0; const step = this.gnd > 0.5 && v > 0.4 ? rate * dt : 0, gE = 0.95 * c[EL] * (1 - 0.8 * st) * this.gnd * Math.min(1.2, 0.22 + v / 13) * (1 + 1.2 * this.sus);
    if (step) {
      for (let i = 0; i < 6; i++) if (this.rq[i] >= 0 && (this.rq[i] -= step) < 0) a2 = Math.max(a2, this.ra[i] * gE);
      if ((this.ed -= step) <= 0) { const u = 0.5 + 0.5 * this.rnd(), e = (0.22 + 0.5 * u * u + 0.6 * u * u * u * u * u * u) * (0.6 + 0.6 * pat); this.ed = c[ED] * (0.3 - 0.72 * Math.log(0.501 + 0.499 * this.rnd())); a1 = e * gE; let k = 0; for (let i = 1; i < 6; i++) if (this.rq[i] < this.rq[k]) k = i; this.rq[k] = WHEELBASE; this.ra[k] = e * (0.75 + 0.35 * this.rnd()); if (e > 0.62 && c[RO] > 0.1) { this.chQ = 2 + (u * 2 | 0); this.chT = sr * 0.02; } }
      if (a1) { const f = 1 + 0.22 * this.rnd(); this.e1[0].tune(Math.max(92, c[BF] * 1.05) * pf * f, 46); this.e1[1].tune(c[MF] * 0.95 * pf * f, 26); } if (a2) { const f = 0.94 + 0.2 * this.rnd(); this.e2[0].tune(Math.max(88, c[BF]) * pf * f, 50); this.e2[1].tune(c[MF] * 0.85 * pf * f, 28); }
    }
    const i1 = a1 ? at + ((0.5 + 0.5 * this.rnd()) * n | 0) : -1, i2 = a2 ? at + ((0.5 + 0.5 * this.rnd()) * n | 0) : -1, eD = Math.exp(-6.9 / (0.075 * sr)), sD = Math.exp(-6.9 / (0.034 * sr));
    // ---------------------------------------------------------------- levels
    const gnd = this.gnd * c[LV], roll = gnd * Math.min(1, this.whl * 0.62) * Math.min(1.15, Math.pow(v / 11, 0.72)), tone = 0.66 + 0.05 * Math.min(18, v), on = v > 0.25 ? 1 : v * 4, two = Math.min(1, this.whl * 0.6);
    const bed = 1 - 0.3 * st, gRum = 1.08 * bed * c[RL] * roll * (0.5 + 0.7 * pat), gMid = 0.98 * bed * c[ML] * roll * (0.42 + 0.9 * pat), gHi = 0.52 * bed * c[HL] * roll * (0.7 + 0.03 * v) * (0.5 + 0.75 * pat), gKnob = 0.34 * c[KN] * (1 - st) * gnd * two * Math.min(1, v / 7) * on;
    const pG = c[GR] * rate / sr * (0.35 + 1.3 * pat), gGr = 0.62 * c[GL] * gnd * Math.min(1, 0.35 + v / 14) * on, gB = 0.42 * (c[BL] + (2.15 - c[BL]) * st) * gnd * Math.min(1, 0.25 + v / 10) * on;
    const coast = Math.max(0, 1 - this.ped * 1.6) * Math.min(1, this.wv / 0.8), gHub = 0.30 * coast * (0.52 + 0.55 * this.air) * (0.72 + 0.28 * Math.min(1, this.wv / 9));
    const ro = c[RO] + (1.35 - c[RO]) * st, chR = this.gnd * ro * Math.min(14, 0.9 * v) * (0.6 + 0.4 * lf[3]) * pf / sr, gCh = 0.26 * Math.min(1, 0.3 + v / 14), gRat = 0.055 * this.gnd * ro * Math.min(1, v / 12);
    const w = Math.min(1.35, v / 18), wind = Math.min(1.7, Math.pow(w, 1.8) * (1 + 0.75 * this.air)), gWl = 0.36 * wind * (1 + 0.45 * lf[0]), gWr = 0.36 * wind * (1 + 0.45 * lf[1]), gWh = 0.12 * wind * w * (1 + 0.8 * lf[2]);
    const gBr = 0.09 * this.brk * this.gnd * (v < 4 ? v * 0.35 : 0.2 + 0.3 * Math.min(18, v)), sq = this.brk > 0.35 && v > 0.6 && lf[4] > -0.15 ? this.brk * this.gnd * Math.exp(-((v - 4.5) * (v - 4.5)) / 40) : 0; this.squeal += (sq - this.squeal) * this.k(sq ? 0.09 : 0.05);
    const gSk = 0.62 * this.skd * c[SL] * this.gnd * Math.min(1, 0.25 + v / 8), gSq = 0.08 * c[TL] * this.skd * this.gnd * Math.min(1, v / 4), gSu = 0.34 * this.sus, gDr = 0.045 * this.ped * Math.min(1, 0.4 + v / 12) * (1 - this.air * 0.5), gAv = this.ava * (0.35 + 0.65 * this.ava);
    // ---------------------------------------------------------------- filters
    const kf = Math.max(20, pf * v / KNOB);
    this.fRum.set(c[RF] * pf * tone, 0.8); this.fRum2.set(c[RF] * 0.6, 0.6); this.fMid.set(c[MF] * pf * tone, c[MQ]); this.fHiL.set(c[HF] * pf * tone * 0.92, 0.55); this.fHiR.set(c[HF] * pf * tone * 1.08, 0.55); this.fKnob.set(Math.min(2600, 420 + kf * 1.5) * pf, 0.9);
    this.fBr.set(2700 * pf, 1.3); this.fSkL.set(c[SF] * pf * (0.85 + 0.02 * v + 0.12 * lf[5]), c[SQ]); this.fSkR.set(c[SF] * pf * (0.95 + 0.02 * v + 0.12 * lf[6]), c[SQ]); this.fSus.set((420 + 1500 * this.sus) * pf, 1.1); this.fDr.set(2300 * pf, 1.4); this.fRat.set(3300 * pf, 1.1);
    this.fWl.set((170 + 26 * v) * pf, 0.6); this.fWr.set((182 + 27 * v) * pf, 0.6); this.fWl2.set((380 + 38 * v) * (1 + 0.25 * lf[0]) * pf, 0.75); this.fWr2.set((410 + 39 * v) * (1 + 0.25 * lf[1]) * pf, 0.75); this.fWh.set((900 + 50 * v) * (1 + 0.12 * lf[2]) * pf, 4);
    if (gAv > 1e-4) { this.fAv.set(88 * (1 + 0.2 * lf[1]) * pf, 0.8); this.fAv2.set(230 * (1 + 0.3 * lf[2]) * pf, 0.7); this.fAv3.set((700 + 900 * this.ava) * pf, 0.5); }
    const lpF = 17000 * Math.pow(0.18, sm); this.fOL.set(lpF, 0.7); this.fOR.set(lpF, 0.7);
    const bMs = c[BT] + (34 - c[BT]) * st; this.pfB = c[BF] * Math.pow(158 / c[BF], st) * pf; this.ring(this.b1, this.b1v, 2.27, bMs); this.ring(this.b2, this.b2v, 2.62, bMs);
    // ---------------------------------------------------------------- samples
    const live = this.live, hubInc = (1 - 0.86 * sm) * this.wv / WHEEL * RATCHET / sr, kInc = kf / sr, bD = st > 0.5 ? this.sd : Math.max(0.03, c[BD]), bInc = rate / bD / sr, bOff = st > 0.5 ? 0.29 : (WHEELBASE / bD) % 1, rotInc = pf * this.wv / WHEEL * 6 / sr, drInc = pf * (46 + 2.2 * Math.min(12, v)) / sr;
    const sqInc = (1180 + 60 * lf[6]) * pf / sr, skInc = c[TF] * pf * (1 + 0.05 * lf[7]) / sr, tInc = rate / 0.24 / sr, gF = c[GF], gT = c[GT], rolling = this.gnd > 0.001 && v > 0.05;
    const [g0, g1, g2, g3] = this.gr;
    for (let i = at, e = at + n; i < e; i++) {
      const n1 = this.rnd(), n2 = this.rnd(), n3 = this.rnd(); let m = 0, l = 0, r = 0;
      this.am += (n3 - this.am) * 0.0045; this.am2 += (n2 - this.am2) * 0.0011;                          // slow noise for texture
      const tex = 1 + 9 * this.am, tex2 = 1 + 12 * this.am2;
      if (rolling) {
        this.tPh += tInc; if (this.tPh >= 1) { this.tPh -= Math.floor(this.tPh); this.t0 = this.t1; this.t1 = n2 * Math.abs(n1); }      // unevenness of the ground, tied to distance
        const uf = this.tPh, un = this.t0 + (this.t1 - this.t0) * uf * uf * (3 - 2 * uf), rough = 1 + 0.95 * un;
        m += (this.fRum.lp(n1) * rough + this.fRum2.lp(n2) * 0.7 * tex2) * gRum + (this.fMid.bp(n1) * (gMid * tex * (1 + 0.5 * un) + (this.en1 + this.en2) * 2.3 + (this.slF + this.slR) * 1.9));
        const gh = gHi * tex + (this.en1 + this.en2) * 0.30 + (this.slF + this.slR) * 0.62; this.slF *= sD; this.slR *= sD; l += this.fHiL.bp(n2) * gh; r += this.fHiR.bp(n3) * gh;
        const o1 = i === i1 ? a1 : 0, o2 = i === i2 ? a2 : 0; if (o1) { this.en1 = o1; this.hot = 0.13 * sr; } if (o2) { this.en2 = o2; this.hot = 0.13 * sr; } this.en1 *= eD; this.en2 *= eD;
        if (this.hot > 0) { this.hot--; const w1 = this.e1[0].tick(o1) + this.e1[1].tick(o1) * 0.8, w2 = this.e2[0].tick(o2) + this.e2[1].tick(o2) * 0.8; l += w1 * 0.75 + w2 * 1.15; r += w1 * 1.15 + w2 * 0.75; }
        // loose grains: gravel, leaves, crunching snow
        if (n1 * 0.5 + 0.5 < pG) { this.gi = (this.gi + 1) & 3; this.gr[this.gi].tune(gF * Math.pow(2, n2 * 0.95) * pf, gT * (1 + 0.6 * n3)); this.gx = (0.14 + 0.62 * n3 * n3 * n3 * n3) * gGr; this.gs = 2; }
        let gx = 0; if (this.gs > 0) { gx = this.gx * (0.6 + 0.4 * n2); this.gs--; }
        const q0 = g0.tick(this.gi === 0 ? gx : 0), q1 = g1.tick(this.gi === 1 ? gx : 0), q2 = g2.tick(this.gi === 2 ? gx : 0), q3 = g3.tick(this.gi === 3 ? gx : 0);
        l += (q0 * 1.2 + q1 * 0.7 + q2 + q3 * 0.5) * 2.2; r += (q0 * 0.6 + q1 * 1.2 + q2 * 0.8 + q3 * 1.3) * 2.2;
        // tread blocks hitting hard ground; the spacing varies so that it buzzes instead of whistling
        if (gKnob > 1e-4) { this.kPh += kInc * this.kJ; if (this.kPh >= 1) { this.kPh -= 1; this.kA = 0.72 + 0.42 * n3; this.kJ = 1 + 0.2 * n2; } const q = this.kPh; m += this.fKnob.lp(((q < 0.38 ? Math.sin(q * 8.267) : 0) - 0.23) * this.kA + n1 * 0.22) * gKnob; }
        // regular bumps: planks, cobbles, grids, roof tiles; the rear wheel follows the front one
        const b0 = this.bPh; let x1 = 0, x2 = 0; this.bPh += bInc; if (this.bPh >= 1) { this.bPh -= Math.floor(this.bPh); x1 = gB * (0.62 + 0.5 * n2); }
        if ((this.bPh + bOff) % 1 < (b0 + bOff) % 1) x2 = gB * (0.55 + 0.5 * n3);
        if (x1) { this.b1n = x1 * 0.5; this.b1v = 1 + 0.13 * n3; this.ring(this.b1, this.b1v, 2.27, bMs); if (st > 0.05) this.slF = x1 * st; } if (x2) { this.b2n = x2 * 0.5; this.b2v = 0.95 + 0.13 * n2; this.ring(this.b2, this.b2v, 2.62, bMs); if (st > 0.05) this.slR = x2 * st; }            // no two planks, stones or tiles ring alike
        this.b1n *= 0.985; this.b2n *= 0.985;
        const f1 = this.b1[0].tick(x1) + this.b1[1].tick(x1) * 0.55 + n1 * this.b1n * 0.35, f2 = this.b2[0].tick(x2) + this.b2[1].tick(x2) * 0.55 + n2 * this.b2n * 0.35; l += f1 * 0.7 + f2; r += f1 + f2 * 0.7;
        // chain: slaps in clusters, plus a light rattle
        if (n2 * 0.5 + 0.5 < chR) { this.chQ = 1 + ((n3 * 0.5 + 0.5) * 3 | 0); this.chT = 0; }
        let cx = 0; if (this.chQ > 0 && --this.chT <= 0) { this.chQ--; this.chT = sr * (0.014 + 0.016 * (n1 * 0.5 + 0.5)); cx = gCh * (0.45 + 0.4 * n2); this.ch[0].tune((1180 + 160 * n3) * pf, 17); this.ch[1].tune((2540 + 300 * n1) * pf, 11); this.ch[2].tune((4300 + 500 * n2) * pf, 6); }
        m += this.ch[0].tick(cx) * 0.9 + this.ch[1].tick(cx) * 0.8 + this.ch[2].tick(cx) * 0.5 + this.fRat.bp(n3) * gRat * Math.max(0, tex - 0.6);
        if (this.brk > 0.01) { this.rot += rotInc; if (this.rot >= 1) this.rot -= 1; m += this.fBr.bp(n2) * gBr * (0.55 + 0.45 * Math.sin(TAU * this.rot)); }
        if (this.skd > 0.002) {
          const a = gSk * Math.max(0.08, 0.72 + 22 * this.am + 0.5 * un); l += this.fSkL.bp(n1 + n2 * 0.4) * a; r += this.fSkR.bp(n1 - n2 * 0.4) * a;
          if (gSq > 1e-4) { this.skPh += skInc * (1 + 0.03 * n1); if (this.skPh >= 1) this.skPh -= 1; const s = TAU * this.skPh; m += (Math.sin(s) + 0.6 * Math.sin(2 * s) + 0.35 * Math.sin(3 * s)) * gSq * (0.7 + 3 * this.am); }
        }
      }
      if (this.squeal > 0.002) { this.sqPh += sqInc * (1 + 0.004 * n1); if (this.sqPh >= 1) this.sqPh -= 1; const s = TAU * this.sqPh; m += (Math.sin(s) + 0.45 * Math.sin(2 * s + 0.5) + 0.3 * Math.sin(3 * s)) * this.squeal * 0.036 * (1 + 2.5 * this.am); }
      // freehub: every pawl click rings the hub shell; loud when coasting and in the air
      this.hubPh += hubInc; let hx = 0; if (this.hubPh >= 1 + this.hubT) { this.hubPh -= 1; this.hubT = 0.05 * n1; this.hubN = (this.hubN + 1) & 3; hx = gHub * (this.hubN === 0 ? 1.18 : this.hubN === 2 ? 0.96 : 0.76) * (1 + 0.25 * n3); const q = pf * (1 + 0.09 * n2 + (this.hubN - 1.5) * 0.03); this.hub[0].tune(2350 * q, 5.2); this.hub[1].tune(3870 * q, 3.6); this.hub[2].tune(6100 * q, 2.4); this.hub[3].tune(1120 * q, 4.0); }
      const hb = this.hub[0].tick(hx) + this.hub[1].tick(hx) * 0.85 + this.hub[2].tick(hx) * 0.55 + this.hub[3].tick(hx) * 0.4; l += hb * 0.92; r += hb * 1.08;
      if (gDr > 1e-4) { this.drPh += drInc; if (this.drPh >= 1) this.drPh -= 1; m += this.fDr.bp(n1) * gDr * (0.35 + 1.3 * (1 - this.drPh) * (1 - this.drPh) * (1 - this.drPh)); }
      if (this.sus > 0.002) m += this.fSus.bp(n3) * gSu;
      // wind: two uncorrelated channels, a low buffeting part and a rushing part
      l += (this.fWl.lp(n1) * 1.2 + this.fWl2.bp(n1)) * gWl; r += (this.fWr.lp(n2) * 1.2 + this.fWr2.bp(n2)) * gWr; m += this.fWh.bp(n3) * gWh;
      if (gAv > 1e-4) {
        let x = 0; if (n3 * 0.5 + 0.5 < 9 * this.ava / sr) { this.av[0].tune(75 + 60 * (n1 + 1), 160); this.av[1].tune(240 + 200 * (n2 + 1), 60); x = 0.45; }
        const d = this.fAv3.lp(n3) * 0.16 * tex * gAv; m += (this.fAv.bp(n1) * 1.9 * tex2 + this.fAv2.bp(n2) * 0.5 * tex + this.av[0].tick(x) + this.av[1].tick(x) * 0.6) * gAv; l += d; r += d * (1 + n2 * 0.4);
      }
      l = this.fOL.lp(this.fHL.hp(l + m)) * live; r = this.fOR.lp(this.fHR.hp(r + m)) * live;
      L[i] = l > 1.2 ? 0.9 : l < -1.2 ? -0.9 : l - l * l * l * 0.1736; R[i] = r > 1.2 ? 0.9 : r < -1.2 ? -0.9 : r - r * r * r * 0.1736;       // soft ceiling at 0.9
    }
  }
}

if (typeof AudioWorkletProcessor !== 'undefined' && typeof registerProcessor === 'function') {
  registerProcessor('ride-synth', class extends AudioWorkletProcessor {
    static get parameterDescriptors() { return RIDE_PARAMS.map((name) => ({ name, defaultValue: name === 'paused' ? 1 : name === 'wheels' ? 2 : 0, minValue: 0, maxValue: 1e6, automationRate: 'k-rate' })); }
    constructor() { super(); this.synth = new RideSynth(sampleRate); }
    process(_, outputs, params) {
      const o = outputs[0], s = this.synth;
      for (let i = 0; i < RIDE_PARAMS.length; i++) s.in[i] = params[RIDE_PARAMS[i]][0];
      s.process(o[0], o[1] || o[0], o[0].length);
      return true;
    }
  });
}
