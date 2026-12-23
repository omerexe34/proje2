// Real-time synthesis of everything that sounds continuously while riding: free hub, tyres on thirteen kinds of ground, stairs, water, mud, chain, brakes, skids, suspension, wind and the
// avalanche. One class, no allocations while running.
//
// It runs in three places with the same code: as an AudioWorkletProcessor ('ride-synth', registered at the bottom), as the main-thread fallback through a ScriptProcessorNode, and offline in
// tests. This file must stay free of imports, because worklet modules cannot rely on them everywhere.
//
// How it is made: a bike does not hiss, it knocks. Nearly everything here is a blow and something that rings after it: a tooth in the hub, a knob on the asphalt, the edge of a stone, a plank, a
// link of the chain. The blows lie at fixed places on the ground, so the rear wheel meets a wheelbase later what the front wheel has met. Noise is only the glue between them.

export const SURFACES = ['dirt', 'grass', 'rock', 'wood', 'sand', 'snow', 'ice', 'cobble', 'metal', 'tile', 'asphalt', 'concrete', 'stone'];
// steps: depth of a stair tread in metres while the bike rides down stairs, else 0; edge: 0..1 = where the front wheel is between two edges, 0 = not known. water, mud, damp: under the wheels, rain: how hard it
// rains, turn: how hard the tyres scrub in a curve, hub: kind of free hub (HUBS). 'tick' has to change with every update: when it stands still for 0.2 s (no more updates) the synth fades out by itself.
export const RIDE_PARAMS = ['speed', 'grounded', 'wheels', 'surface', 'pedaling', 'braking', 'skid', 'compression', 'airTime', 'paused', 'slowmo', 'avalanche', 'tick', 'steps', 'water', 'mud', 'damp', 'rain', 'turn', 'hub', 'edge'];
const MOST = [45, 1, 2, 99, 1, 1, 1, 1.5, 10, 1, 1, 1, 1e9, 1.5, 1, 1, 1, 1, 1, 9, 1];      // largest value of each; NaN and negative numbers count as 0
const SPEED = 0, GROUND = 1, WHEELS = 2, SURFACE = 3, PEDAL = 4, BRAKE = 5, SKID = 6, SPRING = 7, PAUSED = 9, SLOW = 10, AVA = 11, TICK = 12, STEPS = 13, WATER = 14, MUD = 15, DAMP = 16, RAIN = 17, TURN = 18, KIND = 19, EDGE = 20;
export const PARTS = ['hub', 'tyre', 'stairs', 'wet', 'mud', 'chain', 'brake', 'skid', 'turn', 'susp', 'wind', 'ava'];      // for tests: synth.only = 'hub,wind' plays these alone, '-hub' everything else, '' all
const P_HUB = 1, P_TYRE = 2, P_STAIRS = 4, P_WET = 8, P_MUD = 16, P_CHAIN = 32, P_BRAKE = 64, P_SKID = 128, P_TURN = 256, P_SUSP = 512, P_WIND = 1024, P_AVA = 2048;

export const WHEEL = 2.262; const WHEELBASE = 1.255, KNOBS = 68;      // wheel circumference in m, m, blocks of the tread in one turn
const TAU = Math.PI * 2, N = 8192, HANN = Float64Array.from({ length: 257 }, (_, i) => 1 - Math.cos(TAU * i / 256));
// The same number for the same stone, plank or tile: 0 … 1
const hash = (i) => { i = Math.imul(i ^ 0x5bd1e995, 0x2c1b3c6d); i ^= i >>> 13; i = Math.imul(i, 0x297a2d39); i ^= i >>> 15; return (i >>> 0) / 4294967296; };
// Noise for everybody, all equally strong: NOISE is even, SIZZLE are thousands of tiny drops, CRUMBS a thousand hard grains per second (one in `every` samples). Every block reads from another
// place, so nothing repeats. Small, because the audio thread has to work this out while the first sound of the menu is playing
const table = (every, k) => { const t = new Float32Array(N + 256); let e = 0; for (let i = 0; i < N; i += every) { const z = hash(i * 2 + every) * 2 - 1, j = Math.min(N - 1, i + (every > 1 ? hash(i * 2 + 1) * every | 0 : 0)); t[j] = Math.sign(z) * Math.pow(Math.abs(z), k); e += t[j] * t[j]; } e = Math.sqrt(N / e / 3); for (let i = 0; i < N; i++) t[i] *= e; t.copyWithin(N, 0, 256); return t; };
const NOISE = table(1, 1), SIZZLE = table(12, 1.6), CRUMBS = table(40, 1.1);
// Waves of things that howl: one turn, made of overtones, equally strong
const wave = (h) => { const t = new Float32Array(257); let e = 0; for (let i = 0; i < 256; i++) { for (let k = 0; k < h.length; k++) t[i] += h[k] * Math.sin(TAU * i * (k + 1) / 256 + k * k * 1.3); e += t[i] * t[i]; } e = Math.sqrt(256 / e); for (let i = 0; i < 256; i++) t[i] *= e; t[256] = t[0]; return t; };
const HOWL = wave([1, 0.62, 0.5, 0.2, 0.26, 0.1, 0.12]), SQUEAL = wave([1, 0.22, 0.16]), RUBBER = wave([1, 0.75, 0.62, 0.5, 0.36, 0.3, 0.2, 0.16, 0.1]);

// ---- things that ring ------------------------------------------------------------------------------------------------------
// Something solid with a handful of resonances: [Hz, ms until it is gone, level, side (−1 left … 1 right)]. It is struck by blows and scratches written into x, ahead of time if need be.
// What strikes it is taken as x[i] − x[i−2]: nothing at 0 Hz and at the top, so that a body rings at its own places and does not boom below them; a blow of size 1 rings with the level of the mode
class Body {
  constructor(sr, modes) { this.sr = sr; this.x = new Float64Array(2048); this.q = new Float64Array(128); this.y = new Float64Array(modes.length * 2); this.c = new Float64Array(modes.length * 4); this.w = this.x1 = this.x2 = this.on = this.z = 0; this.tune(modes, 1, 1); }
  tune(modes, pitch, gain) {      // pitch < 1: lower and longer (slow motion)
    const c = this.c, sr = this.sr; this.pitch = pitch; this.long = 0;
    for (let i = 0, k = 0; i < modes.length; i++, k += 4) { const m = modes[i], d = Math.exp(-6.9 * pitch / (m[1] * 0.001 * sr)), w = TAU * Math.min(m[0] * pitch, sr * 0.46) / sr, g = m[2] * gain * 0.5; c[k] = 2 * d * Math.cos(w); c[k + 1] = -d * d; c[k + 2] = g * (1 - m[3]); c[k + 3] = g * (1 + m[3]); this.long = Math.max(this.long, m[1] * 0.001 * sr / pitch); }
  }
  // A blow of size a at sample p of the next block that takes ms milliseconds: short = hard and bright, long = soft and dull. grit: how much it scratches
  blow(p, a, ms, grit = 0) { const X = this.x, n = Math.max(3, Math.min(900, ms * 0.001 * this.sr / this.pitch | 0)), g = a / n, k = 256 / n, w = this.w + (p | 0), z = this.z = (this.z + 1613) & (N - 1), e = grit * 0.6 * Math.sqrt(n / 24); for (let i = 0, h = k / 2; i < n; i++, h += k) X[(w + i) & 2047] += g * HANN[h | 0] * (1 + e * NOISE[z + i & N - 1]); this.on = this.long + p + n; }
  run(L, R, at, n, dry = 0) {     // adds n <= 128 samples; dry = how much is heard of the blows themselves
    if (this.on <= 0) return; const X = this.x, q = this.q, Y = this.y, C = this.c; if ((this.on -= n) <= 0) { Y.fill(0); X.fill(0); this.x1 = this.x2 = 0; return; }
    let w = this.w, x1 = this.x1, x2 = this.x2; for (let i = 0; i < n; i++) { const x = X[w]; X[w] = 0; w = (w + 1) & 2047; q[i] = x - x2; x2 = x1; x1 = x; } this.w = w; this.x1 = x1; this.x2 = x2; if (dry) for (let i = 0; i < n; i++) { L[at + i] += q[i] * dry; R[at + i] += q[i] * dry; }
    for (let m = 0, k = 0; m < Y.length; m += 2, k += 4) { let y1 = Y[m], y2 = Y[m + 1]; const c1 = C[k], c2 = C[k + 1], gl = C[k + 2], gr = C[k + 3]; for (let i = 0; i < n; i++) { const y = c1 * y1 + c2 * y2 + q[i]; y2 = y1; y1 = y; L[at + i] += y * gl; R[at + i] += y * gr; } Y[m] = y1; Y[m + 1] = y2; }
  }
}

// ---- free hub --------------------------------------------------------------------------------------------------------------
// Kinds of free hub (choice of the player in the garage). teeth: clicks in one turn of the wheel, gain: loudness, soft: Hz above which the blow is rounded off (0 = steel on steel), gap: ms
// between the landings that make up one click (shortest, longest, last one), grit: how much each landing scratches, snap: share of the bare blow, ring: what it leaves behind: rim and spokes low
// and soft, the shell of the hub around 3 kHz, the cassette (on the right) above it
export const HUBS = [
  { name: 'Cırcır', teeth: 54, gain: 0.465, soft: 0, gap: [0.11, 0.27, 0.52], grit: 1.3, snap: 0.24, ring: [[655, 26, 0.035, 0], [1015, 21, 0.045, 0], [1690, 11, 0.06, -0.1], [2660, 9, 0.33, -0.35], [3310, 8.5, 0.31, -0.1], [4480, 6.5, 0.36, 0.25], [5720, 7, 0.41, 0.4], [7450, 5.2, 0.31, 0.2], [10300, 3.2, 0.24, 0]] },
  { name: 'Arı', teeth: 118, gain: 0.42, soft: 0, gap: [0.07, 0.15, 0.24], grit: 0.7, snap: 0.2, ring: [[1240, 9, 0.05, 0], [2210, 8, 0.10, 0], [3150, 8, 0.32, -0.3], [4060, 9, 0.44, 0], [5350, 7, 0.40, 0.3], [7100, 6, 0.36, -0.2], [9400, 4, 0.28, 0.3], [12200, 2.5, 0.20, 0]] },
  { name: 'Sessiz', teeth: 36, gain: 0.25, soft: 4000, gap: [0.25, 0.60, 1.1], grit: 0.8, snap: 0.1, ring: [[610, 14, 0.08, 0], [930, 11, 0.12, 0], [1520, 8, 0.26, -0.1], [2350, 6, 0.46, 0.1], [3650, 4.5, 0.38, 0]] },
];
// The pure sound of a free hub. It is driven by the wheel, not by time: turn = how far the wheel goes round during one sample (speed / circumference / sample rate), so it can stand still, run
// down or stick. Every tooth keeps its own place, strength and scratch: what is uneven comes back with every turn, and that slow pulse makes the buzz alive; chance from click to click would only make it noise.
//   const h = new Hub(48000, 0); for (let i = 0; i < L.length; i += 64) h.run(L, R, i, 64, speed / WHEEL / 48000);         adds stereo; a click peaks at about 3, 1.6, 0.5 (kinds 0, 1, 2)
export class Hub {
  constructor(sampleRate, kind = 0) { this.sr = sampleRate; this.t = this.lp = 0; this.left = 0.5; this.use(kind); }
  use(kind, pitch = 1) {   // pitch < 1: rings lower and longer (slow motion)
    if (kind === this.kind && Math.abs(pitch - this.pitch) < 0.004) return; const K = HUBS[kind] || HUBS[0], n = K.teeth; this.pitch = pitch; this.kind = kind;
    if (K !== this.K) {    // fixed table per tooth: place, strength, gaps between landings
      this.K = K; let s = 77 + n; const r = () => (s = (s * 16807) % 2147483647) / 1073741823.5 - 1, off = Float64Array.from({ length: n }, (_, i) => 0.008 * Math.sin(TAU * i / n + 0.7) + 0.006 * r()); this.t = 0; this.step = off.map((o, i) => 1 + off[(i + 1) % n] - o);
      this.hit = off.map((_, i) => 0.82 * (1 + 0.24 * Math.cos(TAU * i / n) + 0.12 * Math.cos(2 * TAU * i / n + 1.9) + 0.16 * r())); this.gap = off.map((_, i) => K.gap[0] + (K.gap[1] - K.gap[0]) * (0.5 + 0.38 * Math.cos(TAU * i / n - 1.1) + 0.12 * r())); this.last = off.map(() => K.gap[2] * (1 + 0.2 * r())); this.body = new Body(this.sr, K.ring);
    }
    this.body.tune(K.ring, pitch, K.gain); this.kl = K.soft ? 1 - Math.exp(-TAU * K.soft * pitch / this.sr) : 1; this.fade = Math.exp(-1 / (0.00007 * this.sr));
  }
  _land(p, a, o) { const X = this.body.x, i = Math.floor(p), f = p - i, w = this.body.w + i, d = this.fade; X[w & 2047] += a * (1 - f); X[(w + 1) & 2047] += a * f; let z = a * this.K.grit * 1.7; for (let k = 1; z > a * 0.05; k++, z *= d) X[(w + k) & 2047] += z * NOISE[o + k]; }
  run(L, R, at, n, turn, loud = 1) {   // n <= 128; turn = turns of the wheel per sample
    const T = this.K.teeth, inc = turn * T, B = this.body, ms = this.sr * 0.001 / this.pitch; this.left -= inc * n;
    while (this.left <= 0 && inc > 0) { const p = Math.max(0, n + this.left / inc), t = this.t = (this.t + 1) % T, a = this.hit[t] * loud, o = t * 397 & (N - 1); this.left += this.step[t]; if (a < 1e-5) continue; this._land(p, a, o); this._land(p + this.gap[t] * ms, a * 0.62, o + 60 & (N - 1)); this._land(p + this.last[t] * ms, a * 0.34, o + 120 & (N - 1)); B.on = B.long + n; }
    if (this.kl < 1 && B.on > 0) { const X = B.x, k = this.kl; let lp = this.lp; for (let i = 0, w = B.w; i < n; i++, w = (w + 1) & 2047) X[w] = lp += (X[w] - lp) * k; this.lp = lp; } B.run(L, R, at, n, this.K.snap * this.K.gain);
  }
}

// ---- what lies on the ground -----------------------------------------------------------------------------------------------
// low, high  two bands of quiet noise, the glue between the blows: [Hz, narrowness, loudness]
// crumb      hard grains cracking in the tread: [Hz, narrowness, loudness]
// edge       what is laid out in rows (stones, planks, tiles, joints): [m from one to the next, how uneven the places are 0..1, how different the blows are (0 = all alike, 3 = few strong ones), loudness, ms of a blow]
// ring       how the piece that was hit answers: [Hz, ms, loudness] …;  vary: octaves up or down from piece to piece;  again: it rocks and knocks once more: [chance, ms from, ms to, loudness]
// root       single obstacles, roots, stones, ruts, cracks: [m from one to the next, loudness, ms of a blow]
// grain      single stones and crumbs jumping aside: [per metre, Hz from, Hz to, ms, loudness];  toss: per metre, stones that fly up and hit the frame
// hum        knobs on hard ground: [loudness, ms of a blow];  wet: how well it hisses when it is wet;  shake: how much chain and frame are shaken
// skid       locked wheel: [Hz of the tearing, narrowness, loudness, Hz of the rubber, its loudness, grains per metre]
const ground = (o) => ({ low: [330, 0.8, 0.02], high: [1500, 0.7, 0.01], crumb: [2200, 0.9, 0], edge: [1, 0, 0, 0, 2], ring: [], grit: 1.6, vary: 0.2, again: [0, 10, 30, 0.5], root: [3, 0, 3], grain: [0, 900, 4000, 2, 0.1], toss: 0, hum: [0, 1], wet: 1, shake: 0.5, skid: [700, 0.7, 0.1, 760, 0, 0], ...o });
const GROUNDS = {
  // packed earth: every knob crushes something, in heaps; soft thuds of roots, stones that fly against the down tube
  dirt: ground({ low: [310, 0.7, 0.010], high: [900, 0.6, 0.005], crumb: [1450, 1.0, 0.007], edge: [0.11, 0.9, 3.6, 0.55, 1.3], root: [1.6, 0.66, 1.9], grit: 2, ring: [[900, 6, 0.65], [1900, 4, 0.60]], vary: 0.8, grain: [18, 700, 2800, 2.2, 0.25], toss: 0.24, hum: [0.02, 1.8], wet: 0.35, shake: 0.6, skid: [560, 0.6, 0.075, 700, 0, 55] }),
  // grass: stalks whip through the spokes, everything else is soft
  grass: ground({ low: [240, 0.7, 0.020], high: [2300, 0.7, 0.006], crumb: [1100, 0.8, 0.003], edge: [0.23, 0.95, 1.5, 0.27, 3.2], grit: 0.8, root: [2.3, 0.66, 2.4], grain: [5, 1300, 3400, 2.5, 0.09], toss: 0.03, wet: 0.5, shake: 0.4, skid: [820, 0.6, 0.06, 700, 0, 10] }),
  // rock garden: big uneven blows, stones that rock and knock again, smaller ones that roll away
  rock: ground({ low: [360, 0.8, 0.018], high: [1300, 0.7, 0.006], crumb: [1300, 0.8, 0.009], edge: [0.30, 0.8, 2.6, 0.80, 0.9], ring: [[930, 13, 0.34], [1960, 9, 0.26], [3300, 5, 0.11]], grit: 2.2, vary: 0.35, again: [0.35, 14, 46, 0.45], root: [1.3, 0.75, 1.2], grain: [4, 620, 1900, 13, 0.26], toss: 0.24, hum: [0.02, 1.2], wet: 0.8, shake: 1, skid: [760, 0.7, 0.07, 820, 0.03, 26] }),
  // planks: hollow, every plank another pitch, some are loose
  wood: ground({ low: [250, 0.9, 0.013], high: [900, 0.8, 0.003], edge: [0.22, 0.42, 1.5, 0.48, 0.8], ring: [[290, 48, 0.24], [640, 32, 0.52], [1010, 24, 0.56], [1540, 14, 0.34]], grit: 1.2, vary: 0.4, again: [0.25, 16, 40, 0.6], root: [2.9, 0.40, 1.3], grain: [0.6, 1400, 3200, 5, 0.06], hum: [0.035, 1.1], wet: 0.8, shake: 0.5, skid: [620, 0.9, 0.07, 640, 0.045, 0] }),
  // sand: the wheel ploughs, fine grains trickle
  sand: ground({ low: [420, 0.6, 0.036], high: [1700, 0.8, 0.026], crumb: [2700, 1.2, 0.010], edge: [0.42, 0.9, 1.6, 0.34, 4.5], grit: 1.0, root: [3.4, 0.45, 4], grain: [16, 2200, 4600, 1.2, 0.09], toss: 0.02, wet: 0.2, shake: 0.15, skid: [1100, 0.5, 0.085, 700, 0, 45] }),
  // snow: it is pressed together and creaks
  snow: ground({ low: [420, 0.8, 0.018], high: [1000, 1.0, 0.010], crumb: [900, 1.8, 0.022], edge: [0.125, 0.75, 1.8, 0.27, 2.4], ring: [[640, 15, 0.50], [1080, 12, 0.62], [1730, 8, 0.30]], grit: 2.5, vary: 0.10, root: [3, 0.40, 3.4], grain: [10, 800, 1700, 4, 0.14], wet: 0.2, shake: 0.15, skid: [980, 0.7, 0.075, 700, 0, 26] }),
  // ice: glassy, it scratches and every crumb rings; the knobs hardly hum
  ice: ground({ low: [260, 0.9, 0.007], high: [4000, 1.0, 0.007], crumb: [3500, 2.0, 0.013], edge: [0.34, 0.95, 2.2, 0.32, 0.7], ring: [[1480, 34, 0.36], [3350, 26, 0.38], [5900, 14, 0.22]], grit: 2, vary: 0.5, root: [6, 0.32, 1.2], grain: [16, 2400, 6400, 9, 0.12], hum: [0.028, 0.7], wet: 0.6, shake: 0.25, skid: [2600, 1.2, 0.04, 1900, 0.022, 26] }),
  // cobbles: about nine stones in a metre, uneven, both wheels
  cobble: ground({ low: [300, 0.8, 0.014], high: [1300, 0.7, 0.003], crumb: [2100, 1.2, 0.004], edge: [0.112, 0.55, 2.6, 0.72, 0.95], ring: [[740, 13, 0.26], [1560, 8, 0.20]], grit: 1.8, vary: 0.3, again: [0.06, 12, 30, 0.4], root: [1.9, 0.60, 1.3], grain: [2.5, 1200, 3400, 3, 0.07], toss: 0.04, hum: [0.02, 1.1], wet: 1, shake: 0.95, skid: [700, 0.8, 0.06, 780, 0.06, 6] }),
  // sheet metal (containers, car roofs): booms and rattles; see SHEET
  metal: ground({ low: [230, 1.0, 0.007], high: [2300, 1.0, 0.002], edge: [0.28, 0.35, 1.0, 0.36, 0.9], ring: [[1180, 26, 0.14], [2700, 17, 0.14], [4100, 11, 0.08]], grit: 1.6, vary: 0.25, again: [0.3, 18, 60, 0.35], root: [2.6, 0.5, 1.3], grain: [0.8, 2200, 4600, 14, 0.06], hum: [0.06, 0.9], wet: 1, shake: 0.55, skid: [1150, 1.2, 0.06, 1150, 0.055, 0] }),
  // roof tiles: burnt clay that clatters
  tile: ground({ low: [330, 0.9, 0.009], high: [1700, 0.8, 0.003], crumb: [2700, 1.3, 0.004], edge: [0.235, 0.22, 0.6, 0.32, 0.8], ring: [[830, 24, 0.52], [1960, 15, 0.54], [3650, 8, 0.28]], grit: 1.6, vary: 0.3, again: [0.75, 9, 36, 0.55], root: [2.3, 0.4, 1.0], grain: [2, 1900, 4300, 7, 0.09], toss: 0.02, hum: [0.025, 1.0], wet: 0.9, shake: 0.75, skid: [1100, 0.9, 0.07, 900, 0.05, 14] }),
  // asphalt: hum of the knobs, a little rubber hiss, seldom a crack
  asphalt: ground({ low: [260, 0.9, 0.012], high: [1500, 0.8, 0.008], crumb: [2400, 1.2, 0.0025], root: [5.5, 0.42, 1.1], grit: 1.4, grain: [1.2, 1700, 3900, 1.6, 0.06], toss: 0.015, hum: [0.115, 0.95], wet: 1, shake: 0.25, skid: [950, 0.8, 0.085, 860, 0.058, 2] }),
  // concrete: harder hum, a joint every two and a half metres
  concrete: ground({ low: [300, 0.9, 0.010], high: [1700, 0.8, 0.006], crumb: [2600, 1.3, 0.002], edge: [2.5, 0.02, 0.1, 0.62, 0.9], ring: [[560, 14, 0.26], [1180, 9, 0.22]], vary: 0.06, root: [7, 0.24, 1.0], grain: [0.8, 1900, 4200, 1.8, 0.05], hum: [0.105, 0.75], wet: 1, shake: 0.3, skid: [1000, 0.8, 0.085, 900, 0.055, 2] }),
  // smooth slabs of limestone that ring, with worn joints
  stone: ground({ low: [300, 0.9, 0.008], high: [1500, 0.8, 0.003], crumb: [2300, 1.3, 0.003], edge: [0.62, 0.35, 0.7, 0.58, 0.9], ring: [[650, 28, 0.44], [1380, 19, 0.40], [2700, 10, 0.17]], vary: 0.22, again: [0.12, 14, 34, 0.45], root: [3.6, 0.36, 1.1], grain: [1.4, 1700, 3800, 3, 0.06], toss: 0.015, hum: [0.040, 0.9], wet: 1, shake: 0.5, skid: [900, 0.8, 0.075, 830, 0.06, 4] }),
};
// The wheels with tyre, rim and the end of the frame they are bolted to, and on top the rubber that scrapes. A phone plays nothing below 450 Hz, so every thud has its share above it. Rear wheel on the left, front wheel on the right
const REAR = [[104, 52, 0.42, -0.15], [268, 38, 0.50, -0.15], [560, 23, 0.62, -0.2], [890, 15, 0.54, -0.2], [1330, 9, 0.44, -0.2], [2150, 4.5, 0.36, -0.2], [3400, 2.4, 0.26, -0.2]], FRONT = [[118, 48, 0.40, 0.15], [305, 35, 0.48, 0.15], [640, 21, 0.60, 0.2], [1010, 14, 0.52, 0.2], [1480, 8.5, 0.42, 0.2], [2400, 4.2, 0.34, 0.2], [3800, 2.2, 0.24, 0.2]];
// A big sheet of metal under both wheels, and the bike itself when a chain slaps on it or a stone hits the down tube
const SHEET = [[93, 300, 0.30, 0], [148, 260, 0.34, 0.2], [214, 230, 0.32, -0.2], [322, 210, 0.30, 0.3], [471, 180, 0.30, -0.3], [698, 150, 0.26, 0.1], [1015, 110, 0.18, -0.1], [1490, 80, 0.12, 0.2]];

// The tread: two rows of blocks, each with its own strength and its own place. That unevenness comes back with every turn and makes a hum of what would be a whistle
const TREAD = Float64Array.from({ length: KNOBS * 2 }, (_, i) => (i & 1 ? 0.5 : 1) * (1 + 0.34 * Math.cos(TAU * i / KNOBS / 2) + 0.16 * Math.cos(TAU * i / KNOBS + 2) + 0.24 * (hash(i + 900) - 0.5))), GAPS = TREAD.map((_, i) => (i & 1 ? 0.62 : 0.38) + 0.34 * (hash(i + 77) - hash((i + 1) % (KNOBS * 2) + 77)));
const LOW = 0, HIGH = 1, CRUMB = 2, STALK = 3, HISS = 4, SPRAY = 5, POOL = 6, MIRE = 7, RUB = 8, RUB2 = 9, TEAR = 10, SCRUB = 11, OIL = 12, FLUTTER = 13, RUSH = 14, DEEP = 15, ROAR = 16, SLIDE = 17, BANDS = 18, B = 12;      // bands of noise and the length of their memory
const PINGS = 56, POPS = 24, HUB_LEVEL = 0.34, ECHO = 0.45;

export class RideSynth {
  constructor(sampleRate) {
    const sr = this.sr = sampleRate; this.seed = 0x1a2b3c4d; this.only = ''; this.in = new Float32Array(RIDE_PARAMS.length); this.in[WHEELS] = 2;          // latest input values, see RIDE_PARAMS
    this.l = new Float64Array(128); this.r = new Float64Array(128); this.hl = new Float64Array(128); this.hr = new Float64Array(128); this.echo = new Float64Array(1024); this.lp = new Float64Array(10); this.hubs = HUBS.map((_, i) => new Hub(sr, i)); this.wheel = [new Body(sr, REAR), new Body(sr, FRONT)]; this.sheet = new Body(sr, SHEET);
    this.kinds = SURFACES.map((s) => GROUNDS[s]); this.under = [this.kinds[0], this.kinds[0]]; this.ie = new Float64Array(2); this.ir = new Float64Array(2); this.bed = Float64Array.from({ length: 9 }, (_, i) => this._of(this.kinds[0], i));      // rear, front: ground, next edge, next obstacle
    this.V = new Float64Array(PINGS * 8); this.W = new Float64Array(POPS * 14); this.S = new Float64Array(BANDS * B); this.O = new Float64Array(9); this.gust = new Float64Array(8); this.gustT = new Float64Array(8); this.ph = new Float64Array(2); this.kn = new Float64Array(4); this.vn = this.wn = 0;
    this.live = this.sm = this.v = this.wv = this.gnd = this.front = this.air = this.brk = this.skd = this.ava = this.trn = this.beat = this.stale = this.dt = 0; this.pf = 1; this.fresh = this.mute = false;      // smoothed controls
    this.x = this.from = this.sx = this.flight = this.st = 0; this.tread = 0.4;                                                                    // metres travelled, where the ground changed, stairs
    this.wet = this.tw = this.wtr = this.open = this.md = this.turned = this.eng = this.idle = this.legs = this.link = this.ew = this.ed = this.still = 0;                          // water and mud under the tyre and on it; turns of the wheel, hub and legs
    this.cE = this.cT = this.shake = this.press = this.stalk = this.gn = this.tn = this.dn = this.pn = this.un = this.mn = this.sn = 0;                         // chain; what is due next of grains, stones, drops, pops …
    this.sp = this.spv = this.oil = this.age = this.end = this.howl = this.squeal = this.sqOn = this.cry = 0;                                      // springs, brakes
  }
  set only(s) { s = '' + (s || ''); let m = 0; for (const k of s.replace(/^-/, '').split(',')) { const i = PARTS.indexOf(k); if (i >= 0) m |= 1 << i; } this.mask = !s ? 4095 : s[0] === '-' ? 4095 & ~m : m; }
  set(name, value) { this.in[RIDE_PARAMS.indexOf(name)] = +value || 0; }
  rnd() { let s = this.seed; s ^= s << 13; s ^= s >>> 17; s ^= s << 5; this.seed = s; return s * 4.656612873077393e-10; }   // −1 … 1
  u() { return 0.5 + 0.5 * this.rnd(); }                                                                                    //  0 … 1
  k(tau) { return 1 - Math.exp(-this.dt / tau); }
  _of(g, i) { return (i < 3 ? g.low : i < 6 ? g.high : g.crumb)[i % 3]; }

  // Renders n samples into L and R (overwrites them)
  process(L, R, n) { for (let at = 0; at < n; at += 128) this.block(L, R, at, Math.min(128, n - at)); }

  // ---- small voices ----
  // Something small and hard is struck at sample p: rings at f Hz, is gone after ms, loudness a, side −1 left … 1 right
  ping(p, f, ms, a, side) {
    if (a < 0.0012) return; const V = this.V, sr = this.sr; let k = this.vn; if (k < PINGS) this.vn++; else { k = 0; for (let i = 1; i < PINGS; i++) if (V[i * 8 + 7] < V[k * 8 + 7]) k = i; }
    const o = k * 8, n = ms * 0.001 * sr / this.pf, d = Math.exp(-6.9 / n), w = TAU * Math.min(f * this.pf, sr * 0.45) / sr; V[o] = 0; V[o + 1] = -Math.sin(w) / (d * d); V[o + 2] = 2 * d * Math.cos(w); V[o + 3] = -d * d; V[o + 4] = a * (1 - side); V[o + 5] = a * (1 + side); V[o + 6] = p; V[o + 7] = n * Math.log(a * 2500) / 6.9;
  }
  // Something wet or soft: swells within `soft` ms, dies away within ms, and its pitch slides from f to f2 on the way
  pop(p, f, f2, ms, a, soft, side) {
    if (a < 0.0012 || this.wn >= POPS) return; const W = this.W, o = this.wn++ * 14, sr = this.sr, n = ms * 0.001 * sr / this.pf, w = TAU * f * this.pf / sr, dw = TAU * (f2 - f) * this.pf / sr / n;
    W[o] = 1; W[o + 1] = 0; W[o + 2] = Math.cos(w); W[o + 3] = Math.sin(w); W[o + 4] = Math.cos(dw); W[o + 5] = Math.sin(dw); W[o + 6] = 1; W[o + 7] = Math.exp(-6.9 / n); W[o + 8] = 0; W[o + 9] = 1 - Math.exp(-1000 / (soft * sr)); W[o + 10] = a * (1 - side); W[o + 11] = a * (1 + side); W[o + 12] = p; W[o + 13] = n;
  }
  voices(n) {
    const l = this.l, r = this.r, V = this.V, W = this.W;
    for (let k = 0; k < this.vn; k++) {
      const o = k * 8; let i = V[o + 6] | 0; if (i >= n) { V[o + 6] -= n; continue; } V[o + 6] = 0; const e = Math.min(n, i + Math.ceil(V[o + 7])), c1 = V[o + 2], c2 = V[o + 3], gl = V[o + 4], gr = V[o + 5]; let y1 = V[o], y2 = V[o + 1]; V[o + 7] -= e - i;
      for (; i < e; i++) { const y = c1 * y1 + c2 * y2; y2 = y1; y1 = y; l[i] += y * gl; r[i] += y * gr; } V[o] = y1; V[o + 1] = y2; if (V[o + 7] <= 0) { const z = --this.vn * 8; for (let j = 0; j < 8; j++) V[o + j] = V[z + j]; k--; }
    }
    for (let k = 0; k < this.wn; k++) {
      const o = k * 14; let i = W[o + 12] | 0; if (i >= n) { W[o + 12] -= n; continue; } W[o + 12] = 0; const e = Math.min(n, i + Math.ceil(W[o + 13])), cd = W[o + 4], sd = W[o + 5], d = W[o + 7], kb = W[o + 9], gl = W[o + 10], gr = W[o + 11]; let x = W[o], y = W[o + 1], c = W[o + 2], s = W[o + 3], a = W[o + 6], b = W[o + 8]; W[o + 13] -= e - i;
      for (; i < e; i++) { const t = c * x - s * y; y = s * x + c * y; x = t; const q = c * cd - s * sd; s = s * cd + c * sd; c = q; a *= d; b += (1 - b) * kb; const z = y * a * b; l[i] += z * gl; r[i] += z * gr; }
      W[o] = x; W[o + 1] = y; W[o + 2] = c; W[o + 3] = s; W[o + 6] = a; W[o + 8] = b; if (W[o + 13] <= 0) { const z = --this.wn * 14; for (let j = 0; j < 14; j++) W[o + j] = W[z + j]; k--; }
    }
  }
  // Band of noise number k around f Hz (narrow = large q), another noise from table T on each side, loudness a and b (rms) reached at the end of the block. soft < 1 takes more away above it
  band(k, T, f, q, a, b, n, soft = 1) {
    const S = this.S, o = k * B; let gl = S[o + 4], gr = S[o + 5]; if (a < 0) a = 0; if (b < 0) b = 0; if (a < 2e-5 && b < 2e-5 && gl < 2e-5 && gr < 2e-5) { if (gl || gr || S[o]) for (let i = 0; i < B; i++) S[o + i] = 0; return; }
    const sr = this.sr, l = this.l, r = this.r, w = TAU * Math.min(f * this.pf, sr * 0.42) / sr, al = Math.sin(w) / (2 * q), b0 = al / (1 + al) * Math.sqrt(3 * q * sr / (Math.PI * f * this.pf)), c1 = 2 * Math.cos(w) / (1 + al), c2 = (al - 1) / (1 + al), dl = (a - gl) / n, dr = (b - gr) / n;
    let y1 = S[o], y2 = S[o + 1], z1 = S[o + 2], z2 = S[o + 3], s1 = S[o + 6], s2 = S[o + 7], u1 = S[o + 8], u2 = S[o + 9], v1 = S[o + 10], v2 = S[o + 11]; const i1 = this.u() * N | 0, i2 = this.u() * N | 0;
    for (let i = 0; i < n; i++) { const u = T[i1 + i], v = T[i2 + i], y = c1 * y1 + c2 * y2 + b0 * (u - u2), z = c1 * z1 + c2 * z2 + b0 * (v - v2); u2 = u1; u1 = u; v2 = v1; v1 = v; y2 = y1; y1 = y; z2 = z1; z1 = z; gl += dl; gr += dr; s1 += (y - s1) * soft; s2 += (z - s2) * soft; l[i] += s1 * gl; r[i] += s2 * gr; }
    S[o] = y1; S[o + 1] = y2; S[o + 2] = z1; S[o + 3] = z2; S[o + 4] = a; S[o + 5] = b; S[o + 6] = s1; S[o + 7] = s2; S[o + 8] = u1; S[o + 9] = u2; S[o + 10] = v1; S[o + 11] = v2;
  }
  // Howling thing number k with one of the waves; pitch and loudness slide
  tone(k, T, f, a, n) {
    const O = this.O, o = k * 3; let ph = O[o], inc = O[o + 1], g = O[o + 2]; const to = f * this.pf * 256 / this.sr; if (a < 2e-5 && g < 2e-5) { O[o + 1] = to; O[o + 2] = 0; return; } const l = this.l, r = this.r, di = (to - inc) / n, dg = (a - g) / n;
    for (let i = 0; i < n; i++) { ph += inc += di; if (ph >= 256) ph -= 256; const j = ph | 0, y = (T[j] + (T[j + 1] - T[j]) * (ph - j)) * (g += dg); l[i] += y; r[i] += y; } O[o] = ph; O[o + 1] = to; O[o + 2] = a;
  }
  // Uneven like a trail: 0 … 1, changes every D metres
  rough(x, D, salt) { const q = x / D, i = Math.floor(q), f = q - i, a = hash(i * 8 + salt), b = hash(i * 8 + 8 + salt); return a + (b - a) * f * f * (3 - 2 * f); }

  // ---- one block: controls, then every part that has something to say ----
  block(L, R, at, n) {
    const p = this.in, dt = this.dt = n / this.sr, M = this.mask, l = this.l, r = this.r; for (let i = 0; i < p.length; i++) if (!(p[i] >= 0)) p[i] = 0; else if (p[i] > MOST[i]) p[i] = MOST[i];
    if (p[TICK] !== this.beat) { this.beat = p[TICK]; this.fresh = true; this.stale = 0; } else { this.fresh = false; this.stale += dt; }
    const off = p[PAUSED] > 0.5 || this.stale > 0.22, was = this.live; let live = this.live += ((off ? 0 : 1) - was) * this.k(off ? 0.035 : 0.1); if (off && live < 0.0005) { this.live = 0; for (let i = at; i < at + n; i++) L[i] = R[i] = 0; return; }
    if (!was) this.v = this.wv = p[SPEED]; for (let i = 0; i < n; i++) l[i] = r[i] = 0;        // comes in at full speed: the wheels are turning already
    const sm = this.sm += (p[SLOW] - this.sm) * this.k(0.09), pf = this.pf = 1 - 0.45 * sm, V = p[SPEED], v = this.v += (V - this.v) * this.k(0.05), on = p[GROUND] > 0.5 && p[WHEELS] > 0.5, step = on && v > 0.15 ? v * pf * dt : 0, x = this.x;       // in slow motion the world runs at 0.55
    this.gnd += ((on ? 1 : 0) - this.gnd) * this.k(on ? 0.008 : 0.022); this.front += (Math.min(1, Math.max(0, p[WHEELS] - 1)) - this.front) * this.k(0.03); this.air += ((on ? 0 : 1) - this.air) * this.k(on ? 0.12 : 0.22);
    this.brk += (p[BRAKE] - this.brk) * this.k(0.035); this.skd += (p[SKID] - this.skd) * this.k(p[SKID] > this.skd ? 0.02 : 0.07); this.ava += (p[AVA] - this.ava) * this.k(0.35); this.trn += (p[TURN] - this.trn) * this.k(0.06);
    // the rear wheel follows the ground, stands still when it is locked, goes on turning in the air and is stopped there by the brake
    if (on) this.wv += (V * (1 - Math.min(1, p[SKID] * p[BRAKE] * 1.3)) - this.wv) * this.k(0.035); else if (p[BRAKE] > 0.4) this.wv = Math.max(0, this.wv - (6 + 5 * this.wv) * dt * pf); else this.wv -= this.wv * dt * pf / 9;
    this.turned = (this.turned + this.wv * pf * dt / WHEEL) % 1; const G = this.gust, H = this.gustT; for (let i = 0; i < 8; i++) { const t = i < 2 ? 0.10 : i < 4 ? 0.28 : i < 5 ? 0.8 : i < 7 ? 0.018 : 0.05; if (this.u() < dt / (1.6 * t)) H[i] = this.rnd(); G[i] += (H[i] - G[i]) * this.k(t); }      // 0, 1 gusts, 2, 3 swells, 4 breath, 5, 6 flutter, 7 tremble
    if (Math.abs(pf - this.wheel[0].pitch) > 0.005) { this.wheel[0].tune(REAR, pf, 1); this.wheel[1].tune(FRONT, pf, 1); this.sheet.tune(SHEET, pf, 1); }
    const g = this.kinds[Math.min(this.kinds.length - 1, p[SURFACE] | 0)], U = this.under; if (g !== U[1]) { U[1] = g; this.from = x; this._lay(1); } if (U[0] !== U[1] && (!on || x - this.from >= WHEELBASE)) { U[0] = U[1]; this._lay(0); }        // the rear wheel comes to a new ground a wheelbase later
    const kb = this.k(0.04); for (let i = 0; i < 9; i++) this.bed[i] += (this._of(g, i) - this.bed[i]) * kb;
    // water and mud: what is under the wheels, and what the tyre carries on for some metres
    const w0 = Math.max(p[DAMP], p[WATER], p[RAIN] > 0.02 ? 0.5 + 0.5 * p[RAIN] : 0), kw = this.k(0.02), pool = this.wtr; this.wet += (w0 - this.wet) * this.k(0.04); this.wtr += (p[WATER] * this.gnd - this.wtr) * this.k(p[WATER] > this.wtr ? 0.012 : 0.05); this.md += (p[MUD] - this.md) * kw; if (this.wtr > pool) this.open = Math.min(1, this.open + (this.wtr - pool) * 1.5); this.open -= this.open * this.k(0.09);
    if (on) { if (w0 > this.tw) this.tw += (w0 - this.tw) * this.k(0.05); else this.tw += (w0 * 0.6 - this.tw) * (1 - Math.exp(-step / 5.5)); } else this.tw -= this.tw * this.k(1.6);
    // stairs: the beats fall on the real edges when edge tells where the front wheel is
    const D = p[STEPS] > 0.05 && on ? Math.max(0.15, p[STEPS]) : 0; if (D) { if (this.flight <= 0) { this.sx = this.gnd < 0.9 ? WHEELBASE : 0; this.ph[1] = p[EDGE]; this.ph[0] = (p[EDGE] - WHEELBASE / D + 99) % 1; } this.tread = D; this.flight = WHEELBASE; } else this.flight = on ? this.flight - step : 0; this.st += ((this.flight > 0 ? 1 : 0) - this.st) * this.k(0.015);
    const pat = this.rough(x, 4.1, 1), tex = this.rough(x, 0.23, 2), heap = this.rough(x, 0.6, 3), go = Math.min(1, v), quiet = 1 - 0.8 * this.st, load = 0.72 + 0.6 * Math.min(1.1, p[SPRING]), hv = go * Math.min(1.3, 0.34 + 0.66 * v / 11), lv = go * this.gnd * Math.min(1.3, 0.12 + 0.88 * v / 11) * quiet;

    this.mute = !(M & P_TYRE); if (M & (P_TYRE | P_CHAIN | P_WET)) this.tyres(g, step, n, v, hv * load * quiet, lv, pat, tex, heap);
    if (this.flight > 0 && M & (P_STAIRS | P_CHAIN)) this.stairs(step, n, hv * load, D > 0, !(M & P_STAIRS));
    if (M & P_TURN) this.scrub(g, step, n, v, tex);
    if (M & (P_WET | P_MUD)) this.wetness(g, step, n, v, tex);
    if (M & P_CHAIN) this.chain(p, n, v, on, hv);
    if (M & P_BRAKE) this.brakes(p, n, v);
    if (M & P_SKID) this.skidding(g, step, n, v);
    if (M & P_SUSP) this.springs(p, n);
    if (M & P_WIND) { const w = Math.min(1.45, v / 16), a = Math.pow(w, 2) * (1 + 0.2 * this.air) * (1 - 0.45 * sm), f = 0.55 + 0.75 * G[2]; this.band(FLUTTER, NOISE, 125 + 8 * v, 0.6, 0.10 * a * f * (1 + 1.3 * G[0]), 0.10 * a * f * (1 + 1.3 * G[1]), n, 0.12); this.band(RUSH, NOISE, 400 + 26 * v, 0.6, 0.040 * a * (0.8 + 0.6 * G[0]), 0.040 * a * (0.8 + 0.6 * G[1]), n, 0.15); }
    if (M & P_AVA) this.avalanche(n);
    if (M & P_HUB) this.freehub(p, n, on, sm);
    this.x += step; this.wheel[0].run(l, r, 0, n); this.wheel[1].run(l, r, 0, n); this.sheet.run(l, r, 0, n); this.voices(n); this.shake = 0;

    // out: nothing below 52 Hz, dull in slow motion, soft ceiling at 0.9
    const q = this.lp, sr = this.sr, wc = Math.tan(Math.PI * 52 / sr), h0 = 1 / (1 + 1.41 * wc + wc * wc), h1 = 2 * h0 * (1 - wc * wc), h2 = -h0 * (1 - 1.41 * wc + wc * wc), kl = sm < 0.004 ? 1 : 1 - Math.exp(-TAU * 16000 * Math.pow(0.32, sm) / sr), dg = (live - was) / n; let x1 = q[0], x2 = q[1], y1 = q[2], y2 = q[3], u1 = q[4], u2 = q[5], z1 = q[6], z2 = q[7], s1 = q[8], s2 = q[9]; live = was;
    for (let i = 0; i < n; i++) {
      const a = l[i], b = r[i], y = h0 * (a - 2 * x1 + x2) + h1 * y1 + h2 * y2, z = h0 * (b - 2 * u1 + u2) + h1 * z1 + h2 * z2; x2 = x1; x1 = a; y2 = y1; y1 = y; u2 = u1; u1 = b; z2 = z1; z1 = z; live += dg; s1 += (y - s1) * kl; s2 += (z - s2) * kl; const e = s1 * live, f = s2 * live;
      L[at + i] = e > 1.2 ? 0.9 : e < -1.2 ? -0.9 : e - e * e * e * 0.1736; R[at + i] = f > 1.2 ? 0.9 : f < -1.2 ? -0.9 : f - f * f * f * 0.1736;
    }
    q[0] = x1; q[1] = x2; q[2] = y1; q[3] = y2; q[4] = u1; q[5] = u2; q[6] = z1; q[7] = z2; q[8] = s1; q[9] = s2;
  }

  // ---- tyres ----
  _lay(w) { const g = this.under[w], x = this.x - (w ? 0 : WHEELBASE); this.ie[w] = Math.floor(x / g.edge[0]) + 1; this.ir[w] = Math.floor(x / g.root[0]) + 1; }
  tyres(g, step, n, v, a, lv, pat, tex, heap) {
    const b = this.bed, soft = 1 - 0.5 * Math.max(this.wtr, this.md), c = this.u(), e = this.u(); this.stalk *= Math.exp(-this.dt / 0.009);
    if (step) {
      if (this.front > 0.02) this.roll(1, step, n, a * this.front); this.roll(0, step, n, a); if (this.mute) return;
      // the tread hums on hard ground: louder where the ground presses more, two wheels that are never quite alike; in a curve the side knobs take over, and the tone bends
      const h = g.hum[0] * a * Math.min(1, v / 8) * (0.45 + 0.8 * tex) * (0.75 + 0.5 * pat) * soft, inc = v * this.pf / WHEEL * KNOBS / this.sr; if (h > 0.002) { const ms = g.hum[1] * Math.min(4, Math.max(0.85, 9 / v)) * (1 - 0.25 * this.trn); this.knobs(1, inc * (1 + 0.03 * this.trn), n, h * this.front, ms); this.knobs(0, inc * (1.012 + 0.03 * this.trn), n, h, ms); }
      // stones and crumbs that jump aside: in heaps, not as an even drizzle
      const q = g.grain; for (this.gn -= q[0] * step * 3 * heap * heap; this.gn < 0; this.gn -= Math.log(this.u() + 1e-9)) { const z = this.u(); this.ping(this.u() * n, q[1] * Math.pow(q[2] / q[1], this.u()), q[3] * (0.6 + 0.8 * this.u()), q[4] * a * (0.12 + z * z * z), 0.7 * this.rnd()); }
      for (this.tn -= g.toss * step * Math.min(2.2, v * v / 90) * (0.3 + 2 * heap * heap); this.tn < 0; this.tn -= Math.log(this.u() + 1e-9)) { const z = this.u(), f = 700 + 560 * this.u(), t = (0.02 + 0.09 * this.u()) * this.sr, s = (0.05 + 0.15 * z * z) * Math.min(1, v / 9), o = 0.3 * this.rnd(); this.ping(t, f, 20, s, o); this.ping(t, f * 2.37, 9, s * 0.55, o); this.ping(t, f * 4.3, 4, s * 0.3, o); }
    }
    if (this.mute) return; const lo = b[2] * lv * (0.35 + 1.0 * tex) * (0.6 + 0.8 * pat), hi = b[5] * lv * (0.5 + 0.8 * tex) * (0.5 + 0.9 * pat), cr = b[8] * lv * soft * (0.4 + 1.5 * heap) * (0.5 + 0.8 * pat), pf = this.stalk;
    this.band(LOW, NOISE, b[0] * (0.75 + 0.023 * v), b[1], lo * (0.7 + 0.6 * c), lo * (0.7 + 0.6 * e), n); this.band(HIGH, NOISE, b[3] * (0.8 + 0.018 * v), b[4], hi * (0.6 + 0.8 * e), hi * (0.6 + 0.8 * c), n); this.band(CRUMB, CRUMBS, b[6], b[7], cr * (0.3 + 1.6 * c * c), cr * (0.3 + 1.6 * e * e), n); this.band(STALK, NOISE, 3700, 0.8, pf, pf, n);
  }
  // What wheel w (0 rear, 1 front) meets on the next metres: things in rows, and single obstacles
  roll(w, step, n, a) {
    const g = this.under[w], x = this.x - (w ? 0 : WHEELBASE), sc = n / step, E = g.edge, O = g.root;
    if (E[3]) { let i = this.ie[w]; for (; ; i++) { const d = (i + E[1] * (hash(i * 4) - 0.5)) * E[0] - x; if (d > step) break; const s = Math.pow(hash(i * 4 + 1), E[2]); this.strike(w, g, Math.max(0, d * sc), s * E[3] * a, E[4] * (1.3 - 0.5 * s), i); } this.ie[w] = i; }
    let i = this.ir[w]; for (; ; i++) { const d = (i + 0.9 * (hash(i * 4 + 2) - 0.5)) * O[0] - x; if (d > step) break; const h = hash(i * 4 + 3); this.strike(w, g, Math.max(0, d * sc), (0.10 + 0.95 * h * h * h) * O[1] * a, O[2] * (1.25 - 0.5 * h), i * 7 + 3); } this.ir[w] = i;
  }
  // The wheel hits something: tyre and rim thud, the thing answers, chain and frame are shaken. Water and mud take the edge off
  strike(w, g, p, a, ms, i) {
    const soft = 1 + 0.7 * this.wtr + 1.5 * this.md, R = g.ring, b = a / soft, side = w ? 0.22 : -0.22; this.shake += a * g.shake; this.press = Math.max(this.press, a); if (this.mute) return; this.wheel[w].blow(p, a, ms * soft, g.grit); if (g === GROUNDS.metal) this.sheet.blow(p, a * 0.6, ms); if (g === GROUNDS.grass) this.stalk = Math.max(this.stalk, a * 0.3); if (b < 0.03 || !R.length) return;
    const f = Math.pow(2, g.vary * (2 * hash(i * 4 + 5) - 1)), A = g.again; for (let k = 0; k < R.length; k++) this.ping(p, R[k][0] * f, R[k][1], b * R[k][2], side);
    if (hash(i * 4 + 6) < A[0]) { const q = p + (A[1] + (A[2] - A[1]) * this.u()) * 0.001 * this.sr / this.pf; for (let k = 0; k < R.length; k++) this.ping(q, R[k][0] * f * 1.04, R[k][1] * 0.8, b * A[3] * R[k][2] * (0.5 + 0.7 * this.u()), -side); }
  }
  // The blocks of the tread land one after the other in two rows; every block keeps its strength, so the hum beats with the turn of the wheel
  knobs(w, inc, n, a, ms) { const K = this.kn, W = this.wheel[w]; let left = K[w] - inc * n, t = K[w + 2]; while (left <= 0) { t = (t + 1) % (KNOBS * 2); W.blow(Math.max(0, n + left / inc), a * TREAD[(t + w * 31) % (KNOBS * 2)] * (0.75 + 0.5 * this.u()), ms, 2.6); left += GAPS[t] + 0.07 * this.rnd(); } K[w] = left; K[w + 2] = t; }

  // Down a flight of stairs: hard, dry and even, edge after edge with both wheels
  stairs(step, n, a, front, mute) {
    const D = this.tread, ph = this.ph, sc = n / step * D; this.sx += step; if (!step) return;
    for (let w = 0; w < 2; w++) {
      if (w ? !front : this.sx < WHEELBASE) continue; if (this.fresh && front && this.in[EDGE]) { let e = this.in[EDGE] - (w ? 0 : WHEELBASE / D) - ph[w]; e -= Math.round(e); ph[w] += e * 0.3; } const from = ph[w]; ph[w] += step / D; if (ph[w] < 1) continue; const p = Math.max(0, (1 - from) * sc); ph[w] -= Math.floor(ph[w]);
      const h = this.u(), s = a * (0.68 + 0.16 * h), side = w ? 0.25 : -0.25; this.shake += s * 0.9; if (mute) continue; this.wheel[w].blow(p, s * 0.56, 0.45, 2.2); this.ping(p, 640 + 80 * h, 15, s * 0.40, side); this.ping(p, 1330 + 180 * h, 15, s * 0.74, side); this.ping(p, 2500 + 300 * this.u(), 11, s * 0.69, side); this.ping(p, 4300 + 700 * h, 6.5, s * 0.50, side);
      if (w) { this.ping(p + 0.003 * this.sr, 410, 20, s * 0.12, 0.2); this.ping(p + 0.003 * this.sr, 1720, 9, s * 0.09, 0.2); }       // the fork
    }
  }
  // The side knobs scrub when the rider steers hard
  scrub(g, step, n, v, tex) {
    const t = this.trn > 0.12 ? (this.trn - 0.12) / 0.88 : 0, a = step ? t * this.gnd * Math.min(1.1, v / 9) : 0, hard = Math.min(1, 0.35 + g.hum[0] * 5), c = this.u(), e = this.u(); this.band(SCRUB, NOISE, (hard > 0.7 ? 1150 : 760) + 28 * v, 1.2, a * 0.034 * (0.35 + 1.3 * c * c + 0.4 * tex), a * 0.034 * (0.35 + 1.3 * e * e + 0.4 * tex), n);
    if (a > 0.02) for (this.sn -= step / 0.058; this.sn < 0; this.sn += 0.6 + 0.8 * this.u()) { const p = this.u() * n; this.wheel[1].blow(p, a * hard * (0.05 + 0.16 * this.u()), 1.2, 3); this.wheel[0].blow(p, a * hard * (0.03 + 0.14 * this.u()), 1.3, 3); }
  }

  // ---- water and mud ----
  wetness(g, step, n, v, tex) {
    const M = this.mask, f = v / 12, turn = Math.cos(TAU * this.turned), c = this.u(), e = this.u(), beat = g.edge[3] ? 0.3 + 2.4 * this.press : 1, hiss = M & P_WET ? g.wet * (0.6 * this.wet + 0.4 * this.tw) * this.gnd * Math.min(2, f * f) * (1 - 0.6 * this.md) * beat : 0, w = this.wtr; this.press *= Math.exp(-this.dt / 0.014);
    // the film tears behind the tyre: thousands of drops, no even noise; louder with the square of speed, and on stones and planks every single one spits
    this.band(HISS, NOISE, 2300 + 50 * v, 0.7, 0.011 * hiss * (0.5 + 0.9 * c + 0.2 * turn), 0.011 * hiss * (0.5 + 0.9 * e + 0.2 * turn), n); this.band(SPRAY, SIZZLE, 4300 + 80 * v, 0.8, 0.022 * hiss * (0.25 + 1.9 * c * c), 0.022 * hiss * (0.25 + 1.9 * e * e), n);
    if (M & P_WET) {
      const pool = w * Math.min(1.5, Math.pow(v / 10, 1.5)); this.band(POOL, NOISE, 700 + 70 * v + 900 * this.open, 0.55, pool * (0.026 + 0.075 * this.open) * (0.5 + 1.0 * c), pool * (0.026 + 0.075 * this.open) * (0.5 + 1.0 * e), n);
      if (step) for (this.un -= (w * 5 + 0.3 * this.tw) * step; this.un < 0; this.un -= Math.log(this.u() + 1e-9)) { const z = this.u(), q = 420 + 1100 * this.u() * this.u(); this.pop(this.u() * n, q, q * 1.35, 12 + 24 * z, (0.02 + 0.07 * z * z) * Math.min(1, v / 6) * (0.4 + 0.6 * w), 1.6, 0.6 * this.rnd()); }           // gurgling
      // drops that the wheels throw at frame and shoes, also for a while in the air
      for (this.dn -= this.tw * this.tw * Math.min(34, 0.22 * v * v) * this.dt * (0.4 + 1.4 * w) * (0.6 + 0.6 * tex); this.dn < 0; this.dn -= Math.log(this.u() + 1e-9)) { const z = this.u(), p = this.u() * n, s = (0.012 + 0.07 * z * z * z), o = 0.6 * this.rnd(); if (this.u() < 0.4) this.pop(p, 430 + 300 * z, 520 + 340 * z, 11, s * 1.3, 0.7, o); else { this.ping(p, 1100 + 1900 * this.u(), 3.5, s, o); this.ping(p, 640 + 300 * z, 7, s * 0.8, o); } }
    }
    // mud: the knobs pull out with little pops that rise, the tyre slaps with every turn, lumps hit the frame
    const m = M & P_MUD ? this.md * this.gnd * Math.min(1, v) : 0; this.band(MIRE, CRUMBS, 430 + 14 * v, 0.7, m * 0.022 * Math.min(1.2, 0.3 + v / 12) * (0.4 + 1.2 * c) * (1 + 0.5 * turn), m * 0.022 * Math.min(1.2, 0.3 + v / 12) * (0.4 + 1.2 * e) * (1 + 0.5 * turn), n); if (m < 0.03 || !step) return;
    for (this.pn -= 6.5 * m * step; this.pn < 0; this.pn -= Math.log(this.u() + 1e-9)) { const z = this.u(), q = 260 + 190 * this.u(); this.pop(this.u() * n, q, q * (2.1 + 0.9 * this.u()), 13 + 14 * this.u(), m * (0.03 + 0.15 * z * z), 2.2, 0.5 * this.rnd()); }
    if ((this.mn -= step / WHEEL * 2) < 0) { this.mn += 1; const z = this.u(), s = m * (0.5 + 0.5 * z) * Math.min(1, 0.4 + v / 14); this.wheel[0].blow(0, s * 0.32, 5.5); this.pop(2, 330 + 90 * z, 190, 34, s * 0.17, 2, -0.2); this.pop(0.004 * this.sr, 780, 480, 16, s * 0.10, 1.5, -0.2); }
    if (this.u() < 1.1 * m * step) { const z = this.u(), t = 0.05 * this.sr * this.u(); this.pop(t, 240 + 150 * z, 180 + 90 * z, 30, m * (0.10 + 0.14 * z), 1, 0.3 * this.rnd()); this.ping(t, 620 + 330 * z, 12, m * 0.07, 0.2); this.ping(t, 1500, 5, m * 0.03, 0.2); }
  }

  // ---- chain ----
  // Every blow of the wheels goes into the chain; it swings, and slaps on the frame in clusters until it is calm. Under tension it keeps quiet and only its links tick over the teeth
  chain(p, n, v, on, hv) {
    const dt = this.dt, legs = this.eng, sr = this.sr; this.cE = Math.min(1.25, this.cE * Math.exp(-dt / 0.20) + this.shake * (legs ? 0.10 : 0.26)); this.cT -= dt * this.pf;
    if (this.cT <= 0 && this.cE > 0.07) {      // once in every swing, now and then twice in a row
      const e = this.cE, a = e * (0.45 + 0.75 * this.u()), k = 4 + (e * 5 | 0), f = 1 + 0.12 * this.rnd(), q = this.u() * n; this.cT = this.u() < 0.3 ? 0.018 + 0.014 * this.u() : 0.048 + 0.085 * this.u(); this.cE *= 0.66;
      this.ping(q, 465 * f, 13, a * 0.24, -0.1); this.ping(q, 1190 * f, 15, a * 0.27, -0.15); this.ping(q, 2560 * f, 10, a * 0.19, -0.15); for (let i = 0; i < k; i++) { const z = this.u(); this.ping(q + this.u() * 0.020 * sr, 2700 + 3300 * z, 2.5 + 2.5 * this.u(), a * (0.06 + 0.18 * this.u()), -0.3 + 0.3 * z); }
    }
    if (!legs || !on) return; const w = Math.min(1.75, Math.max(0.95, v / 8.5)); this.legs = (this.legs + w * dt * this.pf) % 1; const push = Math.abs(Math.sin(TAU * this.legs));
    for (this.link -= w * 36 * dt * this.pf; this.link < 0; this.link += 1) { const z = this.u(), q = Math.min(n - 1, -this.link * n); this.ping(q, 2250 + 900 * z, 3.2, (0.006 + 0.016 * push) * (0.7 + 0.6 * z), -0.1); this.ping(q, 940 + 120 * z, 6, 0.012 * push, -0.1); }
  }

  // ---- brakes, skids ----
  // The pads rub, louder at one place of the disc and in time with its holes. Some stops squeal at walking pace, most wet ones howl
  brakes(p, n, v) {
    const b = this.brk, on = b * this.gnd; if (p[BRAKE] > 0.3) { if (!this.sqOn) { this.sqOn = 1; this.cry = this.u(); } } else if (p[BRAKE] < 0.1) this.sqOn = 0; const t = TAU * this.turned, s = Math.sin(t), wet = Math.min(1, this.tw * 1.3), a = on * Math.min(1, this.wv / 2.5) * (0.6 + 0.26 * s + 0.12 * Math.sin(3 * t + 1)) * (0.65 + 0.7 * this.u());
    this.band(RUB, NOISE, 1500 + 26 * this.wv, 1.7, 0.032 * a, 0.026 * a, n); this.band(RUB2, NOISE, 3700, 2.4, 0.011 * a * (1 - 0.6 * wet), 0.009 * a, n);
    const w = this.wv, thin = wet < 0.4 && this.cry < 0.45 && w > 0.4 ? on * Math.exp(-(w - 2.4) * (w - 2.4) / 5) : 0; this.squeal += (thin - this.squeal) * this.k(thin > this.squeal ? 0.11 : 0.05); this.tone(1, SQUEAL, 1720 + 45 * w + 30 * s + 12 * this.gust[7], 0.020 * this.squeal * (0.55 + 0.45 * s), n);
    const loud = wet > 0.35 && this.cry < 0.85 && w > 0.3 ? on * wet * Math.min(1, w / 2) * (w > 9 ? Math.exp(-(w - 9) / 7) : 1) : 0; this.howl += (loud - this.howl) * this.k(loud > this.howl ? 0.10 : 0.05); this.tone(0, HOWL, (470 + 26 * Math.min(14, w)) * (1 + 0.035 * s + 0.012 * this.gust[7]), 0.052 * this.howl * (0.62 + 0.38 * Math.sin(t + 0.8)), n);
  }
  // A locked wheel tears earth and throws it, or catches and slips on hard ground
  skidding(g, step, n, v) {
    const T = g.skid, a = step ? this.skd * this.gnd * Math.min(1.15, 0.3 + v / 9) : 0, G = this.gust, c = this.u(), e = this.u(), jerk = Math.max(0.1, 0.75 + 0.9 * G[5]), wet = 1 - 0.55 * Math.max(this.wet, this.wtr);
    this.band(TEAR, T[4] ? NOISE : CRUMBS, T[0] * (0.8 + 0.03 * v + 0.12 * G[6]), T[1], a * T[2] * jerk * (0.25 + 1.9 * c * c), a * T[2] * jerk * (0.25 + 1.9 * e * e), n); this.tone(2, RUBBER, T[3] * (0.86 + 0.012 * v + 0.10 * G[6] + 0.05 * G[7] + 0.05 * this.rnd()), a * T[4] * wet * Math.max(0.05, 0.55 + 1.1 * G[5]) * (0.4 + 1.2 * c), n); if (a < 0.02) return; if (this.u() < 8 * step * a) this.wheel[0].blow(this.u() * n, a * (T[4] ? 0.2 : 0.4) * (0.2 + 0.9 * c * c), T[4] ? 1.1 : 2.2, 3);
    const q = g.grain; for (this.gn -= T[5] * step * a; this.gn < 0; this.gn -= Math.log(this.u() + 1e-9)) { const z = this.u(); this.ping(this.u() * n, q[1] * Math.pow(q[2] / q[1], this.u()), q[3] * (0.7 + this.u()), a * (0.02 + 0.20 * z * z * z), 0.8 * this.rnd()); if (z > 0.965) { this.ping(this.u() * 0.05 * this.sr, 760 + 400 * this.u(), 18, a * 0.14, 0.2 * this.rnd()); } }
  }

  // ---- fork and shock: oil that is pressed through on the way in and out, a soft knock at the end ----
  springs(p, n) {
    if (this.fresh) { this.oil = Math.max(-1.2, Math.min(1.2, (p[SPRING] - this.sp) / Math.max(0.008, this.age) / 9)); this.sp = p[SPRING]; this.age = 0; if (this.sp > 0.93 && !this.end) { this.end = 1; this.ping(0, 176, 46, 0.20, 0); this.ping(0, 385, 26, 0.14, 0.1); this.ping(0, 820, 13, 0.08, -0.1); } else if (this.sp < 0.7) this.end = 0; } this.age += this.dt; if (this.age > 0.05) this.oil = 0;
    this.spv += (this.oil - this.spv) * this.k(Math.abs(this.oil) > Math.abs(this.spv) ? 0.006 : 0.035); const s = this.spv, a = s > 0 ? 0.050 * Math.min(1, s * 1.2) : 0.034 * Math.min(1, -s * 1.8), q = Math.abs(s) < 0.05 ? 0 : a * (0.75 + 0.5 * this.u()); this.band(OIL, NOISE, s > 0 ? 900 + 900 * s : 1500 - 500 * s, 1.1, q, q * 0.85, n);
  }

  avalanche(n) {
    const a = 0.55 * this.ava * (0.35 + 0.65 * this.ava), G = this.gust; this.band(DEEP, NOISE, 88 * (1 + 0.2 * G[1]), 0.8, a * 0.30 * (1 + 0.5 * G[2]), a * 0.30 * (1 + 0.5 * G[3]), n); this.band(ROAR, NOISE, 240 * (1 + 0.3 * G[2]), 0.7, a * 0.12 * (0.7 + 0.6 * this.u()), a * 0.12 * (0.7 + 0.6 * this.u()), n); this.band(SLIDE, CRUMBS, 800 + 800 * this.ava, 0.5, a * 0.07 * (0.4 + 1.2 * this.u()), a * 0.07 * (0.4 + 1.2 * this.u()), n);
    if (a > 0.003 && this.u() < 9 * this.ava * this.dt) { const s = 0.5 * this.rnd(), q = this.u() * n; this.ping(q, 75 + 120 * this.u(), 160, a * 0.45, s); this.ping(q, 240 + 400 * this.u(), 60, a * 0.27, s); this.ping(q, 700 + 500 * this.u(), 30, a * 0.10, s); }
  }

  // ---- free hub in the bike ----
  // Silent while the legs push the wheel, there at once when they stop, and a dry clack when it catches again. The faster the wheel, the less every click, or it would wear out the ear; the level settles
  // after the first moment and breathes. Beyond 13 m/s the gear is too short: the hub catches only in the strongest part of a stroke, from 17 m/s on not at all. On the ground it is 6 dB softer and leaves room for the tyres; in the air it stands alone,
  // and in slow motion the few ticks one hears are strong ones, while the wind steps back for them
  freehub(p, n, on, sm) {
    const w = this.wv, seen = (1 - 0.86 * sm) * w, push = p[PEDAL] > 0.5 && on && p[SKID] < 0.5, eng = push && w < 13.2 + 3.6 * Math.max(0, Math.sin(TAU * 2 * this.legs)); if (push && !this.eng) this.legs = (this.legs + 1.7 * this.dt * this.pf) % 1;
    if (eng && !this.eng) { if (this.idle > 0.25) { const a = 0.13 * Math.min(1, 0.5 + this.idle * 0.3), q = 0.0045 * this.sr; this.ping(0, 860, 13, a, -0.1); this.ping(0, 1730, 9, a * 0.9, -0.15); this.ping(0, 2920, 8, a, -0.2); this.ping(q, 1230, 11, a * 0.6, -0.1); this.ping(q, 4900, 6, a * 0.7, 0.2); this.wheel[0].blow(0, a, 1.2); } this.idle = 0; } this.eng = eng; if (!eng) this.idle += this.dt;
    const a = eng ? 0 : HUB_LEVEL * (0.52 + 0.48 * this.air) * Math.sqrt(9 / (4 + Math.max(1, seen))) * (0.90 + 0.35 * Math.exp(-this.idle / 0.4)) * (1 + 0.14 * this.gust[4]) * (1 - 0.25 * Math.min(1, this.cE)); const h = this.hubs[Math.min(this.hubs.length - 1, p[KIND] | 0)], X = this.hl, Y = this.hr, E = this.echo, l = this.l, r = this.r;
    if (a < 1e-4 && h.body.on <= 0) { if (this.still > 0.02) return; this.still += this.dt; } else this.still = 0;
    // It is heard twice: straight from the wheel and a moment later from the ground. In the air the echo comes later and softer: the buzz opens up. Every bump moves it a little, that keeps the tone alive
    for (let i = 0; i < n; i++) X[i] = Y[i] = 0; h.use(h.kind, 1 - 0.3 * sm); h.run(X, Y, 0, n, seen / WHEEL / this.sr, a); const from = this.ed, to = this.ed = this.sr * 0.001 * (0.95 + 2.9 * this.air + 0.05 * this.gust[5] + 0.10 * this.gust[3]), step = (to - from) / n, g = ECHO * (1 - 0.35 * this.air); let e = this.ew;
    for (let i = 0, d = from; i < n; i++, d += step) { E[e] = (X[i] + Y[i]) / 2; const q = e - d, k = Math.floor(q), f = q - k, y = (E[k & 1023] * (1 - f) + E[k + 1 & 1023] * f) * g; l[i] += X[i] + y; r[i] += Y[i] + y; e = e + 1 & 1023; } this.ew = e;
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
