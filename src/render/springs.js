// What the eye has to see of the suspension and of the body above it. The physics squeezes fork and shock within a tenth of a second and lets them go within two; here they
// follow a blow at once and come back slowly, like a damped fork. The wheels stay on the ground and the frame sinks between them; the body is a weight on two springs,
// legs and arms, that feels what the bike under it feels. Nothing of this goes back into the physics: times and scores do not know about it.
import { clamp, clamp01, damp, smooth01 } from '../core/math.js';

const T = 0.2, BASE = 1.255, REAR = 0.44, COMX = 0.06, GRIP = 0.455 - COMX;      // travel; wheelbase and rear centre; from the centre of mass to the bottom bracket and to the grips
// The fork, on which less weight lies, goes in deeper than in the physics, so that both ends work (h: how fresh the landing is); the end of the travel stays the end
const deep = (x, h, k) => T * (1 - Math.pow(1 - clamp(x / T, 0, 1), 1 + k * h));
// How hard he came down can be seen: v metres per second into the ground press them together to `at` metres at the most, softly towards the end. A hop takes half of the travel, a jump three
// quarters, the last centimetre is left for the big drops. (h: long after a landing nothing is held back, a hollow in the ground presses as it does)
const held = (x, v, a, b, w, h) => { const at = a - b * Math.exp(-v / w) + 0.1 * (1 - h), S = 0.03; return x < at - S ? x : at - S * Math.exp((at - S - x) / S); };

export class Springs {
  constructor() { this.reset(); }
  reset() {
    this.r = this.f = 0.05; this.vr = this.vf = 0;           // travel shown (metres) and how fast it is coming back
    this.lr = this.lf = 0;                                   // how much lower than in the physics the frame is above each wheel
    this.hit = 0; this.vn = 0; this.air = false;             // how fresh the last landing is, how hard it was
    this.load = this.dive = 0; this.on = 1;                  // pressed down before a jump; brakes; weight on the wheels
    this.legs = this.vl = this.arms = this.va = 0;           // hips and shoulders, metres from where they belong (+ = up)
    this.w = 0; this.flat = 0; this.fresh = true;
    this.rear = this.front = 0.05; this.tilt = this.low = 0;  // the result: travel for the bike, how the frame is tilted and how much lower the bottom bracket is
  }
  // I: { brake, pedal, crank, buzzR, buzzF }, how the rider feels about it
  update(run, I, dt) {
    const s = run.sim, tr = run.track, R = s.jr.s, F = s.jf.s, v = s.speed, c0 = s.contact[0], c1 = s.contact[1], any = c0 || c1, sa = Math.sin(s.ch.a), ca = Math.cos(s.ch.a); if (this.fresh) { this.r = R; this.f = F; this.w = s.ch.w; this.fresh = false; } const h = Math.min(dt, 0.05); if (h <= 0) return this;
    // ---- landing
    if (any && this.air) { this.hit = 1; this.air = false; }
    if (!any) { const p = s.landPred; if (s.airTime > 0.12) { this.air = true; const g = p ? p.angle : s.ch.a; this.vn = Math.max(0, Math.sin(g) * s.ch.vx - Math.cos(g) * s.ch.vy); } } else this.hit = damp(this.hit, 0, 2.6, h);
    this.on = damp(this.on, any ? 1 : 0, 11, h);
    // ---- what the rider does to them: presses down before a jump, brakes, pedals
    this.load = damp(this.load, s.jumpHeld && any ? 0.35 + 0.65 * s.charge : 0, s.jumpHeld ? 13 : 26, h); this.dive = damp(this.dive, I.brake * clamp01(v / 5), 8, h);
    const lr = this.on * (0.046 * this.load - 0.014 * this.dive + I.pedal * (0.006 + 0.007 * Math.sin(2 * I.crank))), lf = this.on * (0.036 * this.load + 0.034 * this.dive - 0.004 * I.pedal);
    // ---- travel
    const g0 = c0 ? 0 : gap(tr, s.rw), g1 = c1 ? 0 : gap(tr, s.fw), n0 = c0 || (g0 < 0.05 && s.airTime < 0.3), n1 = c1 || (g1 < 0.05 && s.airTime < 0.3);
    const hf = smooth01(this.hit * 1.6); this._side('r', 'vr', clamp(held(R, this.vn, 0.218, 0.112, 5.2, hf) + lr, 0, T), n0, h); this._side('f', 'vf', clamp(held(deep(F, this.hit, 0.55), this.vn, 0.208, 0.120, 5.4, hf) + lf, 0, T), n1, h);
    const xr = clamp(this.r + I.buzzR, 0, T), xf = clamp(this.f + I.buzzF, 0, T); this.rear = xr; this.front = xf;
    this.lr = n0 ? damp(this.lr, xr - R + g0, 38, h) : Math.min(damp(this.lr, 0, 5, h), g0 + xr - R); this.lf = n1 ? damp(this.lf, xf - F + g1, 38, h) : Math.min(damp(this.lf, 0, 5, h), g1 + xf - F);
    this.tilt = (this.lr - this.lf) / BASE; this.low = this.lr - REAR * this.tilt; this.flat = damp(this.flat, any ? this.hit * clamp01(this.vn / 9) : 0, any ? 40 : 10, h);
    // ---- the body: what the bike feels (without its own weight) presses legs and arms together, their springs bring everything up again
    const al = clamp((s.ch.w - this.w) / h, -60, 60), fu = clamp(-s.accX * sa + (s.accY + s.gravity) * ca, -20, 160); this.w = s.ch.w; const f0 = s.gravity * ca * this.on;
    for (let i = 0; i < 3; i++) {
      const d = h / 3, kl = 74 * (1 + 10 * this.legs * this.legs), ka = 62 * (1 + 10 * this.arms * this.arms);
      this.vl += (-kl * this.legs - (this.vl < 0 ? 10.5 : 13) * this.vl - (fu - al * COMX - f0) * 0.80) * d; this.legs = clamp(this.legs + this.vl * d, -0.27, 0.14);
      this.va += (-ka * this.arms - (this.va < 0 ? 9 : 12) * this.va - (fu + al * GRIP - f0) * 0.80) * d; this.arms = clamp(this.arms + this.va * d, -0.30, 0.14);
    }
    return this;
  }
  // In at once; back with a beginning and an end, never faster than half a metre per second while the wheel is on the ground. In the air the wheel drops to full length
  _side(x, v, to, near, h) {
    if (to >= this[x]) { this[x] = to; this[v] = 0; return; } const d = this[x] - to; this[v] = damp(this[v], near ? clamp(d * 3.4, 0.06, 0.52) : 1.5, near ? 13 : 28, h); this[x] = Math.max(to, this[x] - this[v] * h);
  }
}
// Height of a wheel above the ground
const gap = (T, w) => clamp(w.y - 0.36 - T.topBelow(w.x, w.y + 0.3), 0, 9);
