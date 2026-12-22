// Riding lines of ramps: [[x, y], …] relative to the foot of the ramp
import { DEG } from '../core/math.js';
// Circular take-off that ends at `angle` (degrees) and is `h` metres high
export function kickerLine(h, angle = 28, n = 12) { const a = angle * DEG, r = h / (1 - Math.cos(a)), P = []; for (let i = 0; i <= n; i++) { const q = a * i / n; P.push([r * Math.sin(q), r * (1 - Math.cos(q))]); } return P; }
// Landing: short flat deck at height h, then a slope down that runs out at the foot
export function landingLine(h, angle = 24, flat = 1.2, n = 8) { const a = angle * DEG, P = [[0, h], [flat, h]], t = 1.4; let x = flat, y = h; for (let i = 1; i <= 4; i++) { const q = a * i / 4; x += t / 4 * Math.cos(q); y -= t / 4 * Math.sin(q); P.push([x, y]); } const run = Math.max(0.5, (y - 0.35) / Math.tan(a)); x += run; y -= run * Math.tan(a); P.push([x, y]); for (let i = 1; i <= n; i++) { const q = a * (1 - i / n); x += 0.22 * Math.cos(q); y -= 0.22 * Math.sin(q) ; P.push([x, Math.max(0, y)]); } P[P.length - 1][1] = 0; return P; }
