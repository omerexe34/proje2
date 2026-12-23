// three.js looks at every number it is about to send to the graphics chip: has it changed? The functions that do so are shared by lists of all kinds, and on that general way every
// single number is wrapped up as an object of its own: about 45 KB of rubbish for one picture, swept away several times a second, and every sweep can cost a phone a picture.
// (Points and colours come in too many kinds for one function that reads x, y and z: each puts its own three numbers down in T.)
// Here vectors and matrices get functions of their own with a fixed list of numbers each: no rubbish, and a little faster. They belong to a program, so this is done once after building it.
const F = Math.fround, T = new Float32Array(4), GL = { VEC2: 35664, VEC3: 35665, VEC4: 35666, MAT3: 35675, MAT4: 35676 };
const SET = {
  [GL.VEC2]: [2, function (g, v) { const c = this.f, o = v.x !== undefined, x = F(o ? v.x : v[0]), y = F(o ? v.y : v[1]); if (c[0] !== x || c[1] !== y) { c[0] = x; c[1] = y; g.uniform2f(this.addr, x, y); } }],
  [GL.VEC3]: [3, function (g, v) { const c = this.f; if (v.toArray) v.toArray(T); else { T[0] = v[0]; T[1] = v[1]; T[2] = v[2]; } const x = T[0], y = T[1], z = T[2]; if (c[0] !== x || c[1] !== y || c[2] !== z) { c[0] = x; c[1] = y; c[2] = z; g.uniform3f(this.addr, x, y, z); } }],
  [GL.VEC4]: [4, function (g, v) { const c = this.f, o = v.x !== undefined, x = F(o ? v.x : v[0]), y = F(o ? v.y : v[1]), z = F(o ? v.z : v[2]), w = F(o ? v.w : v[3]); if (c[0] !== x || c[1] !== y || c[2] !== z || c[3] !== w) { c[0] = x; c[1] = y; c[2] = z; c[3] = w; g.uniform4f(this.addr, x, y, z, w); } }],
  [GL.MAT3]: [9, function (g, v) { const c = this.f, e = v.elements || v; let n = false; for (let i = 0; i < 9; i++) { const x = F(e[i]); if (c[i] !== x) { c[i] = x; n = true; } } if (n) g.uniformMatrix3fv(this.addr, false, c); }],
  [GL.MAT4]: [16, function (g, v) { const c = this.f, e = v.elements || v; let n = false; for (let i = 0; i < 16; i++) { const x = F(e[i]); if (c[i] !== x) { c[i] = x; n = true; } } if (n) g.uniformMatrix4fv(this.addr, false, c); }],
};
const each = (L, f) => { for (const u of L) if (u.seq) each(u.seq, f); else f(u); };
export function lean(renderer) {
  for (const p of renderer.info.programs) { if (p.lean) continue; const L = p.isReady?.() !== false && p.getUniforms?.().seq; if (!L) continue; p.lean = true; each(L, (u) => { const s = u.size === undefined && u.cache && SET[u.type]; if (s) { u.f = new Float32Array(s[0]).fill(NaN); u.setValue = s[1]; } }); }
}
