// What all shaders of a picture have in common: from where it is seen, where the sun stands, the haze, the rider, the time. Sent to each of sixty shaders, number by number, this is a third of the 1100 commands
// of a picture, and on a phone both the page and the graphics driver have work with every one of them. Here it is written once, right before anything is drawn, into a small piece of memory that all
// shaders look into (a uniform block). The shaders stay as they are written: while their text goes to the chip the declaration of such a number is taken out and its name stands for its place in the block.
// Whatever moves with bones is worked out in the metres of the town right away (three.js goes through the space of the mesh and back again): the matrices of the mesh need not be sent either.
import * as THREE from 'three';
import { U } from './globals.js';
import { SOIL } from './mud.js';

const PASS = 'layout( std140 ) uniform Pass { highp mat4 kProj; highp mat4 kView; highp mat4 kSunM; highp mat4 kShadeM[ 1 ]; highp vec4 kEye; highp vec4 kFog; highp vec4 kSunD; highp vec4 kSunC; highp vec4 kHero; highp vec4 kFeet[ 2 ]; highp vec4 kMore; highp vec4 kSoil; };\n', FLOATS = 100;
// name in the shaders → kind, how many, what stands for it
const NAMES = { projectionMatrix: ['mat4', 0, 'kProj'], viewMatrix: ['mat4', 0, 'kView'], uShadowM: ['mat4', 0, 'kSunM'], directionalShadowMatrix: ['mat4', 1, 'kShadeM'], cameraPosition: ['vec3', 0, 'kEye.xyz'], uFogP: ['vec4', 0, 'kFog'], uHero: ['vec4', 0, 'kHero'], uFeet: ['vec4', 2, 'kFeet'], uTime: ['float', 0, 'kMore.x'], uSoil: ['vec4', 0, 'kSoil'] };
const SUN = 'uniform DirectionalLight directionalLights[ 1 ];', HEAD = /^uniform mat4 (modelMatrix|viewMatrix);$/m;
// The text of a shader on its way to the chip
export function rewrite(t) {
  // (shadows are drawn from the sun, before the block is written; what is worked out for every point of houses and ground keeps its own numbers: some chips are quicker with those, and there are few of them)
  if (globalThis.__plain || !t.startsWith('#version 300 es') || !HEAD.test(t) || /#define SHADER_TYPE Mesh(Depth|Distance)Material/.test(t) || (!/^uniform mat4 modelMatrix;$/m.test(t) && !/#define SHADER_TYPE Mesh/.test(t))) return t;
  const used = new Set(), own = /#define OWN_AIR/.test(t), bones = /^#define USE_SKINNING$/m.test(t) && /^uniform mat4 modelMatrix;$/m.test(t); let s = t;
  if (bones) s = s.replace(/^uniform mat4 modelMatrix;$/m, 'const mat4 modelMatrix = mat4( 1.0 );').replace(/^uniform mat4 modelViewMatrix;$/m, '#define modelViewMatrix viewMatrix').replace(/^uniform mat3 normalMatrix;$/m, '#define normalMatrix mat3( viewMatrix )').replace(/uniform mat4 bindMatrixInverse;/g, 'const mat4 bindMatrixInverse = mat4( 1.0 );');
  s = s.replace(/\buniform\s+(?:(highp|mediump|lowp|LITE)\s+)?(\w+)\s+([^;{}]+);/g, (all, fine, kind, names) => {
    if (fine && fine !== 'highp') return all; const L = names.split(','), rest = L.filter((q) => { const m = q.trim().match(/^(\w+)\s*(?:\[\s*(\d+)\s*\])?$/), n = m && Object.hasOwn(NAMES, m[1]) && NAMES[m[1]]; if (!n || n[0] !== kind || n[1] !== +(m[2] || 0) || (own && m[1] === 'uFogP')) return true; used.add(m[1]); return false; });
    return rest.length === L.length ? all : rest.length ? `uniform ${fine ? fine + ' ' : ''}${kind} ${rest.map((q) => q.trim()).join(', ')};` : '';
  });
  if (s.includes(SUN)) { const q = s.replace(SUN, '').replace(/directionalLights\[ 0 \]/g, 'DirectionalLight( kSunD.xyz, kSunC.xyz )'); if (!/directionalLights/.test(q)) { s = q; used.add(SUN); } }
  if (!used.size) return t; const at = t.search(HEAD), head = t.slice(0, at); if (s.slice(0, at) !== head) return t;
  return head + PASS + [...used].filter((n) => n !== SUN).map((n) => `#define ${n} ${NAMES[n][2]}\n`).join('') + s.slice(at);
}

export class Block {
  constructor(r) { this.r = r; this.g = r.getContext(); this.D = new Float32Array(FLOATS); this.B = null; this.i = 0; this.a = new THREE.Vector3(); this.b = new THREE.Vector3(); const g = this.g, f = g.shaderSource; g.shaderSource = function (s, t) { f.call(g, s, rewrite(t)); }; this._make(); r.domElement.addEventListener('webglcontextrestored', () => this._make()); }
  // A piece of its own for each pass, a dozen in turn: the chip may still be reading the last one. (One of them has to be there from the start, whether a shader looks into it or not.)
  _make() { const g = this.g; this.B = Array.from({ length: 12 }, () => { const q = g.createBuffer(); g.bindBuffer(g.UNIFORM_BUFFER, q); g.bufferData(g.UNIFORM_BUFFER, FLOATS * 4, g.DYNAMIC_DRAW); return q; }); g.bindBufferBase(g.UNIFORM_BUFFER, 0, this.B[0]); }
  // Before the first thing of a pass is drawn. lights: those that throw a shadow
  fill(cam, scene, lights) {
    const g = this.g, D = this.D, e = cam.matrixWorld.elements, { a, b } = this; if (scene.userData.flat) return; let l = null; for (const q of lights) if (q.isDirectionalLight) { l = q; break; } if (!l) for (const q of scene.children || []) if (q.isDirectionalLight && q.visible) { l = q; break; }
    D.set(cam.projectionMatrix.elements, 0); D.set(cam.matrixWorldInverse.elements, 16); D.set(U.uShadowM.value.elements, 32); D[64] = e[12]; D[65] = e[13]; D[66] = e[14]; let v = U.uFogP.value; D[68] = v.x; D[69] = v.y; D[70] = v.z; D[71] = v.w;
    if (l) { if (l.castShadow) D.set(l.shadow.matrix.elements, 48); a.setFromMatrixPosition(l.matrixWorld).sub(b.setFromMatrixPosition(l.target.matrixWorld)).transformDirection(cam.matrixWorldInverse); D[72] = a.x; D[73] = a.y; D[74] = a.z; const c = l.color, k = l.intensity; D[76] = c.r * k; D[77] = c.g * k; D[78] = c.b * k; }
    v = U.uHero.value; D[80] = v.x; D[81] = v.y; D[82] = v.z; D[83] = v.w; const F = U.uFeet.value; for (let i = 0; i < 2; i++) { v = F[i]; const o = 84 + i * 4; D[o] = v.x; D[o + 1] = v.y; D[o + 2] = v.z; D[o + 3] = v.w; } D[92] = U.uTime.value; v = SOIL.uSoil.value; D[96] = v.x; D[97] = v.y; D[98] = v.z; D[99] = v.w;
    const q = this.B[(this.i = (this.i + 1) % this.B.length)]; g.bindBufferBase(g.UNIFORM_BUFFER, 0, q); g.bufferSubData(g.UNIFORM_BUFFER, 0, D);
  }
}
