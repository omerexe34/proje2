// Light of a map, read from looks.json. The same numbers drive the baker (tools/bake/look.py), so rider and scenery match.
import * as THREE from 'three';
import { U, disp, toneJS, moody } from './globals.js';
import { DEG } from '../core/math.js';

let all = null;
// `of`: the look of another map at another time of day. It keeps the models and tiles of that map; what it does not say itself is taken from there (the same in look.py)
export function resolve(L) { for (const [k, d] of Object.entries(L)) if (d.of) { const b = L[d.of]; L[k] = { ...b, ...d, sun: { ...b.sun, ...d.sun }, sky: { ...b.sky, ...d.sky }, fog: { ...b.fog, ...d.fog }, scene: { ...b, sun: { ...b.sun, az: (d.sun || b.sun).az ?? b.sun.az, el: (d.sun || b.sun).el ?? b.sun.el, ...d.set } } }; } return L; }
export async function loadLooks(url = new URL('./looks.json', import.meta.url)) { return all || (all = resolve(await (await fetch(url)).json())); }
// azimuth: 0 = straight into the picture (-Z), 90 = from the right, 180 = from the camera
export const dirFrom = (az, el) => new THREE.Vector3(Math.sin(az * DEG) * Math.cos(el * DEG), Math.sin(el * DEG), -Math.cos(az * DEG) * Math.cos(el * DEG));
const lin = (hex, k = 1) => new THREE.Color(hex).multiplyScalar(k);

export class Look {
  constructor(d, name = '') {
    this.name = name; this.base = d.of || name; this.d = d; const s = d.sun, k = d.sky; this.exposure = d.exposure ?? 1; this.dir = dirFrom(s.az, s.el); this.sun = lin(s.color); this.power = s.power; this.zen = lin(k.zenith, k.power); this.mid = lin(k.mid, k.power); this.hor = lin(k.horizon, k.power); this.glow = k.glow ?? 0.4; this.street = lin(d.street || '#8b8478'); this.wall = lin(d.opposite || '#b9a88f'); this.night = !!d.lamps; this.lamps = d.lamps || null;
    this.scene = d.scene ? new Look(d.scene, this.base) : this;          // what the scenery is baked with: the light of its own map, only the sun may stand elsewhere
    this.amb = this.mid.clone().multiplyScalar(0.5).add(this.hor.clone().multiplyScalar(0.3)).add(this.zen.clone().multiplyScalar(0.2));
  }
  // Shared uniforms: exposure, haze, colour of the shade
  apply() {
    const F = this.d.fog || {}; U.uExposure.value = this.exposure; U.uEarth.value = this.d.earth ?? 0; disp(F.color || '#cfdde8', U.uFogC.value); disp(F.sun || F.color || '#f6e6cc', U.uFogSunC.value); U.uFogSun.value.copy(this.dir); this.fog = [F.density ?? 0.0022, F.falloff ?? 0.012, 0, F.max ?? 0.85]; U.uFogP.value.set(...this.fog); U.uFogQ.value.set(F.exp ?? 5, F.amount ?? 0.6, 0, 0);
    const M = this.d.mood; moody.on = !!M; if (M) { U.uMoodA.value.set(...M.dark, M.color ?? 1); U.uMoodB.value.set(...M.light); } moody.leaf = !!this.d.dry; U.uDry.value.set(...(this.d.dry || [1, 1, 1])); moody.turf = !!this.d.turf; U.uTurf.value.set(...(this.d.turf || [1, 1, 1]));
    // display colour of a grey street in the shade, relative to the same street in the sun
    const S = this.scene, e = S.power * Math.max(0.15, S.dir.y) / Math.PI, g = 0.32, k = S.shade(), sh = toneJS(k[0] * g, k[1] * g, k[2] * g, S.exposure), c = S.sun, li = toneJS((k[0] + c.r * e) * g, (k[1] + c.g * e) * g, (k[2] + c.b * e) * g, S.exposure); U.uShadowC.value.set(sh[0] / li[0], sh[1] / li[1], sh[2] / li[2], 1);
    // below the rider: in daylight the shade of the street, a little deeper where baked shade is deeper too (`shade`, measured in pictures); at night the soft shadow of many lamps
    const q = this.d.shade || (this.night ? [0.55, 0.56, 0.62] : [1, 1, 1]), C = U.uShadowC.value, n = this.night ? 1 : 0; U.uShade.value.set(...q, n); U.uHeroC.value.set(q[0] * (n || C.x), q[1] * (n || C.y), q[2] * (n || C.z), 1);
  }
  // Light that reaches an open street in the shade: sky, and sunshine thrown back by street and houses (the same in tools/bake/floors.py)
  shade() { const a = this.amb, c = this.sun, e = this.power * Math.max(0.15, this.dir.y) / Math.PI, w = this.wall, t = this.street; return ['r', 'g', 'b'].map((q) => a[q] * 0.72 + c[q] * e * (0.12 * w[q] + 0.10 * t[q])); }
  // Surroundings that light and reflect in rider and bike: sky, sunny street below, houses on both sides. → prefiltered texture
  env(renderer) {
    const C = (c) => ({ value: new THREE.Vector3(c.r, c.g, c.b) }), eSun = this.power * Math.max(0, this.dir.y) / Math.PI, ground = this.street.clone().multiply(this.sun.clone().multiplyScalar(eSun * 0.62).add(this.amb.clone().multiplyScalar(0.75))), op = this.wall.clone().multiply(this.amb.clone().multiplyScalar(0.55).add(this.sun.clone().multiplyScalar(eSun * 0.35)));
    const m = new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false, uniforms: { zen: C(this.zen), mid: C(this.mid), hor: C(this.hor), gr: C(ground), op: C(op), sd: { value: this.dir }, sc: C(this.sun.clone().multiplyScalar(this.power)), gl: { value: this.glow }, wh: { value: this.d.walls ?? 0.34 } },
      vertexShader: 'varying vec3 vD; void main(){ vD = position; gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 ); }',
      fragmentShader: `varying vec3 vD; uniform vec3 zen, mid, hor, gr, op, sd, sc; uniform float gl, wh;
        void main(){ vec3 d = normalize( vD ); float z = max( d.y, 0.0 ), g = max( dot( d, sd ), 0.0 ), el = d.y / max( length( d.xz ), 1e-3 ); vec3 c = z < 0.3 ? mix( hor, mid, pow( z / 0.3, 0.7 ) ) : mix( mid, zen, pow( ( z - 0.3 ) / 0.7, 0.8 ) );
          c = c * ( 1.0 + 0.35 * gl * g * g * g ) + sc * 0.055 * gl * pow( g, 24.0 ); float w = smoothstep( wh + 0.08, wh - 0.08, el - 0.12 * sin( d.x * 9.0 ) ) * smoothstep( 0.05, 0.35, abs( d.z ) ); vec2 wq = vec2( atan( d.z, d.x ) * 14.0, el * 13.0 ), wf = abs( fract( wq ) - 0.5 ); c = mix( c, op * ( 1.0 - 0.7 * smoothstep( 0.32, 0.24, wf.x ) * smoothstep( 0.36, 0.28, wf.y ) ) * 1.12, w * 0.9 ); c = mix( c, gr, smoothstep( 0.03, - 0.05, d.y ) ); gl_FragColor = vec4( c, 1.0 ); }` });
    const s = new THREE.Scene(), o = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), m), g = new THREE.PMREMGenerator(renderer); o.frustumCulled = false; s.add(o); const rt = g.fromScene(s, 0.004, 0.1, 100, { size: 256 }); g.dispose(); m.dispose(); o.geometry.dispose(); return rt;
  }
}
