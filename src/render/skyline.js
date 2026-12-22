// Sky and far scenery of a map: finished pictures in display colours (tools/bake), one texture read per pixel, drawn behind everything.
import * as THREE from 'three';
import { U, FOG_V, WHITE } from './globals.js';
import { DEG } from '../core/math.js';

export function loadPicture(url, { repeat = false, aniso = 4, mips = true } = {}) {
  return new Promise((ok) => { const i = new Image(); i.onload = () => { const t = new THREE.Texture(i); t.colorSpace = THREE.NoColorSpace; t.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping; t.generateMipmaps = mips; t.minFilter = mips ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter; t.anisotropy = aniso; t.needsUpdate = true; ok(t); }; i.onerror = () => ok(null); i.src = url; });
}

// The dome. The panorama covers azimuth a0..a1 (0 = straight into the picture, + = to the right) and elevation e0..e1, in degrees.
export class SkyDome {
  constructor(look, picture = null, area = [-100, 100, -6, 64]) {
    const v = (c) => ({ value: new THREE.Vector3(c.r, c.g, c.b) }); this.picture = picture;
    this.mat = new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false, toneMapped: false, defines: picture ? { PIC: 1 } : {},
      uniforms: { ...U, map: { value: picture || WHITE }, area: { value: new THREE.Vector4(...area.map((q) => q * DEG)) }, zen: v(look.zen), mid: v(look.mid), hor: v(look.hor), sc: v(look.sun.clone().multiplyScalar(look.power)), sd: { value: look.dir }, gl: { value: look.glow } },
      vertexShader: 'varying vec3 vD; void main(){ vD = position; vec4 p = projectionMatrix * vec4( mat3( viewMatrix ) * position, 1.0 ); gl_Position = p.xyww; gl_Position.z = p.w * 0.99999; }',
      fragmentShader: `varying vec3 vD; uniform sampler2D map; uniform vec4 area; uniform vec3 zen, mid, hor, sc, sd, uFogC; uniform float gl;
        void main(){ vec3 d = normalize( vD );
        #ifdef PIC
          float az = atan( d.x, - d.z ); az += az < -2.27 ? 6.2831853 : 0.0; float el = asin( clamp( d.y, -1.0, 1.0 ) ); vec2 uv = vec2( ( az - area.x ) / ( area.y - area.x ), ( el - area.z ) / ( area.w - area.z ) ); gl_FragColor = vec4( textureLod( map, vec2( 1.0 - abs( 1.0 - mod( uv.x, 2.0 ) ), clamp( uv.y, 0.001, 0.999 ) ), 0.0 ).rgb, 1.0 );
        #else
          float z = max( d.y, 0.0 ), g = max( dot( d, sd ), 0.0 ); vec3 c = z < 0.3 ? mix( hor, mid, pow( z / 0.3, 0.7 ) ) : mix( mid, zen, pow( ( z - 0.3 ) / 0.7, 0.8 ) ); c = c * ( 1.0 + 0.35 * gl * g * g * g ) + sc * 0.055 * gl * pow( g, 24.0 );
          gl_FragColor = vec4( mix( toDisplay( c ), uFogC, smoothstep( 0.10, -0.02, d.y ) * 0.8 ), 1.0 );
        #endif
        }` });
    this.mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 20), this.mat); this.mesh.frustumCulled = false; this.mesh.matrixAutoUpdate = false; this.mesh.renderOrder = 50; this.mesh.name = 'Sky';
  }
  dispose() { this.picture?.dispose(); this.mat.dispose(); this.mesh.geometry.dispose(); }
}

// Pictures with transparent edges that stand far behind the trail. Each one is as wide as its stretch of the world, so it slides by with the
// right perspective. { image, z, y (bottom), h (metres), w, x, tile (repeat along the trail), sink (follows the trail downhill: 0..1), haze }
export class Layers {
  constructor(defs = [], base = '', aniso = 4) {
    this.group = new THREE.Group(); this.group.name = 'Far'; this.items = [];
    this.jobs = defs.map((d, i) => loadPicture(base + d.image, { repeat: !!d.tile, aniso }).then((t) => {
      if (!t) return console.warn('no picture ' + d.image); const w = d.w || d.h * t.image.width / t.image.height;
      const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, fog: false, toneMapped: false, uniforms: { ...U, map: { value: t }, P: { value: new THREE.Vector4(1, 0, d.haze ?? 0, d.glow ?? 0) } },
        vertexShader: 'varying vec2 vUv; uniform vec4 P; void main(){ vUv = vec2( uv.x * P.x + P.y, uv.y ); gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4( position, 1.0 ); gl_Position.z = min( gl_Position.z, gl_Position.w * 0.99998 ); }',
        fragmentShader: 'varying vec2 vUv; uniform sampler2D map; uniform vec4 P; uniform vec3 uFogC; void main(){ vec4 t = texture2D( map, vUv ); if( t.a < 0.004 ) discard; gl_FragColor = vec4( mix( t.rgb, uFogC, P.z ), t.a ); }' });
      const o = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).translate(0, 0.5, 0), m); o.frustumCulled = false; o.renderOrder = 60 + i; this.group.add(o); this.items.push({ d, o, w, u: m.uniforms.P.value });
    }));
  }
  ready() { return Promise.all(this.jobs); }
  update(cam, ground) {
    for (const { d, o, w, u } of this.items) {
      const dist = cam.position.z - d.z, y = (d.y || 0) + ground * (d.sink ?? 1);
      if (d.tile) { const W = Math.max(w, dist * 5.2); o.scale.set(W, d.h, 1); const cx = cam.position.x + dist * 0.55; o.position.set(cx, y, d.z); u.x = W / w; u.y = (cx - W / 2 - (d.x || 0)) / w; } else { o.scale.set(w, d.h, 1); o.position.set((d.x || 0) + cam.position.x * (d.follow || 0), y, d.z); }
    }
  }
  dispose() { for (const { o } of this.items) { o.material.uniforms.map.value.dispose(); o.material.dispose(); o.geometry.dispose(); } }
}
void FOG_V;
