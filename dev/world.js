// dev/world.html?biome=<id>[&level=<id>][&x=120][&y=1.2][&speed=14][&q=low|medium|high][&t=3]   side view as in the game
//   free camera: &cam=px:py:pz:tx:ty:tz (relative to the trail point at x)   &info=0 hides the text   &hero=0 no rider
import * as THREE from 'three';
import { Stage } from '../src/render/stage.js';
import { World } from '../src/render/world.js';
import { CameraRig } from '../src/render/camera.js';

const q = new URLSearchParams(location.search), id = q.get('biome') || 'uludag', x = +(q.get('x') ?? 60);
const t0 = performance.now(), biome = (await import(`../src/render/biomes/${id}.js`)).default, track = (await import(`../src/game/levels/${q.get('level') || id}.js`)).default();
const stage = new Stage(document.getElementById('c'), q.get('q') || 'high'); stage.auto = false;
const world = new World(stage, track, biome, { assets: '../assets/' }); await world.load();
const cam = stage.camera, rig = new CameraRig(cam), gy = track.top(x), a = track.slopeAngle(x, true), v = +(q.get('speed') ?? 14), h = +(q.get('y') ?? 0), s = { x, y: gy + 0.9 + h, vx: v * Math.cos(a), vy: v * Math.sin(a), speed: v, air: h > 0.3 ? 1 : 0, height: h, grounded: h < 0.3 };
if (q.get('hero') !== '0') { try { const { Hero } = await import('../src/render/hero.js'); const hero = await Hero.create(world, { assets: '../assets/' }); hero.static(s, a); window.__hero = hero; } catch (e) { console.log('hero: ' + e.message); } }
rig.update(0.016, s, world); if (q.get('cam')) { const c = q.get('cam').split(':').map(Number); cam.position.set(x + c[0], gy + c[1], c[2]); cam.lookAt(x + c[3], gy + c[4], c[5]); cam.updateMatrixWorld(); }
try { const { FX, Pickups } = await import('../src/render/fx.js'); const fx = new FX(world, { dir: world.sun, color: biome.sun.color, intensity: biome.sun.intensity ?? 3, ambient: biome.fog?.color || '#b8c8d4', ambientGain: 0.85 }), pk = new Pickups(world, track); world.addUpdater((dt, w) => { fx.update(dt, w.cam); pk.update(dt, new Set(), w.cam.position.x); }); } catch (e) { console.log('fx: ' + e.message); }
const T = +(q.get('t') ?? 2); for (let i = 0; i < 3; i++) world.update(T / 3, cam, s);
const t1 = performance.now(); stage.render(world.scene, 0, world.sun); const t2 = performance.now(); stage.render(world.scene, 0, world.sun);
const info = `${biome.name} x=${x} load ${(t1 - t0).toFixed(0)} ms, frame ${(performance.now() - t2).toFixed(0)} ms, calls ${stage.drawInfo.calls}, tris ${(stage.drawInfo.tris / 1000).toFixed(0)}k${world.missing.size ? ', missing ' + world.missing.size : ''}`;
if (q.get('info') !== '0') document.getElementById('info').textContent = info; console.log(info); if (world.missing.size) console.log('missing: ' + [...world.missing].join(' '));
// Try other light settings without reloading: __look({ fog: {…}, grade: {…}, sun: {…}, ambient, fill: {…}, cookie: {…} }); __at(x, y) moves the camera and the rider
window.__look = (o) => { const B = world.biome; for (const k of Object.keys(o)) if (o[k] && typeof o[k] === 'object') B[k] = { ...B[k], ...o[k] }; else B[k] = o[k]; if (o.sun) { world.light.color.set(B.sun.color); world.light.intensity = B.sun.intensity; } if (o.fill) world.fill.intensity = B.fill.intensity; world.scene.environmentIntensity = B.ambient; world.applyAtmosphere(); world.update(0.016, cam, s); stage.render(world.scene, 0, world.sun); };
window.__at = async (nx, h = 0, v = 14) => { const g = track.top(nx), an = track.slopeAngle(nx, true); Object.assign(s, { x: nx, y: g + 0.9 + h, vx: v * Math.cos(an), vy: v * Math.sin(an), air: h > 0.3 ? 1 : 0, height: h, grounded: h < 0.3 }); window.__hero?.static(s, an); rig.snap(); rig.update(0.016, s, world); for (let i = 0; i < 3; i++) world.update(0.3, cam, s); stage.render(world.scene, 0, world.sun); };
window.__world = world; window.__stage = stage; window.__ready = true;
