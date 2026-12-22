// Viewer hook: several riders, poses and turns on one sheet, each in the colours of the garage.
//   dev/viewer.html?m=assets/models/rider_kaan.glb&hook=dev/cast.js&items=kaan:attack:90,defne:idle:-30:1&percol=4&gap=1.8&el=15&zoom=1
// item = rider id (or file path with '/') : pose : turn in degrees (0 = side, 90 = seen from behind, -90 = from the front) [: 0 = no bike]
import { RiderRig as Rig0 } from '../src/render/riderRig.js';
import { PoseMixer, POSE_PRESETS } from '../src/render/riderPoses.js';
import { loadGLB } from '../src/core/assets.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import { paintModel, applyPaint } from '../src/render/paint.js';
import { SLOTS, colorById, lookOf } from '../src/game/garage.js';

export default async function ({ THREE, scene, root, views, q }) {
  const RiderRig = q.get('rig') ? (await import('/' + q.get('rig'))).RiderRig : Rig0; root.clear(); const items = (q.get('items') || 'kaan:attack:90').split(',').map((s) => s.split(':')), per = Number(q.get('percol') || 4), gap = Number(q.get('gap') || 1.7), high = Number(q.get('rowh') || 2.1), files = {}, rigs = [];
  let bikeSrc = null, BikeRig = null; try { bikeSrc = (await loadGLB('../assets/models/bike_dh.glb')).scene; for (const k of ['JockeyT', 'JockeyG']) if (!bikeSrc.getObjectByName(k)) { const o = new THREE.Object3D(); o.name = k; (bikeSrc.getObjectByName('DerCage') || bikeSrc).add(o); } ({ BikeRig } = await import('../src/render/bikeRig.js')); new BikeRig(bikeSrc.clone(true)); paintModel(bikeSrc, { '*': ['#1b4d8f', '#0e0f12', '#ffd200', '#ffffff'] }); } catch (e) { console.log('stick bike: ' + e.message); BikeRig = null; }
  const { StickBike } = await import('./stickbike.js'), box = new THREE.Box3(), at = (q.get('at') || '').split(':').map(Number);
  for (const [i, [id, pose, turn, bk, dx, dy, dz]] of items.entries()) {
    const file = id.includes('/') ? '../' + id : `../assets/models/rider_${id}.glb`, name = id.replace(/.*rider_|\.glb/g, ''); files[file] ||= (await loadGLB(file)).scene;
    const g = new THREE.Group(), sp = new THREE.Group(); g.position.set((i % per) * gap, -Math.floor(i / per) * high, 0); g.add(sp); root.add(g); const rider = new RiderRig(SkeletonUtils.clone(files[file])); sp.add(rider.root);
    const look = lookOf({ d: { look: { rider: name, riders: {} } } }), paint = {}; for (const s of SLOTS) { const v = look[s.id]; if (v) paint[s.paint] = colorById(v[1]).c; } paint.Shoes = paint.Gloves;
    rider.root.traverse((o) => { if (o.isMesh) { const m = o.material; if (m.name.startsWith('PAINT_')) applyPaint(m, paint[m.name.slice(6)] || colorById('gece').c); } });
    let bike = null; if (bk !== '0') { bike = BikeRig ? new BikeRig(bikeSrc.clone(true)) : new StickBike(); sp.add(bike.root); }
    new PoseMixer(rider).preview({ ...(POSE_PRESETS[pose] || POSE_PRESETS.attack) }, bike); sp.position.x = -0.1; rigs.push([rider, (Number(turn) || 0) * Math.PI / 180]); g.rotation.y = (Number(turn) || 0) * Math.PI / 180;
  }
  root.updateMatrixWorld(true); for (const r of rigs) for (let k = 0; k < 90; k++) r[0].updateTail(1 / 60, new THREE.Vector3(-14, 0, 0).applyAxisAngle(new THREE.Vector3(0, 1, 0), r[1]));
  root.updateMatrixWorld(true); root.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } });
  const nx = Math.min(per, items.length), ny = Math.ceil(items.length / per), c = new THREE.Vector3((nx - 1) * gap / 2, 0.55 - (ny - 1) * high / 2, 0), el = Number(q.get('el') || 12) * Math.PI / 180, zoom = Number(q.get('zoom') || 1); if (at.length > 1) c.add(new THREE.Vector3(...at));
  for (const v of views.slice(0, 1)) { const h = Math.max(ny * high, nx * gap / (innerWidth / innerHeight)), d = h / 2 / Math.tan(Math.PI / 24) / zoom / 1.45; v.fov = 15; v.near = 0.1; v.far = 200; v.position.copy(c).add(new THREE.Vector3(0, Math.sin(el) * d, Math.cos(el) * d)); v.lookAt(c); v.userData.t = c; v.updateProjectionMatrix(); }
  const ground = scene.children.find((o) => o.geometry?.type === 'CircleGeometry'); if (ground) ground.visible = ny === 1 && !q.get('flat') ? true : false; if (ground) { ground.position.set(c.x, -0.351, 0); ground.scale.setScalar(6); }
  const sun = scene.children.find((o) => o.isDirectionalLight), R = Math.max(nx * gap, ny * high) / 2 + 1; if (sun) { sun.target.position.copy(c); sun.position.copy(c).add(new THREE.Vector3(-3, 7, 6)); Object.assign(sun.shadow.camera, { left: -R, right: R, top: R, bottom: -R, far: 40 }); sun.shadow.camera.updateProjectionMatrix(); sun.shadow.normalBias = 0.01; sun.target.updateMatrixWorld(); }
}
