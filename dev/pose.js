// Viewer hook: shows the first model (a rider) in a riding pose, with the bike if ?bike=assets/models/bike_dh.glb is given.
//   dev/viewer.html?m=assets/models/rider_kaan.glb&hook=dev/pose.js&pose=attack[,crouch,superman,…]&bike=…
// Several poses are laid out side by side. Poses come from src/render/riderPoses.js, the same code the game uses.
import { RiderRig } from '../src/render/riderRig.js';
import { PoseMixer, POSE_PRESETS } from '../src/render/riderPoses.js';
import { loadGLB } from '../src/core/assets.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import { paintModel } from '../src/render/paint.js';

export default async function ({ THREE, scene, root, views, q }) {
  const names = (q.get('pose') || 'attack').split(',').flatMap((n) => (n === 'all' ? Object.keys(POSE_PRESETS) : [n]));
  const src = root.children[0]; root.clear();
  const paint = (q.get('paint') || 'e8402a,16181c,f4f4f0,ffc21a').split(',').map((c) => '#' + c);
  let bikeSrc = null, BikeRig = null; const { StickBike } = await import('./stickbike.js');
  if (q.get('bike') && q.get('bike') !== '0') { bikeSrc = (await loadGLB('../' + q.get('bike'))).scene; paintModel(bikeSrc, { '*': ['#1b4d8f', '#0e0f12', '#ffd200', '#ffffff'] }); ({ BikeRig } = await import('../src/render/bikeRig.js')); }
  const gap = Number(q.get('gap') || 2.6), per = Number(q.get('percol') || Math.ceil(Math.sqrt(names.length * 1.6)));
  names.forEach((name, i) => {
    const g = new THREE.Group(); g.position.set((i % per) * gap, -Math.floor(i / per) * 2.5, 0); root.add(g);
    const rider = new RiderRig(SkeletonUtils.clone(src)); g.add(rider.root);
    const mix = new PoseMixer(rider), st = { ...(POSE_PRESETS[name] || POSE_PRESETS.attack) };
    let bike = null;
    if (BikeRig) bike = new BikeRig(bikeSrc.clone(true)); else if (q.get('bike') !== '0') bike = new StickBike();
    if (bike) g.add(bike.root);
    mix.preview(st, bike);
  });
  root.updateMatrixWorld(true);
  root.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } });
  const box = new THREE.Box3(); root.traverse((o) => { if (o.isBone) box.expandByPoint(o.getWorldPosition(new THREE.Vector3())); });
  box.expandByScalar(0.35);
  const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3());
  if (!q.get('keepcam')) views.forEach((v) => {
    const dir = v.position.clone().sub(v.userData.t).normalize(), asp = (innerWidth / Math.ceil(Math.sqrt(views.length))) / (innerHeight / Math.ceil(views.length / Math.ceil(Math.sqrt(views.length))));
    const zoom = Number(q.get('zoom') || 1), d = Math.max(s.y, s.z, s.x / asp) / 2 / Math.tan(Math.PI / 12) * 1.08 / zoom + s.z / 2;
    const t = c.clone(); if (q.get('at')) { const a = q.get('at').split(':').map(Number); t.set(...a); }
    v.position.copy(t).addScaledVector(dir, d); v.near = 0.02; v.far = 200; v.lookAt(t); v.userData.t = t;
  });
  const ground = scene.children.find((o) => o.geometry?.type === 'CircleGeometry'); if (ground) { ground.position.set(c.x, -0.351 - (Math.ceil(names.length / per) - 1) * 2.5, 0); ground.scale.setScalar(4); }
  const sun = scene.children.find((o) => o.isDirectionalLight), R = s.length() / 2;
  if (sun) { const d = sun.position.clone().sub(sun.target.position).normalize(); sun.target.position.copy(c); sun.position.copy(c).addScaledVector(d, R * 4); Object.assign(sun.shadow.camera, { left: -R * 1.2, right: R * 1.2, top: R * 1.2, bottom: -R * 1.2, far: R * 9 }); sun.shadow.camera.updateProjectionMatrix(); sun.shadow.normalBias = 0.01; sun.target.updateMatrixWorld(); }
}
