// Viewer hook for the bike: poses it through src/render/bikeRig.js.
//   dev/viewer.html?m=assets/models/bike_dh.glb&hook=dev/bike_hook.js&rear=0.1&front=0.1&steer=30&crank=45&whip=90
// Angles in degrees (steer, crank, whip, rspin, fspin, pr, pl), travel in metres. Several values separated by commas (rear=0,0.1,0.2) give several
// bikes: camera k shows bike k, or with row=1 all of them side by side, `gap` metres apart. Also: number=16, livery=takim|kirmizi|gece|kar|mor|kum, hide=Frame,Steer, check=1 (prints a report: FAIL / ok).
import { BikeRig, LIVERIES } from '../src/render/bikeRig.js';

export default async function ({ THREE, scene, root, views, q }) {
  const list = (k) => (q.get(k) || '').split(',').filter((s) => s !== ''), keys = ['rear', 'front', 'steer', 'crank', 'whip', 'rspin', 'fspin', 'pr', 'pl', 'livery', 'number'], val = Object.fromEntries(keys.map((k) => [k, list(k)]));
  const n = Math.max(1, ...keys.map((k) => val[k].length)), row = q.get('row') === '1', gap = row ? Number(q.get('gap') || 2.2) : 0, src = root.children[0], rad = Math.PI / 180, rigs = []; root.clear();
  for (let i = 0; i < n; i++) {
    const get = (k, d = 0) => { const v = val[k]; return v.length ? v[Math.min(i, v.length - 1)] : d; }, num = (k, f = 1) => Number(get(k)) * f;
    const rig = new BikeRig(src.clone(true)); rig.setPaint(LIVERIES[get('livery', 'takim')] || LIVERIES.takim); if (val.number.length) rig.setNumber(get('number'));
    rig.set({ rear: num('rear'), front: num('front'), steer: num('steer', rad), crank: num('crank', rad), whip: num('whip', rad), rearSpin: num('rspin', rad), frontSpin: num('fspin', rad), pedalR: num('pr', rad), pedalL: num('pl', rad) });
    for (const h of list('hide')) { const o = rig.nodes[h]; if (o) o.visible = false; }
    rig.root.position.x = i * gap; root.add(rig.root); rigs.push(rig);
  }
  root.updateMatrixWorld(true); window.rigs = rigs;
  if (n > 1 && !row) scene.onBeforeRender = (r, s, cam) => { const k = Math.max(0, views.indexOf(cam)) % n; rigs.forEach((g, i) => { g.root.visible = i === k; }); };
  if (n > 1 && row) {                                                      // frame the whole row
    const c = ((n - 1) * gap) / 2, k = 1 + ((n - 1) * gap) / 2; for (const v of views) { const d = v.position.clone().sub(v.userData.t).multiplyScalar(k * 0.72); v.userData.t.x += c; v.position.copy(v.userData.t).add(d); v.near *= 1; v.far = 200; v.lookAt(v.userData.t); v.updateProjectionMatrix?.(); }
    const g = scene.children.find((o) => o.geometry?.type === 'CircleGeometry'); if (g) { g.position.x += c; g.scale.setScalar(k * 1.5); }
    const sun = scene.children.find((o) => o.isDirectionalLight); if (sun) { sun.position.x += c; sun.target.position.x += c; Object.assign(sun.shadow.camera, { left: -1.4 * k, right: 1.4 * k }); sun.shadow.camera.updateProjectionMatrix(); sun.target.updateMatrixWorld(); }
  }
  if (q.get('check')) report(THREE, rigs[0]);
}

// Contract positions, linkage, chain and hoses over the whole range of motion.
function report(THREE, rig) {
  const out = [], v = new THREE.Vector3(), w = new THREE.Vector3(), ok = (name, err, tol, info = '') => out.push(`${err <= tol ? 'ok  ' : 'FAIL'} ${name}: ${info || (err * 1000).toFixed(3) + ' mm'}`);
  rig.root.position.set(0, 0, 0); const upd = (p) => { rig.set(p); rig.root.updateMatrixWorld(true); }, pos = (o, t) => t.setFromMatrixPosition(o.matrixWorld); upd({});
  const want = { gripR: [0.455, 0.7, 0.335], gripL: [0.455, 0.7, -0.335], pedalR: [0.165, 0.01, 0.15], pedalL: [-0.165, 0.01, -0.15], saddle: [-0.215, 0.521, 0], rearAxle: [-0.44, 0.01, 0], frontAxle: [0.815, 0.01, 0] };
  for (const [k, p] of Object.entries(want)) ok('anchor ' + k, pos(rig.anchors[k], v).distanceTo(w.set(...p)), 0.0015);
  for (const k of ['Frame', 'Swingarm', 'RearAxle', 'RearWheel', 'Rocker', 'Link', 'ShockBody', 'ShockShaft', 'ShockSpring', 'Crank', 'PedalR', 'PedalL', 'Steer', 'ForkUpper', 'ForkLower', 'FrontWheel', 'JockeyG', 'JockeyT', 'NumberPlate']) if (!rig.nodes[k]) out.push('FAIL node missing: ' + k);
  let rise = 0, axis = 0, link = 0, gapc = 0, gapmin = 9, cage = [9, -9], shock = []; const G = rig.G, a = new THREE.Vector3(), m = rig.nodes.Chain.instanceMatrix.array, N = G.chain.links, S0 = new THREE.Vector3(...G.S, 0).sub(new THREE.Vector3(...G.T, 0)), SR = new THREE.Vector3(...G.S, 0).sub(new THREE.Vector3(...G.R, 0));
  for (let i = 0; i <= 40; i++) {
    const t = 0.005 * i; upd({ rear: t, front: t, crank: i * 0.37 }); rise = Math.max(rise, Math.abs(pos(rig.anchors.rearAxle, v).y - 0.01 - t), pos(rig.nodes.RearWheel, w).distanceTo(v));
    axis = Math.max(axis, Math.abs(pos(rig.anchors.frontAxle, v).distanceTo(w.set(0.815, 0.01, 0)) - t)); rig.nodes.Link.localToWorld(v.copy(S0)); rig.nodes.Rocker.localToWorld(w.copy(SR)); link = Math.max(link, v.distanceTo(w));
    for (let j = 0; j < N; j++) { const o = j * 16, e = ((j + 1) % N) * 16, d = Math.hypot(m[e + 12] - m[o + 12], m[e + 13] - m[o + 13]) / G.chain.pitch; gapc = Math.max(gapc, d); gapmin = Math.min(gapmin, d); a.set(m[o], m[o + 1], 0); }
    const c = rig.nodes.DerCage.rotation.z; cage = [Math.min(cage[0], c), Math.max(cage[1], c)]; if (i % 20 === 0) shock.push((rig.shock * 1000).toFixed(1));
  }
  ok('rear axle rise', rise, 1e-5); ok('fork slides on the steering axis', axis, 1e-5); ok('link pin on rocker', link, 1e-5); ok('chain pitch', Math.max(gapc - 1, 1 - gapmin - 0.012), 0.004, `${gapmin.toFixed(4)} … ${gapc.toFixed(4)} pitches between rollers, ${N} links`);
  out.push(`     cage swings ${cage.map((c) => (c * 57.296).toFixed(1)).join('° … ')}°, shock ${shock.join(' / ')} mm at 0 / 100 / 200 mm of travel`);
  let tris = 0, draws = 0; rig.root.traverse((o) => { if (o.isMesh) { draws++; tris += (o.geometry.index.count / 3) * (o.isInstancedMesh ? o.count : 1); } }); out.push(`     ${tris} triangles, ${draws} draw calls`);
  const t0 = performance.now(), K = 20000; for (let i = 0; i < K; i++) rig.set({ rear: 0.1 + 0.09 * Math.sin(i * 0.1), front: 0.1 + 0.09 * Math.cos(i * 0.1), steer: 0.2 * Math.sin(i), crank: i * 0.1, rearSpin: i }); out.push(`     set() takes ${(((performance.now() - t0) / K) * 1000).toFixed(1)} µs with everything moving`);
  upd({}); console.log(out.join('\n'));
}
