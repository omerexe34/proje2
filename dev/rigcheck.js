// Viewer hook: checks a rider GLB against docs/CONTRACT.md section 5 and prints a report to the console.
export default async function ({ THREE, root }) {
  const out = [], bad = (m) => out.push('FAIL  ' + m), ok = (m) => out.push('ok    ' + m), warn = (m) => out.push('warn  ' + m);
  const bones = {}, anchors = {}, meshes = [];
  root.updateMatrixWorld(true);
  root.traverse((o) => { if (o.isBone) bones[o.name] = o; else if (o.isMesh) meshes.push(o); else anchors[o.name] = o; });
  const PAR = { spine1: 'hips', spine2: 'spine1', chest: 'spine2', neck: 'chest', head: 'neck' };
  for (const s of ['R', 'L']) Object.assign(PAR, { ['clav' + s]: 'chest', ['upperArm' + s]: 'clav' + s, ['foreArm' + s]: 'upperArm' + s, ['hand' + s]: 'foreArm' + s, ['thigh' + s]: 'hips', ['shin' + s]: 'thigh' + s, ['foot' + s]: 'shin' + s, ['toe' + s]: 'foot' + s });
  if (!bones.hips) bad('bone hips missing');
  for (const [b, p] of Object.entries(PAR)) { if (!bones[b]) bad('bone missing: ' + b); else if (bones[b].parent.name !== p) bad(`bone ${b} is parented to ${bones[b].parent.name}, expected ${p}`); }
  const W = (o) => o.getWorldPosition(new THREE.Vector3()), A = (o, x, y, z) => new THREE.Vector3(x, y, z).transformDirection(o.matrixWorld), f = (v) => v.toArray().map((x) => x.toFixed(3)).join(', ');
  for (const s of ['R', 'L']) {
    const sg = s === 'R' ? 1 : -1;
    for (const b of ['upperArm', 'thigh', 'foot', 'hand']) if (bones[b + s] && Math.sign(W(bones[b + s]).z) !== sg) bad(`${b + s} is on the wrong side (z = ${W(bones[b + s]).z.toFixed(3)}; R must be +Z)`);
    const g = anchors['grip' + s], so = anchors['sole' + s];
    if (!g) bad('empty missing: grip' + s); else {
      if (g.parent !== bones['hand' + s]) bad(`grip${s} must be a child of hand${s}`);
      const fa = W(g).sub(W(bones['foreArm' + s])).normalize(), dx = A(g, 1, 0, 0).dot(fa), dz = A(g, 0, 0, 1).z, dy = A(g, 0, 1, 0).y;
      (dx > 0.85 ? ok : bad)(`grip${s}: X·forearm = ${dx.toFixed(2)} (want > 0.85)`); (dz > 0.35 ? ok : bad)(`grip${s}: Z·right = ${dz.toFixed(2)} (want > 0.35), Y·up = ${dy.toFixed(2)}`);
      ok(`grip${s}: ${(W(g).distanceTo(W(bones['hand' + s])) * 100).toFixed(1)} cm from the wrist`);
    }
    if (!so) bad('empty missing: sole' + s); else {
      if (so.parent !== bones['foot' + s]) bad(`sole${s} must be a child of foot${s}`);
      const dy = A(so, 0, 1, 0).y, dx = A(so, 1, 0, 0).x; (dy > 0.98 && dx > 0.9 ? ok : bad)(`sole${s}: Y·up = ${dy.toFixed(2)}, X·forward = ${dx.toFixed(2)}, height ${W(so).y.toFixed(3)} (want 0)`);
    }
  }
  for (const n of ['seat', 'headCenter']) if (!anchors[n]) bad('empty missing: ' + n);
  const L = (a, b) => (bones[a] && bones[b] ? W(bones[a]).distanceTo(W(bones[b])).toFixed(3) : '?');
  ok(`lengths: thigh ${L('thighR', 'shinR')}, shin ${L('shinR', 'footR')}, upper arm ${L('upperArmR', 'foreArmR')}, forearm ${L('foreArmR', 'handR')}, hips-neck ${L('hips', 'neck')}, shoulders ${L('upperArmR', 'upperArmL')}, ankle height ${bones.footR ? W(bones.footR).y.toFixed(3) : '?'}`);
  for (const s of ['R', 'L']) if (bones['shin' + s]) { const h = W(bones['thigh' + s]), k = W(bones['shin' + s]), a = W(bones['foot' + s]); const ang = 180 - THREE.MathUtils.radToDeg(h.clone().sub(k).angleTo(a.clone().sub(k))); (ang > 12 && k.x > (h.x + a.x) / 2 ? ok : bad)(`knee${s} bend ${ang.toFixed(0)}° pointing ${k.x > (h.x + a.x) / 2 ? 'forward' : 'BACKWARD'}`); }
  let tris = 0; const mats = new Set();
  for (const m of meshes) {
    const n = (m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count) / 3; tris += n; mats.add(m.material.name);
    if (!m.isSkinnedMesh && !m.parent.isBone) warn(`mesh ${m.name} is neither skinned nor a child of a bone`);
    if (m.isSkinnedMesh) {
      const w = m.geometry.attributes.skinWeight, used = new Set(); let worst = 0;
      for (let i = 0; i < w.count; i++) { const s = w.getX(i) + w.getY(i) + w.getZ(i) + w.getW(i); worst = Math.max(worst, Math.abs(s - 1)); for (let k = 0; k < 4; k++) if (w.getComponent(i, k) > 0.01) used.add(m.geometry.attributes.skinIndex.getComponent(i, k)); }
      if (worst > 0.02) bad(`${m.name}: skin weights do not sum to 1 (off by ${worst.toFixed(3)})`);
    }
    if (m.morphTargetDictionary) ok(`${m.name}: morph targets ${Object.keys(m.morphTargetDictionary)}`);
    for (const k of ['map', 'normalMap', 'aoMap', 'roughnessMap']) { const t = m.material[k]?.image; if (t) out.push(`      ${m.material.name}.${k}: ${t.width}×${t.height}`); }
  }
  if (!meshes.some((m) => m.morphTargetDictionary && 'openR' in m.morphTargetDictionary)) bad('morph target openR missing');
  if (!meshes.some((m) => m.morphTargetDictionary && 'openL' in m.morphTargetDictionary)) bad('morph target openL missing');
  ok(`${meshes.length} draw calls, ${Math.round(tris)} triangles, materials: ${[...mats].join(', ')}`);
  console.log(out.join('\n'));
}
