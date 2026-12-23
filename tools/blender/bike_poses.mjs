// Where the parts of the rear end stand over the travel, worked out by the code of the game itself:   node tools/blender/bike_poses.mjs v,dh,t,c out.json   (files: $DIR, else assets/models/)
// → { id: { G: the points of the frame, rows: [{ y: travel of the wheel in metres, len: of the shock, axle: [x, y], pose: { node: { p: [x, y], on: moved, z: turned, s: pressed } } }] } }
import fs from 'node:fs'; import { register } from 'node:module'; import { pathToFileURL } from 'node:url';
register('data:text/javascript,' + encodeURIComponent(`export async function resolve(s, c, n) { if (s === 'three') return { url: ${JSON.stringify(pathToFileURL(process.cwd() + '/vendor/three/three.module.min.js').href)}, shortCircuit: true }; if (s.startsWith('three/addons/')) return { url: ${JSON.stringify(pathToFileURL(process.cwd() + '/vendor/three/addons/').href)} + s.slice(13), shortCircuit: true }; return n(s, c); }`));
const { BikeRig } = await import(pathToFileURL(process.cwd() + '/src/render/bikeRig.js').href), D = process.env.DIR || 'assets/models/', out = {}, none = { count: 0, getX: () => 0, getY: () => 0, getZ: () => 0 };
const stub = () => ({ position: { x: 0, y: 0, z: 0, set(x, y, z) { Object.assign(this, { x, y, z, on: 1 }); return this; }, copy(q) { return Object.assign(this, { x: q.x, y: q.y, z: q.z }); } }, rotation: { x: 0, y: 0, z: 0 }, scale: { x: 1, y: 1, z: 1 }, geometry: { attributes: { position: none }, index: none }, traverse() {}, isMesh: false });
for (const id of process.argv[2].split(',')) {
  const b = fs.readFileSync(`${D}bike_${id}.glb`), G = JSON.parse(b.subarray(20, 20 + b.readUInt32LE(12))).nodes.find((q) => q.extras?.rig).extras.rig, r = Object.create(BikeRig.prototype), N = {}, rows = []; Object.assign(r, { G, nodes: new Proxy(N, { get: (t, k) => (t[k] ||= stub()) }), coil: { value: { set() {} } }, anchors: { rearAxle: stub() } }); r._initLinkage();
  for (let i = 0; i <= 20; i++) { const pose = {}; r._rear(i * 0.01); for (const k of ['Swingarm', 'Link', 'Rocker', 'ShockBody', 'ShockShaft', 'ShockSpring']) { const o = N[k]; if (o) pose[k] = { p: [o.position.x, o.position.y], on: o.position.on, z: o.rotation.z, s: o.scale.y }; } const a = r.anchors.rearAxle.position; rows.push({ y: i * 0.01, len: r.shock, axle: [a.x, a.y], pose }); }
  out[id] = { G, rows };
}
fs.writeFileSync(process.argv[3], JSON.stringify(out));
