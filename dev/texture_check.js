// Viewer hook that shows shared T_<name> materials on game-like shapes, one little diorama per texture:
//   a strip of rolling ground, a wall, a 1.3 m ball, a block, a ramp and a tree trunk, all UV-mapped in metres.
// Usage (one `cams` entry per picture = textures × views; the names in `cams` are ignored):
//   node tools/shot.mjs "dev/viewer.html?hook=dev/texture_check.js&tex=soil,grass&view=game,close&cams=a,a,a,a&cols=2&env=day" out.png --wait window.__ready
// view: game (riding camera, 9 m), close (1.6 m), far (22 m), graze (low, along the ground), wall (straight at the wall, 5 m), ball (3 m), trunk (5 m), top
// tint=rrggbb   uv=1 also draws the untextured colour chart; tools/textures/check.py builds these URLs for the whole set.
import { MaterialLib, LIB } from '../src/render/materials.js';

const VIEWS = {   // camera position and target relative to the diorama, metres
  game: [[-2.2, 2.9, 9.0], [0, .6, 0], 38], close: [[-.9, .95, 2.6], [.1, .25, .6], 40], far: [[-6, 6, 21], [0, .8, -2], 34],
  graze: [[-5.2, .75, 2.6], [1.2, .3, -.2], 40], wall: [[-.4, 1.5, 3.4], [-.4, 1.35, -2.2], 40], ball: [[1.0, 1.35, 3.4], [2.1, .75, .1], 38], trunk: [[-5.4, 1.9, 5.2], [-3.6, 1.5, 0], 38], top: [[0, 7.5, 1.2], [0, 0, 1.1], 40],
};

function grid(THREE, nx, nz, f, uvf) {
  const g = new THREE.PlaneGeometry(1, 1, nx, nz), p = g.attributes.position, uv = g.attributes.uv;
  for (let i = 0; i < p.count; i++) {
    const a = uv.getX(i), b = uv.getY(i), v = f(a, b); p.setXYZ(i, ...v); uv.setXY(i, ...uvf(a, b, v));
  }
  g.computeVertexNormals(); return g;
}

export default async function check({ THREE, scene, root, views, q }) {
  const names = (q.get('tex') || Object.keys(LIB).join(',')).split(','), kinds = (q.get('view') || 'game').split(',');
  const lib = new MaterialLib({ base: '../assets/textures/', anisotropy: 8 }), tint = q.get('tint') || undefined, STEP = 60;
  const sun = scene.children.find((o) => o.isDirectionalLight); let dir = sun.position.clone().sub(sun.target.position);
  const envDir = { day: [-.45, .8, .62], sunset: [.8, .32, .5], night: [-.4, .8, .5], studio: [-.5, .9, .7] }[q.get('env') || 'day'];
  dir = new THREE.Vector3(...envDir).normalize(); scene.children.filter((o) => o.isMesh && o.geometry.type === 'CircleGeometry').forEach((o) => scene.remove(o)); scene.remove(sun);
  names.forEach((name, k) => {
    const m = lib.get(name, tint), G = new THREE.Group(); G.position.x = k * STEP; root.add(G);
    const h = (x, z) => .22 * Math.sin(x * .8 + 1) + .10 * Math.sin(x * 2.1 + z) + .22 * Math.sin(z * .7 + .4) + Math.max(0, -z - 3) * .55;
    const add = (geo, x = 0, y = 0, z = 0, ry = 0) => { const o = new THREE.Mesh(geo, m); o.position.set(x, y, z); o.rotation.y = ry; o.castShadow = o.receiveShadow = true; o.frustumCulled = false; G.add(o); return o; };
    add(grid(THREE, 220, 140, (a, b) => { const x = (a - .5) * 26, z = 8 - b * 18; return [x, h(x, z), z]; }, (a, b, v) => [v[0], -v[2]]));
    // wall with thickness, block, ramp, ball: UVs in metres, V up
    const box = (w, H, d) => { const g = new THREE.BoxGeometry(w, H, d), n = g.attributes.normal, p = g.attributes.position, u = g.attributes.uv;
      for (let i = 0; i < p.count; i++) { const X = p.getX(i), Y = p.getY(i), Z = p.getZ(i), ny = Math.abs(n.getY(i)), nx = Math.abs(n.getX(i)); u.setXY(i, nx > .5 ? Z : X, ny > .5 ? -Z : Y); } return g; };
    add(box(4.2, 2.6, .4), -.4, h(-.4, -2.4) + 1.1, -2.4); add(box(.9, .9, .9), -1.7, h(-1.7, .2) + .36, .2, .5);
    const r = add(box(1.9, .12, 1.1), .35, h(.35, .3) + .32, .5); r.rotation.z = .3;
    const ball = new THREE.SphereGeometry(.65, 64, 40), bu = ball.attributes.uv; for (let i = 0; i < bu.count; i++) bu.setXY(i, bu.getX(i) * 4, bu.getY(i) * 2); add(ball, 2.1, h(2.1, 0) + .6, 0);
    // tree trunk: 1.4 m around = one tile of bark, V up
    const tr = new THREE.CylinderGeometry(.19, .25, 4.2, 40, 12), tu = tr.attributes.uv; for (let i = 0; i < tu.count; i++) tu.setXY(i, tu.getX(i), tu.getY(i) * 4.2 / 1.4); add(tr, -3.6, h(-3.6, 0) + 1.9, 0);
    if (k % 4 === 0 || true) { const l = sun.clone(); l.target = new THREE.Object3D(); l.target.position.set(k * STEP, 0, 0); l.position.set(k * STEP, 0, 0).addScaledVector(dir, 30); l.castShadow = true;
      Object.assign(l.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, near: 1, far: 60 }); l.shadow.mapSize.set(2048, 2048); l.shadow.normalBias = .02; l.shadow.bias = -.0004; l.shadow.camera.updateProjectionMatrix(); l.userData.k = k; scene.add(l, l.target); }
  });
  await lib.ready();
  const missing = names.filter((n) => !lib.get(n, tint).map); if (missing.length) console.log('missing textures:', missing.join(' '));
  const suns = scene.children.filter((o) => o.isDirectionalLight), hs = [];
  views.forEach((cam, i) => {
    const k = Math.floor(i / kinds.length) % names.length, [p, t, fov] = VIEWS[kinds[i % kinds.length]]; hs.push(k);
    cam.position.set(p[0] + k * STEP, p[1], p[2]); cam.near = .05; cam.far = 400; cam.lookAt(t[0] + k * STEP, t[1], t[2]); cam.userData.t = new THREE.Vector3(t[0] + k * STEP, t[1], t[2]);
    cam.updateProjectionMatrix = function () { this.fov = fov * (this.aspect < 1 ? 1 / this.aspect : 1); THREE.PerspectiveCamera.prototype.updateProjectionMatrix.call(this); };
    // only the sun of the visible diorama is on (all share one shader)
    cam.onBeforeRender = null; cam.userData.k = k;
  });
  const { renderer } = window, render = renderer.render.bind(renderer), sky = scene.children.find((o) => o.isMesh && o.geometry.type === 'SphereGeometry');
  renderer.render = (s, cam) => { if (cam.userData.k !== undefined) { suns.forEach((l) => { l.visible = l.userData.k === cam.userData.k; }); root.children.forEach((g, i) => { g.visible = i === cam.userData.k; }); if (sky) { sky.position.copy(cam.position); sky.scale.setScalar(4); } } render(s, cam); };
  scene.updateMatrixWorld(true);
}
