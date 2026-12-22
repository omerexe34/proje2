import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { loadGLB } from '../src/core/assets.js';
import { MaterialLib } from '../src/render/materials.js';
import { paintModel } from '../src/render/paint.js';

const q = new URLSearchParams(location.search);
const models = (q.get('m') || '').split(',').filter(Boolean);
const cams = (q.get('cams') || 'side,front34,rear34,front').split(',');
const only = q.get('only') ? q.get('only').split(',') : null;     // show only these top-level nodes
const spread = Number(q.get('spread') || 0);                       // lay top-level nodes out in a row, this many metres apart
const envName = q.get('env') || 'day';
const paint = (q.get('paint') || 'e8402a,16181c,f4f4f0,ffc21a').split(',').map((c) => '#' + c);

const ENV = {
  day:    { top: '#3f7fc4', hor: '#cfe2ee', gnd: '#6d6452', sun: '#fff1dc', si: 3.4, dir: [-0.45, 0.8, 0.62], ei: 0.9 },
  sunset: { top: '#4a5a9a', hor: '#ffb98a', gnd: '#7a5a44', sun: '#ffb070', si: 3.6, dir: [0.8, 0.32, 0.5], ei: 0.8 },
  night:  { top: '#0a1030', hor: '#27305c', gnd: '#10121c', sun: '#9fb4ff', si: 0.9, dir: [-0.4, 0.8, 0.5], ei: 0.8 },
  studio: { top: '#ffffff', hor: '#d9dde2', gnd: '#8b8f94', sun: '#ffffff', si: 2.6, dir: [-0.5, 0.9, 0.7], ei: 0.8 },
}[envName];

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, alpha: !!q.get('clear') });   // clear=1: no sky, see-through background
renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1;
document.body.appendChild(renderer.domElement);

function skyMesh(r = 50) {
  return new THREE.Mesh(new THREE.SphereGeometry(r, 32, 24), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false, toneMapped: true,
    uniforms: { top: { value: new THREE.Color(ENV.top) }, hor: { value: new THREE.Color(ENV.hor) }, gnd: { value: new THREE.Color(ENV.gnd) },
      sd: { value: new THREE.Vector3(...ENV.dir).normalize() }, sc: { value: new THREE.Color(ENV.sun) } },
    vertexShader: 'varying vec3 d; void main(){ d = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }',
    fragmentShader: `uniform vec3 top,hor,gnd,sd,sc; varying vec3 d; void main(){ vec3 n=normalize(d); float h=n.y;
      vec3 c = h>0. ? mix(hor,top,pow(h,.55)) : mix(hor*.7,gnd,smoothstep(0.,.25,-h)); float s=max(dot(n,sd),0.); c += sc*(pow(s,8.)*.25+pow(s,900.)*20.);
      gl_FragColor=vec4(c,1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
  }));
}
const scene = new THREE.Scene(); if (!q.get('clear')) scene.add(skyMesh());
const envScene = new THREE.Scene(); envScene.add(skyMesh(10));
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(envScene, 0.02).texture; scene.environmentIntensity = ENV.ei;

const root = new THREE.Group(); scene.add(root);
const lib = new MaterialLib({ base: '../assets/textures/' });
let tris = 0, draws = 0;
for (const m of models) {
  const g = await loadGLB('../' + m);
  const s = g.scene;
  if (only) for (const c of [...s.children]) if (!only.includes(c.name)) s.remove(c);
  if (spread) s.children.forEach((c, i) => c.position.set(i * spread, 0, 0));
  lib.apply(s); paintModel(s, { '*': paint });
  root.add(s); window.gltf = g;
}
await lib.ready();
root.updateMatrixWorld(true);
root.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.frustumCulled = false; draws++; tris += (o.geometry.index ? o.geometry.index.count : o.geometry.attributes.position.count) / 3; } });
const box = new THREE.Box3().setFromObject(root), size = box.getSize(new THREE.Vector3()), ctr = box.getCenter(new THREE.Vector3());
const R = size.length() / 2;

const sun = new THREE.DirectionalLight(ENV.sun, ENV.si); sun.position.copy(ctr).addScaledVector(new THREE.Vector3(...ENV.dir).normalize(), R * 4);
sun.target.position.copy(ctr); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.normalBias = R * 0.004; sun.shadow.bias = -0.0002;
Object.assign(sun.shadow.camera, { left: -R * 1.3, right: R * 1.3, top: R * 1.3, bottom: -R * 1.3, near: 0.01, far: R * 9 });
scene.add(sun, sun.target);
if (q.get('ground') !== '0') {
  const g = new THREE.Mesh(new THREE.CircleGeometry(R * 6, 48).rotateX(-Math.PI / 2), new THREE.MeshStandardMaterial({ color: ENV.gnd, roughness: 1 }));
  g.position.set(ctr.x, box.min.y - 0.001, ctr.z); g.receiveShadow = true; scene.add(g);
}
// Camera presets: name, or "az:el:dist[:tx:ty:tz]" (degrees; dist in multiples of the model radius; az 0 = game view from +Z, positive = towards +X)
const PRE = { side: [0, 6, 5], other: [180, 6, 5], front34: [48, 14, 5], rear34: [-48, 14, 5], front: [90, 6, 5], rear: [-90, 6, 5], top: [0, 85, 5], low34: [35, -4, 4.6], game: [-14, 12, 5.5] };
const views = cams.map((c) => {
  const p = PRE[c] || c.split(':').map(Number);
  const cam = new THREE.PerspectiveCamera(30, 1, R * 0.01, R * 60), az = p[0] * Math.PI / 180, el = p[1] * Math.PI / 180, d = p[2] * R * 0.75;
  const t = p.length > 3 ? new THREE.Vector3(p[3], p[4], p[5]) : ctr.clone();
  cam.position.set(t.x + d * Math.sin(az) * Math.cos(el), t.y + d * Math.sin(el), t.z + d * Math.cos(az) * Math.cos(el)); cam.lookAt(t); cam.userData.t = t;
  return cam;
});
const cols = Number(q.get('cols')) || Math.ceil(Math.sqrt(views.length)), rows = Math.ceil(views.length / cols);
function draw() {
  const W = innerWidth, H = innerHeight, w = W / cols, h = H / rows;
  renderer.setScissorTest(true);
  views.forEach((cam, i) => {
    const x = (i % cols) * w, y = H - (Math.floor(i / cols) + 1) * h;
    cam.aspect = w / h; cam.fov = w / h < 1 ? 30 / (w / h) : 30; cam.updateProjectionMatrix();
    renderer.setViewport(x, y, w, h); renderer.setScissor(x, y, w, h); renderer.render(scene, cam);
  });
}
Object.assign(window, { THREE, scene, root, views, draw, box, renderer });
if (q.get('hook')) await (await import('../' + q.get('hook'))).default({ THREE, scene, root, views, q });   // custom posing code
draw();
document.getElementById('info').textContent = `${models.join(' ')}  ${Math.round(tris)} tris  ${draws} meshes  size ${size.toArray().map((v) => v.toFixed(2)).join(' × ')} m`;
if (views.length === 1) { const oc = new OrbitControls(views[0], renderer.domElement); oc.target.copy(views[0].userData.t); oc.addEventListener('change', draw); }
addEventListener('resize', () => { renderer.setSize(innerWidth, innerHeight); draw(); });
window.__ready = true;
