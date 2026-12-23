// Pictures of the articles for the cards of the shop: every helmet, every pair of goggles, every guard and every bike on its own, lit by the workshop
// and without any background, all in one file. Written: assets/ui/items.webp and src/ui/shots.js (where which article is).
//   node tools/shots.mjs [out=tmp/made/items.png: the same on grey, to look at]
import { createRequire } from 'node:module'; import { startServer } from './serve.mjs'; import fs from 'node:fs';
const { chromium } = createRequire('/opt/node-tools/node_modules/')('playwright'), out = process.argv[2] || 'tmp/made/items.png', COLS = 5, CELL = [384, 240];
// az: seen from where (0 = from the front, 90 = from the right), el: how high; bone: what turns with the article; fill: share of the cell that it takes; colour: in the colours of the team
const HEAD = { az: 52, el: 7, on: /^helmet|PAINT_Helmet|M_Black|M_Bolt|strap/i }, L = [
  ...['yaris', 'enduro', 'hafif', 'retro', 'pist', 'karbon'].map((id) => ({ slot: 'helmet', id, c: { karbon: 'fabrika', retro: 'fabrika', enduro: 'gece', hafif: 'kor' }[id] || 'kutup', ...HEAD, part: 'helmet' })),
  ...['yaris', 'hafif', 'retro', 'kalkan'].map((id) => ({ slot: 'goggles', id, c: { hafif: 'fabrika', retro: 'gece' }[id] || 'kutup', az: 32, el: 4, part: 'goggles' })),
  ...['hafif', 'yaris', 'zirh', 'retro'].map((id) => ({ slot: 'chest', id, c: { hafif: 'kutup', retro: 'fabrika' }[id] || 'kor', az: 30, el: 6, bone: 'chest', part: 'body' })),
  { slot: 'neck', id: 'karbon', c: 'kor', az: 38, el: 24, bone: 'chest', part: 'body' },
  ...['hafif', 'sert', 'uzun'].map((id) => ({ slot: 'knee', id, c: 'kor', az: 34, el: 8, part: 'body' })), ...['hafif', 'sert'].map((id) => ({ slot: 'elbow', id, c: 'kor', az: 40, el: 10, part: 'body' })),
  { slot: 'pack', id: 'kucuk', c: 'kor', az: 146, el: 16, bone: 'hips', part: 'body' },
  ...['dh', 'v', 't', 'c'].map((id) => ({ slot: 'bike', id, c: 'fabrika', az: 90, el: 3, part: 'bike', fill: 0.97 })),
];
setTimeout(() => { console.log('TIMEOUT'); process.exit(1); }, 900000);
const { port } = await startServer(0), b = await chromium.launch(), p = await (await b.newContext({ viewport: { width: 412, height: 915 }, deviceScaleFactor: 1 })).newPage(); p.on('pageerror', (e) => console.log('ERR', e.message, e.stack?.split('\n')[1])); p.on('console', (m) => { if (m.type() === 'error' && !/404/.test(m.text())) console.log(m.text().slice(0, 300)); });
await p.addInitScript((s) => { if (!localStorage.getItem('dik-inis-v1')) localStorage.setItem('dik-inis-v1', JSON.stringify(s)); }, { level: 'balat', set: { quality: 'high' } });
await p.goto(`http://127.0.0.1:${port}/index.html?level=balat`); await p.waitForFunction('window.__game?.state==="menu"', null, { timeout: 300000 }); await p.evaluate(() => { __game.stage.auto = false; }); await p.waitForTimeout(1500);
await p.evaluate(() => { [...document.querySelectorAll('#ui [data-a="garage"]')].pop().click(); }); await p.waitForFunction('__game.state==="garage" && __game.room?.on && !__game._fd && !__game.busy', null, { timeout: 200000 }); await p.waitForTimeout(3000);

await p.evaluate(([cols, cell, n]) => {
  const g = __game; g.frame = () => {}; const c = document.createElement('canvas'); c.width = cols * cell[0]; c.height = Math.ceil(n / cols) * cell[1]; window.ALL = c; window.CX = c.getContext('2d'); CX.imageSmoothingQuality = 'high';
}, [COLS, CELL, L.length]);
for (let i = 0; i < L.length; i++) {
  const said = await p.evaluate(async ([a, i, cols, cell]) => {
    const T = await import('three'), g = __game, S = g.save, k = S.d.look, { show } = await import('./src/render/lists.js'); if (a.part === 'bike') { S.tryBike = null; k.bike = { ...k.bike, model: a.id, paint: a.c }; await g.changeRider(); } else { k.riders[k.rider] = { helmet: ['yaris', 'kutup'], goggles: null, chest: null, neck: null, knee: null, elbow: null, pack: null, [a.slot]: [a.id, a.c] }; await g.dress(); }
    const R = g.room, r = g.stage.renderer, hero = g.hero; R.hero = hero; for (let q = 0; q < 40; q++) R.update(1 / 30, { a: -90, F: { p: [0, 0.55], high: 1.6, wide: 2.2 }, zoom: 1, lift: 0 }, [0, 0, 1, 1]); hero.rig.root.visible = true; show(hero.group, 'full'); R.scene.updateMatrixWorld(true);
    // only the article itself
    const keep = new Set(), was = [], head = hero.rig.root.getObjectByName('Headgear'), names = []; hero.group.traverse((o) => { if (!o.isMesh) return; let q = false; const m = (o.material.name || '') + ' ' + o.name; if (a.part === 'bike') q = !inside(o, hero.rig.root); else if (a.part === 'body') q = inside(o, hero.rig.root.getObjectByName('Bodygear')); else if (inside(o, head)) { const eye = /Goggles|Lens|strap|glasses/i.test(m); q = a.part === 'goggles' ? eye : !eye; } if (q && o.visible) { keep.add(o); names.push(m.trim()); } });
    function inside(o, up) { for (; o; o = o.parent) if (o === up) return true; return false; }
    R.scene.traverse((o) => { if (o.isMesh || o.isPoints || o.isSprite) { was.push([o, o.visible]); o.visible = keep.has(o); } });
    // how the article stands: with the bone that carries it, back to the upright rest pose
    const Q = new T.Quaternion(), q0 = new T.Quaternion(), rig = hero.rig; if (head && a.part !== 'body' && a.part !== 'bike') head.getWorldQuaternion(Q); else if (a.bone) { const bone = rig.bones[a.bone] || rig.bones.spine2 || rig.bones.spine; bone.getWorldQuaternion(Q); Q.multiply(q0.copy(rig.rest[bone.name].q).invert()); } else hero.group.getWorldQuaternion(Q);
    const A = a.az * Math.PI / 180, E = a.el * Math.PI / 180, D = new T.Vector3(Math.cos(A) * Math.cos(E), Math.sin(E), Math.sin(A) * Math.cos(E)).applyQuaternion(Q), up = new T.Vector3(0, 1, 0).applyQuaternion(Q), X = new T.Vector3().crossVectors(up, D).normalize(), Y = new T.Vector3().crossVectors(D, X), v = new T.Vector3(), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (const o of keep) { const I = o.geometry.index, G = o.geometry.drawRange, P = o.geometry.attributes.position, n = I ? Math.min(I.count, G.start + (G.count === Infinity ? I.count : G.count)) : P.count; for (let j = I ? G.start : 0; j < n; j += 1) { o.getVertexPosition(I ? I.getX(j) : j, v); v.applyMatrix4(o.matrixWorld); [v.dot(X), v.dot(Y), v.dot(D)].forEach((s, w) => { lo[w] = Math.min(lo[w], s); hi[w] = Math.max(hi[w], s); }); } }
    const fov = 13, asp = cell[0] / cell[1], th = Math.tan(fov * Math.PI / 360), half = Math.max((hi[1] - lo[1]) / 2, (hi[0] - lo[0]) / 2 / asp) / (a.fill || 0.93), far = half / th + (hi[2] - lo[2]) / 2, cam = new T.PerspectiveCamera(fov, asp, 0.05, 60), mid = new T.Vector3().addScaledVector(X, (lo[0] + hi[0]) / 2).addScaledVector(Y, (lo[1] + hi[1]) / 2).addScaledVector(D, (lo[2] + hi[2]) / 2);
    cam.position.copy(mid).addScaledVector(D, far); cam.up.copy(Y); cam.lookAt(mid); cam.updateMatrixWorld();
    const W = cell[0] * 3, H = cell[1] * 3, rt = new T.WebGLRenderTarget(W, H, { samples: 4, internalFormat: 'RGBA8' }); rt.isXRRenderTarget = !g.stage.rt; rt.texture.colorSpace = g.stage.rt ? T.NoColorSpace : T.SRGBColorSpace; const old = r.getRenderTarget(), ca = r.getClearAlpha(), bg = R.scene.background; R.scene.background = null; r.autoClear = true; r.setClearColor(0, 0); r.shadowMap.autoUpdate = true; r.setRenderTarget(rt); await r.compileAsync(R.scene, cam); r.setRenderTarget(rt); r.render(R.scene, cam); r.render(R.scene, cam);
    const px = new Uint8Array(W * H * 4), im = new ImageData(W, H); r.readRenderTargetPixels(rt, 0, 0, W, H, px); r.setRenderTarget(old); r.setClearColor(0, ca); R.scene.background = bg; let solid = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const s = ((H - 1 - y) * W + x) * 4, d = (y * W + x) * 4, al = px[s + 3]; if (al > 250) solid++; for (let w = 0; w < 3; w++) im.data[d + w] = al ? Math.min(255, px[s + w] * 255 / al) : 0; im.data[d + 3] = al; }
    for (const [o, f] of was) o.visible = f; rt.dispose(); const t = document.createElement('canvas'); t.width = W; t.height = H; t.getContext('2d').putImageData(im, 0, 0); CX.drawImage(t, (i % cols) * cell[0], Math.floor(i / cols) * cell[1], cell[0], cell[1]);
    return `${a.slot}/${a.id}: ${names.join(', ')}; ${(hi[0] - lo[0]).toFixed(2)} x ${(hi[1] - lo[1]).toFixed(2)} m, ${Math.round(solid * 100 / W / H)} % covered`;
  }, [L[i], i, COLS, CELL]); console.log(said);
}
const [webp, png] = await p.evaluate(() => { const c = document.createElement('canvas'); c.width = ALL.width; c.height = ALL.height; const x = c.getContext('2d'); x.fillStyle = '#8d9499'; x.fillRect(0, 0, c.width, c.height); x.drawImage(ALL, 0, 0); return [ALL.toDataURL('image/webp', 0.9), c.toDataURL('image/png')]; });
fs.mkdirSync(out.replace(/[^/]*$/, '') || '.', { recursive: true }); fs.writeFileSync('assets/ui/items.webp', Buffer.from(webp.split(',')[1], 'base64')); fs.writeFileSync(out, Buffer.from(png.split(',')[1], 'base64'));
fs.writeFileSync('src/ui/shots.js', `// Where the picture of an article is in assets/ui/items.webp (written by tools/shots.mjs): 'slot/item' → [column, row]; SIZE: cells of the picture\nexport const SIZE = [${COLS}, ${Math.ceil(L.length / COLS)}];\nexport const SHOTS = {\n${[...new Set(L.map((a) => a.slot))].map((s) => '  ' + L.map((a, i) => [a, i]).filter(([a]) => a.slot === s).map(([a, i]) => `'${s}/${a.id}': [${i % COLS}, ${Math.floor(i / COLS)}]`).join(', ') + ',').join('\n')}\n};\n`);
console.log(`assets/ui/items.webp ${Math.round(fs.statSync('assets/ui/items.webp').size / 1024)} KB, ${L.length} articles`); await b.close(); process.exit(0);
