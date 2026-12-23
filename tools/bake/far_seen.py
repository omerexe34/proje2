"""Which triangles of the far port (kit_port.glb: yards, quay, cranes, ships) can be seen from the trail at all? One bit for each triangle of each copy goes into the kit (extras.seen of `apron`), src/render/biomes/liman.js
leaves the others out: 32 000 → 14 000 triangles without a change of the picture. Run it again after every change of kit_port.glb, of a trail by the sea or of port() in liman.js (else the page draws everything as before).
  python tools/bake/far_seen.py [assets/models/kit_port.glb] [out=other.glb] [px=1.5] [trails=liman,tersane]
Eyes: all along the trail, 1.6 to 14 m above it, looking in every direction (behind the finish and when somebody is caught the camera turns), and the same eyes below the water for what it mirrors. px: points of a picture
824 wide that a triangle must have at the best moment. The hill hides things, sheds and cranes beside the road are not counted."""
import base64, json, os, subprocess, sys
import numpy as np, embreex.mesh_construction as mc, embreex.rtcore_scene as rs
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, HERE)
from lighter import PX, metres, raw, read, write

JS = """import { src } from './tools/try/dry.mjs'; const { loadKitData } = await src('game/kitdata.js'), { port, portKey } = await src('render/biomes/liman.js'); await loadKitData(); const N = JSON.parse(process.argv[1]), out = {};
for (const id of process.argv[2].split(',')) { const T = (await src(`game/levels/${id}.js`)).default(), water = T.marks.find((q) => q.type === 'sea').y, { L } = port(water, T), xs = [], ys = []; for (let x = T.x0 - 6; x <= T.finishX + 40; x += 4) { xs.push(x); ys.push(T.street(x)); }
  out[id] = { L, water, xs, ys, finish: T.finishX, key: portKey(L.reduce((n, e) => n + (N[e.name] || 0), 0), water, T) }; } console.log('@@' + JSON.stringify(out)); process.exit(0);"""


def seen(o, G, px):
    P, T, own, wet, n = [], [], [], [], 0
    for k, e in enumerate(o['L']):
        if e['name'] not in G: continue
        V, I = G[e['name']]; c, s = np.cos(e.get('rot') or 0), np.sin(e.get('rot') or 0); P.append(np.stack([e['x'] + c * V[:, 0] + s * V[:, 2], e['y'] + V[:, 1], e['z'] - s * V[:, 0] + c * V[:, 2]], 1)); T.append(I + n); own += [k] * len(I); wet += [bool(e.get('wet'))] * len(I); n += len(V)
    Q = np.concatenate(P)[np.concatenate(T)]; wet = np.array(wet); xs, ys = np.array(o['xs']), np.array(o['ys']); hill = []
    for a, b, h, g in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]): hill += [[(a, h, -34), (b, g, -34), (b, g, 2)], [(a, h, -34), (b, g, 2), (a, h, 2)]]
    sc = rs.EmbreeScene(); mc.TriangleMesh(sc, np.concatenate([Q, np.array(hill)]).astype(np.float32)); N = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]); A = np.linalg.norm(N, axis=1) / 2; N /= 2 * A[:, None] + 1e-15
    r = np.random.default_rng(1); k = np.clip(np.ceil(A / 3), 2, 90).astype(int) + 4; t = np.repeat(np.arange(len(Q)), k); u = r.random((len(t), 2)); f = u.sum(1) > 1; u[f] = 1 - u[f]; first = np.r_[0, np.cumsum(k)[:-1]]
    for j, w in enumerate(((.94, .03), (.03, .94), (.03, .03), (1 / 3, 1 / 3))): u[first + j] = w
    S = Q[t, 0] * (1 - u.sum(1))[:, None] + Q[t, 1] * u[:, :1] + Q[t, 2] * u[:, 1:] + N[t] * .02; ok = np.zeros(len(Q), bool); live = np.arange(len(t))
    E = [(x, np.interp(x, xs, ys) + dy, z) for x in np.arange(o['finish'] + 24, xs[0], -7.0) for dy in (13, 1.6, 3.6, 7) for z in (-3.0, 1.9)]
    for i, e in enumerate(E):
        if i % 40 == 0: live = np.nonzero(~ok[t])[0]
        for under in (0, 1):
            v = np.array(e, float); q = live[wet[t[live]]] if under else live
            if under: v[1] = 2 * o['water'] - v[1]
            d = S[q] - v; l = np.linalg.norm(d, axis=1); face = -(N[t[q]] * d).sum(1) / l; g = (face > .002) & ~ok[t[q]]; g &= PX * np.sqrt(np.maximum(A[t[q]] * face, 0)) / l > px; q, d, l = q[g], d[g], l[g]
            if len(q): h = sc.run(S[q].astype(np.float32), (-d / l[:, None]).astype(np.float32), output=1); ok[t[q[(h['primID'] < 0) | (h['tfar'] > l)]]] = True
    return ok


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); path = next((a for a in sys.argv[1:] if '=' not in a), os.path.join(ROOT, 'assets/models/kit_port.glb')); J, D = read(path); G = {}
    for i in J['scenes'][0]['nodes']: n = J['nodes'][i]; p = J['meshes'][n['mesh']]['primitives'][0]; V = metres(J, D, n, p); G[n['name']] = (np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1), raw(J, D, p['indices']).reshape(-1, 3).astype(int))
    W = json.loads(subprocess.run(['node', '--input-type=module', '-e', JS, json.dumps({k: len(v[1]) for k, v in G.items()}), o.get('trails', 'liman,tersane')], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split('@@')[1]); S = {}
    for id, q in W.items(): ok = seen(q, G, float(o.get('px', 1.5))); S[q['key']] = base64.b64encode(np.packbits(ok, bitorder='little').tobytes()).decode(); print(id, q['key'], len(ok), '→', int(ok.sum()), 'triangles')
    next(J['nodes'][i] for i in J['scenes'][0]['nodes'] if J['nodes'][i]['name'] == 'apron').setdefault('extras', {})['seen'] = S; write(J, D, {}, o.get('out', path))


if __name__ == '__main__': main()
