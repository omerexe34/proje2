"""Which triangles of a finished bike can nobody ever see: insides of hubs and eyes, what lies under a plate or a skin in every position?   python tools/blender/bike_unseen.py dh,c [parts]
Writes them to bike_unseen.json next to this file; the next full build (bikes.sh) leaves them out, after asking once more whether they are still covered (bike.py drop_unseen). parts: what is hidden on all four bikes.
The whole bike stands in many positions, with travel in front and behind, bars from straight on to all the way round, wheels, cranks and jockeys turned, by the code of the game (bike_poses.mjs, needs node). From every triangle
rays go out to all sides from several points; one that gets away in any position is enough to keep it. Chain, hoses and the slotted discs hide nothing here. Needs embreex."""
import json, math, os, subprocess, sys, tempfile, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); OUT = os.path.join(HERE, 'bike_unseen.json'); ALL = ('v', 'dh', 't', 'c'); T0 = time.time()
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
# travel behind, travel in front, bars, cranks, wheels (metres, degrees)
POSES = [(0, 0, 0, 0, 0), (0, 0, 35, 90, 20), (0, .04, -35, 180, 40), (0, .02, 180, 40, 11), (0, 0, 100, 300, 31), (0, 0, -100, 270, 7), (.05, .06, 12, 130, 50), (.10, .10, -12, 220, 26), (.10, .15, 60, 20, 3), (.15, .12, -60, 160, 45), (.20, .20, 0, 250, 15), (.20, .18, 8, 70, 33), (.03, .03, 145, 200, 38), (.07, .05, -145, 330, 22)]


def load(path):
    b = open(path, 'rb').read(); n = int.from_bytes(b[12:16], 'little'); j = json.loads(b[20:20 + n]); D = b[28 + n:]
    def arr(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; return np.frombuffer(D, CT[a['componentType']], a['count'] * (1 if a['type'] == 'SCALAR' else 3), v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, 1 if a['type'] == 'SCALAR' else 3)
    M = {}
    for n in j['nodes']:
        if 'mesh' in n and n['name'] not in ('Chain', 'Hoses'): M[n['name']] = [(j['materials'][p['material']]['name'], arr(p['attributes']['POSITION']).astype(float)[arr(p['indices']).ravel()].reshape(-1, 3, 3)) for p in j['meshes'][n['mesh']]['primitives']]
    return j, M


def turn(axis, a):
    k = np.asarray(axis, float); k = k / np.linalg.norm(k); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def place(j, G, pose, at):
    """Matrix and place of every node; pose: rows of bike_poses.mjs or {}, at: the other numbers of POSES, None = at rest."""
    N = j['nodes']; up = {c: i for i, n in enumerate(N) for c in n.get('children', [])}; su = None; out = {}
    def go(i):
        n = N[i]; k = n['name']; t = np.array(n.get('translation', [0, 0, 0]), float); q = n.get('rotation'); R = turn((0, 0, 1), 2 * math.atan2(q[2], q[3])) if q else np.eye(3); p = pose.get(k)
        if p and k == 'ShockSpring': R = turn((0, 0, 1), p['z']) if not q else R; R = R * [1, p['s'], 1]
        elif p: t = np.array([*p['p'], 0]) if p.get('on') else t; R = R @ turn((0, 0, 1), p['z'])
        if at is not None:
            _, front, bars, crank, wheel = at
            if k == 'Steer': R = R @ turn(SU, math.radians(bars))
            if k == 'ForkLower': t = t + SU * front
            if k == 'Crank': R = R @ turn((0, 0, 1), math.radians(-crank))
            if k in ('PedalR', 'PedalL'): R = R @ turn((0, 0, 1), math.radians(crank))
            if k in ('RearWheel', 'FrontWheel', 'Cassette', 'Idler', 'JockeyG', 'JockeyT'): R = R @ turn((0, 0, 1), math.radians(-wheel))
            if k == 'DerCage': R = R @ turn((0, 0, 1), math.radians(wheel / 3 - 8))
            if k == 'NumberPlate' and abs(bars) > 50: R = R @ turn((0, 0, 1), math.radians(60))
        if i in up: R0, t0 = go(up[i]); R, t = R0 @ R, R0 @ t + t0
        out[k] = R, t; return R, t
    for i in range(len(N)): go(i)
    return out


def dirs(n): i = np.arange(n) + .5; z = np.sqrt(1 - i / n * .985); a = i * 2.399963; r = np.sqrt(1 - z * z); return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def main():
    from embreex import rtcore_scene as rs; from embreex.mesh_construction import TriangleMesh
    ids = [q for q in sys.argv[1].split(',') if q]; both = 'parts' in sys.argv[2:]; run = list(ALL) if both else ids; f = os.path.join(tempfile.mkdtemp(), 'poses.json'); subprocess.run(['node', os.path.join(HERE, 'bike_poses.mjs'), ','.join(run), f], cwd=ROOT, check=True); PO = json.load(open(f)); _, shared = load(os.path.join(ROOT, 'assets/models/bike_parts.glb')); L = json.load(open(OUT)); seen_parts = None
    global SU
    for b in run:
        j, own = load(os.path.join(ROOT, f'assets/models/bike_{b}.glb')); G = PO[b]['G']; rows = PO[b]['rows']; names = [n['name'] for n in j['nodes']]; S0, S1 = (np.array(next(n for n in j['nodes'] if n['name'] == k).get('translation', [0, 0, 0]), float) for k in ('Steer', 'ForkLower')); SU = np.array([-.4384, .8988, 0]) if 'SU' not in G else np.array([*G['SU'], 0]); SU = SU / np.linalg.norm(SU)
        tri, node, mat, mine = [], [], [], []
        for src, M in ((1, own), (0, shared)):
            for k, ps in M.items():
                if k in names:
                    for m, t in ps: tri.append(t); node += [names.index(k)] * len(t); mat += [m == 'Rotor'] * len(t); mine += [src] * len(t)
        T = np.concatenate(tri); node, disc, mine = np.array(node), np.array(mat), np.array(mine, bool); seen = disc.copy() if both or b in ids else np.ones(len(T), bool)
        if b not in ids: seen[mine] = True
        if not both: seen[~mine] = True
        if both and seen_parts is not None: seen[~mine] |= seen_parts
        w = np.array([(1, 1, 1), (.8, .1, .1), (.1, .8, .1), (.1, .1, .8), (.48, .48, .04), (.04, .48, .48), (.48, .04, .48), (.94, .03, .03), (.03, .94, .03), (.03, .03, .94)]); w /= w.sum(1, keepdims=True)
        for at in POSES:
            W = place(j, G, rows[int(round(at[0] * 100))]['pose'], at); R = np.stack([W[k][0] if k in W else np.eye(3) for k in names]); t = np.stack([W[k][1] if k in W else np.zeros(3) for k in names]); X = np.einsum('nij,nkj->nki', R[node], T) + t[node][:, None]; N = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-30; wall = X[~disc]; sc = rs.EmbreeScene(); TriangleMesh(sc, wall.reshape(-1, 3).astype(np.float32), np.arange(len(wall) * 3).reshape(-1, 3).astype(np.int32))
            for pts, D in ((w[:1], dirs(24)), (w[1:4], dirs(40)), (w, dirs(110))):
                for p in pts:
                    i = np.flatnonzero(~seen)
                    if not len(i): break
                    n = N[i]; a = np.where(np.abs(n[:, :1]) < .7, [[1., 0, 0]], [[0, 1., 0]]); u = np.cross(n, a); u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-30; v = np.cross(n, u); o = np.einsum('k,nkj->nj', p, X[i]) + n * 2e-4
                    for s in range(0, len(i), 20000): e = slice(s, s + 20000); d = (D[None, :, :1] * u[e][:, None] + D[None, :, 1:2] * v[e][:, None] + D[None, :, 2:] * n[e][:, None]).reshape(-1, 3); h = sc.run(np.repeat(o[e], len(D), 0).astype(np.float32), d.astype(np.float32), query='OCCLUDED'); seen[i[e][(np.asarray(h).reshape(-1, len(D)) < 0).any(1)]] = True
        W = place(j, G, {}, None); R = np.stack([W[k][0] for k in names]); t = np.stack([W[k][1] for k in names]); X = np.einsum('nij,nkj->nki', R[node], T) + t[node][:, None]; N = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-30; rec = lambda k: np.c_[np.round(X[k].mean(1) * 1e5), np.round(N[k] * 100)].astype(int).tolist()
        if b in ids: k = ~seen & mine; new = rec(k); L[b] = sorted({tuple(q) for q in L.get(b, []) + new}); print(f'{b}: {k.sum()} of {mine.sum()} triangles are never seen ({len(L[b])} in the list), {time.time() - T0:.0f}s: ' + ', '.join(f'{names[q]} {(k & (node == q)).sum()}' for q in np.unique(node[k])), flush=True)
        if both: seen_parts = seen[~mine].copy(); last = (~mine, rec)
    if both: k = np.flatnonzero(last[0])[~seen_parts]; L['parts'] = sorted({tuple(q) for q in L.get('parts', []) + last[1](k)}); print(f'parts: {len(k)} of {last[0].sum()} triangles are never seen on any bike')
    open(OUT, 'w').write('{' + ',\n'.join(f'"{k}": {json.dumps([list(q) for q in v], separators=(",", ":"))}' for k, v in sorted(L.items())) + '}\n')


if __name__ == '__main__': main()
