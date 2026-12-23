"""Makes the finished models of a kit lighter where nobody comes near: fronts of roofs that hang over the valley, backs, upper floors, what stands behind something else. The pictures stay as they are.
  python tools/bake/lighter.py assets/models/kit_galata.glb [out=other.glb] [models=a,b] [near=17] [finest=0.004] [most=0.03] [points=1.4] [dry=1]
How large is every triangle ever seen while the full model is drawn (from `near` metres ahead on; further off the page uses simpler shapes of its own)? The camera rides past houses (street at y < 0) and over
roofs (extras['top']); upright and held across. A point may move by `points` points of the finest screen, from there where it is seen largest: `finest` metres right beside the way, `most` where nobody looks. But never by more than a
third of the way to the next surface before or behind it: the unseen back of a towel came through its front, and posts lost their backs (seen in the mirror). With most=0.08 a wall is missing in 1 of 100 looks, with 0.03 in 1 of 2000 (gaps.py counts it).
Bars (railings, glazing bars, posts, cables up to 8 cm) are put at the end of the list of triangles, extras['bars'] says how many: the page's own simpler shapes for afar leave them as they are (kits.js),
for a bar has no thickness to give away; without that every railing was gone from 14 m on and sprang into view."""
import json, os, struct, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); K = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; C = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4); PX = 1460.0       # points of a picture 824 wide for one radian


def read(p): b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; return json.loads(b[20:20 + n]), b[28 + n:]


def raw(J, D, i):
    a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(K[a['componentType']]); c = C[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); s = v.get('byteStride') or t.itemsize * c
    return np.ndarray((a['count'], c), t, D, o, (s, t.itemsize)).copy()


def metres(J, D, node, prim):
    """Points of a mesh in metres, axes of the bakery (x right, y into the picture, z up)."""
    a = J['accessors'][prim['attributes']['POSITION']]; V = raw(J, D, prim['attributes']['POSITION']).astype(np.float64)
    if a.get('normalized'): V /= {'i1': 127, 'u1': 255, '<i2': 32767, '<u2': 65535}[K[a['componentType']]]
    V = V * np.array(node.get('scale', (1, 1, 1))) + np.array(node.get('translation', (0, 0, 0))); return np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)


def cameras(lo, hi, roof, near):
    """[(eye, largest angle beside +x, points for one radian)]: upright, and held across (wider, but smaller)."""
    out = []; w = hi[0]
    if roof: X, Y, Z = np.arange(-min(near, 15.0), w + 1.0, 1.5), (-0.9, 0.2, 1.1), (2.0, 3.2, 4.8, 7.5)
    else: X, Y, Z = np.arange(-near - 1.0, w + 1.0, 2.0), (-4.2, -6.2, -8.4), (1.8, 3.6, 6.0, 9.0)
    for x in X:
        for y in Y:
            for z in Z: out += [((x, y, z), 27.0, PX), ((x, y, z), 52.0, PX * 0.6)]
    return out


def sizes(P, I, solid, eyes, per=0.05):
    """For every triangle: with how many points for one metre is it seen at the best? 0: never."""
    import embreex.mesh_construction as mc, embreex.rtcore_scene as rs
    T = P[I]; cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = 0.5 * np.linalg.norm(cr, axis=1); N = cr / (2 * A[:, None] + 1e-15); sc = rs.EmbreeScene(); mc.TriangleMesh(sc, T[solid].astype(np.float32)); r = np.random.default_rng(3)
    L = np.max([np.linalg.norm(T[:, i] - T[:, (i + 1) % 3], axis=1) for i in range(3)], 0); n = np.clip(np.ceil(np.maximum(A / per, L / 0.3)), 1, 40).astype(int) + 3; t = np.repeat(np.arange(len(T)), n); u = r.random((len(t), 2)); f = u.sum(1) > 1; u[f] = 1 - u[f]; first = np.r_[0, np.cumsum(n)[:-1]]
    for k, w in enumerate(((.94, .03), (.03, .94), (.03, .03))): u[first + k] = w
    Q = T[t, 0] * (1 - u.sum(1))[:, None] + T[t, 1] * u[:, :1] + T[t, 2] * u[:, 1:] + N[t] * 0.004; best = np.zeros(len(Q)); seen = {}
    for e, half, px in eyes:
        d = Q - np.array(e); l = np.linalg.norm(d, axis=1); s = px / l; ok = (s > best * 1.08) & ((N[t] * d).sum(1) < 0) & (np.abs(np.arctan2(d[:, 1], d[:, 0])) < np.radians(half)); k = np.nonzero(ok)[0]
        if len(k): free = sc.run(Q[k].astype(np.float32), (-d[k] / l[k, None]).astype(np.float32), output=1); miss = (free['primID'] < 0) | (free['tfar'] > l[k]); best[k[miss]] = s[k[miss]]
    out = np.zeros(len(T)); np.maximum.at(out, t, best); return out


def room(P, T, solid, part=0.35):
    """How far may every triangle move before it comes through the next surface (behind it: how thick is the thing, before it: how wide is the gap)?"""
    import embreex.mesh_construction as mc, embreex.rtcore_scene as rs
    Q = P[T]; n = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15; sc = rs.EmbreeScene(); mc.TriangleMesh(sc, Q[solid].astype(np.float32)); far = np.full(len(T), 1e9)
    for w in ((1 / 3, 1 / 3, 1 / 3), (.9, .05, .05), (.05, .9, .05), (.05, .05, .9)):
        p = np.einsum('nij,i->nj', Q, np.array(w))
        for d in (n, -n): h = sc.run((p + d * 5e-4).astype(np.float32), d.astype(np.float32), output=1); far = np.where(h['primID'] >= 0, np.minimum(far, h['tfar'] + 5e-4), far)
    return far * part


def small(same, T, P, m, k):
    """Little pieces that hang together with nothing else (leaves, screws, cups) and are smaller than the way their points may move: they are left out."""
    f = np.arange(same.max() + 1); t = same[T]

    while True:
        r = f[t]; lo = r.min(1); old = f.copy()
        for i in range(3): np.minimum.at(f, r[:, i], lo)
        f[:] = f[f]
        if np.array_equal(old, f): break
    c = f[t[:, 0]]; lo = np.full((len(f), 3), 1e9); hi = -lo; tol = np.full(len(f), 1e9)
    for i in range(3): np.minimum.at(lo, c, P[T[:, i]]); np.maximum.at(hi, c, P[T[:, i]]); np.minimum.at(tol, c, m[t[:, i]])
    return (np.linalg.norm(hi - lo, axis=1) < k * tol)[c]


def bars(P, T, thick=0.08, long=0.25):
    """Which triangles belong to a piece that is thin in two directions?"""
    _, same = np.unique(np.round(P * 2000).astype(np.int64), axis=0, return_inverse=True); t = same.ravel()[T]; f = np.arange(t.max() + 1)
    while True:
        r = f[t]; lo = r.min(1); old = f.copy()
        for i in range(3): np.minimum.at(f, r[:, i], lo)
        f[:] = f[f]
        if np.array_equal(old, f): break
    c = f[t[:, 0]]; lo = np.full((len(f), 3), 1e9); hi = -lo
    for i in range(3): np.minimum.at(lo, c, P[T[:, i]]); np.maximum.at(hi, c, P[T[:, i]])
    e = np.sort(hi - lo, 1)[c]; return (e[:, 1] <= thick) & (e[:, 2] >= long)


def main():
    named = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); path = next(a for a in sys.argv[1:] if '=' not in a); out = named.get('out', path); only = [v for v in named.get('models', '').split(',') if v]; near = float(named.get('near', 17)); fine = float(named.get('finest', 0.004)); most = float(named.get('most', 0.03))
    J, D = read(path); jobs, data, at, todo, held = [], [], 0, [], {}; t0 = time.time()

    def put(a):
        nonlocal at; a = np.ascontiguousarray(a); data.append(a.tobytes()); o = at; at += len(data[-1]) // 4; return o
    for i in J['scenes'][0]['nodes']:
        d = J['nodes'][i]; x = d.get('extras', {}); name = d['name']
        if 'mesh' not in d or (only and name not in only): continue
        prims = J['meshes'][d['mesh']]['primitives']; roof = 'top' in x; kind = x.get('kind')
        if not only and not roof and kind not in ('house', 'large', 'low'): continue
        V = [metres(J, D, d, p) for p in prims]; I = [raw(J, D, p['indices']).reshape(-1, 3).astype(np.int64) for p in prims]; cut = [J['materials'][p['material']].get('alphaMode', 'OPAQUE') != 'OPAQUE' or J['materials'][p['material']].get('doubleSided') for p in prims]
        off = np.r_[0, np.cumsum([len(v) for v in V])]; P = np.concatenate(V); T = np.concatenate([q + o for q, o in zip(I, off)]); solid = np.concatenate([np.full(len(q), not c) for q, c in zip(I, cut)])
        s = sizes(P, T, solid, cameras(P.min(0), P.max(0), roof, near)); tol = np.clip(float(named.get('points', 1.4)) / np.maximum(s, 1e-6), fine, most)
        # points at the same place move together: the finest of them counts
        _, same = np.unique(np.round(P * 5000).astype(np.int64), axis=0, return_inverse=True); same = same.ravel(); m = np.full(same.max() + 1, most); np.minimum.at(m, same[T.ravel()], np.repeat(tol, 3))
        crumbs = small(same, T, P, m, 1.5) & solid; np.minimum.at(m, same[T.ravel()], np.repeat(np.maximum(room(P, T, solid), fine), 3)); tv = m[same]; T_ = np.cumsum(np.r_[0, [len(q) for q in I]])
        print(f'{name}: {len(T)} triangles, never near {100 * np.mean(s == 0):.0f} %, over 1 cm {100 * np.mean(tol > 0.01):.0f} %, crumbs {crumbs.sum()}', flush=True)
        for p, v, q, o, c, g in zip(prims, V, I, off, cut, T_):
            if c: continue
            was = len(q); q = q[~crumbs[g:g + was]]
            uv = raw(J, D, p['attributes']['TEXCOORD_0']).astype(np.float32) / 65535.0; steps = [e for e in (0.004, 0.007, 0.012, 0.020, 0.032, 0.050, 0.080) if fine <= e <= most]
            jobs.append(dict(n=len(v), t=len(q), p=put(v.astype(np.float32)), uv=put(uv), i=put(q.astype(np.uint32)), tol=put(tv[o:o + len(v)].astype(np.float32)), steps=steps, uvw=1.5)); todo.append((name, p, was)); held[id(p)] = (d, v, len(prims))
    with tempfile.TemporaryDirectory() as tmp:
        f = [os.path.join(tmp, n) for n in ('jobs.json', 'data.bin', 'out.bin')]; json.dump(jobs, open(f[0], 'w')); open(f[1], 'wb').write(b''.join(data)); n = json.loads(subprocess.run(['node', os.path.join(HERE, 'lighter.mjs'), *f], check=True, capture_output=True, text=True).stdout); R = np.fromfile(f[2], np.uint32)
    new = {}; o = 0; rows = {}
    for (name, p, was), k in zip(todo, n): new[id(p)] = R[o:o + k * 3].reshape(-1, 3); o += k * 3; r = rows.setdefault(name, [0, 0]); r[0] += was; r[1] += k
    for name, p, was in todo:
        d, v, k = held[id(p)]; t = new[id(p)]
        if k == 1 and len(t): m = bars(v, t.astype(np.int64)); new[id(p)] = np.concatenate([t[~m], t[m]]); d.setdefault('extras', {})['bars'] = int(m.sum()); rows[name].append(int(m.sum()))
    for name, (a, b, *k) in rows.items(): print(f'  {name}: {a} → {b} triangles ({100 * b / a - 100:.0f} %), bars {sum(k)}')
    print(f'{sum(r[0] for r in rows.values())} → {sum(r[1] for r in rows.values())} triangles, {time.time() - t0:.0f} s')
    if named.get('dry'): return
    write(J, D, new, out)


def write(J, D, new, out):
    """The file again, with fewer triangles and without the points nobody uses any more."""
    B = bytearray(); views = []; users = {}
    for m in J['meshes']:
        for p in m['primitives']:
            for a in [p['indices'], *p['attributes'].values()]: users[a] = users.get(a, 0) + 1

    def view(b, src):
        while len(B) % 4: B.append(0)
        v = {k: q for k, q in src.items() if k not in ('byteOffset', 'byteLength', 'buffer')}; views.append(dict(buffer=0, byteOffset=len(B), byteLength=len(b), **v)); B.extend(b); return len(views) - 1
    acc = []; done = {}

    def keep(i):
        if i not in done: a = dict(J['accessors'][i]); s = J['bufferViews'][a['bufferView']]; r = raw(J, D, i); a.update(bufferView=0); a.pop('byteOffset', None); a['bufferView'] = pack(r, s); acc.append(a); done[i] = len(acc) - 1
        return done[i]

    def pack(r, s):
        step = s.get('byteStride'); w = r.dtype.itemsize * r.shape[1]; b = r.tobytes()
        if step and step > w: q = np.zeros((len(r), step), 'u1'); q[:, :w] = np.frombuffer(b, 'u1').reshape(len(r), w); b = q.tobytes()
        return view(b, s)
    for m in J['meshes']:
        for p in m['primitives']:
            t = new.get(id(p))
            if t is None or any(users[a] > 1 for a in [p['indices'], *p['attributes'].values()]): p['indices'] = keep(p['indices']); p['attributes'] = {k: keep(a) for k, a in p['attributes'].items()}; continue
            use, t2 = np.unique(t, return_inverse=True); t2 = t2.reshape(-1, 3)
            # points in the order in which the triangles use them: the chip reads them in one go
            first = np.full(len(use), -1); o = t2.ravel(); u, i = np.unique(o, return_index=True); first[u[np.argsort(i)]] = np.arange(len(use)); t2 = first[t2]; order = use[np.argsort(first)]
            a = dict(J['accessors'][p['indices']]); s = J['bufferViews'][a['bufferView']]; ty = np.uint16 if len(use) < 65536 else np.uint32; a.update(count=int(t2.size), componentType=5123 if ty is np.uint16 else 5125); a.pop('byteOffset', None); a['bufferView'] = view(t2.astype(ty).tobytes(), s); acc.append(a); p['indices'] = len(acc) - 1
            for k, i in list(p['attributes'].items()):
                a = dict(J['accessors'][i]); r = raw(J, D, i)[order]; a.update(count=len(r)); a.pop('byteOffset', None)
                if k == 'POSITION' and 'min' in a: a['min'], a['max'] = r.min(0).tolist(), r.max(0).tolist()
                a['bufferView'] = pack(r, J['bufferViews'][J['accessors'][i]['bufferView']]); acc.append(a); p['attributes'][k] = len(acc) - 1
    for im in J.get('images', []): v = J['bufferViews'][im['bufferView']]; o = v.get('byteOffset', 0); im['bufferView'] = view(D[o:o + v['byteLength']], v)
    J['accessors'], J['bufferViews'] = acc, views; J['buffers'] = [dict(byteLength=len(B))]
    while len(B) % 4: B.append(0)
    j = json.dumps(J, separators=(',', ':'), ensure_ascii=False).encode(); j += b' ' * (-len(j) % 4); n = 12 + 8 + len(j) + 8 + len(B)
    open(out, 'wb').write(struct.pack('<III', 0x46546C67, 2, n) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(B), 0x004E4942) + bytes(B)); print(out, f'{n / 1e6:.2f} MB')


if __name__ == '__main__': main()
