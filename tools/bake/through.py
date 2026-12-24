"""Can one look through a model? The game draws no back sides: where a face is missing, one sees through the model into the air. For every model of the finished kits rays go out from all places
the game's camera really sees it from (seen.json, made by tools/seen.mjs): which of them meet the back of a face first?
  python tools/bake/through.py [kit_liman kit_balat …] [models=a,b] [min=30] [near=1: also what stands in the lane, from close by and all round] [out=tmp/made/through.json]
Prints for every model with holes: the largest hole of all views in points of the phone's screen (412 points wide, as the player sees it), its share of the model's picture, and from where.
open: how much of it (in the worst view for this) one really sees through. Where a front face follows within 10 cm behind the back (the cloth of an awning whose underside pokes 2 cm above it, the two
skins of a dish) the player sees that face, for the game does not draw the back."""
import glob, json, os, struct, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); PX = 730.0                                     # points of the screen per radian


def read(path):
    """GLB → {model: [(corners (n, 3, 3) in metres, axes of the bakery; cut?)]}"""
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); D = b[28 + n:]; K = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; C = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)

    def acc(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(K[a['componentType']]); c = C[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); s = v.get('byteStride') or t.itemsize * c; r = np.ndarray((a['count'], c), t, D, o, (s, t.itemsize)).copy()
        if a.get('normalized'): r = r.astype(np.float64) / {'i1': 127, 'u1': 255, '<i2': 32767, '<u2': 65535}[K[a['componentType']]]
        return r
    out = {}

    def walk(i, M, top):
        d = J['nodes'][i]; q = np.eye(4)
        if 'matrix' in d: q = np.array(d['matrix'], float).reshape(4, 4).T
        else:
            x, y, z, w = d.get('rotation', (0, 0, 0, 1)); R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]); q[:3, :3] = R * np.array(d.get('scale', (1, 1, 1))); q[:3, 3] = d.get('translation', (0, 0, 0))
        M = M @ q; top = top or d.get('name')
        if 'mesh' in d:
            for p in J['meshes'][d['mesh']]['primitives']:
                m = J['materials'][p['material']] if 'material' in p else {}; V = acc(p['attributes']['POSITION']).astype(np.float64) @ M[:3, :3].T + M[:3, 3]; I = acc(p['indices']).ravel().reshape(-1, 3); T = V[I]; out.setdefault(top, []).append((np.stack([T[..., 0], -T[..., 2], T[..., 1]], -1), bool(m.get('doubleSided')) or m.get('alphaMode', 'OPAQUE') != 'OPAQUE'))
        for c in d.get('children', ()): walk(c, M, top)
    for i in J['scenes'][J.get('scene', 0)]['nodes']: walk(i, np.eye(4), None)
    return out


def twins(T):
    """Which triangles stand there in both directions (the same three corners turned round): they have no back."""
    c = np.round(T * 1000).astype(np.int64); h = np.sort(c[..., 0] * 73856093 ^ c[..., 1] * 19349663 ^ c[..., 2] * 83492791, 1); _, i, n = np.unique(h, axis=0, return_inverse=True, return_counts=True); i = i.ravel(); f = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12); q = np.zeros((len(n), 3)); np.add.at(q, i, f); return (n[i] > 1) & (np.linalg.norm(q, axis=1)[i] < n[i] - .5)


def holes(parts, eyes, side=112):
    """→ (points of the largest hole, its share, the eye, middle of the hole) of all eyes, and how many eyes see one of more than 12 points."""
    import embreex.mesh_construction as mc, embreex.rtcore_scene as rs
    S = [T for T, cut in parts if not cut]
    if not S: return None
    T = np.concatenate(S); two = twins(T); fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); sc = rs.EmbreeScene(); mc.TriangleMesh(sc, T.reshape(-1, 3).astype(np.float32), np.arange(len(T) * 3).reshape(-1, 3)); lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0); cor = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]); best = None; many = 0; opened = 0.0
    for e in np.asarray(eyes, float):
        if ((e > lo - .05) & (e < hi + .05)).all(): continue                                                                             # (inside its box, e.g. under a gate)
        f = (lo + hi) / 2 - e; f /= np.linalg.norm(f); r = np.cross(f, (0, 0, 1.0)); r = np.array((1.0, 0, 0)) if np.linalg.norm(r) < 1e-6 else r / np.linalg.norm(r); u = np.cross(r, f); q = cor - e; z = q @ f; near = z > 0.2; x, y = (q @ r)[near] / z[near], (q @ u)[near] / z[near]
        if not len(x): continue
        x0, x1, y0, y1 = (max(x.min(), -1.2), min(x.max(), 1.2), max(y.min(), -1.2), min(y.max(), 1.2)) if near.all() else (-1.2, 1.2, -1.2, 1.2)
        if x1 <= x0 or y1 <= y0: continue
        gx, gy = np.meshgrid(x0 + (np.arange(side) + .5) / side * (x1 - x0), y0 + (np.arange(side) + .5) / side * (y1 - y0)); d = f + gx.reshape(-1, 1) * r + gy.reshape(-1, 1) * u; d /= np.linalg.norm(d, axis=1, keepdims=True); o = np.broadcast_to(e, d.shape).astype(np.float32).copy(); h = sc.run(o, d.astype(np.float32), output=1); t = h['primID']; hit = t >= 0; back = hit & ~two[np.maximum(t, 0)] & ((fn[np.maximum(t, 0)] * d).sum(1) > 0)
        # the rim of a round thing and thin lines of light at joints are no holes: only what is left when the edge of the spot is taken away
        B = back.reshape(side, side); B = B & np.roll(B, 1, 0) & np.roll(B, -1, 0) & np.roll(B, 1, 1) & np.roll(B, -1, 1); n = int(B.sum()); one = (x1 - x0) * (y1 - y0) / side ** 2 * PX ** 2
        if not n: continue
        px = int(back.sum()) * one; many += px > 12
        k = np.nonzero(back)[0]; pos = e + d[k] * h['tfar'][k][:, None]; left = np.full(len(k), 0.10); wide = np.ones(len(k), bool); live = np.arange(len(k))
        for _ in range(6):
            if not len(live): break
            h2 = sc.run((pos[live] + d[k[live]] * 2e-5).astype(np.float32), d[k[live]].astype(np.float32), output=1); t2, l2 = h2['primID'], h2['tfar'] + 2e-5; near = (t2 >= 0) & (l2 <= left[live]); front = near & (two[np.maximum(t2, 0)] | ((fn[np.maximum(t2, 0)] * d[k[live]]).sum(1) < 0)); wide[live[front]] = False; go = near & ~front; pos[live[go]] += d[k[live[go]]] * l2[go][:, None]; left[live[go]] -= l2[go]; live = live[go]
        W = np.zeros(side * side, bool); W[k[wide]] = True; W = W.reshape(side, side); opened = max(opened, float(int((W & np.roll(W, 1, 0) & np.roll(W, -1, 0) & np.roll(W, 1, 1) & np.roll(W, -1, 1)).any()) * W.sum()) * one)
        if best is None or px > best[0]: w = np.nonzero(B.ravel())[0]; best = (float(px), float(back.sum() / hit.sum()), e.round(1).tolist(), (e + d[w] * h['tfar'][w][:, None]).mean(0).round(1).tolist())
    return best and (*best, int(many), opened)


# What stands in the lane or is knocked over: the camera comes from behind, looks down on it from close by and sees it once more in the mirror; it can be turned any way (seen.json knows only the fixed things of a trail)
LANE = set('crate_orange crate_tomato crate_lemon hay_bale planter_geranium planter_lavender pot_a pot_b pot_c pot_d tea_sack tea_basket barrel jar_tall jar_jug jar_wide jar_lying jar_pair'.split())


def ring(parts):
    P = np.concatenate([T for T, _ in parts]).reshape(-1, 3); c = (P.min(0) + P.max(0)) / 2
    return [[c[0] + d * np.cos(a), c[1] + d * np.sin(a), z] for a in np.arange(0, 6.28, np.pi / 8) for d, z in ((.9, 2.6), (1.8, 2.7), (3.2, 2.9), (6, 3.1), (12, 3.6))]


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); names = [a for a in sys.argv[1:] if '=' not in a]; seen = json.load(open(os.path.join(ROOT, 'tools/bake/seen.json')))['models']; least = float(o.get('min', 30)); near = o.get('near'); views = {}; only = set(filter(None, o.get('models', '').split(','))); out = {}
    for p in sorted(glob.glob(os.path.join(ROOT, 'assets/models/kit_*.glb'))):
        k = os.path.basename(p)[:-4]
        if names and k not in names: continue
        t = time.time(); L = []; M = read(p); n = 0
        for m, parts in M.items():
            if only and m not in only: continue
            E = list(seen.get(m, [])) + (ring(parts) if near and (m in LANE or m not in seen) else [])
            if not E: continue
            n += 1; r = holes(parts, E); views[m] = len(E)
            if r and r[0] >= least: L.append((r[0], m, r))
        L.sort(reverse=True); out[k] = {m: r for _, m, r in L}; print(f'{k}: {len(L)} of {n} models with holes ({len(M)} in the file), {time.time() - t:.0f} s', flush=True)
        for px, m, (_, share, eye, at, many, wide) in L: print(f'   {m}: {px:.0f} points, {share * 100:.0f} % of its picture, from {eye}, hole at {at}, in {many} of {views[m]} views, open {wide:.0f}', flush=True)
    f = o.get('out')
    if f: os.makedirs(os.path.dirname(f) or '.', exist_ok=True); json.dump(out, open(f, 'w'))


if __name__ == '__main__': main()
