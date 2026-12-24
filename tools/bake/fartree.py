"""Trees for the middle distance. From some 27 m on a tree was a flat picture of itself on two crossed boards; the rider looks down on the lower quarter, sees such boards from above, and the leaves are drawn out
into brush strokes inside a hard outline. This makes two lighter versions out of the FINISHED tree and puts them into the kit: <name>_far (about 500 triangles, up to 55 m) and <name>_mini (about 150, from there
on). Same twigs, same picture: fewer cards, each that much larger, chosen one after the other so that the crown stays covered from all sides and from above; the wood is simplified. Nothing is baked, every
other model stays byte for byte as it is.
  python tools/bake/fartree.py kit_street_balat tree_plane tree_fig [far=520 grow=1.42] [mini=150 more=2.15] [things=lamp_double:400,trash_bags:480] [out=file.glb]
things: small things that stand by the dozen along a street and were still a third to a half of their triangles from 27 m on: <name>_far with that many (tools/bake/fewer.mjs).
The game takes them up by name (src/render/city.js, trees()). Run it again after every new bake of the plants; what is there under these names is replaced."""
import io, json, os, subprocess, sys, tempfile
import numpy as np
from PIL import Image
from graft import graft
from leafbacks import BAKERY, cards, parts, put
from through import ROOT
from unfight import File

HERE = os.path.dirname(os.path.abspath(__file__)); ELEV = (.12, .38, .75, 1.1)          # how far from above one looks at trees (radians)


def simplify(P, I, err):
    """Takes points away as long as no wall moves by more than err (m)."""
    with tempfile.TemporaryDirectory() as d:
        i, o = os.path.join(d, 'i'), os.path.join(d, 'o'); open(i, 'wb').write(np.array([len(P), 1], np.uint32).tobytes() + np.asarray(P, np.float32).tobytes() + np.uint32(I.size).tobytes() + np.float32(err).tobytes() + np.uint32(2).tobytes() + np.asarray(I, np.uint32).tobytes())
        subprocess.run(['node', os.path.join(HERE, 'kit_mardin_slim.mjs'), i, o], check=True); r = np.fromfile(o, np.uint32); return r[1:1 + int(r[0])].astype(np.int64).reshape(-1, 3)


def picture(F, m):
    t = m['pbrMetallicRoughness']['baseColorTexture']; g = F.J['textures'][t['index']]['extensions']['EXT_texture_webp']['source']; v = F.J['bufferViews'][F.J['images'][g]['bufferView']]; o = v.get('byteOffset', 0); x = t.get('extensions', {}).get('KHR_texture_transform', {})
    return np.asarray(Image.open(io.BytesIO(bytes(F.D[o:o + v['byteLength']]))).convert('RGBA'), np.float32) / 255, np.array(x.get('offset', (0, 0)), float), np.array(x.get('scale', (1, 1)), float)


def seen(T, own, n, side=110):
    """Share of the picture that each piece shows first, over eight directions and four heights. T: triangles, own: piece of each"""
    import embreex.mesh_construction as mc, embreex.rtcore_scene as rs
    sc = rs.EmbreeScene(); mc.TriangleMesh(sc, T.reshape(-1, 3).astype(np.float32), np.arange(len(T) * 3).reshape(-1, 3)); lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0); c = (lo + hi) / 2; R = np.linalg.norm(hi - lo) / 2; g = (np.arange(side) + .5) / side * 2 - 1; gx, gy = np.meshgrid(g, g); w = np.zeros(n); fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    for j, e in enumerate(ELEV):
        for i in range(8):
            a = (i + .5 * (j % 2)) * np.pi / 4; d = -np.array((np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e))); r = np.cross(d, (0, 0, 1.)); r /= np.linalg.norm(r); u = np.cross(r, d); o = c - d * 3 * R + (gx.reshape(-1, 1) * r + gy.reshape(-1, 1) * u) * R; D = np.broadcast_to(d, o.shape).astype(np.float32).copy(); live = np.arange(len(o)); o = o.astype(np.float32)
            for _ in range(4):          # (through the backs of cards, which are not drawn)
                h = sc.run(o[live], D[live], output=1); t = h['primID']; k = t >= 0; live, t, far = live[k], t[k], h['tfar'][k]
                if not len(live): break
                front = (fn[t] @ d) < 0; w += np.bincount(own[t[front]], minlength=n); o[live] += D[live] * (far[:, None] + 1e-4); live = live[~front]
    return w


def bodies(V, I):
    """Number of the body for every triangle: corners at the same place belong together, whatever piece of the picture they use"""
    w = np.unique(np.round(V * 2000).astype(int), axis=0, return_inverse=True)[1].ravel(); return np.unique(cards(w[I], int(w.max()) + 1), return_inverse=True)[1]


def lighter(V, uv, I, pic, goal, grow, err, thin, few=False):
    """→ positions, the old corner each one comes from, triangles of the lighter tree"""
    c = cards(I, len(V)); ids, own = np.unique(c, return_inverse=True); n = len(ids); al = pic[0]; H, W = al.shape[:2]
    s = np.array([(1 / 3, 1 / 3), (.6, .2), (.2, .6), (.2, .2), (.08, .46), (.46, .08), (.46, .46)]); q = uv[I]; p = q[:, 0, None] * (1 - s.sum(1))[None, :, None] + q[:, 1, None] * s[None, :, :1] + q[:, 2, None] * s[None, :, 1:]; x = al[np.clip((p[..., 1] * H).astype(int), 0, H - 1), np.clip((p[..., 0] * W).astype(int), 0, W - 1)]
    A = np.linalg.norm(np.cross(V[I[:, 1]] - V[I[:, 0]], V[I[:, 2]] - V[I[:, 0]]), axis=1); ar = np.bincount(own, A, n) + 1e-12; mean = lambda v: np.bincount(own, v * A, n) / ar; a = mean(x[..., 3].mean(1)); hue = mean(x[..., 1].mean(1) - x[..., 0].mean(1)); light = mean(x[..., :3].mean((1, 2))); leaf = a < .93
    solid = ~leaf[own]; IS = I[solid]; body = bodies(V, IS); t = V[IS]; As = A[solid]; m = lambda v: np.bincount(body, v * As) / np.bincount(body, As); thick = np.array([As[body == k].sum() / 2 / np.pi / np.linalg.norm(np.ptp(t[body == k].reshape(-1, 3), axis=0)) for k in range(body.max() + 1)]); is_wood = m(hue[own[solid]]) < .012; foot = np.array([t[body == k][..., 2].min() < .15 for k in range(len(thick))])          # wood: trunk, limbs, twigs; the rest are the dark hearts of the crown
    take = is_wood & (thick > thin) & (foot | (m(light[own[solid]]) > (.13 if few else .075))); hearts = np.zeros(n, bool); hearts[np.unique(own[solid][~is_wood[body]])] = True
    IW = np.zeros((0, 3), int); area = np.bincount(body, As)
    for k in sorted(np.nonzero(take)[0], key=lambda k: -area[k]):          # the big ones first, as many as the crown can spare
        J = simplify(V, IS[body == k], err)
        if len(IW) + len(J) <= goal * (.26 if few else .30): IW = np.concatenate([IW, J])
    OV, OS, OI, OW = [V], [np.arange(len(V))], [], []; at = len(V)
    for k in np.nonzero(leaf)[0]:          # each card flat, with its corners only, drawn larger about its middle
        t = I[own == k]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); key = {tuple(z) for z in e}; rim = {i: j for i, j in key if (j, i) not in key}; i0 = min(rim); L = [i0]
        while rim.get(L[-1], i0) != i0 and len(L) < 40: L.append(rim[L[-1]])
        if len(L) < 3: continue
        while len(L) > 4:          # the corner that takes away least goes first
            z = uv[L]; f = [abs((z[j] - z[j - 1])[0] * (z[(j + 1) % len(L)] - z[j])[1] - (z[j] - z[j - 1])[1] * (z[(j + 1) % len(L)] - z[j])[0]) for j in range(len(L))]; j = int(np.argmin(f))
            if f[j] > .30 * abs(sum((z[m - 1][0] * z[m][1] - z[m - 1][1] * z[m][0]) for m in range(len(L)))) / 2: break
            L.pop(j)
        P = V[L]; m = P.mean(0); OV.append(m + (P - m) * grow); OS.append(np.array(L)); OI.append(np.array([(at, at + j, at + j + 1) for j in range(1, len(L) - 1)])); OW.append(k); at += len(L)
    if not few:
        for k in np.nonzero(hearts)[0]: OI.append(I[own == k]); OW.append(k)
    V2, S2 = np.concatenate(OV), np.concatenate(OS); room = goal - len(IW); live = np.arange(len(OI)); cost = np.array([len(t) for t in OI], float); isleaf = leaf[np.array(OW)]
    while cost[live].sum() > room and len(live) > 8:
        T = np.concatenate([V2[OI[j]] for j in live] + [V2[IW]]); o = np.concatenate([np.full(len(OI[j]), i) for i, j in enumerate(live)] + [np.full(len(IW), len(live))]); w = seen(T, o, len(live) + 1)[:-1] / cost[live] * np.where(isleaf[live], 1., .55); over = cost[live].sum() - room; r = np.argsort(w); cut = np.cumsum(cost[live][r]); m = max(1, int(np.searchsorted(cut, max(min(over, .10 * cut[-1]), 1)))); live = np.sort(np.delete(live, r[:m]))
    J = np.concatenate([IW] + [OI[j] for j in live]); u, q = np.unique(J, return_inverse=True); print(f'    wood {len(IW)}, {int(isleaf[live].sum())} of {int(leaf.sum())} twigs, {int((~isleaf[live]).sum())} of {int(hearts.sum())} dark hearts: {len(J)} triangles, {len(u)} points'); return V2[u], S2[u], q.reshape(-1, 3)


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); kit, *names = [a for a in sys.argv[1:] if '=' not in a]; path = kit if kit.endswith('.glb') else os.path.join(ROOT, 'assets/models', kit + '.glb'); F = File(path); N = F.J['nodes']; top = F.J['scenes'][0]['nodes']
    def put_in(p, i, as_, P, S, J, X, k):
        W = P @ BAKERY; c, z = (W.min(0) + W.max(0)) / 2, float((W.max(0) - W.min(0)).max()) / 2; pos, node = (W.astype(X.dtype), {}) if X.dtype.kind == 'f' else (np.round((W - c) / z / k).astype(X.dtype), dict(translation=c.tolist(), scale=[z] * 3))
        A = {a: put(F, pos if a == 'POSITION' else F.raw(j)[0][S], F.J['accessors'][j]) for a, j in p['attributes'].items()}
        F.J['meshes'].append(dict(name=as_, primitives=[dict(attributes=A, indices=put(F, J.ravel().astype('<u2'), F.J['accessors'][p['indices']], index=True), material=p['material'])])); mesh = len(F.J['meshes']) - 1
        old = [j for j in top if N[j]['name'] == as_]; top[:] = [j for j in top if j not in old] + [len(N)]; N.append(dict(name=as_, mesh=mesh, **node, extras={**N[i].get('extras', {}), 'kind': 'far'}))
    for w in filter(None, o.get('things', '').split(',')):          # lamps, bags: <name>_far from the points of the full thing
        n, goal = w.split(':'); i = next(i for i in top if N[i]['name'] == n); L = parts(F, i); assert len(L) == 1, 'one picture only'; p, M = L[0]; X, k = F.raw(p['attributes']['POSITION']); V = ((X.astype(float) * k) @ M[:3, :3].T + M[:3, 3]) @ BAKERY.T
        J = np.array(json.loads(subprocess.run(['node', os.path.join(ROOT, 'tools/bake/fewer.mjs'), path, n, goal, '.055', '8'], stdout=subprocess.PIPE, check=True).stdout), np.int64); u, q = np.unique(J, return_inverse=True); put_in(p, i, n + '_far', V[u], u, q.reshape(-1, 3), X, k)
    for n in names:
        i = next(i for i in top if N[i]['name'] == n); L = parts(F, i); assert len(L) == 1, 'one picture only'; p, M = L[0]; pic = picture(F, F.J['materials'][p['material']]); X, k = F.raw(p['attributes']['POSITION']); V = ((X.astype(float) * k) @ M[:3, :3].T + M[:3, 3]) @ BAKERY.T; R, one = F.raw(p['attributes']['TEXCOORD_0']); uv = R.astype(float) * one * pic[2] + pic[1]; I = F.raw(p['indices'])[0].ravel().reshape(-1, 3).astype(np.int64); print(f'  {n}: {len(I)} triangles', flush=True)
        for as_, goal, grow, err, thin, few in ((n + '_far', int(o.get('far', 520)), float(o.get('grow', 1.42)), .05, .05, False), (n + '_mini', int(o.get('mini', 150)), float(o.get('more', 2.15)), .09, .05, True)):
            P, S, J = lighter(V, uv, I, pic, goal, grow, err, thin, few); put_in(p, i, as_, P, S, J, X, k)
    t = path + '.tree'; F.save(t); graft(t, [], o.get('out', path)); os.remove(t); print(o.get('out', path), os.path.getsize(o.get('out', path)), 'bytes')


if __name__ == '__main__': main()
