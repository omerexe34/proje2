"""Bakes a model with everything on it (colour, dirt, sun, shadow, bounce light, reflections) into one picture. The game only shows
that picture: it looks path traced and costs almost nothing on a phone.

    look = Look('balat')
    m = bake(house_a().mesh(), look, size=1024)            # m.rgba: picture, m.at: texture coordinates
    save_kit('assets/models/kit_balat.glb', [m, ...]); show([m], 'picture.png')
Pictures hold display colours (after exposure and tone curve). Alpha: 1 = as baked … 0.5 = paint that the game may tint.
"""
import json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look import ROOT, Look, lin, tone, untone  # noqa: E402,F401
from shape import B, Mesh  # noqa: E402,F401
from surf import Q, mix  # noqa: E402
from atlas import Texels, eyes, seen_from, spread, unwrap, visibility  # noqa: E402
from trace import EPS, Scene, fork, lamp_arrays, light, reflect, smooth_map, despeckle  # noqa: E402
import glb as G  # noqa: E402

EYE = np.array([(-7, -15, 4.6), (4, -15, 4.6)], np.float32)
SUB = ((-.25, -.27), (.27, -.25), (.25, .27), (-.27, .25))


def scene_of(m, extra=()):
    """Embree scene of a mesh and its surroundings (meshes that only cast shadows and reflect light). Materials with an attribute `glow`
    (radiance, or a function of the faces' random numbers) shine on their neighbours; lamps come from B.light()."""
    ms = [m, *extra]; V, T, A, S, o = [], [], [], [], 0
    for q in ms: V.append(q.V); T.append(q.tri + o); o += len(q.V); A.append(np.array([x.avg for x in q.mats], np.float32)[q.mat]); S.append(np.array([x.soft for x in q.mats], np.float32)[q.mat])
    sc = Scene(np.concatenate(V), np.concatenate(T), np.concatenate(A), np.concatenate(S)); lamps = [l for q in ms for l in getattr(q, 'lights', ())]
    if lamps: sc.lights = lamp_arrays(lamps)
    if any(getattr(x, 'airy', False) for q in ms for x in q.mats): _airy(sc, V, T, np.concatenate([np.array([getattr(x, 'airy', False) for x in q.mats])[q.mat] for q in ms]))
    if any(getattr(x, 'glow', None) is not None for q in ms for x in q.mats): sc.emi = np.concatenate([_glow(q) for q in ms])
    return sc


def _glow(m):
    o = np.zeros((len(m.tri), 3), np.float32)
    for i, x in enumerate(m.mats):
        g = getattr(x, 'glow', None); k = np.nonzero(m.mat == i)[0]
        if g is not None and len(k): o[k] = g(m.rnd[k]) if callable(g) else g
    return o


def paint_surface(mats, mat, P, N, NG, uv, rnd, ao, edge, up):
    """Evaluates the materials for a set of points. → dict of arrays c, h, paint, rough, emit, a"""
    n = len(P); o = dict(c=np.zeros((n, 3), np.float32), h=np.zeros(n, np.float32), paint=np.zeros(n, np.float32), rough=np.full(n, .8, np.float32), emit=np.zeros((n, 3), np.float32), a=np.ones(n, np.float32))
    for i, m in enumerate(mats):
        k = np.nonzero(mat == i)[0]
        if not len(k): continue
        r = m.f(Q(P[k], N[k], NG[k], uv[k], rnd[k], ao[k], edge[k], up[k]))
        for key in o:
            v = r.get(key)
            if v is not None: o[key][k] = v
    c = o['c']; o['c'] = np.where(c > 0.55, 0.55 + (c - 0.55) * 0.55, np.maximum(c, 0.004)); return o                          # real white paint reflects about 80 %


def surface(q, mats, ao, edge, up, sub=SUB):
    """Colour and relief of all texels, averaged over several points inside each texel."""
    m0 = None
    for ox, oy in sub:
        r = paint_surface(mats, q.mat, q.P + q.dPx * ox + q.dPy * oy, q.N, q.NG, q.uv + q.dux * ox + q.duy * oy, q.rnd, ao, edge, up)
        if m0 is None: m0 = r
        else:
            for k in m0: m0[k] = m0[k] + r[k]
    return {k: v / len(sub) for k, v in m0.items()}


def _parallel_surface(q, mats, ao, edge, up, sub=SUB):
    """The same in several processes: one per group of texels."""
    keys = ('c', 'h', 'paint', 'rough', 'emit', 'a')

    def f(c, i):
        s = object.__new__(Texels)
        for k in ('P', 'N', 'NG', 'uv', 'rnd', 'mat', 'dPx', 'dPy', 'dux', 'duy'): setattr(s, k, getattr(q, k)[c])
        r = surface(s, mats, ao[c], edge[c], up[c], sub); return tuple(r[k] for k in keys)
    import numba; numba.set_num_threads(1)
    try: return dict(zip(keys, fork(f, len(q.P), 60000)))
    finally: numba.set_num_threads(min(3, numba.config.NUMBA_NUM_THREADS))


_real = None


def real():
    global _real
    if _real is None: f = os.path.join(ROOT, 'tools', 'bake', 'seen.json'); _real = json.load(open(f))['models'] if os.environ.get('BAKE_SEEN') != '0' and os.path.exists(f) else {}
    return _real


def probe(m, parts):
    """BAKE_SEEN=probe: nothing is baked. Says which models are open already as they were built (no face stands there at all), seen from the real places of the camera; those need more walls."""
    from through import holes
    from shut import shut
    m, _, _, _ = shut(m, real(), parts); parts = parts if parts is None else m.off
    names = getattr(m, 'names', None); part = m.part if names else np.zeros(len(m.tri), int); cut = np.array([bool(x.cut) for x in m.mats])[m.mat]; T = m.V[m.tri]
    for i, n in enumerate(names or [m.name]):
        ids = np.nonzero(part == i)[0]
        if n not in real() or not len(ids): continue
        r = holes([(T[ids[~cut[ids]]] - (0 if parts is None else np.asarray(parts[ids[0]], float)), False)], real()[n]) if (~cut[ids]).any() else None
        if r and r[0] >= 30: print(f'OPEN {n}: {r[0]:.0f} points, {r[1] * 100:.0f} % of its picture, from {r[2]}, hole at {r[3]}, in {r[4]} of {len(real()[n])} views', flush=True)
    d = object.__new__(Mesh); d.__dict__.update(m.__dict__); d.rgba = np.ones((8, 8, 4), np.float32); d.at = np.zeros((len(m.tri), 3, 2)); d.uvt = d.at.copy(); d.cut = False; d.dens = 1.0; d.size = (8, 8); return d


def really_seen(m, vis, sc, parts, min_vis):
    """The usual places of the camera (atlas.eyes) are in front of a model. But the game also turns models round and puts them on the other side of the street, below it, and shows them in the
    mirror: tools/bake/seen.json says from where every model is really seen. All faces that show up from there stay, and get as many pixels as they are looked at from close by. BAKE_SEEN=0: without."""
    names = getattr(m, 'names', None); part = m.part if names else np.zeros(len(m.tri), int); vis = vis.copy(); _real = real()
    for i, n in enumerate(names or [m.name]):
        ids = np.nonzero(part == i)[0]
        if n not in _real or not len(ids): continue
        o = np.zeros(3) if parts is None else np.asarray(parts[ids[0]], float); any_, near = seen_from(m, ids, np.array(_real[n], float) + o, sc, reach=1e9 if parts is None else 24.0); new = any_ & (vis[ids] <= min_vis); a = m.area[ids]
        vis[ids] = np.maximum(vis[ids], np.where(any_, np.maximum(min_vis + 1e-3, 0.5 * near), 0))
        if new.any(): print(f'  {n}: {a[new].sum():.1f} m² of {a.sum():.0f} are seen only by the real cameras', flush=True)
    return vis


def bake(m, look, size=1024, height=None, extra=(), n_sun=10, n_sky=20, cams=None, parts=None, eye=EYE, cull=True, min_vis=0.0, weight=None, near=0.45, bump=1.0, seed=1, low=0.5, gloss=8, local=False, relief=False, rounded=False, rear=False, indoor=False, verbose=True):
    """Bakes one mesh. extra: meshes around it that shade it. weight: function (mesh) → detail factor per triangle.
    relief: lamps and sky model the relief of the materials from the side they really come from (night; about 30 % slower).
    rounded: parts with smooth normals are lit as the round shape they stand for, so the edge of the sunlight does not follow their flat faces.
    rear: faces that look to the right get the reflections of an eye on their own side (vehicles that the level turns round); 'all': every face those of an eye in front of it (things
    that one drives around and sees in the mirror as well). indoor: the cameras stand inside the model (tunnel)."""
    if os.environ.get('BAKE_SEEN') == 'probe': return probe(m, parts)
    if os.environ.get('BAKE_SEEN') == 'skin': import skin; return skin.keep(m, parts)          # only what every face is made of (tools/bake/skin.py)
    import shut as SH; shutters = fine = lid = None
    if not indoor:
        m, shutters, fine, lid = SH.shut(m, real(), parts)                          # faces that a real camera sees from behind get a back
        if shutters is not None and parts is not None: parts = m.off
    t = [time.time()]; W, H = size, height or size; sc = scene_of(m, extra); sc.relief = bool(relief); vis = really_seen(m, visibility(m, eyes(m) if cams is None else cams, sc, parts=parts, indoor=indoor), sc, parts, min_vis); d = object.__new__(Mesh); d.__dict__.update({k: v for k, v in m.__dict__.items()})
    if cull: d.keep(vis > min_vis); vis = vis[vis > min_vis]
    if m.name in GHOST: k = np.zeros(len(sc.T), bool); k[:len(m.tri)] = GHOST[m.name](m.V[m.tri].mean(1)); _airy(sc, None, None, k)          # (only now: what one sees of the wall, and so the layout of the picture, stays)
    wt = weight(d) if weight else None
    if shutters is not None: k = d.poly >= shutters; wt = np.ones(len(d.tri)) if wt is None else np.array(wt, float); wt[k] *= fine[d.poly[k] - shutters]
    unwrap(d, W, H, vis, weight=wt, low=low); q = Texels(d); t.append(time.time())
    # light
    lP, lNG = rounded_faces(d, q.t, q.b, q.P, q.N, q.NG) if rounded else (q.P, q.NG); sun, amb, ao, back, *G = light(sc, look, lP, q.N, lNG, n_sun, n_sky, q.px, near, seed)
    if shutters is not None and (k := d.poly[q.t] >= shutters).any():          # inside of a house every wall has two sides: dark, instead of the sky through its open backs
        for a, b_ in zip((sun, amb, ao, back, *G), light(scene_of(m, [*extra, lid]), look, lP[k], q.N[k], lNG[k], n_sun, n_sky, q.px[k], near, seed + 7)): a[k] = b_
    up = np.full(len(q.P), 99, np.float32); w = np.abs(q.NG[:, 2]) < 0.5
    if w.any(): p, tf = sc.hit(q.P[w] + q.NG[w] * 0.05, np.broadcast_to(np.array((0, 0, 1), np.float32), (int(w.sum()), 3))); up[w] = np.where(p >= 0, tf, 99)
    edge = _edges(sc, q, seed); bad = back > 0.30; ok = np.zeros(W * H, bool); ok[q.ix[~bad]] = True; ok = ok.reshape(H, W); img = q.image(np.column_stack([amb, ao[:, None], edge[:, None], *G])); isl = q.image(q.isl.astype(np.float32), -1); PI, NI = q.image(q.P), q.image(q.N); px = float(np.median(q.px))
    if n_sky and sc.lights is not None: img = despeckle(img, ok, isl)          # lamps of the model: no bright specks
    if n_sky: img = smooth_map(img, PI, NI, ok, isl, max(0.10, 5 * px), 0.55, np.array([1, 2, 1]))
    if bad.any(): img = _mend(img, ok, q.image(np.ones(len(q.P))) > 0)
    f = img.reshape(W * H, -1)[q.ix]; amb, ao, edge = f[:, :3], np.clip((f[:, 3] - 0.06) * 1.5, 0, 1), np.clip(f[:, 4] * 1.6, 0, 1); t.append(time.time())
    # surface
    if local: q.P = q.P - d.off[q.t].astype(np.float32)
    s = _parallel_surface(q, d.mats, ao, edge, up);
    if local: q.P = q.P + d.off[q.t].astype(np.float32)
    bm = np.array([x.bump for x in d.mats], np.float32)[q.mat]; n = q.bump(s['h'] * bm, bump); L = look.dir.astype(np.float32); cs = np.clip((n * L).sum(1), 0, None) * step01((lNG * L).sum(1), -0.02, 0.06); tilt = np.clip(1 + 0.45 * (n[:, 2] - q.N[:, 2]) - 0.35 * (1 - np.clip((n * q.N).sum(1), 0, 1)), 0.4, 1.4); rgb = s['c'] * (look.sun / math.pi * (cs * sun)[:, None] + amb * (tilt[:, None] if not G else _relief(f[:, 5:14], n, q.N))); soft = np.array([x.soft for x in d.mats], np.float32)[q.mat]
    if soft.any():                                                             # sun shining through leaves and cloth
        k = np.nonzero(soft > 0)[0]; bk = np.clip(-(q.NG[k] @ L), 0, 1); th = sc.shade(q.P[k] - q.NG[k] * EPS * 2, np.broadcast_to(L, (len(k), 3))); rgb[k] += s['c'][k] * look.sun / math.pi * (bk * th * soft[k] * 1.3)[:, None]
    ts = time.time(); spec = np.array([x.spec for x in d.mats], np.float32)[q.mat]; coat = np.array([x.coat for x in d.mats], np.float32)[q.mat]; k = np.nonzero((s['rough'] < 0.62) | (coat > 0))[0]
    if len(k) and gloss:
        ref = np.array([m.V[:, 0].mean(), m.V[:, 1].min(), 0], np.float32); wo = d.off[q.t[k]].astype(np.float32) + np.array([0, ref[1], 0], np.float32) if local else ref; wo = np.broadcast_to(np.asarray(wo, np.float32), (len(k), 3)) + np.where(lNG[k][:, :1] < -0.6, np.array([[-12, 10, -1]], np.float32), 0) + (np.clip(lNG[k][:, :1] * 2, 0, 1) * np.array([[-2 * np.asarray(eye, np.float32).mean(0)[0], 0, 0]], np.float32) if rear else 0)          # left sides are looked at from the street behind the rider, not along the glass
        if rear == 'all':
            E = np.asarray(eye, np.float32).mean(0); R = float(np.hypot(E[0], E[1])); g2 = lNG[k][:, :2] + (1 - np.linalg.norm(lNG[k][:, :2], axis=1, keepdims=True)) * E[:2] / R; g2 *= R / np.maximum(np.linalg.norm(g2, axis=1, keepdims=True), 1e-3); wo = (d.off[q.t[k]] if local else np.zeros((len(k), 3))).astype(np.float32); wo[:, :2] += (g2 - E[:2]).astype(np.float32)
        wo = own_side(eye, wo, q.P[k], lNG[k])
        v = np.asarray(eye, np.float32).mean(0) + wo - q.P[k]; v /= np.linalg.norm(v, axis=1, keepdims=True); f0 = 0.08 * spec[k]; fr = f0 + (1 - f0) * (1 - np.clip((v * n[k]).sum(1), 0, 1)) ** 5 * (1 - s['rough'][k] * 0.6); g = reflect(sc, look, lP[k], n[k], lNG[k], np.asarray(eye, np.float32), s['rough'][k], gloss, off=wo)
        if sc.emi is not None: z, zk = np.zeros((W * H, 3), np.float32), np.zeros(W * H, bool); z[q.ix[k]] = g; zk[q.ix[k]] = True; g = despeckle(z.reshape(H, W, 3), zk.reshape(H, W), isl).reshape(-1, 3)[q.ix[k]]          # glowing faces: no bright specks
        boost = np.where(coat[k] > 0, 1.6, 1.0); g = g * (fr * boost)[:, None]; cl = np.array([getattr(x, 'clear', 0.0) for x in d.mats], np.float32)[q.mat[k]]; s['paint'][k] *= 1 - cl * g.sum(1) / (g.sum(1) + rgb[k].sum(1) + 1e-6); rgb[k] += g   # mat.clear = 1 (car paint): the level's colour does not tint the reflections
    rgb += s['emit']; t.append(time.time()); cut = np.array([x.cut for x in d.mats])[q.mat]
    a = np.where(cut, s['a'], 1 - 0.5 * np.clip(s['paint'], 0, 1)); pic = q.image(np.column_stack([tone(rgb, look.exposure), a])); d.rgba = spread(pic, q.image(np.ones(len(q.P))) > 0); d.cut = bool(cut.any()); d.uvt = d.at / np.array([W, H]); d.name = m.name
    if verbose: print(f'baked {m.name}: {len(m.tri)} → {len(d.tri)} tris, {d.dens:.0f} px/m; layout {t[1] - t[0]:.0f} s, light {t[2] - t[1]:.0f} s, surface {ts - t[2]:.0f} s, gloss {t[3] - ts:.0f} s', flush=True)
    return d


GHOST = {}          # name of a model → which of its triangles (by their middle) take light but keep none away: letters of neon in front of a wall lay on it as violet shadows


def _airy(sc, V, T, k):
    """Cards of loose stalks (materials with `airy`) take light but keep none away: as whole cards they lay like boards on the bale of straw and left hard black wedges on it. In the scene they shrink to
    points far below, so that every other triangle keeps its number."""
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh
    sc.T = sc.T.copy(); sc.T[k] = np.array((0, 0, -900.), np.float32); sc.sc = rtcore_scene.EmbreeScene(); sc.mesh = TriangleMesh(sc.sc, sc.T)


def bake_many(ms, look, size=1024, height=None, gap=40.0, **kw):
    """Several small props in ONE picture (they share a material, so the game can draw them together). ms: meshes standing at the
    origin. → list of baked meshes. They do not shade each other."""
    off = np.array([(i * gap, 0, 0) for i in range(len(ms))]); j = Mesh.join([_shift(m, o) for m, o in zip(ms, off)], ms[0].name + '_set'); j.names = [m.name for m in ms]; j.kinds = [m.extras.get('kind') for m in ms]; j.lights = [(tuple(np.add(l[0], o)), tuple(np.add(l[1], o)), *l[2:]) for m, o in zip(ms, off) for l in getattr(m, 'lights', ())]; lo = np.min([m.V.min(0) for m in ms], 0); hi = np.max([m.V.max(0) for m in ms], 0); box = object.__new__(Mesh); box.V = np.array([lo, hi]); part = j.part; j.off = off[part]; d = bake(j, look, size, height, cams=kw.pop('cams', None) if 'cams' in kw else eyes(box), parts=off[part], local=True, **kw); out = []
    for i, m in enumerate(ms):
        k = d.part == i
        if not k.any(): raise RuntimeError(f'{m.name}: nothing visible')
        q = object.__new__(Mesh); q.__dict__.update(d.__dict__); q.keep(k); q.at = d.at[k]; q.uvt = d.uvt[k]; q.part = d.part[k]; q.name = m.name; q.extras = m.extras; used = np.unique(q.tri); q.V = d.V - off[i]; q.box = m.V.min(0), m.V.max(0); q.atlas = d.name; q.anim = d.anim if m.anim is not None else None; out.append(q); del used
    return out


def own_side(eye, wo, P, N):
    """The point from which the light mirrored at P (normals N, rounded) is seen, as an offset to the mean of `eye`. What the one eye sees well keeps its reflections; faces that look away from it
    (the map turns the model round, or puts it on the other side of the street) get an eye in front of them, otherwise they would show the full mirror of the sky, pale and blotchy."""
    e = np.asarray(eye, np.float32).mean(0); v = e + wo - P; v /= np.linalg.norm(v, axis=1, keepdims=True); w = step01((v * N).sum(1), 0., .25)[:, None]
    h = np.column_stack([N[:, :2] / np.maximum(np.linalg.norm(N[:, :2], axis=1, keepdims=True), 1e-3) * 14., np.full(len(N), 4.)]); h /= np.linalg.norm(h, axis=1, keepdims=True)
    v = w * v + (1 - w) * h; return (v / np.linalg.norm(v, axis=1, keepdims=True) * 15. + P - e).astype(np.float32)


def _shift(m, o): q = object.__new__(Mesh); q.__dict__.update(m.__dict__); q.V = m.V + o; return q


def _relief(g, n, N):
    """Light on the bumpy normal n compared with the smooth one N, for each colour (directional light map, see trace._toward)."""
    g = g.reshape(-1, 3, 3); a, b = np.einsum('ijk,ik->ij', g, n), np.einsum('ijk,ik->ij', g, N); return np.clip(np.clip(a, 0, None) / np.maximum(b, 1e-5), 0.25, 2.2) * (1 - 0.30 * (1 - np.clip((n * N).sum(1), 0, 1)))[:, None]


def step01(a, lo, hi): x = np.clip((a - lo) / (hi - lo), 0, 1); return x * x * (3 - 2 * x)


def _edges(sc, q, seed, reach=0.045, n=5):
    """1 near outer edges of solid parts: rays from just below the surface hit another side at once."""
    P, NG = q.P, q.NG

    def f(c, i):
        from trace import cosine
        r = np.random.default_rng(seed * 100 + i); p = P[c] - NG[c] * 0.004; g = -NG[c]; m = len(p); o = np.zeros(m, np.float32); a, b = r.random(m), r.random(m)
        for k in range(n): h, t = sc.hit(p, cosine(g, (k + a) / n, (b + k * .618) % 1)); o += np.where(h >= 0, np.clip(1 - t / reach, 0, 1), 0)
        return (o / n,)
    return fork(f, len(P), 60000)[0]


def _mend(img, ok, cover):
    from scipy import ndimage as nd
    if not ok.any(): return img
    iy, ix = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True); r = img.copy(); k = cover & ~ok; r[k] = img[iy[k], ix[k]]; return r


# ---------------------------------------------------------------------------------------------------- files and pictures
def save_kit(path, ms, quality=88):
    """Writes baked models into one GLB: one node per model, name = m.name; userData: w, h, d (metres), px (pixels per metre) and m.extras."""
    if os.environ.get('BAKE_SEEN') == 'skin': return
    g = G.Glb(); mats = {}
    for m in ms:
        V = m.V[m.tri]; an = None if m.anim is None else np.column_stack([m.anim[m.tri].reshape(-1, 3), np.ones(len(m.tri) * 3)]); f, tri = G.weld(V, m.uvt, m.tri, an); lo, hi = getattr(m, 'box', (m.V.min(0), m.V.max(0))); key = getattr(m, 'atlas', m.name); x = dict(w=round(float(hi[0] - lo[0]), 2), h=round(float(hi[2]), 2), d=round(float(hi[1] - lo[1]), 2), x0=round(float(lo[0]), 2), px=round(float(m.dens), 1), **m.extras)
        if key not in mats: mats[key] = g.material(('BA_' if m.cut else 'BK_') + key, g.picture(key, m.rgba, quality), m.cut, m.cut)
        g.mesh(m.name, V.reshape(-1, 3)[f], m.uvt.reshape(-1, 2)[f], tri, mats[key], x, None if an is None else an[f])
    n = g.save(path); print(f'{os.path.relpath(path, ROOT)}: {len(ms)} models, {sum(len(m.tri) for m in ms)} tris, {len(mats)} pictures, {n / 1024:.0f} KB', flush=True)


class View:
    """A camera. eye, at in builder axes; fov vertical degrees."""
    def __init__(s, eye, at, fov=40, size=(960, 600)): s.eye = np.asarray(eye, float); f = np.asarray(at, float) - s.eye; s.f = f / np.linalg.norm(f); r = np.cross(s.f, (0, 0, 1.0)); s.r = r / np.linalg.norm(r); s.u = np.cross(s.r, s.f); s.k = math.tan(math.radians(fov) / 2); s.size = size
    def rays(s, x, y): w, h = s.size; a = ((x / w) * 2 - 1) * s.k * w / h; b = (1 - (y / h) * 2) * s.k; d = s.f + a[:, None] * s.r + b[:, None] * s.u; return (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)


def shoot(ms, view, aa=3, bg=None, tint=None, places=None):
    """Picture of baked models as the game shows them (no light, only their pictures). places: (index, x, y, z[, flip[, tint]]) copies.
    → display colours (h, w, 4), alpha 0 where nothing is hit, and the distance."""
    T, A, I, S, col = [], [], [], [], []
    for p in (places or [(i, 0, 0, 0) for i in range(len(ms))]):
        m = ms[p[0]]; V = m.V[m.tri].astype(np.float32); fl = len(p) > 4 and p[4]; V = V * np.array([-1, 1, 1], np.float32) if fl else V; T.append(V + np.array(p[1:4], np.float32)); A.append(m.at.astype(np.float32)); I.append(np.full(len(V), p[0])); S.append(np.full(len(V), len(col))); col.append(np.ones(3) if len(p) < 6 or p[5] is None else np.array(p[5]))
    T = np.concatenate(T); A = np.concatenate(A); I = np.concatenate(I); S = np.concatenate(S); col = np.array(col, np.float32); sc = Scene(T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), np.zeros((len(T), 3))); w, h = view.size; yy, xx = np.mgrid[0:h, 0:w]; xx, yy = xx.ravel(), yy.ravel(); lod = [1.0] * len(ms)

    def f(c, i):
        o = np.zeros((c.stop - c.start, 4), np.float32); dist = np.zeros(c.stop - c.start, np.float32)
        for k in range(aa * aa):
            d = view.rays(xx[c] + ((k % aa) + .5) / aa, yy[c] + ((k // aa) + .5) / aa); org = np.broadcast_to(view.eye.astype(np.float32), d.shape).copy(); live = np.arange(len(d)); dr = d
            for _ in range(5):
                q = sc.sc.run(org, dr, output=1); hit = q['primID'] >= 0
                if not hit.any(): break
                hh = np.nonzero(hit)[0]; t = q['primID'][hh]; u, v = q['u'][hh], q['v'][hh]; at = A[t, 0] * (1 - u - v)[:, None] + A[t, 1] * u[:, None] + A[t, 2] * v[:, None]; cc = np.zeros((len(hh), 4), np.float32); front = (sc.N[t] * dr[hh]).sum(1) < 0
                for j in np.unique(I[t]): z = np.nonzero(I[t] == j)[0]; cc[z] = _bil(ms[j].rgba, at[z])
                solid = np.array([not m.cut for m in ms])[I[t]]; a = np.where(solid, front.astype(np.float32), (cc[:, 3] > 0.5)); pm = np.where(solid, np.clip((1 - cc[:, 3]) * 2, 0, 1), 0)[:, None]; cc[:, :3] *= 1 + (col[S[t]] - 1) * pm; g = a > 0.5; o[live[hh[g]], :3] += cc[g, :3]; o[live[hh[g]], 3] += 1
                if k == 0: dist[live[hh[g]]] = np.linalg.norm(org[hh[g]] + dr[hh[g]] * q['tfar'][hh[g]][:, None] - view.eye, axis=1)
                p = hh[~g]
                if not len(p): break
                org = org[p] + dr[p] * (q['tfar'][p][:, None] + 1e-3); dr = dr[p]; live = live[p]
        n = o[:, 3:4]; o[:, :3] /= np.maximum(n, 1); o[:, 3] /= aa * aa; return o, dist
    o, dist = fork(f, w * h, 60000); o = o.reshape(h, w, 4)
    if bg is not None: b = np.asarray(bg, np.float32) if not isinstance(bg, str) else np.array([int(bg[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32); o = np.dstack([o[..., :3] * o[..., 3:] + b * (1 - o[..., 3:]), np.ones((h, w))])
    return o, dist.reshape(h, w)


def _bil(im, p):
    h, w = im.shape[:2]; x, y = p[:, 0] - .5, p[:, 1] - .5; i, j = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = (x - i)[:, None], (y - j)[:, None]; i0, i1, j0, j1 = np.clip(i, 0, w - 1), np.clip(i + 1, 0, w - 1), np.clip(j, 0, h - 1), np.clip(j + 1, 0, h - 1); return (im[j0, i0] * (1 - fx) + im[j0, i1] * fx) * (1 - fy) + (im[j1, i0] * (1 - fx) + im[j1, i1] * fx) * fy


def show(ms, path, eye=(-3.4, -16.5, 6.4), at=(2.6, 0, 5.2), fov=42, size=(720, 900), bg='#a9c8ea', places=None, aa=3):
    from PIL import Image
    o, _ = shoot(ms, View(eye, at, fov, size), aa, bg, None, places); Image.fromarray((np.clip(o[..., :3], 0, 1) * 255).astype(np.uint8)).save(path); print('picture', path, flush=True)


def rounded_faces(m, t, b, P, N, NG):
    """Points of flat faces that stand for a round shape (smooth corner normals, bulging outwards) → points on that round shape and the
    normals to test light directions with. (After J. Hanika, "Hacking the shadow terminator".) t, b: triangle and corner weights per point."""
    T = m.V[m.tri]; cn = m.cn; c = T.mean(1); bulge = np.einsum('ijk,ijk->i', c[:, None] - T, cn) / 3; k = (bulge < -1e-5)[t]; P2, NG2 = P.copy(), NG.copy()
    if not k.any(): return P, NG
    q, w = P[k], b[k]; o = np.zeros_like(q)
    for j in range(3): nj = cn[t[k], j].astype(np.float32); h = np.minimum(0, ((q - T[t[k], j]) * nj).sum(1)); o -= (w[:, j] * h)[:, None] * nj
    P2[k] = q + o; NG2[k] = N[k]; return P2.astype(np.float32), NG2.astype(np.float32)
