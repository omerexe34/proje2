"""Puts one rider's head into assets/models/face_<rider>.glb: Skin (triangles in the order face and neck, ears, scalp), Eyes (balls, pockets, teeth, inside of the mouth), HairWorn (lashes, beard, what shows under a helmet),
HairFull (only without a helmet). Axes of the game (x forwards, y up, z to his right), metres, origin = headCenter of the rider. Shares of the bones: _bone, _share with the names in extras.bones; moods as morph targets blink, joy, effort.
"""
import io, json, os, struct, sys
import numpy as np
from scipy.spatial import cKDTree
import human as H, marks as K, rider_hair as R
from rider_face import relief, WHO, person, skin, eye
nrm, step = K.nrm, K.step
SIZE, EYES = .935, np.array([64., 4., 0.])                     # size against life (the helmets are made for it) and place of the middle between the eyes, mm from headCenter
BONES = ['head', 'neck', 'eyeL', 'eyeR', 'tail1', 'tail2', 'tail3', 'tail4', 'chest']
NY = [-222, -200, -180, -160, -140, -120, -100, -80]            # neck of the bodies (tools/blender/rider_a_body.py): front, back, half width at these heights
NECK = dict(kaan=([1, 5, 12, 19, 26, 32, 37, 39], [-129, -119, -112, -104, -96, -88, -80, -73], [74, 63, 60, 59, 58, 58, 57, 57]), defne=([2, 1, 6, 13, 21, 27, 32, 36], [-126, -116, -107, -100, -92, -84, -76, -69], [84, 63, 56, 55, 54, 53, 53, 52]),
            baran=([8, 13, 21, 28, 35, 40, 44, 47], [-137, -127, -121, -113, -104, -96, -88, -82], [75, 69, 67, 66, 65, 65, 64, 64]), deniz=([4, -1, 3, 10, 17, 24, 30, 33], [-120, -112, -103, -96, -88, -80, -72, -65], [85, 62, 53, 51, 50, 50, 49, 49]))
# Lowest skin of the source and edge of the collar (rider_<name>.glb) every 15 degrees from the throat to the nape
RIM = dict(kaan=[-184, -181, -176, -171, -164, -154, -142, -134, -134, -138, -143, -144, -145], defne=[-158, -157, -156, -154, -148, -141, -134, -130, -128, -130, -135, -136, -137],
           baran=[-191, -188, -184, -178, -170, -160, -146, -135, -133, -138, -144, -146, -147], deniz=[-170, -167, -163, -158, -152, -143, -132, -126, -125, -129, -133, -135, -136])
COLLAR = dict(kaan=[-214, -207, -201, -193, -178, -154, -139, -128, -121, -117, -116, -117, -120], defne=[-204, -197, -191, -184, -171, -152, -137, -127, -119, -115, -114, -116, -118],
              baran=[-219, -210, -206, -196, -175, -154, -138, -126, -119, -112, -111, -113, -116], deniz=[-201, -194, -189, -183, -172, -153, -139, -129, -123, -120, -119, -121, -123])
TAIL = [(-120.5, -100.9), (-145.6, -201.7), (-192.4, -289.9), (-196.9, -378.6)]                 # joints of Defne's braid


def moods(w):
    own = w['mood']; return dict(blink={**own, 'closed': 1.02}, joy={'grin': .72, 'closed': .06, 'brows_up': .25}, effort={'effort': .85, 'closed': .12})


def ring(who, y, a):
    """Point of the neck of the body at height y in direction a (0 = front, towards his right)."""
    f, b, s = (np.interp(y, NY, q) for q in NECK[who]); m = (f + b) / 2; return m, 1 / np.sqrt((np.cos(a) / ((f - b) / 2)) ** 2 + (np.sin(a) / s) ** 2)


def angle(who, X): m, _ = ring(who, X[:, 1], 0); return np.degrees(np.abs(np.arctan2(X[:, 2], X[:, 0] - m)))
def axes(h): k = h.marks(); mid = (k['eye_l'] + k['eye_r']) / 2; return lambda v: H.game(np.asarray(v) - mid) * 1000 * SIZE + EYES


def warp(who, X):
    """The neck of the source → the neck of this body. In front the source ends up to 46 mm above the collar: there the throat is drawn down into it, so that all skin one sees has a picture of its own."""
    a = angle(who, X); rim, to = (np.interp(a, np.arange(0, 181, 15), q) for q in (RIM[who], COLLAR[who])); t = np.clip((rim + 58 - X[:, 1]) / 58, 0, 1.1); X = X.copy(); X[:, 1] -= np.maximum(rim - to + 8, 0) * t * t * (1.5 - .5 * t)
    y = X[:, 1]; k = step(-112, -152, y + .22 * np.clip(-X[:, 0], -40, 60)); m, _ = ring(who, y, 0); a = np.arctan2(X[:, 2], X[:, 0] - m); r = np.hypot(X[:, 2], X[:, 0] - m); _, q = ring(who, y, a); k = np.maximum(k, step(-70, -106, y) * step(.95, 1.45, np.abs(a)) * step(-6, 2, r - q)); r2 = r * (1 - k) + q * k;      # beside and behind the throat the source runs out to the shoulders earlier: that would come through the collar
    Y = X.copy(); Y[:, 0] = m + np.cos(a) * r2; Y[:, 2] = np.sin(a) * r2; return Y


def share(X, neck=True):
    B, W = np.zeros((len(X), 4), np.uint8), np.zeros((len(X), 4)); y = X[:, 1]; k = step(-80, -172, y) if neck else np.zeros(len(X)); c = .60 * step(-160, -222, y) if neck else np.zeros(len(X)); B[:, 1] = 1; B[:, 2] = 8; W[:, 0], W[:, 1], W[:, 2] = 1 - k, k - np.minimum(c, k), np.minimum(c, k); return B, W


def hold(who, X, B, W):
    """Where the skin goes into the collar it moves with the collar: the weights of the cloth next to it. (When the head was thrown back in a flip the throat came out through the edge of the collar in a ragged line.)"""
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'blender'))
    from rider_a_round import File
    f = File(f'assets/models/rider_{who}.glb'); J = f.j['nodes']; up = {c: i for i, n in enumerate(J) for c in n.get('children', [])}; i = next(k for k, n in enumerate(J) if n.get('name') == 'headCenter'); hc = np.zeros(3); P, S = [], []
    while i is not None: hc = hc + np.array(J[i].get('translation', (0, 0, 0)), float); i = up.get(i)
    for n in J:
        if 'mesh' not in n or n['name'] != 'Body': continue
        names = [J[k]['name'] for k in f.j['skins'][n['skin']]['joints']]; col = np.array([0 if q == 'head' else 1 if q == 'neck' else 2 for q in names])
        for p in f.j['meshes'][n['mesh']]['primitives']:
            a = p['attributes']; x = (f.get(a['POSITION']).astype(float) - hc) * 1000; w = f.get(a['WEIGHTS_0']).astype(float); w = w / np.maximum(w.sum(1, keepdims=True), 1e-9); t = np.zeros((len(x), 3)); j = col[f.get(a['JOINTS_0']).astype(int)]; [np.add.at(t, (np.arange(len(x)), j[:, q]), w[:, q]) for q in range(4)]; P.append(x); S.append(t)
    P, S = np.concatenate(P), np.concatenate(S); d, i = cKDTree(P).query(X, 5); v = 1 / np.maximum(d, 1.5) ** 2; t = (S[i] * v[..., None]).sum(1) / v.sum(1)[:, None]; edge = np.interp(angle(who, X), np.arange(0, 181, 15), COLLAR[who]); k = (step(edge + 30, edge + 6, X[:, 1]) * step(26, 14, d[:, 0]))[:, None]
    W = W.copy(); W[:, :3] = W[:, :3] * (1 - k) + t * k; return B, W


def normals(X, F):
    n = np.zeros_like(X); g = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); [np.add.at(n, F[:, i], g) for i in range(3)]; return nrm(n)


def along(X, uv, F):
    """Direction of the strands on strips: where the picture runs downwards."""
    a, b, c = (X[F[:, i]] for i in range(3)); u, v, w = (uv[F[:, i]] for i in range(3)); e, f, p, q = b - a, c - a, v - u, w - u; d = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]; t = (f * p[:, :1] - e * q[:, :1]) * np.sign(d)[:, None]; o = np.zeros_like(X); [np.add.at(o, F[:, i], t) for i in range(3)]; return nrm(o + 1e-9)


def braid(rng):
    """Defne's braid: three strands round a line from the nape over the joints of the tail, tied at the end. → X mm, normals, uv, brightness, triangles, shares"""
    from scipy.interpolate import CubicSpline
    P = np.array([(-57, -51), (-82, -69), (-107, -96), (-128, -136)] + TAIL[1:] + [(-199, -430)], float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; f = CubicSpline(s, P); end = s[-1]; joints = np.array([np.hypot(*(np.array(TAIL[0]) - P[2])) * 0 + s[2] + 12, s[4], s[5], s[6]]); n, sides = 74, 7; t = np.linspace(0, 1, n); L = t * (end - 26); c = f(L); g = f(L, 1); g /= np.linalg.norm(g, axis=1, keepdims=True); c3 = np.stack([c[:, 0], c[:, 1], np.zeros(n)], 1); T = np.stack([g[:, 0], g[:, 1], np.zeros(n)], 1); Z = np.tile([0, 0, 1.], (n, 1)); U = np.cross(Z, T)
    fat = np.interp(t, [0, .03, .08, .30, .8, 1], [.62, .84, 1.0, 1.0, .72, .50]); V, N, UV, C, F, o = [], [], [], [], [], 0; turns = 5.6
    for q in range(3):
        a = 2 * np.pi * (turns * t + q / 3); mid = c3 + Z * (np.sin(a) * 9.2 * fat)[:, None] + U * (np.sin(2 * a) * 5.0 * fat)[:, None]; d = nrm(np.gradient(mid, axis=0)); x = nrm(np.cross(d, U)); y = np.cross(x, d); w = np.linspace(0, 2 * np.pi, sides + 1); rx, ry = 8.8 * fat, 6.6 * fat
        dirn = x[:, None] * np.cos(w)[None, :, None] + y[:, None] * np.sin(w)[None, :, None]; V.append((mid[:, None] + x[:, None] * (np.cos(w)[None] * rx[:, None])[:, :, None] + y[:, None] * (np.sin(w)[None] * ry[:, None])[:, :, None]).reshape(-1, 3)); N.append(dirn.reshape(-1, 3)); k = np.abs((turns * t * 1.4 + q * .31) % 1 * 2 - 1); u0, v0, u1, v1 = R.CELL[0]; uv = np.stack(np.broadcast_arrays(u0 + (u1 - u0) * (.12 + .76 * (np.abs(w / np.pi - 1)))[None], (v0 + (v1 - v0) * (.08 + .40 * k))[:, None]), 2); UV.append(uv.reshape(-1, 2))
        deep = np.clip(.62 + .55 * ((V[-1].reshape(n, -1, 3) - c3[:, None]) * dirn).sum(2) / (15 * fat[:, None]), .3, 1.15); C.append((deep * (1.05 + .1 * np.sin(a))[:, None]).reshape(-1)); i = np.arange(n * (sides + 1)).reshape(n, -1) + o; F += [np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], 2).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], 2).reshape(-1, 3)]; o += n * (sides + 1)
    V, N, UV, C, F = np.concatenate(V), np.concatenate(N), np.concatenate(UV), np.concatenate(C), np.concatenate(F); g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); F = F if (g * N[F[:, 0]]).sum() > 0 else F[:, ::-1]
    # tie and tuft
    e = f(end - 26); td = f(end - 26, 1); td = np.array([*(td / np.linalg.norm(td)), 0]); at = np.array([*e, 0]); side = np.array([0, 0, 1.]); u = np.cross(side, td); k = 26; a = rng.uniform(0, 2 * np.pi, k); m = 5; tt = np.linspace(0, 1, m); foot = at + (side * np.cos(a)[:, None] + u * np.sin(a)[:, None]) * 3.5; way = nrm(td + (side * np.cos(a)[:, None] + u * np.sin(a)[:, None]) * .16 + rng.normal(0, .06, (k, 3))); LL = rng.uniform(34, 52, k); A = foot[:, None] + way[:, None] * (LL[:, None] * tt[None])[:, :, None]; W = nrm(np.cross(way, nrm(foot - at))); hw = (4.6 * np.interp(tt, [0, .5, 1], [.7, 1, .8]))[None, :, None]; vv = np.stack([A - W[:, None] * hw, A + W[:, None] * hw], 2); nn = np.broadcast_to(nrm(foot - at)[:, None, None], vv.shape); ce = np.array(R.CELL)[rng.choice([2, 3], k)]; uv = np.stack([np.stack([np.repeat(ce[:, 0:1], m, 1), ce[:, 1:2] + (ce[:, 3:4] - ce[:, 1:2]) * (.25 + .75 * tt[None])], 2), np.stack([np.repeat(ce[:, 2:3], m, 1), ce[:, 1:2] + (ce[:, 3:4] - ce[:, 1:2]) * (.25 + .75 * tt[None])], 2)], 2); q = np.arange(k * m * 2).reshape(k, m, 2) + len(V); f2 = np.stack([q[:, :-1, 0], q[:, :-1, 1], q[:, 1:, 1], q[:, :-1, 0], q[:, 1:, 1], q[:, 1:, 0]], -1).reshape(-1, 3)
    X = np.concatenate([V, vv.reshape(-1, 3)]); N = np.concatenate([N, nn.reshape(-1, 3)]); UV = np.concatenate([UV, uv.reshape(-1, 2)]); C = np.concatenate([C, np.repeat(rng.uniform(.8, 1.2, k), m * 2)]); F = np.concatenate([F, f2]); along = np.linspace(0, end, 400); pl = f(along); _, j = cKDTree(pl).query(X[:, :2]); L = along[j]
    B, S = np.zeros((len(X), 4), np.uint8), np.zeros((len(X), 4)); i = np.clip(np.searchsorted(joints, L), 0, 3); a0 = np.where(i > 0, joints[np.maximum(i - 1, 0)], s[1]); k = np.clip((L - a0) / np.maximum(joints[i] - a0, 1), 0, 1); k = np.where(L >= joints[3], 1, k); k = k * k * (3 - 2 * k); B[:, 0] = np.where(i > 0, 3 + i, 0); B[:, 1] = 4 + i; S[:, 0], S[:, 1] = 1 - k, k; return X, N, UV, C, F, B, S


class Glb:
    def __init__(s): s.j = dict(asset=dict(version='2.0', generator='Dik Inis tools/human/rider_face_glb.py'), extensionsUsed=['EXT_texture_webp', 'KHR_mesh_quantization'], extensionsRequired=['KHR_mesh_quantization'], buffers=[{}], bufferViews=[], accessors=[], images=[], textures=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], materials=[], meshes=[], nodes=[], scenes=[], scene=0); s.b = bytearray()
    def raw(s, b, **k): s.b += b'\0' * (-len(s.b) % 4); s.j['bufferViews'].append(dict(buffer=0, byteOffset=len(s.b), byteLength=len(b), **k)); s.b += b; return len(s.j['bufferViews']) - 1
    def acc(s, a, norm=False, index=False, box=0, three=False):
        t = {'float32': 5126, 'uint32': 5125, 'uint16': 5123, 'int16': 5122, 'uint8': 5121, 'int8': 5120}[str(a.dtype)]; n = 1 if a.ndim == 1 else 3 if box == 3 or three else a.shape[1]; k = {} if index or n * a.itemsize % 4 == 0 else dict(byteStride=a.shape[1] * a.itemsize); q = dict(bufferView=s.raw(a.tobytes(), target=34963 if index else 34962, **k), componentType=t, count=len(a), type={1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4'}[n])
        if norm: q['normalized'] = True
        if box: q.update(min=[int(x) for x in a[:, :3].min(0)], max=[int(x) for x in a[:, :3].max(0)])
        s.j['accessors'].append(q); return len(s.j['accessors']) - 1
    def tex(s, im, name, q=88):
        from PIL import Image
        f = io.BytesIO(); Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)).save(f, 'WEBP', quality=q, method=6, alpha_quality=88, exact=False); s.j['images'].append(dict(bufferView=s.raw(f.getvalue()), mimeType='image/webp', name=name)); s.j['textures'].append(dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=len(s.j['images']) - 1)))); print('  ', name, im.shape, len(f.getvalue()) // 1024, 'KB', flush=True); return dict(index=len(s.j['textures']) - 1)
    def sparse(s, d):
        """Shifts of a mood: only the points that move are written."""
        i = np.nonzero(np.abs(d).max(1) > 0)[0]
        if len(i) == 0: i = np.array([0])
        if len(i) > .7 * len(d): return s.acc(np.pad(d, ((0, 0), (0, 1))), norm=True, box=3)
        v = d[i]; s.j['accessors'].append(dict(componentType=5122, count=len(d), type='VEC3', normalized=True, min=[int(x) for x in np.minimum(v.min(0), 0)], max=[int(x) for x in np.maximum(v.max(0), 0)], sparse=dict(count=len(i), indices=dict(bufferView=s.raw(i.astype(np.uint16).tobytes()), componentType=5123), values=dict(bufferView=s.raw(v.tobytes()))))); return len(s.j['accessors']) - 1
    def mesh(s, name, mat, X, N, UV, F, B, W, C=None, morph=None, T=None, **extras):
        """X in mm. Points as 16-bit numbers round the middle of the mesh (KHR_mesh_quantization)."""
        mid = (X.min(0) + X.max(0)) / 2; size = float(np.abs(X - mid).max()); q16 = lambda x: np.clip(np.round(x / size * 32767), -32767, 32767).astype(np.int16); pad = lambda x: np.pad(x, ((0, 0), (0, 1)))
        w = np.round(W / np.maximum(W.sum(1, keepdims=True), 1e-9) * 255).astype(int); w[np.arange(len(w)), w.argmax(1)] += 255 - w.sum(1); a = dict(POSITION=s.acc(pad(q16(X - mid)), norm=True, box=3), NORMAL=s.acc(pad(np.round(N * 127).astype(np.int8)), norm=True, three=True), TEXCOORD_0=s.acc(np.round(np.clip(UV, 0, 1) * 65535).astype(np.uint16), norm=True), _BONE=s.acc(B.astype(np.uint8)), _SHARE=s.acc(w.astype(np.uint8), norm=True))
        if T is not None: a['_FLOW'] = s.acc(pad(np.round(nrm(T) * 127).astype(np.int8)), norm=True, three=True)
        if C is not None: a['COLOR_0'] = s.acc(np.round(np.concatenate([np.repeat(np.clip(C, 0, 1.6)[:, None] / 1.6, 3, 1), np.ones((len(C), 1))], 1) * 255).astype(np.uint8), norm=True)
        p = dict(attributes=a, indices=s.acc(F.astype(np.uint32 if len(X) > 65535 else np.uint16).ravel(), index=True), material=mat); m = dict(name=name, primitives=[p])
        if morph: p['targets'] = [dict(POSITION=s.sparse(np.where(np.abs(d).max(1, keepdims=True) > .04, q16(d), 0).astype(np.int16))) for d in morph.values()]; m['extras'] = dict(targetNames=list(morph)); m['weights'] = [0.] * len(morph)
        s.j['meshes'].append(m); s.j['nodes'].append(dict(name=name, mesh=len(s.j['meshes']) - 1, translation=[round(float(x) / 1000, 7) for x in mid], scale=[size / 1000] * 3, extras=extras)); print('  ', name, len(X), 'points', len(F), 'triangles', flush=True)
    def save(s, path, **extras):
        s.j['scenes'] = [dict(nodes=list(range(len(s.j['nodes']))), extras=extras)]; s.b += b'\0' * (-len(s.b) % 4); s.j['buffers'][0]['byteLength'] = len(s.b); t = json.dumps(s.j, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4); open(path, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(t) + len(s.b)) + struct.pack('<I4s', len(t), b'JSON') + t + struct.pack('<I4s', len(s.b), b'BIN\0') + bytes(s.b)); print('wrote', path, os.path.getsize(path) // 1024, 'KB', flush=True)


def half(im): return (im[::2, ::2] + im[1::2, ::2] + im[::2, 1::2] + im[1::2, 1::2]) / 4


def make(who, S=2048, tris=6600):
    import paint as Q
    print(who, flush=True); w = WHO[who]; h = person(who); mk = h.marks(); G = axes(h); shp = {k: h.shapes(**m) for k, m in moods(w).items()}; shp['blink'] = shp['blink'] + h.points - h.shapes(**w['mood']); g = Glb(); rng = np.random.default_rng(w['seed'] + 60)
    # skin
    fine = H.part('head', 1).shaped(h.points); m = fine.reduce(tris, K.keep(fine) + .15 * K.masks(fine)['ears'], also=[shp['blink'], shp['joy']]); v, n, uv, F, src = m.split(); c = m.canon[src] * 1000; mw = K.masks(m); e = mw['hair_edge'][src]; ear = mw['ears'][src]; nn = fine.normals(); _, j = cKDTree(fine.v).query(v); n = H.game(nn[j]); X0 = G(v); X = warp(who, X0); morph = {k: (H.game(m.at(p)[src] - v) * 1000 * SIZE) for k, p in shp.items()}
    k = step(-100, -125, X[:, 1])[:, None]; _, a, inv = np.unique(np.round(X * 20).astype(int), axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); n = nrm(n * (1 - k) + normals(X[a], inv[F])[inv] * k)
    X = X + n * (1, .3, 1) * relief(who, X, lambda k: G(mk[k]))[1][:, None]                       # muscles and larynx also change the outline; their light comes from the normal picture alone (n stays that of the smooth neck)
    kind = np.where(ear[F].max(1) > .5, 1, np.where((e[F].min(1) > 5) & (c[F][:, :, 1].min(1) > 738), 2, 0)); q = np.argsort(kind, kind='stable'); F = F[q]; count = [int((kind == i).sum()) * 3 for i in range(3)]
    E = np.sort(np.concatenate([inv[F][:, [0, 1]], inv[F][:, [1, 2]], inv[F][:, [2, 0]]]), 1); D = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); _, i0, cnt = np.unique(E, axis=0, return_index=True, return_counts=True); rim = D[i0[cnt == 1]]; rim = rim[(X[rim][:, :, 1] < -95).all(1)]                          # open lower edge → down into the collar
    ids = np.unique(rim); new = {i: k for k, i in enumerate(ids)}; add, tr, base = [X], [], len(X); last = {i: i for i in ids}; ang = np.arctan2(X[ids, 2], X[ids, 0] - ring(who, X[ids, 1], 0)[0])
    for q_ in (.5, 1.):
        y = X[ids, 1] * (1 - q_) + -226 * q_; mm, rr = ring(who, y, ang); P = np.stack([mm + np.cos(ang) * rr, y, np.sin(ang) * rr], 1); now = {i: base + k for i, k in new.items()}; base += len(ids); add.append(P); tr += [(last[b], last[a_], now[a_]) for a_, b in rim] + [(last[b], now[a_], now[b]) for a_, b in rim]; last = now
    X = np.concatenate(add); rn = np.stack([np.cos(ang), np.zeros(len(ids)), np.sin(ang)], 1); n = np.concatenate([n, rn, rn]); uv = np.concatenate([uv, uv[ids], uv[ids]]); morph = {k: np.concatenate([d, np.zeros((2 * len(ids), 3))]) for k, d in morph.items()}; tr = np.array(tr); F = np.concatenate([F[:count[0] // 3], tr, F[count[0] // 3:]]); count[0] += len(tr) * 3
    s = skin(who, S); r = s['raster']; B, W = hold(who, X, *share(X)); uvd = uv * (1, -1) + (0, 1); T = 1024; small = lambda im: half(im) if S > T else im
    orm = np.stack([np.clip(small(s['occlusion']), 0, 1), small(s['rough']), small(s['bare'])], 2)
    nm = Q.normal_map('head', small(s['height']) if S > T else s['height'], 1.6, SIZE)
    g.j['materials'] = [dict(name='M_Face', pbrMetallicRoughness=dict(baseColorTexture=g.tex(s['color'], who + '_skin', 81), metallicRoughnessTexture=g.tex(orm, who + '_orm', 80), metallicFactor=0., roughnessFactor=1.), normalTexture=g.tex(nm, who + '_normal', 84)), None, None]; g.j['materials'][0]['occlusionTexture'] = dict(index=g.j['materials'][0]['pbrMetallicRoughness']['metallicRoughnessTexture']['index'])
    g.mesh('Skin', 0, X, n, uvd, F, B, W, morph=morph, groups=count)
    # eyes, mouth
    ey = eye(who, 512); te = Q.teeth(256)['color'] * .93; fl = {k: Q.flesh(h, k, 256)['color'] for k in ('mouth', 'tongue', 'sockets')}; at = np.zeros((512, 1024, 3), np.float32); at[:, :512] = ey; at[:256, 512:768] = te; at[:256, 768:] = fl['mouth']; at[256:, 512:768] = fl['tongue']; at[256:, 768:] = np.array([.46, .34, .32]);      # pockets behind the lids: beside the ball one sees the white run on into the corner, in the shade
    place = dict(eye_l=(0, 0, .5, 1), eye_r=(0, 0, .5, 1), teeth=(.5, 0, .25, .5), mouth=(.75, 0, .25, .5), tongue=(.5, .5, .25, .5), sockets=(.75, .5, .25, .5)); L = []
    for k, (u0, v0, du, dv) in place.items():
        p = H.part(k, 1 if k.startswith('eye') else 0).shaped(h.points); v, n, uv, f, src = p.split(); X = G(v); d = {q: H.game(p.at(z)[src] - v) * 1000 * SIZE * (0 if k.startswith('eye') else 1) for q, z in shp.items()}; B, W = share(X, False)
        if k.startswith('eye'): B[:, 0] = 2 if k == 'eye_l' else 3
        u = uv * (1, -1) + (0, 1); u = np.clip(u, .004, .996) * (du, dv) + (u0, v0); L.append((X, H.game(n), u, f, B, W, d))
    o = np.cumsum([0] + [len(q[0]) for q in L]); g.j['materials'][1] = dict(name='M_Eye', pbrMetallicRoughness=dict(baseColorTexture=g.tex(at, who + '_eye', 90), metallicFactor=0., roughnessFactor=.16)); g.mesh('Eyes', 1, *(np.concatenate([q[i] for q in L]) for i in (0, 1, 2)), np.concatenate([q[3] + k for q, k in zip(L, o)]), np.concatenate([q[4] for q in L]), np.concatenate([q[5] for q in L]), morph={k: np.concatenate([q[6][k] for q in L]) for k in shp})
    # hair
    g.j['materials'][2] = dict(name='M_Hair', alphaMode='MASK', alphaCutoff=.4, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=g.tex(R.picture(who), who + '_hair', 82), metallicFactor=0., roughnessFactor=.55)); K2 = R.locks(who)
    def stuck(q): st = K.stick(q['foot'] / 1000); p = st.at(h.points); X = G(p); X = warp(who, X) + H.game(q['off']) * SIZE; B, W = share(X); return [X, H.game(q['n']), q['uv'], q['c'], q['F'], B, W, {k: H.game(st.at(z) - p) * 1000 * SIZE for k, z in shp.items()}, H.game(q['t'])]
    parts = [stuck(K2['worn'])] if K2['worn'] else []; la = H.part('lashes', 0)
    for nme, (u0, v0, u1, v1) in (('lash_up_l', R.LASH_UP), ('lash_up_r', R.LASH_UP)):      # (the lower ones are only painted: from a distance single hairs there look like dots)
        p = H.part(nme, 1).shaped(h.points); v, n, uv, f, src = p.split(); X = G(v); B, W = share(X, False); lo, hi = uv.min(0), uv.max(0); u = (uv - lo) / (hi - lo); u = np.stack([u0 + (u1 - u0) * u[:, 0], v1 + (v0 - v1) * u[:, 1]], 1); out = X - G(mk['eye_l' if nme.endswith('_l') else 'eye_r']); parts.append([X, nrm(out), u, np.ones(len(X)), f, B, W, {k: H.game(p.at(z)[src] - v) * 1000 * SIZE for k, z in shp.items()}])
    if who == 'defne': X, N, U, C, f, B, W = braid(rng); parts.append([X, N, U, C, f, B, W, {k: np.zeros_like(X) for k in shp}])
    def put(name, L, move=True, mat=2): o = np.cumsum([0] + [len(q[0]) for q in L]); g.mesh(name, mat, *(np.concatenate([q[i] for q in L]) for i in (0, 1, 2)), np.concatenate([q[4] + k for q, k in zip(L, o)]), np.concatenate([q[5] for q in L]), np.concatenate([q[6] for q in L]), C=np.concatenate([q[3] for q in L]), morph={k: np.concatenate([q[7][k] for q in L]) for k in shp} if move else None, T=np.concatenate([q[8] if len(q) > 8 else along(q[0], q[2], q[4]) for q in L]))
    ms, im = R.mass(who); g.j['materials'].append(dict(name='M_HairMass', alphaMode='MASK', alphaCutoff=.4, doubleSided=True, pbrMetallicRoughness=dict(baseColorTexture=g.tex(im, who + '_mass', 78), metallicFactor=0., roughnessFactor=.6)))
    put('HairWorn', parts); put('HairFull', [stuck(K2['full'])], False); put('HairMass', [stuck(ms)], False, 3); g.save(f'assets/models/face_{who}.glb', rider=who, bones=BONES, eyes=[[round(float(x) / 1000, 5) for x in G(mk[k])] for k in ('eye_l', 'eye_r')], tone=w['tone'])
