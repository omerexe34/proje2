"""Real people for the game: heads, faces, ears, necks, arms, hands, knees, feet, eyes, teeth, tongue and lashes of any sex, age and build, made from the public-domain
(CC0) base mesh of MakeHuman. Plain numpy and scipy (numba only for the reduction and the painter). README.md beside this file explains it with examples.

    import sys; sys.path.insert(0, 'tools/human'); import human as H
    h = H.Human('m', 24, muscle=.6, weight=.45, height=1.80, look=dict(nose_hump=.2, chin_width=.3), mood=dict(smile=.5))
    m = h.mesh('head', sub=1)                      # quads m.f, points m.v (metres), m.uv + m.fuv, m.normals()
    g = h.mesh('hand_l', sub=2, pose=dict(hand_l='grip'))

Axes: x = to the person's LEFT, y = up, z = forward, metres, soles on y = 0 (the same as glTF). `H.zup(v)` → Blender and our generators (x forward, y left, z up),
`H.game(v)` → axes of the game (x forward, y up, z right).
"""
import functools, json, math, os
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, identity, vstack as spstack

HERE = os.path.dirname(os.path.abspath(__file__))
_D = {}


def data():
    """The file human.npz, read once."""
    if not _D:
        z = np.load(os.path.join(HERE, 'human.npz')); d = {k: z[k] for k in z.files}
        d['P'] = d['P'].astype(np.float64); d['F'] = d['F'].astype(np.int64); d['FT'] = d['FT'].astype(np.int64); d['macro_base'] = d['macro_base'].astype(np.float32); d['N'] = len(d['P']); d['joint'] = {k[6:]: d['N'] - len(d['joints']) + i for i, k in enumerate(d['joints'].tolist())}
        d['tid'] = {k: i for i, k in enumerate(d['t_names'].tolist())}; d['parts'] = d['parts'].tolist(); d['bones'] = d['bones'].tolist(); d['bid'] = {b: i for i, b in enumerate(d['bones'])}
        W = np.zeros((d['N'], len(d['bones'])), np.float32); np.add.at(W, (np.arange(d['N'])[:, None], d['w_idx'].astype(int)), d['w_val'].astype(np.float32) / 255); d['W'] = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
        # signed names: a pair … decr / … incr is called without the ending ('nose-hump': +1 = more, -1 = less), every other pair by its direction ('mouth-angles-up': -1 = down)
        S, show = {}, []
        for a, b in json.loads(str(d['pairs'])).values():
            i, j = d['tid'].get(a, -1), d['tid'].get(b, -1)
            if b.endswith('-incr') or a.endswith('-decr'): k = (b or a).rsplit('-', 1)[0]; S[k] = (i, j); show.append(k)
            else: S[b], S[a] = (i, j), (j, i); show.append(b or a)
        S.pop('', None); used = {i for q in S.values() for i in q}; one = [k for k, i in d['tid'].items() if i not in used and ':' not in k]; S.update({k: (-1, d['tid'][k]) for k in one}); d['show'] = show + one
        d['signed'] = S; _D.update(d)
    return _D


def names():
    """All names that `look` understands. Those of two sides are listed without 'l-' and 'r-' (with 'l-' or 'r-' in front they work on one side only)."""
    return sorted({k[2:] if k[:2] in ('l-', 'r-') else k for k in data()['show'] if k})


def target(k):
    """[(number of the target, factor)] for the value +1 and for the value -1 of a name such as nose_hump, 'eye-scale', 'l-ear-wing', 'nose-hump-incr'."""
    d = data(); k = k.replace('_', '-'); S = d['signed']
    ks = [k] if k in S else [q for q in ('l-' + k, 'r-' + k) if q in S]
    if ks: return [S[q] for q in ks]
    ks = [k] if k in d['tid'] else [q for q in ('l-' + k, 'r-' + k) if q in d['tid']]
    if not ks: raise KeyError(f'no shape target "{k}"; human.names() lists them all')
    return [(-1, d['tid'][q]) for q in ks]


zup = lambda v: np.asarray(v)[..., [2, 0, 1]]                            # x forward, y left, z up: Blender, tools/bake, tools/blender
game = lambda v: np.asarray(v)[..., [2, 1, 0]] * (1, 1, -1)              # x forward, y up, z right: src/
nrm = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-20)
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
V3 = lambda *a: np.array(a, float)


def rot(axis, deg):
    """Matrix that turns by deg degrees about an axis (right hand rule)."""
    x, y, z = nrm(np.asarray(axis, float)); a = math.radians(deg); c, s = math.cos(a), math.sin(a); t = 1 - c
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y], [t * x * y + s * z, t * y * y + c, t * y * z - s * x], [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


# ==================================================================================================== meshes
class Mesh:
    """Quads (or triangles) that know which mix of the original points every point is: `M` (sparse, points of the mesh x points of the file). So any other shape of the
    same person, another person, a mood, a mask or bone weights fit at once: m.at(other_points), m.at(mask)."""
    def __init__(s, M, f, uv, fuv, v=None, part=None): s.M, s.f, s.uv, s.fuv, s.v, s.part = M, f, uv, fuv, v, part if part is not None else np.zeros(len(f), np.uint8)
    def at(s, x): return s.M @ np.asarray(x, float)
    def shaped(s, pts): return Mesh(s.M, s.f, s.uv, s.fuv, s.at(pts), s.part)
    @property
    def canon(s):
        """The same points on the plain average person, metres: all painting and all masks are measured there."""
        return s.at(data()['P']) * .1
    def tri(s):
        """Triangles: (m, 3) points, (m, 3) UV points, number of the quad they come from. Quads are cut along the shorter diagonal."""
        f, t = s.f, s.fuv
        if f.shape[1] == 3: return f, t, np.arange(len(f))
        a = np.linalg.norm(s.v[f[:, 0]] - s.v[f[:, 2]], axis=1) <= np.linalg.norm(s.v[f[:, 1]] - s.v[f[:, 3]], axis=1) * 1.0001; i = np.where(a[:, None], [0, 1, 2], [1, 2, 3]); j = np.where(a[:, None], [0, 2, 3], [1, 3, 0]); r = np.arange(len(f))
        F = np.stack([np.take_along_axis(f, i, 1), np.take_along_axis(f, j, 1)], 1).reshape(-1, 3); T = np.stack([np.take_along_axis(t, i, 1), np.take_along_axis(t, j, 1)], 1).reshape(-1, 3); return F, T, np.repeat(r, 2)
    def tri2(s): f, t = s.f, s.fuv; r = np.arange(len(f)); return (f, t, r) if f.shape[1] == 3 else (np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]), np.concatenate([t[:, [0, 1, 2]], t[:, [0, 2, 3]]]), np.concatenate([r, r]))          # the same for everybody
    def normals(s, v=None): return normals(s.v if v is None else v, s.f)
    def subdivide(s, k=1):
        """Catmull-Clark; the outline of the UV pieces stays where it is, so nothing has to be painted anew."""
        m = s
        for _ in range(k): S, f, U, fuv = _catmull(m.f, m.fuv, m.M.shape[0], len(m.uv)); m = Mesh((S @ m.M).tocsr(), f, U @ m.uv, fuv, None if m.v is None else S @ m.v, np.repeat(m.part, 4))
        return m
    def triangulate(s): F, T, q = s.tri(); return Mesh(s.M, F, s.uv, T, s.v, s.part[q])
    def pick(s, faces):
        """Only these faces (numbers or yes/no), without left-over points."""
        f, t, p = s.f[faces], s.fuv[faces], s.part[faces]; a, i = np.unique(f, return_inverse=True); b, j = np.unique(t, return_inverse=True); return Mesh(s.M[a], i.reshape(f.shape), s.uv[b], j.reshape(t.shape), None if s.v is None else s.v[a], p)
    def split(s):
        """One point per corner of the UV map, as a glTF file wants it: v, n, uv, tri, number of the point in this mesh."""
        F, T, _ = s.tri(); k = F.ravel().astype(np.int64) * (len(s.uv) + 1) + T.ravel(); u, a, inv = np.unique(k, return_index=True, return_inverse=True); p, t = F.ravel()[a], T.ravel()[a]; return s.v[p], s.normals()[p], s.uv[t], inv.reshape(-1, 3), p
    def reduce(s, n, keep=None, also=(), lock=None): return reduce(s, n, keep, also, lock)
    def mirrored(s): c = s.v * (-1, 1, 1); return Mesh(s.M, s.f[:, ::-1], s.uv, s.fuv[:, ::-1], c, s.part)
    def weights(s, names=None):
        """Shares of the bones of the source, (points, bones), see BONES."""
        d = data(); W = s.at(d['W']); return W if names is None else W[:, [d['bid'][k] for k in names]]


def join(*ms):
    """Several meshes in one (their UV maps are not moved)."""
    a = b = 0; F, T = [], []
    for m in ms: F.append(m.f + a); T.append(m.fuv + b); a += m.M.shape[0]; b += len(m.uv)
    return Mesh(spstack([m.M for m in ms]).tocsr(), np.concatenate(F), np.concatenate([m.uv for m in ms]), np.concatenate(T), None if ms[0].v is None else np.concatenate([m.v for m in ms]), np.concatenate([m.part for m in ms]))


def normals(v, f):
    n = np.zeros_like(v)
    if f.shape[1] == 4: a = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]])
    else: a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for i in range(f.shape[1]): np.add.at(n, f[:, i], a)
    return nrm(n)


def _edges(f):
    k = f.shape[1]; e = np.stack([f, np.roll(f, -1, 1)], 2).reshape(-1, 2); q = np.sort(e, 1); u, i, c = np.unique(q, axis=0, return_inverse=True, return_counts=True); return u, i.reshape(-1, k), c


def _catmull(f, t, n, nt):
    m = len(f); u, fe, c = _edges(f); ne = len(u); r = np.arange(m); one = np.ones(m)
    Fp = coo_matrix((np.full(4 * m, .25), (np.repeat(r, 4), f.ravel())), shape=(m, n)).tocsr()                                                      # middles of the faces
    Em = coo_matrix((np.full(2 * ne, .5), (np.repeat(np.arange(ne), 2), u.ravel())), shape=(ne, n)).tocsr(); inner = c == 2
    A = coo_matrix((np.ones(4 * m), (fe.ravel(), np.repeat(r, 4))), shape=(ne, m)).tocsr(); D = lambda x: coo_matrix((x, (np.arange(len(x)), np.arange(len(x)))), shape=(len(x),) * 2)
    E = D(np.where(inner, .5, 1.)) @ Em + D(np.where(inner, .25, 0.)) @ (A @ Fp)
    val = np.bincount(f.ravel(), minlength=n).astype(float); bd = np.zeros(n, bool); bd[u[c == 1].ravel()] = True; nv = np.maximum(val, 1)
    Fv = D(1 / nv) @ coo_matrix((np.ones(4 * m), (f.ravel(), np.repeat(r, 4))), shape=(n, m)).tocsr() @ Fp
    ue = coo_matrix((np.ones(2 * ne), (u.ravel(), np.repeat(np.arange(ne), 2))), shape=(n, ne)).tocsr(); de = np.maximum(np.asarray(ue.sum(1)).ravel(), 1); Rv = D(1 / de) @ ue @ Em
    b = u[c == 1]; cb = np.bincount(b.ravel(), minlength=n); B = coo_matrix((np.ones(2 * len(b)), (np.concatenate([b[:, 0], b[:, 1]]), np.concatenate([b[:, 1], b[:, 0]]))), shape=(n, n)).tocsr(); corner = bd & (cb != 2)
    I = D(np.where(bd, np.where(corner, 1., .75), (nv - 3) / nv)); V = D(np.where(bd, 0, 1 / nv)) @ Fv + D(np.where(bd, 0, 2 / nv)) @ Rv + I + D(np.where(bd & ~corner, .125, 0.)) @ B
    S = spstack([V, E, Fp]).tocsr(); F = np.stack([f, n + fe, np.repeat((n + ne + r)[:, None], 4, 1), n + np.roll(fe, 1, 1)], 2).reshape(-1, 4)
    ut, te, _ = _edges(t); nte = len(ut); U = spstack([identity(nt), coo_matrix((np.full(2 * nte, .5), (np.repeat(np.arange(nte), 2), ut.ravel())), shape=(nte, nt)), coo_matrix((np.full(4 * m, .25), (np.repeat(r, 4), t.ravel())), shape=(m, nt))]).tocsr()
    FT = np.stack([t, nt + te, np.repeat((nt + nte + r)[:, None], 4, 1), nt + np.roll(te, 1, 1)], 2).reshape(-1, 4); return S, F, U, FT


# ==================================================================================================== parts
_mesh = {}


EYE = dict(iris=21.8, end=100., power=.8, bulge=.04)               # half angle of the iris and of the piece of the ball that is made (degrees), growth of the UV radius, height of the cornea


def eye_uv(deg): return .5 * (np.asarray(deg) / EYE['end']) ** EYE['power']          # distance from the middle of the picture at an angle from the line of sight


def _eyeball(k, sub):
    """Front of an eyeball in rings round the line of sight, with cornea; both eyes use the whole UV square (one picture for both, middle = pupil). sub 0: 104 quads, 1: 336."""
    d = data(); e = np.unique(d['F'][d['part'] == d['parts'].index(k)]); E = d['P'][e]; c = E.mean(0); R = np.linalg.norm(E - c, axis=1).mean(); n = (16, 28, 44)[min(sub, 2)]; i = EYE['iris']; th = {0: [5, 14, i, 34, 50, 70, 100], 1: [3, 8, 14, 20, i, 27, 33, 42, 54, 68, 84, 100], 2: [2, 5, 8, 11, 14, 17, 20, 22.5, i, 26, 28.5, 32, 37, 43, 50, 58, 67, 77, 88, 100]}[min(sub, 2)]
    q, uv = [c + (0, 0, R * (1 + EYE['bulge']))], [(.5, .5)]
    for t in th:
        a = np.arange(n) / n * 2 * np.pi; b = R * (1 + EYE['bulge'] * max(1 - (t / i) ** 2, 0) ** 1.5); w = math.radians(t); u = eye_uv(t); q += list(c + b * np.stack([math.sin(w) * np.cos(a), math.sin(w) * np.sin(a), np.full(n, math.cos(w))], 1)); uv += list(np.stack([.5 + u * np.cos(a), .5 + u * np.sin(a)], 1))
    f = [(0, 1 + 2 * j, 2 + 2 * j, 1 + (2 * j + 2) % n) for j in range(n // 2)]
    for r_ in range(len(th) - 1): o = 1 + r_ * n; f += [(o + j, o + n + j, o + n + (j + 1) % n, o + (j + 1) % n) for j in range(n)]
    q = np.array(q); A = E - c; W = 1 / len(e) + (q - c) @ np.linalg.pinv(A); M = coo_matrix((W.ravel(), (np.repeat(np.arange(len(q)), len(e)), np.tile(e, len(q)))), shape=(len(q), d['N'])).tocsr(); f = np.array(f); return Mesh(M, f, np.array(uv), f.copy(), None, np.full(len(f), d['parts'].index(k), np.uint8))


def _teeth_uv(m):
    """u across from the person's right to the left, v from the gum to the edge; upper row in the upper half of the picture. Every row of teeth is a strip of 16 x 3 quads: two rows in front down to the edge, one behind."""
    import uvs
    ix = data()['parts'].index; c = m.canon; uv = np.zeros((len(m.uv), 2))
    for k, lo, hi in (('teeth_up', 1., .51), ('teeth_low', 0., .49)):
        f = m.part == ix(k)
        if not f.any(): continue
        g, _ = uvs.grid(c, m.f[f], 3); vi, first = np.unique(m.f[f], return_inverse=True); col, row = np.round(g[:, 0] * 16).astype(int), np.round((1 - g[:, 1]) * 3).astype(int)                # row 0 = gum, 1 = middle of the front, 2 = edge, 3 = back
        fr = np.array([vi[(col == q) & (row == 0)][0] for q in range(17)]); a = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c[fr], axis=0), axis=1))]); a = a / a[-1]; a = a if c[fr[0], 0] < c[fr[-1], 0] else 1 - a; t = np.array([0, .49, 1., .70])[row]; w = np.stack([a[col], lo + (hi - lo) * t], 1); uv[m.fuv[f].ravel()] = w[first.ravel()]
    m.uv = uv


def _side(k): return ('l', 1) if k.endswith('_l') else ('r', -1)


def part(k, sub=0):
    """Mesh of a part without a person (m.v is None): head (neck and ears with it, without the inside of the mouth), bust (head, neck, shoulders), face, neck, ears, ear_l, mouth (inside), sockets,
    arm_l, forearm_l, hand_l, leg_l, foot_l (the same with _r), eyes, eye_l, eye_r, teeth, teeth_up, teeth_low, tongue, lashes, all."""
    if k[:5] == 'teeth': sub = 0                                                 # their edge is sharp: rounding would pull it up behind the lip
    if (k, sub) in _mesh: return _mesh[k, sub]
    if k[:-2] in ('arm', 'forearm', 'hand', 'leg', 'foot') and k.endswith('_r'):      # the right side is the mirror image of the left one, with the same UV map: one picture for both
        import marks as K
        l = part(k[:-1] + 'l', sub); d = data(); M = l.M.tocoo(); m = Mesh(coo_matrix((M.data, (M.row, K._mirror()[M.col])), shape=M.shape).tocsr(), l.f[:, ::-1], l.uv, l.fuv[:, ::-1], None, l.part); _mesh[k, sub] = m; return m
    if k in ('eyes', 'eye_l', 'eye_r'): m = join(*(_eyeball(e, sub) for e in ('eye_r', 'eye_l'))) if k == 'eyes' else _eyeball(k, sub); _mesh[k, sub] = m; return m
    if sub: m = part(k, 0).subdivide(sub); _mesh[k, sub] = m; return m
    d = data(); F, p, P = d['F'], d['part'], d['P']; W = d['W']; ix = d['parts'].index; sh = lambda *q: W[:, [i for i, b in enumerate(d['bones']) if b.startswith(q)]].sum(1); c = P[F].mean(1); skin = p == 0
    if k == 'all': f = np.ones(len(F), bool)
    elif k == 'head': f = d['head']
    elif k == 'bust': f = skin & (c[:, 1] > 4.9) & (np.abs(c[:, 0]) < 2.05)
    elif k == 'neck': f = d['head'] & (c[:, 1] < 6.35 + .28 * (.9 - c[:, 2]))
    elif k == 'face': f = d['head'] & (c[:, 2] > .62 - .25 * (c[:, 1] - 7)) & (c[:, 1] > 6.35 + .28 * (.9 - c[:, 2]))
    elif k in ('ears', 'ear_l', 'ear_r'): m = d['mask'][d['mask_names'].tolist().index('ears')] / 255.; f = skin & (m[F].mean(1) > .3) & ((c[:, 0] > 0) == (k == 'ear_l') if k != 'ears' else True)
    elif k == 'mouth': f = p == ix('mouth')
    elif k == 'sockets': f = (p == ix('socket_l')) | (p == ix('socket_r'))
    elif k == 'teeth': f = (p == ix('teeth_up')) | (p == ix('teeth_low'))
    elif k == 'lashes': f = np.isin(p, [i for i, q in enumerate(d['parts']) if q.startswith('lash')])
    elif k in d['parts']: f = p == ix(k)
    elif k[:-2] in ('arm', 'forearm', 'hand', 'leg', 'foot'):
        s, g = _side(k); w = {'arm': sh('upperarm', 'lowerarm', 'wrist', 'metacarpal', 'finger'), 'leg': sh('upperleg', 'lowerleg', 'foot', 'toe')}['arm' if k[0] in 'ah' or k[:4] == 'fore' else 'leg']; f = skin & (w[F].min(1) > .5) & (c[:, 0] * g > 0); j = lambda q: P[d['joint'][f'{s}-{q}']]
        if k[:-2] in ('hand', 'forearm'): a, b = j('elbow'), j('hand'); t = (c - a) @ (b - a) / ((b - a) @ (b - a)); f &= t > (.80 if k[:-2] == 'hand' else -.22)
        if k[:-2] == 'foot': f &= c[:, 1] < -6.55
    else: raise KeyError(k)
    F, T = F[f], d['FT'][f]; a, i = np.unique(F, return_inverse=True); b, j = np.unique(T, return_inverse=True); m = Mesh(csr_matrix((np.ones(len(a)), (np.arange(len(a)), a)), shape=(len(a), d['N'])), i.reshape(-1, 4), d['T'][b].astype(float), j.reshape(-1, 4), None, p[f])
    if k in ('arm_l', 'forearm_l', 'hand_l', 'leg_l', 'foot_l', 'tongue', 'mouth', 'sockets'): import uvs; m.uv = uvs.pack(m, m.canon)                       # these pieces fill the whole picture
    if k in ('teeth', 'teeth_up', 'teeth_low'): _teeth_uv(m)
    _mesh[k, 0] = m; return m


# ==================================================================================================== moods
# units of the source (both sides unless l- or r- stands in front), mixed by origin. Every number may be set by hand: mood={'mouth-open': .3, 'smile': .5}
MOODS = dict(
    smile={'mouth-corner-puller': .75, 'mouth-elevation': .10, 'eye-slit': .18, 'mouth-part-later': .10}, grin={'mouth-corner-puller': 1., 'mouth-elevation': .35, 'mouth-part-later': .45, 'mouth-retraction': .2, 'eye-slit': .30}, laugh={'mouth-corner-puller': 1., 'mouth-elevation': .6, 'mouth-open': .55, 'eye-slit': .45, 'eyebrows-up': .15},
    open={'mouth-open': 1.}, shout={'mouth-open': 1., 'mouth-upward-retraction': .45, 'mouth-depression': .35, 'eyebrows-down': .45, 'eye-slit': .30, 'nose-elevation': .25}, brows_up={'eyebrows-up': 1.}, brows_down={'eyebrows-down': 1.}, closed={'eye-closure': 1.}, squint={'eye-slit': .85, 'eyebrows-down': .25},
    wide={'eye-opened-up': 1.}, effort={'mouth-compression': .55, 'mouth-retraction': .35, 'eyebrows-down': .55, 'eye-slit': .45, 'nose-compression': .15}, surprise={'eyebrows-up': .9, 'eye-opened-up': .6, 'mouth-open': .35}, angry={'eyebrows-down': 1., 'mouth-compression': .5, 'nose-elevation': .4, 'eye-slit': .2}, worry={'eyebrows-inner-up': .9, 'mouth-depression': .25}, kiss={'mouth-pursing': .8, 'mouth-protusion': .5})


class Human:
    """One person. sex 'm', 'f' or 0 (woman) … 1 (man); age in years (10 … 90); muscle, weight 0 … 1 (.5 = average); height in metres; origin = shares, for example dict(caucasian=.8, asian=.2);
    look = named shapes from -1 to 1 (names()); mood = MOODS or single units; nice = how much of our pleasant everyday face is mixed in (1 = as it should be)."""
    def __init__(s, sex='m', age=25, muscle=.5, weight=.5, height=None, origin=None, look=None, mood=None, nice=1., proportions=.6, **more):
        s.sex = {'m': 1., 'f': 0.}.get(sex, sex); s.age, s.muscle, s.weight = float(age), float(muscle), float(weight); s.height = height or (1.77 if s.sex > .5 else 1.65); s.origin = dict(caucasian=1.) if not origin else {k: v / sum(origin.values()) for k, v in origin.items()}
        s.look = {k.replace('_', '-'): v for k, v in dict(look or {}, **more).items()}; s.mood = dict(mood or {}); s.nice, s.proportions = nice, proportions; s._solve()

    # ---------------------------------------------------------------------------------------------- shape
    def _macro(s, tall):
        a = s.age; t = (.1875 + (a - 10) / 15 * .3125) if a < 25 else .5 + (a - 25) / 65 * .5; t = min(max(t, .1875), 1.15); W = {}
        ages = {'child': 1 - (t - .1875) / .3125, 'young': (t - .1875) / .3125} if t < .5 else {'young': 1 - (t - .5) / .5, 'old': (t - .5) / .5}; two = lambda x, lo, mid, hi: {lo: 1 - x * 2, mid: x * 2} if x < .5 else {mid: 2 - x * 2, hi: x * 2 - 1}
        mu, we, sx = two(s.muscle, 'minmuscle', 'averagemuscle', 'maxmuscle'), two(s.weight, 'minweight', 'averageweight', 'maxweight'), {'male': s.sex, 'female': 1 - s.sex}; hh = {'minheight': max(1 - 2 * tall, 0), 'maxheight': max(2 * tall - 1, 0)}; pp = {'uncommonproportions': max(1 - 2 * s.proportions, 0), 'idealproportions': max(2 * s.proportions - 1, 0)}
        for x, wx in sx.items():
            for g, wg in ages.items():
                for r, wr in s.origin.items(): W[f'{r}-{x}-{g}'] = wx * wg * wr
                for m, wm in mu.items():
                    for w, ww in we.items():
                        q = wx * wg * wm * ww; b = f'{x}-{g}-{m}-{w}'; W[b] = q
                        for k, v in {**hh, **pp}.items(): W[f'{b}-{k}'] = q * v
        return W
    def _shares(s, tall): d = data(); W = s._macro(tall); return np.array([W.get(k, 0.) for k in d['macro_names'].tolist()], np.float32) @ d['macro_share']
    def _named(s, look):
        d = data(); D = np.zeros((d['N'], 3))
        for k, v in look.items():
            if v:
                for lo, hi in target(k):
                    i, x = (hi, v) if v > 0 else (lo, -v)
                    if i < 0: i, x = (lo if i == hi else hi), -x
                    s._add(D, i, x)
        return D
    @staticmethod
    def _add(D, i, x): d = data(); a, b = d['t_start'][i], d['t_start'][i + 1]; D[d['t_idx'][a:b]] += d['t_val'][a:b].astype(float) * x
    def _face(s, mood):
        """Offsets of a mood (decimetres)."""
        d = data(); D = np.zeros((d['N'], 3)); U = {}
        for k, v in mood.items():
            for q, w in (MOODS[k] if k in MOODS else {k: 1.}).items(): U[q] = U.get(q, 0) + w * v
        for q, v in U.items():
            q = q.replace('_', '-'); side = ''
            if q[:2] in ('l-', 'r-'): side, q = {'l-': 'left', 'r-': 'right'}[q[:2]], q[2:]
            for r, wr in s.origin.items():
                a, _, b = q.partition('-'); ks = [f'{r}:{q}'] if f'{r}:{q}' in d['tid'] and not side else [k for k in (f'{r}:{a}-{z}-{b}' for z in ((side,) if side else ('left', 'right'))) if k in d['tid']]
                if not ks: raise KeyError(f'no unit "{q}" of the face')
                for k in ks: s._add(D, d['tid'][k], v * wr)
        low, to = _jaw(); a = d['P'][low]; b = a + D[low]; ca, cb = a.mean(0), b.mean(0); u, _, w = np.linalg.svd((a - ca).T @ (b - cb)); q = np.diag([1, 1, np.sign(np.linalg.det(u @ w))]); R = (u @ q @ w).T; D[to] = (d['P'][to] - ca) @ R.T + cb - d['P'][to]              # the tongue goes with the lower teeth (in the source it stays up and fills the open mouth)
        return D
    def _solve(s):
        d = data(); look = dict(s.look)
        for k, v in nice(s).items(): look[k] = look.get(k, 0) + v * s.nice
        s.shape = look; N = s._named(look) + d['P']; B = d['macro_base']; top = d['F'][d['part'] == 0]; skin = np.unique(top)
        def raw(tall): return N + (s._shares(tall) @ B).reshape(-1, 3)
        def size(p): return (p[skin, 1].max() - p[skin, 1].min()) * .1
        lo, hi = 0., 1.; a, b = size(raw(lo)), size(raw(hi))
        for _ in range(14):
            t = (lo + hi) / 2
            if size(raw(t)) < s.height: lo = t
            else: hi = t
        s.tall = (lo + hi) / 2; p = s._soften(raw(s.tall), N); k = s.height / size(p); s.scale = k * .1; s.floor = p[skin, 1].min(); s.rest = (p - (0, s.floor, 0)) * s.scale; s.rest[_jaw()[1]] += np.array([0, -.0055, -.004]) * s.scale * 10; s._close(); s.points = s.rest + s._face(s.mood) * s.scale
    def _close(s, rest=-.0001):
        """In the source the lips stand .5 to 1.3 mm apart, everybody's mouth hangs a little open: brings them together (calm face; moods open them again)."""
        i, side, w, top, low = _lip(); p = s.rest; x = np.linspace(0, .032, 33)
        def line(k): o = np.argsort(np.abs(p[k, 0])); return np.interp(x, np.abs(p[k, 0])[o], p[k, 1][o])
        gap = np.clip(np.minimum(*(line(k) for k in top)) - np.maximum(*(line(k) for k in low)) - rest, 0, .003); p[i, 1] -= side * w * np.interp(np.abs(p[i, 0]), x, gap) / 2
    def _soften(s, p, N):
        """The average head of the source has a friendly face (full lips, open eyes, smooth brow); the extremes of sex and age are strong. Mixes a share of it into brow, eyes and mouth."""
        k = SOFT(s) * s.nice
        if k <= 0: return p
        P = data()['P']; h = np.nonzero((P[:, 1] > 6.2) & (np.abs(P[:, 0]) < .95))[0]; A = np.c_[P[h], np.ones(len(h))]; T = np.linalg.lstsq(A, p[h], rcond=None)[0]; q = np.c_[P, np.ones(len(P))] @ T + (N - P); x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; front = step(.55, 1.0, z)
        g = lambda X, Y, a, b: np.exp(-((np.maximum(np.abs(x - X) - a, 0) / .16) ** 2 + (np.maximum(np.abs(y - Y) - b, 0) / .12) ** 2)); w = np.maximum.reduce([MOUTH * g(0, 6.6, .22, .06), EYES * g(.31, 7.29, .12, .06), BROWS * g(.25, 7.5, .25, .05)]) * front * k; return p + (q - p) * w[:, None]
    def shapes(s, **mood):
        """Points with another mood, for morph targets: h.shapes(smile=1); h.shapes() = calm face."""
        return s.rest + s._face(mood) * s.scale
    # ---------------------------------------------------------------------------------------------- access
    def joint(s, k, p=None): return (s.points if p is None else p)[data()['joint'][k]]
    def posed(s, **pose):
        """Points with posed hands, head or jaw, see pose.py: h.posed(hand_l='grip', hand_r=dict(fingers=…), head=dict(turn=20))."""
        import pose as Q; return Q.apply(s, pose)
    def mesh(s, k, sub=0, pose=None, mood=None):
        """Part k (see part()) of this person, subdivided sub times. mood: instead of the person's own."""
        p = s.points if mood is None else s.shapes(**mood)
        if pose:
            import pose as Q; p = Q.apply(s, pose, p)
        return part(k, sub).shaped(p)
    def marks(s, p=None): import marks as K; return K.marks(s, s.points if p is None else p)


@functools.lru_cache(None)
@functools.lru_cache(1)
def _lip():
    """Round the opening of the mouth: points, upper (1) or lower (-1) lip, how much of the way they go along, and the two lines where the lips meet (upper, lower; each as two rows of points)."""
    import marks as K; from scipy.spatial import cKDTree
    d = data(); P = d['P']; r = K.fields()['ring_mouth']; F = d['F'][d['part'] == 0]; n = normals(P, F); own = np.isin(np.arange(len(P)), F); i = np.nonzero(r <= 7)[0]; row = lambda q, up: np.nonzero(own & (r == q) & (n[:, 1] * up < -.5))[0]
    top, low = (row(1, 1), row(2, 1)), (row(1, -1), row(2, -1)); near = lambda L: cKDTree(P[np.concatenate(L)]).query(P[i])[0]; return i, np.where(near(top) < near(low), 1., -1.), np.interp(r[i], [0, 2, 3, 4, 5, 6, 7, 8], [1, 1, .9, .7, .45, .25, .1, 0]), top, low


def _jaw(): d = data(); at = lambda k: np.unique(d['F'][d['part'] == d['parts'].index(k)]); return at('teeth_low'), at('tongue')


MOUTH, EYES, BROWS = .85, .8, .9                                             # where the friendly average face is mixed in, and how much of it: SOFT(person) 0 … 1
def SOFT(h): return float(np.interp(h.age, [12, 20, 32, 48, 62, 80], [.60, .55, .48, .38, .26, .15]))


def nice(h):
    """What makes the people of the source pleasant to look at: tuned by eye, see README. Added to `look`."""
    m = h.sex; f = 1 - m; young = float(np.interp(h.age, [18, 30, 45, 60], [1, .85, .45, .2])); k = {}
    def add(**q):
        for a, v in q.items(): a = a.replace('_', '-'); k[a] = k.get(a, 0) + v
    add(mouth_angles_up=.32 + .10 * (1 - young), mouth_scale_vert=.08, ear_wing=-.30, ear_flap=-.10)
    add(eye_scale=.42 + .10 * f, eye_push1_out=.36, eye_push2_out=.58, eye_height2=.05 + .15 * (1 - young) - .15 * f * young, eye_height3=.10, eye_corner2_up=.12)      # openings about 27 mm long; the upper lid covers the top 1 to 2 mm of the iris
    add(eyebrows_trans_backward=.35 * m * young, nose_hump=-.12 * m, nose_scale_horiz=-.14, chin_jaw_drop=-.15 * m, cheek_volume=.15 * young)
    return k


# ==================================================================================================== fewer triangles
def reduce(m, n, keep=None, also=(), lock=None):
    import reduce as R; return R.reduce(m, n, keep, also, lock)
