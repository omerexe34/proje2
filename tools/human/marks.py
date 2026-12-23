"""Where things are on a person: landmarks, soft masks for painting, and stickers: points given once on the plain average head that then sit on the skin of every person, every mood and every pose.

    k = h.marks()                 # k['nose_tip'], k['eye_out_l'], k['brow_l'] (9 points from the nose outwards), k['hair_line'] (33 points from the left ear over the forehead to the right ear), …
    w = marks.masks(m)            # yes/no as 0 … 1 per point of any mesh of human.part(): w['lips'], w['beard'], w['scalp'], w['brows'], w['nails'], w['palm'] …
    s = marks.stick(points)       # points in metres on the average person (m.canon); s.at(h.points) → points on the skin, s.normal(h.points), s.at(h.points, .002) → 2 mm above the skin
"""
import functools
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import human as H
from human import data, nrm, step

# points of the file, found on the edge loops of the source (right side = person's right; `_l` is found by mirroring)
MID = dict(crown=881, hair_mid=983, brow_mid=227, nose_root=132, nose_bridge=291, nose_tip=4261, nose_base=4279, lip_top=455, lip_up=466, lip_line_up=537, lip_line_low=540, lip_low=495, lip_bottom=491, chin_fold=724, chin=4369, chin_low=732, throat=797, neck_front=815)
SIDE = dict(mouth=527, eye_out=1090, eye_in=1104, lid_up=1081, lid_low=1095, ear_top=10478, ear_lobe=10795, ear_front=10822, ear_back=10484, ear_hole=10827)
# on the average person, millimetres: x outwards, y, z (put onto the skin with stick())
FREE = dict(jaw=(54, 645, 62), cheekbone=(56, 706, 107), cheek=(42, 696, 125), temple=(66, 752, 92), wing=(17.6, 686, 146), nostril=(7.5, 681, 152), nape=(0, 640, -12), bag=(31, 716, 140))
BROW = [(9.0, 741.2), (15, 742.6), (22, 744.0), (29, 745.2), (36, 745.9), (43, 745.6), (49, 744.1), (54, 741.7), (58.5, 738.3)]                       # middle line of the eyebrow of a man, x and y: low and rather straight
HAIR = [(0, 806.5), (12, 807.2), (24, 806), (35, 801), (44, 792), (50, 779), (56, 764), (62, 751), (66.5, 738), (69, 716), (72.5, 704), (76, 722), (80, 741), (90, 746), (99, 741), (104, 716), (109, 690), (118, 672), (135, 663), (158, 660), (180, 659)]      # hair line: angle round the head (0 = front, 90 = ear, 180 = back), height


@functools.lru_cache(None)
def _mirror():
    P = data()['P']; return cKDTree(P).query(P * (-1, 1, 1))[1]


@functools.lru_cache(None)
def _skin(sub=0):
    d = data(); m = H.Mesh(csr_matrix((np.ones(d['N']), (np.arange(d['N']),) * 2), shape=(d['N'],) * 2), d['F'][d['part'] == 0], d['T'], d['FT'][d['part'] == 0]); m.v = d['P'] * .1; m = m.subdivide(sub) if sub else m; T, _, _ = m.tri(); return m, T, cKDTree(m.v[T].mean(1))


def closest(q, a, b, c):
    """Shares (1 - u - v, u, v) of the point of the triangles a b c nearest to q."""
    e, f, g = b - a, c - a, q - a; d1, d2 = (e * g).sum(-1), (f * g).sum(-1); d00, d01, d11 = (e * e).sum(-1), (e * f).sum(-1), (f * f).sum(-1); D = np.maximum(d00 * d11 - d01 * d01, 1e-30); u, v = (d11 * d1 - d01 * d2) / D, (d00 * d2 - d01 * d1) / D; ins = (u >= 0) & (v >= 0) & (u + v <= 1); best = np.where(ins, 0., np.inf); U, V = np.where(ins, u, 0), np.where(ins, v, 0)
    dist = lambda x, y: ((a + e * x[..., None] + f * y[..., None] - q) ** 2).sum(-1); best = np.where(ins, dist(U, V), np.inf); z = np.zeros_like(u); t1 = np.clip(d1 / np.maximum(d00, 1e-30), 0, 1); t2 = np.clip(d2 / np.maximum(d11, 1e-30), 0, 1); h = c - b; t3 = np.clip(((q - b) * h).sum(-1) / np.maximum((h * h).sum(-1), 1e-30), 0, 1)
    for x, y in ((t1, z), (z, t2), (1 - t3, t3)): k = dist(x, y); w = k < best; best = np.where(w, k, best); U, V = np.where(w, x, U), np.where(w, y, V)
    return np.stack([1 - U - V, U, V], -1), best


class Stick:
    def __init__(s, M, n): s.M, s.n = M, n
    def at(s, pts, lift=0.): p = s.M @ pts; return p if np.isscalar(lift) and lift == 0 else p + s.normal(pts) * np.broadcast_to(lift, (len(p),)).reshape(-1, 1)
    def normal(s, pts): m, _, _ = _skin(0); return nrm(s.M @ H.normals(np.asarray(pts, float), m.f))


def stick(q, sub=1, near=None):
    """q (n, 3): points in metres on or near the average person → Stick. near: only stick to these quads of the source (yes/no per quad of the skin)."""
    q = np.atleast_2d(np.asarray(q, float)); m, T, tree = _skin(sub); _, i = tree.query(q, k=24); A = m.v[T[i]]; w, d = closest(q[:, None], A[:, :, 0], A[:, :, 1], A[:, :, 2]); j = d.argmin(1); r = np.arange(len(q)); t = T[i[r, j]]; W = csr_matrix((w[r, j].ravel(), (np.repeat(r, 3), t.ravel())), shape=(len(q), len(m.v))); return Stick((W @ m.M).tocsr(), len(q))


@functools.lru_cache(None)
def _brow():
    f = CubicSpline(np.linspace(0, 1, len(BROW)), np.array(BROW, float)); return f


@functools.lru_cache(None)
def _points():
    mi = _mirror(); K = {k: v for k, v in MID.items()}
    for k, v in SIDE.items(): r, l = (v, mi[v]) if data()['P'][v, 0] < 0 else (mi[v], v); K[k + '_l'], K[k + '_r'] = l, r
    names, q = [], []
    for k, (x, y, z) in FREE.items():
        for s, e in ((1, '_l'), (-1, '_r')) if x else ((1, ''),): names.append(k + e); q.append((s * x, y, z))
    t = _brow()(np.linspace(0, 1, 9)); lines = {}
    front = lambda X, Y: np.array([(x, y, surface_z(x, y)) for x, y in zip(X, Y)])
    for s, e in ((1, '_l'), (-1, '_r')): lines['brow' + e] = front(s * t[:, 0], t[:, 1])
    a = np.linspace(-90, 90, 33); yb = PchipInterpolator(*np.array(HAIR, float).T); lines['hair_line'] = np.array([ray(k, yb(abs(k))) for k in a[::-1]]); L = {}
    for k, v in lines.items(): L[k] = (len(q), len(q) + len(v)); q += list(v)
    return K, names, stick(np.array(q) * .001), L


@functools.lru_cache(None)
def _rays():
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh
    m, T, _ = _skin(1); s = rtcore_scene.EmbreeScene(); return s, TriangleMesh(s, (m.v[T] * 1000).astype(np.float32))


def _shoot(o, d): s, _ = _rays(); r = s.run(np.array([o], np.float32), np.array([d], np.float32), output=1); return float(r['tfar'][0]) if r['primID'][0] >= 0 else np.nan
def surface_z(x, y): return 400 - _shoot((x, y, 400), (0, 0, -1))
def front(x, y):
    """Points of the average face seen from the front at x, y (arrays, millimetres) → (n, 3)."""
    s, _ = _rays(); o = np.stack([x, y, np.full(len(x), 400.)], 1).astype(np.float32); t = s.run(o, np.tile(np.array([0, 0, -1], np.float32), (len(o), 1)), output=1); z = 400. - t['tfar']; return np.stack([x, y, np.where(t['primID'] >= 0, z, 100.)], 1)
@functools.lru_cache(None)
def _hair_tree():
    a = np.linspace(0, 180, 900); q = np.stack([a * 1.4, PchipInterpolator(*np.array(HAIR, float).T)(a)], 1); return cKDTree(q)
def hair_edge(c):
    """How far inside the hair line a point of the average head lies, millimetres (negative = on the face)."""
    ang = np.clip(np.degrees(np.arctan2(np.abs(c[:, 0]), c[:, 2] - 45)), 0, 180); yb = PchipInterpolator(*np.array(HAIR, float).T)(ang); d = np.full(len(c), 45.); i = np.nonzero((np.abs(c[:, 1] - yb) < 90) & (c[:, 1] > 540))[0]
    if len(i): d[i] = np.minimum(_hair_tree().query(np.stack([ang[i] * 1.4, c[i, 1]], 1), distance_upper_bound=45)[0], 45.)
    return d * np.sign(c[:, 1] - yb)
def ray(ang, y):
    """Point of the average head in direction `ang` degrees round the axis of the head (0 = front, + = person's left) at height y, millimetres."""
    a = np.radians(ang); d = np.array([np.sin(a), 0, np.cos(a)]); o = np.array([0, y, 45.]); t = _shoot(o + d * 400, -d); return o + d * (400 - t)


def marks(h, p):
    K, names, S, L = _points(); out = {k: p[v] for k, v in K.items()}; q = S.at(p); out.update({k: q[i] for i, k in enumerate(names)}); out.update({k: q[a:b] for k, (a, b) in L.items()}); d = data(); J = d['joint']; out['lip_line'] = (out['lip_line_up'] + out['lip_line_low']) / 2
    for s in 'lr': out['eye_' + s] = p[J[s + '-eye']]; e = np.unique(d['F'][d['part'] == d['parts'].index('eye_' + s)]); c = p[e]; out['eye_radius'] = float(np.linalg.norm(c - c.mean(0), axis=1).mean()); out['pupil_' + s] = out['eye_' + s] + nrm(p[J[s + '-eye-target']] - p[J[s + '-eye']]) * out['eye_radius']; out['wrist_' + s] = p[J[s + '-hand']]; out['elbow_' + s] = p[J[s + '-elbow']]; out['ankle_' + s] = p[J[s + '-ankle']]; out['knee_' + s] = p[J[s + '-knee']]; out['fingers_' + s] = np.array([[p[J[f'{s}-finger-{f}-{k}']] for k in range(1, 5)] for f in range(1, 6)])
    out['head_joint'], out['neck_joint'], out['jaw_joint'] = p[J['head']], p[J['neck']], p[J['jaw']]; return out


def nails(h, side='l', p=None, foot=False):
    """The five nails, thumb first: dict(at=, normal=, along= direction to the tip, across=, length=, width=) in metres."""
    p = h.points if p is None else p; d = data(); w = d['mask'][d['mask_names'].tolist().index('toenails' if foot else 'fingernails')] / 255.; g = 1 if side == 'l' else -1; v = np.nonzero((w > .5) & (d['P'][:, 0] * g > 0))[0]; J = d['joint']; kind = 'toe' if foot else 'finger'; m, _, _ = _skin(0); N = H.normals(p, m.f); out = []
    for f in range(1, 6):
        e = 3 if foot and f == 1 else 4; a, b = p[J[f'{side}-{kind}-{f}-{e - 1}']], p[J[f'{side}-{kind}-{f}-{e}']]; near = v[np.array([np.linalg.norm(data()['P'][v] - data()['P'][J[f'{side}-{kind}-{k}-{3 if foot and k == 1 else 4}']], axis=1) for k in range(1, 6)]).argmin(0) == f - 1]; c, n = p[near].mean(0), nrm(N[near].mean(0)); x = nrm(b - a - ((b - a) @ n) * n); y = np.cross(n, x); q = p[near] - c; out.append(dict(at=c, normal=n, along=x, across=y, length=float(np.ptp(q @ x)), width=float(np.ptp(q @ y))))
    return out


# ==================================================================================================== masks
@functools.lru_cache(None)
def fields():
    """Per point of the file: number of the edge ring round the mouth and the eyes, masks of the source, palm side of hands and feet."""
    d = data(); P, F = d['P'], d['F'][d['head']]; import uvs; lp = [l for l in uvs.loops(F) if len(l) < 41 and P[l][:, 1].mean() > 6.3]; out = {}
    def rings(starts):
        r = np.full(d['N'], 30.); r[starts] = 0; seen = set(np.asarray(starts).tolist()); last = seen.copy()
        for k in range(1, 30):
            q = F[np.isin(F, list(last)).any(1)]; last = set(q.ravel().tolist()) - seen
            if not last: break
            r[list(last)] = k; seen |= last
        return r
    out['ring_mouth'] = rings([v for l in lp if len(l) == 38 for v in l]); out['ring_eye'] = rings([v for l in lp if len(l) == 28 for v in l])
    for k, m in zip(d['mask_names'].tolist(), d['mask']): out['src_' + k] = m / 255.
    N = H.normals(P, d['F'][d['part'] == 0]); W = d['W']; palm = np.zeros(d['N'])
    for s, L in (('l', 'L'), ('r', 'R')):
        h = [i for i, b in enumerate(d['bones']) if b.endswith('.' + L) and b.startswith(('wrist', 'metacarpal', 'finger'))]; J = lambda k: P[d['joint'][f'{s}-{k}']]; x = nrm(J('finger-3-1') - J('hand')); y = nrm(J('finger-5-1') - J('finger-2-1')); z = nrm(np.cross(x, y)) * (1 if s == 'l' else -1)
        ang = -N @ z; palm += W[:, h].sum(1) * step(-.15, .35, ang); f = [i for i, b in enumerate(d['bones']) if b.endswith('.' + L) and b.startswith(('foot', 'toe'))]; palm += W[:, f].sum(1) * step(.35, .75, -N[:, 1])
    out['palm'] = palm; return out


def masks(m, canon=None):
    """Soft masks 0 … 1 for the points of a mesh made by human.part() (they follow the topology, so they fit every person)."""
    c = (m.canon if canon is None else canon) * 1000; f = fields(); a = {k: m.at(v) for k, v in f.items()}; return masks_at(c, a)


def masks_at(c, a):
    """c (n, 3) millimetres on the average person, a = fields() at these points (the painter calls it for every picture point)."""
    x, X, Y, Z = c[:, 0], np.abs(c[:, 0]), c[:, 1], c[:, 2]; g = lambda X0, Y0, Z0, r: np.exp(-((X - X0) ** 2 + (Y - Y0) ** 2 + (Z - Z0) ** 2) / r ** 2); w = {}; head = Y > 540
    lipy = 661.5 - .0 * X; rm = a['ring_mouth']; w['lips'] = step(8.1, 6.5, rm) * head; w['lip_upper'] = w['lips'] * step(-.6, .6, Y - lipy); w['lip_lower'] = w['lips'] - w['lip_upper']; r = a['ring_eye']; w['lids'] = step(11.5, 6, r) * head; up = step(-2, 2, Y - 728 - .02 * (X - 31)); w['lid_up'] = w['lids'] * up; w['lid_low'] = w['lids'] * (1 - up); w['lid_edge'] = step(4.2, 2.6, r) * head; w['lash_line'] = np.exp(-((r - 3.6) / .9) ** 2) * head; w['under_eye'] = step(5.5, 8, r) * step(14, 10.5, r) * step(730, 722, Y) * step(14, 20, X) * step(52, 44, X) * head
    t = np.linspace(0, 1, 120); q = _brow()(t); front = Z > 95; d = np.full(len(c), 99.); k = np.zeros(len(c), int); i = np.nonzero(front & (Y > 725) & (Y < 775) & (X < 70))[0]
    if len(i): D, j = cKDTree(q).query(np.stack([X[i], Y[i]], 1)); d[i], k[i] = D, j
    th = np.interp(t[k], [0, .12, .35, .65, .85, 1], [2.8, 3.9, 4.1, 3.5, 2.4, 1.1]); w['brows'] = step(1.25, .65, d / th); w['brow_along'] = t[k]
    w['hair_edge'] = hair_edge(c); w['scalp'] = step(-3, 6, w['hair_edge']) * head * (1 - step(.25, .6, a['src_ears']))
    # beard: below a line from the side hair over the cheek to the moustache, down to the throat
    side = np.interp(X, [0, 14, 20, 26, 34, 44, 54, 62, 67, 72, 80], [678, 678.5, 680, 676.5, 672, 677, 687, 698, 709, 719, 724]); low = np.interp(Z, [20, 45, 62, 80, 100, 130], [650, 640, 628, 614, 606, 600]); nose = step(.6, -1.6, Y - (677.5 + .012 * X ** 2)); so = np.interp(X, [18, 40], [0, 1])       # so: the beard fades out towards the cheek
    b = step(3.5 + 8 * so, -3.5 - 17 * so, Y - side) ** (1 + .35 * so) * step(-12, 20, Y - low) * step(34, 52, Z) * (1 - step(.35, .75, a['src_ears'])) * head * step(4.5, 9., rm); b *= np.where((X < 16) & (Y > 668), nose, 1); w['beard'] = b * (1 - w['lips']); w['moustache'] = w['beard'] * step(662, 665, Y) * step(36, 26, X) * front; w['chin_tuft'] = np.exp(-((X / 9) ** 4)) * step(622, 630, Y) * step(653, 648, Y) * front * (1 - w['lips'])
    w['cheeks'] = np.maximum(g(43, 700, 126, 24), .75 * g(35, 689, 136, 16)); w['nose'] = np.maximum(g(0, 692, 165, 12), .8 * g(15, 687, 150, 9)); w['nose_bridge'] = np.exp(-(X / 9) ** 2) * step(690, 712, Y) * step(740, 725, Y) * front; w['ears'] = a['src_ears'] * head; w['chin'] = g(0, 634, 150, 16); w['forehead'] = step(752, 768, Y) * (1 - w['scalp']) * step(60, 92, Z) * head; w['temples'] = g(64, 748, 92, 18); w['neck'] = step(625, 598, Y - .28 * (90 - Z)) * head; w['nostrils'] = np.maximum(g(7.5, 684.5, 151, 5.2) * step(.2, -.6, Y - (683.8 - .10 * np.abs(X - 7.5))), 0) ; w['folds'] = np.exp(-((X - np.interp(Y, [640, 655, 668, 680, 690], [35, 32, 28.5, 24, 19.5])) / 2.2) ** 2) * step(645, 655, Y) * step(694, 686, Y) * front
    hand = Y < 500; w['nails'] = np.maximum(a['src_fingernails'], a['src_toenails']); w['palm'] = np.clip(a['palm'], 0, 1); return w


def keep(m, soft=0.):
    """How much detail Mesh.reduce() should hold where: eyes, lips and nose most, then ears and the front, little under the hair and on the neck."""
    w = masks(m); c = m.canon; hand = c[:, 1] < .5
    return np.where(hand, .15 + .35 * w['nails'], np.clip(.75 * np.maximum.reduce([w['lids'], w['lips'], w['nose'], w['nostrils'], w['lid_edge']]) + .3 * w['ears'] + .1 * (c[:, 2] > .06) - .35 * w['scalp'] - .2 * w['neck'] + soft, -.5, 1))
