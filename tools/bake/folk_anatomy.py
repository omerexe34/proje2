"""Folk, part 3: the real people inside the clothes. Heads, forearms and hands of Dayı and Teyze come from tools/human (real anatomy, public domain) and are painted by
its painter. This file sets them on the bones of the figure, gives them their faces for shouting, laughing, frowning and blinking, and grows moustache, brows and hair as locks.

    a = Anatomy(spec, fig)     spec['human']: arguments of human.Human · spec['skin']: arguments of paint.skin · fig: joints of the figure in clothes (kit_crowd_body.Figure)
    a.bones(rig)               head, jaw, cap, brows, eyes, fingers
    a.skins(rig)               list of Skin: light meshes with a UV map, weights and faces;  a.tiles(): their pictures

Axes: body axes of all generators (x forward, y left, z up, metres). Lengths on the average head in millimetres (tools/human/marks.py)."""
import math, os, sys
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get('HUMAN') or os.path.join(HERE, '..', 'human'))
import human as H, marks as MK, pose as PO

V = lambda *a: np.array(a, float)
nrm = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-20)
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
F32 = np.float32
FACES = dict(shout={'mouth-open': .90, 'mouth-upward-retraction': .75, 'mouth-depression': .30, 'nose-elevation': .25, 'eye-slit': .12},
             laugh={'mouth-corner-puller': .85, 'mouth-elevation': .35, 'mouth-part-later': .55, 'mouth-retraction': .15, 'mouth-open': .28, 'eye-slit': .50, 'eyebrows-up': .10},
             frown={'eyebrows-down': 1.0, 'nose-compression': .30, 'eye-slit': .10}, lift={'eyebrows-up': 1.0, 'eye-opened-up': .55}, blink={'eye-closure': 1.0})
MORPHS = list(FACES) + ['gripL', 'gripR']
# The closed hand: a fist with room for a thin bar or the heel of a slipper; the game mixes it in as the fingers close (their two bones alone made a mitten of them)
GRIP = dict(fingers=[(62, 88, 46), (66, 90, 48), (68, 90, 48), (70, 86, 46)], spread=(-1, 0, 1, 2), thumb='index+middle')


def frame(a, b):
    """Right-handed axes: a, then b made square to it."""
    a = nrm(a); b = nrm(b - a * (a @ b)); return np.stack([a, b, np.cross(a, b)], 1)


def near(Vf, Nf, k=6):
    """Distance to a fine surface with a sign (inside is negative), smooth, good within some centimetres."""
    t = cKDTree(Vf)
    def f(P): P = np.asarray(P, float); d, i = t.query(P, k=k); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1, keepdims=True); s = (w * ((P[:, None] - Vf[i]) * Nf[i]).sum(2)).sum(1); return np.where(np.abs(s) > .55 * d[:, 0], s, np.sign(s) * d[:, 0]).astype(F32)
    return f


def bite(P, N, F, uv):
    """The upper row comes 2.5 mm down as the mouth opens and is seen at once; behind closed lips it stands where it belongs."""
    v = np.zeros(len(P)); v[F] = uv[..., 1]; a = v > .5; up = a if P[a, 2].mean() > P[~a, 2].mean() else ~a; Q = P.copy(); Q[up, 2] -= .0025; return Q


def low_tongue(P, N, F, uv):
    """The tongue lies low and round: its back and its sides go down, so the throat shows above it."""
    x, y, z = P.T; b = (x.max() - x) / np.ptp(x); e = np.abs(y - y.mean()) / (np.ptp(y) / 2); Q = P.copy(); Q[:, 2] -= step(-.1, .6, N[:, 2]) * (.009 * step(.08, .50, b) + .0045 * e ** 2); return Q


class Skin:
    """A light mesh with a UV map. uvc (m, 3, 2): UV per corner, v up · tile: name of its picture (several meshes may share one: only the first is baked) · morph: {name: (moves, turned normals)}"""
    def __init__(s, name, P, N, T, uvc, W, tile, rough=.5, morph=None): s.name, s.V, s.N, s.T, s.uvc, s.W, s.tile, s.morph = name, np.asarray(P, float), np.asarray(N, float), np.asarray(T, int), np.asarray(uvc, float), W, tile, morph or {}; s.rough = np.broadcast_to(np.asarray(rough, float), len(P)).copy()


class Anatomy:
    def __init__(s, spec, fig, k):
        s.spec, s.fig, s.k = spec, fig, k; a = dict(spec['human']); s.base = dict(a.pop('mood', {})); s.h = H.Human(mood=s.base, **a); s.p = s.h.points; s.K = s.h.marks(); J = fig.J1
        s.g = spec.get('head', 1.10); z = H.zup(s.K['head_joint']); s.z0 = z; chin = H.zup(s.K['chin_low']); at = spec.get('head_at', (.022, 0)); s.HJ = V(J['neck'][0] + at[0], 0, J['head'][2] + at[1] + (z[2] - chin[2]) * s.g); s.Rn = H.rot((0, 1, 0), spec.get('nod', 0)); s.hands()

    # ---------------------------------------------------------------------------------------------- places
    ring = None                                                                                 # (slope, x, heights, x of the middle, largest radius): the collar, throat and shoulders stay inside it
    def head_at(s, P): return s.tuck(((H.zup(np.asarray(P)) - s.z0) * s.g) @ s.Rn.T + s.HJ)
    def tuck(s, X):
        if s.ring is None: return X
        a, xm, z, x0, R = s.ring; X = np.array(X, float); h = X[..., 2] - a * (X[..., 0] - xm); q = X[..., :2].copy(); q[..., 0] -= np.interp(h, z, x0); r = np.linalg.norm(q, axis=-1); f = np.minimum(1, np.interp(h, z, R) / np.maximum(r, 1e-6)); X[..., :2] += q * (f - 1)[..., None]; return X
    def local(s, P): return ((np.asarray(P, float) - s.HJ) @ s.Rn) / s.g                  # figure → metres of the person, origin where skull and spine meet, z up
    def out(s, q): return (np.asarray(q, float) * s.g) @ s.Rn.T + s.HJ
    def mark(s, n): return s.head_at(s.K[n])
    def faces(s):
        """Points of the person with every face (axes of the source). His everyday smile goes while he shouts."""
        if not hasattr(s, '_faces'): s._faces = {n: s.h.shapes(**{**{k: v * (.3 if n == 'shout' else .5 if n == 'laugh' else 1) for k, v in s.base.items()}, **f, **s.spec.get('faces', {}).get(n, {})}) for n, f in FACES.items()}
        return s._faces
    def fine_head(s):
        """Fine head in place: points, normals, triangles, signed distance."""
        if not hasattr(s, '_fine'): m = H.part('head', 1).shaped(s.p); P = s.head_at(m.v); F, _, _ = m.tri(); N = H.normals(P, m.f); s._fine = P, N, F, near(P, N)
        return s._fine

    # ---------------------------------------------------------------------------------------------- hands
    def hands(s):
        """How the forearm and the hand of the source (arm stretched out) lie on the bones of the figure."""
        h, J, d = s.h, s.fig.J1, H.data(); s.hand = {}; g = s.spec.get('hand', 1.08); bind = s.spec.get('bind') or PO.HANDS['relaxed']
        for S, side in (('L', 'l'), ('R', 'r')):
            q = PO.Hand(h, side, h.points); o, _ = PO.hand(h, side, bind, h.points); P = H.zup(o); jt = lambda n: P[d['joint'][f'{side}-{n}']]; w0, e0 = jt('hand'), jt('elbow'); w1, e1 = J['hand' + S], J['foreArm' + S]; X, Y, B = s.fig.grip[S]; Rh = np.stack([X, Y, B], 1) @ np.stack([H.zup(q.x), H.zup(q.y), H.zup(q.z)], 1).T; assert np.linalg.det(Rh) > .99, 'hand turned inside out'
            a0, a1 = nrm(w0 - e0), nrm(w1 - e1); h0 = np.cross(a0, nrm(P[d['joint'][f'{side}-shoulder']] - e0)); h1 = np.cross(a1, nrm(J['upperArm' + S] - e1)); Re = frame(a1, h1) @ frame(a0, h0).T; rel = Rh @ Re.T; u = nrm(np.cross(a1, V(.3, .5, .81))); v = rel @ u; v = nrm(v - a1 * (v @ a1)); tw = math.atan2(np.cross(u, v) @ a1, u @ v)
            s.hand[S] = dict(P=o, fist=PO.hand(h, side, GRIP, h.points)[0], w0=w0, e0=e0, w1=w1, e1=e1, a0=a0, a1=a1, Re=Re, Rh=Rh, tw=tw, ln=np.linalg.norm(w1 - e1) / np.linalg.norm(w0 - e0), g=g, fat=s.spec.get('arm', 1.08), side=side); s.hand[S]['joint'] = {(f, c): s.on_hand(S, jt(f'finger-{f + 1}-{c + 1}')[None])[0] for f in range(5) for c in range(4)}
    def on_hand(s, S, P): a = s.hand[S]; return ((P - a['w0']) * a['g']) @ a['Rh'].T + a['w1']
    def on_arm(s, S, P):
        """The forearm turns about its own length, so that elbow and hand both look the right way."""
        a = s.hand[S]; q = P - a['e0']; t = q @ a['a0']; L = np.linalg.norm(a['w0'] - a['e0']); r = q - t[:, None] * a['a0']; b = (r * a['fat']) @ a['Re'].T; an = a['tw'] * step(.10, 1.0, t / L); c, z = np.cos(an)[:, None], np.sin(an)[:, None]; x = a['a1']; b = b * c + np.cross(x, b) * z + x * (b @ x)[:, None] * (1 - c); return b + (t * a['ln'])[:, None] * x + a['e1']
    def arm(s, S, sub=0, pose='P'):
        """Forearm and hand in the bind pose → mesh of the source, points, weights {bone: share}, place along the forearm (0 elbow, 1 wrist)."""
        a = s.hand[S]; m = H.part('forearm_' + a['side'], sub); P = H.zup(m.at(a[pose])); W = m.weights(); B = H.data()['bones']; sh = lambda *n: sum(W[:, B.index(q + '.' + S)] for q in n); fin = [sum(sh(f'finger{f}-{c}') for f in range(2, 6)) for c in (1, 2, 3)]; th = sh('finger1-2', 'finger1-3') + .55 * sh('finger1-1'); hand = sh('wrist', 'finger1-1', 'finger1-2', 'finger1-3', *[f'metacarpal{i}' for i in range(1, 5)]) + sum(fin); wh = step(.15, .85, hand); O = s.on_arm(S, P) * (1 - wh)[:, None] + s.on_hand(S, P) * wh[:, None]; u = (O - a['w1']) @ a['a1']; c = a['w1'] + u[:, None] * a['a1']; O = c + (O - c) * (1 - s.spec.get('wrist', .06) * np.exp(-((u + .012) / .032) ** 2) * (1 - step(.3, .9, sum(fin) + th)))[:, None]
        t = (P - a['e0']) @ a['a0'] / np.linalg.norm(a['w0'] - a['e0']); w = {'fin' + S: fin[0], 'tip' + S: fin[1] + fin[2], 'thumb' + S: th}; w['hand' + S] = np.clip(hand - sum(w.values()), 0, 1); up = sh('upperarm01', 'upperarm02') * step(.10, -.10, t); w['upperArm' + S] = up; w['foreArm' + S] = np.clip(1 - hand - up, 0, 1); return m, O, w, t

    # ---------------------------------------------------------------------------------------------- bones
    def bones(s, r):
        """Puts neck, head and fingers of the rig where they are in this person, and gives the eyes their own bones."""
        at = s.mark; r.at['head'] = s.HJ.copy(); r.at['jaw'] = at('jaw_joint') * .3 + s.HJ * .7; r.at['cap'] = s.out((-.01, 0, .115)); [r.at.__setitem__('brow' + S, at('brow_' + S.lower())[4]) for S in 'LR']; [r.bone('eye' + S, 'head', at('eye_' + S.lower())) for S in 'LR']
        for S in 'LR': j = s.hand[S]['joint']; r.at['fin' + S] = np.mean([j[f, 0] for f in (1, 2, 3, 4)], 0); r.at['tip' + S] = np.mean([j[f, 1] for f in (1, 2, 3, 4)], 0); r.at['thumb' + S] = j[0, 1]
    def head_w(s, r, m):
        """Shares of head, neck and chest for a mesh of the source."""
        B = H.data()['bones']; W = m.weights(); n = lambda q: W[:, B.index(q)]; w = np.zeros((len(W), len(r.names))); i = r.ix; n1, n2, n3 = n('neck01'), n('neck02'), n('neck03'); low = sum(n(b) for b in B if b.startswith(('clavicle', 'shoulder', 'spine', 'upperarm', 'breast', 'root', 'pelvis')))
        w[:, i['neck']] = .55 * n1 + .85 * n2 + .45 * n3; w[:, i['chest']] = low + .45 * n1; w[:, i['head']] = np.clip(1 - w[:, i['neck']] - w[:, i['chest']], 0, 1); return w / np.maximum(w.sum(1, keepdims=True), 1e-9)

    # ---------------------------------------------------------------------------------------------- light meshes
    def _skin(s, name, m, W, tile, rough=.5, faces=True, back=0.0, shape=None):
        P0 = P = s.head_at(m.v); F, U, _ = m.tri(); n = lambda X: H.normals(X, F); P = shape(P, n(P), F, m.uv[U]) if shape else P; N0 = n(P); mo = {}
        if faces:
            for k, p in s.faces().items():
                D = s.head_at(m.at(p)) - P0
                if np.abs(D).max() > 2e-4: mo[k] = (D, n(P + D) - N0)
        if name == 'teeth': b = bite(P, N0, F, m.uv[U]) - P; mo = {k: (D + b * (k in ('shout', 'laugh')), d) for k, (D, d) in mo.items()}
        if back: c = P.mean(0); o = np.sign((N0 * (c - P)).sum()) or 1.; P = P - N0 * o * back * step(-.004, -.012, s.fine_head()[3](P))[:, None]      # the bag of the mouth keeps clear of the teeth
        return Skin(name, P, N0, F, m.uv[U], W, tile, rough, mo)
    def skins(s, r, tris, hide=None, cut=.0):
        """hide(points) → yes where the hat covers the head. cut: share of the forearm that lies in the sleeve. tris: {head, arm}"""
        out = []; m = H.part('head', 1).shaped(s.p)
        if hide is not None: b = hide(s.head_at(m.v)); m = m.pick(~b[m.f].all(1))
        fa = s.faces(); q = m.reduce(tris['head'], MK.keep(m), also=[fa['shout'], fa['blink'], fa['laugh']]); out.append(s._skin('head', q, s.head_w(r, q), 'head'))
        for S in 'LR': m = H.part('eye_' + S.lower(), 0).shaped(s.p); out.append(s._skin('eye' + S, m, r.one(m.M.shape[0], 'eye' + S), 'eye', .07, False))
        for n, t, ro in (('teeth', None, .20), ('mouth', 260, .80), ('tongue', 220, .60), ('sockets', 160, .60)): m = H.part(n, 0).shaped(s.p); m = m.reduce(t, also=[fa['shout']]) if t else m; out.append(s._skin(n, m, r.one(m.M.shape[0], 'head'), n, ro, shape=low_tongue if n == 'tongue' else None))
        for S in 'LR':
            m, P, w, t = s.arm(S, 1); P2 = s.arm(S, 1, 'fist')[1]; W = r.zero(len(P)); [W.__setitem__((slice(None), r.ix[b]), x) for b, x in w.items()]; q = H.Mesh(m.M, m.f, m.uv, m.fuv, P, m.part); ok = (t > cut)[m.f].any(1); idx = np.unique(m.f[ok]); keep = (MK.keep(m) + .30 * (w['fin' + S] + w['tip' + S] + w['thumb' + S]))[idx]; q = q.pick(ok); red = q.reduce(tris['arm'], keep, also=[s.hand[S]['fist']]); D = (P2 - P)[idx][red.src]; W1 = W[idx][red.src]; W1 /= np.maximum(W1.sum(1, keepdims=True), 1e-9); F, U, _ = red.tri(); n0 = H.normals(red.v, F); out.append(Skin('hand' + S, red.v, n0, F, red.uv[U], W1, 'arm', morph={'grip' + S: (D, H.normals(red.v + D, F) - n0)}))
        return out

    # ---------------------------------------------------------------------------------------------- hair in locks
    def strands(s, r, name, roots, way, length, width, rise, seed=0, n=5, curl=0., droop=0., bulge=(.45, -.45), pick=(0, 8), kinds=8, rough=.60, bone='head', lift=None):
        """Thin flat locks that run out to a point. Their normals are those of the whole tuft (the skin below, turned up at the root and down at the tip, a little round and a little
        different from lock to lock): many of them side by side read as hair and not as leaves. pick: which of the strips in the picture (0 dark … 7 light)."""
        # lift: {face: (forwards, left, up) in mm} that the tips do by themselves
        rng = np.random.default_rng(seed); roots = np.asarray(roots, float); st = MK.stick(roots * .001); P0 = s.head_at(st.at(s.p)); D = {k: s.head_at(st.at(p)) - P0 for k, p in s.faces().items()}; Pf, Nf, _, dist = s.fine_head(); tr = cKDTree(Pf); k = len(P0); mm = .001 * s.g
        L, Wd = (np.broadcast_to(np.asarray(a, float), k) * mm for a in (length, width)); ri = np.asarray(rise, float) * mm; high = rng.uniform(.8, 1.2, k); N0 = nrm(Nf[tr.query(P0, k=60)[1]].mean(1)); d = nrm(np.array([way(p, q, rng) for p, q in zip(roots, N0)], float)); C = [P0 - N0 * .8 * mm]; x = P0.copy()
        for j in range(1, n): x = x + d * (L / (n - 1))[:, None]; d = nrm(d + V(0, 0, -droop) + rng.normal(0, curl, (k, 3))); nn = nrm(Nf[tr.query(x, k=12)[1]].mean(1)); x = x + nn * np.maximum(ri[j] * high - dist(x), 0)[:, None]; C.append(x.copy())
        C = np.stack(C, 1); t = nrm(np.gradient(C, axis=1)); nn = nrm(Nf[tr.query(C.reshape(-1, 3), k=12)[1]].mean(1)).reshape(k, n, 3); side = nrm(np.cross(t, nn)); up = np.cross(side, t); a = rng.normal(0, .28, (k, 1, 1)); side = side * np.cos(a) + up * np.sin(a); v = np.linspace(0, 1, n); wp = (Wd / 2)[:, None] * np.interp(v, [0, .3, .7, 1], [.6, 1, .72, 0])
        B = N0[:, None] + V(0, 0, 1) * np.interp(v, [0, 1], bulge)[None, :, None] + rng.normal(0, .10, (k, 1, 3)); X, N, uv = [], [], []; u0 = rng.integers(*pick, size=k) / kinds
        for j in range(n):
            for e in ((0,) if j == n - 1 else (-1, 1)): X.append(C[:, j] + side[:, j] * (e * wp[:, j])[:, None]); N.append(nrm(B[:, j] + side[:, j] * e * .34)); uv.append(np.stack([u0 + (.5 + .42 * e) / kinds, np.full(k, 1 - j / (n - 1) * .98 - .01)], 1))
        X, N, uv = (np.stack(a, 1) for a in (X, N, uv)); m = X.shape[1]; T = np.array([q for j in range(n - 2) for q in ((2 * j, 2 * j + 1, 2 * j + 3), (2 * j, 2 * j + 3, 2 * j + 2))] + [(2 * n - 4, 2 * n - 3, 2 * n - 2)]); f = np.cross(X[:, T[:, 1]] - X[:, T[:, 0]], X[:, T[:, 2]] - X[:, T[:, 0]]); flip = (f * N[:, T[:, 0]]).sum((1, 2)) < 0; TT = np.where(flip[:, None, None], T[None, :, ::-1], T[None]); uvc = np.take_along_axis(uv[:, None], TT[..., None].repeat(2, -1).reshape(k, 1, -1, 2), 2).reshape(-1, 3, 2); TT = (TT + (np.arange(k) * m)[:, None, None]).reshape(-1, 3)
        X, N = X.reshape(-1, 3), N.reshape(-1, 3); vv = np.array([j / (n - 1) for j in range(n) for _ in range(1 if j == n - 1 else 2)]) ** 1.3; tip = lambda q: V(*(lift or {}).get(q, (0, 0, 0))) * mm * vv[None, :, None]; mo = {q: ((a[:, None] + tip(q) + 0 * vv[None, :, None]).reshape(-1, 3), np.zeros_like(X)) for q, a in D.items() if np.abs(a).max() > 2e-4}; return Skin(name, X, N, TT, uvc, r.one(len(X), bone), 'hair', rough, mo)

    def moustache(s, r, count=(44, 66, 66, 58), length=25, width=(6.2, 3.5, 3.1, 2.7), seed=3, bushy=1.0):
        """A big moustache: roots between nose and lip, combed outwards and down, in four layers from dark to light; it hides the upper lip, not the mouth."""
        rng = np.random.default_rng(seed); out = []
        for q, c in enumerate(count):
            u = np.linspace(-1, 1, c) + rng.normal(0, .012, c); x = np.sign(u) * np.abs(u) ** .95 * (28.5 - 1.2 * q); a = np.abs(x); y = np.interp(a, [0, 8, 16, 24, 32], [675, 675.5, 673.5, 669.5, 664.0]) + np.array([-3.0, -1.0, .6, 1.8])[q] + rng.normal(0, .7, c); z = np.array([MK.surface_z(float(p), float(e)) for p, e in zip(x, y)])
            def way(p, n, g, q=q): sx = np.sign(p[0]) or 1.; f = min(abs(p[0]) / 26, 1); w = .11 * math.sin(p[0] * .8 + q * 2.1); return V(.40 - .22 * f + .08 * q, sx * (.42 + .82 * f + w + g.normal(0, .05)), -.70 + .27 * f + .5 * w * sx + g.normal(0, .05))
            L = (length + np.interp(a, [0, 14, 31], [-8.0, .5, 5])) * rng.uniform(.80, 1.12, c) * (1 - .06 * q); out.append(s.strands(r, f'moustache{q}', np.stack([x, y, z], 1), way, L, width[q] * rng.uniform(.8, 1.2, c), (np.array([0, 2.3, 3.2, 3.1, 1.7]) + np.array([0, 1.2, 1.7, 1.5, .9]) * q) * bushy, seed + 10 + q, droop=.09, curl=.035, bulge=(.62, -.42), pick=((0, 3), (1, 6), (2, 8), (4, 8))[q], lift=dict(shout=(4., 0, 9.5), laugh=(2.5, 0, 5.5))))
        return out
    def brows(s, r, count=60, length=10.5, width=1.8, seed=5, rise=(0, 1.0, 1.7, 1.8), thick=1.0, pick=(2, 8)):
        """Bushy brows over the painted ones: thin hairs that lie with them and stand up a little."""
        import paint; rng = np.random.default_rng(seed); q, d, t, o = paint.brow_roots(count, rng, thick); order = np.argsort(t); q, d, t = q[order], d[order], t[order]; roots, ways = [], []
        for m in (1, -1):
            for (x, y), (a, b) in zip(q, d): roots.append((m * x, y, MK.surface_z(float(m * x), float(y)))); ways.append(V(.34, m * (a + .35), b * .9 + .10))
        roots, ways = np.array(roots), np.array(ways); at = {tuple(p): w for p, w in zip(roots.tolist(), ways)}; tt = np.concatenate([t, t]); return [s.strands(r, 'brows', roots, lambda p, n, g: at[tuple(np.asarray(p).tolist())] + g.normal(0, .07, 3), length * rng.uniform(.7, 1.25, len(roots)) * np.interp(tt, [0, .2, .75, 1], [.75, 1, 1.05, .8]), width * rng.uniform(.8, 1.2, len(roots)), rise, seed + 1, n=4, curl=.05, bulge=(.30, -.10), pick=pick)]
    def rim(s, r, ang, y, length, width, seed=8, rise=(0, .9, 1.4, 1.4, .8), way=None, name='hair', jit=3.0, pick=(2, 8), n=5):
        """Locks that start on a line round the head (angle 0 = front, 90 = left ear, 180 = back; height y in mm) and hang down close to it."""
        rng = np.random.default_rng(seed); a = np.asarray(ang, float) + rng.normal(0, 1.2, len(ang)); yy = np.broadcast_to(y, len(a)) + rng.normal(0, jit, len(a)); roots = np.array([MK.ray(p, q) for p, q in zip(a, yy)]); f = way or (lambda p, n, g: V(-.30, 0, -1) + g.normal(0, .10, 3) - n * n[2] * .2); return [s.strands(r, name, roots, f, length * rng.uniform(.7, 1.2, len(a)), width * rng.uniform(.8, 1.25, len(a)), rise, seed + 1, n=n, droop=.22, curl=.03, bulge=(.10, -.10), pick=pick)]
