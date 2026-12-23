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
FACES = dict(shout={'mouth-open': .95, 'mouth-upward-retraction': .40, 'mouth-depression': .30, 'nose-elevation': .25, 'eye-slit': .12},
             laugh={'mouth-corner-puller': .85, 'mouth-elevation': .35, 'mouth-part-later': .55, 'mouth-retraction': .15, 'mouth-open': .28, 'eye-slit': .50, 'eyebrows-up': .10},
             frown={'eyebrows-down': 1.0, 'nose-compression': .30, 'eye-slit': .10}, lift={'eyebrows-up': 1.0, 'eye-opened-up': .55}, blink={'eye-closure': 1.0})
MORPHS = list(FACES)


def frame(a, b):
    """Right-handed axes: a, then b made square to it."""
    a = nrm(a); b = nrm(b - a * (a @ b)); return np.stack([a, b, np.cross(a, b)], 1)


def near(Vf, Nf, k=6):
    """Distance to a fine surface with a sign (inside is negative), smooth, good within some centimetres."""
    t = cKDTree(Vf)
    def f(P): P = np.asarray(P, float); d, i = t.query(P, k=k); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1, keepdims=True); s = (w * ((P[:, None] - Vf[i]) * Nf[i]).sum(2)).sum(1); return np.where(np.abs(s) > .55 * d[:, 0], s, np.sign(s) * d[:, 0]).astype(F32)
    return f


class Skin:
    """A light mesh with a UV map. uvc (m, 3, 2): UV per corner, v up · tile: name of its picture (several meshes may share one: only the first is baked) · morph: {name: (moves, turned normals)}"""
    def __init__(s, name, P, N, T, uvc, W, tile, rough=.5, morph=None): s.name, s.V, s.N, s.T, s.uvc, s.W, s.tile, s.morph = name, np.asarray(P, float), np.asarray(N, float), np.asarray(T, int), np.asarray(uvc, float), W, tile, morph or {}; s.rough = np.broadcast_to(np.asarray(rough, float), len(P)).copy()


class Anatomy:
    def __init__(s, spec, fig, k):
        s.spec, s.fig, s.k = spec, fig, k; a = dict(spec['human']); s.base = dict(a.pop('mood', {})); s.h = H.Human(mood=s.base, **a); s.p = s.h.points; s.K = s.h.marks(); J = fig.J1
        s.g = spec.get('head', 1.10); z = H.zup(s.K['head_joint']); s.z0 = z; chin = H.zup(s.K['chin_low']); at = spec.get('head_at', (.022, 0)); s.HJ = V(J['neck'][0] + at[0], 0, J['head'][2] + at[1] + (z[2] - chin[2]) * s.g); s.Rn = H.rot((0, 1, 0), spec.get('nod', 0)); s.hands()

    # ---------------------------------------------------------------------------------------------- places
    def head_at(s, P): return ((H.zup(np.asarray(P)) - s.z0) * s.g) @ s.Rn.T + s.HJ
    def local(s, P): return ((np.asarray(P, float) - s.HJ) @ s.Rn) / s.g                  # figure → metres of the person, origin where skull and spine meet, z up
    def out(s, q): return (np.asarray(q, float) * s.g) @ s.Rn.T + s.HJ
    def mark(s, n): return s.head_at(s.K[n])
    def faces(s):
        """Points of the person with every face (axes of the source). His everyday smile goes while he shouts."""
        if not hasattr(s, '_faces'): s._faces = {n: s.h.shapes(**{**{k: v * (.3 if n == 'shout' else .5 if n == 'laugh' else 1) for k, v in s.base.items()}, **f}) for n, f in FACES.items()}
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
            s.hand[S] = dict(P=o, w0=w0, e0=e0, w1=w1, e1=e1, a0=a0, a1=a1, Re=Re, Rh=Rh, tw=tw, ln=np.linalg.norm(w1 - e1) / np.linalg.norm(w0 - e0), g=g, fat=s.spec.get('arm', 1.08), side=side); s.hand[S]['joint'] = {(f, c): s.on_hand(S, jt(f'finger-{f + 1}-{c + 1}')[None])[0] for f in range(5) for c in range(4)}
    def on_hand(s, S, P): a = s.hand[S]; return ((P - a['w0']) * a['g']) @ a['Rh'].T + a['w1']
    def on_arm(s, S, P):
        """The forearm turns about its own length, so that elbow and hand both look the right way."""
        a = s.hand[S]; q = P - a['e0']; t = q @ a['a0']; L = np.linalg.norm(a['w0'] - a['e0']); r = q - t[:, None] * a['a0']; b = (r * a['fat']) @ a['Re'].T; an = a['tw'] * step(.10, 1.0, t / L); c, z = np.cos(an)[:, None], np.sin(an)[:, None]; x = a['a1']; b = b * c + np.cross(x, b) * z + x * (b @ x)[:, None] * (1 - c); return b + (t * a['ln'])[:, None] * x + a['e1']
    def arm(s, S, sub=0):
        """Forearm and hand in the bind pose → mesh of the source, points, weights {bone: share}, place along the forearm (0 elbow, 1 wrist)."""
        a = s.hand[S]; m = H.part('forearm_' + a['side'], sub); P = H.zup(m.at(a['P'])); W = m.weights(); B = H.data()['bones']; sh = lambda *n: sum(W[:, B.index(q + '.' + S)] for q in n); fin = [sum(sh(f'finger{f}-{c}') for f in range(2, 6)) for c in (1, 2, 3)]; th = sh('finger1-2', 'finger1-3') + .55 * sh('finger1-1'); hand = sh('wrist', 'finger1-1', 'finger1-2', 'finger1-3', *[f'metacarpal{i}' for i in range(1, 5)]) + sum(fin); wh = step(.15, .85, hand); O = s.on_arm(S, P) * (1 - wh)[:, None] + s.on_hand(S, P) * wh[:, None]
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
    def _skin(s, name, m, W, tile, rough=.5, faces=True):
        P = s.head_at(m.v); F, U, _ = m.tri(); n = lambda X: H.normals(X, F); N0 = n(P); mo = {}
        if faces:
            for k, p in s.faces().items():
                D = s.head_at(m.at(p)) - P
                if np.abs(D).max() > 2e-4: mo[k] = (D, n(P + D) - N0)
        return Skin(name, P, N0, F, m.uv[U], W, tile, rough, mo)
    def skins(s, r, tris, hide=None, cut=.0):
        """hide(points) → yes where the hat covers the head. cut: share of the forearm that lies in the sleeve. tris: {head, arm}"""
        out = []; m = H.part('head', 1).shaped(s.p)
        if hide is not None: b = hide(s.head_at(m.v)); m = m.pick(~b[m.f].all(1))
        fa = s.faces(); q = m.reduce(tris['head'], MK.keep(m), also=[fa['shout'], fa['blink'], fa['laugh']]); out.append(s._skin('head', q, s.head_w(r, q), 'head'))
        for S in 'LR': m = H.part('eye_' + S.lower(), 0).shaped(s.p); out.append(s._skin('eye' + S, m, r.one(m.M.shape[0], 'eye' + S), 'eye', .07, False))
        for n, t, ro in (('teeth', None, .20), ('mouth', 240, .35), ('tongue', 90, .30), ('sockets', 160, .30)): m = H.part(n, 0).shaped(s.p); m = m.reduce(t, also=[fa['shout']]) if t else m; out.append(s._skin(n, m, r.one(m.M.shape[0], 'head'), n, ro))
        for S in 'LR':
            m, P, w, t = s.arm(S, 1); W = r.zero(len(P)); [W.__setitem__((slice(None), r.ix[b]), x) for b, x in w.items()]; q = H.Mesh(m.M, m.f, m.uv, m.fuv, P, m.part); ok = (t > cut)[m.f].any(1); idx = np.unique(m.f[ok]); keep = (MK.keep(m) + .30 * (w['fin' + S] + w['tip' + S] + w['thumb' + S]))[idx]; q = q.pick(ok); red = q.reduce(tris['arm'], keep); W1 = W[idx][red.src]; W1 /= np.maximum(W1.sum(1, keepdims=True), 1e-9); F, U, _ = red.tri(); out.append(Skin('hand' + S, red.v, H.normals(red.v, F), F, red.uv[U], W1, 'arm'))
        return out

    # ---------------------------------------------------------------------------------------------- hair in locks
    def locks(s, r, name, roots, way, length, width, rise, seed=0, n=5, bone='head', flat=.35, curl=0., var=4, droop=0.):
        """Locks of hair with a rounded back. roots (k, 3): millimetres on the average head · way(root, normal, rng) → direction in the axes of the figure · length, width, rise (height over the
        skin on the way: list of n) in mm of the person. Every lock moves with the skin at its root."""
        rng = np.random.default_rng(seed); st = MK.stick(np.asarray(roots, float) * .001); P0 = s.head_at(st.at(s.p)); D = {k: s.head_at(st.at(p)) - P0 for k, p in s.faces().items()}; Pf, Nf, _, dist = s.fine_head(); tr = cKDTree(Pf); k = len(P0); N0 = nrm(Nf[tr.query(P0, k=5)[1]].mean(1)); mm = .001 * s.g; L, Wd = np.broadcast_to(length, k) * mm, np.broadcast_to(width, k) * mm; ri = np.asarray(rise, float) * mm; Vs, Ns, Ts, Us, mo = [], [], [], [], {q: [] for q in D}; o = 0
        for i in range(k):
            d = nrm(np.asarray(way(roots[i], N0[i], rng), float)); C = [P0[i].copy()]; x = P0[i].copy(); lift = rng.uniform(.75, 1.25)
            for j in range(1, n):
                x = x + d * L[i] / (n - 1); d = nrm(d + V(0, 0, -droop) + rng.normal(0, curl, 3)); q = dist(x[None])[0]; nn = nrm(Nf[tr.query(x)[1]]); x = x + nn * (max(ri[j] * lift - q, 0) if q < ri[j] * lift else 0); C.append(x.copy())
            C = np.array(C); C[0] -= N0[i] * 1.2 * mm; t = nrm(np.gradient(C, axis=0)); nn = np.array([nrm(Nf[tr.query(c)[1]]) for c in C]); side = nrm(np.cross(t, nn)); up = np.cross(side, t); wp = Wd[i] / 2 * np.interp(np.linspace(0, 1, n), [0, .25, .75, 1], [.72, 1, .80, .10]); R = []
            for j in range(n):
                if j == n - 1: R.append([C[j]])
                else: R.append([C[j] - side[j] * wp[j] - up[j] * wp[j] * .25, C[j] + up[j] * wp[j] * flat, C[j] + side[j] * wp[j] - up[j] * wp[j] * .25])
            v = np.array([p for q in R for p in q]); nv = np.array([nrm(a) for j in range(n) for a in ([up[j]] if j == n - 1 else [up[j] * .75 - side[j] * .65, up[j], up[j] * .75 + side[j] * .65])]); u0 = rng.integers(var) / var; uw = 1 / var; uv = np.array([(u0 + uw * (.04 + .92 * a), 1 - j / (n - 1)) for j in range(n) for a in ([.5] if j == n - 1 else [0, .5, 1])]); T = []
            for j in range(n - 1):
                a = j * 3
                if j < n - 2: b = a + 3; T += [(a, a + 1, b + 1), (a, b + 1, b), (a + 1, a + 2, b + 2), (a + 1, b + 2, b + 1)]
                else: T += [(a, a + 1, a + 3), (a + 1, a + 2, a + 3)]
            T = np.array(T); fn = np.cross(v[T[:, 1]] - v[T[:, 0]], v[T[:, 2]] - v[T[:, 0]]); T = T if (fn * nv[T[:, 0]]).sum() > 0 else T[:, ::-1]; Vs.append(v); Ns.append(nv); Ts.append(T + o); Us.append(uv[T]); o += len(v)
            for q in D: mo[q].append(np.broadcast_to(D[q][i], v.shape))
        X = np.concatenate(Vs); W = r.one(len(X), bone); return Skin(name, X, np.concatenate(Ns), np.concatenate(Ts), np.concatenate(Us), W, 'hair', .52, {q: (np.concatenate(a), np.zeros_like(X)) for q, a in mo.items() if np.abs(np.concatenate(a)).max() > 2e-4})

    def moustache(s, r, count=(34, 34, 26), length=25, width=7.0, seed=3, bushy=1.0):
        """A big moustache: roots between nose and lip, combed outwards and down, in three layers; it hides the upper lip, not the mouth."""
        rng = np.random.default_rng(seed); out = []
        for q, c in enumerate(count):
            u = np.linspace(-1, 1, c) + rng.normal(0, .015, c); x = np.sign(u) * np.abs(u) ** .95 * (30 - 2.5 * q); a = np.abs(x); y = np.interp(a, [0, 8, 16, 24, 32], [675, 675.5, 673.5, 669.5, 664.0]) + np.array([-3.0, 0., 1.6])[q] + rng.normal(0, .7, c); z = np.array([MK.surface_z(float(p), float(e)) for p, e in zip(x, y)])
            def way(p, n, g, q=q): sx = np.sign(p[0]) or 1.; f = min(abs(p[0]) / 26, 1); return V(.40 - .22 * f + .10 * q, sx * (.42 + .80 * f + g.normal(0, .08)), -.70 + .26 * f + g.normal(0, .06))
            L = (length + np.interp(a, [0, 14, 30], [-6.5, 1, 4])) * rng.uniform(.86, 1.12, c) * (1 - .10 * q); out.append(s.locks(r, f'moustache{q}', np.stack([x, y, z], 1), way, L, width * rng.uniform(.8, 1.2, c), np.array([0, 2.6, 3.6, 3.6, 2.4]) * bushy + np.array([0, 1.7, 2.3, 1.9, .9]) * q * bushy, seed + 10 + q, droop=.10, curl=.05))
        return out
    def brows(s, r, count=26, length=11, width=3.4, seed=5, rise=(0, 1.6, 2.6, 3.0, 3.0), thick=1.0):
        import paint; rng = np.random.default_rng(seed); q, d, t, o = paint.brow_roots(count, rng, thick); order = np.argsort(t); q, d, t = q[order], d[order], t[order]; roots, ways = [], []
        for m in (1, -1):
            for (x, y), (a, b) in zip(q, d): roots.append((m * x, y, MK.surface_z(float(m * x), float(y)))); ways.append(V(.45, m * (a + .25), b * .9 + .12))
        roots, ways = np.array(roots), np.array(ways); at = {tuple(p): w for p, w in zip(roots.tolist(), ways)}; tt = np.concatenate([t, t]); return [s.locks(r, 'brows', roots, lambda p, n, g: at[tuple(np.asarray(p).tolist())] + g.normal(0, .10, 3), length * rng.uniform(.75, 1.2, len(roots)) * np.interp(tt, [0, .2, .75, 1], [.75, 1, 1.05, .8]), width * rng.uniform(.8, 1.2, len(roots)), rise, seed + 1, curl=.08)]
    def rim(s, r, ang, y, length, width, seed=8, rise=(0, 2.2, 3.0, 3.0, 2.2), way=None, name='hair', jit=3.0):
        """Locks that start on a line round the head (angle 0 = front, 90 = left ear, 180 = back; height y in mm) and hang down close to it."""
        rng = np.random.default_rng(seed); a = np.asarray(ang, float) + rng.normal(0, 1.2, len(ang)); yy = np.broadcast_to(y, len(a)) + rng.normal(0, jit, len(a)); roots = np.array([MK.ray(p, q) for p, q in zip(a, yy)]); f = way or (lambda p, n, g: V(-.30, 0, -1) + g.normal(0, .14, 3) - n * n[2] * .2); return [s.locks(r, name, roots, f, length * rng.uniform(.75, 1.2, len(a)), width * rng.uniform(.8, 1.25, len(a)), rise, seed + 1, droop=.25)]
