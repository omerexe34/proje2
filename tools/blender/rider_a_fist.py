"""Rider generator A, part 12b: the real hand of each rider (tools/human) with joints of its own, closed round the grip of the bike, index finger on the brake lever.

Hand space (left hand): origin = wrist joint, x along the hand to the knuckles, y towards the little finger, z = back of the hand, metres.
Fist space = the rest pose of the rider: x along the forearm, y along the bar to its outer end, z = back; the bar lies at `bar` (that is the empty `gripL` of the file).

    f = Fist('kaan'); f.m1            quads of hand and wrist (Catmull-Clark once), canonical = flat hand as the source has it
    f.pose(**SHAPES['fist'])          → points of f.m1 in fist space; shapes: fist (index on the lever), pull (lever pulled), lift (lever 30 degrees higher), open, half

The source turns the fingers about the webs; a real fist turns about the knuckles, a finger's breadth further back. So the joints are set here, a bent joint is an arc about its bone
(no joint gets thin), and whatever touches the rubber is pressed flat against it."""
import math, os, sys
import numpy as np
from scipy import sparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get('HUMAN_DIR', os.path.join(HERE, '..', 'human')))
WHO = dict(kaan=dict(sex='m', age=25, muscle=.66, weight=.46, height=1.82), defne=dict(sex='f', age=24, muscle=.62, weight=.42, height=1.70), baran=dict(sex='m', age=33, muscle=.86, weight=.66, height=1.90), deniz=dict(sex='m', age=19, muscle=.56, weight=.36, height=1.70))
SIZE = dict(kaan=1., defne=1., baran=1., deniz=.976)                    # rider on our skeleton / person above
V = lambda *a: np.array(a, float)
nrm = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-20)
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
CM = .01
LEAN = nrm(V(-.1416, .0723, 1.))                              # the rubber of the grips in the frame of their anchor (forward, up, outwards): it leans 8.0 degrees back and 4.1 up to its outer end, on every bike, and that is how the rig lays the fist on it
REST = -12.                                                     # so far do the knuckles point down against the bike when he simply rides (degrees)
RG = .01585                                                     # the rubber of the grips is 32 mm thick on every bike, whatever the size of the hand
OUTER = .0432                                                   # the side of the little finger lies here, measured outwards from the middle of the grip (the end ring begins at 4.5 cm)
INNER = dict(defne=.008, deniz=.005)                          # small hands lie this much further inside, so that their index finger reaches the crook of the lever
SLICE = ((.14, -.49), (.42, -.07), (.50, .08), (.47, .24), (.13, .47), (-.09, .50), (-.21, .39), (-.50, -.06), (-.47, -.23), (-.17, -.44), (-.04, -.52))      # the brake blade cut across (forward, up; cm, frame of the grip), round its middle
MIDDLE = ((-7, 5.923, -3.700), (-6, 5.802, -3.646), (-5, 5.671, -3.588), (-4.5, 5.635, -3.575), (-4, 5.609, -3.568), (-3.5, 5.608, -3.582), (-3, 5.673, -3.633), (-2.5, 5.832, -3.746), (-2, 6.021, -3.883))      # where that middle lies along the grip (outwards, forward, up): the index finger pulls in the crook before the hooked end
PIVOT = 11.0                                                    # the lever turns this far inside the middle of the grip (bike.py: LEVER_Z .2050, LEVER_P)
BLADE = [(float(z), tuple((np.interp(z, *np.array(MIDDLE).T[:2]) + a, np.interp(z, *np.array(MIDDLE).T[[0, 2]]) + b) for a, b in SLICE)) for z in np.arange(-6.5, -2.2, .25)]


def turn(P, at, axis, ang):
    """Points turned by ang (one angle per point, radians) about an axis through `at` (right hand rule)."""
    q = P - at; c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]; return at + q * c + np.cross(axis, q) * s + np.outer(q @ axis, axis) * (1 - c)


def rotm(axis, a): x, y, z = nrm(np.asarray(axis, float)); c, s = math.cos(a), math.sin(a); t = 1 - c; return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y], [t * x * y + s * z, t * y * y + c, t * y * z - s * x], [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


class Fist:
    BACK = (1.40, 1.05, 1.15, 1.20)                              # knuckles: this far behind the joints of the source (cm, hand of Kaan)
    DEEP = (.95, 1.02, 1.00, .92)                                # and this far below the skin of the back
    def __init__(s, name, sub=1):
        import human as H, pose as Q
        s.name = name; s.log = []; s.cup = (0, 0, 0, 0); h = H.Human(**WHO[name]); q = Q.Hand(h, 'l', h.points); m = h.mesh('forearm_l', 0); x = q.local(m.v); keep = np.nonzero(x[m.f][:, :, 0].mean(1) > -.105)[0]; m = m.pick(keep).subdivide(sub); s.H, s.mesh, z = H, m, SIZE[name]; s.f = m.f
        s.X = q.local(m.at(h.points)) * z; s.k = z * np.linalg.norm(q.J[3, 1] - q.w) / .1173; s.J0 = {a: q.local(b) * z for a, b in q.J.items()}; s.elbow = nrm(q.local(q.elbow)); W = m.weights(); d = H.data(); b = {n: i for i, n in enumerate(d['bones'])}; s.src = np.stack([sum(W[:, b[f'finger{f}-{i}.L']] for i in (1, 2, 3)) for f in range(1, 6)], 1); s.thumb3 = np.stack([W[:, b[f'finger1-{i}.L']] for i in (1, 2, 3)], 1)
        s.masks = None; s._adj(); s.N = H.normals(s.X, s.f); s._joints(h, q, z); s._weights()

    def _adj(s):
        e = np.concatenate([s.f[:, [i, (i + 1) % 4]] for i in range(4)]); e = np.unique(np.sort(e, 1), axis=0); n = len(s.X); A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); s.E = e; s.A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        c = np.concatenate([s.f[:, [i, (i + 1) % 4]] for i in range(4)]); u, k = np.unique(np.sort(c, 1), axis=0, return_counts=True); s.rim = np.zeros(n, bool); s.rim[u[k == 1].ravel()] = True

    def _joints(s, h, q, z):
        from scipy.spatial import cKDTree
        k = s.k * CM; t = cKDTree(s.X[:, :2]); s.P, s.D, s.lat, s.up = [], [], [], []; nails = __import__('marks').nails(h, 'l')
        def skin(p, up=True):                                    # height of the back of the hand above a place
            i = t.query_ball_point(p[:2], .0045); i = np.array(i); g = s.N[i, 2] > .3; return s.X[i[g], 2].max()
        for f in range(4):
            J = [s.J0[f + 2, i] for i in range(1, 5)]; ray = nrm(V(1.5 * k, J[0][1] * .35, 0) - J[0]); m = J[0] + ray * s.BACK[f] * k; m[2] = skin(m) - s.DEEP[f] * k; nz = nrm(q.R0.T @ nails[f + 1]['normal']); d = nrm(J[1] - m); up = nrm(V(0, 0, 1) + .6 * nz); up = nrm(up - (up @ d) * d)
            P = [m]; o = np.nonzero(s.src[:, f + 1] > .9)[0]; side = nrm(np.cross(up, nrm(J[3] - J[1])))
            def mid(p):                                          # the joint lies in the middle between both sides of the finger
                q = (s.X[o] - p) @ nrm(J[3] - J[1]); w = (s.X[o] - p) @ side; w = w[np.abs(q) < .25 * k]; return side * (w.max() + w.min()) / 2 if len(w) > 4 else 0
            for i, dp in ((1, .36), (2, .30)): di = nrm(J[i + 1] - J[i - 1]); u = nrm(up - (up @ di) * di); P.append(J[i] - u * dp * k + mid(J[i]))
            dl = nrm(J[3] - J[2]); u = nrm(up - (up @ dl) * dl); P.append(J[3] - u * .30 * k + mid(J[2] * .4 + J[3] * .6)); D = [nrm(P[i + 1] - P[i]) for i in range(3)]; lat = nrm(np.cross(up, nrm(P[3] - P[0]))); s.P.append(P); s.D.append(D); s.lat.append(lat); s.up.append(up)       # lat: towards the little finger; + angle about it bends towards the palm
        # thumb: saddle joint near the wrist, joint at its ball, end joint
        a, b, c, e = (s.J0[1, i] for i in range(1, 5)); d1 = nrm(c - b); s.nail = nrm(q.R0.T @ nails[0]['normal']); mp = b + d1 * .75 * k; cmc = mp + nrm(a - mp + V(-.8 * k, .1 * k, -.35 * k)) * 4.55 * k; s.T = [cmc, mp - s.nail * .12 * k, c - s.nail * .12 * k, e - s.nail * .10 * k]

    def _weights(s):
        """How much of the bend of each joint every point takes, and to which finger it belongs."""
        k = s.k * CM; X = s.X; n = len(X); own = s.src.argmax(1); s.dig = np.where(s.src.max(1) > .5, own, 5); s.w = np.zeros((4, 3, n)); L = np.zeros((4, n)); yk = np.stack([np.interp(X[:, 0], [1.5 * k, s.P[f][0][0], s.P[f][1][0]], [s.P[f][0][1] * .35, s.P[f][0][1], s.P[f][1][1]]) for f in range(4)], 0)
        for f in range(4):
            P, D = s.P[f], s.D[f]; up = s.up[f]
            for i in range(3):
                b = nrm(D[i - 1] + D[i]) if i else nrm(D[0] + V(1, 0, 0) * .6); q = X - P[i]; t = q @ b; hgt = (q @ up) / (k * (.95, .72, .62)[i]); pal = step(.2, -.8, hgt); lo, hi = ((-.85, .85), (-.62, .62), (-.50, .50))[i]; lo2, hi2 = ((-.95, 1.55), (-.80, .80), (-.66, .66))[i]; s.w[f, i] = step((lo + (lo2 - lo) * pal) * k, (hi + (hi2 - hi) * pal) * k, t)
        # shares of the fingers across the palm
        for f in range(4):
            a = np.ones(n) if f == 0 else step(.30, .70, (X[:, 1] - yk[f - 1]) / (yk[f] - yk[f - 1])); b = np.ones(n) if f == 3 else step(.30, .70, (yk[f + 1] - X[:, 1]) / (yk[f + 1] - yk[f])); L[f] = a * b
        L /= np.maximum(L.sum(0), 1e-6); far = np.zeros((4, n))
        for f in range(4): far[f] = s.src[:, f + 1] / np.maximum(s.src[:, 1:].sum(1), 1e-6)
        web = np.array([s.J0[f + 2, 1] for f in range(4)]); g = np.zeros(n)
        for f in range(4): o = s.dig == f + 1; g[o] = step(.3 * k, 1.1 * k, (X[o] - web[f]) @ s.D[f][0])
        g = np.where((s.dig >= 1) & (s.dig <= 4), g, 0); s.L = L * (1 - g) + far * g
        # thumb: how much of it follows the saddle joint (ball of the thumb), then its two joints
        T = s.T; w0 = s.src[:, 0]; own = s.dig == 0; d = [nrm(T[i + 1] - T[i]) for i in range(3)]; s.tw = np.stack([w0, step(-.9 * k, .9 * k, (X - T[1]) @ nrm(d[0] + d[1])) * w0, step(-.62 * k, .62 * k, (X - T[2]) @ nrm(d[1] + d[2])) * w0], 0)
        for _ in range(3): s.tw = np.stack([w + .5 * (s.A @ w - w) for w in s.tw]); s.L = s.L + .5 * ((s.A @ s.L.T).T - s.L)
        s.cw = step(.6 * k, 5.2 * k, X[:, 0]) * (1 - np.clip(s.src[:, 0] * 1.15, 0, 1))
        s.w = s.w * (1 - np.clip(s.src[:, 0] * 1.15, 0, 1))                                           # the thumb does not follow the knuckles

    # ---- bending ------------------------------------------------------------------------------------------------------------------
    def chain(s, f, ang, side=0.):
        """Joints of finger f for three angles and a turn sideways (degrees, + = towards the little finger): four points, three directions, the way the back looks at each bone."""
        P, up, lat = s.P[f], s.up[f], s.lat[f]; a = np.radians(np.asarray(ang, float)); R = [np.eye(3)]; Q = [P[0]]; A = rotm(up, math.radians(side))
        A = rotm(A @ lat, a[0]) @ A; Q.append(P[0] + A @ (P[1] - P[0])); B = [A]
        for i in (1, 2): A = rotm(A @ lat, a[i]) @ A; Q.append(Q[-1] + A @ (P[i + 1] - P[i])); B.append(A)
        if s.cup[f]: r, ax = s.root(f); C = rotm(ax, math.radians(s.cup[f])); Q, B = [r + C @ (q - r) for q in Q], [C @ b for b in B]
        return Q, [nrm(Q[i + 1] - Q[i]) for i in range(3)], [b @ up for b in B], B

    def fingers(s, X, ang, side):
        out = np.zeros_like(X)
        for f in range(4):
            P, up, lat = s.P[f], s.up[f], s.lat[f]; a = np.radians(np.asarray(ang[f], float)); Y = turn(X, P[2], lat, s.w[f, 2] * a[2]); Y = turn(Y, P[1], lat, s.w[f, 1] * a[1]); Y = turn(Y, P[0], lat, s.w[f, 0] * a[0]); Y = turn(Y, P[0], up, s.w[f, 0] * math.radians(side[f])); out += s.L[f][:, None] * s.hollow(Y, f, s.cw)
        return out

    def thumb(s, X, g):
        """g: turn of the saddle joint (rotation vector, radians), bend of the two joints (radians)."""
        T = s.T; d = [nrm(T[i + 1] - T[i]) for i in range(3)]; l1, l2 = (nrm(np.cross(s.nail, d[i])) for i in (1, 2)); Y = turn(X, T[2], l2, s.tw[2] / np.maximum(s.tw[0], 1e-3) * g[4]); Y = turn(Y, T[1], l1, s.tw[1] / np.maximum(s.tw[0], 1e-3) * g[3]); r = np.asarray(g[:3], float); a = np.linalg.norm(r); Y = turn(Y, T[0], r / max(a, 1e-9), np.full(len(X), a)); return Y

    def thumb_chain(s, g):
        T = s.T; d = [nrm(T[i + 1] - T[i]) for i in range(3)]; l1, l2 = (nrm(np.cross(s.nail, d[i])) for i in (1, 2)); r = np.asarray(g[:3], float); a = np.linalg.norm(r); R0 = rotm(r / max(a, 1e-9), a); R1 = R0 @ rotm(l1, g[3]); R2 = R1 @ rotm(l2, g[4]); q1 = T[0] + R0 @ (T[1] - T[0]); q2 = q1 + R1 @ (T[2] - T[1]); return [T[0], q1, q2, q2 + R2 @ (T[3] - T[2])], R2 @ s.nail

    # ---- glove surface -------------------------------------------------------------------------------------------------------------
    def smooth(s, Y, n, w=1.0, lam=.5):
        w = np.broadcast_to(np.asarray(w, float), (len(Y),))[:, None]
        for _ in range(n): Y = Y + lam * w * (s.A @ Y - Y)
        return Y

    def dress(s, cloth=.0011):
        """Glove over the hand: nails and creases of the skin vanish, 1 to 2 mm of cloth on top. Keeps s.X as the glove, s.skin as the bare hand."""
        import marks
        s.skin = s.X; k = marks.masks(s.mesh); nail = np.clip(np.asarray(k['nails'], float), 0, 1)
        for _ in range(4): nail = np.maximum(nail, .92 * (s.A @ nail))
        X = s.smooth(s.X, 10, np.clip(nail * 1.6, 0, 1)); X = s.smooth(X, 3, .8); N = s.H.normals(X, s.f); far = step(.5 * s.k * CM, 3 * s.k * CM, X[:, 0]); X = X + N * (cloth + .00035 + .0004 * (1 - far))[:, None]; s.X = s.smooth(X, 1, .5); s.N = s.H.normals(s.X, s.f)

    # ---- closing round the bar -------------------------------------------------------------------------------------------------------
    def seg(s, f):
        """Points of finger f (0 … 3) on the palm side of its three bones."""
        if not hasattr(s, '_seg'): s._seg = {}
        if f in s._seg: return s._seg[f]
        o = np.nonzero((s.dig == f + 1) & (s.src[:, f + 1] > .9))[0]; P, D, up = s.P[f], s.D[f], s.up[f]; out = []
        for i in range(3):
            q = s.X[o] - P[i]; t = (q @ D[i]) / np.linalg.norm(P[i + 1] - P[i]); h = q @ up; lo, hi = ((.42, .92), (.18, .84), (.22, .80))[i]; out.append(o[(t > lo) & (t < hi) & (h < 0)])
        s._seg[f] = out; return out

    def one(s, f, ids, ang, side):
        """Points ids of finger f alone, bent."""
        P, up, lat = s.P[f], s.up[f], s.lat[f]; a = np.radians(np.asarray(ang, float)); w = s.w[f][:, ids]; Y = turn(s.X[ids], P[2], lat, w[2] * a[2]); Y = turn(Y, P[1], lat, w[1] * a[1]); Y = turn(Y, P[0], lat, w[0] * a[0]); Y = turn(Y, P[0], up, w[0] * math.radians(side)); return s.hollow(Y, f, np.ones(len(ids)))

    def hollow(s, Y, f, w):
        """The two outer bones of the palm give way towards the bar: the palm becomes a hollow."""
        return turn(Y, *s.root(f), w * math.radians(s.cup[f])) if s.cup[f] else Y

    def root(s, f): r = V(1.9, (0, 0, 1.0, 1.9)[f], -.1) * s.k * CM; return r, nrm(np.cross(s.up[f], nrm(s.P[f][0] - r)))

    @staticmethod
    def low(d, n=10): return np.partition(d, n)[:n].mean() if len(d) > n else d.min()

    def fuw(s, Y):
        """Frame of the bar: forward, up (away from the palm), outwards along the bar; metres from the middle line of the bar."""
        q = Y - s.bar; return q @ s.fwd, q[:, 2], q @ s.axis

    def dist(s, Y): f, u, w = s.fuw(Y); return np.hypot(f, u)

    def close(s, behind=1.65, press=(.0028, .0026, .0022), palm=.0035, skew=9., cup=(0, 0, 2.5, 6.5), prior=((48, 86, 40), (50, 88, 42), (52, 80, 44)), side=(13., 5., -4.5, -12.)):
        """Bar under the palm, three fingers and the thumb round it. behind: how far the bar lies behind the knuckle of the middle finger (cm, hand of Kaan); skew: it crosses the palm at a slant, nearer to the wrist on the side of the little finger."""
        from scipy.optimize import least_squares as LS
        k = s.k * CM; a = math.radians(skew); s.axis, s.fwd, s.cup, s.skew = V(-math.sin(a), math.cos(a), 0), V(math.cos(a), math.sin(a), 0), cup, skew; m = s.P[1][0]; s.bar = V(m[0], m[1], 0) - s.fwd * behind * k; s.bar -= s.axis * (s.bar[1] / s.axis[1]); H = s.palm(s.X)
        f, u, w = s.fuw(H); n = s.N; o = (np.abs(f) < .7 * k) & (n[:, 2] < -.5) & (s.dig == 5) & (H[:, 1] > -3.2 * k) & (H[:, 1] < 3.4 * k); e = np.linspace(-3.2 * k, 3.4 * k, 8); low = [np.sort(H[o & (H[:, 1] > a_) & (H[:, 1] <= b_), 2])[:4].mean() for a_, b_ in zip(e[:-1], e[1:])]; s.log.append(('palm', np.round(np.array(low) * 100, 2))); s.bar[2] = np.median(low) + palm - RG; s.side = list(side); s.ang = [None] * 4
        for f in (1, 2, 3):
            S = s.seg(f)
            def res(a): return np.r_[[(s.low(s.dist(s.one(f, S[i], a, side[f]))) - (RG - press[i])) * 1000 for i in range(3)], (a - prior[f - 1]) * (.03, .02, .03)]
            r = min((LS(res, V(*g), bounds=((0, 0, 0), (95, 108, 70)), diff_step=.01) for g in ((40, 50, 20), (52, 75, 35), (30, 65, 30))), key=lambda r: r.cost); s.ang[f] = r.x; s.log.append((f, r.x.round(1), r.fun[:3].round(2)))
        s._thumb(); out = s.fuw(s.palm(s.X, s.ang, s.side))[2]; s.out = np.sort(out[s.dig == 4])[-8:].mean(); s.zero = s.bar + s.axis * (s.out - OUTER + INNER.get(s.name, 0)); return s

    def palm(s, X, ang=None, side=None):
        return s.fingers(X, ang if ang is not None else [(0, 0, 0)] * 4, side if side is not None else (0, 0, 0, 0)) if ang is None or all(a is not None for a in ang) else s.fingers(X, [a if a is not None else (0, 30, 30) for a in ang], side)

    def _thumb(s, y=(-3.95, -3.35, -2.65), press=.0020):
        from scipy.optimize import least_squares as LS
        k = s.k * CM; T = s.T; b = s.bar; o = np.nonzero((s.dig == 0) & (s.src[:, 0] > .9))[0]; d = [nrm(T[i + 1] - T[i]) for i in range(3)]; S = []
        for i, (lo, hi) in ((1, (.35, .9)), (2, (.2, .8))): q = s.X[o] - T[i]; t = (q @ d[i]) / np.linalg.norm(T[i + 1] - T[i]); S.append(o[(t > lo) & (t < hi) & (q @ s.nail < 0)])
        def part(ids, g): keep = s.tw; s.tw = keep[:, ids]; Y = s.thumb(s.X[ids], g); s.tw = keep; return Y
        def res(g):
            C, nail = s.thumb_chain(g); C = np.array(C); f, u, w = s.fuw(C); out = [(s.low(s.dist(part(q, g))) - (RG - press)) * 1000 for q in S]; mid = (C[2] + C[3]) / 2 - b; rad = nrm(mid - s.axis * (mid @ s.axis)); return np.r_[out, [(w[i] / k - y[i - 1]) * z for i, z in ((1, 1.2), (2, 2.), (3, 2.5))], (1 - nail @ rad) * 3, g[:3] * .5, (g[3] - .35) * 1.2, (g[4] - .75) * 1.2]
        best = None
        for g0 in ((.2, .3, .3, .4, .7), (.6, .2, .5, .3, .8), (0, .6, .4, .3, .6), (-.4, .5, .3, .4, .8)):
            r = LS(res, V(*g0), diff_step=1e-3)
            if best is None or r.cost < best.cost: best = r
        s.g = best.x; C, nail = s.thumb_chain(s.g); s.log.append(('thumb', best.x.round(2), best.fun[:2].round(2)))

    @staticmethod
    def frame(turned):
        """Rows forward, up, outwards of a fist whose knuckles point `turned` degrees against the bike, seen from the anchor of the grip."""
        t = math.radians(turned); f = V(math.cos(t), math.sin(t), 0); f = nrm(f - LEAN * (f @ LEAN)); return np.stack([f, np.cross(LEAN, f), LEAN])

    def blade(s, turned=REST, pull=0.):
        """Outline of the brake blade where the index finger crosses it, in the frame of the bar inside the fist (forward, up; metres). turned: how far the knuckles point down against the bike (degrees)."""
        w = s.zindex / CM; run = V(-.07, .03, 1.); mean = [(z, V(*np.mean(q, 0), z)) for z, q in BLADE]; z, m = min(mean, key=lambda c: abs(c[1] @ LEAN - w)); q = np.array([(a, b, z) for a, b in dict(BLADE)[z]]); q = q + np.outer((w - q @ LEAN) / (run @ LEAN), run); q[:, :2] += np.outer((q[:, 2] + PIVOT) * math.sin(pull), V(-.8387, .5446)); B = s.frame(turned); return np.stack([q @ B[0], q @ B[1]], 1) * CM

    def lever(s, turned=REST, pull=0., prior=(14, 46, 34), press=.0010, weight=(.035, .03, .035)):
        """Index finger on the blade: it comes over the top, the crease of its last joint (short fingers: the pad) lies on the upper front edge, the tip hangs in front of the blade."""
        from scipy.optimize import least_squares as LS
        o = np.nonzero((s.dig == 1) & (s.src[:, 1] > .9))[0]; o = o[(s.X[o] - s.P[0][0]) @ s.up[0] < .002]; s.zindex = (s.chain(0, (0, 40, 30), s.side[0])[0][2] - s.zero) @ s.axis; B = s.blade(turned, pull); h = hull(B); mid = (B.max(0) + B.min(0)) / 2; want = math.radians(47 - 28.4 - turned)
        def res(a):
            C, D, U, _ = s.chain(0, a[:3], s.side[0]); f, u, w = s.fuw(s.one(0, o, a[:3], s.side[0])); sd = inside(np.stack([f, u], 1), h); q = np.array(s.fuw(np.array([C[2] + (C[3] - C[2]) * a[3]])))[:2, 0]; v = q - mid; e = (math.atan2(v[1], v[0]) - want + math.pi) % (2 * math.pi) - math.pi; n = V(U[2] @ s.fwd, U[2][2]); free = min(0, s.low(np.hypot(f, u)) - RG)
            return np.r_[(s.low(sd, 6) + press) * 1000, e * 9, (1 - n @ nrm(v)) * 4, free * 1000, (a[:3] - np.array(prior)) * weight, (a[3] - .12) * 1.5, max(0, a[2] - .7 * a[1] - 12) * .25]      # the end joint never bends on its own
        r = min((LS(res, np.r_[V(*prior) + V(*g), .1], bounds=((-34, 16, 8, -.3), (80, 100, 75, .8)), diff_step=.01) for g in ((0, 0, 0), (-14, 12, 0), (8, -20, -8), (-16, -22, -6))), key=lambda r: r.cost); s.log.append(('lever', turned, pull, r.x.round(2), r.fun[:4].round(2), 'z', round(s.zindex * 100, 2))); return r.x[:3]

    # ---- shapes ----------------------------------------------------------------------------------------------------------------------
    def shape(s, ang, side, g, touch=True, soft=.0004):
        Y = s.fingers(s.X, ang, side); tw = s.tw[0][:, None]; Y = Y + tw * (s.thumb(s.X, g) - s.X)
        if touch:
            Y = s.heel(Y); C = [s.thumb_chain(g)[0]] + [s.chain(f, ang[f], side[f])[0] for f in range(4)]; Y = s.press(Y); Y = s.apart(Y, C); Y = s.press(Y)
        return Y

    def heel(s, Y, high=.0065):
        """Weight on the hands: the two pads of the heel swell out behind the bar and come down to its middle."""
        k = s.k * CM; f, u, w = s.fuw(Y); m = step(-.5, -2.2, f / k) * step(-8.6, -5.2, f / k) * step(.25, -.55, s.N[:, 2]) * (1 - np.clip(s.src[:, 1:].sum(1) * 1.3, 0, 1)) * (1 - step(.25, .8, s.tw[1])) * step(.9 * k, 2.4 * k, s.X[:, 0]); d = (m * high * s.k)[:, None] * (V(0, 0, -1) + .30 * s.fwd)
        for _ in range(5): d = .5 * d + .5 * (s.A @ d)
        return Y + d

    def press(s, Y, soft=.0005):
        """Flat where it lies on the rubber."""
        q = Y - s.bar; q = q - np.outer(q @ s.axis, s.axis); d = np.linalg.norm(q, axis=1); x = (d - RG) / soft; dn = RG + soft * np.logaddexp(0, x); dn = np.where(d < RG + .004, dn, d); u = q / np.maximum(d, 1e-9)[:, None]; m = u * (dn - d)[:, None]
        for _ in range(3): m = np.where((d < RG)[:, None], m, .5 * m + .5 * (s.A @ m))
        return Y + m

    def width(s):
        """Half the width of each finger at its four joints (thumb first)."""
        if hasattr(s, '_wd'): return s._wd
        out = []
        for a in range(5):
            C = np.array(s.T if a == 0 else s.P[a - 1]); o = np.nonzero((s.dig == a) & (s.src[:, a] > .9))[0]; q, t, i = near(s.X[o], C); lat = s.lat[a - 1] if a else nrm(np.cross(s.nail, C[3] - C[1])); w = np.abs((s.X[o] - q) @ lat); u = i + t; out.append([max(np.quantile(w[np.abs(u - j) < .3], .9), .004) if (np.abs(u - j) < .3).sum() > 5 else np.nan for j in (0, 1, 1.5, 2, 2.6)])
        W = np.array(out); W[:, 0] = np.where(np.isnan(W[:, 0]), W[:, 1], W[:, 0]); s._wd = W; return W

    def apart(s, Y, C, gap=.0006, soft=.0004):
        """Neighbouring fingers press each other flat instead of running through each other."""
        W = s.width(); grid = np.array([0, 1, 1.5, 2, 2.6]); g = np.clip((s.src.max(1) - .5) * 2, 0, 1); M = np.zeros_like(Y)
        for a, b in ((1, 2), (2, 3), (3, 4), (0, 2), (0, 1)):
            for x, y in ((a, b), (b, a)):
                o = np.nonzero(s.dig == x)[0]; A_, B_ = np.array(C[x]), np.array(C[y]); q, t, i = near(Y[o], A_); p, t2, i2 = near(q, B_); e = p - q; D = np.linalg.norm(e, axis=1); e = e / np.maximum(D, 1e-9)[:, None]; ra, rb = np.interp(i + t, grid, W[x]), np.interp(i2 + t2, grid, W[y]); lim = D * ra / (ra + rb) - gap / 2; v = ((Y[o] - q) * e).sum(1); vn = lim - soft * np.logaddexp(0, (lim - v) / soft); on = (D < 1.25 * (ra + rb)) & (v > lim - .003); M[o] += e * (np.where(on, vn - v, 0) * g[o])[:, None]
        for _ in range(2): M = .5 * M + .5 * (s.A @ M)
        return Y + M


def near(X, C):
    """Nearest point on a chain of joints: point, share along its bone, number of the bone."""
    best = np.full(len(X), 1e9); q = np.zeros_like(X); t_, i_ = np.zeros(len(X)), np.zeros(len(X), int)
    for i in range(len(C) - 1):
        d = C[i + 1] - C[i]; t = np.clip((X - C[i]) @ d / (d @ d), 0, 1); p = C[i] + t[:, None] * d; r = ((X - p) ** 2).sum(1); o = r < best; best[o] = r[o]; q[o] = p[o]; t_[o] = t[o]; i_[o] = i
    return q, t_, i_


def hull(P):
    """Convex outline → (n, 2) normals outwards and distances."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(P); return h.equations


def inside(X, h): return (X @ h[:, :2].T + h[:, 2]).max(1)
