"""The tunnel cut through a ridge of tuff, in two models with one origin: tuff_tunnel_14 = left half with everything the camera beside the lane sees, tuff_tunnel_14_r =
right half, only for the camera behind the rider. x 0 … 14, clear passage y -2.2 … +4.6, 5.8 m high in the middle.

Outside a ridge that the rain has worn, with a smoothed front around each mouth (raised band, ochre zigzag); inside flat walls and a vault with the strokes of the pick,
four ribs that were left standing (two of them meet where two tunnels follow one another), rooms, a mill stone that closed a passage, oil lamps in niches."""
import copy
import functools
import math
import numpy as np
import kit_kapadokya_parts as P
import kit_kapadokya_rock as R
import kit_mardin_parts as MP
import surf as S
from kit_kapadokya_parts import KK, MBK, once
from kit_kapadokya_rain import Land
from kit_kapadokya_less import fewer
from kit_kapadokya_rock import Face, fill, halve, hat, outline
from kit_street_race import over
from noise import fbm, step
from shape import arch_pts
from surf import sc

TL, YM, YL, YR, ZT, ZS = 14.0, 1.2, 4.6, -2.2, 5.8, 2.7                          # length, middle, left and right wall, crown, height at which the vault begins
A, RISE, OUT = YL - YM, ZT - ZS, .22                                             # half the width, height of the vault, so far the walls between the ribs lie behind the clear passage
RIBS = ((0.0, .60), (4.55, 5.10), (8.90, 9.45), (13.40, TL))


def signs(q):
    """Ochre zigzag between two lines round the mouth, washed out: what the people of the rocks painted over their doors."""
    y, z = np.abs(q.y - YM), q.z - ZS; up = z > 0; k = (A + RISE) / 2; d = (np.where(up, np.hypot(y / A, z / RISE), y / A) - 1) * k; t = np.where(up, np.arctan2(z / RISE, y / A) * k, z); w = np.abs((t / .36) % 1 - .5) * 2; e = .012
    m = np.maximum(step(np.abs(d - .435), .022 + e, .022), step(np.abs(d - .80), .022 + e, .022)); m = np.maximum(m, step(d, .47, .47 + e) * step((d - .47) / .27 - w, .06, -.02)); worn = .58 + .42 * step(q.fbm(2.2, 4, .62, 77), .34, .50); return [(m * worn * (np.abs(q.NG[:, 0]) > .7) * step(q.z, .2, .9), '#a2472a', .60)]


def mats():
    soot = [(x, YL + .1, 1.95, .75) for x in (3.95, 8.35, 12.75)] + [(x, YR - .1, 1.95, .75) for x in (2.5, 7.0, 11.4)]
    wall = R.tuff('ktunwall', 523, cut=1.0, crust=0, lichen=0, dust=.7, pitch=.085, fine=1.7, soot=soot, contrast=.9); dress = R.tuff('ktundress', 524, cut=.55, crust=.10, lichen=.25, dust=.7, pitch=.055); return wall, over(dress, 'ktunface', signs)


# ---------------------------------------------------------------------------------------------------- outside
@functools.lru_cache(1)
def hill():
    """The whole ridge with both mouths, before it is cut in two."""
    L = Land(-2.6, TL + 2.6, -8.4, 11.6, .10, floor=-4.6, seed=52); L.block(-.75, TL + .75, -6.3, 9.4, -4.6, 13.0, r=1.9, batter=.045, k=.5, lobes=.30, seed=3)
    for q in ((3.2, 5.8, 13.2, 3.8, .13, 41, None), (3.2, -2.75, 10.9, 3.2, .72, 42, .80), (10.8, 5.8, 12.0, 3.6, .13, 43, None), (10.8, -2.75, 11.2, 3.3, .13, 44, None)): L.cone(*q[:6], z0=6.6, lobes=.34, curve=1.06, k=.6, low=9, cap=q[6])
    L.weather(P.LOOK.dir, .75, fine=.2, benches=.42, edge=.09, mask=lambda x, y, z: 1 - .72 * np.exp(-((y - YM) / 4.4) ** 4 - np.clip((z - 7.0) / 1.2, 0, 9) ** 2) * (np.minimum(np.abs(x), np.abs(x - TL)) < 3)); q = MBK('hill', 521); k = KK(521, crust=.5, land=L, drip=[(3.2, -2.75, 9.4, 1.0)]); wall, dress = mats()
    f = Face(q, k.rock, [(7, 9.1), (-.05, 9.1), (-.05, -6.0), (TL + .05, -6.0), (TL + .05, 9.1), (7, 9.1)], 53, .52, r=3.25, depth=3.25, land=L, H=12.0, level=6.9, n=1750); near_ = lambda x, y: float(f.u[np.argmin(np.hypot(f.p[:, 0] - x, f.p[:, 1] - y))]); f.care = lambda V: np.interp(V[:, 2], (-4, -1.2, -.3), (.05, .25, 1.2)) * np.maximum(np.interp(V[:, 0], (1.5, 3.5, 11, 13.5), (1.0, .22, .14, .30)), np.interp(V[:, 2], (7.5, 8.5), (0, .75)))
    for x, to in ((0.0, 180), (TL, 0)):
        p = f.panel(near_(x, YM), 2 * A + 2.1, -1.0, ZT + 1.35, dress, side=k.cut, inset=.10, rise=RISE + .9, to=to); p.o = np.array([x + .03 * (x > 0), YM, 0.0])                         # the end reaches a little into the next tunnel: no crack
        with p.at(q): P.band(q, -A - .05, -.95, 2 * A + .10, ZT + 1.0, RISE + .05, 0, dress, .34, .075)
        p.holes.append((-A, A, -.95, ZT, RISE, None, .60))
    for y, z, w, h, kd in ((6.55, 3.1, .74, 1.15, 'glow'), (7.3, 6.2, .50, .70, 'dark'), (-4.0, 4.3, .60, .85, 'dark')):
        p = f.panel(near_(0, y), w + .46, z - .24, z + h + .34, k.cut, inset=.06, rise=w * .6)
        with p.at(q): p.holes.append(P.window(q, -w / 2, z, w, h, 0, k, kd))
    f.build(-4, f.H); X, Y = np.meshgrid(np.linspace(.75, TL - .75, 36), np.linspace(-4.85, 7.95, 40)); V = np.column_stack([X.ravel(), Y.ravel(), L.at('form', X.ravel(), Y.ravel()) - np.interp(np.minimum(np.minimum(X, TL - X), np.minimum(Y + 4.1, 7.2 - Y)).ravel(), (-.75, .7, 2.6), (.16, .10, .03))]); i = (np.arange(39)[:, None] * 36 + np.arange(35)).ravel(); T = np.concatenate([np.column_stack([i, i + 1, i + 37]), np.column_stack([i, i + 37, i + 36])]); V, T = fewer(V, T, 340); sid = q._sid(); [q.face(V[t], k.rock, None, .5, False, sid) for t in T]      # the top between the cones
    hat(q, 3.2, -2.75, float(L.at('form', 3.2, -2.75)) - .12, 1.35, k.basalt, 57, None, (5, -5), 40); return q, k


def take(b, q, side):
    """Puts what lies on one side of the plane y = YM into b. → points (x, z) at which faces were cut"""
    V = np.array(q.v); o = b._sid(); b._n = o + getattr(q, '_n', 0) + 2; cut = []
    for f, mi, uv, rn, sm in zip(q.f, q.mi, q.uv, q.rn, q.sm):
        p = V[f]; d = (p[:, 1] - YM) * side; m = q.mats[mi]; sm = sm + o if sm else 0
        if d.max() < 1e-5 or (p[:, 2].max() < -.9 and np.abs(p[:, 1] - YM).max() < A + 1.2): continue      # nothing below the road
        cut += [(float(a[0]), float(a[2])) for a, t in zip(p, d) if abs(t) < 1e-5]
        if d.min() > -1e-5: b.face(p, m, uv, rn, False, sm); continue
        Q, T = [], []
        for i in range(len(f)):
            j = (i + 1) % len(f)
            if d[i] >= 0: Q.append(p[i]); T.append(uv[i])
            if (d[i] >= 0) != (d[j] >= 0): t = d[i] / (d[i] - d[j]); c = p[i] + (p[j] - p[i]) * t; Q.append(c); T.append(tuple(np.array(uv[i]) * (1 - t) + np.array(uv[j]) * t)); cut.append((float(c[0]), float(c[2])))
        if len(Q) > 2: b.face(Q, m, T, rn, False, sm)
    b.lights = getattr(b, 'lights', []) + [l for l in getattr(q, 'lights', []) if (l[0][1] - YM) * side > 0]; return cut


# ---------------------------------------------------------------------------------------------------- inside
ARC = [(x, z) for x, z in arch_pts(-A, A, ZS, RISE, 12)][6:][::-1]                # right half of the arch, from the wall up to the crown


def profile(e=0.0):
    """(metres from the middle, z) of the inside from below the road up to the crown; e: so much further out."""
    return np.array([(A + e, -4.0), (A + e, -.5), (A + e, 1.1)] + [(x * (A + e) / A, ZS + (z - ZS) * (RISE + e) / RISE) for x, z in ARC])


def grid(b, Q, m, to, sid=None):
    """Points Q[i][j] → skin whose visible side looks towards to(p)."""
    sid = b._sid() if sid is None else sid; Q = np.asarray(Q, float); c = (Q[:-1, :-1] + Q[1:, 1:]) / 2; n = np.cross(Q[1:, 1:] - Q[:-1, :-1], Q[1:, :-1] - Q[:-1, 1:]); w = np.array([[to(p) for p in r] for r in c], float); flip = float((n * w).sum()) < 0
    for i in range(len(Q) - 1):
        for j in range(len(Q[0]) - 1): f = (Q[i][j], Q[i][j + 1], Q[i + 1][j + 1], Q[i + 1][j]); b.face(f[::-1] if flip else f, m, None, .5, False, sid)


def rib(b, x0, x1, s, m, seed, sides='fib'):
    """An arch left standing, cut by eye. sides: f = towards x = 0, i = inner band, b = the other side"""
    r = np.random.default_rng(seed); c = .05; S_ = [(x0, OUT + .14), (x0, c), (x0 + c, 0), (x1 - c, 0), (x1, c), (x1, OUT + .14)]; pr = [profile(e) for _, e in S_]; n = len(pr[0]); jx, je = r.normal(0, .012, (n, 6)), np.abs(r.normal(0, .010, (n, 6))); je[-1] = 0
    for w, j, d in (('f', 2, .04), ('b', 3, -.04)):                            # the ribs at the mouths end in the reveal of the mouth: no slit of light
        if sides == w: e = -.008 * (w == 'f'); S_[j] = (S_[j][0] + d, e); pr[j] = profile(e); je[:, j] = 0
    Q = np.array([[(S_[j][0] + jx[i, j] * (0 < j < 5), YM + s * (pr[j][i][0] + je[i, j]), pr[j][i][1]) for j in range(6)] for i in range(n)])
    for j, w, to in ((0, 'f', (-1, 0, 0)), (1, 'f', (-1, -s, 0)), (2, 'i', None), (3, 'b', (1, -s, 0)), (4, 'b', (1, 0, 0))):
        if w in sides: grid(b, Q[:, j:j + 2], m, (lambda p: (0, YM - p[1], 2.4 - p[2])) if to is None else (lambda p, to=to: to))


def front(b, w, z0, z1, holes, m, side):
    """Flat wall cut into the rock (at y = 0, seen from the street side) with openings and their reveals."""
    A_ = outline((0, w, z0, z1), .9); H = [outline(h, .3) for h in holes]
    for _ in range(6):
        T, bad = fill(A_, H)
        if not any(bad): break
        A_, H = halve(A_, bad[0]), [halve(h, q) for h, q in zip(H, bad[1:])]
    X = np.concatenate([A_, *H]); [b.face([(float(X[i][0]), 0.0, float(X[i][1])) for i in t], m, None, .5) for t in T]; b.quad((0, 0, -4), (w, 0, -4), (w, 0, z0), (0, 0, z0), m)
    for h, q in zip(holes, H):
        sm = b._sid(); top = h[3] - h[4] - 1e-6
        for (a, z), (c, y) in zip(q, np.roll(q, -1, 0)): b.face(((a, 0, z), (c, 0, y), (c, h[6], y), (a, h[6], z)), side, None, .5, False, sm if z >= top and y >= top and h[4] else 0)


def back(b, h, m, e=.02): b.quad((h[0] - e, h[6], h[2] - e), (h[1] + e, h[6], h[2] - e), (h[1] + e, h[6], h[3] + e), (h[0] - e, h[6], h[3] + e), m)


def lamp(b, x, k, m, z=1.45):
    """Niche with a clay oil lamp. → opening"""
    h = (x - .19, x + .19, z, z + .56, .19, None, .22); back(b, h, m); b.lathe([(.045, 0), (.080, .028), (.030, .065), (0, .06)], k.clay, 7, x, .09, z); fl = once('kflame', lambda: S.flat('kflame', '#ffc873', .5, .05, emit=2.2, dirt=0)); b.lathe([(.0, 0), (.019, .03), (.011, .065), (0, .10)], fl, 5, x + .035, .07, z + .055)
    b.light(x, .02, z + .24, '#ffae5a', .24, .05); b.light(x, -.42, z + .42, '#ffb064', 1.7, .16); return h


def millstone(b, x, z, k, m, r=.86, t=.24):
    """The round stone that was rolled in front of a passage and could only be moved from inside."""
    with b.at(x=x, y=.045, z=z + r, rx=90): b.lathe([(r, 0), (r, t - .04), (r - .04, t), (.16, t), (.11, t - .02), (.09, t - .10)], m, 20); b.face([(.09 * math.cos(a), .09 * math.sin(a), t - .10) for a in np.linspace(0, 2 * math.pi, 9)[:-1]], k.dark, None, .5)


def rooms(b, i, s, w, k, m):
    """What the wall of bay i holds. s: 1 = left, -1 = right; local x runs to the right when one looks at the wall → openings"""
    if s > 0 and i == 0:                                                       # a place to rest: bench of rock with cushions in a deep arch
        h = (.55, 2.75, .44, 2.25, .90, None, .80); back(b, h, m); [MP.cushion(b, .95 + .71 * j, .42, .44, .66, .62, .13, MP.fabric(3 * j), n=3) for j in range(3)]; [MP.cushion(b, .95 + .71 * j, .70, .56, .60, .16, .36, MP.fabric(3 * j + 1), n=3) for j in range(3)]; MP.hang_rug(b, 1.20, 2.10, .02, .45, k, 3, .34, over=.2, thick=.03, n=4, fringe=False); return [h, lamp(b, w - .60, k, m)]
    if s > 0 and i == 1:                                                       # passage into the depth, the mill stone beside it
        h = (1.70, 2.62, .03, 1.92, .46, None, 1.5); b.quad((1.6, 1.5, -.1), (2.72, 1.5, -.1), (2.72, 1.5, 2.0), (1.6, 1.5, 2.0), k.dark); b.light(2.35, 1.15, 1.35, '#ffa850', .9, .1); millstone(b, .83, 0.0, k, m); MP.jar(b, w - .42, -.02, .24, k, .82, 9); return [h, lamp(b, w - .55, k, m)]
    if s > 0:                                                                  # store: two rows of niches with wine jars
        H = [(.40 + .74 * j, .94 + .74 * j, z, z + .66, .27, None, .46) for z in (.42, 1.34) for j in range(3)]
        for n, h in enumerate(H):
            back(b, h, m)
            if n != 2: c = (h[0] + h[1]) / 2; q = .9 + .12 * (n % 3); b.lathe([(.06, 0), (.155 * q, .16), (.150 * q, .27), (.075, .36), (.068, .40), (.092, .43), (.05, .42), (0, .39)], MP.clay(('#b97a52', '#a56a46', '#c58a60')[n % 3]), 8, c, .22, h[2])
        return H + [lamp(b, w - .65, k, m)]
    if i == 1: h = (.45, 1.85, .40, 2.0, .62, None, .55); back(b, h, m); MP.jar(b, .85, .28, .40, k, .78, 9); MP.jar(b, 1.40, .30, .40, k, .60, 8, handles=False); return [h, lamp(b, w / 2 + .75, k, m)]
    return [lamp(b, w / 2, k, m)]


def bulb(b, x, y, z, k):
    b.tube([(x, y, z + .02), (x, y, z - .20)], .007, k.iron, 3); b.lathe([(.11, -.02), (.05, .035), (.02, .07)], k.iron, 8, x, y, z - .26); b.lathe([(0, -.12), (.045, -.085), (.05, -.045), (.028, 0)], once('kbulb', lambda: S.flat('kbulb', '#ffd9a0', .3, .02, emit=2.2, dirt=0)), 6, x, y, z - .26); b.light(x, y, z - .80, '#ffcb94', 2.7, .22)


def kerb(b, s, m, top, over=.12):
    """Low bench of rock that was left standing along the foot of the wall: it covers the ground between the lane and the wall. The same section at both ends, so that
    two tunnels join; top: height above the lane, over: so far it reaches from the clear passage over the border of the lane."""
    r = np.random.default_rng(97 + (s < 0)); X = np.concatenate([[0, .35], np.arange(1.25, TL - .8, .95) + r.uniform(-.16, .16, len(np.arange(1.25, TL - .8, .95))), [TL - .35, TL]]); S_ = [(-over, -.25), (-over, top - .055), (-over + .05, top), (OUT + .10, top + .02)]
    Q = [[(x, YM + s * (A + e + (d if j < 3 else 0)), z + (h if j else 0)) for j, (e, z) in enumerate(S_)] for x, d, h in [(x, *((0, 0) if i in (0, len(X) - 1) else (r.normal(0, .012), r.normal(0, .012)))) for i, x in enumerate(X)]]
    grid(b, Q, m, lambda p: (0, YM - p[1], 2.4 - p[2]))
    for i, d in ((0, -1), (-1, 1)):
        c = [Q[i][0], Q[i][1], Q[i][2], Q[i][3], (Q[i][3][0], Q[i][3][1], -.25)]; v = np.array(c, float); n = np.cross(v[1] - v[0], v[3] - v[0]); b.face(c if n[0] * d > 0 else c[::-1], m, None, .5)


def inset(V, F, d=.015):
    """The outline of flat faces that stand in a plane y = const (F: lists of points of V), drawn in by d: their edges lie on the skin of the model otherwise and shine through it."""
    key = lambda i: (round(V[i][0], 3), round(V[i][2], 3)); P = [np.array([key(i) for i in f]) for f in F]; use = {}; push = {}
    def inside(q, k):
        A, B = P[k], np.roll(P[k], -1, 0); up = (A[:, 1] > q[1]) != (B[:, 1] > q[1]); A, B = A[up], B[up]; return (np.sum(A[:, 0] + (q[1] - A[:, 1]) / (B[:, 1] - A[:, 1]) * (B[:, 0] - A[:, 0]) > q[0]) % 2) == 1
    for f in F:
        for i, j in zip(f, list(f[1:]) + [f[0]]): e = frozenset((key(i), key(j))); use[e] = use.get(e, 0) + 1
    for k, f in enumerate(F):
        for i, j in zip(f, list(f[1:]) + [f[0]]):
            a, b = np.array(key(i)), np.array(key(j)); l = np.linalg.norm(b - a)
            if l < 1e-6 or use[frozenset((key(i), key(j)))] > 1: continue
            n = np.array((a[1] - b[1], b[0] - a[0])) / l; m = (a + b) / 2; n = n if inside(m + n * .0004, k) else -n
            if any(inside(m - n * .002, q) for q in range(len(F)) if q != k): continue      # another of the faces lies there: no outline
            for t in (key(i), key(j)): push.setdefault(t, []).append(n)
    out = {}
    for f in F:
        for i in f:
            N = push.get(key(i))
            if N: n = np.mean(N, 0); l = np.linalg.norm(n); n = n / max(l, 1e-6) * min(d / max(l, .4), 2 * d); out[i] = (V[i][0] + n[0], V[i][1], V[i][2] + n[1])
    return out


def half(name, s):
    b = MBK(name, 520 + (s < 0)); q, k = hill(); wall, dress = mats(); cut = take(b, q, s); low = [(RIBS[0][1] - .10, ZT + .07)]; kerb(b, s, wall, .25 if s > 0 else .13)
    for i, (x0, x1) in enumerate(RIBS): rib(b, x0, x1, s, dress if i in (0, 3) else wall, 90 + i, 'b' if i == 0 else 'f' if i == 3 else 'fib')
    for i in range(3):
        x0, x1 = RIBS[i][1] - .02, RIBS[i + 1][0] + .02; w = x1 - x0
        with b.at(x=x0 if s > 0 else x1, y=YM + s * (A + OUT), rot=0 if s > 0 else 180): front(b, w, -.5, ZS, rooms(b, i, s, w, k, wall), wall, wall)
        U = profile(OUT)[3:]; X = np.linspace(x0, x1, 8); V = np.array([[(x, YM + s * y, z) for x in X] for y, z in U]); N = np.array([(y / A, max(z - ZS, 0) / RISE) for y, z in U]); N /= np.linalg.norm(N, axis=1, keepdims=True); W = V.reshape(-1, 3).astype(np.float32); d = (.16 * (fbm(W, .8, 3, .55, 31) - .5) + .09 * (fbm(W, 2.3, 2, .5, 32) - .5)).reshape(len(U), -1); d[0] = 0; V[:, :, 1] += s * N[:, None, 0] * d; V[:, :, 2] += N[:, None, 1] * d; V[-1, :, 1] = YM; low += [(float(x), float(z)) for x, _, z in V[-1]] + [(RIBS[i + 1][0] + .10, ZT + .07), (RIBS[i + 1][1] - .10, ZT + .07)]; grid(b, V, wall, lambda p: (0, YM - p[1], 2.4 - p[2]))
    if s > 0:
        # the rock over the crown where the other half is left out: strata with the marks of the saw
        o = sorted({(max(round(x, 3), .04), round(z, 3)) for x, z in cut if z > ZT - .01}, key=lambda p: math.atan2(p[1] - 6.05, p[0] - 7.0) % (2 * math.pi) if p[1] > 6.05 or p[0] < 7 else math.atan2(p[1] - 6.05, p[0] - 7.0)); b.face([(x, YM, z) for x, z in low[:-1] + o], k.cut, None, .5)
        X = np.linspace(.3, TL - .3, 10); b.tube([(x, YM + .16, ZT - .06 - (.11 if i % 2 else 0)) for i, x in enumerate(X)], .015, k.iron, 4); [bulb(b, x, YM + .16, ZT - .14, k) for x in (2.6, 7.0, 11.4)]
        r = b.r; P.stones(b, [(-1.1 - .4 * r.random(), YL + .9 + .5 * i, 0, .20 + .22 * r.random()) for i in range(3)], k.rock, 5); P.tufts(b, [(-1.0 - .2 * i, YL + .75 + .62 * i, 0) for i in range(4)], k, .45)
    else: P.stones(b, [(-1.0, YR - .8, 0, .30), (-1.35, YR - 1.4, 0, .22)], k.rock, 9); P.tufts(b, [(-1.0 - .15 * i, YR - .7 - .6 * i, 0) for i in range(3)], k, .45)
    with b.at(x=-.02, y=YM + s * (A + .66), rot=-90): MP.lantern(b, 0, 0, 3.15, k, 1.35)
    # the halves overlap by 3 mm, and the sawn faces of the left one lie 3 cm inside it and end 1.5 cm under its skin: neither a slit nor an edge may show at the crown
    flat = [all(abs(b.v[i][1] - YM) < 1e-4 for i in f) for f in b.f]; other = {i for f, q in zip(b.f, flat) if not q for i in f}
    if s < 0: b.v = [(x, YM + .003, z) if abs(y - YM) < 1e-4 else (x, y, z) for x, y, z in b.v]
    else:
        for i in {i for f, q in zip(b.f, flat) if q for i in f} - other: b.v[i] = (b.v[i][0], YM + .03, b.v[i][2])
        for i, q in inset(b.v, [list(f) for f, q in zip(b.f, flat) if q]).items():
            if i not in other: b.v[i] = q
    b.extras = dict(kind='tunnel', wall=TL, clear=[YR, YL, ZT]); return b


def tuff_tunnel_14(name='tuff_tunnel_14'): return half(name, 1)
def tuff_tunnel_14_r(name='tuff_tunnel_14_r'): return half(name, -1)


# ---------------------------------------------------------------------------------------------------- how it is baked
def shine(L0, m, extra):
    """Inside there is no sun and only half of the daylight (tunnels follow one another, the eye gets used to the bright valley); the cut over the crown is lit as if the
    other half did not exist, for it is only seen without it."""
    from bake import scene_of
    alone = scene_of(m, extra)

    def light(sc, look, P, N, NG, n_sun, n_sky, sizes, near, seed):
        y = np.abs(P[:, 1] - YM); cut = (y < .035) & (np.abs(NG[:, 1]) > .9) & (P[:, 2] > ZT - .05); inn = ~cut & (((P[:, 0] > .02) & (P[:, 0] < TL - .02)) | ((np.abs(NG[:, 0]) < .5) & (P[:, 0] > -.01) & (P[:, 0] < TL + .05) & (y < A + .02))) & (y < A + 2) & ((np.hypot(y / (A + .45), np.maximum(P[:, 2] - ZS, 0) / (RISE + .45)) < 1) | (P[:, 2] < 2.4)); dim = copy.copy(look); dim.sun = look.sun * 0; dim.power = look.power * .55; alone.relief = sc.relief; out = None
        for k, s, l in ((~inn & ~cut, sc, look), (inn, sc, dim), (cut, alone, look)):
            if not k.any(): continue
            r = L0(s, l, P[k], N[k], NG[k], n_sun, n_sky, sizes[k], near, seed); out = out or [np.zeros((len(P), *a.shape[1:]), a.dtype) for a in r]
            for o, a in zip(out, r): o[k] = a
        out[0][inn] = 0; return out
    return light


def weight(d):
    c = d.V[d.tri].mean(1); n = d.fn; inside = np.array(['tunwall' in x.name for x in d.mats])[d.mat] | ((c[:, 0] > .05) & (c[:, 0] < TL - .05) & (np.abs(c[:, 1] - YM) < A + .3) & (c[:, 2] < ZT + .3)); k = np.where(inside, np.interp(c[:, 2], (-.5, 0, 3.0, 5.6), (.3, 1.3, 1.1, .75)), .70); k = np.where((n[:, 0] < -.5) & ~inside, 1.15, k); k = np.where((n[:, 0] > .5) & (c[:, 0] > 7) & ~inside, .30, k); return np.where(c[:, 2] < -.3, k * .35, k)


def tunnel_kw(m):
    s = 1 if not m.name.endswith('_r') else -1; other = half('other', -s).mesh(); g = P.ground_plate(-.01, -16, 32, -9, 14, '#bfa183'); c = [(x, y, z) for x in (-34, -18, -9, -4, -1, 2, 5, 8, 11) for y, z in ((-1.2, 1.9), (0, 2.8), (1.4, 3.6))]; c += [(x, y, z) for x in (-6, 0, 5, 10, 16, 20) for y, z in ((-9, 2), (-12, 4.5), (-17, 7))] + [(-12, -5, 3), (-20, -9, 6), (22, -8, 4)] if s > 0 else [(18, 0, 3), (-14, -7, 4), (-6, -8, 5)]
    c += [(x, y, z) for x in (-70, -52, -38, -28, -20, -13) for y in (-1.5, 1.5) for z in (7, 11, 16, 22)]                                                # from the terrace and the jump before it one looks down on its top
    return dict(extra=(other, g), cams=np.array(c, np.float32), weight=weight, low=.9, relief=True, shine=lambda L0: shine(L0, m, (g,)))
