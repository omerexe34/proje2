"""Kit "kapadokya_things", part 3: the potters' lane. Red clay from the river, thrown on the wheel: jars, jugs, the ring-shaped jug of the region, bowls and
painted plates; a dry tree full of pots, another full of blue glass eyes; pumpkins and crates of grapes.
All profiles are (radius, height) for a height of 1; vessels are turned parts whose uv is (turns, metres along the profile)."""
import math
import numpy as np
import kit_street_parts as P
import surf as S
from noise import cells, fbm, rand, step
from shape import B
from surf import C, Mat, mix, sat, sc

CLAY = {'red': '#b5623a', 'pale': '#cf9a6c', 'dark': '#8a4128', 'black': '#5f463a', 'cream': '#dcc4a0'}
SLIP, IRON, COBALT, TURQ, OLIVE, OCHRE, WHITE, WINE = '#ead9b8', '#3a2019', '#1f3f8f', '#2f9aa0', '#6d7a35', '#d69a2f', '#efe8da', '#7d1f2b'
_M = {}


# ==================================================================================================== materials
def painted(u, v, kind, a, b, n):
    """Brush patterns in a band: u turns, v from a to b metres → coverage 0..1."""
    w = b - a; y = (v - a) / w; on = (y > 0) & (y < 1); x = u * n; f = (x % 1) - .5
    if kind == 'line': return on * 1.0
    if kind == 'wave': return on * step(np.abs(y - .5 - .30 * np.sin(x * 2 * math.pi)), .20, .12)
    if kind == 'zig': return on * step(np.abs(y - np.abs(f) * 2 * .8 - .1), .20, .12)
    if kind == 'dots': return on * step(np.hypot(f * w * 2.2 / w, (y - .5)), .34, .26)
    if kind == 'comb': return on * step(np.abs(f), .20, .12)
    if kind == 'leaf': k = np.abs(f) * 2; t = y; return on * step(k - .62 * np.sin(np.clip(t, .001, .999) * math.pi) ** .9, .06, -.04) * (1 - step(np.abs(k), .07, .03) * .9)
    if kind == 'spiral': r = np.hypot(f, (y - .5)); th = np.arctan2(y - .5, f); return on * step(np.abs(((r * 5.2 - th / (2 * math.pi)) % 1) - .5), .17, .27) * step(r, .5, .44)
    if kind == 'net': return on * np.maximum(step(np.abs(((x + y) % 1) - .5), .10, .05), step(np.abs(((x - y) % 1) - .5), .10, .05))
    return on * 0.0


TAU = 2 * math.pi


def clay(key, color='red', bands=(), glaze=None, seed=0):
    """Thrown clay: turning marks, bands of slip and iron (kind, from, to, colour, repeats), pale lime at the foot. glaze: colour of a glass coat."""
    if key in _M: return _M[key]
    base = C(CLAY.get(color, color)); g = None if glaze is None else C(glaze)
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; s = seed * 7 + 1; r = q.rnd; n = q.fbm(5, 4, .6, s); fi = q.fbm(46, 3, .6, s + 1); big = q.fbm(1.4, 3, .6, s + 2); ring = np.sin(v * 2 * math.pi / .017 + 2 * n) * .5 + .5; c = sc(np.broadcast_to(base if g is None else g, (q.n, 3)), (.80 + .30 * n) * (.86 + .28 * r) * (.93 + .14 * ring)); c = mix(c, c * np.array((1.12, .96, .82), np.float32), step(big, .4, .7) * .6); h = ring * .0011 + n * .002; ro = np.full(q.n, .78 if g is None else .12, np.float32)
        for kind, a, b_, col, k in bands: m = painted(u, v + (fi - .5) * .006, kind, a, b_, k) * step(fi + .35 * n, .22, .38); c = mix(c, sc(np.broadcast_to(C(col), (q.n, 3)), .82 + .34 * n), m * .94)
        if g is None: k = step(q.fbm(7, 5, .65, s + 4), .60, .74) * .38; c = mix(c, C('#dccbb0') * .8, k); c = mix(c, c * .45, step(q.fbm(2.6, 4, .6, s + 5), .66, .80) * .5)
        c = sc(c, 1 - .50 * step(q.ao, .12, .85)); c = mix(c, c * 1.30 + .012, q.edge * .5); return dict(c=c, h=h, rough=ro)
    m = Mat('clay_' + key, f, avg=(base if g is None else g) * .85, rough=.78 if g is None else .12, spec=.28 if g is None else .9); _M[key] = m; return m


def ware(i):
    """The potter's range: twelve kinds of clay and paint."""
    L = (('red', ()), ('pale', (('line', .30, .315, IRON, 1), ('line', .34, .345, IRON, 1), ('zig', .36, .42, IRON, 14), ('line', .43, .445, IRON, 1))), ('dark', (('line', .24, .26, SLIP, 1), ('wave', .27, .33, SLIP, 9), ('line', .34, .36, SLIP, 1))), ('red', (('line', .22, .235, SLIP, 1), ('leaf', .25, .36, SLIP, 12), ('line', .375, .39, SLIP, 1), ('dots', .10, .14, SLIP, 20))),
         ('cream', (('line', .20, .21, WINE, 1), ('spiral', .22, .34, IRON, 7), ('line', .35, .36, WINE, 1), ('comb', .37, .40, WINE, 30))), ('red', (('net', .20, .32, IRON, 16), ('line', .185, .20, IRON, 1), ('line', .32, .335, IRON, 1))), ('black', (('line', .25, .258, SLIP, 1), ('zig', .27, .33, SLIP, 18), ('line', .345, .353, SLIP, 1))), ('pale', (('spiral', .16, .30, WINE, 6), ('line', .14, .152, WINE, 1), ('line', .31, .322, WINE, 1), ('dots', .33, .36, WINE, 24))),
         (TURQ, (('line', .26, .275, WHITE, 1), ('leaf', .29, .38, COBALT, 12), ('line', .39, .405, WHITE, 1)), TURQ), (COBALT, (('leaf', .20, .33, WHITE, 10), ('dots', .35, .39, OCHRE, 18), ('line', .18, .19, WHITE, 1)), COBALT), (WHITE, (('leaf', .18, .31, COBALT, 10), ('wave', .33, .37, TURQ, 12), ('line', .165, .175, COBALT, 1), ('line', .385, .395, COBALT, 1), ('dots', .09, .13, WINE, 16)), WHITE), (OLIVE, (('line', .2, .22, OCHRE, 1), ('wave', .24, .30, OCHRE, 10)), OLIVE))
    i %= len(L); return clay(f'w{i}', L[i][0], L[i][1], L[i][2] if len(L[i]) > 2 else None, i)


def dark(): return P.plain('potinside', '#2a1a14', .9, .1, vary=.1)


def plate_art(seed):
    """Painted plate (uv −1 … 1): a flower or star in the middle, a wreath, a rim. Own drawings in the colours of the region's tiles."""
    r = np.random.default_rng(seed); pal = [C(c) for c in (COBALT, TURQ, '#b8322a', OCHRE, OLIVE, WINE)]; o = r.permutation(6); A, B2, D = pal[o[0]], pal[o[1]], pal[o[2]]; n1, n2 = int(r.choice([6, 8, 10])), int(r.choice([12, 16, 18])); gr = C(WHITE) if seed % 4 else pal[o[3]] * .9; inv = seed % 4 == 0
    def f(x, y):
        d = np.hypot(x, y); t = np.arctan2(y, x) / (2 * math.pi) % 1; c = np.broadcast_to(gr, (len(x), 3)).copy(); W_ = C(WHITE) if inv else A
        def put(m, col): nonlocal c; c = mix(c, col, np.clip(m, 0, 1))
        put(step(np.abs(d - .93), .06, .05), A if not inv else B2); put(step(np.abs(d - .84), .012, .006), W_); q = (t * n2) % 1 - .5; put(step(np.hypot(q * d * 2 * math.pi / n2, (d - .74)), .058, .046), B2); put(step(np.hypot(q * d * 2 * math.pi / n2, (d - .74)), .026, .016), C(WHITE)); q2 = (t * n2 + .5) % 1 - .5; put(step(np.hypot(q2 * d * 2 * math.pi / n2 * 1.4, (d - .74) * .8), .034, .024), D); put(step(np.abs(d - .64), .010, .005), W_)
        q = np.abs((t * n1) % 1 - .5) * 2; pt = .60 * (1 - q ** 1.5 * .75); put(step(d - pt, .012, -.004), A); put(step(d - pt * .78, .012, -.004), C(WHITE) if not inv else D); q3 = np.abs((t * n1 + .5) % 1 - .5) * 2; p3 = .44 * (1 - q3 ** 1.2 * .8); put(step(d - p3, .012, -.004), D if not inv else C(WHITE)); put(step(d, .13, .12), B2); put(step(d, .06, .05), C(WHITE)); return c
    return f


def platemat(seed):
    k = f'plate{seed}'
    if k in _M: return _M[k]
    art = plate_art(seed)
    def f(q):
        x, y = q.uv[:, 0] * 2 - 1, q.uv[:, 1] * 2 - 1; n = q.fbm(9, 3, .6, seed); c = sc(art(x, y), .90 + .16 * n); c = sc(c, 1 - .4 * step(q.ao, .1, .8)); return dict(c=c, h=.0006 * n, rough=.14)
    _M[k] = Mat('ware_' + k, f, avg='#9a8f86', rough=.14, spec=.9); _M[k].dens = 1.4; return _M[k]


# ==================================================================================================== vessels
JAR = ((.40, 0), (.45, .03), (.80, .28), (1.0, .52), (.95, .66), (.70, .80), (.45, .885), (.46, .94), (.57, .985), (.44, 1.0), (.36, .93))
AMPHORA = ((.30, 0), (.34, .02), (.40, .05), (.78, .32), (1.0, .56), (.93, .68), (.58, .80), (.34, .86), (.31, .93), (.46, .985), (.36, 1.0), (.25, .93))
JUG = ((.55, 0), (.62, .02), (.95, .24), (1.0, .40), (.86, .56), (.52, .70), (.36, .78), (.34, .88), (.48, .97), (.40, 1.0), (.27, .92))
VASE = ((.42, 0), (.48, .02), (.66, .18), (.92, .42), (1.0, .60), (.78, .76), (.50, .85), (.48, .92), (.70, 1.0), (.62, 1.0), (.42, .92))
BOWL = ((.40, 0), (.46, .06), (.44, .12), (.74, .40), (.95, .80), (1.0, 1.0), (.95, 1.0), (.68, .46), (0, .20))
POTX = ((.62, 0), (.66, .02), (.96, .34), (1.0, .55), (.88, .78), (.72, .88), (.78, .96), (.88, 1.0), (.78, 1.0), (.66, .90))
CUP = ((.62, 0), (.70, .05), (.90, .45), (.86, .80), (1.0, 1.0), (.90, 1.0), (.74, .60), (0, .55))


def simpler(prof, wide, tol):
    """The same outline with fewer points: none lies further than tol (share of the height) from the full one."""
    q = np.array([(a * wide, c) for a, c in prof]); keep = [0, len(q) - 1]
    def go(i, j):
        if j - i < 2: return
        d = q[j] - q[i]; L = np.linalg.norm(d) + 1e-9; e = np.abs((q[i + 1:j, 0] - q[i, 0]) * d[1] - (q[i + 1:j, 1] - q[i, 1]) * d[0]) / L; k = i + 1 + int(e.argmax())
        if e.max() > tol: keep.append(k); go(i, k); go(k, j)
    top = int(q[:, 1].argmax()); keep.append(top); go(0, top); go(top, len(q) - 1); return tuple(prof[i] for i in sorted(set(keep)))


def vessel(b, x, y, z, h, prof=JAR, wide=.33, mat=None, n=12, handles=0, rot=0, rx=0, ry=0, k=1.0, uvk=None, tol=.008):
    """A turned pot h high; wide: largest radius as a share of the height; handles 0, 1 (jug) or 2 (jar). The paint follows the size (uvk)."""
    m = mat or ware(0); r = h * wide; uvk = uvk or .62 / h; prof = simpler(prof, wide, tol) if tol else prof
    with b.at(x=x, y=y, z=z, rot=rot, rx=rx, ry=ry):
        i0 = len(b.uv); P.turn(b, [(a * r, c * h) for a, c in prof], m, n)
        for i in range(i0, len(b.uv)): b.uv[i] = [(u, v * uvk) for u, v in b.uv[i]]
        a, c = prof[-1]
        if a > 0: A = np.arange(n) * 2 * math.pi / n; b.face([(a * r * math.cos(t), a * r * math.sin(t), c * h) for t in A], dark())
        wall = lambda c, deep: max(a0 + (a1 - a0) * (c - c0) / (c1 - c0) for (a0, c0), (a1, c1) in zip(prof[:-1], prof[1:]) if c0 != c1 and min(c0, c1) <= c <= max(c0, c1)) * r * math.cos(math.pi / n) - h * deep      # both ends of a handle lie inside the wall of this very pot
        for s in ((-1, 1)[:handles] if handles else ()):
            if handles == 2: q = [(s * wall(.70, .022), 0, h * .70), (s * r * 1.02, 0, h * .79), (s * r * .86, 0, h * .88), (s * wall(.895, .026), 0, h * .895)]
            else: q = [(s * wall(.54, .022), 0, h * .54), (s * r * 1.22, 0, h * .66), (s * r * 1.12, 0, h * .84), (s * wall(.885, .026), 0, h * .885)]
            i0 = len(b.uv); b.tube(q, h * .030, m, 5 if tol < .012 else 3)
            for i in range(i0, len(b.uv)): b.uv[i] = [(0.0, .02)] * len(b.uv[i])


def ringjug(b, x, y, z, h, mat, rot=0, n=16):
    """The jug of the region: a hollow ring that the server slips over the arm, with a spout and a foot."""
    r = h * .36; zc = z + h * .47
    with b.at(x=x, y=y, z=0, rot=rot):
        i0 = len(b.uv); b.tube([(r * math.sin(a), 0, zc - r * math.cos(a)) for a in np.arange(n) * 2 * math.pi / n], h * .115, mat, 8, closed=True)
        for i in range(i0, len(b.uv)): b.uv[i] = [(.25 * k, .25 + .02 * k) for k in range(len(b.uv[i]))]
        P.turn(b, [(h * .16, z), (h * .17, z + h * .02), (h * .09, z + h * .06)], mat, 10); P.turn(b, [(h * .07, zc + r * .95), (h * .055, zc + r + h * .10), (h * .085, zc + r + h * .17), (h * .05, zc + r + h * .16), (0, zc + r + h * .12)], mat, 9); b.tube([(0, 0, zc + r + h * .12), (h * .16, 0, zc + r + h * .13), (h * .22, 0, zc + r * .72)], h * .022, mat, 5)


def dish(b, x, y, z, r, seed=0, tilt=78, rot=0, n=14):
    """Plate, tilt 90 = standing upright with its face to −y, 0 = lying; (x, y, z) = its lowest point when it stands."""
    m = platemat(seed); A = np.arange(n) * 2 * math.pi / n
    with b.at(x=x, y=y, z=z, rot=rot, rx=tilt):
        with b.at(y=r):
            sid = b._sid(); rings = [(0, .005), (.64, .006), (1.0, .034)]; pt = lambda k, a, h: (k * r * math.cos(a), k * r * math.sin(a), h * (r / .2)); uv = lambda k, a: (.5 + .5 * k * math.cos(a), .5 + .5 * k * math.sin(a))
            for (k0, h0), (k1, h1) in zip(rings[:-1], rings[1:]):
                for i in range(n):
                    a, c = A[i], A[i] + 2 * math.pi / n
                    if k0 == 0: b.face((pt(0, 0, h0), pt(k1, a, h1), pt(k1, c, h1)), m, (uv(0, 0), uv(k1, a), uv(k1, c)), .5, False, sid)
                    else: b.face((pt(k0, a, h0), pt(k1, a, h1), pt(k1, c, h1), pt(k0, c, h0)), m, (uv(k0, a), uv(k1, a), uv(k1, c), uv(k0, c)), .5, False, sid)
            cl = clay('plateback', 'red'); [b.face((pt(1.0, A[i] + 2 * math.pi / n, .030), pt(1.0, A[i], .030), pt(.58, A[i], -.006), pt(.58, A[i] + 2 * math.pi / n, -.006)), cl, None, .5, False, sid + 1) for i in range(n)]; b.face([pt(.58, a, -.006) for a in A[::-1]], cl)      # the back must stay behind the bend of the front (.64)


# ==================================================================================================== dry trees
def deadbark(name='deadbark', a='#8d7a68', d='#453528'):
    """Bark of a tree that died long ago: grey, split along the grain, worn to bare silver wood on the upper sides. uv: u turns, v metres."""
    A, D = C(a), C(d)
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; p = np.column_stack([np.cos(u * 2 * math.pi) * 1.4, np.sin(u * 2 * math.pi) * 1.4, v * .55 + q.rnd * 9]).astype(np.float32); w = fbm(p, 1.3, 3, .5, 3); g = fbm(p * np.array((1, 1, .35), np.float32) + w[:, None] * .3, 6.5, 4, .62, 5); fi = q.fbm(60, 3, .6, 6); r = step(g, .30, .62); c = sc(mix(D, A, r), .76 + .44 * fi); bare = step(q.fbm(3.0, 4, .6, 8) + .22 * q.N[:, 2], .56, .70); c = mix(c, sc(np.broadcast_to(C('#b9aa98'), (q.n, 3)), .72 + .40 * g), bare * .8); li = step(q.fbm(9, 4, .62, 9), .62, .70); c = mix(c, C('#b59a4a') * .8, li * .45); c = sc(c, 1 - .4 * step(q.ao, .1, .8)); return dict(c=c, h=g * .016 * (1 - .6 * bare) + fi * .001, rough=.92)
    return Mat(name, f, avg=A * .75, rough=.92, spec=.15)


def branch(b, pts, rad, mat, n):
    """Tube along pts whose uv is (turns, metres)."""
    i0 = len(b.f); b.tube(pts, rad, mat, n); P_ = np.asarray(pts, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]; o = float(b.r.random() * 20); rn = float(b.r.random())
    for i in range(len(P_) - 1):
        for k in range(n): q = i0 + i * n + k; u = ((k / n, L[i] + o), ((k + 1) / n, L[i] + o), ((k + 1) / n, L[i + 1] + o), (k / n, L[i + 1] + o)); b.uv[q] = [u[j] for j in ((3, 2, 1, 0) if False else range(4))]; b.rn[q] = rn


def gnarl(b, pts, rad, mat, n=10, seed=0, twist=.55, deep=.15):
    """Stem of an old tree: a tube whose section is fluted and turns on its way up. uv as branch()."""
    P_ = np.asarray(P.spline(pts, 2), float); R_ = np.interp(np.linspace(0, 1, len(P_)), np.linspace(0, 1, len(rad)), rad); rg = np.random.default_rng(seed); ph = rg.uniform(0, 6.28, 3); D = np.gradient(P_, axis=0); D /= np.linalg.norm(D, axis=1, keepdims=True); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]; o = float(b.r.random() * 20); rn = float(b.r.random()); u = np.array([1.0, 0, 0]); rows = []
    for i, (q, d) in enumerate(zip(P_, D)): u = u - d * (u @ d); u /= np.linalg.norm(u); w = np.cross(d, u); s_ = L[i]; rows.append([q + (u * math.cos(t) + w * math.sin(t)) * R_[i] * (1 + deep * math.sin(2 * t + ph[0] + twist * 3 * s_) + deep * .75 * math.sin(3 * t + ph[1] - twist * 2 * s_) + deep * .5 * math.sin(5 * t + ph[2] + s_ * 3)) for t in np.arange(n) * 2 * math.pi / n])
    sid = b._sid()
    for i in range(len(rows) - 1):
        for k in range(n): j = (k + 1) % n; b.face((rows[i][k], rows[i][j], rows[i + 1][j], rows[i + 1][k]), mat, ((k / n, L[i] + o), ((k + 1) / n, L[i] + o), ((k + 1) / n, L[i + 1] + o), (k / n, L[i + 1] + o)), rn, False, sid)
    return P_


def roots(b, r0, mat, n=6, seed=0, far=.62):
    """Roots that run from the stem into the ground: thick and high at the stem, thin and winding outside."""
    rg = np.random.default_rng(seed)
    for i in range(n):
        a = 2 * math.pi * (i + rg.uniform(-.25, .25)) / n; q = rg.uniform(.75, 1.15) * far; w = rg.uniform(-.35, .35); d = lambda k, t: np.array([math.cos(a + t * w), math.sin(a + t * w), 0]) * k; branch(b, [d(r0 * .35, 0) + (0, 0, r0 * 1.9), d(r0 * 1.15, .2) + (0, 0, r0 * .62), d(q * .62, .7) + (0, 0, r0 * .16), d(q, 1.0) + (0, 0, -.06)], [r0 * .50, r0 * .44, r0 * .26, r0 * .10], mat, 5)


def broken(b, p, d, L, r, mat):
    """Stub of a limb that the wind took: bark round it, pale splinters at the end."""
    p, d = np.asarray(p, float), np.asarray(d, float); d /= np.linalg.norm(d); e = p + d * L; branch(b, [p - d * r, p + d * L * .5 + (0, 0, .01), e], [r * 1.15, r, r * .82], mat, 6); w = P.timber('stubwood', '#c2a27a', .7, 3); u = np.cross(d, (0, 0, 1.0)); u /= np.linalg.norm(u) + 1e-9; v = np.cross(d, u); A = np.arange(6) * math.pi / 3; ring = [e + (u * math.cos(t) + v * math.sin(t)) * r * .82 for t in A]
    for i in range(6): b.face((ring[i], ring[(i + 1) % 6], e + d * r * (1.1 if i % 2 else .35) + (u * math.cos(A[i] + .5) + v * math.sin(A[i] + .5)) * r * .35), w)
    b.face([e + d * r * .2 + (q - e) * .5 for q in ring], w)


def twig_bare(seed, W=.86, H=.86):
    """Twigs of a tree that will never have leaves again: forked again and again, grey-brown, with small knots. A picture for cards."""
    import kit_street_green as Q
    s = Q.Spray(W, H, 460, seed); r = s.r; cs = ('#6a594a', '#7d6b5a', '#94826f', '#a99884')
    def grow(p, ang, L, w, lv):
        q = np.array(p, float); pts = [q.copy()]; a = ang
        for i in range(4): a += r.normal(0, 8 + 5 * lv); q = q + L / 4 * np.array([math.sin(math.radians(a)), math.cos(math.radians(a))]); q = np.clip(q, (-W / 2 + .02, 0), (W / 2 - .02, H - .02)); pts.append(q.copy())
        if lv < 3:
            for k in range((5, 3, 2)[lv]): t = .18 + .80 * (k + r.random()) / (5, 3, 2)[lv]; i = min(3, int(t * 4)); c = pts[i] + (pts[i + 1] - pts[i]) * (t * 4 - i); grow(c, a * .5 + ang * .5 + (1 if (k + seed) % 2 else -1) * r.uniform(24, 56), L * r.uniform(.42, .66), w * .66, lv + 1)
        s.twig(pts, w, w * .55, cs[min(3, int(r.integers(0, 3)) + (lv > 1))])
    grow((0, 0), r.normal(0, 5), .70, .0125, 0); return s.done()


def drytree(b, H=5.4, seed=3, spread=.62, bark=None, r0=.21, lean=(.10, .05), arms=5, twig=None, stubs=2):
    """Old apricot tree without a leaf: a twisted, fluted stem, big arms that rise and droop, stubs of lost limbs; the fine twigs are cut-out cards (group 'twig').
    → list of (point, direction, thickness, level) where things may hang."""
    r = np.random.default_rng(seed); bk = bark or deadbark(); hang = []; wind = lambda q: .03 * max(0., q[2] - 1.5)
    def spray(p, e, k=1.0, n=1):
        for i in range(n): a = r.uniform(0, 6.28); w = r.uniform(.62, .92) * k; d = e + r.normal(0, .28, 3) + (0, 0, .12); b.card(np.asarray(p) - d / np.linalg.norm(d) * .05, d, (math.cos(a) - .35, math.sin(a), .25), w, w, twig, 'twig', out=(e[0] * .5, e[1] * .5 - .2, .8), bend=r.uniform(-.12, .16), seg=1, wind=wind(p))
    def grow(p, d, L, rad, lv):
        n = 5 if lv < 2 else 3; pts = [p]; q = p.copy(); e = d.copy()
        for i in range(n):
            e = e + r.normal(0, .17 + .05 * lv, 3) + np.array([0, 0, (.10 if lv < 2 else -.04 * lv)]); e /= np.linalg.norm(e); q = q + e * L / n; pts.append(q.copy())
        rr = np.linspace(rad, rad * (.52 if lv < 2 else .34), n + 1)
        if lv == 0: gnarl(b, pts, list(rr), bk, 10, seed, .7, .15)
        else: branch(b, pts, list(rr), bk, (9, 6, 4, 3)[lv])
        if lv >= 1:
            for i in range(2, n + 1): hang.append((pts[i], e, rr[i], lv))
        if lv >= 1: spray(pts[-1], e, 1.0, 2)
        if lv == 2: [spray(pts[i], e * .5 + np.cross(e, r.normal(0, 1, 3)) * .9, .85, 1) for i in (1, 2)]
        if lv == 1: spray(pts[3], e * .6 + np.cross(e, r.normal(0, 1, 3)) * .8, .85, 1)
        if lv < 2:
            k = (arms, 4)[lv]
            for j in range(k):
                t = .50 + .50 * (j + r.random()) / k if lv else .58 + .42 * (j + .5) / k; i = min(n - 1, int(t * n)); o = pts[i] + (pts[i + 1] - pts[i]) * (t * n - i); a = 2.4 * j + r.uniform(-.5, .5) + seed; up = r.uniform(.35, 1.0) if lv == 0 else r.uniform(-.05, .65); sd = np.array([math.cos(a), math.sin(a), up]); nd = e * (.35 if lv == 0 else .75) + sd * spread * (1.3 if lv == 0 else 1.0); nd /= np.linalg.norm(nd); grow(o, nd, L * r.uniform(.66, .92) * (1.0 if lv else .98), rr[i] * r.uniform(.58, .72), lv + 1)
    x, y = lean; stem = [(0, 0, -.22), (0, 0, .02), (x * .10 + .03, y * .1, .22), (x * .25 - .02, y * .25 + .03, .50)]; gnarl(b, stem, [r0 * 1.80, r0 * 1.42, r0 * 1.12, r0 * 1.04], bk, 10, seed, .7, .13); roots(b, r0 * 1.25, bk, 6, seed, .70); grow(np.array(stem[-1], float) - (0, 0, .02), np.array([lean[0], lean[1], 1.0]), H * .34, r0 * 1.05, 0)
    for i in range(stubs): a = seed + 2.1 * i; z = .85 + .45 * i; c = np.array([x * z * .8, y * z * .8, z]); broken(b, c + np.array([math.cos(a), math.sin(a), 0]) * r0 * .7, (math.cos(a), math.sin(a), .55), .20 + .06 * i, r0 * .34, bk)
    return hang


def string_(): return P.plain('twine', '#8d7450', .9, .1, vary=.2, scale=30)


def twigmat():
    import kit_street_green as Q
    if 'twigs' not in _M: _M['twigs'] = Q.twigs('t_bare', [twig_bare(3300 + i) for i in range(6)], soft=.72, rough=.9, spec=.1)
    return _M['twigs']


def pot_tree():
    """The dry tree of the potters: every twig carries a jug."""
    from kit_uludag_green import Green
    b = Green('pot_tree', 31); h = drytree(b, 5.6, 5, arms=5, twig=twigmat()); r = np.random.default_rng(8); tw = string_(); used = []; k = 0; order = r.permutation(len(h))
    for i in order:
        p, d, rad, lv = h[i]
        if p[2] < 1.85 or any(np.linalg.norm(p - q) < .40 for q in used) or k >= 44: continue
        used.append(p); s = r.uniform(.18, .31) * (1.15 if p[2] < 2.8 else 1); m = ware(int(r.choice([0, 1, 2, 3, 4, 5, 7, 3, 8, 9, 10, 8]))); a = r.uniform(0, 360)
        if lv == 2 and rad < .02 and r.random() < .40: vessel(b, p[0], p[1], p[2] + .10 * s, s, (POTX, JUG, VASE)[int(r.integers(3))], .40, m, 7, 0, a, 180 - r.uniform(-25, 25), tol=.030)                       # stuck over the end of a twig
        else:
            L = r.uniform(.08, .30); b.tube([p, p - (0, 0, L)], .007, tw, 3); pr, w, hd = ((JUG, .36, 1), (POTX, .48, 2), (AMPHORA, .34, 2), (JAR, .38, 2))[int(r.integers(4))]; vessel(b, p[0], p[1], p[2] - L - s * .97, s, pr, w, m, 7, hd if s > .26 else 0, a, r.uniform(-9, 9), tol=.030)
        k += 1
    for x, y, s, i, pr, w, q in ((-.80, -.62, .62, 2, JAR, .36, 2), (-.34, -1.02, .40, 3, JUG, .37, 1), (.66, -.70, .50, 0, AMPHORA, .34, 2), (1.02, -.26, .30, 4, POTX, .5, 0), (-1.12, -.10, .34, 7, VASE, .38, 0)): vessel(b, x, y, 0, s, pr, w, ware(i), 11, q, 40 * i)
    b.extras = dict(kind='prop'); return b


def beadstring(seed, W=.24, H=.86):
    """Glass eyes on a string: dark blue, white, light blue, black; light gathers at the lower rim of the glass. A picture for cards."""
    import kit_street_green as Q
    s = Q.Spray(W, H, 520, seed); r = s.r; n = int(r.choice([2, 3, 3, 4])); y = H - .06; s.twig([(0, H - .004), (r.uniform(-.006, .006), H * .5), (0, .02)], .0035, .0035, '#8d7450'); T_ = np.arange(26) * 2 * math.pi / 26
    for i in range(n):
        R_ = r.uniform(.052, .080) * (1.25 if n == 2 else 1.0) * (1 - .06 * i); R_ = min(R_, W / 2 - .012, (y - .03) / 2)
        if R_ < .035: break
        cy = y - R_; cx = r.uniform(-.008, .008); w = r.uniform(0, 6, 4); blue = mix(C('#0f2f9a')[None], C('#2a62d8')[None], np.array([r.random()]))[0]; ox, oy = r.uniform(-.10, .10), r.uniform(-.02, .12)
        def col(p, cx=cx, cy=cy, R_=R_, blue=blue, ox=ox, oy=oy, w=w):
            x, z = (p[:, 0] - cx) / R_, (p[:, 1] - cy) / R_; d = np.hypot(x, z); t = np.arctan2(z, x); wb = .03 * np.sin(2 * t + w[0]) + .02 * np.sin(3 * t + w[1]); e = np.hypot(x - ox, z - oy) + wb; c = np.broadcast_to(blue, (len(p), 3)) * (.62 + .85 * np.clip(-z * .7 + d * .35, 0, 1))[:, None]; c = mix(c, C('#eef1f0'), step(e, .665, .61)); c = mix(c, C('#4fb0dc'), step(e, .44, .39)); c = mix(c, C('#0b0d16'), step(e, .215, .17)); g = np.hypot(x + .36, z - .42); return mix(c, np.array((1.0, 1.0, 1.0), np.float32), step(g, .17, .06) * .85).astype(np.float32)
        s._stamp(np.column_stack([cx + R_ * np.cos(T_), cy + R_ * np.sin(T_)]), col, lambda p, cx=cx, cy=cy, R_=R_: (R_ * .30 * np.sqrt(np.clip(1 - ((p[:, 0] - cx) ** 2 + (p[:, 1] - cy) ** 2) / R_ ** 2, 0, 1))).astype(np.float32), .25, .006); y -= 2 * R_ + r.uniform(.012, .035)
        if y > .10 and r.random() < .6: s.dot(0, y, .011, ('#d9a02f', '#b8322a', '#efe6cf', '#2a62d8')[int(r.integers(4))]); y -= r.uniform(.018, .030)
    return s.done()


def eye_tree():
    """The tree of glass eyes: hundreds of blue beads on strings that turn in the wind."""
    import kit_street_green as Q
    from kit_uludag_green import Green
    b = Green('eye_tree', 32); h = drytree(b, 5.2, 11, arms=6, r0=.19, lean=(-.10, .05), bark=deadbark('deadbark2', '#8b7360', '#3f2f24'), twig=twigmat()); r = np.random.default_rng(3); bm = Q.twigs('t_eyes', [beadstring(3400 + i) for i in range(8)], soft=.55, rough=.2, spec=.6); used = []; k = 0; rb = [P.plain('ribbon' + str(i), c, .85, .1, vary=.15) for i, c in enumerate(('#b8322a', '#efe6cf', '#2456c8', '#d9a02f'))]; more = []
    for p, d, rad, lv in h: more += [(p, lv)] + ([(p - d * r.uniform(.10, .28), lv)] if lv > 1 else [(p - d * r.uniform(.10, .40), lv), (p - d * r.uniform(.4, .7), lv)])
    for i in r.permutation(len(more)):
        p, lv = more[i]
        if p[2] < 1.75 or any(np.linalg.norm(p - q) < .15 for q in used) or k >= 120: continue
        used.append(p); a = r.normal(math.pi, .75); z = r.uniform(.80, 1.12); b.card(p - (0, 0, .01), (r.normal(0, .03), r.normal(0, .03), 1), (math.cos(a), math.sin(a), 0), .24 * z, .86 * z, bm, 'eyes', out=(-.35, -.6, .5), seg=1, wind=.20, hang=True); k += 1
        if r.random() < .24: a = r.uniform(0, 6.28); w = np.array([math.cos(a), math.sin(a), 0]) * .020; q = p + (0, 0, .01); e = q + np.array([math.cos(a + 1) * .05, math.sin(a + 1) * .05, -.34]); b.face((q - w, q + w, e + w, e - w), rb[int(r.integers(4))])
    b.extras = dict(kind='prop'); return b


DEAD = dict(twig=14, eyes=16)


def bake_dead(names, look, w, h, sun, sky):
    """Both trees with one cut-out picture: bark, pots, twigs and beads."""
    import kit_kapadokya_things_green as G
    import kit_uludag_green as U
    return U.bake_cards([MODELS[n]() for n in names], look, w, h, DEAD, G.ground(-.20), sun, sky, wood=.80)


SETS = dict(dead=bake_dead)


# ==================================================================================================== for sale
def pottery_stand():
    """Rack of old planks in front of the workshop: painted plates on top, bowls and cups, jugs, big jars on the ground."""
    b = B('pottery_stand', 33); wd = P.timber('rackwood', '#8f6a44', .55, 9); r = np.random.default_rng(5); W_ = 2.7
    for x in (-W_ / 2, 0, W_ / 2): P.beam(b, (x, .30, 0), (x, .36, 2.12), .07, .06, wd, (0, 1, 0)); P.beam(b, (x, -.40, 0), (x, .20, 1.62), .06, .06, wd, (0, 1, 0))
    shelf = ((.34, -.42, .10), (.80, -.26, .22), (1.24, -.10, .30), (1.66, .06, .36))
    for z, y0, y1 in shelf: P.rbox(b, -W_ / 2 - .12, W_ / 2 + .12, y0, y1, z - .035, z, wd, .006); P.rbox(b, -W_ / 2 - .12, W_ / 2 + .12, y0 - .018, y0, z - .05, z + .012, wd, .004)
    x = -1.32
    for i in range(6): dish(b, x + .02, .17, 1.665, .185 + .02 * (i % 2), i, 76, r.uniform(-6, 6)); x += .44 + .04 * (i % 2)
    x = -1.30; k = 0
    while x < 1.25:
        s = r.uniform(.24, .34); pr, w, hd = ((VASE, .36, 0), (JUG, .38, 1), (AMPHORA, .33, 2), (POTX, .46, 2))[int(r.integers(4))]; d = 2 * s * w + .04
        if k == 2: ringjug(b, x + .16, .10, 1.24, .37, ware(3), 12); x += .36
        else: vessel(b, x + d / 2, .08, 1.24, s, pr, w, ware([8, 4, 3, 9, 1, 10, 7, 5, 2][k % 9]), 9, hd, r.uniform(-60, 60), tol=.020); x += d
        k += 1
    x = -1.32
    for i in range(7): bowls(b, x + .11, -.04, .80, .118, 1 + int(r.integers(3)), i); x += .385
    for i in range(3): dish(b, -1.05 + .96 * i, .16, .80, .15, 7 + i, 72, 4 * i - 4)
    x = -1.30
    for i in range(9): vessel(b, x + .06, -.20 + .10 * (i % 2), .34, .105 if i % 3 else .15, CUP if i % 3 else JUG, .55 if i % 3 else .42, ware((3, 9, 2, 10, 8, 1, 11, 4, 5)[i]), 7, 0, 30 * i, uvk=2.4, tol=.05); x += .30
    for x, y, s, i, pr, w, hd in ((-1.02, -.80, .58, 2, JAR, .37, 2), (-.42, -.92, .44, 1, AMPHORA, .35, 2), (.12, -.78, .66, 3, JAR, .36, 2), (.70, -.88, .36, 8, POTX, .5, 0), (1.12, -.72, .52, 7, JUG, .36, 1)): vessel(b, x, y, 0, s, pr, w, ware(i), 13, hd, 25 * i - 40, tol=.011)
    b.extras = dict(kind='prop'); return b


def shard(b, x, y, s, m, rot, tilt, r):
    """A piece of a broken jar: bent like the wall it came from, with a rough edge as thick as a finger."""
    e = P.plain('clayedge', '#a8623c', .9, .1, vary=.3, scale=40); n = 5; q = np.sort(r.uniform(-.35, .35, n) + np.arange(n) * TAU / n); k = r.uniform(.72, 1.15, n); h = lambda px: s * (.34 - .42 * (px / s) ** 2) + .016
    with b.at(x=x, y=y, z=.0, rot=rot, ry=tilt):
        o = [(s * c * math.cos(a), s * c * math.sin(a)) for a, c in zip(q, k)]; T = [(u, v, max(.014, h(u))) for u, v in o]; L = [(u * .96, v * .96, w - .014) for u, v, w in T]; rn = float(r.random())
        for i in range(n): j = (i + 1) % n; b.face(((0, 0, h(0)), T[i], T[j]), m, ((.5, .5), (.5 + T[i][0], .5 + T[i][1]), (.5 + T[j][0], .5 + T[j][1])), rn); b.face((L[i], L[j], T[j], T[i]), e, None, rn)


def big_jars():
    """Storage jars as tall as a child in the shade of a wall, one of them broken long ago."""
    b = B('big_jars', 34); a, c, d = clay('big1', 'pale', (('line', .33, .345, IRON, 1), ('wave', .36, .43, IRON, 11), ('line', .445, .46, IRON, 1))), clay('big2', 'red', (('comb', .40, .425, SLIP, 40),)), clay('big3', 'dark')
    vessel(b, -.62, .20, 0, 1.38, JAR, .335, a, 18, 2, 12); vessel(b, .30, .34, 0, 1.18, AMPHORA, .36, c, 18, 2, -24); vessel(b, 1.08, .12, 0, .98, JAR, .36, d, 16, 2, 40); vessel(b, -1.36, -.02, 0, .74, POTX, .46, c, 14, 0, 0); vessel(b, .74, -.42, 0, .46, JUG, .38, ware(3), 12, 1, 60); vessel(b, -.08, -.40, 0, .56, AMPHORA, .34, ware(1), 12, 2, 80)
    with b.at(x=1.72, y=-.36, z=.255, rot=200, ry=96): vessel(b, 0, 0, -.30, .70, JAR, .36, a, 14, 2)
    r = np.random.default_rng(3)
    for i in range(8): shard(b, 1.36 + r.uniform(-.34, .42), -.74 + r.uniform(-.16, .20), r.uniform(.055, .125), (a, c, a, d)[i % 4], r.uniform(0, 360), r.uniform(-16, 16), r)
    wd = P.timber('lidwood', '#8a6440', .5, 3)
    with b.at(x=-.62, y=.20, z=1.375, rx=-4): P.turn(b, [(.285, 0), (.285, .035), (0, .036)], wd, 14); P.rbox(b, -.20, .20, -.03, .03, .036, .066, wd, .006)
    b.extras = dict(kind='prop'); return b


def pot_row():
    """Three pots side by side on the lane, made to be ridden into."""
    b = B('pot_row', 35); vessel(b, .02, -.42, 0, .50, JAR, .38, ware(3), 12, 2, 80); vessel(b, -.03, .02, 0, .58, AMPHORA, .35, ware(2), 12, 2, 95); vessel(b, .03, .44, 0, .46, POTX, .46, ware(1), 12, 0, 0); b.extras = dict(kind='prop'); return b


def single(name, i, prof, w, h, hd): b = B(name, 36 + i); vessel(b, 0, 0, 0, h, prof, w, ware(i), 14, hd, 70); b.extras = dict(kind='prop'); return b


# ==================================================================================================== harvest
def pumpkin(b, x, y, z, r, m, seed=0, rot=0, n=16, sq=.72, tip=0, lite=False):
    """Ribbed pumpkin with its stalk. lite: for a heap, 1 = without what lies in the straw, 2 = seen a little from below."""
    sid = b._sid(); R = []; rib = 8; hs = (-.62, .08, .74, .72) if lite == 1 else (-.90, -.34, .36, .80, .72) if lite else (-.96, -.55, 0, .52, .86, .72)
    with b.at(x=x, y=y, z=z + r * sq * .93, rot=rot, rx=tip):
        for j, h in enumerate(hs): w = math.sqrt(max(0, 1 - min(1, abs(h)) ** 2.4)) if j < len(hs) - 1 else .16; R.append([(r * w * (1 - .11 * abs(math.sin(rib * a / 2)) ** .0 * (.5 - .5 * math.cos(rib * a)) * (w > .3)) * math.cos(a), r * w * (1 - .11 * (.5 - .5 * math.cos(rib * a)) * (w > .3)) * math.sin(a), r * sq * h) for a in np.arange(n) * 2 * math.pi / n])
        rn = b.r.random()
        for j in range(len(R) - 1):
            for i in range(n): k = (i + 1) % n; J = len(hs) - 1; b.face((R[j][i], R[j][k], R[j + 1][k], R[j + 1][i]), m, ((i / n, j / J), ((i + 1) / n, j / J), ((i + 1) / n, (j + 1) / J), (i / n, (j + 1) / J)), rn, False, sid)
        (None if lite else b.face([(p[0], p[1], p[2]) for p in R[0][::-1]], m, None, rn)); st = P.plain('stalk', '#7a7a48', .85, .2, vary=.25, scale=14); b.tube([(0, 0, r * sq * .66), (.02 * r, .05 * r, r * sq * .98), (.14 * r, .10 * r, r * sq * 1.22)], [r * .13, r * .075, r * .085], st, 4 if lite else 6, True)


def straw(name='straw', color='#c79c4c', dark='#6d4c20', pale='#e6cd8c'):
    """Loose straw: stalks that lie across each other in three layers, dark between them."""
    A, D, E = C(color), C(dark), C(pale)
    def f(q):
        c = np.broadcast_to(D, (q.n, 3)).astype(np.float32); h = np.zeros(q.n, np.float32); w = q.fbm(3.2, 3, .5, 9) - .5
        for k, a in enumerate((.35, 1.45, 2.55, 3.0, .9)):
            t = a + 1.5 * w * (1 if k % 2 else -1); x, y = q.x * math.cos(a) + q.y * math.sin(a), -q.x * math.sin(a) + q.y * math.cos(a) + .06 * w * (k + 1); n = fbm(np.column_stack([x * 5.5 + k * 7, y * 74, q.z * 60 + k * 3]).astype(np.float32), 1, 2, .5, 11 + k); m = step(n, .50, .60); r = fbm(np.column_stack([x * 2.2 + 31, y * 74, q.z * 60 + k * 3]).astype(np.float32), 1, 1, .5, 21 + k); c = mix(c, mix(A, E, step(r, .35, .70)) * (.62 + .13 * k), m * .92); h = h * (1 - m) + m * .0012 * (k + 1)
        c = sc(c, (.80 + .4 * q.fbm(7, 3, .5, 4)) * (1 - .45 * step(q.ao, .15, .85))); return dict(c=c, h=h, rough=.8)
    return Mat(name, f, avg=(A + D) * .5, rough=.8, spec=.2)


def straws(b, pts, m, L=(.10, .26), seed=1, w=.006, drop=0):
    """Single stalks, one triangle each: pts = points on which they lie; drop: how far the outer end hangs down."""
    r = np.random.default_rng(seed)
    for q in pts: a, l = r.uniform(0, 6.28), r.uniform(*L); d = np.array([math.cos(a), math.sin(a), r.uniform(-.02, .20) - drop * r.random()]) * l; o = np.array([-math.sin(a), math.cos(a), 0]) * w; p = np.asarray(q, float); b.face((p - o, p + o, p + d), m, flip=False)


def heap(b, items, ground, sq=.74, n=12, lite=1):
    """Pumpkins one on the other: every one lies on the ground or on those that were put there before it. items: x, y, radius, skin, tip."""
    L = []
    for i, (x, y, r, m, tip) in enumerate(items):
        g = ground(x, y) + r * sq * (.60 if lite else .93); on = max([o[2] + sq * math.sqrt(max(0, (.90 * (r + o[3])) ** 2 - (x - o[0]) ** 2 - (y - o[1]) ** 2)) for o in L if math.hypot(x - o[0], y - o[1]) < .90 * (r + o[3])] + [-9]); up = on > g + .02; z = max(g, on); L.append((x, y, z, r))
        pumpkin(b, x, y, z - r * sq * .93, r, m, i, 53 * i, n if r < .25 else n + 4 * (not lite), sq, tip, (2 if up else 1) if lite else False)


def pumpkinskin(name, a, b_, stripe='#e9c07a'):
    A, B2, D = C(a), C(b_), C(stripe)
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; r = rand((q.rnd * 9999).astype(int), seed=2); e = .5 - .5 * np.cos(u * 8 * 2 * math.pi); n = q.fbm(9, 4, .6, 2); fi = q.fbm(50, 3, .6, 3); c = sc(mix(A, B2, r), .74 + .34 * n); c = mix(c, D * .9, step(fi + .3 * e, .66, .84) * .22); c = sc(c, 1 - .58 * e ** 3); c = mix(c, C('#7d7a45'), step(v, .90, 1.0) * .5); c = mix(c, C('#8a6a48'), step(q.fbm(4, 4, .6, 5), .62, .72) * .35); c = sc(c, 1 - .5 * step(q.ao, .1, .85)); return dict(c=c, h=.004 * n - .006 * e ** 4, rough=.64)          # (above .62: no mirror light, which would bleach the orange)
    return Mat(name, f, avg=(A + B2) * .42, rough=.64, spec=.2)


def pumpkinskins(): return pumpkinskin('pk_o', '#c4540e', '#cf7416', '#e2a04a'), pumpkinskin('pk_y', '#c98a2a', '#c07420', '#e6c88a'), pumpkinskin('pk_g', '#5a6e3c', '#7d8446', '#c9c28c')


def pumpkins():
    b = B('pumpkins', 39); o, y, g = pumpkinskins()
    heap(b, ((-.62, .10, .34, o, 0), (.02, .18, .38, y, 0), (.66, .12, .33, o, 0), (-.34, -.40, .27, y, 8), (.30, -.42, .30, o, -6), (.92, -.36, .22, g, 0), (-.95, -.34, .21, g, 10), (-.30, .10, .27, o, 14), (.36, .06, .26, y, -12), (.02, .04, .21, g, 6)), lambda x, y: 0, lite=0)
    r = np.random.default_rng(1); st = straw('strawbed'); b.sheet(lambda u, v: (1.22 * (2 * u - 1) * (1 - .30 * (2 * v - 1) ** 2), -.08 + .66 * (2 * v - 1) * (1 - .30 * (2 * u - 1) ** 2), .035 * math.sin(math.pi * u) ** .5 * math.sin(math.pi * v) ** .5 - .012), 6, 4, st); straws(b, [(r.uniform(-1.2, 1.2), r.uniform(-.66, .45), .02 + .02 * r.random()) for _ in range(60)], P.plain('strawstalk', '#c9a254', .8, .2, vary=.35, scale=20), (.12, .30), 2)
    b.extras = dict(kind='prop'); return b


def berries(name, a, b_, size=.021, bloom='#b9b6d0'):
    """A mass of grapes: round berries by relief, each with its own tone and a breath of bloom."""
    A, B2, D = C(a), C(b_), C(bloom)
    def f(q):
        w, e, r, ce = cells(q.P, size, .55, 3); d = np.sqrt(np.clip(1 - (w / (size * .62)) ** 2, 0, 1)); c = sc(mix(A, B2, r), .45 + .75 * d); c = mix(c, D, (.10 + .22 * step(q.fbm(18, 3, .6, 4), .45, .7)) * d); c = sc(c, .30 + .70 * step(e, .0005, .004)); c = sc(c, 1 - .5 * step(q.ao, .1, .8)); return dict(c=c, h=d * size * .42, rough=.64)
    return Mat(name, f, avg=(A + B2) * .32, rough=.64, spec=.2)


def grapemass(b, x, y, z, w, d, h, m, seed=0, nx=7, ny=5):
    """Heap of bunches in a crate."""
    r = np.random.default_rng(seed); c = [(r.uniform(-.42, .42), r.uniform(-.40, .40), r.uniform(.12, .20), r.uniform(.5, 1)) for _ in range(9)]
    def f(u, v): X, Y = u - .5, v - .5; e = min(1, 6 * min(u, 1 - u, v, 1 - v)); k = max([a[3] * math.exp(-(((X - a[0]) * w) ** 2 + ((Y - a[1]) * d) ** 2) / (a[2] ** 2 * .10)) for a in c]); return (x + X * w, y + Y * d, z + h * e * (.35 + .65 * k))
    b.sheet(f, nx, ny, m)


def slat(b, x0, x1, y0, y1, z0, z1, m, turn_=False):
    """Thin board: two faces, upper edge, ends (what nobody can see is left out)."""
    rn = float(b.r.random()); o = float(b.r.random() * 9); L = (y1 - y0) if turn_ else (x1 - x0); u = ((o, z0), (o + L, z0), (o + L, z1), (o, z1))
    if turn_: b.face(((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), m, u, rn); b.face(((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)), m, u, rn)
    else: b.face(((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), m, u, rn); b.face(((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)), m, u, rn); [b.face(((x, y1, z0), (x, y0, z0), (x, y0, z1), (x, y1, z1)) if x == x0 else ((x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)), m, ((o, z0), (o + .012, z0), (o + .012, z1), (o, z1)), rn) for x in (x0, x1)]
    b.face(((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), m, ((o, 0), (o + L, 0), (o + L, .012), (o, .012)), rn)


def bowls(b, x, y, z, r, k, i):
    """Pile of k bowls: only the uppermost shows its inside."""
    for j in range(k): out = BOWL[:6] if j < k - 1 else BOWL; vessel(b, x, y, z + .42 * r * j, r * .80, out, 1.25, ware((9, 10, 8, 3, 11, 4, 2)[(i + j) % 7]), 10, 0, 20 * j, uvk=2.2, tol=.045)


def crate(b, x, y, z, w, d, h, wd, rot=0, slats=3):
    """Fruit crate of thin boards with corner blocks."""
    with b.at(x=x, y=y, z=z, rot=rot):
        t = .012
        for i in range(slats):
            z0 = h * i / slats + .008; z1 = h * (i + 1) / slats - .008
            for s in (-1, 1): slat(b, -w / 2, w / 2, s * (d / 2 - t / 2) - t / 2, s * (d / 2 - t / 2) + t / 2, z0, z1, wd); slat(b, s * (w / 2 - t / 2) - t / 2, s * (w / 2 - t / 2) + t / 2, -d / 2 + t, d / 2 - t, z0, z1, wd, True)
        for sx in (-1, 1):
            for sy in (-1, 1): b.box(sx * (w / 2 - .03) - .018, sx * (w / 2 - .03) + .018, sy * (d / 2 - .03) - .018, sy * (d / 2 - .03) + .018, 0, h + .02, wd, 'u')
        b.quad((-w / 2, -d / 2, .012), (w / 2, -d / 2, .012), (w / 2, d / 2, .012), (-w / 2, d / 2, .012), wd)


def leaf5(b, p, n, size, m, rot=0, rn=.5):
    """Vine leaf cut from one piece: five lobes, folded a little along the middle."""
    n = np.asarray(n, float); n /= np.linalg.norm(n); t = np.cross(n, (.3, .8, .5)); t /= np.linalg.norm(t); q = np.cross(n, t); c, s = math.cos(rot), math.sin(rot); t, q = t * c + q * s, q * c - t * s; k = ((0, -.10), (.38, -.42), (.36, -.10), (.72, .12), (.42, .30), (.30, .74), (0, .62), (0, 1.0)); p = np.asarray(p, float)
    pt = lambda x, y: p + (t * x + q * y + n * (.16 * abs(x) - .10 * y * y)) * size
    L = [(0, -.10), (.40, -.40), (.46, -.05), (.80, .16), (.44, .34), (.34, .70), (0, 1.0)]
    for s_ in (1, -1):
        P_ = [pt(s_ * x, y) for x, y in L]; uv = [(.5 + .5 * s_ * x, max(0, y)) for x, y in L]
        for i in range(1, len(P_) - 1): f_ = (P_[0], P_[i], P_[i + 1]); g = (uv[0], uv[i], uv[i + 1]); b.face(f_ if s_ > 0 else f_[::-1], m, g if s_ > 0 else g[::-1], rn)


def grape_crates():
    b = B('grape_crates', 40); wd = P.timber('cratewood', '#c19a66', .35, 4); dk, gr = berries('grape_dk', '#3a1734', '#5f2a52'), berries('grape_gr', '#9aa648', '#c3bd5e', bloom='#e6e6c8'); lf = [S.leaf('cratevine_a', '#5f7d30', '#a3b04a', 4), S.leaf('cratevine_b', '#8f8a34', '#cfa84a', 5)]; r = np.random.default_rng(6)
    for i, (x, y, z, rot, m) in enumerate(((-.62, .14, 0, 4, dk), (.02, .16, 0, -3, gr), (.66, .12, 0, 6, dk), (-.34, .16, .27, -5, gr), (.34, .14, .27, 3, dk), (-.52, -.42, 0, 14, gr), (.30, -.46, 0, -10, dk))):
        crate(b, x, y, z, .58, .40, .25, wd, rot); top = i > 2
        with b.at(x=x, y=y, z=z, rot=rot):
            if top or i in (0, 1, 2): grapemass(b, 0, 0, .165, .54, .36, .13 if top else .07, m, i)
            if top:
                for _ in range(5): leaf5(b, (r.uniform(-.27, .27), r.uniform(-.18, .18), .27 + .03 * r.random()), (r.uniform(-.5, .5), r.uniform(-.6, .2), 1), r.uniform(.07, .11), lf[int(r.integers(2))], r.uniform(0, 6), r.random())
    for x, m in ((-.05, dk), (.06, gr)): b.blob(x + .82, -.42, .05, .10, .07, .05, m, 3, .3, 8, 5)
    P.basket(b, .98, -.02, 0, .17, .24, .30, P.wicker('grapebasket', '#a87a42', .03, 5), 12); grapemass(b, .98, -.02, .24, .40, .40, .14, dk, 9, 6, 6); b.extras = dict(kind='prop'); return b


MODELS = dict(pot_tree=pot_tree, eye_tree=eye_tree, pottery_stand=pottery_stand, big_jars=big_jars, pot_row=pot_row, pumpkins=pumpkins, grape_crates=grape_crates,
              pot_a=lambda: single('pot_a', 3, JAR, .38, .52, 2), pot_b=lambda: single('pot_b', 2, AMPHORA, .35, .60, 2), pot_c=lambda: single('pot_c', 1, POTX, .46, .44, 0), pot_d=lambda: single('pot_d', 5, JUG, .38, .50, 1))
