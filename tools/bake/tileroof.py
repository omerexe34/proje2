"""Old clay tile roofs in real relief, for houses one looks down on or up to: rows of hollow tiles, each a little crooked, courses that lie on one another,
ridges and hips set in lime, verges, gutters, chimneys, and what the people of Istanbul keep on their roofs.

    t = Stuff(3, 'old')                          # materials of one roof
    slope(b, E0, E1, R1, R0, t)                  # one face: eave E0 → E1 from left to right as seen from outside, ridge R0 … R1 above it (R0 = R1: a triangle)
    ridge(b, P, Q, t)                            # ridge tiles from P (for a hip: the lower end) to Q
uv of a roof face: x = number of the row + place in it (0.5 = crown of the tile), y = metres up the slope / length of a course.
"""
import math
import numpy as np
import surf as S
from surf import C, Mat, mix, sat, sc
from noise import cells, rand, step

COURSE, PITCH = 0.30, 0.21
TONES = dict(old=(('#a5583c', 3), ('#b4694c', 3), ('#94513b', 2), ('#bf7f5d', 1.8), ('#7c4837', 1), ('#c9a07e', .5), ('#8c6d58', .7)),
             red=(('#a54c36', 3), ('#b55d42', 3), ('#92422f', 2), ('#be7050', 1.2), ('#793d2f', .8), ('#c79274', .3)),
             ochre=(('#b7835b', 3), ('#c49a70', 2), ('#a47150', 2), ('#8f6148', 1.2), ('#cfae8a', .8), ('#93725c', 1)),
             brown=(('#86543f', 3), ('#97634c', 3), ('#74483a', 2), ('#a8775b', 1.5), ('#6b4c41', 1), ('#b08c70', .6)))


# ==================================================================================================== materials
def _tones(name): L = TONES[name]; w = np.cumsum([x for _, x in L]); return np.array([C(c) for c, _ in L]), w / w[-1]


def tiles(name, tones='old', seed=0, age=.6, tint=.0, fresh=(), moss=.5, soot=()):
    """Hollow tiles that have been turned over and replaced for a hundred years. fresh: (u0, u1, v0, v1) in metres of the face, laid anew. soot: (u, v, r) dark places. tint: how far the paint of
    the copy colours the roof as well, so that ten copies are ten roofs."""
    pal, cum = _tones(tones); new, ncum = _tones('red'); li, lo, ma, mb = C('#a7a083'), C('#c8bb93'), C('#454e28'), C('#7d8143')

    def f(q):
        s = seed * 37 + 11; a = q.uv[:, 0]; r0 = np.floor(a); fr = a - r0; cap = np.abs(fr - .5) < .322; row = np.where(cap, r0 * 2, np.floor(a + .5) * 2 + 1).astype(int); v = q.uv[:, 1] + rand(row, seed=s) * .9; k = np.floor(v).astype(int); t = v - k
        r1, r2, r3 = rand(row, k, seed=s + 1), rand(row, k, seed=s + 2), rand(row, k, seed=s + 3); big = q.fbm(.55, 3, .6, s + 4); mid = q.fbm(5, 4, .6, s + 5); fine = q.fbm(34, 3, .6, s + 6)
        c = pal[np.minimum(np.searchsorted(cum, np.clip(r1 + (big - .5) * .25, 0, .999)), len(pal) - 1)]; U, V = a * PITCH, q.uv[:, 1] * COURSE
        for u0, u1, v0, v1 in fresh: g = (U + (r3 - .5) * .5 > u0) & (U + (r3 - .5) * .5 < u1) & (V + (r2 - .5) * .4 > v0) & (V + (r2 - .5) * .4 < v1); c = np.where(g[:, None], new[np.minimum(np.searchsorted(ncum, r1 * .999), len(new) - 1)] * 1.06, c)
        c = sc(c, (.78 + .34 * r2) * (.78 + .44 * mid) * (.90 + .20 * fine)); crown = step(np.abs(fr - .5), .20, .02); c = sc(c, 1 + .10 * crown); streak = q.fbm((3, 3, 3), 3, .6, s + 7); c = sc(c, 1 - .26 * age * step(streak, .52, .75))
        f1, _, r4, _ = cells(q.P, .12, .95, s + 8); spot = step(f1, .055 * r4, .034 * r4) * (r4 > .45) * step(q.fbm(.9, 3, .6, s + 9), .42, .60); c = mix(c, sc(mix(li, lo, r4), .75 + .5 * fine), spot * .8 * age)
        chan = 1 - cap.astype(np.float32); mo = step(q.fbm(2.4, 5, .62, s + 10) + .13 * chan + .07 * step(V, .9, 0) + .05 * chan * step(t, .55, 1), .74 - .17 * moss, .83 - .17 * moss) * min(1, 2 * moss); c = mix(c, sc(mix(ma, mb, fine), .55 + .8 * mid), mo * .82)
        c = sc(c, 1 - .40 * chan); dark = step(t, .90, .99); lip = step(t, .10, .02); c = sc(c, (1 - .52 * dark) * (1 + .16 * lip)); c = sc(c, 1 - .30 * step(q.ao, .15, .85))
        for u, vv, r in soot: d = np.hypot(U - u, (V - vv) * np.where(V < vv, .45, 1.3)); c = sc(c, 1 - .55 * step(d + (mid - .5) * .4, r, r * .25))
        return dict(c=c, h=(1 - t) * np.where(cap, .017, .010) + mid * .003 + mo * .006 + fine * .0008, paint=tint * (1 - mo), rough=.88)
    return Mat(name, f, avg=(pal * np.diff(np.r_[0, cum])[:, None]).sum(0) * .72, rough=.88, spec=.22)


def caps(name, tones='old', seed=0, age=.6, tint=.0):
    """Ridge tiles: one tone for each (its random number)."""
    pal, cum = _tones(tones)

    def f(q):
        s = seed * 41 + 5; i = (q.rnd * 9973).astype(int); r = rand(i, seed=s); r2 = rand(i, seed=s + 1); mid = q.fbm(6, 4, .6, s + 2); fine = q.fbm(34, 3, .6, s + 3); c = sc(pal[np.minimum(np.searchsorted(cum, r * .999), len(pal) - 1)], (.92 + .34 * r2) * (.76 + .48 * mid) * (.90 + .20 * fine)); f1, _, r4, _ = cells(q.P, .10, .95, s + 4); spot = step(f1, .050 * r4, .030 * r4) * (r4 > .40)
        c = mix(c, sc(np.broadcast_to(C('#b9b08e'), (q.n, 3)), .75 + .5 * fine), spot * .7 * age); c = sc(c, 1 + .14 * q.edge); return dict(c=c, h=mid * .003 + fine * .0008, paint=tint, rough=.88)
    return Mat(name, f, avg=(pal * np.diff(np.r_[0, cum])[:, None]).sum(0) * .9, rough=.88, spec=.22)


def lime(name='lime', color='#c3b8a3', seed=0):
    """Lime mortar, cracked and grey with rain."""
    A = C(color)

    def f(q): n = q.fbm(9, 4, .62, seed + 1); fi = q.fbm(45, 3, .6, seed + 2); w = np.stack([q.fbm(3, 3, .6, seed + i) for i in (3, 4, 5)], 1) - .5; _, e, _, _ = cells(q.P + w * .25, .32, .9, seed + 6); c = sc(np.broadcast_to(A, (q.n, 3)), (.60 + .62 * n) * (.88 + .24 * fi)); c = sc(c, 1 - .55 * step(e, .012, .002)); c = mix(c, sc(np.broadcast_to(C('#6d6f49'), (q.n, 3)), .6 + .7 * fi), step(q.fbm(2.2, 4, .6, seed + 7), .60, .74) * .55); return dict(c=c, h=n * .010 + fi * .001, paint=0., rough=.92)
    return Mat(name, f, avg=A * .85, rough=.92, spec=.2)


def corrugated(name, color='#8d979b', rust=.5, seed=0, wave=.076, along=0):
    """Corrugated sheets, nailed on with washers; uv in metres (x across the waves)."""
    A = C(color)

    def f(q):
        s = seed * 29 + 3; x, y = q.uv[:, along], q.uv[:, 1 - along]; ph = x / wave; w = np.cos(ph * 2 * math.pi) * .5 + .5; j = np.floor(x / .82); r = rand(j.astype(int), np.floor(y / 1.9).astype(int), seed=s); n = q.fbm(4, 5, .65, s + 1); fi = q.fbm(50, 2, .5, s + 2); st = q.fbm(1.3, 4, .6, s + 3); k = step(n * .5 + st * .5 + (r - .5) * .30 + (1 - w) * .04, .80 - .42 * rust, .92 - .40 * rust); c = sc(np.broadcast_to(A, (q.n, 3)), (.72 + .36 * r) * (.84 + .32 * n)); c = mix(c, mix(C('#552f1e'), C('#a4613a'), np.clip(fi * .5 + n * .5, 0, 1)), k * .88)
        e = np.minimum(np.abs(x / .82 - np.round(x / .82)) * .82, np.abs(y / 1.9 - np.round(y / 1.9)) * 1.9); c = sc(c, (.55 + .45 * step(w, 0., .6)) * (1 - .5 * step(e, .012, .003))); nail = np.hypot((ph - np.round(ph)) * wave, (y / .6 - np.round(y / .6)) * .6) < .016; c = np.where((nail & (np.round(ph) % 3 == 0))[:, None], c * .35, c); return dict(c=c, h=w * .016 + step(e, .0, .010) * .004, paint=0., rough=mix(np.full(q.n, .5, np.float32), .92, k))
    return Mat(name, f, avg=A * .75, rough=.55, spec=.5)


def sheeting(name='tarp', color='#3f7f9c', seed=0):
    """A tarpaulin: creases, folds from the packet, pale where the sun has eaten it."""
    A = C(color)

    def f(q): u, v = q.uv[:, 0], q.uv[:, 1]; n = q.fbm(2.2, 4, .6, seed + 1); fi = q.fbm(60, 2, .5, seed + 2); cr = q.fbm(3.0, 4, .6, seed + 3, ridged=True); g = np.minimum(np.abs(u * 4 - np.round(u * 4)), np.abs(v * 3 - np.round(v * 3))); c = sc(np.broadcast_to(A, (q.n, 3)), (.80 + .42 * n) * (.94 + .12 * fi)); c = mix(c, C('#cfd8d6'), step(n, .50, .80) * .35); c = sc(c, 1 - .20 * step(g, .02, .0)); return dict(c=c, h=cr * .022 + step(g, .03, .0) * .004, paint=0., rough=.55)
    return Mat(name, f, avg=A * .9, rough=.55, spec=.35)


def panel(name='sunpanel'):
    """Glass of a solar water heater: thin copper fins behind it; uv 0..1."""
    def f(q): u = q.uv[:, 0]; k = np.abs(u * 9 - np.round(u * 9)); c = mix(C('#0e1722'), C('#26405a'), step(k, .10, .02) * .8 + .25 * q.fbm(2, 2, .5, 3)); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0., rough=.10)
    return Mat(name, f, avg='#141f2c', rough=.10, spec=.6, coat=1.0)


class Stuff:
    """Materials of one roof."""
    def __init__(t, seed=1, tones='old', age=.6, tint=.0, moss=.5, fresh=(), soot=()):
        n = f'rt{seed}_'; t.seed = seed; t.tiles = tiles(n + 'tiles', tones, seed, age, tint, fresh, moss, soot); t.caps = caps(n + 'caps', tones, seed, age, tint); t.lime = lime('lime'); t.dark = S.flat('dark', '#26272a', .65); t.board = S.wood(n + 'board', '#8a7258', 'u', 0, .85, seed); t.under = S.wood('soffit_old', '#7d6248', 'u', .12, .8, 4)
        t.zinc = S.metal('zinc', '#8d979b', .25, 1, gloss=.5, bare=True); t.leaves = S.flat('litter', '#6b5a38', .95, vary=.3); t.pot = S.flat('terra', '#b4623f', .85, vary=.12); t.white = S.flat('white', '#e9e7e2', .5); t.grey = S.flat('grey', '#8b8e90', .5); t.iron = S.metal('iron', '#2d2f31', .22, 0, gloss=.5); t.glass = panel(); t.slab = S.stone('slab', 'smooth', ('#a79c88', '#c0b59f'), seed=5, dirt=.6, chip=.8)


# ==================================================================================================== the tiles
def slope(b, E0, E1, R1, R0, t, p=PITCH, seg=2.6, sag=.05, wob=.010, fine=False, ends=True, seed=0, m=None, rise=.058):
    """One face of a roof. fine: rounder tiles (four faces, else two). ends: what closes the rows at the eave."""
    E0, E1, R1, R0 = (np.asarray(x, float) for x in (E0, E1, R1, R0)); U = E1 - E0; L = float(np.linalg.norm(U)); U = U / L; W = R0 - E0; W = W - U * (W @ U); H = float(np.linalg.norm(W)); W = W / H; N = np.cross(U, W); u0, u1 = float((R0 - E0) @ U), float((R1 - E0) @ U); m = m or t.tiles; n = max(2, int(round(L / p))); p = L / n; g = np.random.default_rng(seed + 77)

    def top(u): return max(0., min(H, H * u / u0 if u0 > 1e-6 else H, H * (L - u) / (L - u1) if L - u1 > 1e-6 else H))
    sec = ((-.322, 0.), (-.235, rise * .70), (0., rise), (.235, rise * .70), (.322, 0.)) if fine else ((-.322, 0.), (0., rise), (.322, 0.)); ns = max(1, int(math.ceil(H / seg - .25))); st = [H * i / ns for i in range(ns + 1)]; a, c = g.uniform(0, 6.28, 2)
    dn = g.normal(0, wob, (n, ns + 1)); du = g.normal(0, wob, (n, ns + 1)); dv = g.uniform(-.050, -.006, n)
    lines = [(0., 0., 0., None)] + [((r + .5 + x) * p, z, r + .5 + x, r) for r in range(n) for x, z in sec] + [(L, 0., float(n), None)]; G, T = [], []
    for u, z, k, r in lines:
        tp = top(u); P_, Q_ = [], []
        for i, s in enumerate(st):
            v = min(s, tp); uu, h = u, z
            if r is not None: h += dn[r, i]; uu += du[r, i]
            if i == 0 and r is not None and tp > .1: v += dv[r]
            if v >= tp - 1e-6 and r is not None: uu = u; h = z
            h -= sag * math.sin(math.pi * min(1, v / H)) * (.55 + .45 * math.sin(u * 1.1 + a) * math.sin(v * .9 + c)); P_.append(E0 + U * uu + W * v + N * h); Q_.append((k, v / COURSE))
        G.append(P_); T.append(Q_)
    for j in range(len(lines) - 1):
        r = lines[j][3]; same = r is not None and r == lines[j + 1][3]; sid = b._sid() if j % len(sec) == 1 or j == 0 else sid
        for i in range(ns):
            q = [(j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1)]; pts = [q[0]]
            for e in q[1:]:
                if np.linalg.norm(G[e[0]][e[1]] - G[pts[-1][0]][pts[-1][1]]) > 1e-4: pts.append(e)
            if len(pts) > 2 and np.linalg.norm(G[pts[-1][0]][pts[-1][1]] - G[pts[0][0]][pts[0][1]]) < 1e-4: pts.pop()
            if len(pts) < 3: continue
            if len(pts) == 4: A, B_, C_, D = pts; b.face([tuple(G[e[0]][e[1]]) for e in (A, B_, C_)], m, [T[e[0]][e[1]] for e in (A, B_, C_)], .5, False, sid if same else 0); b.face([tuple(G[e[0]][e[1]]) for e in (A, C_, D)], m, [T[e[0]][e[1]] for e in (A, C_, D)], .5, False, sid if same else 0)          # (crooked rows are not flat: two triangles each)
            else: b.face([tuple(G[e[0]][e[1]]) for e in pts], m, [T[e[0]][e[1]] for e in pts], .5, False, sid if same else 0)
    if ends:
        k = len(sec)
        for r in range(n):
            q = [G[1 + r * k + j][0] for j in range(k)]; hol = g.random() < .30; b.face([tuple(x) for x in [q[0], q[-1], *q[-2:0:-1]]], t.dark if hol else t.lime, rnd=.5)
            nx = G[1 + (r + 1) * k][0] if r + 1 < n else G[-1][0]; b.quad(tuple(q[-1] - N * .03), tuple(nx - N * .03), tuple(nx), tuple(q[-1]), t.caps, .5)
    return N


def plain(b, E0, E1, R1, R0, t, p=PITCH, m=None):
    """The same face as one flat polygon (sides that nobody sees, little roofs of dormers): the tiles are only painted."""
    E0, E1, R1, R0 = (np.asarray(x, float) for x in (E0, E1, R1, R0)); U = E1 - E0; L = float(np.linalg.norm(U)); U = U / L; W = R0 - E0; W = W - U * (W @ U); W = W / np.linalg.norm(W); P = [E0, E1, R1] + ([R0] if np.linalg.norm(R1 - R0) > 1e-4 else []); b.face([tuple(q) for q in P], m or t.tiles, [(float((q - E0) @ U) / p, float((q - E0) @ W) / COURSE) for q in P], .5)


# ---------------------------------------------------------------------------------------------------- whole roofs of the houses in the row (their front looks to -y, the rider sees them from below and from the left)
def _rafters(b, x0, x1, y0, y1, z, m, step=.55, w=.075, h=.10):
    """Ends of the rafters under the boards of an overhang, across x."""
    n = max(2, int(round((x1 - x0) / step)))
    for i in range(n): x = x0 + (x1 - x0) * (i + .5) / n; b.box(x - w / 2, x + w / 2, y0, y1, z - h, z, m, 'tb')


ROUND = False                  # True: real rows of tiles on the right as well (houses that are also seen from there: kit_galata.night_houses)


def roof_x(b, x0, x1, y0, y1, z, k, t, slope_=20, over=.38, side=.18, soffit=True, chimney_=None, stack='pots', wall=None):
    """Ridge along the street: rows of tiles in front, a flat back, tiles along the verges, boards and rafters under the overhang. → height of the ridge"""
    T = math.tan(math.radians(slope_)); ym = (y0 + y1) / 2; a, c = y0 - over, y1 + over; h = (ym - a) * T; xa, xb = x0 - side, x1 + side; zr = z + h; slope(b, (xa, a, z), (xb, a, z), (xb, ym, zr), (xa, ym, zr), t, seed=t.seed, fine=ROUND); plain(b, (xb, c, z), (xa, c, z), (xa, ym, zr), (xb, ym, zr), t)
    b.quad((xa, a, z - .12), (xb, a, z - .12), (xb, a, z - .004), (xa, a, z - .004), k.trim)
    if soffit: b.quad((xa, y0 + .05, z - .12), (xb, y0 + .05, z - .12), (xb, a, z - .12), (xa, a, z - .12), k.soffit); _rafters(b, xa, xb, a + .03, y0, z - .12, k.soffit)
    for x, w, f in ((xb, x1, False), (xa, x0, True)):
        for (ya, za), (yb, zb) in (((a, z), (ym, zr)), ((ym, zr), (c, z))): b.face([(x, ya, za - .17), (x, yb, zb - .17), (x, yb, zb + .03), (x, ya, za + .03)], k.trim, flip=f); b.face([(w, ya, za - .17), (w, yb, zb - .17), (x, yb, zb - .17), (x, ya, za - .17)], k.soffit, flip=f)
        s = -.075 if f else .075; ridge(b, (x - s, a - .03, z), (x - s, ym, zr), t, .080, .42 if f or ROUND else .84, .4, 0, t.seed + 3, up=.045); ridge(b, (x - s, c + .03, z), (x - s, ym, zr), t, .080, .84, .4, 0, t.seed + 4, up=.045)
    for x, f in ((x1, False), (x0, True)): b.face([(x, y0, z - .3), (x, y1, z - .3), (x, y1, z), (x, ym, zr - .06), (x, y0, z)], wall or k.plain, flip=f)
    ridge(b, (xa - .02, ym, zr), (xb + .02, ym, zr), t, fall=T, seed=t.seed)
    if chimney_: x, dy = chimney_; y = ym + dy; zf = zr - abs(dy) * T; chimney(b, x, y, zf - .35, zr + .72, k.plain if stack != 'brick' else k.brick2, t, .56, .46, 2, 'pots' if stack == 'brick' else stack, name=f'st{t.seed}')
    return zr


def roof_hip(b, x0, x1, y0, y1, z, k, t, slope_=19, over=.42, chimney_=None, stack='pots'):
    """Hipped roof: rows of tiles in front and on the left, coarser ones on the right, a flat back. → height of the ridge"""
    T = math.tan(math.radians(slope_)); xa, xb, a, c = x0 - over, x1 + over, y0 - over, y1 + over; r = min(xb - xa, c - a) / 2; h = r * T; ym = (a + c) / 2; m0, m1 = xa + r, xb - r; ya, yb = a + r, c - r; zr = z + h
    if xb - xa >= c - a: P, Q = (m0, ym, zr), (m1, ym, zr); F = (P, Q, Q, P); left_, right_, back_ = (P, P), (Q, Q), (P, Q)
    else: xm = (xa + xb) / 2; P, Q = (xm, ya, zr), (xm, yb, zr); F = (P, P); left_, right_, back_ = (P, Q), (Q, P), (Q, Q)
    f0, f1 = (P, Q) if xb - xa >= c - a else (P, P); slope(b, (xa, a, z), (xb, a, z), f1, f0, t, seed=t.seed, fine=ROUND); slope(b, (xa, c, z), (xa, a, z), left_[0], left_[1], t, seed=t.seed + 1); slope(b, (xb, a, z), (xb, c, z), right_[0], right_[1], t, seed=t.seed + 2) if ROUND else plain(b, (xb, a, z), (xb, c, z), right_[0], right_[1], t); plain(b, (xb, c, z), (xa, c, z), back_[0], back_[1], t)
    b.quad((xa, a, z - .12), (xb, a, z - .12), (xb, a, z - .004), (xa, a, z - .004), k.trim); b.quad((xb, a, z - .12), (xb, c, z - .12), (xb, c, z - .004), (xb, a, z - .004), k.trim); b.quad((xa, c, z - .12), (xb, c, z - .12), (xb, a, z - .12), (xa, a, z - .12), k.soffit); b.quad((xa, c, z - .12), (xa, a, z - .12), (xa, a, z - .004), (xa, c, z - .004), k.trim); b.quad((xb, c, z - .12), (xa, c, z - .12), (xa, c, z - .004), (xb, c, z - .004), k.trim); _rafters(b, xa + .1, xb - .1, a + .03, y0, z - .12, k.soffit)
    with b.at(x=x0, y=c, rot=-90): _rafters(b, .1, c - a - .1, -over + .03, 0, z - .12, k.soffit)
    e = [((xa, a, z), f0), ((xb, a, z), f1), ((xa, c, z), P if xb - xa >= c - a else Q), ((xb, c, z), Q)]; [ridge(b, p, q, t, .092, .31, .22, seed=t.seed + i, cap=(True, False)) for i, (p, q) in enumerate(e[:3])]; ridge(b, P, Q, t, fall=T, seed=t.seed)
    if chimney_: x = chimney_[0]; y = ym + chimney_[1]; chimney(b, x, y, z + h * .30, zr + .55, k.plain if stack != 'brick' else k.brick2, t, .56, .46, 2, 'pots' if stack == 'brick' else stack, name=f'st{t.seed}')
    return zr


def ridge(b, P, Q, t, r=.105, each=.31, fall=.36, bed=.06, seed=0, cap=(True, True), up=.035, m=None):
    """Ridge or hip tiles from P to Q, every one over the end of the last, in a bed of lime. fall: how steeply the roof falls away on both sides."""
    P, Q = np.asarray(P, float), np.asarray(Q, float); D = Q - P; L = float(np.linalg.norm(D)); D = D / L; X = np.cross(D, (0, 0, 1.)); X = X / np.linalg.norm(X); N = np.cross(X, D); n = max(1, int(round(L / each))); g = np.random.default_rng(seed + 5); ang = [math.radians(x) for x in (0, 60, 120, 180)]; m = m or t.caps
    for i in range(n):
        dx, dz, ro, tone = g.normal(0, .008), g.normal(0, .006), g.normal(0, .05), g.random(); A = P + D * (L * i / n - (.035 if i else 0)) + X * dx + N * (up + dz + .012); B_ = P + D * (L * (i + 1) / n) + X * dx + N * (up + dz); ra, rb = r * 1.06, r * .90; sid = b._sid(); R0 = [tuple(A + X * ra * math.cos(a + ro) + N * ra * .86 * math.sin(a + ro)) for a in ang]; R1 = [tuple(B_ + X * rb * math.cos(a + ro) + N * rb * .86 * math.sin(a + ro)) for a in ang]
        for j in range(3): b.face([R0[j], R1[j], R1[j + 1], R0[j + 1]], m, None, tone, False, sid)
        if cap[0] or i: b.face(R0, t.lime if i == 0 else t.dark, rnd=.5)
        if i == n - 1 and cap[1]: b.face(R1[::-1], t.lime, rnd=.5)
    if bed:
        k = max(1, int(round(L / 1.3)))
        for sg in (-1, 1):
            o = [r + bed * (.5 + .8 * g.random()) for _ in range(k + 1)]; lo = [P + D * L * i / k + X * sg * o[i] + N * (.030 - o[i] * fall) for i in range(k + 1)]; hi = [P + D * L * i / k + X * sg * r * .80 + N * (up + .030) for i in range(k + 1)]
            for i in range(k): q = (tuple(lo[i]), tuple(lo[i + 1]), tuple(hi[i + 1]), tuple(hi[i])); b.face(q if sg > 0 else q[::-1], t.lime, rnd=.5)


def eave(b, E0, E1, t, out, drop=.12, m=None, back=.45, rafters=True, seed=0):
    """Board under the edge of the tiles from E0 to E1 (left to right as seen from outside), boards below the overhang and the ends of the rafters. out: unit vector away from the house."""
    E0, E1, O = np.asarray(E0, float), np.asarray(E1, float), np.asarray(out, float); D = E1 - E0; L = float(np.linalg.norm(D)); D = D / L; Z = np.array((0, 0, 1.)); m = m or t.board; q = lambda s, o, z: tuple(E0 + D * s + O * o + Z * z)
    b.quad(q(0, 0, -drop), q(L, 0, -drop), q(L, 0, -.005), q(0, 0, -.005), m); b.quad(q(0, -back, -.03), q(L, -back, -.03), q(L, -.02, -.03 - .02), q(0, -.02, -.03 - .02), t.under)
    if rafters:
        n = max(2, int(round(L / .62)))
        for i in range(n):
            s = L * (i + .5) / n - .04; a, c = -.13, -.045; b.quad(q(s, .0 - .03, a + .03), q(s + .08, -.03, a + .03), q(s + .08, -.03, c), q(s, -.03, c), m)          # head, sides, underside
            b.quad(q(s, -back, a - .02), q(s, -.03, a + .03), q(s, -.03, c), q(s, -back, c), m); b.quad(q(s + .08, -.03, a + .03), q(s + .08, -back, a - .02), q(s + .08, -back, c), q(s + .08, -.03, c), m); b.quad(q(s, -back, a - .02), q(s + .08, -back, a - .02), q(s + .08, -.03, a + .03), q(s, -.03, a + .03), m)


def rake(b, P, Q, t, out, drop=.15, back=.22, row=True, seed=0, m=None):
    """Sloping edge of a gable roof from the eave P up to the ridge Q: barge board, a row of tiles set in lime along the edge, boards under the overhang. out: unit vector away from the gable."""
    P, Q, O = np.asarray(P, float), np.asarray(Q, float), np.asarray(out, float); Z = np.array((0, 0, 1.)); D = (Q - P) / np.linalg.norm(Q - P); m = m or t.board; fl = float(np.cross(D, Z) @ O) < 0; q = lambda *p: b.face([tuple(x) for x in (p[::-1] if fl else p)], m, ((1, 0), (0, 0), (0, 1), (1, 1)) if fl else ((0, 0), (1, 0), (1, 1), (0, 1)), .5)
    q(P - Z * drop, Q - Z * drop, Q + Z * .045, P + Z * .045); n = [P - Z * drop - O * back, Q - Z * drop - O * back, Q - Z * drop, P - Z * drop]; b.face([tuple(x) for x in (n[::-1] if fl else n)], t.under, rnd=.5)
    if row: ridge(b, P - D * .05 - O * .075, Q - O * .075, t, .082, row if row is not True else .42, .4, 0, seed + 11, up=.050)


def gutter(b, E0, E1, t, out, r=.075, drop=.05, m=None, litter=True, seed=0, sag=.02):
    """Hanging gutter, open towards the sky, on hooks; leaves and grass lie in it."""
    E0, E1, O = np.asarray(E0, float), np.asarray(E1, float), np.asarray(out, float); D = E1 - E0; L = float(np.linalg.norm(D)); D = D / L; Z = np.array((0, 0, 1.)); m = m or t.zinc; n = max(1, int(round(L / 3.2))); g = np.random.default_rng(seed + 9); sec = ((0., 0.), (.04, -r * .8), (.10, -r), (.155, -r * .55), (.165, .012)); q = lambda i, k, d=0.: tuple(E0 + D * L * i / n + O * (sec[k][0] + (d if k > 1 else -d)) + Z * (sec[k][1] - drop - d * (0 < k < 4) - sag * math.sin(math.pi * i / n) + .01 * ((i * 7 + seed) % 3 - 1)))
    for i in range(n):
        for k in range(4): b.quad(q(i + 1, k), q(i, k), q(i, k + 1), q(i + 1, k + 1), t.dark if k == 1 else m); b.quad(q(i, k, .006), q(i + 1, k, .006), q(i + 1, k + 1, .006), q(i, k + 1, .006), m)
    for i in (0, n): p = [q(i, k) for k in range(5)]; b.face(p if i else p[::-1], m); b.face(p[::-1] if i else p, m)
    if litter:
        for i in range(n):
            if g.random() < .55: a = g.uniform(.05, .6); w = g.uniform(.4, 1.1); p = E0 + D * min(L - .1, L * (i + a) / n) + O * .09 + Z * (-drop - r * .72); c = p + D * min(w, L - .1 - L * (i + a) / n); b.quad(tuple(p - O * .055), tuple(p + O * .06), tuple(c + O * .06), tuple(c - O * .055), t.leaves)


# ==================================================================================================== chimneys and other things on the roof
def sooty(m, name, z0, z1, k=.62):
    """The same material, black with smoke between the heights z0 and z1 (metres of the model)."""
    import copy
    n = copy.copy(m); n.name = name

    def f(q): r = dict(m.f(q)); d = step(q.z + (q.fbm(3, 3, .6, 4) - .5) * .5, z0, z1) * k; r['c'] = mix(r['c'], C('#2b2622'), d); r['paint'] = np.asarray(r.get('paint', 0.)) * (1 - d); return r
    n.f = f; return n


def chimney(b, x, y, z0, z1, m, t, w=.60, d=.46, pots=2, cap='pots', band=True, name=None):
    """Chimney from z0 (inside the roof) to z1. cap: 'pots' of clay, 'tent' of two tiles, 'cowl' of sheet metal, 'arch' (little brick house with openings, as on old Istanbul roofs)."""
    s = sooty(m, (name or m.name) + f'_soot{int(z1 * 10)}', z1 - 1.0, z1 + .05); x0, x1, y0, y1 = x - w / 2, x + w / 2, y - d / 2, y + d / 2; b.box(x0, x1, y0, y1, z0, z1, s, 'u')
    if band: b.box(x0 - .035, x1 + .035, y0 - .035, y1 + .035, z1 - .30, z1 - .22, s, ''); b.box(x0 - .055, x1 + .055, y0 - .055, y1 + .055, z1 - .10, z1 - .03, s, '')
    if cap == 'arch':
        zt = z1 + .30; n = 3
        for i in range(n + 1): u = x0 + (w - .10) * i / n; [b.box(u, u + .10, v, v + .10, z1, zt, s, 'tu') for v in (y0, y1 - .10)]
        b.box(x0 - .05, x1 + .05, y0 - .05, y1 + .05, zt, zt + .05, t.slab, ''); b.quad((x0, y0 + .1, z1 + .01), (x1, y0 + .1, z1 + .01), (x1, y1 - .1, z1 + .01), (x0, y1 - .1, z1 + .01), t.dark); c = (y0 + y1) / 2; e = .12; b.quad((x0 - e, y0 - e, zt + .06), (x1 + e, y0 - e, zt + .06), (x1 + e, c, zt + .26), (x0 - e, c, zt + .26), t.caps, .31); b.quad((x1 + e, y1 + e, zt + .06), (x0 - e, y1 + e, zt + .06), (x0 - e, c, zt + .26), (x1 + e, c, zt + .26), t.caps, .72)
        for u, fl in ((x0 - e, True), (x1 + e, False)): b.face([(u, y0 - e, zt + .05), (u, y1 + e, zt + .05), (u, c, zt + .25)], t.lime, flip=fl)
        ridge(b, (x0 - e, c, zt + .24), (x1 + e, c, zt + .24), t, .07, .30, .5, 0, 3); return zt + .4
    b.box(x0 - .075, x1 + .075, y0 - .075, y1 + .075, z1 - .03, z1 + .035, t.slab, '')
    for i in range(pots):
        u = x0 + w * (i + .5) / pots
        if cap == 'pots': h = .30 + .07 * (i % 2); b.lathe([(.105, 0), (.090, h * .75), (.115, h * .80), (.115, h), (.085, h), (.080, h - .10)], t.pot, 10, u, y, z1 + .03); b.face([(u + .084 * math.cos(a), y + .084 * math.sin(a), z1 + h - .02) for a in np.arange(8) * math.pi / 4], t.dark, rnd=.5)
        elif cap == 'tent': e = .13; [b.quad((u - .10 * sg, y - e * 1.4, z1 + .03), (u - .10 * sg, y + e * 1.4, z1 + .03), (u, y + e * 1.4, z1 + .28), (u, y - e * 1.4, z1 + .28), t.caps, .2 + .3 * i) if sg < 0 else b.quad((u - .10, y + e * 1.4, z1 + .03), (u - .10, y - e * 1.4, z1 + .03), (u, y - e * 1.4, z1 + .28), (u, y + e * 1.4, z1 + .28), t.caps, .6 + .2 * i) for sg in (-1, 1)]; [b.face([(u - .10, v, z1 + .03), (u + .10, v, z1 + .03), (u, v, z1 + .27)], t.dark, flip=v > y) for v in (y - e * 1.2, y + e * 1.2)]
        else: b.tube([(u, y, z1), (u, y, z1 + .62)], .062, t.zinc, 8); b.lathe([(.14, 0), (.13, .02), (.012, .12), (0, .125)], t.zinc, 10, u, y, z1 + .68); b.lathe([(0, 0), (.14, .0)], t.dark, 10, u, y, z1 + .68); [b.tube([(u + .07 * math.cos(a), y + .07 * math.sin(a), z1 + .58), (u + .10 * math.cos(a), y + .10 * math.sin(a), z1 + .69)], .008, t.zinc, 3) for a in (0, 2.1, 4.2)]
    return z1 + .35


def solar(b, x, y, z, t, rot=0, n=2, tilt=38):
    """Solar water heater: panels on a frame of angle iron with the white tank lying behind them. Its foot (front edge) at (x, y, z); rot 0: the panels look to the street of the kit (-y)."""
    a = math.radians(tilt); W, H = 1.0, 1.9; c, s = math.cos(a), math.sin(a)
    with b.at(x=x, y=y, z=z, rot=rot):
        with b.at(z=.18, rx=tilt - 0):
            for i in range(n): u = (i - n / 2) * (W + .05); b.box(u, u + W, 0, H, -.09, 0, t.zinc, ''); b.quad((u + .045, .045, .004), (u + W - .045, .045, .004), (u + W - .045, H - .045, .004), (u + .045, H - .045, .004), t.glass, .5)
        L = n * (W + .05) / 2; yb, zb = H * c, .18 + H * s
        for u in (-L + .1, L - .15): b.tube([(u, .05, 0), (u, .05, .16)], .02, t.iron, 4); b.tube([(u, yb + .22, 0), (u, yb + .22, zb)], .02, t.iron, 4); b.tube([(u, .05, .05), (u, yb + .22, .05)], .016, t.iron, 4); b.tube([(u, yb + .22, .10), (u, .9 * c, .18 + .9 * s - .1)], .014, t.iron, 4)
        with b.at(x=-L + .04, y=yb + .26, z=zb + .26, ry=90): r = .27; b.lathe([(0, -.04), (r * .8, -.02), (r, .05), (r, 2 * L - .13), (r * .8, 2 * L - .06), (0, 2 * L - .04)], t.white, 16); b.lathe([(r + .006, .4), (r + .006, .46)], t.grey, 16); b.lathe([(r + .006, 2 * L - .5), (r + .006, 2 * L - .44)], t.grey, 16)
        b.tube([(L - .2, yb + .1, zb + .05), (L + .06, yb + .1, zb - .2), (L + .06, .4, .25), (L - .1, .2, .22)], .022, t.dark, 5)


def on_slope(b, E0, U, W, N, u, v, h=0.):
    """Axes that lie on a roof face: x along the eave, y up the slope, z away from it, origin u metres along and v metres up."""
    M = np.eye(4); M[:3, 0] = U; M[:3, 1] = W; M[:3, 2] = N; M[:3, 3] = np.asarray(E0, float) + np.asarray(U) * u + np.asarray(W) * v + np.asarray(N) * h; return b.at(m=M)


def frame_of(E0, E1, R0):
    """U, W, N of a face for on_slope."""
    E0, E1, R0 = (np.asarray(x, float) for x in (E0, E1, R0)); U = (E1 - E0) / np.linalg.norm(E1 - E0); W = R0 - E0; W = W - U * (W @ U); W = W / np.linalg.norm(W); return U, W, np.cross(U, W)


def skylight(b, w, h, t, open_=0):
    """Old iron roof window in the axes of on_slope; lead around it."""
    b.bevbox(-.16, w + .16, -.18, h + .12, .0, .075, t.zinc, .02, 'u'); b.box(0, w, 0, h, .075, .13, t.iron, 'u')
    with b.at(y=h, z=.14, rx=-open_):
        b.box(-.02, w + .02, -h - .02, 0, 0, .035, t.iron, '' if open_ else 'u'); g = S.metal('skyglass', '#5f7480', .05, 0, gloss=.12); n = max(1, int(round(w / .42)))
        for i in range(n): b.quad((w * i / n + .025, -h + .025, .040), (w * (i + 1) / n - .025, -h + .025, .040), (w * (i + 1) / n - .025, -.025, .040), (w * i / n + .025, -.025, .040), g)


def patch(b, w, h, t, m, seed=0, stones=5, brick=None, lift=.085):
    """Tarpaulin or sheet laid over a leak, with bricks on it; axes of on_slope, lower left corner at the origin."""
    g = np.random.default_rng(seed + 21); nu, nv = 5, 4; sid = b._sid(); P = [[(w * i / nu + (g.normal(0, .035) if i in (0, nu) else 0), h * j / nv + (g.normal(0, .04) if j in (0, nv) else 0), lift + g.normal(0, .010) - (.05 if i in (0, nu) or j in (0, nv) else 0)) for i in range(nu + 1)] for j in range(nv + 1)]
    for j in range(nv):
        for i in range(nu):
            q = (P[j][i], P[j][i + 1], P[j + 1][i + 1], P[j + 1][i]); uv = [((i + a) / nu * (w if m.name.startswith('corr') else 1), (j + c) / nv * (h if m.name.startswith('corr') else 1)) for a, c in ((0, 0), (1, 0), (1, 1), (0, 1))]; b.face(q[:3], m, uv[:3], .5, False, sid); b.face((q[0], q[2], q[3]), m, (uv[0], uv[2], uv[3]), .5, False, sid)
    for i in range(stones):
        u, v = ((i + .5) / stones * w, .10 if i % 2 else h - .12); r = g.uniform(-25, 25)
        with b.at(x=u, y=v, z=lift, rot=r): b.box(-.11, .11, -.055, .055, -.02, .07, brick or t.caps, 'u')


def aerial(b, x, y, z, t, h=2.4, rot=0, bent=0., arms=(.30, .36, .42, .48, .55)):
    """Television aerial of the eighties, a little out of plumb, held by wires."""
    with b.at(x=x, y=y, z=z, rot=rot, ry=bent):
        b.tube([(0, 0, -.2), (0, 0, h)], .020, t.zinc, 5); b.tube([(0, -.65, h - .15), (0, .55, h - .15)], .012, t.zinc, 4); [b.tube([(-l, -.6 + i * .27, h - .15), (l, -.6 + i * .27, h - .15)], .008, t.zinc, 3) for i, l in enumerate(arms)]
        [b.tube([(0, 0, h * .7), (math.cos(a) * 1.0, math.sin(a) * 1.0, .02)], .004, t.iron, 3) for a in (.6, 2.7, 4.8)]
