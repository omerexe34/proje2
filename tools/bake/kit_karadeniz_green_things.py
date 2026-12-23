"""Things of the Karadeniz kit: tea sacks and basket, milk churns, anchovy crates, maize rack, firewood, tea table, umbrellas, log hives, lantern,
split-rail fence, the old pickup full of tea sacks. Centre at the origin, standing on z = 0, length along x, front to -y."""
import math
import numpy as np
import kit_karadeniz_houses as KH
import kit_karadeniz_mats as KM
import kit_street_parts as P
import kit_street_things as T
import kit_uludag_houses as U
import kit_uludag_wood as WD
import surf as S
from kit_street_autos import M, arch, arches, bar, curve, floor, handle, rimdisc, round_lamp, smooth, wheel
from kit_street_parts import C, Mat, Shell, basket, mix, rand, rpoly, rrect, sc, skin, spline, step, sweep, turn
from kit_uludag_houses import beam, rbox
from kit_uludag_rocks import TAU, blades, rings, rockform, trunk_x
from kit_uludag_wood import tubes
from noise import cells, fbm
from shape import B


# ==================================================================================================== tea leaves in the sack
def tealeaves(name='tealeaves', fresh=.75):
    """Heap of freshly plucked shoots: leaf upon leaf, light and dark, wet."""
    A, B2, D = C('#6d9a30'), C('#b4d253'), C('#3a6424')

    def f(q):
        w = np.stack([q.fbm(9, 2, .6, k) for k in (1, 2, 3)], 1) - .5; X = q.P + w * .04; o = np.zeros((q.n, 3), np.float32); h = np.full(q.n, -1.0); r = np.zeros(q.n)
        for k, (s, st) in enumerate((((1.0, .42, .7), 0), ((.42, 1.0, .7), 1), ((.62, .66, .55), 2))): Y = (X * s + k * 3.1).astype(np.float32); f1, e, rr, _ = cells(Y, .024, .95, 5 + k); z = rr * .8 + .2 * step(e, 0, .006); u = z > h; h = np.where(u, z, h); r = np.where(u, (rr * 7.3) % 1, r); o[u] = np.stack([f1, e, rr], 1)[u]
        c = mix(A, B2, np.clip(r * 1.2 - .1, 0, 1)); c = np.where((r > fresh)[:, None], D * (.8 + .6 * r)[:, None], c); c = sc(c, (.42 + .66 * step(o[:, 1], 0, .0055)) * (.75 + .35 * h) * (1 - .5 * step(q.ao, .2, 1.))); return dict(c=c, h=.016 * h + .006 * step(o[:, 1], 0, .006), paint=0., rough=.58)
    return Mat(name, f, avg=(A + B2) * .42, rough=.58, spec=.16)


def loose(b, m, pts, nrm, n, L=(.045, .085), seed=1, up=.6):
    """Single leaves that stick out of a heap: folded blades of two faces, seen from both sides."""
    r = np.random.default_rng(seed); pts, nrm = np.asarray(pts, float), np.asarray(nrm, float)
    for i in range(n):
        j = int(r.integers(len(pts))); p = pts[j] - nrm[j] * .008; d = nrm[j] * r.uniform(.25, 1.) + r.normal(0, .75, 3) + (0, 0, up * r.random()); d /= np.linalg.norm(d); s_ = np.cross(d, r.normal(0, 1, 3)); s_ /= np.linalg.norm(s_); n_ = np.cross(s_, d); l = r.uniform(*L); w = l * .24; t = p + d * l - n_ * l * .12; k = p + d * l * .5; a, c = k + s_ * w + n_ * w * .35, k - s_ * w + n_ * w * .35; rn = float(r.random())
        for F in ((p, a, t), (t, a, p), (p, t, c), (c, t, p)): b.face(F, m, None, rn, False)


def leafmat(): return Mat('tealeaf', lambda q: dict(c=sc(mix(C('#5f9130'), C('#bcd95c'), q.rnd), .80 + .4 * q.fbm(30, 2, .6, 3)), h=np.zeros(q.n), paint=0., rough=.55), avg='#86ad42', rough=.55, spec=.18, soft=.4)


def weave(name, a, b=None, n=9, dirt=.35, seed=0):
    """Woven sack cloth of the tea gatherers: plastic ribbon weave with coloured stripes, damp and muddy at the bottom. uv: u around (1 = once), v up."""
    A, B2 = C(a), C(b or a)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; w = .5 + .25 * np.sin(q.P[:, 0] * TAU / .012 + q.P[:, 1] * TAU / .012) + .25 * np.sin(q.z * TAU / .012); s_ = ((u * n) % 1); st = (step(np.abs(s_ - .5), .20, .19) + .6 * step(np.abs(np.abs(s_ - .5) - .30), .035, .025)).clip(0, 1) if b else np.zeros(q.n); g = q.fbm(5, 5, .62, seed + 1); fold = q.fbm((7, 7, 2.2), 4, .6, seed + 2); c = mix(A, B2, st); c = sc(c, (.80 + .22 * w) * (.80 + .30 * g)); c = mix(c, sc(np.broadcast_to(C('#6b553c'), (q.n, 3)), .7 + .5 * g), step(q.z + .22 * (g - .5), .26, .0) * dirt * 1.6); return dict(c=sc(c, 1 - .5 * step(q.ao, .1, .9)), h=.0012 * w + .016 * fold, paint=0., rough=.8)
    return Mat(name, f, avg=(A + B2) * .42, rough=.8, spec=.15)


def bigsack(b, x, y, rx, ry, h, m, lm, seed, over=.14, lean=(0, 0), leaves=60, z=0.0, k=20):
    """Sack standing open, its rim turned out in folds, the leaves swell over it."""
    r = np.random.default_rng(seed); ph = r.uniform(0, TAU, 6); rows = []; prof = ((.80, 0), (.97, .05), (1.06, .20), (1.07, .42), (1.0, .66), (.90, .84), (.86, .93), (.95, .985), (1.055, .972), (1.045, 1.020), (.96, 1.030), (.84, .945))        # the last three: upper side of the cloth, turned out over the rim and down to the leaves

    def ring(w, t, amp): return [(x + lean[0] * t + rx * w * (1 + amp * (math.sin(5 * a + ph[0] + 2.2 * t) * .6 + math.sin(9 * a + ph[1] - 1.5 * t) * .4) + .05 * math.sin(2 * a + ph[2])) * math.cos(a), y + lean[1] * t + ry * w * (1 + amp * (math.sin(5 * a + ph[0] + 2.2 * t) * .6 + math.sin(9 * a + ph[1] - 1.5 * t) * .4) + .05 * math.sin(3 * a + ph[3])) * math.sin(a), z + h * t + (.03 * math.sin(3 * a + ph[4]) + .018 * math.sin(7 * a + ph[5])) * max(0, t - .7) / .3) for a in TAU * np.arange(k) / k]
    for w, t in prof: rows.append(ring(w, t, .018 + .055 * max(0, t - .55) + .03 * (t < .1)))
    skin(b, rows, m, True, uv=(1, 1)); top = []; nn = []
    for q, dz in ((.97, -.045), (.80, .42), (.52, .80), (.24, .97), (0., 1.)):
        R = [np.array(p) for p in ring(.90, .95, .06)]; c = np.array([x + lean[0], y + lean[1], z + h * .95]); top.append([c + (p - c) * (q, q, 1) + (0, 0, over * dz + r.normal(0, .014) * (q > 0)) for p in R] if q > 0 else [c + (0, 0, over)] * k)
    skin(b, top[:-1], lm, True); [b.face((top[-2][i], top[-2][(i + 1) % k], top[-1][0]), lm, None, .5) for i in range(k)]
    for j in range(4):
        for p in top[j]: d = p - (x + lean[0], y + lean[1], z + h * .75); top_n = d / np.linalg.norm(d); nn.append(top_n)
    pts = [p for j in range(4) for p in top[j]]; loose(b, leafmat(), pts, nn, leaves, seed=seed + 5)
    return rows


def flap(b, pts, m, t=.007):
    """Piece of cloth with two sides that lie t metres apart (faces in the same place would shade each other in the bake)."""
    p = [np.asarray(q, float) for q in pts]; n = np.cross(p[1] - p[0], p[-1] - p[0]); n = n / (np.linalg.norm(n) + 1e-9) * t / 2; b.face([tuple(q + n) for q in p], m); b.face([tuple(q - n) for q in p[::-1]], m)


def bundle(b, x, y, z, R, h, m, seed, k=18):
    """Cloth bundle tied at the top by its four corners."""
    r = np.random.default_rng(seed); ph = r.uniform(0, TAU, 4); prof = ((.72, 0), (1.0, .10), (1.08, .32), (.98, .58), (.70, .80), (.30, .93), (.16, .98), (.22, 1.05)); rows = [[(x + R * w * (1 + (.04 + .10 * max(0, t - .5)) * math.sin(4 * a + ph[0] + t) + .03 * math.sin(7 * a + ph[1])) * math.cos(a), y + R * .9 * w * (1 + (.04 + .10 * max(0, t - .5)) * math.sin(4 * a + ph[0] + t) + .03 * math.sin(6 * a + ph[2])) * math.sin(a), z + h * t) for a in TAU * np.arange(k) / k] for w, t in prof]; skin(b, rows, m, True, uv=(1, 1))
    for i in range(4): a = TAU * i / 4 + .5; d = np.array([math.cos(a), math.sin(a), .0]); p = np.array([x, y, z + h * 1.0]); q = p + d * R * .42 + (0, 0, .07); e = p + d * R * .70 + (0, 0, -.05); s_ = np.array([-d[1], d[0], 0]) * R * .20; flap(b, (p - s_ * .3, p + s_ * .3, q + s_, q - s_), m); flap(b, (q - s_, q + s_, e), m)


def cloths(): return [weave('sack_white', '#e9e6da', None, 9, .45, 1), weave('sack_blue', '#e6e4dc', '#2f63a8', 14, .4, 2), weave('sack_red', '#e8dcc6', '#b23a2c', 12, .4, 3), weave('sack_green', '#dfe3d2', '#2f7a52', 12, .4, 4)]


def tea_sacks():
    """Four big sacks and bundles bursting with leaves, at the edge of the garden."""
    b = B('tea_sacks', 301); w, bl, rd, gr = cloths(); lm = tealeaves(); bigsack(b, -.55, .12, .40, .36, .86, bl, lm, 11, .20, (-.03, 0), 70); bigsack(b, .30, .20, .42, .38, .94, w, lm, 12, .22, (.05, .02), 74); bigsack(b, -.10, -.36, .34, .30, .62, rd, lm, 13, .18, (0, -.03), 56); bundle(b, .82, -.22, 0, .30, .52, gr, 14)
    r = np.random.default_rng(3); pts = [(r.normal(0, .55), r.normal(-.35, .30), .012) for _ in range(40)]; loose(b, leafmat(), pts, [(0, 0, .3)] * 40, 40, seed=9, up=.1); b.extras = dict(kind='prop'); return b


def tea_sack():
    """One sack, 0.6 m: to be knocked over."""
    b = B('tea_sack', 302); w, bl, rd, gr = cloths(); bigsack(b, 0, 0, .29, .27, .56, bl, tealeaves(), 21, .16, leaves=44, k=16); b.extras = dict(kind='prop'); return b


def tea_basket():
    """Carrying basket of the pickers: wicker, narrower at the foot, two straps, heaped with leaves."""
    b = B('tea_basket', 303); wk = P.wicker('teawicker', '#b08a54', .020, 3); st = weave('strap', '#a93a2e', '#e3cf9c', 4, .2, 5); b.r = np.random.default_rng(2); basket(b, 0, 0, 0, .19, .275, .50, wk, 18, .017, .92); lm = tealeaves(); IN = [[(q * math.cos(a), q * .92 * math.sin(a), z) for a in TAU * np.arange(18) / 18] for q, z in ((.268, .50), (.255, .40))]; [b.face((IN[0][i], IN[0][(i + 1) % 18], IN[1][(i + 1) % 18], IN[1][i]), wk, ((i * .09, .1), (i * .09 + .09, .1), (i * .09 + .09, 0), (i * .09, 0)), .5) for i in range(18)];          # the inside above the leaves
    k = 16; r = b.r; rows = [[(.262 * q * math.cos(a), .242 * q * math.sin(a), .47 + .13 * z + (r.normal(0, .010) if q > 0 else 0)) for a in TAU * np.arange(k) / k] for q, z in ((1., -.10), (.82, .45), (.52, .85), (.22, 1.0), (.02, 1.02))]; skin(b, rows, lm, True); pts = [p for R in rows for p in R]; loose(b, leafmat(), pts, [np.array(p) - (0, 0, .25) for p in pts], 50, seed=4)
    for s in (-1, 1): Q = spline([(s * .11, -.262, .45), (s * .13, -.36, .36), (s * .12, -.33, .16), (s * .10, -.215, .05)], 4); sweep(b, Q, [(-.022, -.003), (.022, -.003), (.022, .003), (-.022, .003)], st)
    b.extras = dict(kind='prop'); return b


# ==================================================================================================== yard
class W(KH._T):
    """Timber of the yard: the same rained-on, grey-brown chestnut as on the houses."""
    def __init__(s): super().__init__(); s.beam = KM.chest('gd_beam', '#70543b', .62, 31, moss=.10); s.board = KM.chest('gd_board', '#7a6048', .72, 32); s.dark = KM.chest('gd_dark', '#433020', .35, 33)


def yard(seed, moss=.6, roof='#85796a'):
    """Materials for things with a roof of split shingles."""
    k = U.H(seed); k.t = W(); k.roof = KM.hartama(f'gd_roof{seed}', roof, seed=seed % 10, moss=moss); k.trim, k.board, k.dark = k.t.beam, k.t.board, k.t.dark; return k


def staves(name, color, w=.105, girth=1.32, age=.5, seed=0):
    """Upright staves around a turned part (its uv counts in turns)."""
    m = KM.planks(name, color, w, 'v', age, seed, gap=.004, length=9., nails=False); f0 = m.f

    def f(q):
        o = q.uv; q.uv = o * np.array([girth, 1.], np.float32)
        try: return f0(q)
        finally: q.uv = o
    m.f = f; return m


def slab(b, k, e, r, x0, x1, t=.045):
    """Slope of a small roof from the eave e to the ridge r, both (y, z): shingles on top, boards below."""
    s = 1 if e[0] < r[0] else -1; L = math.hypot(r[0] - e[0], r[1] - e[1]); a, c = (x0, x1)[::s]; Q = [(a, *e), (c, *e), (c, *r), (a, *r)]; lo = [(x, y, z - t) for x, y, z in Q]; b.face(Q, k.roof, ((0, 0), (x1 - x0, 0), (x1 - x0, L), (0, L))); b.face(lo[::-1], k.t.dark, ((0, L), (x1 - x0, L), (x1 - x0, 0), (0, 0))); b.face((lo[0], lo[1], Q[1], Q[0]), k.board, ((0, 0), (x1 - x0, 0), (x1 - x0, t), (0, t))); b.face((lo[1], lo[2], Q[2], Q[1]), k.board, ((0, 0), (L, 0), (L, t), (0, t))); b.face((lo[3], lo[0], Q[0], Q[3]), k.board, ((0, 0), (L, 0), (L, t), (0, t))); b.face((lo[2], lo[3], Q[3], Q[2]), k.board, ((0, 0), (x1 - x0, 0), (x1 - x0, t), (0, t)))


def churn(b, x, y, h, r, m, seed=0, lid=True):
    """Milk churn of aluminium: shoulder, neck, mushroom lid, two handles."""
    with b.at(x=x, y=y, rot=seed * 40): turn(b, [(r * .94, 0), (r, .012), (r, h * .06), (r * 1.02, h * .075), (r, h * .09), (r, h * .62), (r * 1.02, h * .635), (r, h * .65), (r * .93, h * .72), (r * .66, h * .82), (r * .60, h * .86), (r * .60, h * .93), (r * .72, h * .945), (r * .74, h * .985), (r * .55, h * 1.0), (r * .16, h * 1.015), (r * .16, h * 1.04), (0, h * 1.045)], m, 18); [b.tube(spline([(s * r * .72, 0, h * .80), (s * r * 1.10, 0, h * .88), (s * r * 1.16, 0, h * .76), (s * r * .99, 0, h * .60)], 3), .011, m, 6) for s in (-1, 1)]


def milk_churns():
    b = B('milk_churns', 311); m = P.shine('churn', '#aeb3b3', .30, 4., .5, 3, .04); m2 = P.shine('churn2', '#9fa5a6', .36, 4., .6, 5, .06); churn(b, -.26, .05, .66, .165, m, 1); churn(b, .12, .10, .66, .165, m2, 3); churn(b, .40, -.12, .46, .125, m, 5); bk = staves('pail', '#8a6a48', .075, .74, .35, 7); turn_ = [(0, .02), (.095, .02), (.095, 0), (.105, 0), (.125, .22), (.115, .22), (.108, .16)]
    with b.at(x=-.02, y=-.26): turn(b, turn_, bk, 14); turn(b, [(.109, .165), (0, .165)], P.plain('milk', '#f6f2e6', .12, .5, .4, vary=.03, dirt=0), 14); [turn(b, [(q, z), (q + .004, z + .006), (q, z + .012)], P.shine('pailband', '#5d6062', .4, 3., .6, rust=.3), 14) for q, z in ((.1065, .03), (.121, .17))]; b.tube(spline([(-.12, 0, .21), (-.09, -.02, .33), (.09, -.02, .33), (.12, 0, .21)], 4), .005, P.shine('pailwire', '#5d6062', .4, 3., .6), 5)
    b.extras = dict(kind='prop'); return b


def hamsi():
    """Layer of anchovies: silver sides, blue-green backs, all in one direction."""
    def f(q):
        u = q.P[:, 0] + .012 * np.sin(q.P[:, 1] * 60); v = q.P[:, 1]; j = np.floor(v / .0165); r0 = rand(j, 0 * j, seed=1); x = u / .115 + r0 * 5; i = np.floor(x); fx, fy = x - i, v / .0165 - j; r = rand(i, j, seed=2); body = np.sqrt(np.clip(1 - ((fy - .5) / .5) ** 2, 0, 1)) * np.clip(np.sin(np.pi * np.clip(fx * .93 + .05, 0, 1)), 0, 1) ** .35; k = step(body, .25, .5); back = step(fy + .12 * (r - .5), .55, .80); c = mix(C('#dfe6e8'), C('#3d6474'), back); c = mix(c, C('#c9b98a'), step(np.abs(fy - .55), .06, .02) * .35); ey = step(np.hypot((fx - .10) * 6.5, fy - .55), .22, .14); c = mix(c, C('#14181a'), ey); tail = step(fx, .90, .95); c = mix(c, C('#8a9a96'), tail * .7); c = sc(c, (.22 + .85 * k * body) * (.8 + .4 * r)); return dict(c=c, h=.006 * body, paint=0., rough=.22)
    return Mat('hamsi', f, avg='#9fb0b4', rough=.22, spec=.7)


def fish(b, p, yaw, L, m, tilt=0.0):
    """One anchovy (12 faces), lying on its side."""
    with b.at(x=p[0], y=p[1], z=p[2], rot=yaw, rx=tilt):
        rows = []
        for t, w, h in ((0, .02, .02), (.18, .045, .075), (.45, .05, .095), (.75, .03, .05), (.92, .008, .02)): rows.append([(L * (t - .5), L * w * math.cos(a), L * h * math.sin(a)) for a in TAU * np.arange(6) / 6])
        skin(b, rows, m, True); b.face([(L * .41, 0, 0), (L * .56, 0, .065 * L), (L * .56, 0, -.065 * L)], m); b.face([(L * .41, 0, 0), (L * .56, 0, -.065 * L), (L * .56, 0, .065 * L)], m)


def fish_crates():
    """Anchovies in flat wooden crates, ice, a price board without a brand, two empty crates."""
    b = B('fish_crates', 312); s = T.Set(); wd = P.timber('fishcrate', '#a08158', .60, 9, knots=1.); bl = P.timber('fishcrate_b', '#a08158', .55, 11, paint='#2f7fa6', wear=.35); hm = hamsi(); fm = Mat('fishskin', lambda q: dict(c=sc(mix(C('#e4eaea'), C('#40687a'), step(q.N[:, 2], .15, .6)), .75 + .4 * q.fbm(20, 2, .6, 3)), h=np.zeros(q.n), paint=0., rough=.2), avg='#a9b8bc', rough=.2, spec=.8); ice = Mat('ice', lambda q: dict(c=sc(np.broadcast_to(C('#dbe9ee'), (q.n, 3)), .6 + .5 * cells(q.P, .016, .95, 3)[2]), h=.008 * cells(q.P, .016, .95, 3)[2], paint=0., rough=.15), avg='#cfdfe6', rough=.15, spec=.6); r = np.random.default_rng(5)

    def box(x, y, z, m, full=True, rot=0, hh=.12, W=.54, D=.36):
        with b.at(x=x, y=y, z=z, rot=rot):
            T.crate(b, -W / 2, W / 2, -D / 2, D / 2, 0, hh, m, True, .010, 2)
            b.quad((W / 2, D / 2, 0), (-W / 2, D / 2, 0), (-W / 2, D / 2, hh), (W / 2, D / 2, hh), m)          # the boards of T.crate have no back
            if full:
                R = [[(-W / 2 + .012 + (W - .024) * u, -D / 2 + .012 + (D - .024) * v, hh * .74 + .035 * math.sin(math.pi * u) * math.sin(math.pi * v) + r.normal(0, .003)) for u in np.linspace(0, 1, 7)] for v in np.linspace(0, 1, 5)]; [b.quad(R[j][i], R[j][i + 1], R[j + 1][i + 1], R[j + 1][i], hm) for j in range(4) for i in range(6)]
                for i in range(9): fish(b, (r.uniform(-W * .36, W * .36), r.uniform(-D * .34, D * .34), hh * .74 + .045), r.uniform(-28, 28) + 180 * r.integers(2), r.uniform(.11, .14), fm, r.uniform(60, 120))
                for i in range(7): q = r.uniform(.012, .022); b.blob(r.uniform(-W * .42, W * .42), r.uniform(-D * .40, D * .40), hh * .80, q, q, q * .8, ice, i, .3, 5, 3)
    for i in range(3): box(-.34 + r.normal(0, .008), .02, .135 * i, (wd, bl, wd)[i], i == 2, r.normal(0, 2))
    for i in range(2): box(.25, .05 + r.normal(0, .01), .135 * i, (bl, wd)[i], i == 1, r.normal(0, 3))
    with b.at(x=.31, y=-.52, z=.012, rx=38, rot=6): box(0, .18, .0, wd, True)
    [b.box(.31 + s_ * .17 - .02, .31 + s_ * .17 + .02, -.235, -.20, 0, .20, wd) for s_ in (-1, 1)]
    b.extras = dict(kind='prop'); return b


def corn_ear(b, p, d, L, r, m, hk, k=8):
    p, d = np.asarray(p, float), np.asarray(d, float); d /= np.linalg.norm(d); a = np.array([1., 0, 0]) if abs(d[0]) < .8 else np.array([0, 1., 0]); u = np.cross(d, a); u /= np.linalg.norm(u); v = np.cross(d, u); rows = [[tuple(p + d * L * t + r * w * (u * math.cos(TAU * j / k) + v * math.sin(TAU * j / k))) for j in range(k)] for t, w in ((0, .60), (.14, 1.), (.72, .92), (1.0, .10))]; skin(b, rows, m, True, uv=(1, L)); [b.face((p + (u * math.cos(q) + v * math.sin(q)) * r * .5, p + (u * math.cos(q + .9) + v * math.sin(q + .9)) * r * .5, p - d * L * .35 + (u * math.cos(q + .4) + v * math.sin(q + .4)) * r * 2.2), hk, None, .5, True) for q in (0, 3.1)]


def corn_rack():
    """Maize hung up to dry under a small roof: dense rows of golden ears."""
    b = B('corn_rack', 313); k = yard(313, .55); t = k.t; r = np.random.default_rng(6); cm = kernels('maize', '#d98f1a', '#f3c23c'); cm2 = kernels('maize_red', '#8f2c1a', '#c8542a'); hk = P.plain('husk', '#d9c99a', .9, .05, vary=.25, soft=.4)
    for s in (-1, 1): [tubes(b, (s * 1.0, y, -.3), (s * 1.0, y * .55, 2.02), .045, .038, t.pole, t.end, 7) for y in (-.26, .26)]
    for z, y in ((1.86, 0), (1.42, -.02), (.98, .02)):
        tubes(b, (-1.08, y, z), (1.08, y, z), .026, .024, t.pole, t.end, 6); n = 17
        for i in range(n):
            x = -.92 + 1.84 * i / (n - 1) + r.normal(0, .008)
            for s in (-1, 1): L = r.uniform(.19, .25); corn_ear(b, (x + s * .022, y + s * .040, z - .050 - r.uniform(0, .035)), (r.normal(0, .07), s * r.uniform(.02, .12), -1), L, r.uniform(.026, .031), cm2 if r.random() < .10 else cm, hk, 5)
    for s in (-1, 1): beam(b, (s * 1.0, -.46, 1.93), (s * 1.0, .46, 1.93), .05, .06, t.beam)
    [slab(b, k, (s * .58, 1.93), (0, 2.27), -1.26, 1.26, .035) for s in (-1, 1)]; tubes(b, (-1.29, 0, 2.275), (1.29, 0, 2.275), .046, .042, t.pole, t.end, 7); b.extras = dict(kind='prop'); return b


def kernels(name, a, b):
    """Dry maize: rows of kernels. uv: u around, v metres."""
    def f(q): u, v = q.uv[:, 0] * 14, q.uv[:, 1] / .0088; k = np.floor(u); fu = u - k; v = v + .5 * (k % 2); j = np.floor(v); fv = v - j; r = rand(k.astype(int) % 14, j.astype(int), seed=5); d = np.sqrt(np.clip(1 - ((fu - .5) / .5) ** 2, 0, 1)) * np.sqrt(np.clip(1 - ((fv - .5) / .5) ** 2, 0, 1)); c = mix(C(a), C(b), np.clip(r * .7 + .5 * q.rnd - .1, 0, 1)); return dict(c=sc(c, .40 + .72 * d), h=.0018 * d, paint=0., rough=.45)
    return Mat(name, f, avg=mix(C(a)[None], C(b)[None], np.array([.5]))[0] * .8, rough=.45, spec=.3)


def woodpile_long():
    """Long stack of split beech between posts under a mossy board roof, 3.2 m."""
    b = B('woodpile_long', 314); k = yard(314, .70); U.firewood(b, k, -1.50, 1.50, .06, 1.10, y=.21, seed=11)
    with b.at(rot=180): U.firewood(b, k, -1.50, 1.50, .06, 1.10, y=.21, seed=12)
    for s in (-1, 1):
        r = np.random.default_rng(20 + s); b.box(s * 1.52 - .02, s * 1.52 + .02, -.30, .30, 0, 1.08, k.t.bark)
        for i in range(9): z = .12 + .115 * i; tubes(b, (s * 1.50, -.26 + r.normal(0, .02), z), (s * 1.50, .26 + r.normal(0, .02), z), .056, .052, k.t.bark, k.t.end, 6)
        [tubes(b, (s * 1.60, y, -.3), (s * 1.60, y, 1.34 if y < 0 else 1.52), .055, .05, k.t.pole, k.t.end, 7) for y in (-.30, .30)]; beam(b, (s * 1.60, -.56, 1.30), (s * 1.60, .58, 1.60), .07, .08, k.trim)
    slab(b, k, (-.62, 1.335), (.64, 1.665), -1.78, 1.78, .05)
    b.quad((-1.50, -.125, 1.055), (1.50, -.125, 1.055), (1.50, .125, 1.055), (-1.50, .125, 1.055), k.dark)          # closes the gap between the two rows
    blades(b, k.t.grass, [(-1.5, -.30, 0), (1.5, -.30, 0)], 44, .26, 5); b.extras = dict(kind='prop'); return b


def stool_table_tea():
    """Low table in front of a house: tea glasses, double teapot, hazelnuts, four small stools."""
    b = B('stool_table_tea', 315); s = T.Set(); wd = KM.chest('teatable', '#7d5b3f', .40, 34); top = P.cloth('teacloth', '#b7332a', '#f4eddc', 'check', 9, soft=.2); H = .46; [b.tube([(x * 1.08, y * 1.08, 0), (x, y, H - .03)], [.018, .024], wd, 6, caps=True) for x in (-.26, .26) for y in (-.26, .26)]; rbox(b, -.34, .34, -.34, .34, H - .035, H, wd, .008); b.quad((-.345, -.345, H + .003), (.345, -.345, H + .003), (.345, .345, H + .003), (-.345, .345, H + .003), top)
    for a, c in (((-.345, -.345), (.345, -.345)), ((-.345, .345), (-.345, -.345)), ((.345, -.345), (.345, .345)), ((.345, .345), (-.345, .345))): b.quad((*a, H - .11), (*c, H - .11), (*c, H + .003), (*a, H + .003), top)
    [T.tea(b, x, y, H + .004, s, f) for x, y, f in ((-.20, -.20, .8), (.21, -.16, .55), (.14, .22, .8), (-.22, .17, .7))]; ch = P.shine('teapot', '#b9bdbd', .20, 6., .3, 4)
    with b.at(x=.0, y=.02, z=H + .004): turn(b, [(.075, 0), (.10, .03), (.10, .08), (.075, .115), (.055, .12)], ch, 14); turn(b, [(.055, .12), (.072, .145), (.070, .19), (.045, .215), (.015, .225), (.015, .245), (0, .25)], ch, 14); b.tube(spline([(-.09, 0, .05), (-.15, 0, .075), (-.175, 0, .115)], 3), [.014, .010, .009, .008, .008, .008, .007], ch, 7); b.tube(spline([(-.065, 0, .16), (-.11, 0, .18), (-.13, 0, .21)], 3), .008, ch, 6); b.tube(spline([(.09, 0, .10), (.15, 0, .10), (.15, 0, .03), (.10, 0, .03)], 3), .008, s.dark, 6); b.tube(spline([(.065, 0, .19), (.115, 0, .19), (.115, 0, .145), (.07, 0, .145)], 3), .007, s.dark, 6)
    turn_pl = [(.0, .006), (.05, .006), (.085, .022), (.082, .024), (.05, .011)]
    with b.at(x=.20, y=.02, z=H + .004): turn(b, turn_pl, s.china, 12); nm = P.plain('nut', '#a9703a', .5, .3, vary=.3); r = np.random.default_rng(2); [b.blob(r.normal(0, .025), r.normal(0, .025), .018 + .008 * (i % 2), .009, .009, .009, nm, i, .1, 5, 3) for i in range(12)]
    for x, y, a in ((-.66, -.12, 8), (.64, -.22, -12), (.10, -.68, 20), (-.05, .68, -6)):
        with b.at(x=x, y=y, rot=a): T.stool(b, s, .34, .33, wd)
    b.extras = dict(kind='prop'); return b


def umbrella(b, p, d, L, R, cols, open_=0.0, seed=0, crook=True, m=None):
    """Umbrella: foot p, direction d. open_: 0 closed … 1 open."""
    n = 8; h = P.plain('umb_handle', '#4a2f1c', .4, .4); st = P.shine('umb_stick', '#8a8f92', .3, 4., .3); M4, _ = P.frame(p, np.asarray(p, float) + np.asarray(d, float))
    with b.at(m=M4):                                                           # the stick runs along local x
        b.tube([(0, 0, 0), (L, 0, 0)], .0065, st, 5)
        if crook: b.tube(spline([(0, 0, 0), (-.05, 0, 0), (-.085, .03, 0), (-.06, .062, 0), (-.03, .055, 0)], 3), .010, h, 6)
        pt = lambda x, r_, a: (x, r_ * math.cos(a), r_ * math.sin(a))
        if open_ > .5:                                                         # eight fields that hang a little between their ribs; the two sides of the cloth lie 5 mm apart
            rs = [(0, L * .970, 0), (R * .20, L * .955, .003), (R * .42, L * .910, .010), (R * .64, L * .845, .020), (R * .84, L * .750, .030), (R, L * .640, .040)]
            for i in range(n):
                a, e = TAU * i / n, TAU * (i + 1) / n; mt = m[i % len(m)]; so, si = b._sid(), b._sid()
                for j, ((r0, x0, d0), (r1, x1, d1)) in enumerate(zip(rs[:-1], rs[1:])):
                    for side, sd in ((0, so), (1, si)):
                        g = lambda r_, x_, d_, w: pt(x_ + d_ * math.sin(math.pi * w) - .006 * side, max(0, r_ * (1 - (1 - math.cos(math.pi / n)) * math.sin(math.pi * w)) - .003 * side), a + (e - a) * w)
                        for w0, w1 in ((0, .5), (.5, 1)):
                            F, t = [g(r0, x0, d0, w0), g(r0, x0, d0, w1), g(r1, x1, d1, w1), g(r1, x1, d1, w0)], [(w0, j / 5), (w1, j / 5), (w1, (j + 1) / 5), (w0, (j + 1) / 5)]
                            if r0 == 0: F, t = F[1:], t[1:]
                            b.face(F, mt, t, .5, not side, sd)
                b.tube([pt(L * .70, .006, a), pt(L * .835, R * .60, a)], .003, st, 3)
            b.tube([(L * .965, 0, 0), (L * 1.045, 0, 0)], [.009, .004], st, 6, caps=True)
        else:                                                                  # wrapped: a star of folds, held by a strap
            rs = [(.007, L * .20), (.028, L * .29), (.036, L * .50), (.030, L * .74), (.013, L * .93), (.007, L * .985)]; q = 10; f = lambda i: 1.22 if i % 2 else .72
            for i in range(q):
                a, e = TAU * i / q, TAU * (i + 1) / q; mt = m[(i // 2) % len(m)]
                for j, ((r0, x0), (r1, x1)) in enumerate(zip(rs[:-1], rs[1:])): b.face((pt(x0, r0 * f(i), a + .22 * j), pt(x0, r0 * f(i + 1), e + .22 * j), pt(x1, r1 * f(i + 1), e + .22 * (j + 1)), pt(x1, r1 * f(i), a + .22 * (j + 1))), mt, ((.3, j / 5), (.7, j / 5), (.7, (j + 1) / 5), (.3, (j + 1) / 5)), .5)
            b.tube([(L * .97, 0, 0), (L * 1.03, 0, 0)], [.007, .003], st, 5, caps=True); b.tube([(L * .44, .038 * math.cos(a), .038 * math.sin(a)) for a in TAU * np.arange(8) / 8], .0045, h, 4, closed=True)


def umbrella_stand():
    """Rain country: an old barrel full of umbrellas in front of the door, one stands open to dry."""
    b = B('umbrella_stand', 316); wd = staves('barrel', '#76563b', .110, 1.32, .55, 41); ir = P.shine('hoop', '#4e5154', .42, 3., .6, rust=.4); cl = lambda n, c: P.cloth('umb_' + n, c, '#f4ecd8', 'plain', soft=.35); red, yel, blu, grn, crm, prp = (cl(n, c) for n, c in (('r', '#c62f25'), ('y', '#eab22a'), ('b', '#2f6fae'), ('g', '#2f8a5f'), ('c', '#f0e6cf'), ('p', '#8a4f9e'))); n = 16
    prof = [(.17, 0), (.205, .14), (.215, .28), (.205, .42), (.18, .54), (.165, .54), (.17, .40)]
    with b.at(x=-.25): turn(b, prof, wd, n); [turn(b, [(q, z), (q + .004, z + .004), (q + .004, z + .026), (q, z + .03)], ir, n) for q, z in ((.186, .05), (.214, .17), (.214, .35), (.192, .455))]; turn(b, [(.16, .40), (0, .40)], P.plain('barreldark', '#1d1712', .9, .1), 12)
    for i, (a, t, ms) in enumerate(((20, .16, (red,)), (100, .20, (yel, blu)), (190, .15, (grn,)), (260, .20, (blu,)), (320, .13, (crm, red)), (150, .08, (prp,)))): q = math.radians(a); d = np.array([math.cos(q) * t, math.sin(q) * t, 1.]); foot = np.array([-.25 + math.cos(q) * .05, math.sin(q) * .05, .98 + .03 * (i % 3)]); umbrella(b, foot + d * .10, -d, .86, .5, None, 0, i, True, ms)
    umbrella(b, (.36, -.05, .16), (.42, -.30, .72), .80, .54, None, 1.0, 9, True, (red, crm)); b.extras = dict(kind='prop'); return b


def beehive_logs():
    """Hives of hollow lime trunks lying on a rack under a shingle roof, as the honey farmers of the mountains build them."""
    b = B('beehive_logs', 317); k = yard(317, .60); t = k.t; r = np.random.default_rng(8); disc = rings('hivedisc', '#b08a58', '#7a5838')
    for s in (-1, 1): [tubes(b, (s * .95, y, -.3), (s * .95, y, 1.10 if y < 0 else 1.30), .055, .048, t.pole, t.end, 7) for y in (-.42, .42)]; beam(b, (s * .95, -.50, .44), (s * .95, .50, .44), .07, .09, t.beam)
    [tubes(b, (-1.12, y, .52), (1.12, y, .52), .042, .038, t.pole, t.end, 7) for y in (-.32, .32)]
    for i, (x, z, R) in enumerate(((-.66, .75, .185), (-.22, .74, .175), (.23, .755, .19), (.67, .74, .175))):
        with b.at(x=x, y=0, z=z, rot=90 + r.normal(0, 2)):
            rw = trunk_x(b, -.56, .54, 0, 0, R, R * .94, t.bark, disc, 40 + i, 11, 3, ends=(False, False)); [b.face(Q, disc, [(p[1], p[2]) for p in Q], .3 + .13 * i) for Q in (rw[0], rw[-1][::-1])]; ho = P.plain('hole', '#1a130d', .9, .05); [b.face([(-.565, u + q * math.cos(a), v + q * math.sin(a)) for a in -TAU * np.arange(8) / 8], ho) for u, v, q in ((0, -R * .35, .020), (-.05, -R * .15, .013), (.05, -R * .15, .013))]; [b.tube([(e, (R * 1.02) * math.cos(a), (R * 1.02) * math.sin(a)) for a in TAU * np.arange(12) / 12], .007, t.iron, 4, closed=True) for e in (-.46, .44)]
    for s in (-1, 1): beam(b, (s * .95, -.72, 1.00), (s * .95, .66, 1.36), .07, .08, k.trim)
    slab(b, k, (-.78, 1.03), (.72, 1.42), -1.24, 1.24, .05)
    [rockform(b, x, y, 1.03 + (y + .78) * .26 + .05, .11, .09, .06, t.rock, 3170 + i, 1, 8, .12, low=-9) for i, (x, y) in enumerate(((-.8, -.4), (.1, -.5), (.75, .1), (-.35, .3)))]; blades(b, t.grass, [(-1.0, -.42, 0), (1.0, -.42, 0)], 40, .30, 5); b.extras = dict(kind='prop'); return b


def lantern_wood():
    """Crooked chestnut post with an arm and an oil lantern, 2.3 m."""
    b = B('lantern_wood', 318); t = W(); s = T.Set(); tubes(b, (0, 0, -.4), (.03, .02, 2.25), .075, .055, t.pole, t.end, 9, 4, .03); beam(b, (-.06, .015, 2.02), (.56, .015, 2.06), .055, .065, t.beam); beam(b, (.02, .015, 1.66), (.36, .015, 2.02), .045, .050, t.beam); b.tube([(.50, .015, 2.03), (.50, .015, 1.94)], .006, t.iron, 4); b.tube([(.50 + .05 * math.cos(a), .015, 1.905 + .05 * math.sin(a)) for a in TAU * np.arange(10) / 10], .005, t.iron, 4, closed=True)
    with b.at(x=.50, y=.015, z=1.50): g = P.plain('lampglow', '#ffd79a', .15, .5, .6, emit=.55, vary=.05, dirt=.1); turn(b, [(0, 0), (.075, 0), (.08, .012), (.08, .045), (.055, .06)], t.iron, 10); turn(b, [(.050, .06), (.068, .11), (.068, .17), (.048, .225)], g, 10); turn(b, [(.052, .225), (.082, .235), (.060, .275), (.030, .30), (.030, .325), (0, .335)], t.iron, 10); [b.tube([(.078 * math.cos(a), .078 * math.sin(a), .03), (.092 * math.cos(a), .092 * math.sin(a), .14), (.076 * math.cos(a), .076 * math.sin(a), .24)], .004, t.iron, 4) for a in (0, TAU / 4, TAU / 2, 3 * TAU / 4)]
    [rockform(b, .20 * math.cos(a), .18 * math.sin(a), .04, .12, .10, .10, t.rock, 3180 + i, 1, 8, .12, low=-.2) for i, a in enumerate(np.arange(5) * TAU / 5)]; blades(b, t.grass, [(-.22, -.15, 0), (.22, -.15, 0)], 14, .26, 5); b.extras = dict(kind='prop'); return b


def fence_split():
    """Fence of split chestnut rails in crossed stakes, 3.0 m from stake to stake."""
    b = B('fence_split', 319); t = W(); r = np.random.default_rng(12); wd = KM.chest('splitrail', '#7f6a54', .95, 51, moss=.22); x0 = -1.5
    for x in (x0, 0.0): q = r.normal(0, .02, 4); splitbar(b, (x - .02 + q[0], -.20, -.30), (x + .03, .13, 1.12), .085, .055, wd, r); splitbar(b, (x + .05 + q[1], .20, -.30), (x - .02, -.13, 1.08), .080, .055, wd, r)
    for z, y in ((.98, .0), (.66, -.075), (.42, .075), (.18, -.10)): splitbar(b, (x0 - .20, y + r.normal(0, .012), z + r.normal(0, .02)), (.10 + r.uniform(0, .1), y + r.normal(0, .012), z + r.normal(0, .02)), .115, .050, wd, r); splitbar(b, (-.12, y + .035, z + .03), (1.62, y + r.normal(0, .012), z + r.normal(0, .02)), .110, .050, wd, r)
    blades(b, t.grass, [(x0 - .2, -.05, 0), (x0 + .25, -.05, 0)], 16, .32, 5); blades(b, t.grass, [(-.25, -.05, 0), (.25, -.05, 0)], 14, .32, 6); b.extras = dict(kind='fence', span=3.0); return b


def splitbar(b, p, q, w, h, m, r, n=3):
    """Rail split by hand: uneven four-sided section."""
    p, q = np.asarray(p, float), np.asarray(q, float); d = q - p; L = np.linalg.norm(d); d /= L; u = np.cross(d, (0, 1., 0)) if abs(d[1]) < .8 else np.cross(d, (1., 0, 0)); u /= np.linalg.norm(u); v = np.cross(u, d); rows = []
    for i in range(n + 1): t = i / n; c = p + d * L * t + u * r.normal(0, .008) + v * r.normal(0, .008); k = r.uniform(.82, 1.08, 4); rows.append([tuple(c + u * w / 2 * k[0] + v * h / 2 * .8), tuple(c - u * w / 2 * k[1] + v * h / 2 * k[2]), tuple(c - u * w / 2 * .8 - v * h / 2 * k[3]), tuple(c + u * w / 2 * .9 - v * h / 2)])
    rn = float(r.random()); sid = b._sid()
    for i in range(n):
        for j in range(4): k = (j + 1) % 4; b.face((rows[i][j], rows[i][k], rows[i + 1][k], rows[i + 1][j]), m, ((L * i / n, j * .1), (L * i / n, j * .1 + .1), (L * (i + 1) / n, j * .1 + .1), (L * (i + 1) / n, j * .1)), rn, True)
    b.face(rows[0], m, None, rn); b.face(rows[-1][::-1], m, None, rn); del sid


PROPS = dict(tea_sacks=tea_sacks, tea_sack=tea_sack, tea_basket=tea_basket, milk_churns=milk_churns, fish_crates=fish_crates, corn_rack=corn_rack, woodpile_long=woodpile_long, stool_table_tea=stool_table_tea, umbrella_stand=umbrella_stand, beehive_logs=beehive_logs, lantern_wood=lantern_wood, fence_split=fence_split)


# ==================================================================================================== the pickup of the tea gatherers
def pickup_tea(seed=61):
    """Small old pickup, 4.3 m, faded green, plank sides on the bed, piled high with tea sacks. Looks to the LEFT (-x)."""
    b = B('pickup_tea', seed); m = M(); r = .32; xf, xr = -1.42, 1.32; L = 2.14; W = .80; z0, zb = .34, .98; COL, DARKC = '#4f8f86', '#3f746d'

    def tub(x, y, z):
        e = smooth(abs(x), 1.6, L); s = 1 if x > 0 else -1; tp = curve(x, (-L, .84), (-1.75, .92), (-1.0, .97), (-.3, .98), (L, .98)); y2 = y * curve(z, (z0, .95), (.55, .99), (.74, 1.), (zb, .955)) * (1 - (.10 if x < 0 else .02) * e); z2 = z if z < .5 else .5 + (z - .5) * (tp - .5) / (zb - .5); z2 += .03 * (1 - (y / W) ** 2) * smooth(z, .80, zb) * (x < -.2); return (x + s * e * .08 * (1 - (y / W) ** 2) * (x < 0) - s * e * .03 * smooth(z, .6, .98), y2, z2)
    fa, ha = arch(xf, .345, .37, z0); ra, hr = arch(xr, .345, .37, z0); lines = dict(f=[[(-.92, 1.1), (-.92, .52), (-.84, .42), (-.12, .42), (-.12, 1.1)], [(.04, .3), (.04, 1.1)]], t=[[(-2.02, -.62), (-1.02, -.66), (-1.02, .66), (-2.02, .62), (-2.02, -.62)]], r=[[(-.70, 1.1), (-.70, .52), (.70, .52), (.70, 1.1)]], l=[[(-.6, .50), (.6, .50)]]); rib = lambda q, a, c, f: [((f == 0) * (a > .10) * step(np.abs(c - .66), .012, .004) * .45, '#3a4a46', -.006)]
    body = P.carpaint('teapickup', COL, 1., None, lines, .9, .42, .30, seed, .34, 1.0, extra=rib); inner = P.carpaint('teapickup_in', DARKC, .6, None, None, .9, .6, .5, seed + 1, .4, 1.2)
    sh = Shell(b, (-L, L), (-W, W), (z0, zb), .13, .12, .07, tub, xs=[-2.02, -1.80, -1.42, -1.05, -.7, -.3, .05, .5, .95, 1.32, 1.7, 2.02], ny=6, zs=[z0, .44, .56, .68, .80, .91]); sh.face('f', body, [ha, hr]); sh.face('l', body); sh.face('r', body); sh.face('t', body, only=[(-3, -.25)]); sh.rounds(body); sh.face('b', body); arches(b, sh, (fa, ra), m, body, .016, .28); floor(b, -2., 2., .5, .36, m)
    x0, x1, yb, zf = .06, 2.02, .67, .60; b.quad((x0, -yb, zf), (x1, -yb, zf), (x1, yb, zf), (x0, yb, zf), inner)
    # plank sides on the bed
    wd = P.timber('sideboard', '#9c7a52', .6, 71)
    for z in (1.00, 1.16, 1.32):
        for y in (-.735, .735): rbox(b, .08, 2.03, y - .012, y + .012, z, z + .135, wd, .003)
        for x in (.08, 2.02): rbox(b, x - .012, x + .012, -.735, .735, z, z + .135, wd, .003, along='y')
    for x in (.12, .72, 1.36, 1.98):
        for y in (-.755, .755): rbox(b, x - .025, x + .025, y - .014, y + .014, .72, 1.49, m.dull, .003)
    # cab
    hx0, hx1, hz0, hz1 = -1.02, .03, .95, 1.62; xm = -.45; gw = .735

    def house(x, y, z): t = (z - hz0) / (hz1 - hz0); u = (x - xm) / (xm - hx0) if x < xm else (x - xm) / (hx1 - xm); k = 1 - (y / gw) ** 2; return (x + t * (.34 if x < xm else -.05) * abs(u) - (.05 * k * abs(u) ** 4 if x < xm else 0), y * (1 - .11 * t - .03 * t * t), z + t * t * .035 * k)
    gh = Shell(b, (hx0, hx1), (-gw, gw), (hz0, hz1), .11, .11, .08, house, xs=[hx0 + .11, -.70, -.45, -.2, hx1 - .11], ny=6, zs=[hz0, 1.10, 1.30, hz1 - .08]); top = P.carpaint('teapickup_top', '#eee7d6', 1., None, dict(f=[[(-.12, .9), (-.12, 1.55)]]), .5, .22, .26, seed + 1); w1 = rpoly([(-.80, 1.02), (-.18, 1.02), (-.18, 1.49), (-.80, 1.49)], [.03, .04, .05, .05], 3); ws = rrect(-.58, .58, 1.02, 1.49, .08, 3); glass = P.cabin('teapickup_glass', .64, 1., 1.55, seats=[(-.18, -.58, -.04, 1.26, .12), (-.18, .04, .58, 1.26, .12)], wheel=(-.62, -.32, 1.10, .20), far=((-.80, -.18),), seat='#5b4a38', ends=(-.95, 0.))
    gh.face('f', top, [w1]); gh.face('l', top, [ws]); gh.face('r', top); gh.face('t', top); gh.rounds(top); gh.face('b', top); gh.window('f', w1, glass, m.seal, .018, .013, .007); gh.window('l', ws, glass, m.seal, .015, .015, .008, (5, 3), chrome=m.chrome); b.tube([gh.pt('f', -.62, 1.02, -.01), gh.pt('f', -.62, 1.49, -.01)], .007, m.seal, 5)
    gq = rrect(-.42, .42, .60, .80, .05, 3); sh.ring('l', gq, [(.018, 0.), (.012, .012), (-.002, .010)], m.chrome); sh.pane('l', gq, -.002, m.black, .5, (5, 2)); [bar(b, sh, 'l', [(y, z) for y in (-.40, -.2, 0, .2, .40)], .018, .010, m.chrome) for z in (.64, .68, .72, .76)]
    for y in (-.58, .58): round_lamp(b, sh.mat('l', y, .705, .008), .095, m, m.lamp); round_lamp(b, sh.mat('l', y, .53), .034, m, m.amber, n=10); q = rrect(y * 1.28 - .045, y * 1.28 + .045, .60, .80, .02, 2); sh.ring('r', q, [(.010, 0), (.006, .014), (-.003, .012)], m.chrome); sh.pane('r', q, -.012, m.red)
    for end, ya in (('l', -1.84), ('r', 1.78)): sweep(b, sh.around(.43, .05, ya, end, 3), rrect(-.022, .022, -.055, .055, .018, 1), m.chrome if end == 'l' else m.dull)
    handle(b, sh, 'f', -.24, .90, m.chrome)
    for y0, y1 in ((-.06, -.48), (.46, .05)): b.tube([gh.pt('l', y0, 1., .022), gh.pt('l', (y0 + y1) / 2, 1.15, .022), gh.pt('l', y1, 1.27, .016)], .006, m.black, 4)
    with b.at(m=gh.mat('f', -.84, 1.06)): b.tube([(0, .01, 0), (-.02, -.10, .04), (-.02, -.13, .08)], .007, m.chrome, 5); P.rbox(b, -.05, -.02, -.21, -.07, .03, .20, m.chrome, .012)
    for x in (xf, xr): wheel(b, x, -.735, r, .17, m, 'cap', 7 if x < 0 else 0, rimdisc('rim_teapickup', '#d9d2c0', 0))
    # the load: sacks in two layers, one open on top, ropes over them
    w, bl, rd, gr = cloths(); lm = tealeaves()
    for i, (x, y, z, R, h, mt) in enumerate(((.40, -.38, .60, .36, .84, w), (.40, .36, .60, .36, .84, bl), (1.04, -.38, .60, .36, .86, rd), (1.05, .36, .60, .36, .84, w), (1.68, -.36, .60, .35, .82, bl), (1.68, .38, .60, .35, .84, gr))): bundle(b, x, y, z, R, h, mt, 610 + i, 14)
    for i, (x, y, R, h, mt) in enumerate(((.70, -.02, .36, .50, gr), (1.38, -.04, .37, .52, w))): bigsack(b, x, y, R, R * .94, h, mt, lm, 640 + i, .16, (0, 0), 34, 1.32, 14)
    ro = P.plain('loadrope', '#c9b489', .9, .1, grain=.5); [b.tube(spline([(x, -.76, 1.10), (x + .02, -.66, 1.50), (x + .04, -.30, 1.86), (x + .04, .30, 1.86), (x + .02, .66, 1.50), (x, .76, 1.10)], 3), .010, ro, 4) for x in (.24, 1.04, 1.86)]
    b.extras = dict(kind='vehicle', wheels=[xf, xr], front='left', half=.5); return b


PROPS['pickup_tea'] = pickup_tea
