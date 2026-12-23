"""Materials of the Black Sea kit (karadeniz): old chestnut wood, timber frames filled with small stones (göz dolma), dark rubble, rusty corrugated
tin, mossy tiles, wet rock. Everything has just been rained on: what looks up is darker, more saturated and shines, walls carry wet streaks where
the eaves do not reach. Small relief casts the shadow of the sun (cast()), because the pictures of whole houses are too coarse for real laths."""
import math
import numpy as np
import kit_street_parts as P
import surf as S
from kit_street_parts import C, Mat, mix, rand, step
from kit_uludag_rocks import TAU, granite
from noise import cells, courses, fbm

SUN = np.array((-.444, -.610, .656), np.float32)                                # to the sun, builder axes (look karadeniz)
GREY, MOSS, MOSS2 = '#99928a', '#33461f', '#65743a'
GREEN = .74                                                                     # leaves and moss: the tone curve of the game makes greens louder, so they start quieter
WOOD = .76                                                                      # chestnut is brown, not orange: how colourful the wood is


def G_(c, v=1.): return S.sat(C(c), GREEN, v)


def sc(c, k): k = np.asarray(k, np.float32); return np.asarray(c, np.float32) * (k[:, None] if k.ndim else k)      # colour times a factor (one, or one per point)


def fb(a, b, c=None, oct=4, gain=.6, seed=0):
    """Noise on two or three own coordinates."""
    return fbm(np.column_stack([a, b, np.zeros(len(a), np.float32) if c is None else c]).astype(np.float32), 1.0, oct, gain, seed)


def cast(q, d):
    """How far the sun moves the shadow of something that stands d metres in front of the face, along u and v; zero where no sun arrives."""
    t = np.column_stack([-q.NG[:, 1], q.NG[:, 0], 0 * q.NG[:, 0]]); L = np.linalg.norm(t, axis=1, keepdims=True); t = np.where(L > .1, t / np.maximum(L, 1e-6), np.array([[1, 0, 0]], np.float32)); b = np.cross(q.NG, t); n = q.NG @ SUN; k = np.where(n > .06, d / np.maximum(n, .2), 0); return -(t @ SUN) * k, -(b @ SUN) * k


def rained(q, c, rough=.8, k=1.0, run=.6, seed=0, drip=2.6):
    """Colour and roughness after the rain. run: how wet the walls get below the reach of the eaves (drip: metres below a ledge)."""
    n = q.fbm(2.1, 4, .6, seed + 61); st = q.fbm((8, 8, .35), 4, .62, seed + 62); wall = np.clip(1 - np.abs(q.NG[:, 2]) * 1.2, 0, 1); up = np.clip((q.NG[:, 2] - .12) / .5, 0, 1); far = step(q.up, drip * .35, drip * 1.7); w = np.clip(up * (.55 + .7 * n) + wall * far * run * (.40 + .95 * step(st, .40, .64)), 0, 1) * k
    g = (c * np.array((.2126, .7152, .0722), np.float32)).sum(1, keepdims=True); c = np.maximum(0, g + (c - g) * (1 + .12 * w)[:, None]) * (1 - .38 * w)[:, None]; r = np.asarray(rough, np.float32) * np.ones(q.n, np.float32); return c, r + (np.minimum(r, .43 + .30 * (1 - n)) - r) * np.clip(w * (up * 1.05 + wall * .7), 0, 1), w


def wet(m, k=1.0, run=.6, moss=0.0, seed=0, drip=2.6, name=None):
    """The same material after the rain, with moss on what looks up and near the ground."""
    f0, r0 = m.f, m.rough

    def f(q):
        o = dict(f0(q)); c = np.asarray(o['c'], np.float32); h = o.get('h', 0.)
        if moss: ms, mc = mossy(q, moss, seed); c = mix(c, mc, ms); h = h + .010 * ms
        c, r, w = rained(q, c, o.get('rough', r0), k, run, seed, drip); o.update(c=c, rough=r, h=h); return o
    o = Mat(name or m.name + '_wet', f, avg=np.asarray(m.avg) * .8, rough=m.rough, metal=m.metal, spec=max(m.spec, .35), coat=m.coat, soft=m.soft, cut=m.cut, bump=m.bump); return o


def mossy(q, amount=.5, seed=0, low=0.0, extra=0.0):
    """Moss mask and colour: on what looks up, in corners, near the ground, in cushions."""
    n = q.fbm(1.5, 6, .64, seed + 41); f = q.fbm(26, 3, .6, seed + 42); up = np.clip(q.NG[:, 2], -.2, 1); t = n + .20 * up + .16 * step(q.ao, .1, .7) + .16 * step(q.z, 1.0 + low, -.2 + low) * step(q.z, -4.5, -1.) + extra; m = step(t, 1.02 - .42 * amount, 1.10 - .42 * amount); c = mix(G_(MOSS), G_(MOSS2), step(q.fbm(6, 4, .6, seed + 43), .32, .72)); return m, sc(c, .45 + .95 * f)


# ==================================================================================================== wood
def chest(name, color='#66452e', age=.45, seed=0, k=1.0, run=.7, paint=None, wear=.35, knots=1.0, moss=0.0, dark=0.0, spec=.35):
    """Hewn or sawn chestnut for beam() and rbox(): uv in metres, u along the piece. Dark brown with a coarse grain, long cracks, silver-grey where rain and sun have been at it for a hundred years."""
    base = S.sat(C(color), WOOD, .92); pc = None if paint is None else C(paint)

    def f(q):
        s = seed * 13 + 3; u, v = q.uv[:, 0].astype(np.float32), q.uv[:, 1].astype(np.float32); o = q.rnd * 61; w = fb(u * 1.1, v * 3, o, 3, .5, s) - .5; f1, _, r, _ = cells(np.column_stack([u + o * 3.1, v * 4.5]).astype(np.float32), .62, .9, s + 5); kk = step(f1, .055, .02) * (r > .55) * knots; w = w + step(f1, .24, 0.) * (r > .55) * .35 * knots
        g = fb(u * .8, v * 24 + w * 7, o, 4, .62, s + 1); fi = fb(u * 7, v * 240, o, 2, .5, s + 2); r2 = rand((q.rnd * 9999).astype(int), seed=s); cr = step(np.abs(fb(u * .6, v * 9 + w * 3, o + 5, 3, .55, s + 6) - .5), .020, .006) * step(fb(u * .7, v * 2, o + 9, 2, .5, s + 7), .46, .60); c = sc(mix(base * .48, base * 1.30, step(g, .22, .78)), (.76 + .48 * r2) * (.84 + .32 * fi)); c = mix(c, base * .22, kk * .8)
        big = q.fbm(1.1, 4, .6, s + 4); grey = np.clip(step(big + (r2 - .5) * .4 + .12 * q.edge, .34, .80) * age * 1.25 + .35 * q.edge * age, 0, .9) * step(q.up, .15, 1.6); c = mix(c, sc(np.broadcast_to(C(GREY), (q.n, 3)), (.42 + .78 * g) * (.8 + .4 * r2)), grey); h = g * .0026 + fi * .0008 - .006 * cr; ro = np.full(q.n, .72, np.float32); c = sc(c, 1 - .72 * cr)
        if pc is not None: t = .5 * q.fbm(17, 4, .62, s + 8) + .35 * q.fbm(3.2, 4, .6, s + 9) + .15 * g + q.edge * (.08 + .22 * wear); t0 = .88 - .34 * wear; ch = step(t, t0, t0 + .03); c = mix(sc(np.broadcast_to(pc, (q.n, 3)), (.86 + .2 * big) * (.94 + .12 * r2) * (.92 + .16 * fi)), c, ch); h = h - .0012 * ch; ro = .50 + .3 * ch
        c = sc(c, 1 - .60 * step(q.ao, .10, .90)); c = mix(c, c * 1.45 + .006, q.edge * .5)
        if moss: ms, mc = mossy(q, moss, s); c = mix(c, mc, ms); h = h + .008 * ms
        c, ro, _ = rained(q, c, ro, k, run, s); return dict(c=sc(c, 1 - dark), h=h, paint=0., rough=ro)
    return Mat(name, f, avg=(base if pc is None else pc) * .8, rough=.72, spec=spec)


def planks(name, color='#5f402a', w=.20, along='v', age=.5, seed=0, gap=.008, lap=0.0, length=2.4, k=1.0, run=.75, moss=0.0, paint=None, wear=.4, strips=0.0, nails=True):
    """Boarded wall by its own coordinates. along 'v': upright boards, 'u': lying ones (lap: they overlap like scales, strips: cover strips of that width over the joints)."""
    base = S.sat(C(color), WOOD, .92); pc = None if paint is None else C(paint)

    def f(q):
        s = seed * 17 + 9; a, b = (q.v, q.u) if along == 'v' else (q.u, q.v); a, b = a.astype(np.float32), b.astype(np.float32); side = np.where(np.abs(q.NG[:, 0]) > .7, 37, 0); x = b / w; i = np.floor(x); fx = x - i; e0, e1 = (rand(i, side, seed=s) - .5) * .30, (rand(i + 1, side, seed=s) - .5) * .30
        if lap: e0 = e0 * .3; e1 = e1 * .3
        lo, hi = fx < e0, fx > 1 + e1; i = np.where(lo, i - 1, np.where(hi, i + 1, i)); e0, e1 = (rand(i, side, seed=s) - .5) * (.30 if not lap else .09), (rand(i + 1, side, seed=s) - .5) * (.30 if not lap else .09); fx = x - i - e0; W = 1 + e1 - e0; y = a / length + rand(i, side, seed=s + 1) * 7; j = np.floor(y); fy = y - j; r = rand(i, j, side, seed=s + 2); r2 = rand(i, j, side, seed=s + 3); d = np.minimum(np.minimum(fx, W - fx) * w, np.minimum(fy, 1 - fy) * length); m = step(d, gap * .35, gap); o = r * 61 + side
        wv = fb(a * 1.0, (fx * w) * 3, o, 3, .5, s + 4) - .5; f1, _, rk, _ = cells(np.column_stack([a + o * 3.1, fx * w * 4.5 + i * 3]).astype(np.float32), .55, .9, s + 5); kn = step(f1, .05, .02) * (rk > .62); wv = wv + step(f1, .22, 0.) * (rk > .62) * .35; g = fb(a * .8, fx * w * 24 + wv * 7, o, 4, .62, s + 6); fi = fb(a * 7, fx * w * 220, o, 2, .5, s + 7)
        c = sc(mix(base * .48, base * 1.28, step(g, .22, .78)), (.66 + .68 * r) * (.84 + .32 * fi)); c = mix(c, base * .22, kn * .8); big = q.fbm(.7, 4, .6, s + 8); st = q.fbm((5, 5, .22), 4, .62, s + 9); ex = step(q.up, .3, 2.6); grey = np.clip(step(big * .5 + st * .5 + (r2 - .5) * .35, .36, .70) * age * 1.2, 0, .92) * (.30 + .70 * ex); c = mix(c, sc(np.broadcast_to(C(GREY), (q.n, 3)), (.36 + .76 * g) * (.74 + .5 * r)), grey); h = .0022 * g + .006 * r2; ro = np.full(q.n, .74, np.float32)
        if pc is not None: t = .45 * q.fbm(17, 4, .62, s + 10) + .35 * q.fbm(2.6, 4, .6, s + 11) + .20 * g + .10 * (1 - m); t0 = .86 - .36 * wear; ch = step(t, t0, t0 + .03); c = mix(sc(np.broadcast_to(pc, (q.n, 3)), (.84 + .22 * big) * (.90 + .2 * r) * (.92 + .16 * fi)), c, ch); ro = .52 + .28 * ch
        cr = step(np.abs(fb(a * .5, fx * w * 8 + wv * 3, o + 5, 3, .55, s + 12) - .5), .018, .005) * step(r2, .35, .5); c = sc(c, 1 - .65 * cr); h = h - .005 * cr
        if lap: h = h + (1 - fx / W) * lap; _, sv = cast(q, lap); c = sc(c, 1 - .55 * step((W - fx) * w, np.maximum(-sv, .012), np.maximum(-sv, .012) * .55))
        elif strips:
            fs = np.minimum(fx, W - fx) * w; on = step(fs, strips / 2 + .003, strips / 2 - .002); su, sv = cast(q, .022); f2 = np.minimum(np.abs(fx * w - su), np.abs((W - fx) * w + su)); sh = step(f2, strips / 2 + .004, strips / 2 - .004) * (1 - on); c = sc(c, 1 - .52 * sh); c = mix(c, sc(c, .92 + .5 * rand(i, side, seed=s + 13)), on); h = h + .022 * on; m = np.maximum(m, on)
        if nails: nx = np.abs(np.abs(fx / W - .5) - .30) * w; ny = np.minimum(fy, 1 - fy) * length; nz = np.abs((a + .13) % .92 - .46); nl = step(np.hypot(nx, np.minimum(np.abs(ny - .06), nz)), .010, .005); c = mix(c, C('#2c2019'), nl * .85); ru = step(nx, .014, .004) * step((a + .13) % .92, .20, .46) * ((a + .13) % .92 < .46); c = sc(c, 1 - .28 * ru * (along == 'v'))
        c = sc(c, (.16 + .84 * m) * (1 - .55 * step(q.ao, .10, .90))); h = h - .010 * (1 - m); lo = step(q.z + (big - .5) * 1.2, .9, -.1) * step(q.z, -4., -.5); c = mix(c, sc(c, .62) + C('#2e3a1a') * .10, lo * .8)
        if moss: ms, mc = mossy(q, moss, s, extra=.05 * (1 - m)); c = mix(c, mc, ms); h = h + .006 * ms
        c, ro, _ = rained(q, c, ro, k, run, s); return dict(c=c, h=h, paint=0., rough=ro)
    return Mat(name, f, avg=(base if pc is None else pc) * .7, rough=.74, spec=.35)


def fret(name, color='#7a5434', cell=.42, seed=0, kind='rose', back='#1d1511', edge=.035):
    """Carved board: rosettes, wheels and pierced holes in squares (uv in metres, u along the board, v from 0 to `cell`)."""
    A, D = S.sat(C(color), WOOD, .95), C(back)

    def f(q):
        u, v = q.uv[:, 0] / cell, q.uv[:, 1] / cell; i = np.floor(u); x, y = (u - i) * 2 - 1, v * 2 - 1; r = np.hypot(x, y); a = np.arctan2(y, x); s = seed + 5; kd = (i.astype(int) + seed) % 3 if kind == 'mix' else np.full(q.n, {'rose': 0, 'wheel': 1, 'sun': 2}[kind]); g = fb(q.uv[:, 0] * 1.1, q.uv[:, 1] * 24, q.rnd * 31, 4, .6, s); fi = fb(q.uv[:, 0] * 7, q.uv[:, 1] * 220, q.rnd * 31, 2, .5, s + 1)
        petal = np.abs(np.sin(a * 3)) ** .7 * .74; rose = step(np.abs(r - petal * .5) - petal * .42, .02, -.05) * (r > .06); wheel = step(np.abs(((a / TAU * 8 + r * .55) % 1) - .5), .30, .22) * (r < .76) * (r > .12); sun = step(np.abs(((a / TAU * 14) % 1) - .5), .30, .20) * (r < .74) * (r > .26); hole = np.where(kd == 0, 1 - rose, np.where(kd == 1, wheel, sun)) * step(r, .80, .76); ring = step(np.abs(r - .86), .06, .03); corner = step(np.hypot(np.abs(x) - .84, np.abs(y) - .84), .11, .07); hole = np.maximum(hole * (.65 if kind == 'rose' else 1), corner)
        c = sc(mix(A * .5, A * 1.3, step(g, .22, .78)), .82 + .36 * fi); c = mix(c, sc(np.broadcast_to(C(GREY), (q.n, 3)), .4 + .8 * g), step(q.fbm(1.4, 4, .6, s + 2), .4, .8) * .45); c = mix(c, c * 1.35, ring * .6); c = mix(c, np.broadcast_to(D, (q.n, 3)), hole * .92); c = sc(c, 1 - .5 * step(q.ao, .1, .9)); c, ro, _ = rained(q, c, .72, 1., .6, s); return dict(c=c, h=.012 * ring - .018 * hole + .002 * g, paint=0., rough=ro)
    return Mat(name, f, avg=A * .6, rough=.72, spec=.3)


# ==================================================================================================== walls
RIVER = ('#a4a29a', '#878a89', '#b6ac9a', '#6e7274', '#c2b9a7', '#8f806c', '#a6947b', '#62676a')


def dolma(name, cell=.250, lath=.040, seed=0, wood='#4c3524', stones=RIVER, lime='#b8ae9b', tri=False, proud=.030, age=.45, plaster=.05):
    """Göz dolma: the fields of a timber frame are divided by thin laths into small squares (tri: into triangles, muska dolma), every one filled with one to four river stones in lime mortar."""
    pal = np.array([C(x) for x in stones]); Wd, Lm = S.sat(C(wood), WOOD), C(lime)

    def lines(u, v, s):
        """Distance to the middle of the nearest lath, cell, position in the cell, whether the nearest lath is upright (1), lying (0) or a diagonal (2)."""
        u = u + (fb(u * 1.3, v * 2.2, None, 2, .5, s) - .5) * .022; v = v + (fb(u * 2.2, v * 1.3, None, 2, .5, s + 1) - .5) * .020; i, j = np.floor(u / cell), np.floor(v / cell); x, y = u - (i + .5) * cell, v - (j + .5) * cell; dx, dy = cell / 2 - np.abs(x), cell / 2 - np.abs(y); d = np.minimum(dx, dy); up = (dx < dy).astype(np.float32)
        if tri: sg = np.where((i + j) % 2 > 0, 1., -1.); dd = np.abs(x - sg * y) / 1.4142; up = np.where(dd < d, 2., up); d = np.minimum(d, dd)
        return d, i, j, x, y, up

    def f(q):
        s = seed * 19 + 11; u, v = q.u.astype(np.float32), q.v.astype(np.float32); d, i, j, x, y, up = lines(u, v, s); L = step(d, lath / 2 + .003, lath / 2 - .002); sh = np.zeros(q.n, np.float32)
        for k in (.45, 1.0): su, sv = cast(q, proud * k); sh = np.maximum(sh, step(lines(u - su, v - sv, s)[0], lath / 2 + .004, lath / 2 - .003) * (np.abs(su) + np.abs(sv) > 0))
        sh = sh * (1 - L); r = rand(i, j, seed=s + 2); r1 = rand(i, j, seed=s + 3); wob = np.stack([q.fbm(11, 2, .5, s + 4), q.fbm(11, 2, .5, s + 5)], 1) - .5; X, Y = x + wob[:, 0] * .030, y + wob[:, 1] * .030; c4 = cell
        if tri:                                                                  # one larger and one small stone in every triangle
            sg = np.where((i + j) % 2 > 0, 1., -1.); o = np.where(X - sg * Y > 0, 1., -1.); cx, cy = o * c4 * .20, -sg * o * c4 * .20; sets = [(cx, cy, .165 * c4, .165 * c4), (cx + o * .135 * c4, cy + sg * o * .17 * c4, .075 * c4, .085 * c4), (cx - o * .19 * c4, cy - sg * o * .12 * c4, .085 * c4, .070 * c4)]; key = (o > 0) * 1
        else:
            key = 0 * i; A = r < .34; B_ = (r >= .34) & (r < .64); D_ = r >= .84; t = r1 > .5; zero = np.zeros(q.n); big = c4 * .385
            sets = [(np.where(A, (r1 - .5) * .02, np.where(B_, np.where(t, -.21 * c4, 0), -.20 * c4)), np.where(A, 0, np.where(B_, np.where(t, 0, -.21 * c4), -.19 * c4)), np.where(A, big, np.where(B_, np.where(t, .175 * c4, .37 * c4), .185 * c4)), np.where(A, big * .94, np.where(B_, np.where(t, .37 * c4, .175 * c4), .19 * c4))),
                    (np.where(A, 9., np.where(B_, np.where(t, .20 * c4, .02), .21 * c4)), np.where(A, 9., np.where(B_, np.where(t, .01, .20 * c4), -.20 * c4)), np.where(B_, np.where(t, .185 * c4, .36 * c4), .175 * c4), np.where(B_, np.where(t, .35 * c4, .18 * c4), .17 * c4)),
                    (np.where(A | B_, 9., np.where(D_, -.20 * c4, .02)), np.where(A | B_, 9., .20 * c4), np.where(D_, .18 * c4, .34 * c4), np.full(q.n, .175 * c4)), (np.where(D_, .20 * c4, 9.), np.where(D_, .19 * c4, 9.), np.full(q.n, .175 * c4), np.full(q.n, .185 * c4))]
        best = np.full(q.n, 9., np.float32); idn = np.zeros(q.n, np.int64)
        for n, (cx, cy, rx, ry) in enumerate(sets): fr = (np.abs((X - cx) / rx) ** 2.5 + np.abs((Y - cy) / ry) ** 2.5) ** .4; k = fr < best; best = np.where(k, fr, best); idn = np.where(k, n, idn)
        rs = rand(i * 5 + idn, j * 3 + key, seed=s + 6); rt = rand(i * 5 + idn, j * 3 + key, seed=s + 7); st = step(best, 1.03, .90); dome = np.sqrt(np.clip(1 - np.minimum(best, 1) ** 2, 0, 1)); n1 = q.fbm(16, 4, .62, s + 8); fi = q.fbm(60, 2, .5, s + 9); big_ = q.fbm(.6, 4, .6, s + 10); c = pal[(rs * len(pal) * .999).astype(int)]; c = sc(c, (.66 + .30 * rt) * (.70 + .60 * n1)); mo = sc(np.broadcast_to(Lm, (q.n, 3)), (.52 + .50 * n1) * (.85 + .3 * fi) * (.75 + .5 * big_)); c = mix(mo, c, st); c = sc(c, .60 + .40 * step(d - lath / 2, 0, .022))
        pl = (rand(i // 3, j // 4, seed=s + 11) < plaster) & (d > lath / 2); c = np.where(pl[:, None], sc(np.broadcast_to(C('#cbbfa8'), (q.n, 3)), .62 + .5 * n1), c); a, b = np.where(up == 1, v, u), np.where(up == 1, u, v); a, b = np.where(up == 2, u + v, a), np.where(up == 2, u - v, b); g = fb(a * 1.2, b * 30, up * 7 + rand(i, j, seed=s) * 0, 4, .6, s + 12); wc = mix(sc(mix(Wd * .5, Wd * 1.3, step(g, .22, .78)), .75 + .5 * rand(np.where(up == 1, i, j), seed=s + 13)), sc(np.broadcast_to(C(GREY), (q.n, 3)), .40 + .75 * g), step(big_ + .1 * n1, .42, .78) * age * 1.1 * step(q.up, .3, 2.4)); c = sc(mix(c, wc, L), (1 - .52 * sh)); h = L * proud + (1 - L) * (st * dome * .024 + .004 * n1); c = sc(c, 1 - .55 * step(q.ao, .1, .9)); c, _ = S.weather(q, c, .30, .1, s, '#6d5f4c', '#8a7d6c', '#75695a'); c, ro, _ = rained(q, c, .84 - .1 * st, 1., .55, s); return dict(c=c, h=h, paint=0., rough=ro)
    return Mat(name, f, avg=pal.mean(0) * .55 + Wd * .25, rough=.84, spec=.33)


BASALT = ('#565a58', '#6a6c66', '#7b766a', '#484d4d', '#878174', '#5f5a50')


def rubble(name, size=.36, palette=BASALT, mortar='#5d5547', joint=.020, flat=1.55, moss=.45, seed=0, run=.8, tone=1.0):
    """Wall of dark field stones: big and small ones, each with its own tilt, joints in shadow, moss, water marks."""
    pal = np.array([C(x) for x in palette])

    def f(q):
        s = seed * 23 + 7; pu, pv = q.u.astype(np.float32), q.v.astype(np.float32); top = np.abs(q.NG[:, 2]) > .8; fl = np.where(top, 1.15, flat); wob = np.column_stack([q.fbm(3.1, 3, .6, s + 1) - .5, q.fbm(3.1, 3, .6, s + 2) - .5]) * .13; p = (np.column_stack([pu / fl, pv]) + wob).astype(np.float32); _, e1, r1, c1 = cells(p, size, .78, s); _, e2, r2, c2 = cells(p + 7.7, size * .48, .8, s + 3); sm = r1 > .64; e = np.where(sm, np.minimum(e1, e2), e1); r = np.where(sm, (r1 * 7.3 + r2) % 1, r1); ctr = np.where(sm[:, None], c2[:, :2] - 7.7, c1[:, :2]); L = np.where(sm, size * .48, size); ra, rb, rc = (rand((r * 65535).astype(int), seed=s + k) for k in (4, 5, 6))
        n = q.fbm(8, 5, .64, s + 7); fi = q.fbm(44, 3, .6, s + 8); big = q.fbm(.5, 4, .6, s + 9); m = step(e, joint * .30, joint * 1.05); round_ = np.sqrt(np.clip(e / (L * .20), 0, 1)); tilt = (p[:, 0] - ctr[:, 0]) * (ra - .5) * .34 + (p[:, 1] - ctr[:, 1]) * (rb - .5) * .34; c = pal[(rc * len(pal) * .999).astype(int)] * tone; c = sc(c, (.58 + .84 * n) * (.84 + .32 * fi) * (.80 + .4 * ra)); li = step(q.fbm(6, 6, .68, s + 10), .67, .75); c = mix(c, C('#a9ab98'), li * .40); hi = step(p[:, 1] - ctr[:, 1], L * .10, L * .45) * (1 - top); c = sc(c, 1 + .16 * hi)
        jc = sc(np.broadcast_to(C(mortar), (q.n, 3)), (.40 + .5 * n)); c = mix(jc, c, m); su, sv = cast(q, .022); c = sc(c, 1 - .45 * (1 - m)); h = (.034 * round_ + .010 * n + tilt) * (.25 + .75 * m) + .003 * fi; c = sc(c, .84 + .34 * step(big, .25, .75)); c, dd = S.weather(q, c, .4, .3, s, '#5f5546', '#7d7466', '#6d6556'); ms, mc = mossy(q, moss, s, extra=.10 * (1 - m)); c = mix(c, mc, ms); h = h + .010 * ms * (.4 + fi); c = mix(c, c * 1.4, q.edge * .4 * (1 - ms)); c, ro, _ = rained(q, c, .86, 1., run, s); return dict(c=c, h=h, paint=0., rough=ro)
    return Mat(name, f, avg=pal.mean(0) * .75 * tone, rough=.86, spec=.36)


def dressed(name, w=.52, h_=.27, palette=('#6d7069', '#7c7b70', '#8a8475', '#5d615d', '#77705f'), mortar='#8b8372', joint=.014, moss=.3, seed=0, chip=1.0, run=.7, big_=1.0):
    """Cut stones in rows, chiselled faces, pale joints."""
    pal = np.array([C(x) for x in palette])

    def f(q):
        s = seed * 29 + 13; wob = (q.fbm(2.2, 3, .6, s) - .5) * .035; d, r, (fx, fy), row = courses(q.u + wob, q.v + wob * .5, w, h_, joint, .55, None, s); n = q.fbm(8, 5, .64, s + 1); fi = q.fbm(46, 3, .6, s + 2); big = q.fbm(.5, 4, .6, s + 3); m = step(d, -.003, .005 + .006 * n); ra, rb = rand((r * 9999).astype(int), seed=s + 4), rand((r * 9999).astype(int), seed=s + 5); c = pal[(r * len(pal) * .999).astype(int)]; c = sc(c, (.74 + .5 * ra) * (.66 + .68 * n) * (.86 + .28 * fi)); li = step(q.fbm(6, 6, .68, s + 6), .68, .76); c = mix(c, C('#b3b39f'), li * .35); c = mix(sc(np.broadcast_to(C(mortar), (q.n, 3)), .42 + .5 * n), c, m); h = m * (.012 + .012 * ra) + step(d, 0, .05) * .010 + n * .009 * chip + fi * .003 + ((fx - .5) * (ra - .5) + (fy - .5) * (rb - .5)) * .022 * m; c = sc(c, .84 + .34 * step(big, .25, .75)); c, dd = S.weather(q, c, .45, .3, s, '#5f5546', '#7d7466', '#6d6556'); c = mix(c, c * 1.35, q.edge * .5)
        ms, mc = mossy(q, moss, s, extra=.07 * (1 - m)); c = mix(c, mc, ms); h = h + .008 * ms; c, ro, _ = rained(q, c, .86, 1., run, s); return dict(c=c, h=h, paint=0., rough=ro)
    return Mat(name, f, avg=pal.mean(0) * .8, rough=.86, spec=.35)


def rock(name='kd_rock', moss=.62, seed=0, c=('#4c504e', '#666961', '#7d786b'), run=1.0, soil=.2, crack=1.0, black=0.0):
    """Dark wet rock with moss cushions, water running over it."""
    o = wet(granite(name + '_', 0., seed, c, soil, crack=crack), 1., run, moss, seed, 1.2, name)
    if black: g = o.f; o.f = lambda q: (lambda r: {**r, 'c': sc(r['c'], 1 - black * step(q.fbm((4, 4, .5), 4, .6, seed + 5), .35, .6))})(g(q))
    return o


# ==================================================================================================== roofs
def tin(name, color='#8b918c', rust=.5, seed=0, wave=.076, sheet=(.82, 1.70), moss=.15, paint=None, share=.0, real=False, ox=0., depth=.012, k=1.0):
    """Corrugated sheets (uv in metres: u along the eave, v up the slope). They overlap; every sheet has aged in its own way, rust starts at the lower edges, at the laps and below every nail. paint + share: some sheets carry a faded colour.
    real: the waves are modelled, only the picture of the metal is made here."""
    A = C(color); pc = None if paint is None else [C(x) for x in ([paint] if isinstance(paint, str) else paint)]; W, H = sheet

    def f(q):
        s = seed * 31 + 17; u, v = (q.uv[:, 0] + ox).astype(np.float32), q.uv[:, 1].astype(np.float32); i = np.floor(u / W); of = rand(i, seed=s) * .24; y = v / H + of; j = np.floor(y); fx, fy = (u / W - i) * W, (y - j) * H; r, r1, r2 = (rand(i, j, seed=s + k_) for k_ in (1, 2, 3)); n = q.fbm(5, 5, .64, s + 4); fi = q.fbm(55, 2, .5, s + 5); big = q.fbm(.7, 4, .6, s + 6); st = fb(u * 11, v * .55, r * 9, 4, .62, s + 7)
        c = sc(np.broadcast_to(A, (q.n, 3)), (.72 + .46 * r) * (.80 + .28 * n + .14 * fi)); sp, _, rs, _ = cells(np.column_stack([u, v]).astype(np.float32), .035, .9, s + 8); c = sc(c, .90 + .2 * rs); ro = np.full(q.n, .46, np.float32)
        if pc is not None: on = (r2 < share); P3 = np.stack(pc)[(r1 * len(pc) * .999).astype(int)]; fade = step(.6 * q.fbm(2.4, 5, .64, s + 9) + .4 * st, .40, .62); c = np.where(on[:, None], mix(sc(mix(P3, c, .28), .56 + .6 * n), c, fade * .75), c)
        nx = np.abs((u + wave * 1.5) % (wave * 3) - wave * 1.5); ny = np.minimum(np.abs(fy - .07), np.minimum(np.abs(fy - H * .5), np.abs(fy - H + .06))); nail = step(np.hypot(nx, ny), .013, .008); below = np.where(fy < .07, .07 - fy, np.where(fy < H * .5, H * .5 - fy, H - .06 - fy)); run = step(nx, .030, .006) * step(below, .42, .02) * (rand(np.floor((u + wave * 1.5) / (wave * 3)), j, seed=s + 10) > .35)
        t = n * .42 + st * .38 + big * .20 + .20 * step(fy, .30, .0) + .13 * step(np.minimum(fx, W - fx), .10, .0) + (r - .5) * .30 + run * .22 + q.ao * .10; t0 = .92 - .50 * rust; k1 = step(t, t0, t0 + .10); k2 = step(t, t0 + .12, t0 + .30); rc = mix(mix(C('#8c6242'), C('#643f28'), step(fi * .4 + n * .6, .3, .7)), C('#36241b'), step(q.fbm(9, 4, .6, s + 11), .52, .78) * .7); c = mix(c, c * C('#c79a72'), step(t, t0 - .16, t0) * .7); c = mix(c, sc(rc, .75 + .5 * fi), k1 * .62 + .38 * k2); c = mix(c, C('#2f2620'), nail * .8); ro = ro + .36 * k1; ph = (u / wave) * TAU
        h = (0. if real else depth * .5 * np.cos(ph)) + .004 * step(fy, .03, .0) * -1 + .003 * (r - .5) - .001 * k1 * fi + .004 * nail; lap = np.maximum(step(fy, .0, -.012), step(H - fy, .030, .004)); c = sc(c, 1 - .50 * lap); xl = step(np.minimum(fx, W - fx), .012, .003); c = sc(c, 1 - .42 * xl)
        if not real: sh = np.cos(ph); c = sc(c, .90 + .10 * sh)
        else: c = sc(c, .84 + .16 * np.cos(ph))
        ms, mc = mossy(q, moss, s, extra=.05 * step(fy, .2, 0) - .20 * np.clip(q.NG[:, 2], 0, 1)); c = mix(c, mc, ms); h = h + .008 * ms; ro = np.maximum(ro, .8 * ms); c = sc(c, 1 - .5 * step(q.ao, .1, .9)); c, ro, _ = rained(q, c, ro, k * .70, .7, s); return dict(c=c, h=h, paint=0., rough=np.maximum(ro, .44 + .25 * k1))
    return Mat(name, f, avg=A * .55 + C('#6a4a34') * .25, rough=.46, spec=.32)


def clay(name, color='#85503c', w=.205, h_=.30, seed=0, moss=.55, vary=.5, dark=.0):
    """Old half-round tiles: channel and cover rows running down the slope, no two alike, brown and black with soot and age, lichen spots, moss that creeps up from the eaves and lies in the channels. Own coordinates (u along the eave)."""
    A = S.sat(C(color), .80, .92)

    def f(q):
        s = seed * 37 + 19; u, v = q.u.astype(np.float32), q.v.astype(np.float32); x = u / w; col = np.floor(x); wob = (rand(col, seed=s) - .5) * .4; y = v / h_ + wob; row = np.floor(y); jit = (rand(col, row, seed=s + 1) - .5) * .18; y = y + jit; row = np.floor(y); fy = y - row; sk = (rand(col, row, seed=s + 2) - .5) * .10 * (fy - .5); fx = x - col + sk; r, r1, r2 = (rand(col, row, seed=s + k) for k in (3, 4, 5)); cov = np.clip(1 - ((fx - .5) / .335) ** 2, 0, 1) ** .5; low = 1 - fy
        n = q.fbm(6, 5, .62, s + 6); fi = q.fbm(42, 2, .5, s + 7); big = q.fbm(.55, 5, .62, s + 8); down = fb(u * 2.2, v * .42, None, 5, .62, s + 12); hue = mix(A * .66, A * 1.20, r); hue = np.where((r1 > .90)[:, None], C('#a08064'), hue); hue = np.where((r1 < .20)[:, None], C('#4a3a30'), hue); hue = np.where(((r1 > .45) & (r1 < .58))[:, None], C('#7d5f48'), hue); c = sc(mix(np.broadcast_to(A, (q.n, 3)), hue, vary * 1.7), (.62 + .66 * n) * (.80 + .40 * r2)); c = sc(c, .42 + .58 * step(cov, .0, .42)); c = sc(c, 1 - .55 * step(fy, .90, 1.)); c = mix(c, c * 1.28 + .004, step(fy, .10, .02) * cov * .6)
        so = np.clip(step(big * .45 + down * .55 + .10 * (r1 - .5), .44, .70) * .58 + .22 * step(n, .5, .8), 0, .7); c = mix(c, sc(np.broadcast_to(C('#4a4036'), (q.n, 3)), .5 + 1.0 * n), so); f1, _, rl, _ = cells(np.column_stack([u, v]).astype(np.float32), .16, .95, s + 9); li = step(f1 / (.012 + .034 * rl) + (n - .5) * 1.4, 1., .72) * (rl > .60) * step(q.fbm(1.1, 4, .6, s + 13), .45, .6); c = mix(c, sc(np.broadcast_to(C('#8f8c78'), (q.n, 3)), .7 + .5 * fi), li * .22)
        t = .55 * q.fbm(1.3, 6, .64, s + 10) + .45 * down + .17 * step(cov, .5, .0) + .08 * step(fy, .30, .0) + .06 * (r2 - .5); ms = step(t, .98 - .52 * moss, 1.06 - .52 * moss); mc = sc(mix(G_(MOSS), G_(MOSS2), step(q.fbm(6, 4, .6, s + 11), .32, .72)), .45 + .9 * fi); c = mix(c, mc, ms); h = cov * .050 + low * .022 * (cov > 0) + low * .012 + .012 * ms * (.4 + fi) + .002 * n + (r2 - .5) * .008; c = sc(c, 1 - .45 * step(q.ao, .1, .9)); c, ro, _ = rained(q, c, .84, .95, .5, s); return dict(c=sc(c, 1 - dark), h=h, paint=0., rough=np.maximum(ro, .64 + .06 * (ms > .5) + .10 * (r2 > .3)))
    return Mat(name, f, avg=A * .50 + C(MOSS) * .2, rough=.84, spec=.07)


def hartama(name, color='#85796a', w=.155, h_=.34, seed=0, moss=.5):
    """Split wooden shingles, silver-grey and swollen with rain (uv in metres, v up the slope)."""
    A = C(color)

    def f(q):
        s = seed * 41 + 23; u, v = q.uv[:, 0], q.uv[:, 1]; j = np.floor(v / h_); x = u / w + rand(j, 0 * j, seed=s) * 7; i = np.floor(x); b0, b1 = (rand(i, j, seed=s + 1) - .5) * .4, (rand(i + 1, j, seed=s + 1) - .5) * .4; lo_, hi_ = x - i < b0, x - i > 1 + b1; i = np.where(lo_, i - 1, np.where(hi_, i + 1, i)); b0, b1 = (rand(i, j, seed=s + 1) - .5) * .4, (rand(i + 1, j, seed=s + 1) - .5) * .4; fx = x - i - b0; W = 1 + b1 - b0; fy = v / h_ - j; r, r1, r2 = (rand(i, j, seed=s + k) for k in (2, 3, 4)); lo = .16 * r1; gap = np.maximum(step(np.minimum(fx, W - fx) * w, .007, .002), step(fy, lo + .03, lo)); g = fb(u * 70, v * 4, r * 9, 3, .6, s + 5); n = q.fbm(5, 4, .6, s + 6); c = sc(np.broadcast_to(A, (q.n, 3)), (.45 + .85 * r) * (.62 + .72 * g)); c = mix(c, sc(np.broadcast_to(C('#5d4a3a'), (q.n, 3)), .6 + .8 * g), (r2 > .78) * .62); c = mix(c, C('#2c2720') * 1., step(n, .52, .78) * .45)
        ms = step(q.fbm(1.2, 6, .64, s + 7) + .12 * (1 - fy) + .14 * gap, 1.02 - .52 * moss, 1.12 - .52 * moss); mc = sc(mix(G_(MOSS), G_(MOSS2), step(q.fbm(6, 4, .6, s + 8), .32, .72)), .45 + .9 * q.fbm(42, 2, .5, s + 9)); c = mix(c, mc, ms * .95); c = sc(c, (1 - .78 * gap) * (.58 + .42 * step(1 - fy, .0, .55)) * (1 - .45 * step(q.ao, .1, .9))); c, ro, w_ = rained(q, c, .84, 1., .5, s); c = mix(c, sc(np.broadcast_to(C('#8b9498'), (q.n, 3)), .75 + .5 * g), .17 * step(w_ + .25 * (r1 - .5), .55, .95) * (1 - ms) * (1 - gap)); return dict(c=c, h=.026 * (1 - fy) + .010 * r - .018 * gap + .008 * ms, paint=0., rough=np.maximum(ro, .63))
    return Mat(name, f, avg=A * .6, rough=.84, spec=.13)


# ==================================================================================================== things
def tealeaves(name='tea_heap', a='#4c742a', b_='#8aa648', seed=0, size=.085):
    """Heap of fresh tea: thousands of narrow bright leaves (own coordinates, drawn in three layers)."""
    A, B2 = S.sat(C(a), .92), S.sat(C(b_), .92)

    def f(q):
        c = np.broadcast_to(C('#22330f'), (q.n, 3)).copy(); h = np.zeros(q.n, np.float32); p = q.plane() if hasattr(q, 'plane') else q.P[:, :2]
        for k in range(4): f1, e, r, ctr = cells(p + k * 3.3, size, .95, seed + k); a_ = rand((r * 65535).astype(int), seed=seed + 9) * TAU; dx, dy = p[:, 0] + k * 3.3 - ctr[:, 0], p[:, 1] + k * 3.3 - ctr[:, 1]; l, w = dx * np.cos(a_) + dy * np.sin(a_), -dx * np.sin(a_) + dy * np.cos(a_); t = np.clip(l / (size * .62), -1, 1); wid = size * .22 * np.sqrt(np.clip(1 - t * t, 0, 1)); on = step(np.abs(w), wid + .001, wid - .002) * (np.abs(l) < size * .62); cc = sc(mix(A * .7, B2 * 1.1, r), .75 + .4 * (w > 0)); cc = mix(cc, B2 * 1.5, step(np.abs(w), .003, .001) * .6); c = mix(c, sc(cc, .62 + .13 * k), on); h = np.where(on > .5, .004 * (k + 1), h)
        c = sc(c, 1 - .5 * step(q.ao, .1, .9)); return dict(c=c, h=h, paint=0., rough=.70)
    return Mat(name, f, avg=(A + B2) * .35, rough=.70, spec=.12, soft=.2)


def jute(name='jute', color='#9c845f', seed=0, print_=None):
    """Sack cloth (uv: u turns round the sack, v 0 at the bottom, 1 at the neck): folds that run together at the neck, creases where it stands, two woven stripes, damp at the bottom."""
    A = C(color)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; n = q.fbm(5, 4, .6, seed); fi = q.fbm(48, 2, .5, seed + 1); ph = (q.fbm((5, 5, 1.4), 3, .6, seed + 2) - .5) * 2.2; k = step(v, .40, .97); fo = .62 * (.5 + .5 * np.sin((u * 9 + ph) * TAU)) + .38 * (.5 + .5 * np.sin((u * 21 + ph * 2.1) * TAU)); cr = .5 + .5 * np.sin((v * 7 + ph * 1.3 + .6 * np.sin(u * TAU * 3)) * TAU)
        c = sc(np.broadcast_to(A, (q.n, 3)), (.56 + .56 * n) * (.84 + .30 * fi) * (1 - .58 * k * (1 - fo)) * (1 - .30 * step(v, .45, .12) * (1 - cr))); d = np.minimum(np.abs((u % .5) - .22), np.abs((u % .5) - .27)); st = step(d, .010, .006) * step(v, .97, .93); c = mix(c, sc(np.broadcast_to(C(('#3d5f46', '#7a3328', '#35506b')[seed % 3]), (q.n, 3)), .6 + .6 * n), st * .75); c = sc(c, 1 - .42 * step(v + .25 * (n - .5), .30, .04)); c = sc(c, 1 - .5 * step(q.ao, .1, .9)); return dict(c=c, h=.012 * k * fo + .006 * cr * step(v, .45, .12) + .003 * fi, paint=0., rough=.9)
    return Mat(name, f, avg=A * .7, rough=.9, spec=.08)


def water(name='kd_water', deep='#1f4a44', foam=.0, seed=0):
    """Quiet water in troughs and pools: green, mirror-like."""
    def f(q): n = q.fbm((3, 9, 1), 4, .6, seed + 3); c = mix(np.broadcast_to(C(deep), (q.n, 3)), C('#7fb0a8'), step(n, .45, .8) * .5); fm = step(q.fbm(9, 5, .65, seed + 4) + foam, .85, 1.0); return dict(c=mix(c, C('#e9f3f1'), fm), h=.003 * q.fbm(16, 3, .5, seed + 5), paint=0., rough=.05 + .5 * fm)
    return Mat(name, f, avg='#2f5c56', rough=.05, spec=.6, coat=1.)


def spray(name, a='#27491f', b_='#5f8238', size=.13, seed=0, tip='#93a356', dark='#0d180a', soft=.35):
    """Many leaves on one surface (uv in metres): three layers of pointed leaves that hang down, each with its own tilt, tint, a light rib and one side in the shade; whole tufts lie lighter or darker. For climbers, bushes and hanging green, where every leaf as a polygon would be too much."""
    A, B_, T_, D = G_(a), G_(b_), G_(tip), G_(dark)

    def lay(p, s, sz):
        f1, _, r, c = cells(p.astype(np.float32), sz, .95, s); d = (p - c[:, :2]) / sz; k = (r * 65535).astype(int); t = -1.57 + (rand(k, seed=s + 1) - .5) * 2.1; g = .82 + .5 * rand(k, seed=s + 2); x, y = (d[:, 0] * np.cos(t) + d[:, 1] * np.sin(t)) / g, (-d[:, 0] * np.sin(t) + d[:, 1] * np.cos(t)) / g; w = .33 * np.clip(1 - x * x / .42, 0, 1) ** .75 * (1 - .45 * x); return step(np.abs(y) - w, .02, -.03) * (np.abs(x) < .65), r, x, y

    def f(q):
        s = seed * 43 + 29; p = np.column_stack([q.uv[:, 0], q.uv[:, 1]]) + np.column_stack([q.rnd * 17, q.rnd * 5]); c = np.broadcast_to(D, (q.n, 3)).copy(); h = np.zeros(q.n, np.float32); tuft = fb(p[:, 0] * 2.1, p[:, 1] * 2.1, None, 3, .55, s + 9); on = np.zeros(q.n, np.float32)
        for k, (sz, lum) in enumerate(((size * 1.15, .50), (size, .80), (size * .9, 1.12))):
            m, r, x, y = lay(p + k * 3.7, s + 5 * k, sz); m = m * (r > (0., .10, .34)[k]); g = rand((r * 65535).astype(int), seed=s + 7 + k); l = mix(A, B_, np.clip(.08 + .75 * g + 1.1 * (tuft - .5), 0, 1)); l = np.where((g > .90)[:, None], mix(l, np.broadcast_to(T_, (q.n, 3)), .65), l); l = sc(l, lum * (.80 + .26 * np.sign(y) * (.5 + g) + .45 * step(np.abs(y), .045, .0))); c = mix(c, l, m); h = np.where(m > .5, .012 * (k + 1) + sz * .20 * np.abs(y) + sz * .14 * x * (g - .5), h); on = np.maximum(on, m)
        c = sc(c, (.62 + .76 * tuft) * (1 - .5 * step(q.ao, .1, .9))); return dict(c=c, h=h, paint=0., rough=np.where(on > .5, .46 + .2 * tuft, .9))
    return Mat(name, f, avg=(A + B_) * .36, rough=.5, spec=.30, soft=soft)


def ivy(m, reg, seed=0, size=.14, name=None, a='#223f1c', b_='#547533'):
    """The same wall with ivy on it. reg(q): how far the plant has got, below 0.5 bare wall; its border frays into single shoots."""
    f0, L = m.f, spray((name or m.name) + '_l', a, b_, size, seed)

    def f(q):
        o = dict(f0(q)); s = seed * 47 + 31; old = q.uv; q.uv = np.column_stack([q.u, q.v]).astype(np.float32); l = L.f(q); q.uv = old; lum = np.asarray(l['c']).sum(1); t = reg(q) + (q.fbm(1.3, 5, .64, s) - .5) * .95 + (q.fbm(8, 3, .6, s + 1) - .5) * .20; k = step(t, .50, .56) * np.where(t > .66, 1., lum > .10); sh = step(t, .44, .54) * (1 - k); c = sc(np.asarray(o['c'], np.float32), 1 - .45 * sh); return dict(o, c=mix(c, l['c'], k), h=np.asarray(o.get('h', 0.)) * (1 - k) + k * (.03 + np.asarray(l['h'])), rough=np.where(k > .5, l['rough'], np.asarray(o.get('rough', m.rough)) * np.ones(q.n)))
    return Mat(name or m.name + '_ivy', f, avg=np.asarray(m.avg) * .7, rough=m.rough, metal=m.metal, spec=m.spec, coat=m.coat, bump=m.bump)


def frond(name='kd_frond', a='#2a4f20', b_='#6f9446', seed=0):
    """Frond of a fern whose leaflets are real points (uv: u 0.5 at the rib, 0 and 1 at the tips; v along): dark at the rib, lighter towards tips and end, fine veins."""
    A, B_ = G_(a), G_(b_)

    def f(q): u, v = np.abs(q.uv[:, 0] * 2 - 1), q.uv[:, 1]; n = q.fbm(6, 3, .6, seed); ve = .5 + .5 * np.sin((v * 34 + u * 2.5) * TAU / 2); c = sc(mix(A, B_, np.clip(.10 + .45 * u + .35 * v + .8 * (n - .5) + .5 * (q.rnd - .5), 0, 1)), (.62 + .5 * n) * (.86 + .2 * ve) * (.62 + .38 * step(u, .02, .30))); c = mix(c, G_('#8b9a55'), step(u, .07, .02) * .55); c = sc(c, 1 - .5 * step(q.ao, .1, .9)); return dict(c=c, h=.003 * ve, paint=0., rough=.5)
    return Mat(name, f, avg=(A + B_) * .4, rough=.5, spec=.30, soft=.5)


def logs(name, size=.165, seed=0, d=.10):
    """Stacked firewood seen from its cut ends (uv in metres): round and split logs with rings and cracks, bark round them, deep dark between them; they stick out differently, so the sun draws a small shadow of each."""
    def one(p, s):
        f1, e, r, c = cells(p.astype(np.float32), size, .72, s); k = (r * 65535).astype(int); r1, r2, r3 = (rand(k, seed=s + i) for i in (1, 2, 3)); x, y = p[:, 0] - c[:, 0], p[:, 1] - c[:, 1]; a = r2 * TAU; cut = np.where(r1 > .45, x * np.cos(a) + y * np.sin(a) - size * (.10 + .22 * r3), -1.); return f1, e, np.minimum(e - .006, -cut), r1, r2, r3, x, y

    def f(q):
        s = seed * 53 + 37; p = q.uv + np.column_stack([fb(q.uv[:, 0] * 9, q.uv[:, 1] * 9, None, 2, .5, s + 4), fb(q.uv[:, 0] * 9, q.uv[:, 1] * 9, None, 2, .5, s + 5)]) * .022; f1, e, m, r1, r2, r3, x, y = one(p, s); on = step(m, .000, .006); bark = step(m, .016, .008) * on; a = np.arctan2(y, x) + f1 * 3; ring = .5 + .5 * np.sin(f1 * 420 + 5 * r1 + 2 * np.sin(a * 2)); ck = step(np.abs(((a / TAU * 5 + r2) % 1) - .5), .05 + .10 * step(f1, 0, size * .5), .0) * step(f1, .012, .03) * (r3 > .35); n = q.fbm(9, 4, .6, s + 6)
        c = sc(mix(C('#a5865f'), C('#6f553d'), np.clip(r1 * .9 + (n - .5) * .7, 0, 1)), (.80 + .26 * ring) * (.66 + .5 * r3)); c = mix(c, sc(np.broadcast_to(C('#8f887c'), (q.n, 3)), .6 + .6 * n), (r2 > .55) * .55); c = sc(c, 1 - .55 * ck); c = mix(c, C('#4a3828'), bark * .75); su, sv = cast(q, d * .5); g1 = one(p - np.column_stack([su, sv]).astype(np.float32), s); sh = step(g1[2], .0, .01) * (np.abs(g1[3] - r1) > 1e-6) * (g1[5] > r3) * on; c = sc(c, 1 - .5 * sh); c = mix(np.broadcast_to(C('#17110c'), (q.n, 3)), c, on); return dict(c=c, h=on * (.03 + .05 * r3) + .002 * ring, paint=0., rough=.85)
    return Mat(name, f, avg='#6b523a', rough=.85, spec=.2)


def maize(name='kd_maize', seed=3):
    """Plait of maize on a tube (uv: turns, metres): ears over each other like scales, kernels in rows, dry husk between them."""
    def f(q):
        a = q.uv[:, 0] * 4; i = np.floor(a); y = q.uv[:, 1] / .150 + (i % 2) * .5 + q.rnd * 9; j = np.floor(y); fy, fx = y - j, a - i - .5; r, r1 = rand(i, j, seed=seed), rand(i, j, seed=seed + 1); fx = fx + (r1 - .5) * .22; w = .40 * np.sqrt(np.clip(1 - ((fy - .42) / .50) ** 2, 0, 1)); m = step(np.abs(fx) - w, .03, -.05); k = .5 + .5 * np.sin(fx * 42) * np.sin(fy * 62 + np.floor(fx * 6.7) * 1.6); c = mix(C('#d99a26'), C('#a8621c'), np.clip(r * 1.1 - .1, 0, 1)); c = np.where((r1 > .84)[:, None], C('#dcc48a'), c); c = np.where((r1 < .10)[:, None], C('#7a3420'), c); c = sc(c, (.72 + .42 * k) * (1.12 - .55 * np.abs(fx) / np.maximum(w, .05) * .8)); hu = sc(mix(C('#cbb88c'), C('#94805a'), q.fbm((40, 40, 6), 3, .6, seed + 2)), .55 + .5 * step(np.abs(fx), .5, .1)); hu = sc(hu, .45 + .55 * step(fy, .70, .95)); return dict(c=sc(mix(hu, c, m), 1 - .5 * step(q.ao, .1, .9)), h=.02 * m * np.clip(1 - np.abs(fx) / .45, 0, 1), paint=0., rough=.45 + .3 * (1 - m))
    return Mat(name, f, avg='#a87a2c', rough=.5, spec=.35)


def chili(name='kd_chili', seed=4):
    """String of dried red peppers on a tube (uv: turns, metres)."""
    def f(q):
        a = q.uv[:, 0] * 4; i = np.floor(a); y = q.uv[:, 1] / .105 + (i % 2) * .5 + q.rnd * 9; j = np.floor(y); fy, fx = y - j, a - i - .5; r, r1 = rand(i, j, seed=seed), rand(i, j, seed=seed + 1); fx = fx + (r1 - .5) * .3 + .10 * np.sin(fy * 3 + r * 6); w = .30 * np.clip(fy, 0, 1) ** .55 * step(fy, 1.02, .90); m = step(np.abs(fx) - w, .03, -.04); c = sc(mix(C('#b3261a'), C('#6b1512'), np.clip(1.2 * r - .2, 0, 1)), 1.15 - 1.2 * np.abs(fx)); gl = step(np.abs(fx + .08), .06, .0) * step(fy, .3, .6); c = mix(c, c * 2.2 + .03, gl * .6); st = step(fy, .86, .95) * step(np.abs(fx), .12, .06); c = mix(c, C('#5b6b34'), st); return dict(c=sc(mix(np.broadcast_to(C('#2a0d0a'), (q.n, 3)), c, m), 1 - .5 * step(q.ao, .1, .9)), h=.016 * m, paint=0., rough=.35 + .4 * (1 - m))
    return Mat(name, f, avg='#8a2018', rough=.35, spec=.5)


# ==================================================================================================== whole windows as one picture
def sash(name, w, h, cols=2, rows=3, paint='#ebe4d4', seed=0, glass='#2a3a40', f=.056, d=.045, split=.52, wear=.30, lit=0.):
    """A whole window (uv in metres from its lower left corner): dim room with curtains behind wet panes, painted sashes that stand d in front of them and throw their shadow on them."""
    import copy
    g = S.glass(name + 'g', 'mixed', lit, seed, glass); pc, wd = C(paint), C('#5d4937')

    def bars(u, v):
        m = np.minimum(np.minimum(np.minimum(u, w - u), np.minimum(v, h - v)) - f, np.abs(v - h * split) - .025)
        for i in range(1, cols): m = np.minimum(m, np.abs(u - w * i / cols) - .016)
        for i in range(1, rows):
            if abs(i / rows - split) > .09: m = np.minimum(m, np.abs(v - h * i / rows) - .014)
        return m

    def f_(q):
        s = seed * 7 + 3; u, v = q.uv[:, 0], q.uv[:, 1]; m = bars(u, v); on = step(m, .004, -.004); su, sv = cast(q, d); sh = step(bars(u - su, v - sv), .010, -.012) * (1 - on); p = copy.copy(q); p.uv = np.column_stack([np.clip(u / w, 0, 1), np.clip(v / h, 0, 1)]); o = g.f(p); near = step(m, .07, .0); c = sc(o['c'], (1 - .40 * sh) * (1 - .30 * near))
        big = q.fbm(1.3, 4, .6, s); fi = q.fbm(34, 2, .5, s + 1); t = .5 * q.fbm(17, 4, .62, s + 2) + .35 * q.fbm(3.2, 4, .6, s + 3) + .12 * step(v, .30, .02) + .10 * step(m, -.012, 0.); ch = step(t, .90 - .34 * wear, .93 - .34 * wear); fr = mix(sc(np.broadcast_to(pc, (q.n, 3)), (.82 + .24 * big) * (.90 + .18 * fi) * (1 - .22 * step(v, .22, .0))), sc(np.broadcast_to(wd, (q.n, 3)), .6 + .7 * fi), ch); c = mix(c, fr, on); c = sc(c, 1 - .50 * step(q.ao, .1, .9)); return dict(c=c, h=.012 * on, paint=0., rough=np.where(on > .5, .55, .07), emit=o['emit'] * (1 - on)[:, None])
    return Mat(name, f_, avg=pc * .35 + C(glass) * .5, rough=.3, spec=.8)


def barred(name, w, h, n=3, seed=0, wood='#6a5039', f=.055, d=.09):
    """Little window of a stable (uv in metres): darkness, old wooden frame, iron bars in front of it."""
    wd, ir = S.sat(C(wood), WOOD), C('#4a4038'); g = lambda u: np.min([np.abs(u - w * (i + 1) / (n + 1)) for i in range(n)], 0) - .013

    def f_(q):
        s = seed * 7 + 5; u, v = q.uv[:, 0], q.uv[:, 1]; m = np.minimum(np.minimum(u, w - u), np.minimum(v, h - v)) - f; on = step(m, .004, -.004); flat = np.minimum(v, h - v) < f; a, b = np.where(flat, u, v), np.where(flat, v, u); gr = fb(a * .9 + flat * 7, b * 24, q.rnd * 30, 4, .6, s); c = sc(np.broadcast_to(C('#0e0c0a'), (q.n, 3)), .8 + .9 * step(v, h * .5, 0.)); su, sv = cast(q, d); sb = step(g(u - su), .012, -.008); wc = mix(sc(np.broadcast_to(wd, (q.n, 3)), .5 + .9 * gr), sc(np.broadcast_to(C(GREY), (q.n, 3)), .4 + .7 * gr), step(q.fbm(1.7, 3, .6, s + 1), .4, .75) * .6); c = mix(c, sc(wc, 1 - .45 * sb), on); br = step(g(u), .005, -.004); c = mix(c, sc(mix(ir, C('#74452a'), step(q.fbm(14, 4, .6, s + 2), .42, .62)), .75 + .6 * step(g(u), -.013, -.004)), br); c = sc(c, 1 - .5 * step(q.ao, .1, .9)); return dict(c=c, h=.02 * on + .02 * br, paint=0., rough=.8)
    return Mat(name, f_, avg='#3a3028', rough=.8, spec=.2)


def geranium(name, flower='#d8352a', seed=0):
    """Potted flowers (uv in metres): round leaves with heads of blossoms."""
    base = spray(name + '_l', '#2c5222', '#64883f', .085, seed, tip='#86a552'); F = C(flower)

    def f(q):
        o = dict(base.f(q)); p = np.column_stack([q.uv[:, 0] + q.rnd * 17, q.uv[:, 1] + q.rnd * 5]).astype(np.float32); f1, _, r, _ = cells(p, .125, .8, seed + 3); pe, e2, r2, _ = cells(p, .026, .9, seed + 4); hd = step(f1 + (r2 - .5) * .014, .050, .040) * (r > .30); c = sc(np.broadcast_to(F, (q.n, 3)), (.55 + .75 * r2) * (1.10 - 8 * pe) * (1.15 - 7 * f1)); o.update(c=mix(np.asarray(o['c'], np.float32), c, hd), h=np.maximum(o['h'], .035 * hd * (1 - (f1 / .05) ** 2).clip(0, 1))); return o
    return Mat(name, f, avg=F * .3 + C('#4a6b32') * .5, rough=.55, spec=.25, soft=.3)


def twist(name='kd_twist', color='#97855f', pitch=.055, dark=.30):
    """Thick rope of three strands that runs along x: slanting strands with dark grooves, frayed fibres, dirt where hands and rain have been."""
    A = C(color)

    def f(q): a = np.arctan2(q.NG[:, 2], q.NG[:, 1]) / TAU; k = (q.x / pitch + a * 3) % 1; g = .5 + .5 * np.cos((k - .5) * TAU); fi = fb(q.x * 60, a * 40 + q.z * 90, None, 3, .6, 5); n = q.fbm(3.1, 4, .6, 6); c = sc(np.broadcast_to(A, (q.n, 3)), (dark + (1.12 - dark) * g) * (.66 + .5 * fi) * (.58 + .72 * n)); c = mix(c, c * np.array((.72, .80, .62), np.float32), step(n, .5, .3) * .8); c, ro, _ = rained(q, c, .9, .8, .5, 3); return dict(c=sc(c, 1 - .4 * step(q.ao, .1, .9)), h=.006 * g, paint=0., rough=np.maximum(ro, .62))
    return Mat(name, f, avg=A * .7, rough=.9, spec=.15)


def lash(name='kd_lash', color='#8a7853', h_=.042):
    """Windings of rope round a post (own height): one round lying on the other, dark grooves, the last end tucked across."""
    A = C(color)

    def f(q): a = np.arctan2(q.NG[:, 1], q.NG[:, 0]) / TAU; v = q.z / h_ + a + .12 * np.sin(a * 19); g = np.sqrt(np.clip(1 - (2 * (v % 1) - 1) ** 2, 0, 1)); tw = .5 + .5 * np.sin((a * 26 + v * 2.2) * TAU); fi = q.fbm((55, 55, 120), 3, .6, 5); n = q.fbm(4, 4, .6, 6); c = sc(np.broadcast_to(A, (q.n, 3)), (.14 + .92 * g) * (.62 + .30 * tw) * (.72 + .45 * fi) * (.70 + .5 * n)); c, ro, _ = rained(q, c, .9, .7, .5, 3); return dict(c=sc(c, 1 - .5 * step(q.ao, .1, .9)), h=.014 * g + .003 * tw, paint=0., rough=np.maximum(ro, .62))
    return Mat(name, f, avg=A * .6, rough=.9, spec=.15)


def deckwood(name, color='#6f6354', seed=0, grey=.5, moss=.5, mid=.55, end=1.35, nails=(-1.12, -.38, .38, 1.12)):
    """Plank of a bridge deck (uv in metres: u along the plank, v across it; the plank lies across the trail, y = 0 is the riding line): silver-brown, long grain and cracks,
    wet and dark in places, worn paler where feet and tyres go, moss towards the ends, nails with rust."""
    A = S.sat(C(color), WOOD, 1.)

    def f(q):
        s = seed * 13 + 71; u, v = q.uv[:, 0].astype(np.float32), q.uv[:, 1].astype(np.float32); o = q.rnd * 61; k = (q.rnd * 9999).astype(int); r1, r2 = rand(k, seed=s), rand(k, seed=s + 1); w = fb(u * .9, v * 3, o, 3, .5, s + 2) - .5; f1, _, rk, _ = cells(np.column_stack([u + o * 3.1, v * 4.5]).astype(np.float32), .80, .9, s + 5); kn = step(f1, .045, .018) * (rk > .60); w = w + step(f1, .22, 0.) * (rk > .60) * .32
        g = fb(u * .55, v * 34 + w * 7, o, 4, .60, s + 3); fi = fb(u * 5, v * 260, o, 2, .5, s + 4); big = q.fbm(1.3, 4, .6, s + 6); wear = np.exp(-(q.y / mid) ** 2 * 1.2); g2 = step(g, .26, .74)
        c = sc(mix(A * .50, A * 1.22, g2), (.72 + .56 * r1) * (.82 + .36 * fi)); c = mix(c, sc(np.broadcast_to(C('#8f897e'), (q.n, 3)), (.40 + .74 * g2) * (.74 + .5 * r1)), np.clip(grey * (.35 + .9 * big) + .25 * (r2 - .5), 0, .85)); c = sc(c, 1 + .20 * wear * (.4 + g2)); c = mix(c, A * .20, kn * .8)
        cr = step(np.abs(fb(u * .45, v * 10 + w * 3, o + 5, 3, .55, s + 7) - .5), .017, .005) * step(fb(u * .8, v * 2, o + 9, 2, .5, s + 8) + .16 * step(np.abs(q.y), .8, end), .50, .62); c = sc(c, 1 - .78 * cr); h = .0030 * g + .0010 * fi - .007 * cr
        for y0 in nails: d = np.hypot(q.y - y0 - (r2 - .5) * .03, v - .075 - .03 * (r1 - .5)); c = mix(c, mix(c, C('#4d3022'), .75), step(np.abs(q.y - y0), .045, .008) * step(np.abs(v - .075), .055, .0) * .55 * step(fi, .2, .6)); c = mix(c, C('#1c1815'), step(d, .010, .006))
        t = q.fbm(3.3, 5, .64, s + 9) + .30 * step(np.abs(q.y), end * .50, end) - .10 * wear + .08 * (1 - g2); ms = step(t, 1.02 - .34 * moss, 1.10 - .34 * moss); mc = sc(mix(G_(MOSS), G_(MOSS2), step(q.fbm(7, 4, .6, s + 10), .32, .72)), .40 + .9 * q.fbm(30, 3, .6, s + 11)); c = mix(c, mc, ms * .92); h = h + .006 * ms
        film = step(q.fbm((1.5, 1.1, 1), 4, .6, s + 12) + .10 * (r2 - .5) - .10 * (g2 - .5), .40, .70) * (1 - ms); c = sc(c, 1 - .38 * film - .08); h = h * (1 - .75 * film); ro = np.where(ms > .4, .82, .68 - .15 * film * (1 - .30 * g2)); c = sc(c, 1 - .55 * step(q.ao, .1, .9)); c = mix(c, c * 1.35 + .004, q.edge * .45); return dict(c=c, h=h, paint=0., rough=ro)
    return Mat(name, f, avg=A * .75, rough=.6, spec=.40)


def tilecap(name, color='#85503c', seed=0, moss=.55):
    """Single ridge and cover tiles (every piece its own number): brown, sooty, some pale, moss at their ends."""
    A = S.sat(C(color), .80, .92)

    def f(q): s = seed * 11 + 5; k = (q.rnd * 9999).astype(int); r, r1 = rand(k, seed=s), rand(k, seed=s + 1); n = q.fbm(7, 5, .62, s + 2); fi = q.fbm(42, 2, .5, s + 3); c = mix(np.broadcast_to(A * .62, (q.n, 3)), A * 1.16, r); c = np.where((r1 > .86)[:, None], C('#94785e'), c); c = np.where((r1 < .22)[:, None], C('#4a3a30'), c); c = sc(c, (.58 + .72 * n) * (.86 + .28 * fi)); c = mix(c, sc(np.broadcast_to(C('#4a4036'), (q.n, 3)), .5 + n), step(q.fbm(2.3, 4, .6, s + 4), .50, .72) * .6); ms, mc = mossy(q, moss, s); c = mix(c, mc, ms); c = mix(c, c * 1.25, q.edge * .4); c, ro, _ = rained(q, c, .86, .8, .5, s); return dict(c=sc(c, 1 - .45 * step(q.ao, .1, .9)), h=.004 * n + .010 * ms, paint=0., rough=np.maximum(ro, .64))
    return Mat(name, f, avg=A * .5 + C(MOSS) * .1, rough=.86, spec=.15)


def check(name, a='#b8382c', b_='#e9dcc0', size=.085, seed=0, kind='check'):
    """Cotton cloth of a tied bundle (uv in metres): checks, stripes or small flowers, folds in shade."""
    A, B2 = C(a), C(b_)

    def f(q):
        u, v = q.uv[:, 0] / size, q.uv[:, 1] / size
        if kind == 'check': k = .5 * ((u % 1) < .5) + .5 * ((v % 1) < .5)
        elif kind == 'stripe': k = np.where((u % 1) < .34, 1., np.where(np.abs((u % 1) - .7) < .05, .7, 0.))
        else: f1, _, r, _ = cells(np.column_stack([u, v]).astype(np.float32), 1., .8, seed); k = 1. - step(f1, .30, .24) * (r > .25)
        n = q.fbm(4, 4, .6, seed); fo = q.fbm((9, 9, 2.5), 3, .6, seed + 1); w = .5 + .5 * np.sin(q.uv[:, 0] * 900) * np.sin(q.uv[:, 1] * 900); c = sc(mix(B2, A, k), (.66 + .5 * n) * (.74 + .5 * fo) * (.96 + .06 * w)); c = sc(c, 1 - .5 * step(q.ao, .1, .9)); return dict(c=c, h=.02 * fo, paint=0., rough=.85)
    return Mat(name, f, avg=A * .5 + B2 * .4, rough=.85, spec=.15, soft=.15)


def fall_(name='kd_fall'):
    """Falling water in a mill or from a leaking channel: white threads."""
    def f(q): th = q.fbm((26, 26, 1.6), 4, .62, 3); n = q.fbm(6, 3, .6, 4); c = sc(mix(np.broadcast_to(C('#7fa3a0'), (q.n, 3)), C('#e4efee'), step(th, .38, .60)), .74 + .4 * n); return dict(c=c, h=.01 * th, paint=0., rough=.35)
    return Mat(name, f, avg='#b9cdcb', rough=.35, spec=.3, soft=.3)


def race(name, wx, wy):
    """Running water in the race of the mill: froth where the wheel throws it, threads that run towards the street, green stones below."""
    def f(q): d = np.hypot((q.x - wx) / .8, (q.y - wy + .3) / 1.5); n = q.fbm((4.5, 1.4, 1), 5, .64, 7); fi = q.fbm((22, 9, 1), 3, .6, 8); th = q.fbm((9, .8, 1), 4, .6, 9); foam = np.clip(step(d + (n - .5) * 1.2, 1.15, .35) + .75 * step(th, .54, .68) * step(fi, .30, .60), 0, 1); _, e, r, _ = cells(np.column_stack([q.x, q.y * .8]).astype(np.float32), .26, .9, 11); st = sc(mix(C('#1f3029'), C('#55695a'), r), .55 + .7 * step(e, 0., .05)); c = mix(mix(np.broadcast_to(C('#24493f'), (q.n, 3)), st, .5), sc(np.broadcast_to(C('#dfebe9'), (q.n, 3)), .70 + .45 * fi), foam); return dict(c=c, h=.016 * n + .02 * foam * fi, paint=0., rough=.07 + .55 * foam)
    return Mat(name, f, avg='#4d6f66', rough=.12, spec=.5, coat=.8)


def ears(name='kd_ears', n=5, seed=3):
    """One tier of a maize plait (uv: turns; 0 at the tips of the ears, 1 where the husks are tied): ears side by side, kernels in rows, pale husk above, dark between them."""
    def f(q):
        k = (q.rnd * 9999).astype(int); a = (q.uv[:, 0] + rand(k, seed=seed + 5)) * n; i = np.floor(a) % n; v = q.uv[:, 1]; r, r1, r2 = (rand(i, k, seed=seed + j) for j in (0, 1, 2)); fx = a - np.floor(a) - .5 + (r1 - .5) * .22 * (1 - v); lo = .14 * r2; t = np.clip((v - lo) / (.80 - lo), 0, 1); w = .43 * np.minimum(1, t / .30) ** .55 * np.minimum(1, (1 - t) / .06 + .3) ** .5; m = step(np.abs(fx) - w, .03, -.04) * (v > lo) * step(v, .86, .80)
        kn = .5 + .5 * np.sin(fx * 46) * np.sin(v * 74 + np.floor(fx * 7.3) * 1.6); c = mix(C('#d79f30'), C('#a45f1d'), np.clip(r * 1.3 - .3, 0, 1)); c = np.where((r1 > .82)[:, None], C('#dcc694'), c); c = np.where((r1 < .12)[:, None], C('#6f3420'), c); c = sc(c, (.74 + .38 * kn) * (1.14 - .52 * np.abs(fx) / np.maximum(w, .05))); hu = sc(mix(C('#cdbb92'), C('#8f7c58'), q.fbm((40, 40, 6), 3, .6, seed + 2)), .50 + .55 * step(np.abs(fx), .46, .08)); c = mix(hu * step(v, .62, .80)[:, None] + sc(np.broadcast_to(C('#3a2716'), (q.n, 3)), 1 - step(v, .62, .80)), c, m)
        return dict(c=sc(c, 1 - .45 * step(q.ao, .1, .9)), h=.02 * m * np.clip(1 - np.abs(fx) / .45, 0, 1), paint=0., rough=.5 + .3 * (1 - m))
    return Mat(name, f, avg='#a8802f', rough=.5, spec=.25)


def dull(m, lo=.64):
    """The same material without mirror spots: nothing in it is smoother than lo (worn tracks on tiles, for example)."""
    f0 = m.f

    def f(q): r = f0(q); return dict(r, rough=np.maximum(np.asarray(r['rough'], np.float32), lo))
    m.f = f; return m
