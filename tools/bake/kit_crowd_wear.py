"""Spectators, part 5: what cloth, knitwear, denim, shoes and hands look like. Every maker returns a function colour(Q, V, N) → linear colour, relief (m),
roughness. Q holds the place in the cutting pattern (Q['P'] rest pose, body axes; Q['s'] metres along a limb; Q['on'] 1 on sleeves and legs), so patterns,
seams and pockets follow the folds. `hz` is the height of the hip joints of the wearer, `k` their size (1 = 1.80 m)."""
import math
import numpy as np
from kit_crowd_body import F32, V, bump, step
from look import lin
from noise import cells, fbm


def L(a, b, t): return a + (np.asarray(b, F32) - a) * np.clip(t, 0, 1).astype(F32)[:, None]
def line(x, c, w): return step(w, w * .4, np.abs(x - c))


class Cut:
    """Coordinates that all patterns need."""
    def __init__(q, Q, hz, k):
        P = q.P = np.asarray(Q['P'], F32); q.on, q.s = Q['on'], Q['s']; q.x, q.y = P[:, 0] / k, P[:, 1] / k; q.z = (P[:, 2] - hz) / k; q.az = np.arctan2(P[:, 1], P[:, 0]); q.front = (P[:, 0] > 0) & (q.on < .5); q.sl = q.on > .5; q.n = len(P); q.k = k
        q.u = np.where(q.sl, P[:, 0] * 1.35, q.az * .155 * k); q.v = np.where(q.sl, -np.abs(q.s), P[:, 2]); q.grain = fbm(P, 90, 2, .5, 3); q.big = fbm(P, 7, 3, .55, 5)


def finish(q, c, h=0.0, rough=.88, mottled=.22, warm=.0):
    c = c * (1 - mottled / 2 + mottled * q.grain + .16 * (q.big - .5))[:, None]; return np.clip(c, .004, .85).astype(F32), np.broadcast_to(np.asarray(h, F32), q.n) + q.grain * .0004, np.full(q.n, rough, F32)


def art_on(q, c, art, y0, z0, w, h, where, amount=.95):
    """Prints a picture (linear RGBA, letters upright for somebody who stands in front) on the chest: centre y0, z0, size w × h in metres."""
    u, v = .5 + (q.y - y0) / w, .5 + (q.z - z0) / h; k = (u > 0) & (u < 1) & (v > 0) & (v < 1) & where; o = c.copy()
    if k.any(): H, W = art.shape[:2]; a = art[np.clip(((1 - v[k]) * H).astype(int), 0, H - 1), np.clip((u[k] * W).astype(int), 0, W - 1)]; o[k] = c[k] + (a[:, :3] - c[k]) * a[:, 3:4] * amount
    return o


def text_art(text, color='#ffffff', font='BarlowCondensed-800i', w=512, h=192, size=170):
    from lettering import art, canvas, write
    im = canvas(w, h); write(im, text, (w / 2, h / 2), size, color, font=font, max_width=w - 16); return art(im)


# ---------------------------------------------------------------------------------------------------- upper body
def hoodie(hz, k, color='#d79a2b', text='', tcol='#fbf3e2', rib='', hem=-.10, end=.53):
    c0, r0 = lin(color), lin(rib or color) * (1 if rib else .80); A = text_art(text, tcol) if text else None
    def f(Q, X, N):
        q = Cut(Q, hz, k); c = np.tile(c0, (q.n, 1)); ribs = np.maximum(step(hem + .062, hem + .056, q.z) * (q.on < .5), step(end - .062, end - .056, q.s / k) * q.sl); c = L(c, r0 * (.86 + .14 * np.sign(np.sin(np.where(q.sl, q.x * 420, q.az * 42))))[:, None], ribs); h = -.0022 * (line(q.z, hem + .062, .004) * (q.on < .5) + line(q.s / k, end - .062, .004) * q.sl)
        yy, zz = np.abs(q.y), q.z; pk = q.front & (zz < .165) & (zz > hem + .062); edge = np.where(zz > .075, .150 - (zz - .075) * .75, .150); inside = pk & (yy < edge); rim = (line(yy, edge, .0045) * pk + line(zz, .165, .0045) * (yy < .083) * q.front); c = L(c, c * .72, rim); h = h + .0025 * inside - .002 * rim
        sh = line(np.hypot(q.x * .6, (q.z - .44)), .10, .0030) * 0; c = L(c, c * .8, np.maximum(sh, line(q.x, .0, .003) * q.sl * 0))
        for s_ in (-1, 1): cord = line(q.y, s_ * (.036 + .010 * np.sin(q.z * 30)), .0048) * q.front * (q.z < .47) * (q.z > .335 + .03 * (s_ > 0)); c = L(c, lin('#efe7d6'), cord); h = h + .003 * cord
        if A is not None: c = art_on(q, c, A, 0, .285, .25, .094, q.front)
        return finish(q, c, h)
    return f


def denim(hz, k, color='#3f5878', fade=.6, seam='#c08a4a', end=2.03, th=.425, sh=.42):
    c0 = lin(color); pale = lin('#a9bccd')
    def f(Q, X, N):
        q = Cut(Q, hz, k); c = np.tile(c0, (q.n, 1)); s = q.s / k; tw = fbm(np.stack([q.u, q.v * .22, 0 * q.u], 1).astype(F32), 150, 2, .6, 8); fr = step(-.01, .05, q.x); lg = (q.z < -.02); y2 = np.abs(q.y); c = L(c, pale, fade * .55 * fr * np.exp(-((s - .22) / .16) ** 2) * lg + fade * .60 * fr * np.exp(-((s - th) / .07) ** 2) * lg + fade * .35 * step(.02, -.05, q.x) * np.exp(-((q.z + .04) / .07) ** 2)); c = c * (.80 + .4 * tw)[:, None]
        L_ = np.stack([q.y * 0, q.x], 1); side = line(q.x + .004, 0, .0055) * (y2 > .155 - .0 * s) * lg + line(q.x, .0, .0045) * (q.z >= -.02); hem_ = line(s, (end - 1) * sh + th - .020, .0035) * lg; c = L(c, c * .55, np.maximum(side, hem_)); wb = q.z > .098; c = L(c, c * .85, wb * 1.0); band = line(q.z, .098, .004)
        fly = line(q.y, .012, .003) * q.front * (q.z > .0) * (q.z < .098); jj = line(q.y, .036 - .03 * step(.03, .0, q.z), .003) * q.front * (q.z > .0) * (q.z < .098); pocket = q.front & (q.z < .095) & (q.z > .02); pl = line(np.hypot((y2 - .155) / .075, (q.z - .098) / .062), 1, .06) * pocket; c = L(c, lin(seam) * .8, .75 * np.maximum.reduce([band * .7, jj, pl * .8])); c = L(c, c * .6, fly * .8)
        bp = (q.x < -.02) & (y2 > .025) & (y2 < .135) & (q.z < .045) & (q.z > -.085); e = np.minimum.reduce([y2 - .025, .135 - y2, .045 - q.z, q.z + .085 - .12 * np.abs(y2 - .08) * 0]); c = L(c, lin(seam) * .8, bp * line(e, .006, .0035) * .7); btn = np.hypot(q.y - .0, q.z - .116) < .009; c = np.where((btn & q.front)[:, None], lin('#b9a77c'), c); return finish(q, c, -.0018 * (side + hem_ + band + pl) + .0012 * tw, .85, .10)
    return f


def trousers(hz, k, color='#4a463f', check='', crease=True, th=.425):
    c0 = lin(color)
    def f(Q, X, N):
        q = Cut(Q, hz, k); c = np.tile(c0, (q.n, 1)); y2 = np.abs(q.y); lg = q.z < -.05
        if check: c = L(c, lin(check), .30 * (np.sin(q.u * 210) > .90) + .30 * (np.sin(q.v * 210) > .90))
        side = line(q.x + .004, 0, .004) * (y2 > .15) + line(q.z, .095, .003); fly = line(q.y, .010, .003) * q.front * (q.z > 0) * (q.z < .095); pk = line((y2 - .125) + (q.z - .04) * .45, 0, .0035) * q.front * (q.z > -.03) * (q.z < .095); c = L(c, c * .55, np.maximum.reduce([side * .7, fly, pk])); belt = (q.z > .098) & (q.z < .130); c = np.where(belt[:, None], lin('#2b1f17'), c); buckle = belt & q.front & (y2 < .022); c = np.where(buckle[:, None], lin('#b7a468'), c); return finish(q, c, -.0014 * (side + pk + fly), .86, .20)
    return f


def shirt(hz, k, a='#e7e2d4', b='#a33a33', c_='#26324a', kind='plaid', hem=-.09, end=.53, size=.092):
    A, Bb, Cc = lin(a), lin(b), lin(c_)
    def f(Q, X, N):
        q = Cut(Q, hz, k); u, v = q.u / k / size, q.v / k / size; c = np.tile(A, (q.n, 1))
        if kind == 'plaid':
            w = lambda t, lo, hi: ((t % 1 > lo) & (t % 1 < hi)).astype(F32); hu, hv = w(u, .0, .42), w(v, .0, .42); c = L(c, Bb, .5 * hu); c = L(c, Bb, .5 * hv); c = L(c, Cc, .62 * np.maximum(w(u, .62, .74) * .8, w(v, .62, .74) * .8)); c = L(c, lin('#f3e9cf'), .5 * np.maximum(w(u, .18, .23), w(v, .18, .23)))
        elif kind == 'stripe': c = L(c, Bb, .8 * (np.sin(u * 2 * math.pi) > .55))
        elif kind == 'breton': c = L(c, Bb, 1.0 * ((v % 1) < .42) * (q.z < .42))
        elif kind == 'floral': f1, _, r, _ = cells(np.stack([u, v, 0 * u], 1).astype(F32), .62, .85, 5); c = L(c, Bb, 1.0 * (f1 < .17)); c = L(c, Cc, 1.0 * (f1 < .06)); f2, _, r, _ = cells(np.stack([u + .4, v, 0 * u], 1).astype(F32), .40, .85, 9); c = L(c, Cc, .8 * ((f2 < .06) & (f1 > .22)))
        pl = q.front & (np.abs(q.y - .006) < .019) & (kind != 'breton'); e = line(np.abs(q.y - .006), .019, .0028) * q.front * (kind != 'breton'); c = L(c, c * .62, e); btn = pl & (np.hypot(q.y - .006, (q.z % .092) - .046) < .0066); c = np.where(btn[:, None], lin('#f4efe4'), c); cuff = line(q.s / k, end - .055, .003) * q.sl; hm = line(q.z, hem + .014, .0026) * (q.on < .5); c = L(c, c * .7, np.maximum(cuff, hm * .7))
        if kind == 'plaid': y2 = np.abs(q.y - .09); po = q.front & (y2 < .052) & (q.z > .300) & (q.z < .405); ee = np.minimum(.052 - y2, np.minimum(q.z - .300, .405 - q.z)); c = L(c, c * .62, po * line(ee, .002, .003))
        return finish(q, c, .0012 * pl - .001 * cuff, .84, .12)
    return f


def knit(hz, k, color='#8d3b45', kind='cable', open_=True, hem=-.10, end=.53, second=''):
    """Hand-knitted cardigan or pullover."""
    c0 = lin(color); c1 = lin(second) if second else c0 * .7
    def f(Q, X, N):
        q = Cut(Q, hz, k); u, v = q.u / k, q.v / k; c = np.tile(c0, (q.n, 1)); ribs = np.maximum(step(hem + .055, hem + .050, q.z) * (q.on < .5), step(end - .055, end - .050, q.s / k) * q.sl); rb = .5 + .5 * np.sin(np.where(q.sl, q.x * 420, q.az * 42))
        if kind == 'cable': w = .052; t = (u / w) % 1; a = (t - .5) * w; p = .0085 * np.sin(v * 2 * math.pi / .052); r1, r2 = np.exp(-((a - p) / .0060) ** 2), np.exp(-((a + p) / .0060) ** 2); h = np.maximum(r1 * (.8 + .2 * np.cos(v * 2 * math.pi / .052)), r2 * (.8 - .2 * np.cos(v * 2 * math.pi / .052))); pur = .5 + .5 * np.sin(v * 2 * math.pi / .011); h = np.where(np.abs(a) < .018, h, .25 * pur)
        elif kind == 'jacquard':
            m = (v % .150) / .150; z1 = np.abs(((u / .075) % 1) - .5) * 2; k1 = (np.abs(m - .5) < .30 * z1 + .02) & (np.abs(m - .5) > .30 * z1 - .10); dots = (np.abs(m - .97) < .055) & (((u / .025) % 1) < .5); c = L(c, c1, 1.0 * (k1 | dots) * (1 - ribs)); h = .5 + .5 * np.sin(v * 2 * math.pi / .012)
        else: h = .5 + .5 * np.sin(u * 2 * math.pi / .026)
        h = np.where(ribs > .5, rb, h); c = c * (.62 + .52 * h)[:, None]
        if open_: band = q.front & (np.abs(q.y) < .036); c = np.where(band[:, None], c0 * (.66 + .4 * (.5 + .5 * np.sin(v * 2 * math.pi / .010)))[:, None], c); btn = q.front & (np.hypot(q.y - .022, ((q.z + .02) % .098) - .049) < .0092); c = np.where(btn[:, None], lin('#5a3a22'), c)
        return finish(q, c, .0035 * h, .92, .16)
    return f


def jacket(hz, k, color='#2f6b57', panel='', kind='shell', hem=-.10, end=.53, lining='#e8b23a', baffle=.078):
    """Zipped jacket: shell = plain with a yoke, puffer = quilted (the bulges are geometry, see puff())."""
    c0 = lin(color); c1 = lin(panel or color)
    def f(Q, X, N):
        q = Cut(Q, hz, k); c = np.tile(c0, (q.n, 1)); v = np.where(q.sl, q.s / k, q.z)
        if panel: c = np.where(((q.z > .315 + .10 * np.abs(q.y)) & (q.on < .5) | (q.sl & (q.s / k < .06)))[:, None], c1, c)
        zipp = line(q.y, 0, .0062) * q.front; c = L(c, lin('#26282a'), zipp); c = L(c, lin('#cfcfc6'), line(q.y, 0, .0022) * q.front * (np.sin(q.z * 900) > 0)); pul = q.front & (np.abs(q.y - .004) < .006) & (np.abs(q.z - .415) < .016); c = np.where(pul[:, None], lin(lining), c); y2 = np.abs(q.y); pk = line((y2 - .108) - (q.z - .06) * .35, 0, .0042) * q.front * (q.z > .0) * (q.z < .135); c = L(c, c * .45, pk); sm = line(q.z, .315 + .10 * y2, .003) * (q.on < .5) if kind == 'shell' else 0 * q.z; cuffs = np.maximum(line(q.s / k, end - .035, .003) * q.sl, line(q.z, hem + .03, .003) * (q.on < .5)); c = L(c, c * .62, np.maximum(sm, cuffs)); h = -.0015 * (sm + pk + cuffs)
        if kind == 'puffer': b = np.abs(((v + .02) / baffle) % 1 - .5) * 2; se = step(.90, 1.0, b); c = c * (1 - .38 * se)[:, None]; h = h - .003 * se; r = .50
        else: r = .62
        return finish(q, c, h, r, .08)
    return f


def puff(p, V_, T, A, depth=.013, baffle=.078):
    """Bulges of a quilted jacket: pushes the fine surface out between the seams."""
    from kit_crowd_body import vnormals
    s = p.fig.s; v = np.where(A['on'] > .5, A['s'] / s, (A['P'][:, 2] - p.hz) / s); b = ((v + .02) / baffle) % 1; rim = np.where(A['on'] > .5, 1, step(.0, .012, np.abs(A['P'][:, 1]) / s + (A['P'][:, 0] < 0))); return V_ + vnormals(V_, T) * (depth * s * np.sqrt(np.clip(np.sin(b * math.pi), 0, 1)) * (.35 + .65 * rim) - .002)[:, None]


def jersey(hz, k, a='#1f7f8a', b='#f2ede0', c_='#e0562f', text='07', end=.20):
    """Cycling jersey: bold bands of our own team."""
    A, Bb, Cc = lin(a), lin(b), lin(c_); T_ = text_art(text, '#ffffff') if text else None
    def f(Q, X, N):
        q = Cut(Q, hz, k); d = q.z - .55 * np.abs(q.y); c = np.tile(A, (q.n, 1)); body = q.on < .5; c = np.where((body & (d < .115))[:, None], lin('#17313d'), c); c = np.where((body & (d > .115) & (d < .150))[:, None], Bb, c); c = np.where((body & (d > .150) & (d < .172))[:, None], Cc, c); sl = q.sl & (q.s / k > end - .055); c = np.where(sl[:, None], Bb, c); c = np.where((q.sl & (q.s / k > end - .030))[:, None], Cc, c); c = c if T_ is None else art_on(q, c, T_, 0, .335, .235, .088, q.front); c = L(c, lin('#15181a'), line(q.y, 0, .0032) * q.front * (q.z > .39)); return finish(q, c, 0, .62, .06)
    return f


def waistcoat(hz, k, color='#5b4a38', stripe='#8a745a', hem=-.02):
    c0 = lin(color)
    def f(Q, X, N):
        q = Cut(Q, hz, k); c = np.tile(c0, (q.n, 1)); back = q.x < -.01; c = L(c, lin(stripe), .5 * (np.sin(q.u / k * 2 * math.pi / .022) > .82)); c = np.where(back[:, None], c0 * .62, c); y2 = np.abs(q.y); btn = q.front & (np.hypot(q.y - .013, ((q.z - hem) % .075) - .036) < .0080) & (q.z < .30); po = line(q.z - .3 * (y2 - .09), .075, .006) * (y2 > .055) * (y2 < .125) * q.front; c = L(c, c * .5, po); c = np.where(btn[:, None], lin('#1c1512'), c); return finish(q, c, -.0015 * po, .85, .18)
    return f


def skirt(hz, k, color='#5a3b52', kind='plain', b='#d9b26a', length=-.62):
    c0 = lin(color)
    def f(Q, X, N):
        P = np.asarray(Q['P'], F32); z = (P[:, 2] - hz) / k; az = np.arctan2(P[:, 1], P[:, 0]); g = fbm(P, 90, 2, .5, 3); big = fbm(P, 7, 3, .55, 5); c = np.tile(c0, (len(P), 1)); u, v = az * .21, z
        if kind == 'floral': f1, _, r, _ = cells(np.stack([u, v, 0 * u], 1).astype(F32), .072, .8, 5); c = L(c, lin(b), 1.0 * (f1 < .0190)); c = L(c, lin('#f1e3c8'), 1.0 * (f1 < .0075)); f2, _, r, _ = cells(np.stack([u + .02, v, 0 * u], 1).astype(F32), .045, .8, 9); c = L(c, lin('#7f9a68'), 1.0 * ((f2 < .0080) & (f1 > .026)))
        elif kind == 'pleat': c = c * (.8 + .3 * (.5 + .5 * np.sin(az * 40)))[:, None]
        c = L(c, c * .65, line(z, length + .03, .003)); c = c * (.90 + .16 * g + .2 * (big - .5))[:, None]; return np.clip(c, .004, .85), g * .0004, np.full(len(P), .86, F32)
    return f


# ---------------------------------------------------------------------------------------------------- small parts
def plain(color, rough=.8, mottled=.15, coord=None):
    c0 = lin(color)
    def f(Q, X, N): P = np.asarray(Q['P'] if isinstance(Q, dict) else Q, F32); g = fbm(P, 80, 2, .5, 3); return np.clip(c0 * (1 - mottled / 2 + mottled * g)[:, None], .004, .9), g * .0003, np.full(len(P), rough, F32)
    return f


def shoe(a='#e9e4da', b='#c8452f', sole='#f3efe6', kind='sneaker'):
    A, Bb, S = lin(a), lin(b), lin(sole)
    def f(Q, X, N):
        P = np.asarray(Q, F32); x, y, z = P[:, 0], P[:, 1], P[:, 2]; g = fbm(P, 60, 2, .5, 2); c = np.tile(A, (len(P), 1)); h = 0 * x
        if kind == 'sneaker':
            c = L(c, Bb, 1.0 * ((np.abs((x - .055) + (z - .06) * .8) < .013) & (np.abs(y) > .022) & (z < .085))); c = L(c, Bb, 1.0 * (x < -.045)); tongue = (np.abs(y) < .024) & (x > .035) & (x < .135) & (z > .055); lace = tongue & (np.sin(x * 480) > .1); c = L(c, A * .55, 1.0 * tongue); c = L(c, lin('#f6f2ea'), 1.0 * lace); toe = (x > .165) & (z > .028); c = L(c, A * .8, 1.0 * toe); top = z < .031; c = np.where(top[:, None], S * (.86 + .14 * (z > .010))[:, None], c); c = L(c, S * .6, line(z, .031, .0024)); r = .6
        else: top = z < .017; c = np.where(top[:, None], lin('#17120f'), c); c = L(c, c * .6, line(x, .118, .003) * (z > .02)); r = .38
        c = c * (.82 + .3 * g)[:, None]; c = L(c, lin('#8b7a62'), .35 * step(.03, .0, z) * g); return np.clip(c, .004, .85), h + g * .0003, np.full(len(P), r, F32)
    return f


def skin(hexc, seed=1, hairy=0.0):
    c0 = lin(hexc)
    def f(Q, X, N): P = np.asarray(Q['P'] if isinstance(Q, dict) else Q, F32); g = fbm(P, 45, 3, .55, seed); c = c0 * (.92 + .18 * g)[:, None]; c = c * (1 - .16 * step(.45, .75, fbm(P, 110, 2, .5, seed + 2))[:, None] * np.array((0, .5, .6), F32)); return np.clip(c, .004, .85), g * .0005, np.full(len(P), .56, F32)
    return f


def hand_skin(hexc, H, seed=1):
    """Q: hand space (x towards the fingers, y towards the little finger, z back of the hand)."""
    c0 = lin(hexc)
    def f(Q, X, N):
        P = np.asarray(Q, F32); g = fbm(P, 70, 2, .5, seed); c = c0 * (.94 + .14 * g)[:, None]; palm = step(.002, -.008, P[:, 2]) * step(.0, .02, P[:, 0]); c = L(c, c * np.array((1.12, .93, .90), F32), palm); red = np.zeros(len(P), F32); nail = np.zeros(len(P), bool)
        for i in range(4):
            p, D, lat = H.chain(i, H.ang[i])
            for j in (0, 1, 2): red = np.maximum(red, np.exp(-((P - p[j].astype(F32)) ** 2).sum(1) / .008 ** 2) * (.55 if j else .7))
            t = p[3] - D[2] * .0075 + np.cross(D[2], lat) * .0075; nail |= (((P - t.astype(F32)) ** 2).sum(1) < .0062 ** 2)
        c = L(c, c * np.array((1.05, .76, .70), F32), red); c = np.where(nail[:, None], c * np.array((1.12, .98, .95), F32) + .03, c); return np.clip(c, .004, .85), g * .0004, np.full(len(P), .55, F32)
    return f
