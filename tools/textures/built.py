"""Man-made surfaces and bark: cobble, stonewall, planks, bark, rooftile, plaster, metal. Every stone, board and tile is laid out
as its own piece (own outline, tilt, colour) on a numpy height field."""
import math
import numpy as np
from scipy import ndimage as ndi
import texkit as tk
from texkit import Canvas, F, lin, mix, smooth, sat, norm01, ramp
from mineral import prof1d, look, flakes, crust


# ---------------------------------------------------------------- pieces: irregular rounded quads
class Pieces:
    """Rasterises convex quads (corners counter-clockwise, metres). Per pixel: d = distance inside the outline (< 0 outside),
    id = owning piece, lx / ly = coordinates relative to the piece centre."""
    def __init__(s, cv, quads, corner=.012, wobble=None, reach=.03):
        n = cv.n; s.d = np.full((n, n), -reach, F); s.id = np.zeros((n, n), np.int32); s.lx = np.zeros((n, n), F); s.ly = np.zeros((n, n), F); k = 1 / corner; s.n = len(quads)
        for i, Q in enumerate(quads):
            Q = np.asarray(Q, float); c = Q.mean(0); R = np.abs(Q - c).max() + reach; ix, X, Y = cv.stamp(c[0], c[1], R); acc = 0
            for a, b in zip(Q - c, np.roll(Q, -1, 0) - c):
                t = b - a; m = np.array([-t[1], t[0]]) / np.hypot(*t); acc = acc + np.exp(np.clip(-k * ((X - F(a[0])) * F(m[0]) + (Y - F(a[1])) * F(m[1])), -60, 60))
            d = -np.log(acc) / k + (corner * .55 if len(Q) else 0)
            if wobble is not None: d = d + wobble[ix]
            w = d > s.d[ix]; s.d[ix] = np.where(w, d, s.d[ix]); s.id[ix] = np.where(w, i, s.id[ix]); s.lx[ix] = np.where(w, X, s.lx[ix]); s.ly[ix] = np.where(w, Y, s.ly[ix])

    def rand(s, seed, lo=0.0, hi=1.0): return (np.random.default_rng(seed).uniform(lo, hi, s.n).astype(F))[s.id]
    def color(s, seed, palette, vary=.08):
        r = np.random.default_rng(seed); c = np.array([lin(h) for h in palette])[r.integers(0, len(palette), s.n)] * np.exp(r.normal(size=(s.n, 1)) * vary); return c.astype(F)[s.id]


def rows(rng, size, heights, wmin, wmax, gap, jitter, lean=.0):
    """Courses of quads. heights: list summing to size; returns the quads. Joints never line up with the course below."""
    quads, y = [], 0.0; last = np.array([])
    for h in heights:
        for _ in range(60):
            m = max(2, int(round(size / rng.uniform(wmin, wmax)))); w = rng.uniform(wmin, wmax, m); w = w / w.sum() * size
            x = np.cumsum(w) + rng.random() * size
            if len(last) == 0 or np.abs((x[:, None] - last[None] + size / 2) % size - size / 2).min() > min(wmin * .16, .03): break
        last = x % size
        for x1, ww in zip(x, w):
            x0 = x1 - ww; g = gap / 2; j = lambda: rng.uniform(-jitter, jitter); s = rng.normal() * lean * h
            quads.append([(x0 + g + j() * .8, y + g + j()), (x1 - g + j() * .8, y + g + j()), (x1 - g + j() * .8 + s, y + h - g + j()), (x0 + g + j() * .8 + s, y + h - g + j())])
        y += h
    return quads


def roll(part, *maps):
    """Moves the pattern up by a part of the tile, so that the picture ends inside a course or board and not in a joint."""
    k = int(round(part * maps[0].shape[0])); return [np.roll(m, k, 0) for m in maps]


def dome(d, r):
    """Rounded edge profile: 0 at the outline, 1 from r metres inwards (quarter circle)."""
    t = np.clip(d / r, 0, 1); return np.sqrt(np.maximum(1 - (1 - t) ** 2, 0)).astype(F)


# ---------------------------------------------------------------- cobble: Istanbul granite setts ("arnavut kaldirimi")
def cobble(draft=False, compose=False):
    size = tk.LIB['cobble'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 101); rng = np.random.default_rng(101)
    h = rng.uniform(.112, .152, 15); h = h / h.sum() * size; quads = rows(rng, size, h, .092, .182, .015, .0085, .07)
    wav = cv.spectral(1, 2.8, 1, 5) * .009; quads = [[(x, y + float(wav[int((1 - y / size) * N) % N, int(x / size * N) % N])) for x, y in q] for q in quads]
    P = Pieces(cv, quads, .018, cv.band(2, .055) * F(.0026) + cv.band(3, .020) * F(.0008)); d, inside = P.d, smooth(-.0004, .0012, P.d); r = lambda k, a=0., b=1.: P.rand(k, a, b)
    # worn setts: a crowned top, split faces that wheels have rounded off, chipped rims, small pits
    rim = r(4, .020, .044); top = dome(d, rim) * r(5, .016, .024) + (1 - np.clip(1 - d / .070, 0, 1) ** 2) * r(6, .003, .009) + (P.lx * r(7, -1, 1) + P.ly * r(8, -1, 1)) * .070 + r(9, -.0050, .0050)
    top = top + cv.band(10, .060) * .0015 + cv.band(11, .024) * .0006; near = smooth(.030, .004, d) * inside; low = top - .0048 - .003 * near; top = cv.chisel(top, flakes(cv, 300, (.010, .036), (.012, .050), (.07, .24), 102, 0, near, tilt=.2), (cv.band(12, .018) * F(.0011), cv.band(13, .018) * F(.0011)))
    top = cv.chisel(top, flakes(cv, 190, (.025, .080), (.025, .085), (.02, .055), 103, .4, inside, tilt=.04, steep=(.10, .28), side=(.08, .28)), (cv.band(14, .025) * F(.0018), cv.band(18, .025) * F(.0018)))
    top = cv.erode(np.maximum(top, low), 19, .022, .0022, steps=6, soft=.0030, keep=.55); pits = np.clip(-cv.spectral(28, .9, 90, 400) - 1.45, 0, 2) * (.35 + .9 * r(29)); top = top - pits * .0010
    # joints: sand with grit, washed out in the middle, moss where it stays damp
    _, eg, ig = cv.worley(cv.jitter_points(230, 230, 15, 1.0), k=2); rg = np.random.default_rng(14).random(230 * 230).astype(F)[ig]; grit = np.sqrt(np.clip(eg / .003, 0, 1)) * (.4 + .6 * rg) * smooth(.35, .75, rg + .25 * cv.spectral(30, 2, 6, 40))
    sand = -.0050 + cv.spectral(16, 2.2, 5, 60) * .0020 + grit * .0024 + smooth(-.014, .004, d) * .0022; H = np.where(d > 0, np.maximum(top, sand * .6), sand); H = mix(sand, H, inside)
    m_ = cv.spectral(17, 2.0, 3, 40) + .45 * cv.spectral(31, 1.4, 40, 300); moss = smooth(.55, 1.55, m_) * smooth(.0060, -.001, H - .002) * (d < .014); H = H + moss * (.0020 + .0012 * cv.spectral(32, 1.2, 60, 330)); ao = cv.ao(H, .055, 14, 9) * .60 + cv.ao(H, .016, 10, 5) * .40
    # colour: granite greys close to each other, one stone in eight brownish or blue-black; salt-and-pepper grain
    pal = ['#7e7b75', '#87827a', '#77746f', '#8d877d', '#7c776f', '#7d7d7b', '#847c72', '#807d78']; c = P.color(20, pal, .055); odd = r(33); c = mix(c, P.color(34, ['#85796b', '#6f6f6f', '#91887b', '#7b7066'], .05), (odd < .13).astype(F))
    g1 = cv.spectral(21, .45, 170, 480); g2 = cv.spectral(22, 1.0, 50, 260); g3 = cv.spectral(24, .5, 130, 420); coarse = .55 + .9 * r(35); c = c * np.exp((g1 * .070 + g2 * .060) * coarse + cv.band(23, .060) * .045 + r(36, -.05, .05))[..., None]
    c = mix(c, lin('#3f3d3b'), smooth(1.35, 2.2, g1 + .3 * g2) * .60 * sat(coarse)); c = mix(c, lin('#bdb7ac'), smooth(1.45, 2.4, g3 - .3 * g2) * .55 * sat(coarse)); c = mix(c, c * (lin('#8f7f6e') / lin('#827c74')), smooth(.4, 2.2, cv.spectral(37, 1.8, 8, 90)) * .50)
    worn = smooth(.30, .98, dome(d, rim * 1.7)) * smooth(-1.4, .8, cv.cavity(H, .030)); edge = np.clip(cv.cavity(H, .007), -3, 3); c = mix(c * np.array([.70, .67, .63], F), c * 1.07, worn) * np.exp(np.minimum(edge, 0) * .06 + np.maximum(edge, 0) * .025)[..., None]
    js = ramp(rg * 1.5 - .6 + cv.spectral(25, 1.6, 8, 90) * .5, [(-1.4, '#4a4136'), (0, '#665b4c'), (1.4, '#8a7e6c')]) * (.60 + .40 * sat(eg / .002))[..., None]
    c = mix(js, c, inside * smooth(-.0005, .0040, H - sand)); c = mix(c, ramp(cv.spectral(26, 1.4, 20, 200), [(-2, '#3c4226'), (0, '#535a34'), (2, '#717749')]), moss * .82)
    dust = smooth(.0085, .0015, H - sand) * inside * (.35 + .35 * sat(.5 + .4 * cv.spectral(38, 1.8, 6, 60))); c = mix(c, lin('#6e6456'), dust); wet = smooth(-.4, 1.1, cv.spectral(27, 2.2, 3, 12))
    rough = mix(np.full((N, N), 1.0, F), .84 - .26 * worn - .08 * worn * wet + .04 * g2, inside * (1 - dust)); H, c, rough, ao = roll(h[0] * .5 / size, H, c, rough, ao); tk.finish('cobble', cv, H, c, sat(rough), ao=ao, cavity=.75, sharpen=.2, evenness=(.10, .6))


# ---------------------------------------------------------------- stonewall: rough masonry in lime mortar, V up
def stonewall(draft=False, compose=False):
    size = tk.LIB['stonewall'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 111); rng = np.random.default_rng(114)
    h = np.array([.27, .20, .31, .17, .25, .22, .33, .25]); h = h / h.sum() * size; quads = []
    for q in rows(rng, size, h, .22, .52, .022, .013, .05):                                                   # some blocks are two smaller stones on top of each other
        q = np.array(q)
        if q[2, 1] - q[1, 1] > .20 and rng.random() < .30 and q[1, 0] - q[0, 0] < .36: t = rng.uniform(.42, .60); a, b = q[0] + (q[3] - q[0]) * t, q[1] + (q[2] - q[1]) * (t + rng.normal() * .05); g = np.array([0, .010]); quads += [np.array([q[0], q[1], b - g, a - g]), np.array([a + g, b + g, q[2], q[3]])]
        else: quads.append(q)
    P = Pieces(cv, quads, .022, cv.band(2, .08) * F(.0042) + cv.band(3, .026) * F(.0014) + cv.band(4, .010) * F(.0005), .04); d = P.d; r = lambda k, a=0., b=1.: P.rand(k, a, b); inside = smooth(-.0004, .0014, d)
    # split faces: hammered flat, broken along the rims, then worn by the weather; chips show the warmer, paler inside of the stone
    rim = r(14, .016, .038); top = dome(d, rim) * .021 + np.clip(d, 0, .10) * .070 + (P.lx * r(15, -1, 1) + P.ly * r(16, -1, 1)) * .040 + r(17, -.006, .007) + cv.spectral(5, 2.5, 5, 40) * .0032; low = top - .0100; ids = np.zeros((N, N), np.int32); hew = r(8)
    w1, w2 = (cv.band(9, .030) * F(.0026), cv.band(10, .030) * F(.0026)), (cv.band(12, .014) * F(.0011), cv.band(13, .014) * F(.0011)); near = smooth(.050, .006, d) * inside
    cv.chisel(top, flakes(cv, 250, (.035, .150), (.030, .140), (.05, .16), 112, 0, inside * (.25 + .75 * hew), steep=(.20, .60), tilt=.06, side=(.15, .60)), w1); cv.chisel(top, flakes(cv, 520, (.012, .046), (.014, .060), (.12, .36), 113, 0, sat(near + .10 * inside), tilt=.15), w2, ids)
    top = cv.erode(np.maximum(top, low), 40, .030, .0036, steps=8, soft=.0035, keep=.42); top = cv.at(top, *cv.warp(.0016, .030, 41, 2)); fresh = cv.blur((ids > 0).astype(F), .0022) * inside
    pits = np.clip(-cv.spectral(18, 1.1, 60, 330) - 1.3, 0, 2) * r(19, .1, 1.3); top = top + cv.spectral(20, 1.8, 24, 300) * .0009 - pits * .0022
    # lime mortar: slumped, sandy, with chinking stones pressed in
    mort = .0005 + cv.spectral(21, 2.2, 5, 40) * .0026 + cv.spectral(22, 1.2, 60, 380) * .0007 + smooth(-.02, 0, d) * .0030; ch = np.zeros((N, N), F); cid = np.zeros((N, N), np.int32); k = 0
    for _ in range(9000):
        a, b = rng.random(2) * size; rr = rng.uniform(.007, .020); i, j = int((1 - b / size) * N) % N, int(a / size * N) % N
        if d[i, j] > -rr * .22 or k > 230: continue
        k += 1; ix, X, Y = cv.stamp(a, b, rr * 1.7); th = rng.random() * 3.14; x, y = X * math.cos(th) + Y * math.sin(th), -X * math.sin(th) + Y * math.cos(th); e = rng.uniform(1.0, 1.7); q = (np.abs(x / e) ** 2.6 + np.abs(y) ** 2.6) ** (1 / 2.6) * math.sqrt(e) / rr; z = np.sqrt(np.maximum(1 - q ** 2.5, 0)) * rr * .55; m = z > ch[ix]; ch[ix] = np.where(m, z, ch[ix]); cid[ix] = np.where(m, k, cid[ix])
    H = np.where(d > 0, np.maximum(top, mort * .8), mort); H = mix(mort, H, inside); base = mort + ch * (d < .001); H = np.maximum(H, base); cm = smooth(.0004, .002, ch) * (H <= base + 1e-6)
    ao = cv.ao(H, .10, 14, 9) * .6 + cv.ao(H, .025, 10, 6) * .4; cav = np.clip(cv.cavity(H, .02), -3, 3); st = inside * smooth(-.0005, .003, H - mort)
    c = P.color(30, ['#b0a591', '#a89d8a', '#b8ad98', '#a19785', '#aea189', '#bdb29d', '#9c9385', '#aca08d', '#b1a48b'], .045); odd = r(31); c = mix(c, P.color(35, ['#928a7f', '#c0b5a0', '#a89780'], .04), (odd < .16).astype(F)); l = lum3(c); c = c * ((l / l.mean()) ** F(-.45))[..., None]; edge = np.clip(cv.cavity(H, .007), -3, 3)          # stones close in brightness: single pale ones would draw a pattern over the wall
    tone = cv.spectral(32, 1.8, 8, 300) * .075 + cav * .050 + edge * .035 + cv.spectral(33, .8, 100, 400) * .045; c = c * np.exp(tone)[..., None]; c = mix(c, c * (lin('#c4b295') / lin('#a99f8d')), sat(fresh * .55 + smooth(.4, 2, edge) * .25)); hue = cv.spectral(34, 1.9, 5, 160) + r(36, -.55, .55)
    c = mix(c, c * (lin('#b79a72') / lin('#a89c88')), smooth(.3, 2.4, hue) * .42); c = mix(c, c * (lin('#9a9a92') / lin('#a89c88')), smooth(.3, 2.4, -hue) * .40); c = mix(c, c * .72, sat(pits) * .55)
    m = ramp(cv.spectral(36, 1.5, 12, 300) + .5 * cav, [(-2.2, '#827769'), (-.4, '#9f9484'), (1.6, '#bab0a0')]); c = mix(m, c, st); cc = np.array([lin(h) for h in ('#9d907c', '#857b6e', '#b5a78f', '#957b6a', '#8c8a84')])[cid % 5]; c = mix(c, cc * np.exp(tone * .6)[..., None], cm * .9)
    # damp and lichen
    damp = smooth(.5, 2.1, cv.spectral(37, 1.9, 2, 60, ay=1.8)); c = mix(c, c * np.array([.70, .70, .67], F), damp * .45); L1, k1 = crust(cv, 60, .075, .10); L2, k2 = crust(cv, 64, .030, .045); L3, k3 = crust(cv, 68, .022, .012); on = st * smooth(-1.2, .8, cv.spectral(39, 2, 3, 12))
    c = mix(c, ramp(k1, [(0, '#8e8a7b'), (1, '#6f6c61')]), L1 * on * .55); c = mix(c, ramp(k2, [(0, '#a9ab98'), (1, '#c3c4b3')]), L2 * on * .70); c = mix(c, ramp(k3, [(0, '#a8874a'), (1, '#c09c58')]), L3 * on * .60)
    rough = sat(.93 + .07 * (1 - st) - .06 * smooth(.5, 2, cav)); H, c, rough, ao = roll(h[0] * .5 / size, H, c, rough, ao); tk.finish('stonewall', cv, H, c, rough, ao=ao, cavity=.62, sharpen=.2, evenness=(.10, .6))


# ---------------------------------------------------------------- planks: weathered boards along U
def planks(draft=False, compose=False):
    size = tk.LIB['planks'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 121); rng = np.random.default_rng(121); nb = 6; pi2 = 2 * math.pi
    w = rng.uniform(.30, .365, nb); w = w / w.sum() * size; top_ = np.cumsum(w); mid = top_ - w / 2; b = np.searchsorted(top_, cv.y[:, 0], 'left').clip(0, nb - 1)[:, None].repeat(N, 1)
    B = lambda a: np.asarray(a, F)[b]; R = lambda k, a=0., c=1.: B(np.random.default_rng(k).uniform(a, c, nb)); y = cv.y - B(mid); hb = B(w) / 2; fetch = lambda im: cv.at(im, cv.u + R(2), cv.v + R(3))          # every board looks at its own piece of the noise
    # growth rings: a flat cut through a trunk whose heart lies under (cathedral arches) or beside (straight grain) the board; knots push the rings apart
    n1, n2 = fetch(cv.spectral(4, 2.4, 2, 12, ax=3.0)), fetch(cv.spectral(5, 2.0, 8, 110, ax=7)); an = (cv.u - R(9)) * F(pi2); heart = B(np.array([.02, -.22, .05, .30, -.03, .13]))
    Y = y + heart + n1 * .0080 + np.sin(an) * R(7, -.016, .016); Z = R(8, .020, .070) + (1 - np.cos(an)) * R(10, .008, .040); rad = np.hypot(Y, Z) + n2 * .0010; split = np.zeros((N, N), F); knot, kd, kq = np.zeros((N, N), F), np.full((N, N), 9, F), np.full((N, N), 9, F)
    for i in range(nb):
        for _ in range((1, 3, 1, 2, 3, 2)[i]):
            kx, ky, r = rng.random() * size, rng.uniform(-.36, .36) * w[i], .006 + .017 * rng.random() ** 1.5; ix, X, Y2 = cv.stamp(kx, mid[i] + ky, .30); on = b[ix] == i; e = rng.uniform(.55, .95); q = np.hypot(X * e, Y2 + X * rng.uniform(-.2, .2)) + n2[ix] * .0011; side = np.sign(Y2 + 1e-9 + float(heart[ix].mean()) * .2)
            rad[ix] += np.where(on, r * 1.55 * np.exp(-(np.hypot(X * e * .62, Y2) / (r * 2.2)) ** 2) * side, 0); kk = np.where(on, 1 - smooth(r * .90, r * 1.10, q), 0); knot[ix] = np.maximum(knot[ix], kk); kd[ix] = np.where(kk > 0, q, kd[ix]); kq[ix] = np.where(on, np.minimum(kq[ix], q / r), kq[ix])
            for a_ in rng.uniform(0, pi2, rng.integers(0, 4)):          # knots split from the middle outwards
                star = np.abs(Y2 * math.cos(a_) - X * math.sin(a_)) + (X * math.cos(a_) + Y2 * math.sin(a_) < 0) * 9.; split[ix] = np.maximum(split[ix], np.where(on, (1 - smooth(.0003, .0011, star + q * .06)) * (q < r * .95), 0))
    ph = rad / R(11, .0046, .0082); fr = ph - np.floor(ph); late = smooth(.25, .90, fr) * (1 - smooth(.91, 1.0, fr)); late = late * np.clip(.75 + .35 * fetch(cv.spectral(28, 1.6, 3, 40, ax=6)), .1, 1.25); late = mix(late, .5 + .5 * np.sin(kd / .0024 * pi2), knot)
    f1, f2, st = fetch(cv.spectral(12, .7, 70, 500, ax=30)), fetch(cv.spectral(13, 1.2, 16, 260, ax=20)), fetch(cv.spectral(25, 1.7, 5, 140, ax=9))
    # drying cracks follow the grain: traced along the rings, thin, tapered at both ends
    m = 1024; gx, gy = cv.grad(cv.blur(rad, .004)); gx, gy = tk.resize(gx, m), tk.resize(gy, m); bs = b[::N // m, ::N // m]; lines = []
    for i in range(nb):
        for _ in range(int(rng.integers(9, 15))):
            L = .04 + .62 * rng.random() ** 2.2; x0, y0 = rng.random() * size, mid[i] + rng.uniform(-.47, .47) * w[i]; h = rng.uniform(.0004, .0008) + .0009 * L * rng.random(); P, k, s_ = [], max(4, int(L / .012)), 0.0
            for j in range(k + 1):
                P.append((x0, y0, h * (math.sin(math.pi * (j + .3) / (k + .6)) ** .6))); r_, c_ = int((1 - y0 / size) * m) % m, int(x0 / size * m) % m
                if bs[r_, c_] != i: break
                s_ = .75 * s_ + .25 * float(np.clip(-gx[r_, c_] / (abs(gy[r_, c_]) + 1e-3) * np.sign(gy[r_, c_] + 1e-9), -.4, .4)); x0 += L / k; y0 += L / k * s_
            if len(P) > 3: lines.append(np.array(P))
    D, W = cv.polylines(lines, .006); D = D + f2 * .00014; check = np.maximum((1 - smooth(W * .55, W * 1.25 + .0003, D)) * (W > 0), split * .8)
    # sawn edges, slightly worn, with narrow gaps; two boards are butted
    g = R(16, .0018, .0030); d = hb - np.abs(y) - g + fetch(cv.spectral(17, 2, 6, 60)) * .0004 - smooth(1.7, 2.8, fetch(cv.spectral(18, 1.6, 10, 80, ax=5))) * .0045; seam = B(np.array([9, .62, 9, 9, 1.47, 9])); end = np.where(seam < 8, np.abs((cv.x - seam + size / 2) % size - size / 2), 9.).astype(F); d = np.minimum(d, end - .0016 + n2 * .0004); inside = smooth(-.0004, .0009, d)
    H = dome(d, R(19, .004, .008)) * .0034 + (1 - (y / hb) ** 2) * R(20, -.0012, .0020) + R(21, -.0016, .0016) + y * R(22, -.010, .010) + late * .00060 + f1 * .00016 + f2 * .00030 + st * .00012 - check * .0030 - knot * .0006; H = mix(np.full((N, N), -.0085, F) + cv.spectral(23, 2, 8, 80) * .0006, H, inside)
    nail, rust = np.zeros((N, N), F), np.zeros((N, N), F)
    for i in range(nb):
        xs = [.25, .75, 1.25, 1.75] if float(seam[int((1 - mid[i] / size) * N), 0]) > 8 else [float(seam[int((1 - mid[i] / size) * N), 0]) + q for q in (-.035, .035, .52, 1.0, 1.48)]
        for jx in xs:
            for s_ in (-1, 1):
                a, c = (jx + rng.normal() * .006) % size, mid[i] + s_ * w[i] * .31 + rng.normal() * .007; r = rng.uniform(.0040, .0054); ix, X, Y2 = cv.stamp(a, c, .10); q = np.hypot(X, Y2); on = inside[ix]; hd = (1 - smooth(r * .84, r * 1.06, q)) * on; nail[ix] = np.maximum(nail[ix], hd); H[ix] = H[ix] - np.exp(-(q / (r * 1.8)) ** 2) * .0012 * (1 - hd) + hd * (.0006 + .0009 * np.sqrt(np.maximum(1 - (q / r) ** 2, 0)))
                rust[ix] = np.maximum(rust[ix], np.exp(-(np.hypot(X * rng.uniform(.12, .30), Y2) / (r * 1.5)) ** 2) * rng.uniform(.3, 1))
    ao = cv.ao(H, .030, 14, 8) * .55 + cv.ao(H, .010, 8, 5) * .45
    # colour: brown wood under a grey, streaky weather skin; every board has weathered differently
    pal = ['#a58863', '#8f7558', '#ad9470', '#866f56', '#9d8564', '#977c5c']; c = np.array([lin(h) for h in pal])[np.random.default_rng(24).permutation(nb)].astype(F)[b] * np.exp(f1 * .12 + f2 * .11 + st * .08 + n1 * .04)[..., None]; c = mix(c, c * (lin('#6f4c31') / lin('#a58863')), late * .60)
    grey = smooth(-1.1, 1.3, st * .55 + fetch(cv.spectral(29, 2.0, 2, 12, ax=2.5)) * .65 + R(26, -.9, .9)); l = lum3(c); c = mix(c, l[..., None] * (lin('#a59d90') / tk.lum(lin('#a59d90')[None])[0]) * 1.06, .10 + grey * .62)
    halo = np.exp(-np.maximum(kq - 1, 0) * 1.1) * (1 - knot); c = mix(c, c * lin('#8a5a38') / lin('#a58863'), halo * .55); c = mix(c, ramp(kq + n2 * .05, [(0, '#5a3b25'), (.45, '#7d5637'), (.80, '#64422a'), (.93, '#2f1e13'), (1.1, '#3a2618')]) * (.78 + .45 * late[..., None]), knot * .88)
    c = mix(c, lin('#2a2018'), check * .85); c = mix(c, c * .62, smooth(.010, .0, d) * .50 + np.exp(-end / .012) * .3); c = mix(c, c * lin('#744a30') / lin('#a08060'), rust * .60 * inside); c = mix(c, np.array([.055, .046, .040], F), nail * .85)
    c = c * (1 - .16 * smooth(.4, 2.2, cv.spectral(27, 1.7, 3, 90, ax=6) * .85 + st * .40))[..., None]; c = mix(lin('#2a2119'), c, inside); rough = sat(.92 + .07 * grey - .10 * late * (1 - grey) - .35 * nail + .03 * f1)
    H, c, rough, ao = roll(w[0] * .45 / size, H, c, rough, ao); tk.finish('planks', cv, H, c, rough, ao=ao, cavity=.60, sharpen=.35, evenness=(.14, .45), hlo=1.8)


def lum3(c): return (c[..., 0] * .2126 + c[..., 1] * .7152 + c[..., 2] * .0722).astype(F)


# ---------------------------------------------------------------- bark: old fir or pine, V up
def bark(draft=False, compose=False):
    size = tk.LIB['bark'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 131)
    # long vertical plates: deep, wide fissures where the border runs up the trunk, thin cracks where it runs across
    u, v = cv.u + cv.spectral(1, 2.4, 4, 20, ay=2.0) * F(.0115 / size), cv.v + cv.spectral(2, 2.2, 3, 14) * F(.020 / size); p1 = cv.jitter_points(13, 3, 4, .85, brick=True); _, e1, i1 = cv.worley(p1, u, v, 5, 1.0, 4.4); r1 = cells(i1, 9, len(p1)); big = ndi.maximum(e1, i1, np.arange(len(p1))).astype(F)[i1]          # half width of the plate, so that small ones are not swallowed
    gx, gy = cv.grad(cv.blur(e1, .004)); up = np.abs(gx) / (np.hypot(gx, gy) + 1e-6); up = cv.blur(up, .006); wf = np.clip(1 + .50 * cv.band(7, .12, ay=2.5), .35, 2.0) * (.25 + 1.15 * smooth(.35, .85, up)) * smooth(.004, .026, big)
    def lines(seed, lo, hi, ay):
        """Distance to the lines where a stretched noise changes sign: splits that wander up the trunk."""
        n = cv.spectral(seed, 2.0, lo, hi, ay=ay); gx, gy = cv.grad(n); g = np.hypot(gx, gy); return np.abs(n) / np.maximum(g, .45 * float(g.mean()))
    e2 = lines(3, 12, 40, 5.0); d1 = e1 / np.maximum(wf, .12) + cv.band(23, .010, ay=2) * F(.0010); d2 = e2 / np.clip(1 + .7 * cv.band(8, .06), .25, 2.2); t = np.clip((d1 - .0012) / .026, 0, 1); body = (.45 * t + .55 * np.sqrt(np.maximum(1 - (1 - t) ** 2, 0))) * smooth(0, .10, t); sub = dome(d2 - .0004, .0060)
    # the plates are piles of thin scales: tilted flakes that step down towards the fissures
    u3, v3 = cv.warp(.004, .04, 11, 2); h3, e3, i3 = cv.facets(cv.jitter_points(34, 26, 12, 1.0), .20, .0011, .0009, 13, u3, v3, 4, 1.0, 1.35); r3 = cells(i3, 14, 34 * 26); fibre = cv.spectral(15, 1.2, 24, 300, ay=8)
    H = body * .0150 + (r1 - .5) * .0030 + sub * .0022 * (.35 + .65 * body) + h3 * (.35 + .65 * body) + cv.spectral(16, 2.4, 3, 30, ay=3) * .0014; H = cv.at(H, *cv.warp(.0010, .020, 17, 2)); H = cv.erode(H, 18, .020, .0026, 8, soft=.0010, keep=.4)
    fis = smooth(.0075, .0010, H - float(np.quantile(H, .02))); H = H + fibre * (.00020 + .00055 * fis) + cv.spectral(20, 1.5, 40, 400) * .00022
    ao = (cv.ao(H, .045, 14, 9) * .60 + cv.ao(H, .010, 10, 6) * .40) ** .85; cav = np.clip(cv.cavity(H, .012), -3, 3); edge = np.clip(cv.cavity(H, .0030), -3, 3)
    # colour: grey-brown weathered faces, red-brown fresh breaks and flanks, dark fissures; a breath of grey-green lichen
    tone = (r1 - .5) * .7 + (r3 - .5) * .8 + edge * .34 + cav * .25 + fibre * .22 + cv.spectral(21, 1.7, 4, 200, ay=2.5) * .50; c = ramp(tone, [(-2.6, '#46382f'), (-1.2, '#5f4e41'), (0, '#786656'), (1.1, '#92816f'), (2.5, '#b0a191')])
    warm = sat(smooth(.7, 1.7, (r3 - .5) * 2.2 + cv.band(22, .08) * .55) * .5 + smooth(.95, .40, body) * .9); c = mix(c, c * (lin('#8a5c42') / lin('#83705f')), warm * .60); c = mix(c, c * (lin('#878683') / lin('#83705f')), smooth(.1, 1.6, cv.spectral(24, 1.9, 2, 30)) * .50 * (1 - warm))
    c = mix(c, c * .62, smooth(.70, .20, body) * .8); c = mix(c, lin('#443125') * np.exp(fibre * .20)[..., None], fis * .80); lic = smooth(.7, 2.0, cv.spectral(25, 1.7, 3, 160) + edge * .20) * smooth(.4, .9, body); c = mix(c, lin('#a3a693') * np.exp(cv.spectral(26, 1, 60, 400) * .08)[..., None], lic * .42)
    rough = sat(.95 + .05 * fis - .05 * smooth(.5, 2, edge)); tk.finish('bark', cv, H, c, rough, ao=ao, cavity=.60, sharpen=.2, evenness=(.14, .55), nstrength=.85)


def cells(ids, seed, m): return np.random.default_rng(seed).random(m).astype(F)[ids]


# ---------------------------------------------------------------- rooftile: alaturka barrel tiles, V runs up the roof
def rooftile(draft=False, compose=False):
    size = tk.LIB['rooftile'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 141); C, Rn = 8, 6; pw, pl = size / C, size / Rn; g = np.random.default_rng(141); X, Y = cv.x, cv.y
    H = np.full((N, N), -.12, F); tid = np.zeros((N, N), np.int32); tx, ty = np.zeros((N, N), F), np.zeros((N, N), F); kind = np.zeros((N, N), F); tab = {k: g.normal(size=(2, Rn, C)).astype(F) for k in ('dx', 'dy', 'rot', 'z', 'w')}; wob = cv.band(1, .05) * F(.0011)
    for kd in (0, 1):                                                                             # 0 = channels (hollow side up), 1 = covers
        off = 0.0 if kd == 0 else .5
        for oc in (-1, 0, 1):
            for orow in (0, -1):
                ci = np.floor(X / pw - off).astype(int) + oc + (0 if oc or True else 0); ri = np.floor(Y / pl).astype(int) + orow; c_, r_ = ci % C, ri % Rn; T = {k: v[kd][r_, c_] for k, v in tab.items()}
                y = Y - ri * pl + T['dy'] * .006 + wob; x = X - (ci + off + .5) * pw + T['dx'] * .0028 + (y - .2) * T['rot'] * .012; L = .405; t = y / L                 # y = 0 at the lower (free) end
                hw = (.0925 - .017 * t + T['w'] * .0010) if kd else (.080 + .014 * t); q = x / hw; ok = (np.abs(q) < 1) & (y > 0) & (y < L); arc = np.sqrt(np.maximum(1 - q * q, 0)); lift = .021 * (1 - y / pl) + T['z'] * .0014
                z = (.010 + .066 * arc + lift) if kd else (.004 - .052 * arc + lift); edge = np.minimum(y, .012) / .012; z = z - (1 - np.sqrt(np.maximum(1 - (1 - edge) ** 2, 0))) * .004                    # soft lip at the free end
                m = ok & (z > H); H = np.where(m, z, H).astype(F); tid = np.where(m, kd * C * Rn + r_ * C + c_, tid); tx = np.where(m, x / hw, tx).astype(F); ty = np.where(m, y, ty).astype(F); kind = np.where(m, kd, kind).astype(F)
    H = np.maximum(H, -.075); nt = 2 * C * Rn; rt = lambda k, a=0., b=1.: np.random.default_rng(k).uniform(a, b, nt).astype(F)[tid]; cu, cv2 = cv.u + rt(2), cv.v + rt(3); F_ = lambda im: cv.at(im, cu, cv2)
    # hand-made clay: drag marks along the tile, small lumps, chipped lips, pores
    drag = F_(cv.spectral(4, 1.3, 14, 220, ay=9)); lum_ = F_(cv.spectral(5, 2.2, 10, 70)); fine = F_(cv.spectral(6, 1.0, 80, 420)); chip = smooth(1.0, 1.7, F_(cv.band(7, .022, 1.5)) + .35 * F_(cv.band(8, .009))) * smooth(.022, .003, ty) * smooth(-.4, .6, rt(9, -1, 1)); pore = np.clip(-F_(cv.spectral(10, .9, 90, 380)) - 1.7, 0, 2)
    H0 = H.copy(); H = H + drag * .00050 + lum_ * .00090 + fine * .00022 - chip * .0052 - pore * .0010; ao = cv.ao(H, .10, 14, 10) * .60 + cv.ao(H, .022, 10, 6) * .40; ao = ao ** .85
    pal = ['#b5623e', '#bd6c47', '#aa5838', '#a35236', '#c27751', '#b2694a', '#974e35', '#b96744', '#c4835f', '#a65d41', '#b4643f', '#ad5b3b']; r = np.random.default_rng(11); base = (np.array([lin(h) for h in pal])[r.integers(0, len(pal), nt)] * np.exp(r.normal(size=(nt, 1)) * .07)).astype(F)[tid]
    c = base * np.exp(drag * .055 + lum_ * .055 + fine * .05)[..., None]; fire = smooth(.2, 1.8, F_(cv.spectral(12, 2.0, 3, 24)) + rt(13, -.6, .6)); c = mix(c, c * (lin('#8a4a35') / lin('#b9603a')), fire * .55); c = mix(c, c * (lin('#d9a27c') / lin('#b9603a')), smooth(.8, 2.3, F_(cv.spectral(14, 1.8, 5, 60))) * .34)
    m = np.bincount(tid.ravel(), lum3(c).ravel(), nt) / np.maximum(np.bincount(tid.ravel(), minlength=nt), 1); m[m == 0] = m[m > 0].mean()
    for kd in (0, 1): k_ = slice(kd * C * Rn, (kd + 1) * C * Rn); q = m[k_] / np.median(m[k_]); m[k_] = np.clip(q, .86, 1.13) / q                                        # no single pale or dark tile that the eye could follow
    c = c * m.astype(F)[tid][..., None]; c = mix(c, lin('#d18a5f'), chip * .75); c = mix(c, c * .6, sat(pore) * .6)
    # age: a dark film of soot and algae where water stays, crusts of lichen on the crowns, soft moss in the channels
    crown = kind * smooth(.80, .1, np.abs(tx)); wet = (1 - kind) * .60 + smooth(.18, .40, ty) * .45 * kind + .7 * (1 - ao); film = smooth(-.5, 2.1, cv.spectral(15, 1.7, 5, 200) * .8 + 1.5 * wet - .55 + rt(22, -.35, .35)); c = mix(c, c * .35 + lin('#54483c') * .65, film * .62)
    L1, k1 = crust(cv, 60, .060, .10); L2, k2 = crust(cv, 64, .028, .060); L3, k3 = crust(cv, 68, .020, .012); on = smooth(-1.3, .9, cv.spectral(18, 2, 3, 12)) * (.35 + .65 * crown); fz = np.exp(cv.spectral(23, 1.0, 60, 400) * .08)[..., None]
    c = mix(c, ramp(k1, [(0, '#8b7a69'), (1, '#6c645a')]) * fz, L1 * on * .50); c = mix(c, ramp(k2, [(0, '#a7a48f'), (1, '#c4c2ae')]) * fz, L2 * on * .70); c = mix(c, ramp(k3, [(0, '#b08a45'), (1, '#c8a25a')]) * fz, L3 * on * .70)
    ms = smooth(1.15, 2.85, cv.spectral(19, 1.9, 6, 200) * .85 + (1 - ao) * 3.2 - .95 * kind - .25 * crown + .2); H = H + cv.blur(ms, .0016) * .0030 * (1 + .16 * cv.spectral(20, 1.2, 60, 380)); c = mix(c, ramp(cv.spectral(21, 1.3, 30, 300), [(-2, '#44452a'), (0, '#5b5d38'), (2, '#777a4e')]), ms * .78); c = mix(c, lin('#a08670'), .12)
    rough = sat(.93 + .05 * (1 - kind) - .10 * smooth(0, 1.6, drag) * kind + .05 * ms); H, c, rough, ao = roll(.42 / Rn, H, c, rough, ao)
    tk.finish('rooftile', cv, H, c, rough, ao=ao, cavity=.60, sharpen=.2, evenness=(.14, .5, .8))


# ---------------------------------------------------------------- plaster: near-white lime render, tintable, V up
def plaster(draft=False, compose=False):
    size = tk.LIB['plaster'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 151); rng = np.random.default_rng(151)
    # brushed and floated by hand: overlapping arcs of the trowel, brush marks inside them, a soft uneven wall behind
    sw = np.zeros((N, N), F); st_ = np.zeros((N, N), F); P = cv.jitter_points(8, 11, 1, 1.0) * size; order = rng.permutation(len(P)); bris = cv.spectral(2, 1.0, 60, 330, ax=7); wo = cv.band(3, .09) * F(.004)
    for i in order:
        a, b = P[i]; L, W_ = rng.uniform(.16, .30), rng.uniform(.045, .085); th = rng.choice([.55, 2.35, .15, 2.9]) + rng.normal() * .35; bend = rng.uniform(-1.6, 1.6); ix, X, Y = cv.stamp(a, b, L * 1.15); x, y = X * math.cos(th) + Y * math.sin(th), -X * math.sin(th) + Y * math.cos(th); y = y - bend * x * x + wo[ix]
        m = smooth(L, L * .72, np.abs(x)) * smooth(W_, W_ * .80, np.abs(y)); ridge = np.exp(-((np.abs(y) - W_ * .93) / .0045) ** 2) * smooth(L * 1.02, L * .6, np.abs(x)); sw[ix] = sw[ix] * (1 - m) + m * (rng.uniform(-.0011, .0011) + y / W_ * rng.uniform(-.0009, .0009)) + ridge * .00085 * rng.uniform(.2, 1); st_[ix] = st_[ix] * (1 - m) + m * np.sin(y * 900 + rng.random() * 6 + 1.5 * bris[ix]) * rng.uniform(.2, 1)
    trow = tk.ustd(sw); sand = cv.spectral(6, .8, 110, 420); H = sw + st_ * .00013 + cv.spectral(7, 3, 2, 10) * .0030 + cv.spectral(4, 2.0, 8, 60) * .0007 + sand * .00022
    # hairline cracks: short straight runs with kinks, a fork here and there, fading out at the ends
    lines = []
    def grow(x, y, th, L, w, forks):
        n = max(5, int(L / .022)); P = [(x, y, w * .3)]; t0 = th
        for i in range(n):
            th = t0 + (th - t0) * .55 + rng.normal() * (.62 if rng.random() < .3 else .16); x += math.cos(th) * L / n; y += math.sin(th) * L / n; f = (i + 1) / n; P.append((x, y, w * min(1, 4 * f + .3) * (1 - f) ** .6))
            if forks and .15 < f < .7 and rng.random() < 2.2 / n: forks -= 1; grow(x, y, th + rng.choice([-1, 1]) * rng.uniform(.7, 1.2), L * rng.uniform(.18, .38), w * .6, 0)
        lines.append(np.array(P))
    for a, b, th in ((.22, .12, 1.3), (1.30, .25, 2.0), (.62, 1.02, .35), (1.72, 1.22, 1.75), (.30, 1.50, -.4), (1.12, 1.62, .9), (1.02, .60, 2.7), (1.88, .55, 1.2)): grow(a + rng.normal() * .06, b + rng.normal() * .06, th + rng.normal() * .15, rng.uniform(.25, .62), rng.uniform(.5, 1.0), 2)
    D, W = cv.polylines(lines, .010); crack = (1 - smooth(.0003, .0003 + .0017 * np.maximum(W, .15), D)) * smooth(.0, .4, W); halo = np.exp(-D / .004) * W
    # few small spalls down to the undercoat
    B = np.zeros((N, N), F); pts = np.vstack([L[len(L) // 2, :2] for L in lines[::3]] + [cv.jitter_points(3, 4, 16, 1.0) * size]); crumb = cv.spectral(8, 2.3, size / .05, size / .006)
    for a, b in pts: r = .006 + .026 * rng.random() ** 2.4; e = rng.uniform(.7, 1.4); ix, X, Y = cv.stamp(a, b, r * 2.4); B[ix] = np.maximum(B[ix], np.exp(-(X * X * e + Y * Y / e) / (r * r) * 1.1))
    sp = smooth(.50, .60, B + crumb * .15 * smooth(.02, .3, B))
    H = H - crack * .0016 - sp * .0032 + sp * cv.spectral(10, 1.5, 50, 380) * .0006; ao = cv.ao(H, .030, 12, 8) * .5 + cv.ao(H, .010, 8, 5) * .5; cav = np.clip(cv.cavity(H, .02), -3, 3)
    c = ramp(cv.spectral(11, 1.7, 4, 120) * .55 + trow * .30 + st_ * .10 + sand * .16 + cav * .22, [(-2.4, '#d5cdbf'), (-.8, '#e3ddd2'), (.6, '#ebe7de'), (2.4, '#f0ede7')])
    # damp blooms with a darker rim, faint run-off, grime in the cracks
    b1 = cv.spectral(12, 2.4, 3, 40); rim = np.exp(-((b1 - .95) / .10) ** 2) * .55 + smooth(.8, 1.6, b1) * .45; c = mix(c, c * (lin('#c9b48f') / lin('#ebe7de')), rim * .42); run = smooth(.5, 2.2, cv.spectral(13, 1.5, 14, 160, ay=14)) * smooth(-.2, 1.2, cv.spectral(14, 2, 2, 8)); c = mix(c, c * (lin('#b9ad9a') / lin('#ebe7de')), run * .38)
    c = mix(c, lin('#cbbfa9') * np.exp(cv.spectral(15, 1.3, 40, 380) * .07)[..., None], sp * .8); c = mix(c, lin('#9c9182'), crack * .62); c = mix(c, c * .90, halo * .6)
    rough = sat(.94 + .05 * sp - .05 * smooth(0, 1.8, trow)); tk.finish('plaster', cv, H, c, rough, ao=ao, cavity=.55, sharpen=.15, evenness=(.10, .6))


# ---------------------------------------------------------------- metal: painted steel, near-white, tintable
def metal(draft=False, compose=False):
    size = tk.LIB['metal'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 161); rng = np.random.default_rng(161)
    peel = cv.spectral(1, 1.2, 70, 230); dents = np.zeros((N, N), F); H = cv.spectral(2, 3, 2, 8) * .00030 + peel * .000022
    for a, b, r in zip(rng.random(16), rng.random(16), rng.uniform(.010, .040, 16)): ix, X, Y = cv.stamp(a, b, r * 2.6); q = np.hypot(X, Y * rng.uniform(.7, 1.4)) / r; dents[ix] += (-np.exp(-q * q) + .25 * np.exp(-((q - 1.5) / .5) ** 2)) * r * .016
    def strokes(k, L0, L1, w0, w1, spread, seed):
        g = np.random.default_rng(seed); out = []; hubs = g.random((9, 2)); th0 = g.uniform(-.7, .7, 9)
        for _ in range(k): h = g.integers(9); c = hubs[h] + g.normal(size=2) * spread if g.random() < .7 else g.random(2); th = th0[h] + g.normal() * .30 if g.random() < .8 else g.uniform(0, 3.14); L = g.uniform(L0, L1) * (.4 + g.random()); t = np.linspace(-.5, .5, 7); bend = g.normal() * .10; out.append(np.column_stack([c[0] + L * (t * math.cos(th) - bend * t * t * math.sin(th)), c[1] + L * (t * math.sin(th) + bend * t * t * math.cos(th)), g.uniform(w0, w1) * np.sqrt(np.sin(np.linspace(.12, 3.02, 7)))]))
        return out
    d1, w1 = cv.polylines(strokes(420, .03, .22, .25, 1.0, .10, 5), .0016); fine = (1 - smooth(.0001, .00075, d1)) * w1; d2, w2 = cv.polylines(strokes(38, .05, .24, .35, 1.0, .13, 6), .0040); deep = 1 - smooth(.0006, .0013, d2 / np.maximum(w2, .05) + cv.band(7, .006) * .00025); deep *= w2 > .05
    # chips: around each stone hit the paint has come off, with a crumbling outline
    # hits come in groups: one bigger flake with a trail of small ones, most groups lie on a deep scratch; a few single nicks in between
    P, R = [], []; path = strokes(38, .05, .24, .35, 1.0, .13, 6)
    mid = np.array([p[3, :2] / size for p in path]) % 1; pick = [0]   # farthest-point choice, so that the groups do not line up in columns when tiled
    while len(pick) < 7: d = np.abs(mid[:, None] - mid[pick][None]); pick.append(int(np.argmax(np.hypot(*np.moveaxis(np.minimum(d, 1 - d), -1, 0)).min(1))))
    for g in pick:
        c = mid[g]; ax = path[g][5, :2] - path[g][1, :2]; ax = ax / (np.hypot(*ax) + 1e-9); n = int(rng.integers(3, 9)); t = rng.normal(size=n) * .045; s = rng.normal(size=n) * .012
        P.append(c[None]); R.append([rng.uniform(.0045, .0105)]); P.append(c + np.column_stack([t * ax[0] - s * ax[1], t * ax[1] + s * ax[0]])); R.append(.0026 + .0030 * rng.random(n) ** 2)
    P = np.vstack(P + [rng.random((9, 2))]) % 1; R = np.r_[np.concatenate(R), .0026 + .0018 * rng.random(9)]; B = np.zeros((N, N), F); crumb = cv.spectral(10, 1.8, 40, 330)
    for (a, b), r in zip(P, R): th = rng.random() * 3.14; e = rng.uniform(1, 1.9); ix, X, Y = cv.stamp(a, b, r * 4.5); x, y = X * math.cos(th) + Y * math.sin(th), -X * math.sin(th) + Y * math.cos(th); B[ix] = np.maximum(B[ix], np.exp(-((x / e) ** 2 + y * y) / (2 * r * r)))
    chip = smooth(.50, .58, B + crumb * .10 * smooth(.02, .3, B))
    bare = np.maximum(chip, deep); core = smooth(.35, .95, cv.blur(bare, .0011)); H = H + dents - bare * .00042 - fine * .00005; rim = sat(cv.blur(bare, .0009) * 2 * (1 - bare)); rst = smooth(.0, 1.6, cv.spectral(10, 1.6, 8, 160)) * bare; ao = 1 - (1 - cv.ao(H, .012, 10, 6)) * .8
    grime = smooth(.2, 2.8, cv.spectral(11, 1.7, 3, 200) * .7 + cv.spectral(16, 1.5, 9, 160, ay=9) * .7); c = ramp(cv.spectral(12, 1.5, 3, 200) * .32 + peel * .14, [(-2, '#d2d5d7'), (0, '#dcdee0'), (2, '#e6e7e8')]); c = mix(c, c * (lin('#b3ab9e') / lin('#dcdee0')), grime * .26); c = mix(c, c * 1.05, rim * .8); c = mix(c, lin('#b7bbbf'), fine * .60)
    steel = ramp(cv.spectral(13, 1.2, 20, 300), [(-2, '#8d9093'), (0, '#a3a6a8'), (2, '#bbbdbf')]); c = mix(c, lin('#c2bfb7'), bare); c = mix(c, steel, core); c = mix(c, ramp(cv.spectral(14, 1.3, 30, 380), [(-2, '#7a5641'), (0, '#966c50'), (2, '#b18763')]), rst * .50)
    rough = sat(.66 + .06 * peel * .5 + .16 * grime + .22 * fine + core * .12 + .28 * rst - .05 * smooth(0, 2, cv.spectral(15, 1.8, 3, 20))); tk.finish('metal', cv, H, c, rough, ao=ao, cavity=.35, sharpen=.15, evenness=(.10, .6), nstrength=1.6)
