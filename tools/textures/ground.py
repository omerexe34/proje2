"""Loose ground: soil, forestfloor, grass, tuffsoil, gravel. Real geometry (stones, needles, leaves, blades) scattered on a
periodic height field, rendered from above with patch.py, then graded and packed with texkit.finish()."""
import math
import numpy as np
from scipy.spatial import cKDTree
import texkit as tk
from texkit import Canvas, F, lin, mix, smooth, sat, norm01, ramp
import patch as pt
from patch import NK, Patch, rot_xyz, tilt_to


# ---------------------------------------------------------------- shared helpers
RENDER_ONLY = False                       # build.py --render: stop after the Blender passes are cached
class Rendered(Exception): pass


def cached(tag, compose, build):
    """Renders the passes, or reuses the ones from the last run when only composing."""
    if compose:
        try: return pt.load(tag)
        except FileNotFoundError: pass
    out = build(); pt.save(tag, out)
    if RENDER_ONLY: raise Rendered(tag)
    return out


def pick(rng, colors, k, spread=.12):
    """k random colours (linear) from a palette, with a little value variation."""
    c = np.array([lin(h) for h in colors])[rng.integers(0, len(colors), k)]; return (c * np.exp(rng.normal(size=(k, 1)) * spread)).astype(F)


def place(size, rng, k, density=None):
    """k random points (x, y) in the tile; density: optional periodic image of relative probabilities."""
    out = np.zeros((0, 2)); n = 0 if density is None else density.shape[0]; top = 1 if density is None else density.max()
    while len(out) < k:
        q = rng.random((k * 2, 2)) * size
        if density is not None: q = q[density[((1 - q[:, 1] / size) * n).astype(int) % n, (q[:, 0] / size * n).astype(int) % n] > rng.random(len(q)) * top]
        out = np.concatenate([out, q])
    return out[:k]


def spread(size, rng, k, density=None, tries=12, radii=None):
    """k evenly spread random points (best candidate, wrapped), so single stones do not clump into a recognisable blob."""
    out = place(size, rng, 1, density)
    while len(out) < k:
        m = min(max(1, len(out) // 6), k - len(out)); c = place(size, rng, m * tries, density).reshape(m, tries, 2)
        d = cKDTree(out % size, boxsize=size).query(c.reshape(-1, 2) % size)[0].reshape(m, tries); out = np.concatenate([out, c[np.arange(m), d.argmax(1)]])
    return out


def up(rng, k, tilt):
    """Random unit vectors within a cone-ish distribution around +z."""
    return tk.nrm(np.column_stack([rng.normal(size=(k, 2)) * tilt, np.ones(k)])).astype(float)


def stone_mat(name, P, dust=1.0, dust_h=.0085, grain=(60, 260), bump=.0035, light=1.25, dark=.66, speck=.5, mask=(1, 0, 0)):
    """Stone with mottling and pores; the mask fades to black where dust from the ground covers it (low parts)."""
    g = NK(name); a = g.attr('loc'); c = g.attr('col'); n = g.noise(a, grain[0], 6, .62); sp = g.noise(a, grain[1], 3, .6)
    c = g.mix(g.scale(c, dark), g.scale(c, light), g.rng(n, .3, .7)); c = g.mix(c, g.scale(c, speck), g.rng(sp, .56, .7, 0, .6))
    z = g.new('ShaderNodeSeparateXYZ'); g.put(z.inputs[0], g.new('ShaderNodeNewGeometry').outputs['Position']); rel = g.math('SUBTRACT', z.outputs[2], g.attr('gz', 'Fac'))
    d = g.math('ADD', rel, g.math('MULTIPLY', g.math('SUBTRACT', n, .5), dust_h * 1.9)); cover = g.rng(d, dust_h * .05, dust_h, 1, .22 * dust)
    return g.finish(c, g.bump(g.math('ADD', n, g.math('MULTIPLY', sp, .4)), bump), g.mix(mask, (0, 0, 0), cover))


def stones(P, G, name, T, xy, s, sink, palette, seed, tilt=.25, mat=None, vary=.14, **kw):
    k = len(s); r = np.random.default_rng(seed); z = P.height_at(xy, G)
    P.scatter(name, T, dict(t=r.integers(0, len(T), k), p=np.column_stack([xy, z - s * sink]), s=s, R=rot_xyz(r.normal(size=k) * tilt, r.normal(size=k) * tilt, r.random(k) * 6.283),
                            col=pick(r, palette, k, vary), gz=z), mat or stone_mat(name, P, **kw))


def plain(name, mask, dark=.6, scale=90, aux=None):
    """Simple mottled material coloured by the per-instance attribute `col`."""
    g = NK(name); c = g.attr('col'); return g.finish(g.mix(c, g.scale(c, dark), g.rng(g.noise(g.attr('loc'), scale, 2), .4, .7)), None, mask, aux)


def needle_tubes(width=.07, segs=5):
    b = np.linspace(-1, 1, 7); r = np.array([.35, .8, 1, 1, .95, .8, .3]) * width
    return [pt.tube(np.stack([b, c * (1 - b ** 2), np.zeros(7)], 1), r, segs) for c in (.06, .14, -.12, .22)]


def twig(rng, bends=4, rad=.03, wob=.05, segs=7, stubs=(2, 6)):
    """Dry twig of half-length about 1 along x: slightly crooked, tapered, with knots, stubs and side shoots."""
    n = 16; x = np.linspace(-1, 1, n); y = np.interp(x, np.linspace(-1, 1, bends), rng.normal(size=bends) * wob) + rng.normal(size=n) * rad * .22; z = np.interp(x, np.linspace(-1, 1, 4), np.abs(rng.normal(size=4)) * .03)
    r = rad * (1.1 - .75 * (x + 1) / 2) * (1 + .3 * (rng.random(n) < .22)); V, f = pt.tube(np.stack([x, y, z], 1), r, segs)
    for _ in range(rng.integers(*stubs)):
        i = rng.integers(2, n - 2); a = rng.choice([-1, 1]) * rng.uniform(.45, .95); L = rng.uniform(.05, .16) if rng.random() < .5 else rng.uniform(.25, .6); b = np.array([x[i], y[i], z[i]]); t = np.linspace(0, 1, 6)[:, None]
        c = b + t * L * np.array([math.cos(a), math.sin(a), .10]) + t ** 2 * L * np.array([.12, -.15 * np.sign(a), -.05]); V2, f2 = pt.tube(c, r[i] * np.linspace(.62, .22, 6), 5); f = f + [q + len(V) for q in f2]; V = np.vstack([V, V2])
    q = [a for a in f if a.shape[1] == 4]; t = [a for a in f if a.shape[1] == 3]; return V, [np.vstack(q), np.vstack(t)]


def leaf(rng, kind='beech', nu=15, nv=7, curl=.35):
    """Fallen leaf of half-length 1 along x, slightly cupped and curled. Per-vertex `lu` (along) and `lv` (across, -1..1)."""
    u = np.linspace(0, 1, nu); w = {'beech': np.sin(np.pi * u ** .82) ** .8 * .56, 'long': np.sin(np.pi * u ** .9) ** .9 * .30, 'round': np.sin(np.pi * u ** .7) ** .55 * .78}[kind]
    w = w * (1 + .035 * np.sin(u * 40 + rng.random() * 6)); v = np.linspace(-1, 1, nv); U, Vv = np.meshgrid(u, v, indexing='ij'); c1, c2, c3 = rng.normal(size=3) * curl
    X = U * 2 - 1; Y = Vv * w[:, None] + .10 * c3 * np.sin(U * 3); fold = .16 + .12 * rng.random()
    Z = np.abs(Vv) ** 1.3 * w[:, None] * (fold + .3 * c1 * np.sin(U * 4 + c2)) + .22 * c2 * (U - .4) ** 2 * 2 + .03 * np.sin(U * 21 + np.abs(Vv) * 5) * np.abs(Vv)
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing='ij'); a = (i * nv + j).ravel(); f = np.stack([a, a + nv, a + nv + 1, a + 1], 1); V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    st = pt.tube(np.stack([np.linspace(-1.35, -.98, 5), np.linspace(.05 * c1, 0, 5), np.full(5, .02)], 1), .022, 4, False)
    lu, lv = np.concatenate([U.ravel(), np.zeros(len(st[0]))]), np.concatenate([Vv.ravel(), np.zeros(len(st[0]))]); return np.vstack([V, st[0]]), [np.vstack([f, st[1][0] + len(V)])], dict(lu=lu, lv=lv)


def leaf_mat(name, mask, veins=9):
    """Uses lu / lv for the midrib and side veins; brown patches from noise."""
    g = NK(name); c = g.attr('col'); lu, lv = g.attr('lu', 'Fac'), g.math('ABSOLUTE', g.attr('lv', 'Fac')); n = g.noise(g.attr('loc'), 45, 4)
    s = g.math('SINE', g.math('MULTIPLY', g.math('SUBTRACT', lu, g.math('MULTIPLY', lv, .10)), veins * 6.283)); side = g.rng(s, .72, .98); mid = g.rng(lv, .03, .10, 1, 0)
    c = g.mix(c, g.scale(c, .52), g.rng(n, .46, .72)); c = g.mix(c, g.scale(c, 1.35), g.math('MAXIMUM', mid, g.math('MULTIPLY', side, .45))); c = g.mix(c, g.scale(c, .7), g.rng(lv, .8, 1.0))
    return g.finish(c, g.bump(g.math('MULTIPLY', side, -1.0), .0006), mask)


# ---------------------------------------------------------------- soil: packed trail dirt
def collars(cv, xy, r, sink, reach=.6, top=.24):
    """Ground that is pushed up around embedded stones."""
    out = np.zeros((cv.n, cv.n), F)
    for (x, y), r0, sk in zip(xy, r, sink):
        ix, X, Y = cv.stamp(x, y, r0 * (1 + 2.6 * reach)); q = np.hypot(X, Y) / r0; out[ix] = np.maximum(out[ix], r0 * (.04 + top * sk) * np.exp(-(np.maximum(q - .85, 0) / reach) ** 2))
    return out


def power(rng, k, r0, r1, a, fuzz=.3):
    """k stone radii, largest first: many small ones from r0 on, few large ones up to about r1."""
    return np.sort(np.minimum(r0 * (1 - rng.random(k)) ** (-1 / a), r1 * (1 - fuzz * rng.random(k))))[::-1]


def soil(draft=False, compose=False):
    size = tk.LIB['soil'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 11)
    # hard-packed ground with shallow dents, broken open in places where crumbs, clods and small stones lie
    a = cv.band(31, .42, 2.6) * .75 + cv.spectral(32, 1.7, 6, 130) * .55; b = cv.band(33, .20, 2.4) * .8 + cv.spectral(34, 1.6, 10, 160) * .5
    crust = smooth(-.30, -.05, a); sheet = smooth(.45, .65, b) * smooth(.0, .3, a); H = cv.spectral(1, 3.0, 2, 7) * .0062 + crust * .0040 + sheet * .0026 + cv.spectral(2, 2.5, 8, 60) * (.0030 - .0014 * crust)
    H = cv.at(H, *cv.warp(.004, .06, 35, 2)); H = cv.erode(H, 36, .060, .011, 9, soft=.004, keep=.5); crust = cv.erode(crust, 36, .060, .011, 9, soft=.004, keep=.5); worn = cv.blur(1 - crust, .010)
    u, v = cv.warp(.030, .40, 10, 2); _, e1, _ = cv.worley(cv.jitter_points(7, 7, 107, .95), u, v); crack = (1 - smooth(.0004, .0034, e1 * np.clip(1 + .6 * cv.band(12, .06), .4, 3))) * smooth(.4, 1.5, cv.spectral(13, 2.4, 2, 9)) * crust
    detail = cv.spectral(3, 1.4, 50, 330) * (.00034 + .00055 * worn) - crack * .0040          # added after the render, at full resolution

    def build():
        P = Patch(size, N, 12 if draft else 6, margin=.12, ao=None, seed=11); rng = np.random.default_rng(11); low = tk.resize(worn, 512)
        ks = 2100; s = power(rng, ks, .0046, .046, 1.55, .35); kb = int((s > .016).sum()); lag = np.exp(1.2 * tk.resize(cv.spectral(8, 2, 3, 14), 512)) * (.3 + low); sink = .10 + .42 * rng.random(ks)
        xy = np.concatenate([spread(size, rng, kb, .4 + low, tries=4), place(size, rng, ks - kb, lag)]); G = H + collars(cv, xy, s, sink); g = NK('soil'); P.ground(G, g.finish((0, 0, 0), None, (0, 0, 0), aux=(1, 1, 1)), n=512 if draft else 768)   # black = premultiplied edges
        T = [pt.stone(i, 4, 10, 15, flat=.72, elong=1.1 + .1 * i, rough=.055) for i in range(8)] + [pt.pebble(i + 20, 3, .72, 1.1 + .12 * i, .2) for i in range(3)]; Ts = [pt.stone(i, 3, 10, 11, flat=.8, elong=1.1 + .1 * i, rough=.07) for i in range(6)]
        grey = ['#877c6c', '#978b78', '#756b5f', '#8b7d67', '#a29581', '#6d6458', '#80705a', '#917e65']; stones(P, G, 'stones', T, xy, s, sink, grey, 1, grain=(85, 280), bump=.0038, light=1.18, dark=.72, dust=1.0, dust_h=.011)
        # clods and crumbs of the ground itself
        dirt = ['#7e6047', '#947354', '#6c513b', '#a18262', '#5f4735']; k = 1500; stones(P, G, 'clods', Ts, place(size, rng, k, np.exp(3.2 * low - 1.0)), power(rng, k, .0050, .020, 2.2), .22, dirt, 2, .7, dust=.35, dust_h=.004, grain=(130, 420), bump=.0050, light=1.15, dark=.75)
        k = 12000; Tc = [pt.stone(i, 2, 9, 12, flat=.85) for i in range(6)]; stones(P, G, 'crumbs', Tc, place(size, rng, k, np.exp(3.2 * low - 1.7 + .5 * tk.resize(cv.spectral(21, 2.0, 5, 40), 512))), .0018 + .0042 * rng.random(k) ** 2.4, .15, dirt, 3, .9, dust=0)
        # a few dry needles, twigs and bits of leaf
        k = 210; xy = place(size, rng, k, np.exp(tk.resize(cv.spectral(22, 3, 4, 14), 256) * 1.1)); TN = needle_tubes(.085)
        P.scatter('needles', TN, dict(t=rng.integers(0, len(TN), k), p=np.column_stack([xy, P.height_at(xy, G) + .0014]), s=.012 + .010 * rng.random(k), R=tilt_to(up(rng, k, .1), rng.random(k) * 6.283),
                                      col=pick(rng, ['#9c6f3f', '#ad8350', '#7a4d2a', '#bb9966'], k, .15)), plain('needle', (0, 1, 0)))
        k = 12; xy = spread(size, rng, k); TW = [twig(rng) for _ in range(5)]
        P.scatter('twigs', TW, dict(t=rng.integers(0, 5, k), p=np.column_stack([xy, P.height_at(xy, G) + .0025]), s=.025 + .045 * rng.random(k), R=tilt_to(up(rng, k, .06), rng.random(k) * 6.283),
                                    col=pick(rng, ['#6f5237', '#8a6c4a', '#59422f', '#9a8060'], k, .15)), plain('twig', (0, 1, 0)))
        k = 7; xy = spread(size, rng, k); TL = [leaf(rng, 'beech') for _ in range(4)]
        P.scatter('leaves', TL, dict(t=rng.integers(0, 4, k), p=np.column_stack([xy, P.height_at(xy, G) + .002]), s=.018 + .010 * rng.random(k), R=tilt_to(up(rng, k, .12), rng.random(k) * 6.283),
                                     col=pick(rng, ['#8f6a42', '#9a7748', '#7f5a38'], k, .1)), leaf_mat('leaf', (0, 1, 0)))
        return P.render('soil')

    o = cached('soil', compose, build); st, nd, is_soil = (sat(a) for a in (o['mask'][..., 0], o['mask'][..., 1], o['aux'][..., 0]))
    h = o['h'] + detail * is_soil; nm = tk.blend_normals(o['nor'], tk.flatten(cv.normal(detail), 1) * is_soil[..., None] + np.array([0, 0, 1], F) * (1 - is_soil[..., None]))
    ao = cv.ao(h, .05, 14, 9); cav = np.clip(cv.cavity(cv.blur(h, .001), .022), -2.5, 2.5); edge = np.clip(cv.cavity(H, .008), -3, 3)
    # dirt colour: dusty and pale where trodden dry, darker and richer where broken open or damp, with mineral grit
    _, eg, idg = cv.worley(cv.jitter_points(330, 330, 33, 1.0), k=2); grit = np.random.default_rng(5).normal(size=330 * 330).astype(F)[idg] * smooth(0, .0016, eg)
    tone = (crust - .6) * .34 + sheet * .12 + edge * .20 + cav * .30 + grit * (.10 + .22 * worn) + cv.spectral(30, 2.0, 4, 200) * .30 + cv.spectral(37, 2.4, 2, 7) * .24
    c = ramp(tone, [(-2.6, '#44321f'), (-1.2, '#614934'), (.0, '#7d6148'), (1.2, '#977a5d'), (2.6, '#b19474')]); hue = cv.spectral(38, 2.2, 2, 20)
    c = mix(c, c * (lin('#8a6040') / lin('#7e6349')), smooth(.1, 2.0, hue) * .34); c = mix(c, c * (lin('#7a6750') / lin('#7e6349')), smooth(.2, 2.0, -hue) * .34); c = mix(c, lin('#3a2a1f'), sat(crack) * .6)
    dirt = sat(1 - is_soil - st - nd); col = o['col'] * (1 - .75 * dirt / np.maximum(1 - is_soil, .02))[..., None] + c * (is_soil + .75 * dirt)[..., None]
    rough = sat(.90 + .10 * worn - st * .14 + crack * .05); tk.finish('soil', cv, h, col, rough, normal=nm, ao=ao, cavity=.62, sharpen=.2, evenness=(.10, .6, .85))


def prism(path, radii):
    """Three-sided tapered needle, cheap enough for tens of thousands."""
    return pt.tube(path, radii, 3, False)


def sprig(rng, n=22, L=.30, dense=1.0):
    """Shed fir branchlet along x (half-length 1): stem plus two flat rows of needles and a few on top. attr `gre` = 1 on needles."""
    x = np.linspace(-1, 1, 10); b = rng.normal() * .12; y = b * (1 - x ** 2); stem = pt.tube(np.stack([x, y, np.full(10, .03)], 1), .028 * np.linspace(1, .5, 10), 5, False); V, f, k = [stem[0]], [stem[1][0]], len(stem[0]); g = [np.zeros(k)]
    for side in (-1, 1, 0):
        for t in np.linspace(-.86, 1.0, n if side else n // 2):
            if rng.random() > dense: continue
            a = side * math.radians(62 - 26 * max(t, 0) + rng.normal() * 7) + (rng.normal() * .5 if side == 0 else 0); l = L * (1 - .35 * max(t, 0) ** 2) * rng.uniform(.8, 1.1) * (.8 if side == 0 else 1); d = np.array([math.cos(a), math.sin(a), 0]); p = np.array([t, b * (1 - t ** 2), .03 + .03 * (side == 0)])
            q = np.array([0, .5, 1.0])[:, None]; P = p + d * l * q + np.array([0, 0, 1.0]) * (.05 * np.sin(q * 3) - .07 * q ** 2 + (.12 * q if side == 0 else 0)); v, ff = prism(P, np.array([.020, .026, .006])); V.append(v); f.append(ff[0] + k); g.append(np.ones(len(v))); k += len(v)
    return np.vstack(V), [np.vstack(f)], dict(gre=np.concatenate(g))


def tuft(rng, blades=7, width=.10, lean=.75, droop=.35, segs=3, curve=.0):
    """Little star of blades growing up and outwards, height about 1 (moss, grass clumps). attr `tip` runs 0..1 along the blade."""
    V, f, tip, k = [], [], [], 0; t = np.linspace(0, 1, segs + 1)
    for i in range(blades):
        a = i * 6.283 / blades + rng.normal() * .35; l = rng.uniform(.7, 1.1); o = lean * rng.uniform(.5, 1.2); r = l * (np.sin(t * o * 1.2) * .9 + t ** 2 * .1); z = l * (np.cos(o * .5) * t - droop * t ** 2 * o); d = np.array([math.cos(a), math.sin(a)]); s = np.array([-d[1], d[0]]); sw = curve * rng.normal() * t ** 2
        c = np.stack([d[0] * r + s[0] * sw, d[1] * r + s[1] * sw, z], 1); w = (width * l * (1 - t ** 1.8) + width * .04)[:, None] * np.append(s, 0)
        V.append(np.stack([c - w, c + w + np.array([0, 0, .25 * width])], 1).reshape(-1, 3)); j = np.arange(segs) * 2 + k; f.append(np.stack([j, j + 1, j + 3, j + 2], 1)); tip.append(np.repeat(t, 2)); k += 2 * (segs + 1)
    return np.vstack(V), [np.vstack(f)], dict(tip=np.concatenate(tip))


def tip_mat(name, mask, base=.45, tip=1.25, hue=None):
    """Blades: dark at the root, bright at the tip."""
    g = NK(name); c = g.attr('col'); t = g.attr('tip', 'Fac'); a = g.scale(c, base); b = g.scale(c, tip); b = g.mix(b, hue, g.rng(t, .55, 1.0, 0, .55)) if hue else b
    return g.finish(g.mix(a, b, g.rng(t, 0, .85)), None, mask)


def forestfloor(draft=False, compose=False):
    size = tk.LIB['forestfloor'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 21)
    lo = cv.spectral(1, 3.0, 3, 12); mid = cv.spectral(2, 2.4, 10, 80)
    m0 = .85 * cv.spectral(3, 2.0, 2, 14) + .70 * cv.spectral(4, 1.5, 12, 120); moss = smooth(.15, 2.3, m0); bump = cv.spectral(5, 2.0, 16, 60)          # moss thins out into the litter, no closed islands
    H = lo * .007 + mid * .0030 + moss * (.014 + .0050 * bump) + smooth(.3, 1.2, m0) * .003

    def build():
        P = Patch(size, N, 10 if draft else 4, margin=.10, ao=.045, seed=21); rng = np.random.default_rng(21); z = lambda xy: P.height_at(xy, H)
        P.ground(H, NK('humus').finish((0, 0, 0), None, (0, 0, 0), aux=(1, 1, 1)), n=512)
        bare = tk.resize(np.exp(-moss * 2.0 + .35 * cv.spectral(8, 2.6, 4, 20)), 256); flow = cv.spectral(9, 3, 2, 8)
        # needles, in three layers: old grey-brown ones below, fresh rusty ones on top
        b = np.array([-1, -.35, .35, 1.0]); TN = [prism(np.stack([b, c * (1 - b ** 2), np.zeros(4)], 1), np.array([.05, .115, .11, .03])) for c in (.05, .13, -.1, .2)]
        for i, (k, pal, zz) in enumerate(((34000, ['#5b4430', '#6b523a', '#786149', '#523a27'], .0015), (26000, ['#855834', '#976a40', '#754c2c', '#a17b54'], .0042), (10000, ['#ab7644', '#be8a53', '#956034', '#c79f6d'], .0062))):
            xy = place(size, rng, k, bare); a = np.interp(rng.random(k), [0, .7, 1], [0, 1, 1]); th = flow[((1 - xy[:, 1] / size) * N).astype(int) % N, (xy[:, 0] / size * N).astype(int) % N] * 1.6 + rng.normal(size=k) * .75
            P.scatter(f'needles{i}', TN, dict(t=rng.integers(0, 4, k), p=np.column_stack([xy, z(xy) + zz * rng.random(k) + .001]), s=.0105 + .0050 * rng.random(k), R=tilt_to(up(rng, k, .16), th), col=pick(rng, pal, k, .2)), plain(f'needle{i}', (0, 1, 0), .7))
        # moss cushions
        k = 56000; TM = [tuft(rng, 7, .13, .8) for _ in range(5)]; xy = place(size, rng, k, tk.resize(moss ** 1.35 + .012, 512)); shade = cv.spectral(10, 2.6, 5, 30)[((1 - xy[:, 1] / size) * N).astype(int) % N, (xy[:, 0] / size * N).astype(int) % N]
        c = ramp(shade + rng.normal(size=k) * .5, [(-1.8, '#474a25'), (-.5, '#5c6230'), (.7, '#757b40'), (2, '#92935a')]); P.scatter('moss', TM, dict(t=rng.integers(0, 5, k), p=np.column_stack([xy, z(xy) - .001]), s=.0065 + .0050 * rng.random(k), R=tilt_to(up(rng, k, .22), rng.random(k) * 6.283), col=c), tip_mat('moss', (0, 0, 1), .42, 1.2), smooth=False)
        # shed branchlets, twigs, beech leaves, a few stones
        k = 105; TS = [sprig(rng, 19, .30, d) for d in (.95, .9, .8, .6, .9, .45)]; xy = place(size, rng, k); col = pick(rng, ['#93683f', '#a3794c', '#7b5636', '#ab8a5e', '#86694a'], k, .16); gr = rng.random(k) < .26; col[gr] = pick(rng, ['#4c6b2c', '#5d7b38', '#3f5a26'], int(gr.sum()), .1)
        g = NK('sprig'); m = g.finish(g.mix('#5a432e', g.mix(g.attr('col'), g.scale(g.attr('col'), .7), g.rng(g.noise(g.attr('loc'), 60, 2), .4, .7)), g.attr('gre', 'Fac')), None, (0, 1, 0))
        P.scatter('sprigs', TS, dict(t=rng.integers(0, 6, k), p=np.column_stack([xy, z(xy) + .008]), s=.050 + .040 * rng.random(k), R=tilt_to(up(rng, k, .07), rng.random(k) * 6.283), col=col), m)
        k = 54; TW = [twig(rng, 4, .024, .06) for _ in range(9)]; xy = spread(size, rng, k)
        P.scatter('twigs', TW, dict(t=rng.integers(0, 9, k), p=np.column_stack([xy, z(xy) + .009]), s=.06 + .16 * rng.random(k) ** 1.8, R=tilt_to(up(rng, k, .05), rng.random(k) * 6.283), col=pick(rng, ['#77634e', '#948270', '#5b4937', '#a69683'], k, .14)), plain('twig', (1, 0, 0), .55, 40))
        k = 84; TL = [leaf(rng, q, 17, 9, c) for q, c in (('beech', .35), ('beech', .7), ('round', .5), ('long', .5), ('beech', 1.0), ('round', .9), ('long', .9))]; xy = np.concatenate([spread(size, rng, 34), place(size, rng, k - 34)])
        P.scatter('leaves', TL, dict(t=rng.integers(0, 7, k), p=np.column_stack([xy, z(xy) + .008]), s=.013 + .023 * rng.random(k) ** 1.2, R=tilt_to(up(rng, k, .24), rng.random(k) * 6.283), col=pick(rng, ['#7d5a3a', '#86643f', '#6b4d35', '#8c7050', '#5e4632', '#92774f', '#845a35'], k, .14)), leaf_mat('leaf', (1, 0, 0)))
        ks = 26; xy = spread(size, rng, ks); stones(P, H, 'stones', [pt.stone(i, 4, 11, 14, flat=.7) for i in range(5)], xy, .010 + .026 * rng.random(ks) ** 2, .25, ['#7f7668', '#8f8575', '#6c6356'], 5, dust=.6, mask=(1, 0, 0))
        return P.render('forestfloor')

    o = cached('forestfloor', compose, build); litter, moss_c, is_soil = sat(o['mask'][..., 0]) + sat(o['mask'][..., 1]), sat(o['mask'][..., 2]), sat(o['aux'][..., 0]); h = o['h']
    ao = sat(cv.blur(o['ao'], .0016) * .55 + cv.ao(h, .05, 12, 7) * .45); humus = ramp(cv.spectral(30, 1.8, 10, 300), [(-2, '#2f2117'), (0, '#443122'), (2, '#5c4430')]) * mix(np.ones(3, F), np.array([.85, 1.1, .8], F), moss * .7)
    col = (o['col'] + humus * is_soil[..., None]) * np.array([1.60, 1.74, 2.36], F)
    rough = sat(.96 - .10 * sat(o['mask'][..., 1]) - .02 * moss_c)
    nm = o['nor']; soft = tk.nrm(cv.blur(nm, .0035)); nm = tk.nrm(mix(nm, soft, sat(moss_c * .55 + .2)))
    tk.finish('forestfloor', cv, h, col, rough, normal=tk.flatten(nm, .75), ao=ao ** .85, cavity=.68, sharpen=.2)


# ---------------------------------------------------------------- grass: dense short mountain meadow
def clover(rng):
    """Trefoil on a short stalk, about 1 across, notched leaflets, slightly folded. attrs: tip (0 centre .. 1 rim), chev (pale chevron)."""
    V, f, tip, chev, k = [], [], [], [], 0
    for i in range(3):
        a = i * 2.094 + rng.normal() * .12; r = np.linspace(0, 1, 6); w = np.sin(np.pi * r ** .75) ** .6 * .27; w[-1] = .12; d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        for sgn in (-1, 1):
            q = np.linspace(0, 1, 3); R, Q = np.meshgrid(r, q, indexing='ij'); W = w[:, None] * Q * sgn; L = R * .52 - (.07 * (R > .99)) * (1 - Q); P = d * L[..., None] + s * W[..., None]; Z = .10 * np.abs(Q) * np.sin(np.pi * R) - .10 * R ** 2
            V.append(np.concatenate([P, Z[..., None]], -1).reshape(-1, 3)); m, n = np.meshgrid(np.arange(5), np.arange(2), indexing='ij'); j = (m * 3 + n).ravel() + k; g = np.stack([j, j + 3, j + 4, j + 1], 1); f.append(g if sgn < 0 else g[:, ::-1])
            tip.append(R.ravel()); chev.append(np.exp(-((R + .25 * Q - .62) / .10) ** 2).ravel()); k += 18
    return np.vstack(V), [np.vstack(f)], dict(tip=np.concatenate(tip), chev=np.concatenate(chev))


def grass(draft=False, compose=False):
    size = tk.LIB['grass'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 31)
    lo = cv.spectral(1, 2.2, 5, 14); clump = cv.spectral(2, 1.4, 9, 24); H = lo * .006 + clump * .004 + cv.spectral(3, 2, 30, 200) * .002
    hue = cv.spectral(4, 1.8, 5, 22); fx, fy = cv.spectral(5, 1.8, 4, 16), cv.spectral(6, 1.8, 4, 16); clo = smooth(.75, 1.6, cv.spectral(7, 1.8, 5, 13) + .3 * cv.spectral(8, 1.6, 20, 60))
    pick_at = lambda im, xy: im[((1 - xy[:, 1] / size) * N).astype(int) % N, (xy[:, 0] / size * N).astype(int) % N]

    def build():
        P = Patch(size, N, 10 if draft else 4, margin=.14, ao=.05, seed=31); rng = np.random.default_rng(31); z = lambda xy: P.height_at(xy, H)
        P.ground(H, NK('earth').finish((0, 0, 0), None, (0, 0, 0), aux=(1, 1, 1)), n=384)

        def lay(name, k, T, s, pal, dens=None, tilt=.35, lift=0.0, mat=None, hues=0.0, spread_v=.16, s_noise=.25):
            xy = place(size, rng, k, None if dens is None else tk.resize(dens, 256)); n = np.column_stack([pick_at(fx, xy) * tilt + rng.normal(size=k) * tilt * .5, pick_at(fy, xy) * tilt + rng.normal(size=k) * tilt * .5, np.ones(k)])
            if isinstance(pal, list): c = pick(rng, pal, k, spread_v)
            else: c = pal(pick_at(hue, xy) * hues + rng.normal(size=k) * .75) * np.exp(rng.normal(size=(k, 1)) * spread_v)
            sc = (s[0] + (s[1] - s[0]) * rng.random(k)) * np.clip(1 + s_noise * pick_at(clump, xy), .5, 1.7)
            P.scatter(name, T, dict(t=rng.integers(0, len(T), k), p=np.column_stack([xy, z(xy) + lift]), s=sc, R=tilt_to(tk.nrm(n).astype(float), rng.random(k) * 6.283), col=c), mat, smooth=True)

        greens = lambda x: ramp(x, [(-2.0, '#41672a'), (-.7, '#567c30'), (.4, '#6e943a'), (1.4, '#8ba448'), (2.4, '#aab25c')])
        TF = [tuft(rng, 7, .045, 1.25, .30, 4, .25) for _ in range(6)]; TB = [tuft(rng, 9, .040, .95, .28, 4, .22) for _ in range(6)]; TL = [tuft(rng, 4, .034, 1.05, .34, 5, .4) for _ in range(6)]
        lay('thatch', 7000, [tuft(rng, 4, .05, 1.7, .5, 3, .5) for _ in range(5)], (.045, .075), ['#8d7a4c', '#a18d5a', '#776841', '#6a6238'], None, .5, .0, tip_mat('thatch', (1, 0, 0), .55, .95))
        lay('low', 15000, TF, (.032, .052), greens, None, .30, .0, tip_mat('low', (0, 1, 0), .34, .95), .75)
        lay('main', 12500, TB, (.050, .078), greens, np.exp(clump * .35 - clo * 1.3), .38, .0, tip_mat('main', (0, 1, 0), .30, 1.18, '#b5b768'), .85)
        lay('long', 2600, TL, (.080, .125), greens, np.exp(clump * .7 - clo * 1.5), .45, .0, tip_mat('long', (0, 1, 0), .32, 1.32, '#c9c886'), .7, .14)
        lay('dry', 1500, TL, (.065, .115), ['#b09a5c', '#c4b077', '#a08b50', '#cdbd8a'], np.exp(-clo), .5, .004, tip_mat('dry', (1, 0, 0), .6, 1.1))
        g = NK('clover'); c = g.attr('col'); t = g.attr('tip', 'Fac'); c = g.mix(g.scale(c, .55), g.scale(c, 1.08), g.rng(t, 0, .6)); m = g.finish(g.mix(c, '#a9bd7e', g.math('MULTIPLY', g.attr('chev', 'Fac'), .45)), None, (0, 0, 1))
        k = 5200; xy = place(size, rng, k, tk.resize(clo + .012, 512)); n = up(rng, k, .28); TC = [clover(rng) for _ in range(6)]
        P.scatter('clover', TC, dict(t=rng.integers(0, 6, k), p=np.column_stack([xy, z(xy) + .030 + .020 * rng.random(k)]), s=.014 + .009 * rng.random(k), R=tilt_to(n, rng.random(k) * 6.283), col=pick(rng, ['#628c38', '#527a2f', '#739a42', '#6a9040'], k, .14)), m)
        return P.render('grass')

    o = cached('grass', compose, build); is_soil, dry, blade, clv = sat(o['aux'][..., 0]), *(sat(o['mask'][..., i]) for i in range(3)); h = cv.blur(o['h'], .0012)
    ao = (.30 + .70 * sat(cv.blur(o['ao'], .0018) * .6 + cv.ao(h, .06, 12, 7) * .4)) ** .8
    col = o['col'] + ramp(cv.spectral(30, 1.8, 10, 300), [(-2, '#2c2415'), (0, '#3d321e'), (2, '#54452b')]) * is_soil[..., None]
    # keep the slopes of the single blades; the wide slopes come from the height map instead: the blades of a clump rise outwards like a
    # fountain, so their mean slope points inwards and a clump would be lit like a dent once the blades blur together (from about 4 m)
    nm = o['nor']; nm = tk.nrm(mix(nm, tk.nrm(cv.blur(nm, .0035)), .4)); env = cv.normal(cv.blur(o['h'], .016)); wide = cv.blur(nm, .016); nm = np.concatenate([nm[..., :2] - wide[..., :2] + env[..., :2] * .50, nm[..., 2:]], -1)
    rough = sat(.84 + .12 * (1 - ao) + .08 * dry - .05 * clv); tk.finish('grass', cv, h, col, rough, normal=tk.flatten(tk.nrm(nm), .52), ao=ao, cavity=.76, sharpen=.15, hlo=1.5, hhi=98.5, evenness=(.026, .72))


# ---------------------------------------------------------------- tuffsoil: pale, compacted Cappadocian tuff dust
def tuffsoil(draft=False, compose=False):
    size = tk.LIB['tuffsoil'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 41)
    # a hard, trodden crust that has broken away in thin sheets; crumbs and gravel lie in the worn places
    a = cv.band(31, .52, 2.6) * .75 + cv.spectral(32, 1.7, 8, 160) * .55; b = cv.band(33, .24, 2.4) * .8 + cv.spectral(34, 1.6, 14, 200) * .5
    crust = smooth(-.22, -.08, a); sheet = smooth(.45, .60, b) * smooth(.05, .25, a); H = cv.spectral(5, 3.0, 2, 8) * .0060 + crust * .0050 + sheet * .0030 + cv.spectral(6, 2.6, 10, 60) * .0014
    H = cv.at(H, *cv.warp(.004, .07, 35, 2)); H = cv.erode(H, 36, .07, .011, 9, soft=.004, keep=.5); crust = cv.erode(crust, 36, .07, .011, 9, soft=.004, keep=.5); worn = cv.blur(1 - crust, .012)
    # hairline cracks in the crust
    u, v = cv.warp(.030, .5, 10, 2); _, e1, _ = cv.worley(cv.jitter_points(8, 8, 11, .95), u, v); crack = (1 - smooth(.0004, .0032, e1 * np.clip(1 + .6 * cv.band(12, .07), .4, 3))) * smooth(.2, 1.3, cv.spectral(13, 2.4, 2, 9)) * crust
    detail = cv.spectral(7, 1.2, 80, 420) * (.00026 + .00034 * worn) - crack * .0035

    def build():
        P = Patch(size, N, 12 if draft else 5, margin=.12, ao=None, seed=41); rng = np.random.default_rng(41); low = tk.resize(worn, 512)
        ks = 1800; s = power(rng, ks, .0068, .050, 1.65); kb = int((s > .020).sum()); lag = np.exp(1.3 * tk.resize(cv.spectral(8, 2, 3, 14), 512)) * (.3 + low)
        big = np.concatenate([spread(size, rng, kb, .4 + low, tries=4), place(size, rng, ks - kb, lag)]); sink = .05 + .45 * rng.random(ks)
        G = H + collars(cv, big, s, sink); g = NK('dust'); P.ground(G, g.finish((0, 0, 0), None, (0, 0, 0), aux=(1, 1, 1)), n=512 if draft else 768)
        pale = ['#e6d7bd', '#dcc7a6', '#d2b792', '#ece1cd', '#d9c0a0', '#cdb08c']; dark = ['#a3927f', '#94857a', '#b39a80', '#a98f7a', '#85776c', '#9d8c7c']
        T = [pt.stone(i + 9, 4, 10, 14, flat=.70, elong=1.10 + .07 * i, rough=.055) for i in range(8)] + [pt.pebble(i, 3, .7, 1.1 + .12 * i, .22) for i in range(3)]; Ts = [pt.stone(i, 2, 9, 12, flat=.72, elong=1.2 + .06 * i) for i in range(8)]
        stones(P, G, 'stones', T, big, s, sink, pale * 3 + dark, 1, grain=(95, 300), bump=.0040, light=1.14, dark=.76, speck=.62, dust=.75)
        # flat chips of the crust, then fine gravel, mostly in the worn places
        k = 3800; stones(P, G, 'chips', Ts, place(size, rng, k, np.exp(3.0 * low - 1.2)), .0042 + .0110 * rng.random(k) ** 2.2, .12, pale, 3, .35, dust=.35, dust_h=.003, light=1.10, dark=.82)
        k = 17000; stones(P, G, 'fine', Ts, place(size, rng, k, np.exp(3.4 * low - 1.7 + .5 * tk.resize(cv.spectral(9, 1.8, 6, 40), 512))), .0022 + .0050 * rng.random(k) ** 2.6, .15, pale * 2 + dark, 2, .8, dust=.2, dust_h=.002, light=1.1, dark=.8)
        return P.render('tuffsoil')

    o = cached('tuffsoil', compose, build); st, is_soil = sat(o['mask'][..., 0]), sat(o['aux'][..., 0]); h = o['h'] + detail * is_soil
    nm = tk.blend_normals(o['nor'], cv.normal(detail) * is_soil[..., None] + np.array([0, 0, 1], F) * (1 - is_soil[..., None])); ao = cv.ao(h, .06, 14, 9); cav = np.clip(cv.cavity(cv.blur(h, .0012), .03), -2.5, 2.5); edge = np.clip(cv.cavity(H, .008), -3, 3)
    _, eg, idg = cv.worley(cv.jitter_points(400, 400, 33, 1.0), k=2); grain = np.random.default_rng(5).normal(size=400 * 400).astype(F)[idg] * smooth(0, .0020, eg)
    # colour: the trodden crust is smooth and pale, fresh breaks are lighter still, the loose places greyer and a little darker
    tone = (crust - .6) * .42 + sheet * .18 + edge * .24 + cav * .26 + grain * (.12 + .38 * worn) + cv.spectral(30, 1.8, 6, 200) * .36 + cv.spectral(37, 2.2, 2, 9) * .34
    c = ramp(tone, [(-2.4, '#a58b6b'), (-1.1, '#bfa582'), (0, '#d4bd9b'), (1.1, '#e2cfb2'), (2.4, '#eee1cb')]); hue = cv.spectral(38, 2.2, 2, 24); c = mix(c, c * (lin('#d9b697') / lin('#d6bf9e')), smooth(.2, 2.0, hue) * .50); c = mix(c, c * (lin('#d8c092') / lin('#d6bf9e')), smooth(.2, 2.0, -hue) * .45)
    c = mix(c, lin('#957a5c'), sat(crack) * .6); dirt = sat(1 - is_soil - st); col = o['col'] * (1 - .8 * dirt / np.maximum(1 - is_soil, .02))[..., None] + c * (is_soil + .8 * dirt)[..., None]
    rough = sat(.93 + .06 * worn - .08 * st + .02 * cav); tk.finish('tuffsoil', cv, h, col, rough, normal=nm, ao=ao, cavity=.55, sharpen=.2, evenness=(.10, .6, .85))


# ---------------------------------------------------------------- gravel: angular scree
def drop(size, xy, r, thick, n=768, base=None, q=.72, sink=.30):
    """Lets flat ellipsoids fall one after the other onto a height map; returns their centre heights and the final map."""
    H = np.zeros((n, n)) if base is None else base.astype(float).copy(); px = size / n; z = np.empty(len(r))
    for i, ((x, y), a, t) in enumerate(zip(xy, r, thick)):
        m = max(1, int(a / px)); c, d = int(x / px), int((size - y) / px); jx, jy = np.arange(c - m, c + m + 1), np.arange(d - m, d + m + 1); ix = np.ix_(jy % n, jx % n)
        X, Y = np.meshgrid((jx + .5) * px - x, size - (jy + .5) * px - y); s = 1 - (X * X + Y * Y) / (a * a); ok = s > 0
        if not ok.any(): z[i] = H[ix].mean() + t * .3; continue
        W = H[ix]; z[i] = np.quantile(W[ok], q) + t * (1 - sink); H[ix] = np.where(ok, np.maximum(W, z[i] + t * np.sqrt(np.maximum(s, 0)) * .9), W)
    return z, H


def gravel(draft=False, compose=False):
    size = tk.LIB['gravel'][0]; N = 1024 if draft else 2048; cv = Canvas(N, size, 51)

    def build():
        P = Patch(size, N, 10 if draft else 4, margin=.2, ao=.10, seed=51); rng = np.random.default_rng(51); base = cv.spectral(1, 2.6, 4, 24) * .008
        P.ground(base - .012, NK('grit').finish((0, 0, 0), None, (0, 0, 0), aux=(1, 1, 1)), n=384); Hm = tk.resize(base, 768)
        T = [pt.stone(i, 4, 9 + i % 4, 30, flat=.50 + .04 * (i % 5), elong=1.15 + .07 * i, rough=.022, spread=.30) for i in range(9)]; Ts = [pt.stone(i + 40, 3, 9, 24, flat=.6, elong=1.2 + .08 * i, rough=.02, spread=.3) for i in range(7)]; Tt = [pt.stone(i + 60, 2, 8, 16, flat=.65, elong=1.25, spread=.3) for i in range(6)]
        cols = ['#8e887d', '#a39c8f', '#77726a', '#b3ab9c', '#918470', '#69655f', '#9f8f78', '#857f78', '#a88f74']

        def layer(name, T, xy, r, tilt, seed, q, sink, vary=.17, cols=cols):
            nonlocal Hm
            k = len(r); g = np.random.default_rng(seed); z, Hm = drop(size, xy, r * .9, r * .5, base=Hm, q=q, sink=sink)
            P.scatter(name, T, dict(t=g.integers(0, len(T), k), p=np.column_stack([xy, z]), s=r, R=rot_xyz(g.normal(size=k) * tilt, g.normal(size=k) * tilt, g.random(k) * 6.283), col=pick(g, cols, k, vary), gz=z - r), stone_mat(name, P, dust=0, grain=(38, 190), bump=.004, light=1.2, dark=.72, speck=.55))
        layer('grit', Tt, place(size, rng, 17000), .0055 + .0095 * rng.random(17000) ** 1.8, .5, 1, .5, .3)
        layer('small', Ts, spread(size, rng, 3000), .014 + .016 * rng.random(3000), .3, 2, .5, .4); r = np.sort(.030 + .028 * rng.random(560))[::-1]; calm = cols[:4] + cols[5:8]; layer('mid', T, spread(size, rng, 560), r, .17, 3, .6, .45, .12, calm)
        r = np.sort(.060 + .046 * rng.random(84) ** 1.6)[::-1]; layer('big', T, spread(size, rng, 84), r, .11, 4, .6, .55, .08, calm); layer('top', Ts, spread(size, rng, 170), .011 + .011 * rng.random(170), .3, 5, .92, .0)
        return P.render('gravel')

    o = cached('gravel', compose, build); is_soil = sat(o['aux'][..., 0]); h = cv.blur(o['h'], .0008); _, eg, idg = cv.worley(cv.jitter_points(300, 300, 33, 1.0), k=2); g1 = np.random.default_rng(5).normal(size=300 * 300).astype(F)[idg]; dome = smooth(0, .004, eg)
    detail = dome * (.0016 + .0006 * g1) * is_soil; h = h + detail; ao = sat(cv.blur(o['ao'], .0016) * .55 + .45 * cv.ao(h, .05, 12, 8)); nm = tk.nrm(tk.blend_normals(o['nor'], cv.normal(detail)))
    col = o['col'] + (lin('#6e6456') * np.exp(g1 * .28 + .2 * cv.spectral(29, 1.6, 20, 300))[..., None] * (.45 + .55 * dome[..., None])) * is_soil[..., None]
    # dust in the low places, a little grey lichen on some faces
    low = smooth(.2, -1.6, cv.cavity(h, .05)); col = mix(col, lin('#8d7f6b') * (.7 + .3 * ao[..., None]), low * .52); lic = smooth(1.35, 2.2, cv.spectral(30, 1.5, 12, 200) * .75 + .8 * cv.spectral(31, 2, 5, 14)) * smooth(.55, .8, ao); col = mix(col, lin('#a39e90'), lic * .35); col = col * (np.maximum(tk.lum(col), .01) / .19)[..., None] ** F(-.17)          # calmer: pale stones next to black gaps flicker at a distance
    rough = sat(.90 + .10 * (1 - ao)); tk.finish('gravel', cv, h, col, rough, normal=tk.flatten(nm, .85), ao=ao ** .85, cavity=.62, sharpen=.2)
