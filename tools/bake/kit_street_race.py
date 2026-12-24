"""Race dressing of the street kit: kickers, landing, start ramp, gates, boards, padding and the garage with the rideable roof.
Riding lines run along y = 0 and lie exactly on the boards (kick() is kickerLine() of src/game/kicker.js). Gates stand ACROSS the street: their
posts are at y = -1.9 (edge of the street) and y = +4.8 (pavement), the lettering faces the rider who comes from the left (-x)."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import kit_street_parts as P
import surf as S
from kit_street_parts import C, Mat, beam, canvas, glyph, mix, rand, rbox, rrect, sat, sc, skin, step, sweep, turn, write
from kit_street_things import bar4, cat, turn_at
from noise import cells, fbm
from shape import B

# One palette for everything the race brings along, the same as in the interface (src/ui/style.css): orange-red, white, asphalt. Orange-red is
# what one rides over and through; signs and fences are asphalt with white lettering. DEEP, GREY: the stripes behind the lettering
RED, CREAM, INK, DEEP, GREY = '#e03a10', '#f2f1ec', '#1d2327', '#96270a', '#3d474d'
NEAR, FAR = -1.90, 4.80                                                          # posts of the gates


# ---------------------------------------------------------------------------------------------------- riding lines
def kick(h, angle, n=12): a = math.radians(angle); r = h / (1 - math.cos(a)); return [(r * math.sin(a * i / n), r * (1 - math.cos(a * i / n))) for i in range(n + 1)]


def down(h, angle, flat=1.2, r0=3.2, r1=4.0, n=5, m=7):
    """Flat deck, soft edge, straight slope, run-out."""
    a = math.radians(angle); o = [(0.0, h), (flat, h)]; x, z = flat, h; o += [(x + r0 * math.sin(a * i / n), z - r0 * (1 - math.cos(a * i / n))) for i in range(1, n + 1)]; x, z = o[-1]; low = r1 * (1 - math.cos(a)); run = (z - low) / math.tan(a); k = max(1, round(run / 0.9)); o += [(x + run * i / k, z - (z - low) * i / k) for i in range(1, k + 1)]; x = o[-1][0] + r1 * math.sin(a)
    return o + [(x - r1 * math.sin(a * (1 - i / m)), r1 * (1 - math.cos(a * (1 - i / m)))) for i in range(1, m + 1)]


def at(line, x): X, Z = zip(*line); return float(np.interp(x, X, Z))
def top(line): return [[round(float(x), 4), round(float(z), 4)] for x, z in line]


# ---------------------------------------------------------------------------------------------------- materials
def over(base, name, fn):
    """The material `base` with worn paint on it. fn(q) → list of (mask 0..1, colour, wear 0..1)."""
    def f(q):
        r = base.f(q); c, ro = r['c'], np.broadcast_to(np.asarray(r['rough'], np.float32), (q.n,)).copy(); h = r['h'].copy(); n = 0.55 * q.fbm(14, 5, 0.65, 7) + 0.30 * q.fbm(2.2, 4, 0.6, 8) + 0.15 * q.fbm((60, 60, 60), 2, 0.5, 9); big = q.fbm(1.1, 3, 0.6, 5)
        for k, col, wear in fn(q):
            k = np.asarray(k, np.float32); t0 = 0.80 - 0.34 * np.asarray(wear, np.float32); on = k * (1 - step(n + q.edge * 0.10, t0, t0 + 0.05)); pc = sc(np.broadcast_to(C(col), (q.n, 3)), (0.86 + 0.22 * big) * (0.92 + 0.16 * n)); c = mix(c, pc, on * 0.96); ro = ro * (1 - on) + 0.55 * on; h = h + 0.0004 * on
        c = sc(c, 1 - 0.35 * step(q.ao, 0.25, 0.95)); return dict(r, c=c, rough=ro, h=h)
    m = Mat(name, f, avg=base.avg, rough=base.rough, spec=base.spec); return m


def tyres(q, x0, x1, w=0.34):
    """Where everybody rides: a broad worn stain with a few straight, soft tyre tracks in it."""
    grain = q.fbm((1.1, 7, 7), 3, 0.6, 31); d = 0.26 * np.exp(-(q.y / w) ** 2 * 1.4) * (0.55 + 0.9 * step(grain, 0.30, 0.70))
    for i, (y, turn, half, dark) in enumerate(((-0.17, 0.016, 0.034, 0.34), (0.03, -0.010, 0.040, 0.46), (0.21, 0.008, 0.032, 0.30))):
        v = np.abs(q.y - y - turn * (q.x - x0)); knob = 0.80 + 0.20 * np.cos(q.x * 2 * np.pi / 0.062) * step(v, half, half * 0.4); d = np.maximum(d, d * 0.5 + dark * step(v, half + 0.022, half - 0.016) * knob * (0.35 + 0.65 * step(q.fbm((0.7, 3, 3), 3, 0.6, 41 + i), 0.34, 0.60)))
    return d * step(q.x, x0, x0 + 0.5)


def deckmat(name, line, col, arrows=(), lip=True, wood='#b98d5b', edge=True, seed=1, age=0.30):
    """Boards of a riding surface: striped lip, coloured edges, arrows, rubber marks."""
    xl = line[-1][0]

    def fn(q):
        up = q.NG[:, 2] > 0.6; o = []
        if edge: o.append((step(np.abs(np.abs(q.y) - 1.10), 0.058, 0.052) * up, CREAM, 0.55))
        for x in arrows: a = q.x - x + np.abs(q.y) * 0.62; o.append((step(np.abs(a), 0.125, 0.115) * step(np.abs(q.y), 0.70, 0.69) * up, CREAM, 0.60))
        if lip: d = q.x - (xl - 0.52); o.append((step(d, 0, 0.008) * up, col, 0.40)); o.append((step(d, 0, 0.008) * (np.floor((q.y + 5 + (d - 0.26) * 0.8) / 0.24) % 2 > 0) * up, CREAM, 0.42))
        return o + [(tyres(q, line[0][0], xl) * up, '#2b2725', 0.25)]
    return over(P.timber(name + '_w', wood, age, seed, wear=0.4), name, fn)


def poster(w, h, bg, draw):
    im = canvas(w, h, bg); draw(im, ImageDraw.Draw(im)); return im


def ribbon(im, d, col2, col3=None):
    """Sweeping stripes behind the lettering of all race boards."""
    w, h = im.size; k = h / 100
    d.polygon([(0, h), (0, h * 0.70), (w * 0.24, h * 0.80), (w * 0.52, h * 0.94), (w * 0.60, h)], fill=col2); d.polygon([(w, 0), (w, h * 0.34), (w * 0.86, h * 0.20), (w * 0.72, h * 0.05), (w * 0.69, 0)], fill=col2)
    if col3: d.line([(0, h * 0.62), (w * 0.24, h * 0.72), (w * 0.54, h * 0.88), (w * 0.66, h)], fill=col3, width=max(2, int(5 * k)), joint='curve'); d.line([(w, h * 0.42), (w * 0.86, h * 0.28), (w * 0.71, h * 0.10), (w * 0.64, -2)], fill=col3, width=max(2, int(5 * k)), joint='curve')


def title(w=1400, h=260, bg=RED, text='DİK İNİŞ', col2=DEEP, fg=CREAM, sub=None, icon='mountain'):
    def f(im, d):
        ribbon(im, d, col2, None if sub else CREAM); n = P.width(text, h * 0.74, 'BarlowCondensed-700i', 4) if hasattr(P, 'width') else w * 0.5; n = min(n, w * 0.66); s = h * 0.62 if icon else 0; x = (w - n - s * 1.15) / 2
        if icon: glyph(im, icon, (int(x), int(h * 0.19), int(x + s), int(h * 0.81)), fg)
        y = h * (0.52 if not sub else 0.41); write(im, text, (x + s * 1.15 + n / 2, y), int(h * (0.74 if not sub else 0.62)), fg, 'BarlowCondensed-700i', spacing=4, max_width=n)
        if sub: write(im, sub, (x + s * 1.15 + n / 2, h * 0.83), int(h * 0.19), CREAM, 'BarlowCondensed-600', spacing=6, max_width=n)
    return poster(w, h, bg, f)


def checker(d, box, n, a=CREAM, c=INK):
    x0, y0, x1, y1 = box; s = (y1 - y0) / n
    for j in range(n):
        for i in range(int(math.ceil((x1 - x0) / s))): d.rectangle([x0 + i * s, y0 + j * s, min(x1, x0 + (i + 1) * s) - 1, y0 + (j + 1) * s - 1], fill=a if (i + j) % 2 else c)


def vinyl(name, im, age=0.22, gloss=0.25, emit=0.0): return P.printed(name, im, age, 0.42, gloss, emit)


class W:
    """Timbers of the race builders."""
    def __init__(s, seed=0):
        s.frame = P.timber('race_frame', '#a67c50', 0.25, 11 + seed); s.dark = P.timber('race_dark', '#7d5d3c', 0.45, 12 + seed); s.zinc = S.metal('zinc', '#9aa0a3', 0.10, 5, gloss=0.42, bare=True); s.dull = P.shine('steel', '#6a6e72', 0.32, 6.0, 0.5, rust=0.2); s.sack = P.plain('sandsack', '#b9a988', 0.92, 0.1, vary=0.16, dirt=0.7, grain=0.4); s.rope = P.plain('rope', '#d9cdb0', 0.9, 0.1, grain=0.5); s.tar = P.plain('underdeck', '#4b3724', 0.95, 0.05, dirt=0.4); s.straw = straw(); s.stalk = P.plain('stalk', '#dcbb7c', 0.85, 0.15, vary=0.25, dirt=0.2); s.twine = P.plain('twine', '#c8652a', 0.8, 0.2); s.straw.dens = s.stalk.dens = s.twine.dens = 2.0          # (dens: they lie on the way, close to the camera)


def straw(name='haybale', color='#c79650'):
    """Pressed straw as one sees it from the saddle, 8 m away: strands of stalks as wide as a finger, pale ones on golden ones, crossing in patches, deep brown gaps, the slices of the press as
    furrows. (Single stalks of 4 mm would only be a yellow blur there.)"""
    base = C(color); pale, gold, old, gap = C('#f0dcae'), C('#dcb56a'), C('#a87c3c'), C('#6e4c22')

    def f(q):
        big = q.fbm(1.9, 4, 0.6, 7); wob = q.fbm(6, 3, 0.6, 3) - 0.5; u, v = q.u + 0.012 * wob, q.v + 0.030 * wob; fl = np.abs(((q.u + 0.02 * wob) / 0.105) % 1 - 0.5) * 2; furrow = step(fl, 0.86, 0.99); top_ = np.full(q.n, -1.0, np.float32); tone_ = np.zeros(q.n, np.float32); side_ = np.zeros(q.n, np.float32)
        for k in range(6):                                                     # six layers of strands; every patch of a layer lies in its own direction, most of them along the bale
            _, _, r, _ = cells(np.column_stack([u + 0.37 * k + q.rnd * 5, v * 1.25]).astype(np.float32), 0.15, 0.95, 11 + k); a = (r - 0.5) * (2.7, 2.2, 1.7, 1.3, 1.0, 1.5)[k]; ca, sa = np.cos(a), np.sin(a); x, y = u * ca + v * sa, v * ca - u * sa; w = (0.024, 0.021, 0.019, 0.017, 0.015, 0.012)[k]
            row = np.floor(y / w).astype(int); t_ = y / w - row - 0.5; fr = np.abs(t_) * 2; xs = x / 0.21 + rand(row, seed=k); no = np.floor(xs); rr = rand(row, no.astype(int), seed=31 + k); hgt = np.where(rr > 0.24 + 0.05 * k, 0.55 + 0.45 * rr + 0.17 * k, 0) * np.sqrt(np.clip(1 - fr * fr, 0, 1)) * step(np.minimum(xs - no, 1 - xs + no), 0.0, 0.05); on = hgt > top_; top_ = np.where(on, hgt, top_); tone_ = np.where(on, rr, tone_); side_ = np.where(on, t_, side_)
        t = np.clip(top_ / 1.7, 0, 1); c = mix(mix(old, base, step(tone_, 0.30, 0.48)), gold, step(tone_, 0.48, 0.68)); c = mix(c, pale, step(tone_, 0.70, 0.92) * 0.85); c = mix(gap, c, step(t, 0.04, 0.34)); c = sc(c, (0.74 + 0.40 * big) * (0.80 + 0.30 * step(t, 0.3, 0.9)) * (1 - 0.22 * step(np.abs(side_), 0.25, 0.5)) * (0.92 + 0.16 * q.rnd)); c = sc(c, 1 - 0.30 * furrow)
        c = sc(c, 1 - 0.45 * step(q.ao, 0.2, 0.95)); c = mix(c, C('#7a6a48'), step(q.z + 0.10 * wob, 0.07, 0.0) * 0.5); c = mix(c, pale, q.edge * 0.22)
        return dict(c=c, h=0.013 * t - 0.012 * furrow, paint=0.0, rough=0.92)
    return Mat(name, f, avg=base * 0.8, rough=0.92, spec=0.12)


def planks(b, line, mat, hw=1.2, w=0.142, gap=0.006, th=0.036, jit=0.022):
    """Boards across the riding line, their tops exactly on it."""
    for (x0, z0), (x1, z1) in zip(line[:-1], line[1:]):
        L = math.hypot(x1 - x0, z1 - z0); n = max(1, round(L / w)); M4, _ = P.frame((x0, 0, z0), (x1, 0, z1))
        with b.at(m=M4):
            for i in range(n):
                a, e = L * i / n, L * (i + 1) / n; g = gap * (0.6 + 0.8 * b.r.random()) / 2; ya, yc = -hw - jit * b.r.random(), hw + jit * b.r.random(); rbox(b, a + g, e - g, ya, yc, -th, 0, mat, 0.005, 'u', 'y')
                b.face([(a + g, yc, -th), (e - g, yc, -th), (e - g, ya, -th), (a + g, ya, -th)], mat, [(yc - ya, 0), (yc - ya, w), (0, w), (0, 0)], b.rn[-1])      # seen from below after the jump and in the mirror


def rimboard(b, line, y, mat, h=0.15, t=0.036, off=0.040, side=-1):
    """Board under the edge of the deck, cut to the curve (seen from the front)."""
    lo = [(x, z - off - h) for x, z in line]; lo = [(x, max(z, -0.02)) for x, z in lo]; hi = [(x, z - off) for x, z in line]; k = [i for i in range(len(line)) if hi[i][1] > lo[i][1] + 0.004]; k = ([k[0] - 1] if k and k[0] else []) + k; A = [lo[i] for i in k]; H = [(hi[i][0], max(hi[i][1], lo[i][1])) for i in k]; sid = b._sid(); s = 0.0
    for i in range(len(A) - 1):
        L = math.hypot(H[i + 1][0] - H[i][0], H[i + 1][1] - H[i][1]); f = y - t / 2; b.face([(A[i][0], f, A[i][1]), (A[i + 1][0], f, A[i + 1][1]), (H[i + 1][0], f, H[i + 1][1]), (H[i][0], f, H[i][1])], mat, [(s, 0), (s + L, 0), (s + L, h), (s, h)], 0.37, False, sid); b.face([(A[i][0], y + t / 2, A[i][1]), (A[i + 1][0], y + t / 2, A[i + 1][1]), (A[i + 1][0], f, A[i + 1][1]), (A[i][0], f, A[i][1])], mat, [(s, 0), (s + L, 0), (s + L, t), (s, t)], 0.37); f = y + t / 2; b.face([(A[i + 1][0], f, A[i + 1][1]), (A[i][0], f, A[i][1]), (H[i][0], f, H[i][1]), (H[i + 1][0], f, H[i + 1][1])], mat, [(s + L, 0), (s, 0), (s, h), (s + L, h)], 0.37, False, sid + 1); b.face([(H[i][0], y - t / 2, H[i][1]), (H[i + 1][0], y - t / 2, H[i + 1][1]), (H[i + 1][0], y + t / 2, H[i + 1][1]), (H[i][0], y + t / 2, H[i][1])], mat, [(s, 0), (s + L, 0), (s + L, t), (s, t)], 0.37); s += L          # (the top as well: the rider looks down on it)
    e = len(A) - 1; b.quad((A[e][0], y - t / 2, A[e][1]), (A[e][0], y + t / 2, A[e][1]), (H[e][0], y + t / 2, H[e][1]), (H[e][0], y - t / 2, H[e][1]), mat)


def truss(b, line, xs, y, wd, m, s=0.07, brace=True, low=0.0, cross=()):
    """Posts, sill and braces under a deck at depth y."""
    z = lambda x: at(line, x) - 0.055; rbox(b, xs[0] - 0.12, xs[-1] + s / 2 + 0.02, y - s * 0.6, y + s * 0.6, low - 0.02, low + 0.055, m, 0.006, 'u'); b.face([(xs[0] - 0.12, y + s * 0.6, low - 0.02), (xs[-1] + s / 2 + 0.02, y + s * 0.6, low - 0.02), (xs[-1] + s / 2 + 0.02, y - s * 0.6, low - 0.02), (xs[0] - 0.12, y - s * 0.6, low - 0.02)], m, [(0, s), (xs[-1], s), (xs[-1], 0), (0, 0)], b.rn[-1])
    for i, x in enumerate(xs):
        if z(x) > low + 0.10: rbox(b, x - s / 2, x + s / 2, y - s / 2, y + s / 2, low + 0.05, z(x), m, 0.006, 'ut', 'z')
    if brace:
        for i in range(len(xs) - 1):
            a, c = xs[i], xs[i + 1]; za, zc = z(a), z(c)
            if za - low < 0.34: continue
            if i in cross: beam(b, (a, y - 0.052, low + 0.10), (c, y - 0.052, zc - 0.10), 0.030, 0.075, wd.dark, r=0.004)
            beam(b, (a, y - 0.052 - 0.030 * (i in cross), za - 0.08), (c, y - 0.052 - 0.030 * (i in cross), low + 0.12), 0.028, 0.075, m, r=0.004)


def bolts(b, pts, y, m, r=0.013):
    for x, z in pts:
        with b.at(x=x, y=y, z=z, rx=90): turn(b, [(r, 0), (r, 0.006), (0, 0.009)], m, 6)


def sandbag(b, x, y, z, rot, m, s=1.0, seed=0):
    with b.at(x=x, y=y, z=z, rot=rot): b.blob(0, 0, 0.075 * s, 0.27 * s, 0.165 * s, 0.085 * s, m, seed, 0.16, 9, 5); b.tube([(0.24 * s, 0, 0.08 * s), (0.33 * s, 0.02, 0.10 * s)], [0.028, 0.045], m, 5); P.lid(b, 5, m)


def panel(b, x0, x1, z0, z1, y, m, wd, t=0.012, r=0.0, frame=None):
    """Stretched banner or board facing the street."""
    P.plate(b, x0, x1, z0, z1, y, m, t, None, r)
    if frame: [bar4(b, p, q, 0.03, 0.045, frame) for p, q in (((x0, y + 0.03, z0), (x1, y + 0.03, z0)), ((x0, y + 0.03, z1), (x1, y + 0.03, z1)))]


def hung(b, P0, P1, P2, P3, mat, n=8, m=3, belly=0.03, sag=0.02, t=0.006):
    """Banner cloth between four corners (lower left, lower right, upper right, upper left), slightly wavy, printed on the front."""
    P0, P1, P2, P3 = (np.asarray(p, float) for p in (P0, P1, P2, P3)); nrm = np.cross(P1 - P0, P3 - P0); nrm /= np.linalg.norm(nrm)
    def f(u, v): p = (P0 * (1 - u) + P1 * u) * (1 - v) + (P3 * (1 - u) + P2 * u) * v; return p + nrm * belly * math.sin(math.pi * u) * (0.35 + 0.65 * math.sin(math.pi * v)) * (1 + 0.45 * math.sin(u * 17 + v * 2)) - np.array([0, 0, sag * math.sin(math.pi * u) * (0.4 + 0.6 * (1 - v))])
    P.cloth2(b, f, n, m, mat, None, t)


def pennant(b, x, y, z, h, col, m, wd, L=0.62, H=0.30, lean=0.0, dirx=1):
    """Little marker flag on a cane."""
    b.tube([(x, y, z), (x + lean * h, y, z + h)], [0.014, 0.010], m, 6, caps=True); X, Z = x + lean * h, z + h
    with b.moving(wind=lambda p: min(1.0, 0.7 * abs(p[0] - X) / L + 0.02)):
        f = lambda u, v: (X + dirx * u * L, y + 0.05 * math.sin(u * 5.0 + 0.4) * u, Z - 0.03 - H / 2 + (v - 0.5) * H * (1 - 0.55 * u) - 0.05 * u * u); P.cloth2(b, f, 5, 2, col, None, 0.005)


def bale(b, x, y, z, rot, wd, L=0.95, W_=0.46, H=0.36, seed=0, loose=34):
    """Bale of straw: bulging between its two strings, which cut in, soft edges, stalks that stick out; loose: how many of them."""
    r = np.random.default_rng(seed); e = lambda q=0.011: r.uniform(-q, q)
    with b.at(x=x, y=y, z=z, rot=rot):
        h = W_ / 2; sec = [(-h + 0.022, 0.004), (-h - 0.006, 0.055), (-h - 0.014, H * 0.52), (-h + 0.002, H - 0.062), (-h + 0.050, H - 0.006), (0, H + 0.018), (h - 0.050, H - 0.006), (h - 0.002, H - 0.062), (h + 0.014, H * 0.52), (h + 0.006, 0.055), (h - 0.022, 0.004)]; tie = [-L * 0.21, L * 0.21]; rows = []; xs = sorted([-L / 2, -L / 2 + 0.030, -L * 0.36, -L * 0.21 - 0.045, *tie, -L * 0.21 + 0.045, 0.0, L * 0.21 - 0.045, L * 0.21 + 0.045, L * 0.36, L / 2 - 0.030, L / 2])
        for x_ in xs:
            end = abs(abs(x_) - L / 2) < 1e-6; at = any(abs(x_ - t) < 1e-6 for t in tie); k = 0.86 if at else 0.90 if end else 1.0; rows.append([(x_ + (e(0.016) if end else 0), yy * k + (0 if at else e()), (zz - H / 2) * (k if zz > 0.1 else 1) + H / 2 + (0 if at or zz < 0.1 else e())) for yy, zz in sec])
        cols = [[rows[i][j] for i in range(len(rows))] for j in range(len(sec))]; skin(b, cols, wd.straw, rnd=float(r.random())); b.face(list(rows[0]), wd.straw, rnd=float(r.random())); b.face(list(rows[-1]), wd.straw, rnd=float(r.random()), flip=True)
        for t in tie: b.tube([(t, yy * 0.875, (zz - H / 2) * (0.875 if zz > 0.1 else 0.99) + H / 2) for yy, zz in sec], 0.0085, wd.twine, 4)
        for i in range(loose):                                                 # stalks that stick out of the upper edges, of the left end and lie around the foot
            k = int(r.integers(6)); o = np.array(((r.uniform(-L / 2, L / 2), -h + 0.035, H - 0.02), (-L / 2 + 0.012, r.uniform(-h, h), H - 0.03), (-L / 2 + 0.012, r.uniform(-h, h), r.uniform(0.04, H)), (r.uniform(-L / 2, L / 2), -h + 0.004, r.uniform(0.03, H * 0.8)), (r.uniform(-L / 2, L / 2), r.uniform(-h, h), H + 0.004), (r.uniform(-L * 0.62, L * 0.6), -h - r.uniform(0.02, 0.12), 0.008))[k]); d = np.array(((0, -0.6, 0.6), (-0.6, 0, 0.6), (-1, 0, 0.1), (0.3, -1, 0.2), (0.9, 0, 0.25), (1, 0.2, 0.03))[k]) + r.normal(0, 0.45, 3) * ((1, 1, 1), (1, 1, 0.02))[k == 5]
            d /= np.linalg.norm(d); s_ = np.cross(d, (0, 0, 1.0) if k == 5 else r.normal(0, 1, 3)); s_ /= np.linalg.norm(s_); l_ = r.uniform(0.08, 0.19); w = 0.0055; rn = float(r.random()); a_, c_ = o - s_ * w, o + s_ * w; t_ = np.cross(2 * s_, d) * 0.0008 / 2; b.face([a_, c_, o + d * l_], wd.stalk, None, rn); b.face([c_ - t_, a_ - t_, o + d * l_ - t_], wd.stalk, None, rn)


# ---------------------------------------------------------------------------------------------------- kickers
def kicker(name, h, angle, col, col2, seed, label):
    b = B(name, seed); wd = W(); line = kick(h, angle); XL = line[-1][0]; hw = 1.2; big = h > 0.9; arrows = [XL * k for k in ((0.34, 0.56) if not big else (0.30, 0.48, 0.66))]; deck = deckmat(name + '_deck', line, col, arrows, seed=seed); planks(b, line, deck); paint = P.timber(name + '_rim', '#b08a5c', 0.3, seed, paint=col, wear=0.45); cream = P.timber(name + '_cream', '#b08a5c', 0.3, seed + 1, paint=CREAM, wear=0.5)
    # steel ramp plate at the foot, lip iron at the top
    plate = S.metal(name + '_plate', '#8d9296', 0.35, seed, gloss=0.40, bare=True); b.quad((-0.24, -1.16, 0.004), (0.02, -1.16, 0.004), (0.02, 1.16, 0.004), (-0.24, 1.16, 0.004), plate); b.quad((-0.24, -1.16, -0.01), (0.02, -1.16, -0.01), (0.02, -1.16, 0.004), (-0.24, -1.16, 0.004), plate)
    a = math.radians(angle); c, s = math.cos(a), math.sin(a); b.quad((XL, -hw, h - 0.036), (XL, hw, h - 0.036), (XL, hw, h), (XL, -hw, h), paint)
    rimboard(b, line, -hw + 0.012, paint, 0.15 if big else 0.13); rimboard(b, line, hw - 0.03, paint, 0.15)
    n = 4 if h < 0.9 else 5 if h < 1.3 else 6; x0 = XL * (0.30 if big else 0.42); xs = [x0 + (XL - 0.07 - x0) * i / (n - 1) for i in range(n)]
    for y, tr in ((-hw + 0.085, True), (0.0, False), (hw - 0.085, True)): truss(b, line, xs, y, wd, wd.frame, 0.075, tr and y < 0, cross=(n - 2,) if y < 0 and not big else ())
    for x in xs[1:]: rbox(b, x - 0.045, x + 0.045, -hw + 0.05, hw - 0.05, at(line, x) - 0.19 - 0.05 * (x == xs[-1]), at(line, x) - 0.055, wd.dark, 0.006, 'fb', 'y')
    beam(b, (XL - 0.03, -hw + 0.12, 0.08), (XL - 0.03, hw - 0.12, at(line, XL) - 0.24), 0.03, 0.09, wd.frame, r=0.004); beam(b, (XL - 0.065, hw - 0.12, 0.08), (XL - 0.065, -hw + 0.12, at(line, XL) - 0.24), 0.03, 0.09, wd.dark, r=0.004)
    under = [(XL * 0.16, 0.0), (XL - 0.1, 0.0)] + [(x, max(0.004, at(line, x) - 0.05)) for x in np.linspace(XL - 0.1, XL * 0.16, 10)]; b.face([(x, hw - 0.14, z) for x, z in under], wd.tar); b.face([(x, hw - 0.13, z) for x, z in under[::-1]], wd.dark, under[::-1], 0.5)      # boards at the far side, cut along the deck: no light from behind
    lo = [(x, z) for x, z in line if x < x0 + 0.01] + [(x0, at(line, x0))]                          # the low wedge is boarded
    for i in range(14):
        xa = XL * 0.13 + i * 0.125
        if xa + 0.12 > x0 - 0.05: break
        zt = min(at(line, xa), at(line, xa + 0.118)) - 0.045
        if zt > 0.03: rbox(b, xa, xa + 0.118, -hw + 0.03, -hw + 0.055, -0.02, zt, cream if i % 2 else paint, 0.004, 'ub', 'z'); y_ = -hw + 0.055; b.face([(xa + 0.118, y_, -0.02), (xa, y_, -0.02), (xa, y_, zt), (xa + 0.118, y_, zt)], wd.dark, [(0, 0), (0, 0.118), (zt, 0.118), (zt, 0)], b.rn[-1])
    # banner or stencilled boards on the high part
    if big:
        band = 0.34 if h < 1.3 else 0.46; xa = next(x for x in np.linspace(XL * 0.3, XL, 200) if at(line, x) - 0.235 - band > 0.13); xc = XL - 0.13; n_ = 12; mt = vinyl(name + '_banner', title(1400, int(1400 * band / ((xc - xa) * 1.05)), col, 'DİK İNİŞ', col2, sub=label)); y = -hw - 0.022; X = np.linspace(xa, xc, n_ + 1); lean = lambda x: math.atan2(at(line, x + 0.02) - at(line, x - 0.02), 0.04)
        def f(u, v): x = xa + (xc - xa) * u; k = lean(x); d = 0.235 + band * (1 - v); return (x + math.sin(k) * d * 0.55, y - 0.010 * math.sin(math.pi * v) * (1 + 0.8 * math.sin(u * 19)), at(line, x) - d + 0.006 * math.sin(u * 40) * (v < 0.5))
        P.cloth2(b, f, n_, 2, mt, None, 0.007)
        for x in np.linspace(0.02, 0.98, 6): p, q = f(x, 1.0), f(x, 0.0); b.tube([(p[0], y - 0.006, p[2] - 0.02), (p[0], y - 0.002, p[2] + 0.10)], 0.006, wd.rope, 4)
        for q in ((0.0, 0.0), (0.33, 0.0), (0.66, 0.0), (1.0, 0.0)): p = f(*q); b.tube([(p[0], y - 0.002, p[2] + 0.02), (p[0], y + 0.04, 0.03)], 0.005, wd.rope, 4)
    else:
        bz = P.timber(name + '_side', '#b08a5c', 0.35, seed + 2, paint=CREAM, wear=0.55)
        xa, xc = xs[1] + 0.02, XL - 0.05
        for j in range(3):
            z0 = 0.075 + j * 0.118; x_ = next((x for x in np.linspace(xa, xc, 40) if at(line, x) - 0.20 > z0 + 0.10), None)
            if x_ is not None and xc - x_ > 0.3: rbox(b, x_, xc, -hw + 0.015, -hw + 0.040, z0, z0 + 0.108, bz, 0.004)
    bolts(b, [(x, at(line, x) - 0.12) for x in xs[1:]], -hw - 0.006, wd.dull)
    for x, y, r, i in ((xs[-1] - 0.25, -hw + 0.02, 6, 1), (xs[-2] + 0.05, -hw + 0.05, -8, 2)) if big else (): sandbag(b, x, y, 0.05, r, wd.sack, 0.95, i)
    fl = P.cloth(name + '_flag', col, CREAM, 'plain', soft=0.35); pennant(b, XL - 0.10, hw + 0.10, h - 0.55, 1.75, fl, wd.dull, wd)
    b.extras = dict(kind='ramp', top=top(line), surf='wood', lip=round(h, 3), angle=angle, half=1.2); return b


def kicker_s(name='kicker_wood_s', seed=101): return kicker(name, 0.62, 17, RED, DEEP, seed, 'KOLAY')
def kicker_m(name='kicker_wood_m', seed=102): return kicker(name, 1.05, 25, RED, DEEP, seed, 'HAVALAN')
def kicker_l(name='kicker_wood_l', seed=103): return kicker(name, 1.50, 31, RED, DEEP, seed, 'BÜYÜK UÇUŞ')


def landing(name='landing_wood', seed=104, h=1.0, angle=22):
    """Landing table: 1.2 m deck, slope of 22°, padded front."""
    b = B(name, seed); wd = W(); line = down(h, angle, 1.2, 2.8, 3.4); XL = line[-1][0]; hw = 1.2

    def fn(q):
        up = q.NG[:, 2] > 0.6; d = q.x - 0.0; o = [(step(d, 0.50, 0.492) * up, RED, 0.45), (step(d, 0.50, 0.492) * (np.floor((q.y + 5 - (d - 0.25) * 0.8) / 0.24) % 2 > 0) * up, CREAM, 0.45), (step(np.abs(np.abs(q.y) - 1.10), 0.058, 0.052) * up * (d > 0.5), CREAM, 0.55)]
        for x in (1.75, 2.35): a = q.x - x + np.abs(q.y) * 0.62; o.append((step(np.abs(a), 0.125, 0.115) * step(np.abs(q.y), 0.70, 0.69) * up, CREAM, 0.60))
        o.append((tyres(q, 0.3, XL) * up, '#2b2725', 0.25)); return o
    planks(b, line, over(P.timber(name + '_w', '#b98d5b', 0.30, seed, wear=0.4), name + '_deck', fn)); paint = P.timber(name + '_rim', '#b08a5c', 0.3, seed, paint=RED, wear=0.45); cream = P.timber(name + '_cream', '#b08a5c', 0.3, seed + 1, paint=CREAM, wear=0.5); rimboard(b, line, -hw + 0.012, paint, 0.15)
    xs = [0.06, 0.75, 1.45, 2.15, 2.85]
    for y in (-hw + 0.085, 0.0, hw - 0.085): truss(b, line, xs, y, wd, wd.frame, 0.075, y < 0, cross=(0,))
    b.quad((0.1, hw - 0.14, 0.0), (XL * 0.8, hw - 0.14, 0.0), (XL * 0.8, hw - 0.14, 0.12), (1.2, hw - 0.14, h - 0.1), wd.tar); b.quad((0.1, hw - 0.14, 0.0), (1.2, hw - 0.14, 0.0), (1.2, hw - 0.14, h - 0.1), (0.1, hw - 0.14, h - 0.1), wd.tar)
    for i in range(12):
        xa = 3.0 + i * 0.125; zt = min(at(line, xa), at(line, xa + 0.118)) - 0.045
        if xa + 0.12 < XL and zt > 0.02: rbox(b, xa, xa + 0.118, -hw + 0.03, -hw + 0.055, -0.02, zt, cream if i % 2 else paint, 0.004, 'ub', 'z')
    # the front that everybody looks at: a crash pad with chevrons, boards around it
    im = poster(1100, 420, RED, lambda im, d: ([d.polygon([(x - 90, 420), (x + 40, 210), (x - 90, 0), (x + 20, 0), (x + 150, 210), (x + 20, 420)], fill=CREAM) for x in range(60, 1200, 220)], d.rectangle([0, 0, 1099, 26], fill=INK), d.rectangle([0, 394, 1099, 419], fill=INK)))
    pad = vinyl(name + '_pad', im, 0.25, 0.4); side = P.plain(name + '_padside', INK, 0.45, 0.4, 0.3, dirt=0.6)
    with b.at(x=0.0, y=0, z=0, rot=-90):
        for i in range(2):
            xa = -1.16 + i * 1.17; w = 1.15; f = lambda u, v, xa=xa, w=w: (xa + u * w, -0.20 * (1 - (2 * u - 1) ** 6 * 0.35) * (1 - (2 * v - 1) ** 6 * 0.45) - 0.012 * math.sin(9 * u + 4 * v), 0.06 + v * 0.78); sid = b._sid(); N, K = 8, 5; G = [[f(i_ / N, j / K) for i_ in range(N + 1)] for j in range(K + 1)]
            for j in range(K):
                for k in range(N): b.face((G[j][k], G[j][k + 1], G[j + 1][k + 1], G[j + 1][k]), pad, [((i + (k + p) / N) / 2, (j + q) / K) for p, q in ((0, 0), (1, 0), (1, 1), (0, 1))], 0.5, False, sid)
            for a, c in (((0, 0), (0, 1)), ((1, 1), (1, 0)), ((0, 1), (1, 1))):
                p, q = f(*a), f(*c); b.quad((p[0], 0, p[2]), (p[0], p[1], p[2]), (q[0], q[1], q[2]), (q[0], 0, q[2]), side) if a[0] == c[0] == 0 else b.quad((p[0], p[1], p[2]), (p[0], 0, p[2]), (q[0], 0, q[2]), (q[0], q[1], q[2]), side) if a[0] == c[0] else b.quad((p[0], p[1], p[2]), (q[0], q[1], q[2]), (q[0], 0, q[2]), (p[0], 0, p[2]), side)
        rbox(b, -1.2, 1.2, -0.035, 0, h - 0.17, h - 0.04, cream, 0.005, 'b')
    bolts(b, [(x, at(line, x) - 0.12) for x in xs[1:]], -hw - 0.006, wd.dull); fl = P.cloth(name + '_flag', RED, CREAM, 'plain', soft=0.35); pennant(b, 0.10, hw + 0.10, h - 0.5, 1.6, fl, wd.dull, wd)
    b.extras = dict(kind='ramp', top=top(line), surf='wood', half=1.2); return b



# ---------------------------------------------------------------------------------------------------- gates across the street
def across(b, x=0.0, y=0.0): return b.at(x=x, y=y, rot=-90)                      # local front (-y) looks at the rider, local x runs from the houses to the street edge


def finish_arch(name='finish_arch', seed=105):
    """Inflatable finish arch: opening 5.9 m wide and 3.9 m high."""
    b = B(name, seed); wd = W(); R = 0.40; H = 4.40; y0, y1 = FAR + 0.10, NEAR + 0.12; half = (y0 - y1) / 2; c = (y0 + y1) / 2
    path = [(-half, 0.0), (-half, 0.72), (-half, 1.44), (-half, 2.16), (-half, 2.88), (-half + 0.05, 3.50), (-half + 0.42, 4.08), (-half + 1.02, H)]; mid = [(x, H) for x in np.linspace(-half + 1.02, half - 1.02, 6)[1:-1]]; path = path + mid + [(-x, z) for x, z in path[::-1]]
    fine = []                                                                    # every chamber is a little fatter in its middle
    for i in range(len(path) - 1): fine += [(path[i], 0.93), (tuple(np.mean([path[i], path[i + 1]], 0)), 1.03)]
    fine.append((path[-1], 0.93)); Pn = np.array([p for p, _ in fine]); ks = [k for _, k in fine]
    im = canvas(2048, 280, RED); d = ImageDraw.Draw(im); checker(d, (0, 0, 420, 280), 4); checker(d, (1628, 0, 2048, 280), 4); write(im, 'FİNİŞ', (1024, 146), 262, CREAM, 'BarlowCondensed-700i', spacing=26, max_width=1080); pic = P.art(im); leg = canvas(256, 1024, RED); d = ImageDraw.Draw(leg); t = canvas(760, 200); write(t, 'DİK İNİŞ', (380, 104), 170, CREAM, 'BarlowCondensed-700i', spacing=8, max_width=720); leg.alpha_composite(t.rotate(90, expand=True), (28, 150)); lp = P.art(leg); base = P.plain('arch_base', RED, 0.42, 0.45, 0.45, vary=0.05, dirt=0.25); zz = [p[1] for p in path[:6]]

    def f(q):
        r = base.f(q); c_ = r['c']; lx = c - q.y; col = np.broadcast_to(C(RED), (q.n, 3)).copy(); k = np.nonzero((np.abs(lx) < half - 1.05) & (q.z > H - 0.62))[0]
        if len(k): t = S.sample(pic, (lx[k] / (half - 1.05) + 1) / 2, np.clip((q.z[k] - (H - 0.355)) / 0.71, 0.01, 0.99), False, 2.6); col[k] = t[:, :3]
        a = np.nonzero((np.abs(lx) > half - 0.6) & (q.z > 0.74) & (q.z < 2.86))[0]
        if len(a): u = (np.abs(lx[a]) - half) * np.sign(lx[a]) / 0.72 + 0.5; t = S.sample(lp, np.clip(u, 0.01, 0.99), (q.z[a] - 0.74) / 2.12, False, 4.0); col[a] = np.where((q.NG[a, 0] < 0.2)[:, None], t[:, :3], col[a])
        for z0, z1 in ((0.0, 0.70), (2.90, 3.50)): k = (np.abs(lx) > half - 0.7) & (q.z > z0) & (q.z < z1); ang = np.arctan2(q.y - np.where(lx > 0, c - half, c + half), q.x); ch = (np.floor(q.z / 0.18) + np.floor(ang / (math.pi / 5))) % 2; col = np.where(k[:, None], np.where((ch > 0)[:, None], C(INK), C(CREAM)), col)
        seam = np.zeros(q.n, np.float32)
        for z in zz: seam = np.maximum(seam, step(np.abs(q.z - z), 0.014, 0.004) * (np.abs(lx) > half - 0.7))
        for m in mid: seam = np.maximum(seam, step(np.abs(lx - m[0]), 0.014, 0.004) * (q.z > 3.8))
        tone = c_ / np.maximum(C(RED), 1e-3); col = sc(col * np.clip(tone, 0.5, 1.35), 1 - 0.32 * seam); wr = q.fbm((14, 14, 14), 3, 0.6, 3) * np.maximum(step(np.abs(seam - 0.5), 0.5, 0.0), 0.15); return dict(c=col, h=0.004 * wr - 0.004 * seam, paint=0.0, rough=np.full(q.n, 0.40, np.float32))
    skinm = Mat('arch_skin', f, avg=C(RED) * 0.9, rough=0.4, spec=0.45, coat=0.40); n = 14; rows = []
    for i in range(len(Pn)):
        t = Pn[min(i + 1, len(Pn) - 1)] - Pn[max(i - 1, 0)]; t = t / np.linalg.norm(t); nn = np.array([-t[1], t[0]]); r = R * ks[i]; rows.append([(Pn[i][0] + nn[0] * r * math.sin(a), r * math.cos(a), max(0.0, Pn[i][1] + nn[1] * r * math.sin(a))) for a in np.arange(n) * 2 * math.pi / n])
    with across(b, 0, c):
        skin(b, rows, skinm, True)
        for s in (-1, 1):                                                       # guy lines with sandbags, base skirt
            x = s * half; b.box(x - 0.42, x + 0.42, -0.42, 0.42, -0.02, 0.035, wd.tar, 'u')
            for t in (-1, 1): b.tube([(x + s * 0.02, t * 0.36, 2.88), (x - s * 0.02, t * 1.25, 0.12)], 0.007, wd.rope, 4); sandbag(b, x - s * 0.02, t * 1.30, 0.0, 70 + 9 * t, wd.sack, 1.0, 3 + t + s); sandbag(b, x - s * 0.06, t * 1.16, 0.10, 100, wd.sack, 0.85, 13 + t + s)
        # blower at the foot on the pavement
        fan = P.plain('blower', CREAM, 0.45, 0.4, 0.3, dirt=0.6); dk = P.plain('blowdark', '#1d1e21', 0.6, 0.3); x = -half - 0.15; b.tube([(x + 0.1, -0.35, 0.30), (x - 0.05, -0.62, 0.30)], [0.17, 0.14], skinm, 10); 
        with b.at(x=x - 0.05, y=-0.80, z=0.30, ry=90): turn(b, [(0.0, -0.13), (0.23, -0.13), (0.25, -0.10), (0.25, 0.10), (0.23, 0.13), (0.10, 0.13), (0.09, 0.10, dk), (0, 0.09, dk)], fan, 16)
        rbox(b, x - 0.26, x + 0.18, -0.98, -0.60, 0.0, 0.06, dk, 0.01, 'u'); b.tube([(x - 0.05, -1.02, 0.50), (x - 0.05, -0.80, 0.60), (x - 0.05, -0.58, 0.50)], 0.013, dk, 6)
    # painted checkered line on the street
    im = canvas(256, 2048, CREAM); checker(ImageDraw.Draw(im), (0, 0, 256, 2048), 24); m = over(S.asphalt('finline_g', '#77736c', cracks=0.0), 'finline', lambda q: [((q.n > 0) * np.ones(q.n), CREAM, 0.50), ((np.floor(q.x / 0.22 + 50) + np.floor(q.y / 0.22 + 50)) % 2, INK, 0.40)]); b.quad((-0.44, NEAR + 0.55, 0.012), (0.44, NEAR + 0.55, 0.012), (0.44, FAR - 0.45, 0.012), (-0.44, FAR - 0.45, 0.012), m)
    b.extras = dict(kind='gate', posts=[NEAR, FAR], clear=3.95); return b


def lattice(b, p, q, s, m, thin, n, r=0.022):
    """Four-tube lattice girder from p to q."""
    M4, L = P.frame(p, q, (0, 0, 1) if abs(np.subtract(q, p)[2]) < 0.5 * np.linalg.norm(np.subtract(q, p)) else (1, 0, 0)); h = s / 2
    with b.at(m=M4):
        for y, z in ((-h, -h), (-h, h), (h, h), (h, -h)): b.tube([(0, y, z), (L, y, z)], r, m, 6, caps=True)
        for i in range(n):
            a, e = L * i / n, L * (i + 1) / n
            for (y0, z0), (y1, z1) in (((-h, -h), (-h, h)), ((h, h), (h, -h)), ((-h, h), (h, h)), ((h, -h), (-h, -h))): b.tube([(a, y0, z0), (e, y1, z1)] if i % 2 else [(a, y1, z1), (e, y0, z0)], r * 0.55, thin, 4)
        for e in (0, L): b.box(e - 0.006, e + 0.006, -h - r, h + r, -h - r, h + r, m)


def gate(name, seed, col, col2, text, sub, icon, H=3.55, band=0.72):
    """Aluminium truss gate with a cloth header and two slim banners at the posts."""
    b = B(name, seed); wd = W(); al = P.shine('alu', '#8d9196', 0.34, 5.0, 0.35); c = (NEAR + FAR) / 2; half = (FAR - NEAR) / 2
    with across(b, 0, c):
        for s in (-1, 1):
            x = s * half; lattice(b, (x, 0, 0.05), (x, 0, H + band + 0.14), 0.22, al, al, 9); rbox(b, x - 0.30, x + 0.30, -0.34, 0.34, 0.0, 0.05, wd.dull, 0.008, 'u'); [sandbag(b, x + dx, dy, 0.05, r, wd.sack, 0.95, int(20 + 7 * dx + 3 * dy)) for dx, dy, r in ((-0.03, -0.27, 5), (0.02, 0.27, -8))]
            bn = poster(300, 1300, col, lambda im, d: (d.polygon([(0, 1300), (0, 980), (300, 820), (300, 1300)], fill=col2), d.line([(0, 965), (300, 805)], fill=CREAM, width=16), glyph(im, 'mountain', (50, 70, 250, 250), CREAM)))
            t = canvas(620, 190); write(t, text, (310, 98), 170, CREAM, 'BarlowCondensed-700i', spacing=4, max_width=600); bn.alpha_composite(t.rotate(90, expand=True), (55, 285)); vm = vinyl(name + '_post', bn, 0.15); vm.dens = 2.6
            hung(b, (x - 0.21, -0.15, 0.55), (x + 0.21, -0.15, 0.55), (x + 0.21, -0.15, 2.95), (x - 0.21, -0.15, 2.95), vm, 3, 6, 0.018, 0.0); [bar4(b, (x - 0.24, -0.145, z), (x + 0.24, -0.145, z), 0.02, 0.028, al) for z in (0.53, 2.97)]
        for z in (H + 0.02, H + band): b.tube([(-half, -0.02, z), (half, -0.02, z)], 0.026, al, 7, caps=True)
        n = 9; [b.tube([(-half + 2 * half * i / n, 0.02, H), (-half + 2 * half * (i + 1) / n, 0.02, H + band)] if i % 2 else [(-half + 2 * half * i / n, 0.02, H + band), (-half + 2 * half * (i + 1) / n, 0.02, H)], 0.014, al, 4) for i in range(n)]
        im = title(2048, 250, col, text, col2, icon=icon, sub=sub); hm = vinyl(name + '_head', im, 0.12); hm.dens = 4.2; hung(b, (-half + 0.16, -0.075, H + 0.03), (half - 0.16, -0.075, H + 0.03), (half - 0.16, -0.075, H + band - 0.01), (-half + 0.16, -0.075, H + band - 0.01), hm, 14, 2, 0.020, 0.0)
        for i in range(9):
            for z in (H + 0.045, H + band - 0.03): x = -half + 0.22 + (2 * half - 0.44) * i / 8; b.box(x - 0.012, x + 0.012, -0.105, -0.070, z - 0.02, z + 0.02, wd.dull, 'bu')
        zt = H + band + 0.15; cols = [RED, CREAM, INK, CREAM, RED]
        for i in range(5): x = -half + 2 * half * i / 4; pennant(b, x, 0.0, zt - 0.06 if i in (0, 4) else H + band, 0.78, P.cloth(f'{name}_f{i % 4}', cols[i], CREAM, 'plain', soft=0.35), al, wd, 0.50, 0.26, 0.0, 1)
    b.extras = dict(kind='gate', posts=[NEAR, FAR], clear=round(H, 2)); return b


def checkpoint_gate(name='checkpoint_gate', seed=106): return gate(name, seed, INK, GREY, 'ARA NOKTA', None, 'bike')
def start_gate(name='start_gate', seed=107): return gate(name, seed, RED, DEEP, 'BAŞLA', None, 'mountain', 3.7)


# ---------------------------------------------------------------------------------------------------- start hut
def start_hut(name='start_hut', seed=108):
    """Start ramp, 3 m high: platform (x 0 … 2.6), slope of 27°, run-out. The marshal's cabin stands behind the riding line, the gate with the
    lettering spans the platform. Rideable."""
    b = B(name, seed); wd = W(); line = down(3.0, 27, 2.6, 3.4, 4.6, 5, 7); XL = line[-1][0]; hw = 1.25; paint = P.timber('hut_red', '#b08a5c', 0.3, seed, paint=RED, wear=0.35); cream = P.timber('hut_cream', '#b08a5c', 0.3, seed + 1, paint=CREAM, wear=0.35); xe = 2.6

    def fn(q):
        up = q.NG[:, 2] > 0.6; o = [(step(np.abs(np.abs(q.y) - 1.13), 0.058, 0.052) * up * (q.y < 1.25), CREAM, 0.5), (step(np.abs(q.x - 2.30), 0.24, 0.232) * up * (np.abs(q.y) < 1.25), RED, 0.35), (step(np.abs(q.x - 2.30), 0.24, 0.232) * (np.floor((q.y + 5) / 0.25) % 2 > 0) * up * (np.abs(q.y) < 1.25), CREAM, 0.35)]
        for x in (4.0, 5.2, 6.4): a = -(q.x - x) - np.abs(q.y) * 0.62 + 0.4; o.append((step(np.abs(a), 0.14, 0.13) * step(np.abs(q.y), 0.72, 0.71) * up, CREAM, 0.55))
        return o + [(tyres(q, 0.6, XL) * up, '#2b2725', 0.25)]
    deck = over(P.timber('hut_w', '#b98d5b', 0.25, seed, wear=0.4), 'hut_deck', fn); planks(b, line, deck, hw); rimboard(b, line, -hw + 0.012, paint, 0.20)
    # platform behind the line for the cabin
    yb = 3.35
    for i in range(18): a = xe * i / 18; rbox(b, a + 0.003, a + xe / 18 - 0.003, hw + 0.03, yb, 2.964, 3.0, deck, 0.005, 'u', 'y')
    xs = [0.07, 0.90, 1.75, 2.60, 3.55, 4.50, 5.45, 6.30]
    for y in (-hw + 0.085, hw - 0.05): truss(b, line, xs, y, wd, wd.frame, 0.09, y < 0, cross=(0, 1, 2, 3))
    for x in xs[:4]: rbox(b, x - 0.045, x + 0.045, yb - 0.12, yb - 0.03, 0, 2.95, wd.frame, 0.006, 'ut', 'z')
    for z in (1.42,):
        rbox(b, 0.02, xe + 0.05, -hw + 0.04, -hw + 0.13, z - 0.05, z + 0.05, wd.frame, 0.006, 'b')
    for x in xs[1:]: rbox(b, x - 0.05, x + 0.05, -hw + 0.05, hw, at(line, x) - 0.24, at(line, x) - 0.055, wd.dark, 0.006, 'fb', 'y')
    b.quad((0.12, hw - 0.12, 0), (XL * 0.85, hw - 0.12, 0), (xe, hw - 0.12, 2.9), (0.12, hw - 0.12, 2.9), wd.tar)
    for i in range(20):
        xa = 7.0 + i * 0.125; zt = min(at(line, xa), at(line, xa + 0.118)) - 0.05
        if xa + 0.12 < XL and zt > 0.02: rbox(b, xa, xa + 0.118, -hw + 0.03, -hw + 0.055, -0.02, zt, cream if i % 2 else paint, 0.004, 'ub', 'z')
    # long banner on the street side
    im = title(1500, 380, RED, 'DİK İNİŞ', DEEP, sub='ŞEHİR SERİSİ  ·  BAŞLANGIÇ'); hung(b, (0.10, -hw - 0.03, 1.55), (3.15, -hw - 0.03, 1.55), (3.15, -hw - 0.03, 2.33), (0.10, -hw - 0.03, 2.33), vinyl('hut_banner', im, 0.15), 8, 2, 0.02, 0.0, 0.008); [b.tube([(x, -hw - 0.035, 2.30), (x, -hw - 0.02, 2.72)], 0.007, wd.rope, 4) for x in (0.12, 1.1, 2.1, 3.1)]; [b.tube([(x, -hw - 0.035, 1.58), (x, -hw + 0.01, 1.44)], 0.007, wd.rope, 4) for x in (0.12, 1.1, 2.1, 3.1)]
    # the end the rider comes from: boarded, race board, steps up at the side
    with b.at(x=0.0, y=0, z=0, rot=-90):
        n = 13
        for i in range(n): z = 0.05 + i * 0.222; rbox(b, -hw - 0.03, hw, -0.030, 0.0, z, z + 0.212, paint if i in (0, 1, 11, 12) else cream, 0.005, 'b')
        im = poster(1200, 900, INK, lambda im, d: (ribbon(im, d, RED, CREAM), glyph(im, 'mountain', (430, 60, 770, 330), CREAM), write(im, 'DİK İNİŞ', (600, 470), 250, CREAM, 'BarlowCondensed-700i', spacing=4, max_width=900), write(im, 'BAŞLANGIÇ', (600, 680), 120, CREAM, 'BarlowCondensed-700', spacing=14, max_width=820))); hung(b, (-1.0, -0.05, 0.72), (1.0, -0.05, 0.72), (1.0, -0.05, 2.22), (-1.0, -0.05, 2.22), vinyl('hut_board', im, 0.15), 5, 3, 0.012, 0.0, 0.008)
        for x, z in ((-1.0, 0.72), (1.0, 0.72), (1.0, 2.22), (-1.0, 2.22)): b.box(x - 0.03, x + 0.03, -0.075, -0.045, z - 0.03, z + 0.03, wd.dull, 'b')
    n = 14; y0, y1 = hw + 0.12, hw + 1.05; run = 0.24                                        # stairs along the street, up to the platform
    for i in range(n): x = -n * run + i * run; z = 3.0 * (i + 1) / (n + 1); rbox(b, x, x + run + 0.03, y0 + 0.04, y1 - 0.04, z - 0.035, z, wd.frame, 0.006, 'b', 'y'); b.box(x + run - 0.02, x + run + 0.002, y0 + 0.05, y1 - 0.05, z, z + 0.17, wd.dark, 'brtu')
    for y in (y0, y1): beam(b, (-n * run - 0.05, y, 0.02), (0, y, 2.86), 0.045, 0.22, wd.frame, r=0.006); 
    for x, z in ((-n * run + 0.1, 0.1), (-n * run / 2, 1.5), (-0.05, 2.9)): rbox(b, x - 0.035, x + 0.035, y1 - 0.02, y1 + 0.05, z, z + 1.05, cream, 0.006, 'u', 'z')
    beam(b, (-n * run + 0.0, y1 + 0.015, 1.18), (0.0, y1 + 0.015, 4.0), 0.05, 0.08, paint, r=0.006); beam(b, (-n * run + 0.0, y1 + 0.015, 0.66), (0.0, y1 + 0.015, 3.48), 0.03, 0.08, cream, r=0.006)
    # cabin with window, clock and lean-to roof
    cy, cz = 1.62, 3.0; x0, x1 = 0.62, 2.48; ch = 2.05
    with b.at(z=cz):
        n = 9; hole = (1.02, 2.08, 0.86, 1.62)
        for i in range(n):
            z = i * 0.232; zt = min(z + 0.224, ch); parts = [(x0, x1)] if zt <= hole[2] + 0.01 or z >= hole[3] - 0.01 else [(x0, hole[0]), (hole[1], x1)]
            for a, c in parts: rbox(b, a, c, cy - 0.025, cy, z, zt, paint if i < 3 else cream, 0.005, 'b')
        for i in range(n): z = i * 0.232; [rbox(b, x0 - 0.0, x0 + 0.025, cy, yb - 0.05, z, min(z + 0.224, ch + 0.2), paint if i < 3 else cream, 0.005, 'r', 'y')]
        for x in (x0 - 0.02, x1 - 0.05): rbox(b, x, x + 0.07, cy - 0.045, cy + 0.03, 0, ch + 0.05, wd.frame, 0.006, 'ub', 'z')
        a, c, z0, z1 = hole; dark = P.plain('hut_dark', '#2b221c', 0.9, 0.1); b.box(x0 + 0.05, x1 - 0.03, cy + 0.02, yb - 0.1, 0.02, ch, dark, 'fr'); b.quad((x0 + .05, yb - .12, 0), (x1, yb - .12, 0), (x1, yb - .12, ch), (x0 + .05, yb - .12, ch), dark)
        for p, q in (((a - 0.04, z0), (c + 0.04, z0)), ((a - 0.04, z1), (c + 0.04, z1)), ((a, z0), (a, z1)), ((c, z0), (c, z1))): beam(b, (p[0], cy - 0.02, p[1]), (q[0], cy - 0.02, q[1]), 0.07, 0.055, cream, up=(0, -1, 0) if p[0] == q[0] else (0, 0, 1), r=0.005)
        rbox(b, a - 0.10, c + 0.10, cy - 0.24, cy + 0.10, z0 - 0.03, z0 + 0.005, wd.frame, 0.006); [turn_at(b, a + 0.22 + 0.33 * i, cy - 0.12, z0 + 0.005, [(0.036, 0), (0.042, 0.09), (0.035, 0.088), (0, 0.075)], P.plain('hut_cup', [RED, CREAM, INK][i], 0.4, 0.4, 0.4), 9) for i in range(3)]
        im = canvas(256, 256, CREAM); d = ImageDraw.Draw(im); d.ellipse((4, 4, 251, 251), fill=CREAM, outline=INK, width=16); [d.line([(128 + 96 * math.sin(t), 128 - 96 * math.cos(t)), (128 + 108 * math.sin(t), 128 - 108 * math.cos(t))], fill=INK, width=9) for t in np.arange(12) * math.pi / 6]; d.line([(128, 128), (128, 48)], fill=INK, width=11); d.line([(128, 128), (180, 158)], fill=RED, width=13)
        with b.at(x=1.55, y=cy - 0.03, z=1.86, rx=90): turn(b, [(0.165, 0), (0.17, 0.035), (0.150, 0.045)], paint, 18)
        b.face([(1.55 + 0.152 * math.cos(t), cy - 0.072, 1.86 + 0.152 * math.sin(t)) for t in np.arange(18) * math.pi / 9], P.printed('hut_clock', im, 0.05, 0.3, 0.6), [(0.5 + 0.5 * math.cos(t), 0.5 + 0.5 * math.sin(t)) for t in np.arange(18) * math.pi / 9])
        roof = S.metal('hut_roof', '#b9c0c2', 0.25, 6, gloss=0.4, bare=True, ribs=0.09, rib_depth=0.02, along='v'); s = lambda y: ch + 0.02 + 0.20 * (y - cy + 0.45) / 2.2; ya, yc = cy - 0.62, yb + 0.10; b.quad((x0 - 0.22, ya, s(ya)), (x1 + 0.22, ya, s(ya)), (x1 + 0.22, yc, s(yc)), (x0 - 0.22, yc, s(yc)), roof); b.quad((x0 - 0.22, yc, s(yc) - 0.03), (x1 + 0.22, yc, s(yc) - 0.03), (x1 + 0.22, ya, s(ya) - 0.03), (x0 - 0.22, ya, s(ya) - 0.03), dark)
        n = 22; z = P.scallop(x0 - 0.22, x1 + 0.22, -0.16, 9, 0.06, 4) if hasattr(P, 'scallop') else None; rbox(b, x0 - 0.24, x1 + 0.24, ya - 0.03, ya, s(ya) - 0.15, s(ya) + 0.02, paint, 0.006, 'b'); beam(b, (x0 - 0.23, ya, s(ya) - 0.06), (x0 - 0.23, yc, s(yc) - 0.06), 0.03, 0.14, paint, r=0.005)
        for x in (x0 + 0.05, x1 - 0.05): beam(b, (x, cy - 0.03, ch - 0.45), (x, ya + 0.06, s(ya) - 0.10), 0.05, 0.05, wd.frame, r=0.005)
        # railing at the back edge of the platform left of the cabin
        rbox(b, 0.0, 0.07, yb - 0.09, yb - 0.02, 0, 1.0, cream, 0.006, 'u', 'z'); beam(b, (0, yb - 0.05, 1.0), (x0, yb - 0.05, 1.0), 0.05, 0.08, paint, r=0.006)
        # gate over the platform: two posts, header towards the rider, flags
        with across(b, 2.30, 0.0):
            for x in (-1.40, 1.44): rbox(b, x - 0.055, x + 0.055, -0.055, 0.055, -0.15 if x < 0 else -3.0, 2.95, wd.frame, 0.008, 'u', 'z'); beam(b, (x, 0, 2.25), (x - math.copysign(0.45, x), 0, 2.66), 0.05, 0.08, wd.frame, r=0.005)
            rbox(b, -1.62, 1.64, -0.05, 0.05, 2.62, 2.70, wd.frame, 0.006); rbox(b, -1.62, 1.64, -0.05, 0.05, 3.28, 3.36, wd.frame, 0.006); im = title(1500, 270, RED, 'DİK İNİŞ', DEEP); b.quad((-1.56, -0.045, 2.70), (1.58, -0.045, 2.70), (1.58, -0.045, 3.28), (-1.56, -0.045, 3.28), vinyl('hut_head', im, 0.15)); b.box(-1.56, 1.58, -0.040, 0.03, 2.70, 3.28, paint, 'f')
            for i, cl in enumerate((RED, CREAM, INK)): pennant(b, -1.45 + 1.46 * i, 0, 3.34, 0.75, P.cloth(f'hut_f{i}', cl, CREAM, 'plain', soft=0.35), wd.dull, wd, 0.52, 0.28)
    bale(b, 3.7, 1.75, 0, 8, wd, seed=1); bale(b, 4.72, 1.80, 0, -4, wd, seed=2); bale(b, 4.2, 1.77, 0.355, 3, wd, seed=3); bale(b, 5.75, 1.75, 0, 6, wd, seed=4)
    b.extras = dict(kind='ramp', top=top(line), surf='wood', half=1.2, gate=2.3); return b



# ---------------------------------------------------------------------------------------------------- garage with a rideable roof
def felt(name, xs):
    """Bitumen sheets across the roof: overlaps, patches, dust, a worn landing mark."""
    def f(q):
        k = np.searchsorted(xs, q.x); d = np.min(np.abs(q.x[:, None] - np.asarray(xs)[None]), 1); r = rand(k, seed=5); n = q.fbm(1.3, 5, 0.62, 3); fi = q.fbm(110, 2, 0.5, 4); f1, _, g, _ = cells(np.column_stack([q.x, q.y]).astype(np.float32), 0.010, 0.95, 5); c = sc(mix(C('#6d7272'), C('#8b8f8a'), r), (0.80 + 0.34 * n) * (0.78 + 0.44 * g) * (0.94 + 0.12 * fi)); lap = step(d, 0.075, 0.068); c = sc(c, 1 - 0.18 * lap); tar = step(np.abs(d - 0.075) + (q.fbm(24, 3, 0.6, 6) - 0.5) * 0.016, 0.010, 0.004); c = mix(c, C('#222325'), tar * 0.85); h = 0.0012 * g + 0.004 * lap + 0.002 * tar
        for px, py, pw, ph in ((2.75, -0.55, 0.55, 0.42), (6.15, 0.35, 0.75, 0.50), (8.15, -0.75, 0.42, 0.40)): e = np.maximum(np.abs(q.x - px) - pw / 2, np.abs(q.y - py) - ph / 2) + (q.fbm(6, 3, 0.6, 7) - 0.5) * 0.03; k = step(e, 0.006, -0.006); c = mix(c, sc(np.broadcast_to(C('#4b4e50'), (q.n, 3)), 0.8 + 0.4 * g), k); c = mix(c, C('#1d1e20'), step(np.abs(e - 0.012), 0.016, 0.008) * 0.8); h = h + 0.004 * k
        dust = step(q.fbm(0.8, 5, 0.65, 8) + 0.20 * step(q.y, 0.8, 1.6) - 0.12 * step(np.abs(q.y), 0.6, 0.2), 0.48, 0.76); c = mix(c, sc(np.broadcast_to(C('#a3947c'), (q.n, 3)), 0.8 + 0.3 * fi), dust * 0.60); return dict(c=c, h=h, paint=0.0, rough=np.full(q.n, 0.88, np.float32))
    return Mat(name, f, avg='#7c807d', rough=0.88, spec=0.25)


def flyer(n=1400, tilt=17):
    """Rider and downhill bike in the air, painted flat in five colours with a dark contour, as sprayers do it → picture n x n"""
    k = 2; S_ = n * k; f = S_ / 1400; ink, cream, red, blue, gold = '#1b2230', '#f6e7c3', '#d8462c', '#2f8f96', '#f2b33d'; L = []
    def limb(p, w, c): L.append((np.asarray(p, float), np.broadcast_to(np.asarray(w, float), len(p)), c, False))
    def poly(p, c): L.append((np.asarray(p, float), None, c, False))
    def ring_(x, y, r, w, c): L.append(((x, y, r), w, c, True))
    RW, FW, BB, HT, HB = (330, 1010), (1010, 1010), (610, 1020), (842, 640), (868, 735); hip, sho = np.array((455, 545.)), np.array((728, 392.))
    # far side: arm and leg
    limb([sho + (26, 14), (880, 470), (862, 610)], [84, 62, 46], '#c9b88f'); limb([hip + (30, 20), (560, 800), (505, 985)], [130, 92, 58], '#16405a'); limb([(468, 1010), (575, 1002)], 40, ink)
    # wheels
    for x, y in (RW, FW): ring_(x, y, 190, 46, ink); ring_(x, y, 146, 9, cream); [limb([(x + 20 * math.cos(q), y + 20 * math.sin(q)), (x + 142 * math.cos(q), y + 142 * math.sin(q))], 5, cream) for q in np.arange(0, 6.28, math.pi / 8)]; ring_(x, y, 30, 30, ink); ring_(x, y, 84, 9, ink)
    # frame: swing arm, shock, main triangle; fork with two crowns
    limb([RW, (470, 895), (585, 860)], [26, 30, 34], cream); limb([RW, BB], [26, 34], cream); limb([(560, 850), (660, 790)], 30, red); limb([BB, (560, 850), (532, 735)], [54, 44, 34], blue); limb([(545, 775), HT], [34, 42], blue); limb([BB, (740, 860), HB], [60, 58, 54], blue); limb([HT, HB], 58, blue); limb([(470, 722), (520, 706), (598, 716)], [18, 30, 16], ink)
    limb([(848, 600), (900, 740)], 40, gold); limb([(895, 725), FW], [46, 40], cream); limb([(822, 612), (890, 596)], 26, ink); limb([(872, 700), (916, 690)], 26, ink); limb([(790, 566), (880, 588)], [26, 22], ink)
    ring_(*BB, 62, 14, ink); limb([BB, (700, 1075)], 26, ink)
    # near side: leg, shoe, body, arm
    limb([hip + (6, 16), (742, 760), (722, 1010)], [150, 108, 64], '#1c4f63'); limb([(706, 800), (762, 770)], [74, 84], ink); limb([(655, 1052), (715, 1040), (800, 1066)], [44, 50, 34], ink)
    poly([(388, 520), (440, 460), (560, 392), (668, 334), (738, 330), (786, 372), (782, 440), (700, 500), (600, 560), (520, 625), (430, 632), (384, 588)], cream); limb([(470, 470), (560, 560)], 34, red); limb([(508, 446), (595, 534)], 16, red)
    limb([sho, (806, 520), (836, 596)], [98, 72, 50], '#e8622e'); limb([(792, 500), (812, 536)], [80, 72], ink); limb([(812, 574), (858, 600)], [56, 52], ink)
    # full-face helmet: shell, chin bar, goggles, peak
    limb([(772, 330), (800, 300)], 80, ink); c, r = np.array((836, 246.)), 104; q = np.linspace(0, 2 * math.pi, 40); poly(np.column_stack([c[0] + r * 1.08 * np.cos(q), c[1] + r * np.sin(q)]), blue); poly([(800, 300), (900, 262), (972, 300), (978, 338), (930, 366), (830, 356)], blue); poly([(862, 216), (946, 214), (958, 262), (884, 284), (858, 258)], ink); poly([(872, 226), (936, 224), (944, 254), (886, 270)], '#8fd0d6'); poly([(800, 160), (880, 138), (1016, 150), (1022, 170), (940, 186), (872, 206), (790, 206)], ink); poly([(748, 262), (736, 214), (770, 172), (792, 196), (786, 250)], cream); limb([(908, 306), (948, 310)], 9, ink); limb([(904, 328), (944, 332)], 9, ink)
    def paint(im, grow, col=None):
        d = ImageDraw.Draw(im)
        for g, w, c, round_ in L:
            c = col or c
            if round_: x, y, r_ = (v * f for v in g); d.ellipse((x - r_ - grow, y - r_ - grow, x + r_ + grow, y + r_ + grow), outline=c, width=int(w * f + 2 * grow)); continue
            g = g * f
            if w is None: d.polygon([tuple(p) for p in g], fill=c); grow and d.line([tuple(p) for p in (*g, g[0], g[1])], fill=c, width=int(2 * grow), joint='curve'); continue
            for a_, b_, wa, wb in zip(g, g[1:], w, w[1:]):
                e = b_ - a_; e = np.array((-e[1], e[0])) / max(1e-6, np.hypot(*e)); ra, rb = wa * f / 2 + grow, wb * f / 2 + grow; d.polygon([tuple(a_ + e * ra), tuple(b_ + e * rb), tuple(b_ - e * rb), tuple(a_ - e * ra)], fill=c); [d.ellipse((*(p - q_), *(p + q_)), fill=c) for p, q_ in ((a_, ra), (b_, rb))]
    im = canvas(S_, S_); paint(im, 15 * f, ink); paint(im, 0); return im.rotate(tilt, resample=Image.BICUBIC, center=(S_ * .48, S_ * .55)).resize((n, n), Image.LANCZOS)


def mural(w=1600, h=880):
    """Wall painting of the left end: sun, hills of roofs, a flying bike."""
    im = canvas(w * 2, h * 2, '#f2b33d'); d = ImageDraw.Draw(im); W2, H2 = w * 2, h * 2; cx, cy = W2 * 0.60, H2 * 0.52
    for i in range(24): a, c = i * math.pi / 12, (i + 0.5) * math.pi / 12; d.polygon([(cx, cy), (cx + 3000 * math.cos(a), cy + 3000 * math.sin(a)), (cx + 3000 * math.cos(c), cy + 3000 * math.sin(c))], fill='#ee9130')
    d.ellipse((cx - 560, cy - 560, cx + 560, cy + 560), fill='#f6e7c3'); d.ellipse((cx - 480, cy - 480, cx + 480, cy + 480), fill='#d8462c')
    def roofs(y, k, col, win, seed, s):
        r = np.random.default_rng(seed); x = -50
        while x < W2: ww = int(r.integers(int(150 * s), int(280 * s))); hh = int(r.integers(int(60 * s), int(260 * s))); d.rectangle((x, y - hh, x + ww, H2), fill=col); d.polygon([(x - 14, y - hh), (x + ww / 2, y - hh - 80 * s), (x + ww + 14, y - hh)], fill=k); [d.rectangle((x + ww * u, y - hh + 40 * s, x + ww * u + 34 * s, y - hh + 100 * s), fill=win) for u in (0.18, 0.58)]; x += ww + int(r.integers(0, 14))
    roofs(H2 * 0.86, '#8c3a2a', '#2f7f86', '#f4d58a', 3, 1.25); roofs(H2 * 1.03, '#5a241c', '#1c4f63', '#f6e7c3', 5, 1.45)
    t = flyer(1400); im.alpha_composite(t, (int(cx - 740), int(cy - 880)))
    write(im, 'UÇ!', (W2 * 0.175, H2 * 0.36), 760, '#f6e7c3', 'BarlowCondensed-700i', max_width=860, stroke=26, stroke_color='#1b2230'); return im.resize((w, h), Image.LANCZOS)


def garage_roof(name='garage_roof', seed=109):
    """Row of three garages, 9.4 m long; ORIGIN AT THE LEFT END OF THE ROOF: z = 0 is the flat roof, the street lies 2.3 m below (walls go down to
    -4.6 for steep streets). Behind the riding line: water tank, laundry chair, plants."""
    b = B(name, seed); wd = W(); L = 9.4; yf, yr = -1.36, 2.75; zb = -4.6; wall = S.plaster('garage_wall', '#efeae0', 0.55, 'brick', seed, 1.2); conc = S.concrete('garage_slab', '#b3ada1', 0.0, 0.0, 0.6, 3); trim = S.metal('garage_trim', '#7d8587', 0.35, 4, gloss=0.4, bare=True); g0 = -2.3
    grey = P.timber('gar_door', '#8a6a48', 0.5, 7, paint='#3f6f77', wear=0.5); white = P.timber('gar_frame', '#8a6a48', 0.4, 8, paint='#e9e2d2', wear=0.5); dark = P.plain('gar_dark', '#2a2622', 0.9, 0.1); sheets = [1.02, 2.05, 3.07, 4.10, 5.12, 6.15, 7.17, 8.20, 9.22]
    # roof: felt, kerb of folded steel (3 cm), slab
    roof = over(felt('gar_felt', sheets), 'gar_roof', lambda q: [(step(q.x, 0.50, 0.49) * step(np.abs(q.y), 1.28, 1.27), RED, 0.50), (step(q.x, 0.50, 0.49) * step(np.abs(q.y), 1.28, 1.27) * (np.floor((q.y + 5 - (q.x - 0.25) * 0.8) / 0.32) % 2 > 0), CREAM, 0.50), *[(step(np.abs(q.x - x0 + np.abs(q.y) * 0.62), 0.14, 0.13) * step(np.abs(q.y), 0.72, 0.71), CREAM, 0.62) for x0 in (1.9, 2.75, 3.6)], (tyres(q, 0.2, L), '#232323', 0.25)])
    n = 8; X = np.linspace(0, L, n + 1)
    for i in range(n): b.quad((X[i], yf, 0), (X[i + 1], yf, 0), (X[i + 1], 1.45, 0), (X[i], 1.45, 0), roof, 0.5); b.quad((X[i], 1.45, 0), (X[i + 1], 1.45, 0), (X[i + 1], yr, 0), (X[i], yr, 0), roof, 0.5)
    rbox(b, 0.0, L, yf - 0.09, yf + 0.02, -0.17, 0.028, trim, 0.012, 'b'); rbox(b, -0.10, 0.012, yf - 0.09, yr, -0.17, -0.002, trim, 0.012, 'r', 'y'); b.box(0.02, L, yf - 0.03, yr, -0.24, -0.10, conc, 'tb'); b.quad((0.02, yf + 0.10, -0.24), (L, yf + 0.10, -0.24), (L, yf - 0.03, -0.24), (0.02, yf - 0.03, -0.24), conc)          # (and the strip that stands out over the doors is closed below)
    b.quad((0.06, yr, zb), (L, yr, zb), (L, yf + 0.10, zb), (0.06, yf + 0.10, zb), conc)          # underside: where the street falls away one looks up at it from far below
    # front wall with three openings
    doors = [(0.62, 3.12), (3.62, 6.02), (6.52, 8.92)]; zt = -0.42; x0 = 0.06; b.wall(x0, L, zb, -0.2, yf + 0.10, [(a, c, zb, zt) for a, c in doors], wall, 0.16)
    with b.at(x=x0, y=0, rot=-90): b.wall(-yr, -(yf + 0.10), zb, -0.17, 0, [], wall)
    for a, c in doors: rbox(b, a - 0.09, c + 0.09, yf + 0.05, yf + 0.12, zt, zt + 0.13, conc, 0.008, 'b'); [rbox(b, x - 0.045, x + 0.045, yf + 0.065, yf + 0.12, zb, zt, white, 0.006, 'bu', 'z') for x in (a, c)]
    # 1: roller door with a painted tag
    a, c = doors[0]; tag = canvas(1200, 620); d = ImageDraw.Draw(tag); write(tag, 'YOKUŞ', (600, 300), 430, CREAM, 'BarlowCondensed-700i', max_width=1060, stroke=22, stroke_color='#1b2230'); write(tag, 'AŞAĞI', (690, 505), 190, '#efe6d2', 'BarlowCondensed-700i', max_width=600, stroke=14, stroke_color='#1b2230'); [d.line([(x, 420 + 30 * (x % 3)), (x, 540)], fill=CREAM, width=9) for x in (170, 330, 915)]; ti = P.art(tag); rb = S.metal('gar_roller', '#7fa3a8', 0.40, 8, gloss=0.45)
    def paintf(q, a=a, c=c):
        r = rb.f(q); u, v = (q.x - a - 0.1) / (c - a - 0.2), (q.z + 2.20) / 1.55; k = np.nonzero((u > 0) & (u < 1) & (v > 0) & (v < 1))[0]; cc = r['c']
        if len(k): t = S.sample(ti, u[k], v[k], False, 4); w = np.zeros(q.n, np.float32); w[k] = t[:, 3] * 0.93; pc = cc.copy(); pc[k] = t[:, :3]; cc = mix(cc, pc, w)
        return dict(r, c=cc)
    rl = Mat('gar_rollerp', paintf, avg=rb.avg, rough=0.45, spec=0.5); ys = yf + 0.20; z = zt; ns = 27
    for i in range(ns): za, zc = zt - (i + 1) * 0.095, zt - i * 0.095; P.skin(b, [[(a, ys, za), (c, ys, za)], [(a, ys - 0.024, za + 0.022), (c, ys - 0.024, za + 0.022)], [(a, ys - 0.024, zc - 0.022), (c, ys - 0.024, zc - 0.022)], [(a, ys, zc), (c, ys, zc)]] if i < ns - 1 else [[(a, ys, zb), (c, ys, zb)], [(a, ys, zc), (c, ys, zc)]], rl)
    rbox(b, (a + c) / 2 - 0.12, (a + c) / 2 + 0.12, ys - 0.06, ys - 0.02, -1.72, -1.68, wd.dull, 0.006)
    # 2: open workshop: bench, wheels and a bike frame on the wall, a warm lamp
    a, c = doors[1]; yi = 1.55; inn = S.plaster('gar_in', '#cfc4ab', 0.5, 'brick', 4, 1.2, tint=False); b.quad((a, yi, zb), (c, yi, zb), (c, yi, zt), (a, yi, zt), inn); b.quad((a, yf + .26, zb), (a, yi, zb), (a, yi, zt), (a, yf + .26, zt), inn); b.quad((c, yi, zb), (c, yf + .26, zb), (c, yf + .26, zt), (c, yi, zt), inn); b.quad((a, yf + .26, zt), (a, yi, zt), (c, yi, zt), (c, yf + .26, zt), dark); fl = S.concrete('gar_floor', '#8d877c', 0, 0, 0.9, 6); b.quad((a, yf + .1, g0 - 0.03), (c, yf + .1, g0 - 0.24), (c, yi, g0 - 0.24), (a, yi, g0 - 0.03), fl)
    zf = g0 - 0.2; rbox(b, a + 0.12, a + 1.55, yi - 0.55, yi - 0.03, zf + 0.84, zf + 0.90, wd.frame, 0.008); [rbox(b, x, x + 0.07, yi - 0.5, yi - 0.43, zf - 0.1, zf + 0.84, wd.dark, 0.006, 'ut', 'z') for x in (a + 0.16, a + 1.44)]; rbox(b, a + 0.2, a + 0.62, yi - 0.45, yi - 0.12, zf + 0.90, zf + 1.12, P.plain('toolbox', RED, 0.4, 0.5, 0.4), 0.02); b.tube([(a + 0.3, yi - 0.28, zf + 1.12), (a + 0.32, yi - 0.28, zf + 1.18), (a + 0.50, yi - 0.28, zf + 1.18), (a + 0.52, yi - 0.28, zf + 1.12)], 0.010, wd.dull, 5); [turn_at(b, a + 0.80 + 0.15 * i, yi - 0.24, zf + 0.90, [(0.045, 0), (0.05, 0.14), (0.05, 0.16), (0, 0.165)], P.plain(f'gcan{i}', k, 0.4, 0.4, 0.3, dirt=0.6), 9) for i, k in enumerate(('#1f5f8f', '#e7dfcc', '#c98a2b', '#3e6b45'))]
    from kit_street_things import bike_wheel, Set
    s_ = Set()
    for x, z in ((a + 1.95, -0.98), (a + 1.32, -0.95)):
        with b.at(x=x, y=yi - 0.05, z=z, scale=0.95): bike_wheel(b, 0, 0, 0.30, s_, s_.steel, 18, 10)
    fr = P.plain('gframe', '#1c7f86', 0.3, 0.5, 0.6); [b.tube([(a + 0.30 + p[0], yi - 0.05, -1.05 + p[1]), (a + 0.30 + q[0], yi - 0.05, -1.05 + q[1])], 0.018, fr, 6) for p, q in (((0, 0.0), (0.18, 0.42)), ((0.18, 0.42), (0.62, 0.40)), ((0.62, 0.40), (0.22, 0.0)), ((0.18, 0.42), (0.22, 0.0)), ((0, 0), (0.22, 0.0)))]
    tyre = P.rubber('gtyre'); [b.lathe([(0.19, z), (0.30, z + 0.02), (0.31, z + 0.09), (0.19, z + 0.12), (0.17, z + 0.06)], tyre, 16, c - 0.42, 0.75) for z in (zf - 0.02, zf + 0.10, zf + 0.22)]; bulb = P.lampglass('gbulb', '#ffd49a', 5.0); b.tube([((a + c) / 2, 0.4, zt), ((a + c) / 2, 0.4, zt - 0.30)], 0.006, dark, 4); turn_at(b, (a + c) / 2, 0.4, zt - 0.40, [(0.17, 0.0), (0.05, 0.10), (0.02, 0.12), (0, 0.12)], P.plain('gshade', '#3e6b45', 0.4, 0.5, 0.5), 12); P.spheroid(b, (a + c) / 2, 0.4, zt - 0.40, 0.045, bulb, 8, 4, top=False); b.light((a + c) / 2, 0.4, zt - 0.44, '#ffcf94', 5.0 if P.night() else 1.6, 0.05)
    for s in (0,): rbox(b, a + 0.02, a + 0.62, yf - 0.55, yf - 0.50, zb + 1.8, zt - 0.03, grey, 0.006, '', 'z') if False else None
    # one leaf stands open towards the street, so that it is seen from behind the rider
    with b.at(x=a + 0.03, y=yf + 0.06, rot=-112): [rbox(b, 0.02 + i * 0.145, 0.158 + i * 0.145, -0.02, 0.02, g0 - 0.16, zt - 0.03, grey, 0.005, 'u', 'z') for i in range(8)]; [rbox(b, 0.02, 1.18, -0.045, -0.02, z, z + 0.12, white, 0.005, 'b') for z in (g0 + 0.10, -0.75)]; beam(b, (0.08, -0.032, g0 + 0.24), (1.10, -0.032, -0.77), 0.025, 0.11, white, r=0.004)
    # 3: timber double door with small panes
    a, c = doors[2]; m_ = (a + c) / 2; pg = S.glass('gar_glass', 'dark', 0.0, 3)
    for k, (p, q) in enumerate(((a + 0.05, m_ - 0.01), (m_ + 0.01, c - 0.05))):
        w_ = (q - p) / 8; [rbox(b, p + i * w_ + 0.002, p + (i + 1) * w_ - 0.002, yf + 0.19, yf + 0.23, zb, -1.02 if 0 < i < 7 else zt - 0.02, grey, 0.005, 'ub', 'z') for i in range(8)]; rbox(b, p + w_, q - w_, yf + 0.19, yf + 0.23, zt - 0.10, zt - 0.02, grey, 0.005, 'b'); b.quad((p + w_, yf + 0.225, -1.03), (q - w_, yf + 0.225, -1.03), (q - w_, yf + 0.225, zt - 0.09), (p + w_, yf + 0.225, zt - 0.09), pg)
        for i in (1, 2, 3): x = p + w_ + (q - p - 2 * w_) * i / 4; b.box(x - 0.012, x + 0.012, yf + 0.20, yf + 0.225, -1.02, zt - 0.10, white, 'butl' if 0 else 'but')
        for z in (-1.18, g0 + 0.18): rbox(b, p + 0.01, q - 0.01, yf + 0.165, yf + 0.19, z, z + 0.13, white, 0.005, 'b')
        for z in (-1.12, g0 + 0.24): x = p if k == 0 else q; s = 1 if k == 0 else -1; b.box(min(x, x + s * 0.42), max(x, x + s * 0.42), yf + 0.155, yf + 0.166, z - 0.022, z + 0.022, wd.dull, 'b')
    rbox(b, m_ - 0.06, m_ + 0.06, yf + 0.13, yf + 0.17, -1.62, -1.55, wd.dull, 0.008)
    # sign that stands out, lamps, house numbers, downpipe
    im = poster(560, 420, INK, lambda im, d: (d.rectangle((14, 14, 545, 405), outline=CREAM, width=10), glyph(im, 'bike', (150, 18, 410, 278), CREAM, 17), write(im, 'TAMİR', (280, 330), 150, CREAM, 'BarlowCondensed-700', spacing=6, max_width=480))); si = P.printed('gar_sign', im, 0.25, 0.4, 0.4, 0.6 if P.night() else 0.0)
    with b.at(x=3.37, y=yf + 0.10, z=-0.98, rot=-90): b.quad((0.10, -0.02, 0), (0.74, -0.02, 0), (0.74, -0.02, 0.48), (0.10, -0.02, 0.48), si); rbox(b, 0.085, 0.755, -0.018, 0.02, -0.015, 0.495, wd.dull, 0.008, 'f'); b.tube([(0, 0, 0.56), (0.80, 0, 0.56)], 0.014, wd.dull, 6, caps=True); [b.tube([(x, 0, 0.56), (x, 0, 0.49)], 0.006, wd.dull, 4) for x in (0.18, 0.66)]
    for x in (6.27,):
        turn_at(b, x, yf - 0.16, -0.62, [(0.15, 0.0), (0.05, 0.09), (0.03, 0.13), (0, 0.13)], P.plain('gshade', '#3e6b45', 0.4, 0.5, 0.5), 14); P.spheroid(b, x, yf - 0.16, -0.62, 0.045, bulb, 8, 4, top=False); b.tube([(x, yf + 0.1, -0.60), (x, yf + 0.02, -0.42), (x, yf - 0.14, -0.40), (x, yf - 0.16, -0.50)], 0.012, wd.dull, 6)
        if P.night(): b.light(x, yf - 0.16, -0.68, '#ffcf94', 6.0, 0.05)
    # left end wall: painting, gutter pipe, gas meter, tyres that protect the wall
    mu = P.printed('gar_mural', mural(), 0.42, 0.85); mu.f = _chipped(mu.f, wall); mu.dens = 4.4
    with b.at(x=x0 - 0.004, y=0, rot=-90): u0, u1 = -yr + 0.38, -(yf + 0.10) - 0.10; b.quad((u0, 0, -2.16), (u1, 0, -2.16), (u1, 0, -0.27), (u0, 0, -0.27), mu)
    zi = S.metal('gar_pipe', '#8f9a9c', 0.25, 9, gloss=0.4, bare=True); b.tube([(x0 - 0.06, 2.58, -0.10), (x0 - 0.06, 2.58, zb + 1)], 0.045, zi, 9); [b.box(x0 - 0.115, x0 + 0.01, 2.52, 2.64, z, z + 0.025, zi, 'r') for z in (-0.7, -1.7)]; rbox(b, x0 - 0.02, x0 + 0.02, yf + 0.075, yf + 0.16, -2.6, -0.2, conc, 0.01, '', 'z') if False else None
    st = P.rubber('gstack', '#2a2b2e', 24, 0.6); cols = (None, CREAM, None)
    for j, (y, k) in enumerate(((-0.98, 3), (-0.36, 4), (0.26, 3), (0.88, 2))):
        for i in range(k): m__ = st if (i + j) % 2 else P.plain('tyre_red', '#b5301f', 0.7, 0.3, dirt=0.7); b.lathe([(0.17, 0.0), (0.27, 0.0), (0.302, 0.035), (0.302, 0.135), (0.27, 0.17), (0.17, 0.17), (0.155, 0.09)], m__, 16, x0 - 0.34 + 0.02 * math.sin(i * 5 + j), y, g0 - 0.02 + i * 0.172)
    _garage_end(b, L, yf, yr, zb, wall, conc, trim, zi, white, wd)
    # things on the roof behind the line
    rbox(b, 0.02, L, yr - 0.12, yr, 0, 0.42, wall, 0.012, 'ub'); rbox(b, 0.0, L, yr - 0.16, yr + 0.03, 0.42, 0.475, conc, 0.01, 'ub'); tank = P.plain('gtank', '#dfe3e2', 0.45, 0.4, 0.2, vary=0.06, dirt=0.6); ty = 2.05
    with b.at(x=6.9, y=ty, z=0.0): [rbox(b, x - 0.04, x + 0.04, y - 0.04, y + 0.04, 0, 0.42, wd.dull, 0.005, 'ut', 'z') for x in (-0.62, 0.62) for y in (-0.36, 0.30)]; rbox(b, -0.70, 0.70, -0.42, -0.34, 0.40, 0.46, wd.dull, 0.005); rbox(b, -0.70, 0.70, 0.26, 0.34, 0.40, 0.46, wd.dull, 0.005)
    with b.at(x=6.15, y=ty, z=0.88, ry=90): turn(b, [(0, -0.03), (0.30, 0.0), (0.42, 0.06), (0.43, 0.46), (0.445, 0.48), (0.43, 0.50), (0.43, 0.98), (0.445, 1.0), (0.43, 1.02), (0.42, 1.44), (0.30, 1.50), (0, 1.53)], tank, 18)
    turn_at(b, 6.9, ty, 1.28, [(0.16, 0), (0.16, 0.06), (0.14, 0.08), (0, 0.085)], P.plain('gtankcap', '#2f6f9a', 0.5, 0.4), 12); b.tube([(6.3, ty - 0.25, 0.50), (6.3, ty - 0.30, 0.06), (5.4, 2.55, 0.04), (5.4, 2.62, 0.5)], 0.018, zi, 5)
    with b.at(x=4.35, y=2.0, rot=-28): _chair(b, wd)
    from houses import Kit, pot_plant
    b.extras = dict(kind='roof', top=[[0.0, 0.0], [L, 0.0]], surf='concrete', street=-2.3, half=1.3); return b


def _garage_end(b, L, yf, yr, zb, wall, conc, trim, zi, white, wd):
    """The end wall at the far end of the roof: the rider drops past it and has it in the mirror. Plaster, a barred window, a vent, the downpipe."""
    with P.apart(b, 1091):
        w = (0.18, 1.30, -1.62, -0.72)                                          # the window: along y, z
        with b.at(x=L, y=0, rot=90):                                            # local x runs along the street's y, the outside is -y
            b.wall(yf + 0.10, yr, zb, -0.17, 0, [w], wall, 0.13); pg = S.glass('gar_glass', 'dark', 0.0, 3); b.quad((w[0], 0.11, w[2]), (w[1], 0.11, w[2]), (w[1], 0.11, w[3]), (w[0], 0.11, w[3]), pg)
            for x0, x1, z0, z1 in ((w[0], w[0] + 0.06, w[2], w[3]), (w[1] - 0.06, w[1], w[2], w[3]), ((w[0] + w[1]) / 2 - 0.03, (w[0] + w[1]) / 2 + 0.03, w[2], w[3])): rbox(b, x0, x1, 0.06, 0.11, z0, z1, white, 0.006, 'bu', 'z')
            for z in (w[2], w[3] - 0.06): rbox(b, w[0] + 0.06, w[1] - 0.06, 0.065, 0.11, z, z + 0.06, white, 0.006, 'blr')
            rbox(b, w[0] - 0.08, w[1] + 0.08, -0.07, 0.10, w[2] - 0.06, w[2], conc, 0.012, 'b'); rbox(b, w[0] - 0.12, w[1] + 0.12, -0.022, 0.01, w[3], w[3] + 0.14, conc, 0.010, 'b')
            for i in range(6): x = w[0] + 0.10 + (w[1] - w[0] - 0.20) * i / 5; b.tube([(x, 0.0, w[2]), (x, 0.0, w[3])], 0.009, wd.dull, 5)
            for z in (w[2] + 0.22, w[3] - 0.22): b.box(w[0], w[1], -0.012, -0.002, z - 0.014, z + 0.014, wd.dull, 'b')
            x = yf + 0.62; rbox(b, x - 0.17, x + 0.17, -0.020, 0.0, -1.02, -0.72, trim, 0.008, 'b'); [b.quad((x - 0.14, -0.022, z), (x + 0.14, -0.022, z), (x + 0.14, -0.040, z + 0.030), (x - 0.14, -0.040, z + 0.030), trim) for z in np.linspace(-0.98, -0.80, 5)]
            b.tube([(yr - 0.17, -0.06, -0.10), (yr - 0.17, -0.06, zb + 1)], 0.045, zi, 9); [b.box(yr - 0.23, yr - 0.11, -0.115, 0.0, z, z + 0.025, zi, 'b') for z in (-0.7, -1.7, -2.7)]
        rbox(b, L - 0.012, L + 0.10, yf - 0.09, yr, -0.17, -0.002, trim, 0.012, 'l', 'y')


def _chipped(f, wall):
    """A wall painting that has worn off with the plaster around it: bare places at the corners, fine cracks, the courses of the bricks that show through the thin plaster. The rider stays whole: somebody looks after him."""
    def g(q):
        a = f(q); w = wall.f(q); n = 0.6 * q.fbm(4, 6, 0.66, 41) + 0.4 * q.fbm(0.9, 3, 0.6, 42); u = np.minimum(np.minimum(q.uv[:, 0], 1 - q.uv[:, 0]) * 3.2, np.minimum(q.uv[:, 1], 1 - q.uv[:, 1]) * 1.9); far = np.hypot((q.uv[:, 0] - 0.60) / 0.21, (q.uv[:, 1] - 0.55) / 0.46); k = step(n - 0.10 * step(u, 0.10, 0.0) + 0.16 * step(far, 1.15, 0.80), 0.335, 0.350); st = step(q.fbm((5, 5, 0.35), 4, 0.6, 43), 0.50, 0.80); c = sc(a['c'], (0.90 + 0.16 * q.fbm(1.3, 4, 0.6, 44)) * (1 - 0.16 * st))
        row = np.floor(q.z / 0.078); vz = np.abs(q.z / 0.078 - row - 0.5) * 0.078; vy = np.abs(((q.y + 0.125 * (row % 2)) / 0.25) % 1 - 0.5) * 0.25; j = np.maximum(step(vz, 0.0310, 0.0365), step(vy, 0.1165, 0.1220)) * step(q.fbm(0.8, 3, 0.6, 45), 0.44, 0.58); wob = np.column_stack([q.x, q.y + 0.10 * (q.fbm(3.1, 3, 0.6, 46) - 0.5), q.z + 0.10 * (q.fbm(3.1, 3, 0.6, 47) - 0.5)]).astype(np.float32); e = cells(wob, 0.62, 0.95, 48)[1]; cr = step(e, 0.0052, 0.0022) * step(q.fbm(1.1, 3, 0.6, 49), 0.46, 0.54); rim = step(np.abs(k - 0.5), 0.5, 0.2)
        c = sc(c, (1 - 0.13 * j) * (1 - 0.62 * cr)); c = mix(c, C('#efe6d2'), rim * 0.45); return dict(w, c=mix(w['c'], c, k), h=w['h'] + k * (0.0022 - 0.0016 * j - 0.0022 * cr), paint=w['paint'] * (1 - k) if not np.isscalar(w['paint']) else 0.0)
    return g


def _chair(b, wd):
    """Folding garden chair with a blue cloth seat."""
    cl = P.cloth('gchair', RED, CREAM, 'stripe', 7, soft=0.2); m = wd.frame
    for s in (-0.24, 0.24): b.tube([(s, -0.26, 0.0), (s, 0.24, 0.88)], 0.014, m, 5, caps=True); b.tube([(s * 0.9, 0.24, 0.0), (s * 0.9, -0.24, 0.44)], 0.014, m, 5, caps=True)
    P.cloth2(b, lambda u, v: (-0.23 + 0.46 * u, -0.24 + 0.24 * min(1, v * 2) + (0.0 if v < 0.5 else (v - 0.5) * 0.48), (0.43 - 0.09 * math.sin(math.pi * min(1, v * 2)) + 0.03 * v) if v < 0.5 else 0.445 + (v - 0.5) * 0.84), 3, 8, cl, None, 0.006)


# ---------------------------------------------------------------------------------------------------- boards, barriers, padding
def barrier(name='crowd_barrier', seed=110, col=RED, col2=DEEP, text='DİK İNİŞ'):
    """Steel crowd barrier 2.5 m long with a banner; stands along the street."""
    b = B(name, seed); wd = W(); z = P.shine('barrier_zinc', '#8a8f92', 0.36, 4.0, 0.45); L = 1.23
    b.tube([(-L, 0, 0.18), (-L, 0, 1.02), (-L + 0.10, 0, 1.10), (L - 0.10, 0, 1.10), (L, 0, 1.02), (L, 0, 0.18), (L - 0.05, 0, 0.14), (-L + 0.05, 0, 0.14)], 0.021, z, 7, closed=True); [b.tube([(x, 0, 0.14), (x, 0, 1.10)], 0.008, z, 4) for x in np.linspace(-L + 0.17, L - 0.17, 14)]
    for x in (-L + 0.25, L - 0.25): b.tube([(x, -0.30, 0.012), (x, -0.24, 0.03), (x, 0, 0.15), (x, 0.24, 0.03), (x, 0.30, 0.012)], 0.017, z, 6, caps=True)
    im = title(1500, 480, col, text, col2); hung(b, (-L + 0.06, -0.034, 0.26), (L - 0.06, -0.034, 0.26), (L - 0.06, -0.034, 1.03), (-L + 0.06, -0.034, 1.03), vinyl(name + '_b', im, 0.2), 8, 3, 0.018, 0.010, 0.008); [b.box(x - 0.012, x + 0.012, -0.060, -0.02, zz - 0.018, zz + 0.018, wd.dull, 'b') for x in np.linspace(-L + 0.12, L - 0.12, 6) for zz in (0.29, 1.01)]
    b.extras = dict(kind='prop', along='x'); return b


def barrier_blue(name='crowd_barrier_b', seed=111): return barrier(name, seed, INK, GREY, 'HAYDİ!')


def sign(name, seed, col, draw, text=None):
    """Race board on a stake; it looks at the rider who comes from the left (turned 62° to the street)."""
    b = B(name, seed); wd = W(); im = poster(700, 700 if not text else 860, col, lambda im, d: (draw(im, d), d.rectangle((0, 0, 699, 859 if text else 699), outline=CREAM, width=26), write(im, text, (350, 740), 150, CREAM, 'BarlowCondensed-700i', spacing=4, max_width=600) if text else None)); H = 0.72 if not text else 0.885
    with b.at(rot=-62):
        rbox(b, -0.035, 0.035, 0.0, 0.05, -0.15, 1.95, wd.frame, 0.006, 'u', 'z'); P.plate(b, -0.36, 0.36, 1.92 - H, 1.92, -0.016, vinyl(name + '_p', im, 0.25, 0.3), 0.014, wd.dark); [b.box(x - 0.011, x + 0.011, -0.024, -0.012, zz - 0.011, zz + 0.011, wd.dull, 'b') for x in (-0.315, 0.315) for zz in (1.875, 1.965 - H)]; [rbox(b, -0.33, 0.33, 0.0, 0.028, zz - 0.03, zz + 0.03, wd.dark, 0.004, 'f') for zz in (1.80, 2.02 - H)]
        beam(b, (0.0, 0.05, 0.85), (0.0, 0.42, 0.0), 0.05, 0.05, wd.dark, r=0.005); sandbag(b, 0.05, 0.40, 0.0, 80, wd.sack, 0.9, seed)
    b.extras = dict(kind='prop', faces='left'); return b


def _arrow(kind):
    def f(im, d):
        if kind == 'left': d.line([(560, 350), (190, 350)], fill=CREAM, width=92); d.polygon([(130, 350), (350, 140), (350, 560)], fill=CREAM)
        if kind == 'right': d.line([(140, 350), (510, 350)], fill=CREAM, width=92); d.polygon([(570, 350), (350, 140), (350, 560)], fill=CREAM)
        if kind == 'jump': d.polygon([(70, 590), (400, 590), (400, 430), (250, 520)], fill=CREAM); d.line([(150, 440), (290, 300), (440, 230), (560, 300)], fill=INK, width=34, joint='curve'); d.polygon([(640, 400), (520, 350), (610, 250)], fill=INK); glyph(im, 'bike', (270, 60, 470, 260), CREAM, 16)
        if kind == 'steep': d.polygon([(80, 170), (80, 610), (620, 610)], fill=CREAM); t = canvas(260, 260); glyph(t, 'bike', (30, 0, 230, 200), CREAM, 16); im.alpha_composite(t.rotate(-39, resample=Image.BICUBIC), (270, 130)); 
    return f


def sign_left(name='board_left', seed=112): return sign(name, seed, INK, _arrow('left'))
def sign_right(name='board_right', seed=113): return sign(name, seed, INK, _arrow('right'))
def sign_jump(name='board_jump', seed=114): return sign(name, seed, RED, _arrow('jump'), 'ATLAYIŞ')
def sign_steep(name='board_steep', seed=115): return sign(name, seed, INK, _arrow('steep'), 'DİK İNİŞ')


def slalom(name, seed, col, col2):
    """Pair of gate poles with a cloth between them, as in a slalom."""
    b = B(name, seed); wd = W(); pm = P.plain(name + '_pole', col, 0.35, 0.5, 0.5, dirt=0.5); wm = P.plain('pole_white', CREAM, 0.4, 0.5, 0.4, dirt=0.5); im = poster(560, 420, col, lambda im, d: (d.polygon([(0, 420), (0, 300), (560, 160), (560, 420)], fill=col2), glyph(im, 'mountain', (150, 70, 410, 330), CREAM)))
    with b.at(rot=-62):
        for x in (-0.36, 0.36): turn_at(b, x, 0, 0, [(0.12, 0), (0.12, 0.02), (0.035, 0.05), (0.03, 0.11), (0, 0.11)], wd.dull, 12); [b.tube([(x + 0.012 * math.sin(z * 3), 0, z), (x + 0.012 * math.sin((z + .4) * 3), 0, z + 0.4)], 0.018, wm if i % 2 else pm, 8, caps=i == 4) for i, z in enumerate(np.arange(5) * 0.4)]
        with b.moving(wind=lambda p: 0.25 * math.sin(math.pi * min(1, max(0, (p[0] + 0.36) / 0.72)))): hung(b, (-0.35, 0, 1.28), (0.35, 0, 1.28), (0.35, 0, 1.82), (-0.35, 0, 1.82), vinyl(name + '_c', im, 0.12, 0.1), 6, 3, 0.035, 0.03, 0.007)
    b.extras = dict(kind='prop', faces='left'); return b


def pole_red(name='gate_pole_red', seed=116): return slalom(name, seed, RED, DEEP)
def pole_blue(name='gate_pole_blue', seed=117): return slalom(name, seed, INK, GREY)


def hay(name='hay_bale', seed=118):
    b = B(name, seed); bale(b, 0, 0, 0, 0, W(), 1.05, 0.50, 0.40, 3, 70); b.extras = dict(kind='prop'); return b


def hay_stack(name='hay_stack', seed=119):
    b = B(name, seed); wd = W(); wd.straw = straw('haystack'); wd.stalk = P.plain('stackstalk', '#dcbb7c', 0.85, 0.15, vary=0.25, dirt=0.2); wd.twine = P.plain('stacktwine', '#c8652a', 0.8, 0.2)          # (it stands beside the way: no more detail than everything else)
    [bale(b, x, y, z, r, wd, 1.02, 0.50, 0.38, i, 26) for i, (x, y, z, r) in enumerate(((-1.06, 0.02, 0, 3), (0.0, 0, 0, -2), (1.07, 0.03, 0, 4), (-0.55, 0.02, 0.375, -4), (0.52, 0.04, 0.375, 5), (-0.05, 0.03, 0.75, 14)))]; fl = P.cloth('hay_flag', RED, CREAM, 'plain', soft=0.35); pennant(b, 1.2, 0.05, 0.36, 1.25, fl, wd.dull, wd); b.extras = dict(kind='prop'); return b


def tyrepaint(name, color):
    """Painted old tyre: the paint is rubbed off at the edges and in the grooves of the tread."""
    base, dk = C(color), C('#26272a')

    def f(q):
        z = (q.z + 1e-4) % 0.173; side = step(np.abs(q.NG[:, 2]), 0.55, 0.25); g = np.zeros(q.n, np.float32)
        for zz in (0.050, 0.085, 0.120): g = np.maximum(g, step(np.abs(z - zz), 0.0065, 0.003))
        lug = step(np.abs(((np.arctan2(q.N[:, 1], q.N[:, 0]) / math.tau * 34 + np.floor(z / 0.035) * 0.5) % 1) - 0.5), 0.13, 0.06) * step(np.abs(z - 0.085), 0.062, 0.055); g = np.maximum(g, lug * 0.8) * side
        n = 0.6 * q.fbm(9, 5, 0.64, 3) + 0.4 * q.fbm(30, 3, 0.6, 5); ch = step(n + q.edge * 0.16 + g * 0.05, 0.60, 0.66); c = sc(np.broadcast_to(base, (q.n, 3)), 0.86 + 0.28 * q.fbm(2, 4, 0.6, 7)); c = mix(c, dk, np.maximum(ch * 0.9, g * 0.72)); d = np.clip(step(q.z, 0.30, 0.0) * 0.45 + step(q.ao, 0.2, 0.9) * 0.4 + step(q.fbm(2.4, 4, 0.6, 9), 0.5, 0.75) * 0.25, 0, 0.7); c = mix(c, C('#8a7a64') * 0.8, d)
        return dict(c=c, h=-0.004 * g - 0.0006 * ch, paint=0.0, rough=0.62 + 0.2 * ch)
    return Mat(name, f, avg=base * 0.8, rough=0.62, spec=0.35)


def tyre_wall(name='tyre_wall', seed=120):
    """Wall of painted tyres, 2.5 m long, held together by two lashing straps with ratchets."""
    b = B(name, seed); st = P.rubber('tw_black', '#2a2b2e', 24, 0.5); rd, wh = tyrepaint('tw_red', RED), tyrepaint('tw_white', CREAM); belt = P.plain('tw_belt', INK, 0.75, 0.2, vary=0.15, dirt=0.7); wd = W()
    for j in range(4):
        for i in range(4): m = (rd, wh)[(i + j) % 2] if i != 1 else tyrepaint('tw_dark', '#34363a'); x_, y_ = -0.945 + 0.63 * j + b.r.uniform(-.015, .015), b.r.uniform(-.02, .02); b.lathe([(0.165, 0.004), (0.262, 0.002), (0.302, 0.035), (0.310, 0.086), (0.302, 0.138), (0.262, 0.171), (0.165, 0.169), (0.152, 0.110)], m, 16, x_, y_, i * 0.173)
        with P.apart(b, 1200 + j): b.lathe([(0.152, 0.110), (0.165, 0.004)], m, 16, x_, y_, 3 * 0.173); b.lathe([(0.140, 3 * 0.173 + 0.004), (0.140, 0.0)], st, 9, -0.945 + 0.63 * j, 0, 0)      # one looks down into them
    arc = [(-0.945 - 0.330 * math.sin(a), -0.330 * math.cos(a)) for a in np.linspace(1.9, 0, 8)]; path = arc + [(-0.315, -0.334), (0.315, -0.334)] + [(-x, y) for x, y in arc[::-1]]
    for z in (0.262, 0.608): skin(b, [[(x, y, z - 0.024) for x, y in path], [(x * 1.002, y * 1.002, z + 0.024) for x, y in path]], belt, uv=(2.5, 0.05)); rbox(b, -0.05, 0.05, -0.375, -0.330, z - 0.034, z + 0.034, wd.dull, 0.008, 'b'); b.tube([(-0.035, -0.375, z + 0.02), (0.045, -0.385, z + 0.03)], 0.010, wd.dull, 6, caps=True)
    del st; b.extras = dict(kind='prop'); return b


def crash_mat(name='crash_mat', seed=121):
    """Thick safety mat that leans against a wall or stands at an edge: 2 × 1.2 m, chevrons, welted seams, handles and carrying straps."""
    def face_(im, d):
        [d.polygon([(x - 120, 720), (x + 90, 360), (x - 120, 0), (x + 20, 0), (x + 230, 360), (x + 20, 720)], fill=CREAM) for x in range(60, 1300, 290)]; d.rectangle((0, 0, 1199, 719), outline=INK, width=46); d.rectangle((52, 52, 1147, 667), outline='#e8dfc8', width=3)
        d.polygon([(0, 720), (0, 560), (160, 720)], fill=INK); d.polygon([(1200, 720), (1200, 560), (1040, 720)], fill=INK); d.rectangle((400, 268, 800, 452), fill=RED); d.rectangle((410, 278, 790, 442), outline=CREAM, width=5); write(im, 'DİK İNİŞ', (600, 362), 150, CREAM, 'BarlowCondensed-700i', spacing=4, max_width=350)
    b = B(name, seed); m = vinyl('mat_front', poster(1200, 720, GREY, face_), 0.3, 0.35); sd = P.plain('mat_side', INK, 0.45, 0.4, 0.3, dirt=0.7); str_ = P.plain('mat_strap', '#22252a', 0.7, 0.2); wl = P.plain('mat_welt', '#e8dfc8', 0.6, 0.3, dirt=0.6); N, K = 10, 6
    em = poster(300, 700, INK, lambda im, d: (glyph(im, 'mountain', (45, 90, 255, 300), CREAM), d.rectangle((40, 350, 260, 362), fill=CREAM), write(im, '2 × 1,2', (150, 420), 76, CREAM), write(im, 'YUMUŞAK', (150, 520), 62, CREAM), write(im, 'İNİŞ', (150, 600), 62, CREAM)))
    with b.at(rx=-9):
        f = lambda u, v: (-1.0 + 2 * u, -0.17 - 0.045 * (1 - (2 * u - 1) ** 8) * (1 - (2 * v - 1) ** 8) - 0.007 * math.sin(11 * u + 6 * v), 0.02 + 1.2 * v); G = [[f(i / N, j / K) for i in range(N + 1)] for j in range(K + 1)]; sid = b._sid()
        for j in range(K):
            for i in range(N): b.face((G[j][i], G[j][i + 1], G[j + 1][i + 1], G[j + 1][i]), m, [((i + p) / N, (j + q) / K) for p, q in ((0, 0), (1, 0), (1, 1), (0, 1))], 0.5, False, sid)
        P.skin(b, [[(-1, 0.12, 0.02 + 1.2 * j / K), (-1.018, -0.02, 0.02 + 1.2 * j / K), G[j][0]] for j in range(K + 1)], sd); b.quad((-1.022, 0.10, 0.16), (-1.026, -0.15, 0.16), (-1.026, -0.15, 0.76), (-1.022, 0.10, 0.76), vinyl('mat_label', em, 0.25, 0.3))
        P.skin(b, [[G[j][N], (1.018, -0.02, 0.02 + 1.2 * j / K), (1, 0.12, 0.02 + 1.2 * j / K)] for j in range(K + 1)], sd); P.skin(b, [G[K], [(-1 + 2 * i / N, -0.02, 1.236) for i in range(N + 1)], [(-1 + 2 * i / N, 0.12, 1.22) for i in range(N + 1)]], sd)
        b.tube([G[0][0], *[G[j][0] for j in range(1, K + 1)], *[G[K][i] for i in range(1, N + 1)], *[G[j][N] for j in range(K - 1, -1, -1)]], 0.010, wl, 5); b.tube([(-1.0, 0.12, 0.03), (-1.0, 0.12, 1.22), (1.0, 0.12, 1.22)], 0.010, wl, 5)
        for x in (-0.62, 0.62): [b.tube([(x - 0.13, -0.218, 0.62), (x - 0.10, -0.262, 0.60), (x + 0.10, -0.262, 0.60), (x + 0.13, -0.218, 0.62)], 0.014, str_, 6)] + [rbox(b, x + s * 0.145 - 0.030, x + s * 0.145 + 0.030, -0.236, -0.205, 0.585, 0.655, str_, 0.004, 'b') for s in (-1, 1)]
        for x in (-0.55, 0.55): P.skin(b, [[(x - 0.03, -0.185, 1.225), (x + 0.03, -0.185, 1.225)], [(x - 0.03, -0.02, 1.242), (x + 0.03, -0.02, 1.242)], [(x - 0.03, 0.12, 1.226), (x + 0.03, 0.12, 1.226)]], str_)
    b.extras = dict(kind='prop'); return b


def scaffold(name='scaffold_tower', seed=122):
    """Scaffold tower for the commentator, 5.2 m high: two decks, ladder, banner, loudspeakers, a parasol."""
    b = B(name, seed); wd = W(); z = P.shine('scaf', '#8a8f92', 0.36, 4.0, 0.5, rust=0.25); bd = P.timber('scafboard', '#b58d5c', 0.45, 21); w, d = 1.25, 0.80; X, Y = (-w, w), (-d, d); H = 4.55
    for x in X:
        for y in Y: b.tube([(x, y, 0.03), (x, y, H + 0.05)], 0.027, z, 7, caps=True); b.box(x - 0.08, x + 0.08, y - 0.08, y + 0.08, 0, 0.02, wd.dull, 'u'); [turn_at(b, x, y, q - 0.04, [(0.036, 0), (0.040, 0.02), (0.040, 0.06), (0.036, 0.08)], wd.dull, 8) for q in (1.8, 3.5)]
    for q in (0.25, 1.8, 3.5, 4.05, H):
        for y in Y: b.tube([(-w, y, q), (w, y, q)], 0.022, z, 6)
        for x in X: b.tube([(x, -d, q), (x, d, q)], 0.022, z, 6)
    for q0, q1, s in ((0.25, 1.8, 1), (1.8, 3.5, -1)): b.tube([(-w * s, -d - 0.04, q0), (w * s, -d - 0.04, q1)], 0.020, z, 6); b.tube([(-w - 0.04, -d * s, q0), (-w - 0.04, d * s, q1)], 0.020, z, 6)
    for q in (1.84, 3.54): [rbox(b, -w - 0.12, w + 0.12, y, y + 0.245, q, q + 0.042, bd, 0.006) for y in np.arange(6) * 0.262 - 0.79]
    for x in (-0.45, -0.12): b.tube([(-w - 0.10, x, 0.0), (-w - 0.10, x, 4.5)], 0.018, z, 6)
    for i in range(14): b.tube([(-w - 0.10, -0.45, 0.28 + i * 0.29), (-w - 0.10, -0.12, 0.28 + i * 0.29)], 0.012, z, 5)
    im = title(1400, 560, INK, 'DİK İNİŞ', RED); hung(b, (-w + 0.05, -d - 0.045, 3.60), (w - 0.05, -d - 0.045, 3.60), (w - 0.05, -d - 0.045, 4.50), (-w + 0.05, -d - 0.045, 4.50), vinyl('scaf_b', im, 0.2), 8, 2, 0.02, 0.0); im = title(1000, 560, RED, 'YARIŞ', DEEP, icon=None)
    with b.at(rot=-90): hung(b, (-d + 0.05, -w - 0.05, 3.60), (d - 0.05, -w - 0.05, 3.60), (d - 0.05, -w - 0.05, 4.50), (-d + 0.05, -w - 0.05, 4.50), vinyl('scaf_c', im, 0.2), 6, 2, 0.02, 0.0)
    sp = P.plain('speaker', '#24262b', 0.6, 0.4); gr = P.plain('speakergrill', '#3a3d42', 0.8, 0.2, grain=0.6)
    for x, r in ((-w + 0.15, -40), (w - 0.15, 15)):
        with b.at(x=x, y=-d + 0.12, z=H + 0.30, rot=r): rbox(b, -0.17, 0.17, -0.02, 0.24, -0.27, 0.27, sp, 0.03, 'f'); b.quad((-0.155, -0.022, -0.255), (0.155, -0.022, -0.255), (0.155, -0.022, 0.255), (-0.155, -0.022, 0.255), gr); b.tube([(0, 0.1, -0.27), (0, 0.1, -0.55)], 0.018, z, 6)
    can = [P.plain('scaf_can' + str(i), k, 0.85, 0.15, soft=0.4) for i, k in enumerate((RED, CREAM))]; n = 8; R = 1.35; zt = 6.05; b.tube([(0, 0.25, 3.6), (0, 0.25, zt + 0.08)], 0.022, wd.frame, 7, caps=True)
    for i in range(n):
        p = [(R * math.cos(t), 0.25 + R * math.sin(t), zt - 0.42) for t in (2 * math.pi * i / n, 2 * math.pi * (i + 1) / n)]; mid = lambda q: (q[0] * 0.5, 0.25 + (q[1] - 0.25) * 0.5, zt - 0.16); b.quad(p[0], p[1], mid(p[1]), mid(p[0]), can[i % 2]); b.face((mid(p[0]), mid(p[1]), (0, 0.25, zt)), can[i % 2]); b.quad((p[0][0], p[0][1], p[0][2] - 0.14), (p[1][0], p[1][1], p[1][2] - 0.14), p[1], p[0], can[i % 2]); b.face((p[1], p[0], (0, 0.25, zt - 0.06)), can[1 - i % 2])
    fl = P.cloth('scaf_flag', RED, CREAM, 'plain', soft=0.35); pennant(b, w, d, H, 1.5, fl, z, wd); b.extras = dict(kind='prop'); return b


PROPS = {'kicker_wood_s': kicker_s, 'kicker_wood_m': kicker_m, 'kicker_wood_l': kicker_l, 'landing_wood': landing, 'garage_roof': garage_roof, 'start_hut': start_hut, 'start_gate': start_gate, 'checkpoint_gate': checkpoint_gate, 'finish_arch': finish_arch,
         'crowd_barrier': barrier, 'crowd_barrier_b': barrier_blue, 'board_left': sign_left, 'board_right': sign_right, 'board_jump': sign_jump, 'board_steep': sign_steep, 'gate_pole_red': pole_red, 'gate_pole_blue': pole_blue, 'hay_bale': hay, 'hay_stack': hay_stack, 'tyre_wall': tyre_wall, 'crash_mat': crash_mat, 'scaffold_tower': scaffold}


# ---------------------------------------------------------------------------------------------------- lines across the street (upright view: the camera looks along it)
def pole_foot(b, x, y, z, wd):
    """Round foot of a pole that stands by itself: a cast socket with a bead and four bolts on a round slab. The slab reaches 30 cm down, so that it stands in the ground on a steep street too."""
    st = S.concrete('pole_slab', '#9c968a', 0.0, 0.0, 0.7, 8); turn_at(b, x, y, z, [(0.215, -0.30), (0.215, 0.050), (0.200, 0.066), (0.118, 0.070)], st, 16); turn_at(b, x, y, z, [(0.128, 0.066), (0.128, 0.086), (0.118, 0.094), (0.078, 0.104), (0.068, 0.125), (0.066, 0.250), (0.078, 0.258), (0.078, 0.286), (0.066, 0.296), (0.050, 0.298)], wd.frame, 14)
    for i in range(4): a = math.pi / 4 + i * math.pi / 2; turn_at(b, x + 0.162 * math.cos(a), y + 0.162 * math.sin(a), z, [(0.019, 0.064), (0.019, 0.082), (0.010, 0.086), (0.010, 0.098), (0, 0.100)], wd.dull, 6)


def _cross(name, make, L, z0=4.75, z1=5.45, pole=True):
    """A line that hangs along x (make() → B, L metres long, fixed at z = 0) turned across the street: from a slim pole at the street edge
    (y = -1.95) to a house front at y = 5.95. Origin: riding line, street level."""
    b = make(); ya, yb = 5.95, -1.95; k = (ya - yb) / L; V = np.array(b.v, float); u = V[:, 0] / L + 0.5; W3 = np.column_stack([V[:, 1], ya + (yb - ya) * u, V[:, 2] + z1 + (z0 - z1) * u]); b.v = [tuple(p) for p in W3]; b.name = name; wd = W()
    if getattr(b, 'lights', None): f = lambda p: (p[1], ya + (yb - ya) * (p[0] / L + 0.5), p[2] + z1 + (z0 - z1) * (p[0] / L + 0.5)); b.lights = [(f(l[0]), f(l[1]), *l[2:]) for l in b.lights]
    if pole:
        pm = P.timber('line_pole', '#8f7252', 0.6, 31); pr = P.timber('line_pole_p', '#8f7252', 0.4, 32, paint=RED, wear=0.5); b.tube([(0, yb, 0.0), (0, yb, 1.1)], 0.052, pr, 8); b.tube([(0, yb, 1.1), (0.0, yb, z0 + 0.12)], [0.050, 0.040], pm, 8, caps=True); pole_foot(b, 0, yb, 0, wd); turn_at(b, 0, yb, z0 + 0.12, [(0.055, 0), (0.055, 0.02), (0, 0.05)], wd.dull, 8);
    rbox(b, -0.05, 0.05, ya - 0.02, ya + 0.05, z1 - 0.07, z1 + 0.07, wd.dull, 0.008); b.extras = dict(kind='cross', ends=[yb, ya], clear=3.9); del k; return b


def bulbs(L=8.0, n=15, sag=0.42):
    b = B('bulbs', 131); wd = W(); cord = P.plain('cord', '#1d1e22', 0.7, 0.2); g = P.lampglass('bulb_warm', '#ffcf8c', 9.0, '#f3e6c4'); cap = P.plain('bulb_cap', '#2a2c30', 0.5, 0.4); line = lambda u: np.array([-L / 2 + L * u, 0, -sag * 4 * u * (1 - u)]); b.tube([line(u) for u in np.linspace(0, 1, 25)], 0.008, cord, 4)
    for i in range(n): p = line((i + 0.5) / n); turn_at(b, p[0], p[1], p[2] - 0.075, [(0.024, 0), (0.024, 0.045), (0.012, 0.06), (0.008, 0.075)], cap, 8); turn_at(b, p[0], p[1], p[2] - 0.165, [(0.0, 0), (0.026, 0.008), (0.044, 0.036), (0.040, 0.064), (0.024, 0.092)], g, 9); P.night() and b.light(p[0], p[1], p[2] - 0.13, '#ffcf94', 0.5, 0.04)
    return b


def bunting_cross(name='bunting_cross'): from kit_street_things import bunting_race; return _cross(name, bunting_race, 6.0)
def garland_cross(name='garland_cross'): from kit_street_things import garland_flags; return _cross(name, garland_flags, 6.0, 4.6, 5.3)
def laundry_cross(name='laundry_cross'): from kit_street_cloth import laundry; return _cross(name, laundry, 9.0, 5.2, 5.9)
def bulbs_cross(name='bulbs_cross'): return _cross(name, bulbs, 8.0, 4.7, 5.2)


PROPS.update(bunting_cross=bunting_cross, garland_cross=garland_cross, laundry_cross=laundry_cross, bulbs_cross=bulbs_cross)
