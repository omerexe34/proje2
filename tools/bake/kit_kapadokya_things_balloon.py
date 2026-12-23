"""Kit "kapadokya_things", part 1: hot-air balloons. The envelope has the shape that a real one takes (all pull runs along the load tapes), sewn from 24
gores that bulge between the tapes; every gore is a strip of its own in the picture, so seams and tapes stay sharp. The light that comes through the cloth
is computed here, because the envelope is closed: the sun falls through the far side, paints its colours on the inside and makes the near side glow.

    envelope(b, 'a', sh)               cloth, crown ring, skirt with scoop, inside of the envelope as one sees it through the mouth
    burner, wires, basket, riders      what hangs below;   low(key) the cheap lower part of balloon_<key>_far (its cloth: far_cloth() in the main file)"""
import functools
import math
import numpy as np
import surf as S
import kit_street_parts as P
from noise import cells, fbm, rand, step
from shape import B
from surf import C, Mat, mix, sat, sc

N = 24                                                                          # gores
FOOT = [24 / 2048., 1 / 940.]                                                    # half a picture point in u and one in t (set by the baker): soft edges of the patterns


# ==================================================================================================== shape
@functools.lru_cache(None)
def _natural(mouth=.215, tall=1.0, crown=.7, n=600):
    """Outline of a balloon whose cloth is pulled along the gores only → r, z, s (arc length) from the mouth to the crown for a largest radius of 1.
    crown: 1 = the flat top of the pure theory, less = rounder and taller, as sewn balloons are cut."""
    def run(t0, ds=.0025):
        r = z = 0.0; t = t0; o = [(r, z)]
        while len(o) < 6000:
            rm, zm, tm = r + math.sin(t) * ds / 2, z + math.cos(t) * ds / 2, t - max(r, 1e-9) ** crown * z * ds / 2; r += math.sin(tm) * ds; z += math.cos(tm) * ds; t -= max(rm, 1e-9) ** crown * zm * ds; o.append((max(r, 0), z))
            if r <= 0 or t < -math.pi * .8: break
        return np.array(o), t
    lo, hi = .3, 1.45
    for _ in range(40):
        m = (lo + hi) / 2; o, t = run(m)
        if t < -math.pi / 2: hi = m                                              # the top dips inwards: less slope at the mouth
        else: lo = m
    o, _ = run((lo + hi) / 2); k = o[:, 0].max(); r, z = o[:, 0] / k, o[:, 1] / k * tall; i = int(np.argmax(r > mouth)); r, z = r[i:], z[i:] - z[i]; s = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(z)))]; q = np.linspace(0, s[-1], n); return np.interp(q, s, r), np.interp(q, s, z), q


class Shape:
    """Envelope in metres. r(s), z(s) by arc length s from the mouth; t 0..1 = s / length. bulge: how far the middle of a gore stands out (share of its width)."""
    def __init__(s, R=8.5, z0=4.35, mouth=.21, tall=1.0, bulge=.155, rows=15, crown=.7):
        s.R, s.z0, s.bulge = R, z0, bulge; r, z, q = _natural(mouth, tall, crown); s.r_, s.z_, s.s_ = r * R, z * R, q * R; s.L = s.s_[-1]; s.H = s.z_[-1]; s.top = z0 + s.H; d = np.gradient(s.r_, s.s_), np.gradient(s.z_, s.s_); a = np.unwrap(np.arctan2(d[0], d[1])); w = np.gradient(s.s_) / s.L * .50 + np.abs(np.gradient(a)) / np.abs(np.gradient(a)).sum() * .50; c = np.cumsum(w); c = (c - c[0]) / (c[-1] - c[0]); s.T = np.interp(np.linspace(0, 1, rows + 1), c, s.s_ / s.L); s.T[-1] = 1 - .30 / s.L          # the crown ring closes the top

    def r(s, t): return np.interp(np.asarray(t) * s.L, s.s_, s.r_)
    def z(s, t): return s.z0 + np.interp(np.asarray(t) * s.L, s.s_, s.z_)
    def bu(s, t): return s.bulge * np.interp(np.asarray(t), [0, .06, .28, .60, .88, 1], [.55, 1.0, 1.22, 1.0, .85, .5])          # the cloth is loose below and taut at the crown
    def radius(s, z): return np.interp(np.asarray(z) - s.z0, s.z_, s.r_, left=0, right=0)                       # of the tapes at the height z (the outline is single-valued)
    def t_of(s, z): return np.interp(np.asarray(z) - s.z0, s.z_, s.s_) / s.L

    def at(s, g, u, t, out=0.0):
        """Point of gore g, u −1 … 1 across, t along."""
        h = math.pi / N; r = float(s.r(t)); w = 2 * r * math.sin(h); a0 = (g + .5) * 2 * h; m = r * math.cos(h) + float(s.bu(t)) * w * (1 - u * u) + out; e = u * w / 2; return (m * math.cos(a0) - e * math.sin(a0), m * math.sin(a0) + e * math.cos(a0), float(s.z(t)))


# ==================================================================================================== patterns: colour of the point (gore g, u −1 … 1, t 0 … 1)
RED, DEEP, ORANGE, GOLD, CREAM, BLUE, SKY, NAVY, TEAL, TURQ, CORAL = '#9c0d0a', '#650d16', '#b83405', '#cf9110', '#e7dabf', '#123f9c', '#3f8bbb', '#0d1d4b', '#106165', '#0d817e', '#b32719'          # darker than they look: the low sun is strong and bright colours fade to white


def _pick(names, i): p = np.array([C(c) for c in names], np.float32); return p[np.clip(np.asarray(i).astype(int), 0, len(names) - 1)]
def _tri(x): return np.abs((x % 1) - .5) * 2                                     # 1 at whole numbers, 0 between them
def _put(i, where, k): return np.where(where, k, i)
def _bell(s): return np.where((s >= 0) & (s <= 1), (.5 + .5 * np.cos(math.pi * np.clip(s, 0, 1))) ** .80, np.where(s < 0, 1.0, -1.0))          # half width of a flame: broad foot, needle tip


def pat_a(g, u, t):
    """Sunrise: tongues of fire climb from the mouth into a deep blue sky, the sun stands at the crown."""
    x = (g + (u + 1) / 2 + .5) / 2; a = np.abs(x % 1 - .5) * 2; b = 1 - a; big = lambda top, k=1.0: a < k * _bell((t - .10) / (top - .10)); lit = lambda top, k=1.0: b < k * _bell((t - .04) / (top - .04)); i = np.full(len(t), 0)
    i = _put(i, big(.845, 1.32) | lit(.640, 1.26), 6); i = _put(i, big(.780, 1.14) | lit(.555, 1.12), 4); i = _put(i, big(.745), 1); i = _put(i, lit(.520), 1); i = _put(i, big(.630, .78), 2); i = _put(i, lit(.420, .76), 2); i = _put(i, big(.500, .55), 3); i = _put(i, lit(.315, .50), 3); i = _put(i, big(.33, .27), 4)
    m = b / .34 + np.abs(t - .705) / .046; i = _put(i, m < 1, 3); i = _put(i, m < .42, 4); i = _put(i, t < .045, 1)                                                                          # golden sparks between the tips
    k = np.clip((t - .825) / .175, 0, 1); i = _put(i, (t > .825) & (a < .04 + .96 * k), 3); i = _put(i, (t > .865) & (b < 1.25 * np.clip((t - .865) / .135, 0, 1)), 2); i = _put(i, t > .955, 1); i = _put(i, np.abs(t - .955) < .006, 4); return _pick((NAVY, RED, ORANGE, GOLD, CREAM, SKY, BLUE), i)


def pat_b(g, u, t):
    """Kilim: a broad red belt of stepped medallions between rows of teeth on cream cloth, hooks and chevrons above and below."""
    x = g + (u + 1) / 2; st = lambda v, n: (np.floor(v * n) + .5) / n; i = np.full(len(t), 4); a = np.abs((x / 4 % 1) - .5) * 4; y = np.abs(t - .545)                                              # a: 0 in the middle of a medallion that is four gores wide … 2 at its ends
    belt = y < .150; d = st(a, 5) / 2 + st(y / .150, 7); i = _put(i, belt, 0); i = _put(i, belt & (d < 1.02), 4); i = _put(i, belt & (d < .90), 5); i = _put(i, belt & (d < .66), 3); i = _put(i, belt & (d < .50), 0); i = _put(i, belt & (d < .30), 4); i = _put(i, belt & (d < .14), 5)
    e = st(2 - a, 5) / 2 + st(y / .150, 7); far = belt & (st(2 - a, 5) / 1.0 + st(np.abs(y - .150) / .150, 7) * 1.4 < .62); i = _put(i, far, 3); i = _put(i, belt & (e < .24), 4); i = _put(i, belt & (e < .11), 0)
    for s in (-1, 1):                                                           # border on both sides: line, teeth, line
        w = (t - .545) * s - .150; i = _put(i, (w > 0) & (w < .010), 1); i = _put(i, (w >= .010) & (w < .054), np.where(_tri(x) > (w - .012) / .040, 5, 3)); i = _put(i, (w >= .054) & (w < .063), 1)
    c = (x % 2) - 1; w = (t - .800) / .034; m = np.abs(st(c, 4)) * 1.5 + np.abs(st(w, 4)) * .78; up = (t > .762) & (t < .842); i = _put(i, up & (m < .98), np.where((g // 2) % 2 == 0, 0, 5)); i = _put(i, up & (m < .50), 3)
    v = (t - .850) / .034 + 1.0 * _tri(x / 2); i = _put(i, t > .850 + .034 * (1 - _tri(x / 2)), np.array([0, 3, 0, 5])[np.floor(v).astype(int) % 4]); i = _put(i, t > .960, 0)
    v = (t - .012) / .052 - 1.0 * _tri(x / 2); k = np.floor(v).astype(int); i = _put(i, t < .318, np.array([0, 4, 5, 4, 3, 4])[k % 6]); i = _put(i, (t < .318) & (v - k < .16) & (np.array([0, 4, 5, 4, 3, 4])[k % 6] == 4), 1); i = _put(i, (t >= .318) & (t < .327), 1); return _pick((RED, DEEP, ORANGE, GOLD, CREAM, NAVY), i)


def pat_c(g, u, t):
    """Harlequin: a net of diamonds that wind round the envelope like a staircase, every row a step further through the colours, each with a smaller one inside."""
    x = g + (u + 1) / 2; p, q = x / 2 + t * 7.5, x / 2 - t * 7.5; a, b = np.floor(p), np.floor(q); e = np.maximum(np.abs(p - a - .5), np.abs(q - b - .5)) * 2; i = ((a - b) + a * 2).astype(int) % 6
    o = _pick((RED, GOLD, BLUE, ORANGE, TURQ, NAVY), i); n = _pick((ORANGE, CREAM, SKY, GOLD, CREAM, RED), i); o = np.where((e < .46)[:, None], n, o); o = np.where((e < .20)[:, None], _pick((GOLD, RED, CREAM, DEEP, TEAL, GOLD), i), o); o = np.where((e > .925)[:, None], C(CREAM), o)
    lo = t < .060; o = np.where(lo[:, None], C(NAVY), o); o = np.where((np.abs(t - .064) < .007)[:, None], C(GOLD), o); hi = t > .895; o = np.where(hi[:, None], np.where((np.abs(x / 2 % 1 - .5) * 2 < 1.05 - (t - .895) / .11 * .7)[:, None], C(RED), C(GOLD)), o); return np.where((np.abs(t - .895) < .009)[:, None], C(NAVY), o)


def pat_d(g, u, t):
    """Tile: turquoise and cobalt like the glazed walls of old houses, a belt of golden eight-pointed stars, petals at crown and mouth."""
    x = g + (u + 1) / 2; X = (x / 2 % 1 - .5) * 4.4; Y = (t - .545) * 24.6; i = np.where(g % 2 == 0, 0, 1); a = np.abs(u); i = _put(i, (t < .43) & (g % 2 == 1) & (a < .28), 2); i = _put(i, (t > .66) & (g % 2 == 0) & (a < .22), 2)
    belt = np.abs(t - .545) < .098; i = _put(i, belt, 1); s = np.minimum(np.maximum(np.abs(X), np.abs(Y)), (np.abs(X) + np.abs(Y)) / 1.4142); i = _put(i, belt & (s < 1.62), 2); i = _put(i, belt & (s < 1.46), 3); i = _put(i, belt & (s < .98), 1); i = _put(i, belt & (s < .84), 2); i = _put(i, belt & (s < .50), 4)
    X2 = 2.2 - np.abs(X); m = X2 / .62 + np.abs(np.abs(Y) - 1.35) / .80; i = _put(i, belt & (m < 1), 0); i = _put(i, belt & (m < .45), 2)
    for c in (.447, .643): w = np.abs(t - c); i = _put(i, w < .020, 2); i = _put(i, (w < .0125), np.where((_tri(x * 1.0) > .5), 4, 3)); 
    k = np.clip((t - .72) / .28, 0, 1); b = np.abs(x / 2 % 1 - .5) * 2; pe = b < .98 * np.sin(np.clip(k, 0, 1) * math.pi * .92 + .08) ** .75; i = _put(i, (t > .72) & pe, 2); pe = b < .80 * np.sin(np.clip((k - .10) / .90, 0, 1) * math.pi * .92 + .02) ** .75; i = _put(i, (t > .75) & pe, 4); pe = b < .42 * np.sin(np.clip((k - .24) / .76, 0, 1) * math.pi * .90 + .02) ** .75; i = _put(i, (t > .79) & pe, 3); i = _put(i, t > .955, 1); i = _put(i, np.abs(t - .955) < .006, 2)
    b = 1 - b; k = np.clip(t / .30, 0, 1); i = _put(i, (t < .30) & (b < 1.02 * _bell(k)), 2); i = _put(i, (t < .27) & (b < .84 * _bell(t / .27)), 4); i = _put(i, (t < .205) & (b < .50 * _bell(t / .205)), 3); i = _put(i, t < .035, 1); return _pick((TURQ, BLUE, CREAM, GOLD, CORAL, NAVY), i)


def pat_s(g, u, t):
    """The stage balloon: big tulips in blue, gold and cream on glowing red … no letters, only cut cloth."""
    x = g + (u + 1) / 2; X = np.abs((x / 4 % 1) - .5) * 9.3; i = np.full(len(t), 0); s = (t - .335) / .405; q = np.clip(s, 1e-3, .999); in_ = (s > 0) & (s < 1); lens = lambda k, p=.75, f=1.0: k * np.sin(q ** f * math.pi) ** p
    side = 2.55 * q ** 1.25 + .35 * np.sin(q * math.pi); wd = lens(1.20, .70, .92); d = np.abs(X - side) / np.maximum(wd, 1e-3); i = _put(i, in_ & (d < 1.22) & (s < .985), 4); i = _put(i, in_ & (d < 1.0) & (s < .97), 5); i = _put(i, in_ & (d < .46) & (s > .10) & (s < .88), 3)          # two outer petals that bend outwards
    c = X / np.maximum(lens(1.62, .80, .86), 1e-3); i = _put(i, in_ & (c < 1.16), 4); i = _put(i, in_ & (c < 1.0), 3); i = _put(i, in_ & (c < .66), 2); i = _put(i, in_ & (c < .36), 4)                                                                                                                            # middle petal
    X2 = 4.65 - X; v = (t - .50) / .21; q2 = np.clip(v, 1e-3, .999); c = X2 / np.maximum(.95 * np.sin(q2 * math.pi) ** .8, 1e-3); in2 = (v > 0) & (v < 1); i = _put(i, in2 & (c < 1.0), 3); i = _put(i, in2 & (c < .60), 1); i = _put(i, in2 & (c < .30), 3)                                                                       # buds between them
    zz = _tri(x / 2); lo = t < .300; w = t - .060 * zz; i = _put(i, lo, 1); i = _put(i, lo & (np.abs(w - .195) < .017), 3); i = _put(i, lo & (np.abs(w - .150) < .012), 4); i = _put(i, lo & (np.abs(w - .098) < .017), 2); i = _put(i, np.abs(t - .306) < .010, 3); i = _put(i, np.abs(t - .322) < .005, 4)
    k = np.clip((t - .775) / .19, 0, 1); a = np.abs(u); i = _put(i, t > .775, 4); i = _put(i, (t > .775) & (a < .94 - .80 * k), np.where(g % 2 == 0, 5, 3)); i = _put(i, (t > .80) & (a < .40 - .46 * k), 2); i = _put(i, np.abs(t - .775) < .008, 1); i = _put(i, t > .950, 0); i = _put(i, np.abs(t - .950) < .006, 3); return _pick((RED, DEEP, ORANGE, GOLD, CREAM, NAVY), i)


PATTERN = {'a': pat_a, 'b': pat_b, 'c': pat_c, 'd': pat_d, 's': pat_s}

TRIM = {'a': (RED, GOLD, NAVY), 'b': (NAVY, RED, RED), 'c': (NAVY, GOLD, RED), 'd': (BLUE, CREAM, CORAL), 's': (DEEP, GOLD, NAVY)}                     # skirt, its hem and stripes, vent line


@functools.lru_cache(None)
def mean_colour(pat):
    """Average colour of a pattern, the colour of the light inside the envelope."""
    r = np.random.default_rng(1); n = 6000; t = r.uniform(.05, .95, n); w = np.sin(np.clip(t * 1.25, 0, 1) * math.pi) + .1; return ((PATTERN[pat](r.integers(0, N, n), r.uniform(-1, 1, n).astype(np.float32), t.astype(np.float32)) * w[:, None]).sum(0) / w.sum()).astype(np.float32)


# ==================================================================================================== cloth
def through(c): return np.clip(np.clip(c, 0, None) ** 1.10 * 1.32, 0, .95)          # colour of light that has passed the cloth: deeper than what it throws back


def far_side(pat, sh, soft=.17, nx=24, ny=420):
    """The pattern as light that has come through the cloth, blurred over `soft` metres (nylon scatters): picture (ny, 24 · nx, 3) over t and the angle."""
    from scipy import ndimage as nd
    g = np.repeat(np.arange(N), nx); u = np.tile((np.arange(nx) + .5) / nx * 2 - 1, N).astype(np.float32); o = np.zeros((ny, N * nx, 3), np.float32)
    for j in range(ny): t = (j + .5) / ny; m = (1 - np.abs(u)) * float(sh.r(t)) * math.sin(math.pi / N); o[j] = sc(through(PATTERN[pat](g, u, np.full(len(g), t, np.float32))), .30 + .70 * step(m, .02, .10)); o[j] = nd.gaussian_filter1d(o[j], min(60, soft / max(2 * math.pi * float(sh.r(t)) / (N * nx), 1e-3)), axis=0, mode='wrap')
    return nd.gaussian_filter1d(o, soft / sh.L * ny, axis=0, mode='nearest').astype(np.float32)


def _see(im, ang, t):
    """Reads the picture at angles (in gores) and t, smooth."""
    h, w = im.shape[:2]; x = ang / N * w - .5; y = np.clip(t * h - .5, 0, h - 1.001); x0 = np.floor(x).astype(int); y0 = y.astype(int); fx, fy = (x - x0)[:, None], (y - y0)[:, None]; A = im[y0, x0 % w] * (1 - fx) + im[y0, (x0 + 1) % w] * fx; D = im[y0 + 1, x0 % w] * (1 - fx) + im[y0 + 1, (x0 + 1) % w] * fx; return (A * (1 - fy) + D * fy).astype(np.float32)


def nylon(name, pat, sh, center=(0., 0.), flame=0.0, thin=1.0, see=.62, vent=.86):
    """Cloth of the envelope. uv: u 0..1 across the gore, v = t; rnd = (g + .5) / N. thin: strength of the light that comes through; see: how clearly the pattern
    of the other side shows; flame: strength of a burning burner below."""
    f0 = PATTERN[pat]; cx, cy = center; av = through(mean_colour(pat)); av = av * .72 + through(C(GOLD)) * .10 + .10 * av.max(); back_ = far_side(pat, sh)

    def cloth(g, u, t):
        c = np.mean([f0(g, np.clip(u + a * FOOT[0], -1, 1), np.clip(t + e * FOOT[1], 0, 1)) for a, e in ((-.75, -.25), (.25, -.75), (.75, .25), (-.25, .75))], 0); k = np.floor(t * 23 + .35).astype(int); return sc(c, .92 + .15 * rand(g.astype(int), k, seed=7))                    # every panel from another bale

    def f(q):
        L = P.Now.look.dir.astype(np.float32); sun = P.Now.look.sun; g = np.clip((q.rnd * N).astype(int), 0, N - 1); u = np.clip(q.uv[:, 0] * 2 - 1, -1, 1); t = np.clip(q.uv[:, 1], 0, 1); a = np.abs(u); r = sh.r(t).astype(np.float32); hw = r * math.sin(math.pi / N); d = sh.bu(t).astype(np.float32) * 2 * hw; m = (1 - a) * hw; s = t * sh.L
        c = cloth(g, u, t); n1 = q.fbm(.55, 3, .6, 3); n2 = q.fbm(2.4, 3, .6, 4)
        # relief: the round back of the gore, pleats at the tapes, folds towards the mouth, a soft swell
        pl = np.sin(s * 2 * math.pi / .54 + 5 * n1 + g * 2.1) * np.exp(-m / .30) * .012 * (.4 + n2); fo = np.exp(-s / 2.4) * (.040 * np.sin(u * 9.4 + g) + .024 * np.sin(u * 21 + 7 * n2)) * (1 - a ** 4)
        h = -.5 * d * u * u * .95 + pl + fo + .06 * (n1 - .5) * (1 - a * a)
        # sewing: load tapes, cross seams, the line of the parachute vent
        tape = step(m, .036, .022); k = t * 23 + .35; seam = step(np.abs(k - np.round(k)) * sh.L / 23, .024, .010); seam = np.where(t > .03, seam, 0); v = np.abs(s - vent * sh.L); vl = step(v, .07, .03) * (t > .5)
        c1 = sc(c, 1 - .16 * seam); c1 = mix(c1, c * .45 + C('#3a332c') * .25, tape * .85); c1 = mix(c1, C('#2b2422'), vl * .75); c1 = sc(c1, (1 - .28 * np.exp(-m / .11)) * (1.04 - .16 * a ** 3)); c1 = sc(c1, .95 + .10 * n2)
        dirt = np.exp(-s / 1.0) * (.15 + .5 * n2); c1 = mix(c1, c1 * C('#8a6a52'), dirt * .5)
        # light through the cloth
        X = q.P.copy(); X[:, 0] -= cx; X[:, 1] -= cy; nl = (q.N * L).sum(1); back = np.clip(-nl + .04, 0, 1); T_ = np.zeros((q.n, 3), np.float32); z = np.nonzero(back > .01)[0]
        if len(z):                                                            # where the sun ray came in: walk towards the sun until the skin is crossed
            o = X[z] - q.N[z] * .12; lo = np.zeros(len(z), np.float32); hi = np.full(len(z), 40., np.float32); found = np.zeros(len(z), bool); prev = lo.copy()
            for i in range(1, 49):
                w = np.full(len(z), i * .42, np.float32); p = o + L * w[:, None]; out = np.hypot(p[:, 0], p[:, 1]) > sh.radius(p[:, 2]) + .10; new = out & ~found; lo = np.where(new, prev, lo); hi = np.where(new, w, hi); found |= out; prev = np.where(found, prev, w)
            for _ in range(6): w = (lo + hi) / 2; p = o + L * w[:, None]; out = np.hypot(p[:, 0], p[:, 1]) > sh.radius(p[:, 2]) + .10; hi = np.where(out, w, hi); lo = np.where(out, lo, w)
            p = o + L * hi[:, None]; ang = (np.arctan2(p[:, 1], p[:, 0]) % (2 * math.pi)) / (2 * math.pi) * N; c2 = _see(back_, ang, np.clip(sh.t_of(p[:, 2]), 0, 1)); T_[z] = mix(np.broadcast_to(av * 1.05, c2.shape), c2 * 1.1, see) * np.where(found, 1, .3)[:, None]
        E = sun * (T_ * back[:, None] + av * (.15 + .10 * np.clip(-nl, -.5, 1))[:, None]); em = through(c1) * E * thin / math.pi * ((1 - .74 * tape - .30 * seam) * (1.06 - .24 * a ** 3))[:, None]; top = em.max(1, keepdims=True); em = em / np.sqrt(1 + (top / 1.75) ** 2)
        if flame: ff = flame * np.exp(-s / (.24 * sh.L)) * np.clip(s / 1.0 + .35, 0, 1); em = em + through(c1) * np.array((1.0, .60, .24), np.float32) * ff[:, None] * (1 - .8 * tape)[:, None]
        return dict(c=c1, h=h, paint=0.0, rough=.7, emit=em)
    x = Mat(name, f, avg=mean_colour(pat) * .8, rough=.7, spec=.2); x.strip = True; return x


IN = lambda t: (1 - np.asarray(t, float)) ** .85                                 # radius in the disc picture of the inside: 1 at the mouth, 0 at the crown


def lining(name, pat, sh, flame=0.0):
    """What one sees through the mouth: the inside of the envelope. uv on a disc (0..1), the mouth outside, the crown in the middle."""
    av = through(mean_colour(pat))
    def f(q):
        x, y = q.uv[:, 0] * 2 - 1, q.uv[:, 1] * 2 - 1; d = np.clip(np.hypot(x, y), 0, 1); a = (np.arctan2(y, x) % (2 * math.pi)) / (2 * math.pi) * N; g = np.clip(a.astype(int), 0, N - 1); u = ((a - g) * 2 - 1).astype(np.float32); t = np.clip(1 - d ** (1 / .85), 0, 1).astype(np.float32); c = PATTERN[pat](g, u, t); hw = sh.r(t) * math.sin(math.pi / N); m = (1 - np.abs(u)) * hw; tape = step(m, .06, .03); k = t * 23 + .35; seam = step(np.abs(k - np.round(k)) * sh.L / 23, .05, .02); c = sc(c, (1 - .6 * tape) * (1 - .25 * seam)); L = P.Now.look.dir.astype(np.float32); sun = P.Now.look.sun; nl = -(q.N * L).sum(1)
        em = through(c) * sun / math.pi * (np.clip(nl, 0, 1) * .85 + .10)[:, None] + c * av * sun / math.pi * (np.clip(-nl, 0, 1) * .45 + .16)[:, None]; top = em.max(1, keepdims=True); em = em / np.sqrt(1 + (top / 1.9) ** 2)
        if flame: em = em + through(c) * np.array((1.0, .62, .26), np.float32) * (flame * (.35 + 1.1 * np.exp(-t * 5)))[:, None]
        return dict(c=c * .35, h=np.zeros(q.n, np.float32), rough=.9, emit=em)
    m = Mat(name, f, avg=av * .5, rough=.9, spec=.1); m.disc = True; return m


def nomex(name, color, hem, seed=0):
    """Fire-proof cloth of the skirt: uv (panel, metres above the hem), stitched seams, a coloured hem, dulled by heat at the lower edge."""
    base, c1 = C(color), C(hem)
    def f(q):
        n = q.fbm(1.3, 4, .6, seed); fi = q.fbm((5, 5, .8), 3, .6, seed + 1); v = q.uv[:, 1]; u = np.abs((q.uv[:, 0] % 1) - .5) * 2; c = sc(np.broadcast_to(base, (q.n, 3)), .84 + .26 * n); c = mix(c, c1, step(np.abs(v - .10), .075, .060)); c = mix(c, c1, step(np.abs(v - .245), .020, .008)); c = mix(c, C('#4a3a30'), (step(n, .56, .82) * np.exp(-v / .5) * .35)); k = step(u, .93, .985); c = sc(c, 1 - .38 * k); c = sc(c, 1 - .30 * step(np.abs(v - .012), .02, .0)); bk = np.clip(-(q.N @ P.Now.look.dir.astype(np.float32)), 0, 1); em = through(c) * P.Now.look.sun * ((.42 * bk + .05) / math.pi * (1 - .6 * k))[:, None]
        return dict(c=c, h=.050 * (fi - .5) + .012 * np.sin(q.uv[:, 0] * 2 * math.pi) + .012 * np.sin(q.uv[:, 0] * 11 + 4 * n), rough=.85, emit=em)
    return Mat(name, f, avg=base * .8, rough=.85, spec=.1)


def gorefaces(j, n):
    """Faces of row j of a gore as (u, 0 lower | 1 upper edge): two halves; near the mouth and the crown, where the gore is narrow, only one."""
    one = lambda i: i <= 0 or i >= n - 1                                        # edges without a middle point: the lowest and the two uppermost
    lo, hi = one(j), one(j + 1)
    if lo and hi: return (((-1, 0), (1, 0), (1, 1), (-1, 1)),)
    if lo: return (((-1, 0), (0, 1), (-1, 1)), ((-1, 0), (1, 0), (0, 1)), ((1, 0), (1, 1), (0, 1)))
    if hi: return (((-1, 0), (0, 0), (-1, 1)), ((0, 0), (1, 1), (-1, 1)), ((0, 0), (1, 0), (1, 1)))
    return (((-1, 0), (0, 0), (0, 1), (-1, 1)), ((0, 0), (1, 0), (1, 1), (0, 1)))


SCOOP = 18                                                                       # degrees: the closed side of the skirt looks ahead along the trail, so the flame and the inside show from behind


def skirt(b, sh, m, drop=.66, deep=1.12, n=N, inside=True, cone=.50):
    """Skirt round the mouth; on one side it runs on down along the wires as a scoop that catches the wind."""
    r0 = float(sh.r(0)) + .015; zt = sh.z0 + .04; a0 = math.radians(SCOOP); s_ = lambda a: np.clip(math.cos((((a - a0 + math.pi) % (2 * math.pi)) - math.pi) * .92), 0, 1) ** .75; lo = lambda a: sh.z0 - drop - deep * s_(a); mid = sh.z0 - drop; rr = lambda z, e: r0 - (sh.z0 - min(z, sh.z0)) * cone + .03 * math.exp(-(z - sh.z0) ** 2 / .02) - e
    for e in ((0, .025) if inside else (0,)):
        sid = b._sid(); pt = lambda w, z: (rr(z, e) * math.cos(w), rr(z, e) * math.sin(w), z)
        for i in range(n):
            a, c = i * 2 * math.pi / n, (i + 1) * 2 * math.pi / n; za, zc = lo(a), lo(c); K = N / n; ua, uc = i * K, (i + 1) * K
            if za > mid - .02 and zc > mid - .02: b.face([pt(a, za), pt(c, zc), pt(c, zt), pt(a, zt)], m, [(ua, 0), (uc, 0), (uc, zt - zc), (ua, zt - za)], .5, e > 0, sid)
            else:
                b.face([pt(a, mid), pt(c, mid), pt(c, zt), pt(a, zt)], m, [(ua, mid - za), (uc, mid - zc), (uc, zt - zc), (ua, zt - za)], .5, e > 0, sid)
                q = [(a, za, ua, 0), (c, zc, uc, 0), (c, mid, uc, mid - zc), (a, mid, ua, mid - za)]; q = [w for w, k in zip(q, (za < mid - .02, zc < mid - .02, True, True)) if k]; b.face([pt(w[0], w[1]) for w in q], m, [(w[2], w[3]) for w in q], .5, e > 0, sid)


def envelope(b, pat, sh, flame=0.0, name=None, cx=0.0, cy=0.0, drop=.66, deep=1.12, cone=.50):
    """The whole cloth with crown ring and skirt, around the vertical axis through (cx, cy) in the axes of b (not turned)."""
    m = nylon(name or 'env_' + pat, pat, sh, (cx, cy), flame); T = sh.T; k0, k1, k2 = TRIM[pat]
    with b.at(x=cx, y=cy):
        for g in range(N):
            sid = b._sid()
            for j in range(len(T) - 1):
                for q in gorefaces(j, len(T) - 1): b.face([sh.at(g, u, T[j + k]) for u, k in q], m, [(u / 2 + .5, T[j + k]) for u, k in q], (g + .5) / N, False, sid)
        # crown: the ring that all tapes run to, and the cap of the vent
        al = P.shine('alu', '#b9bfc3', .28, 5.0, .3); zt = float(sh.z(T[-1])); rt = float(sh.r(T[-1])); P.turn(b, [(rt + .03, zt - .05), (rt + .10, zt + .03), (rt + .06, zt + .10), (rt * .70, zt + .11), (rt * .60, zt + .05), (0, zt + .06)], al, 10)
        # inside, as one sees it through the mouth: a dome with every second tape
        li = lining(m.name + '_in', pat, sh, flame); ts = (0, .13, .36, .68, 1); sid = b._sid(); k = N // 2; pt = lambda i, t: ((float(sh.r(t)) - .05) * math.cos(i * 2 * math.pi / k), (float(sh.r(t)) - .05) * math.sin(i * 2 * math.pi / k), float(sh.z(t)) - .06 * t); uv = lambda i, t: (.5 + .5 * float(IN(t)) * math.cos(i * 2 * math.pi / k), .5 + .5 * float(IN(t)) * math.sin(i * 2 * math.pi / k))
        # the inside begins at the upper edge of the inner side of the skirt, point by point: no slit through which the sky shows
        rf = float(sh.r(0)) - .010 + .03 * math.exp(-.08); foot = lambda j: (rf * math.cos(j * 2 * math.pi / N), rf * math.sin(j * 2 * math.pi / N), sh.z0 + .04); fu = lambda j: (.5 + .5 * math.cos(j * 2 * math.pi / N), .5 + .5 * math.sin(j * 2 * math.pi / N))
        for i in range(k):
            for q in (('f2', 'f1', (i + 1, ts[1])), ('f1', 'f0', (i, ts[1])), ('f1', (i, ts[1]), (i + 1, ts[1]))): b.face([foot(2 * i + int(w[1])) if isinstance(w, str) else pt(*w) for w in q], li, [fu(2 * i + int(w[1])) if isinstance(w, str) else uv(*w) for w in q], .5, False, sid)
            for t0, t1 in zip(ts[1:-1], ts[2:]): q = [(i + 1, t0), (i, t0), (i, t1), (i + 1, t1)] if t1 < 1 else [(i + 1, t0), (i, t0), (i, 1)]; b.face([pt(*w) for w in q], li, [uv(*w) for w in q], .5, False, sid)
        skirt(b, sh, nomex(m.name + '_sk', k0, k1, 3), drop, deep, cone=cone)
    return m


# ==================================================================================================== burner, wires, basket
def flame(b, x, y, z, h=2.3, r=.21, n=7, seed=0):
    """Fire above a burner: blue where the gas leaves the nozzle, white-yellow in the body, orange at the torn tips."""
    def f(q):
        v = q.uv[:, 1]; n1 = q.fbm((5, 5, 1.6), 3, .6, 5); w = np.clip(v + (n1 - .5) * .42, 0, 1); K = lambda *c: np.array(c, np.float32); c = mix(np.broadcast_to(K(.05, .15, .72), (q.n, 3)), K(1.45, .58, .07), step(w, .04, .16)); c = mix(c, K(1.28, .28, .014), step(w, .18, .42)); c = mix(c, K(1.02, .11, .004), step(w, .45, .85)); st = np.sin(q.uv[:, 0] * 2 * math.pi * 3 + 7 * n1 + 5 * v) * .5 + .5; c = c * (.74 + .34 * n1 + .26 * st)[:, None]; return dict(c=np.full((q.n, 3), .02, np.float32), h=np.zeros(q.n, np.float32), rough=.9, emit=c)
    m = Mat('flame', f, avg='#ffb060', rough=.9, spec=.0); m.glow = np.array((3.4, 1.9, .65), np.float32); rg = np.random.default_rng(seed)
    def tongue(x, y, z, h, r, n, pr, lean):
        sid = b._sid(); ph = rg.uniform(0, 6, 3); row = []
        for q, v in pr: row.append([(x + q * r * (1 + .20 * math.sin(2 * a + ph[0] + 4 * v)) * math.cos(a) + lean[0] * v * v, y + q * r * (1 + .20 * math.sin(3 * a + ph[2] - 3 * v)) * math.sin(a) + lean[1] * v * v, z + h * v) for a in np.arange(n) * 2 * math.pi / n])
        for j in range(len(row) - 1):
            for i in range(n):
                k = (i + 1) % n; v0, v1 = pr[j][1], pr[j + 1][1]; u0, u1 = i / n, (i + 1) / n
                if j == len(row) - 2: b.face((row[j][i], row[j][k], row[j + 1][0]), m, ((u0, v0), (u1, v0), (.5, v1)), .5, False, sid)
                else: b.face((row[j][i], row[j][k], row[j + 1][k], row[j + 1][i]), m, ((u0, v0), (u1, v0), (u1, v1), (u0, v1)), .5, False, sid)
    tongue(x, y, z, h, r, n, ((.42, 0), (.80, .08), (1.0, .26), (.86, .50), (.46, .78), (0, 1.0)), (.05, .10))
    for i in range(2): a = rg.uniform(0, 6.28); tongue(x + .10 * math.cos(a), y + .10 * math.sin(a), z + .30 * h, h * .52, r * .58, 4, ((.5, 0.30), (1.0, .52), (.55, .80), (0, 1.0)), (.22 * math.cos(a), .22 * math.sin(a)))


def steel(): return P.plain('steel', '#565b60', .30, 1.0, vary=.12, dirt=.3, edge=.8)
def brass(): return P.plain('brassy', '#9a6f2c', .32, 1.0, vary=.12, dirt=.3, edge=.8)
def iron(): return P.plain('blackiron', '#2a2b2d', .45, .5, vary=.12)
def leather(c='#6b3a22', name='leather'): return P.plain(name, c, .55, .35, vary=.16, scale=9, edge=.8)


def coil():
    """Steel tube wound round the head of a burner: rings of light and shade, blue and brown from the heat."""
    def f(q): k = q.z / .034; r = np.sqrt(np.clip(1 - ((k % 1) * 2 - 1) ** 2, 0, 1)); n = q.fbm(9, 3, .6, 2); c = mix(C('#5d6266'), C('#54402f'), step(n, .35, .75)); c = mix(c, C('#3f4b66'), step(n, .62, .85) * .6); return dict(c=sc(c, .18 + .95 * r), h=.007 * r, rough=np.full(q.n, .42, np.float32))
    return Mat('coil', f, avg='#3a3c40', rough=.42, spec=.9)


def burner(b, z, w=1.05, d=.80, lit=False, seed=0, n=8):
    """Frame of steel tube with two burners side by side, coils and hoses; z = height of the frame."""
    st, ir, co = steel(), iron(), coil(); b.tube([(-w / 2, -d / 2, z), (w / 2, -d / 2, z), (w / 2, d / 2, z), (-w / 2, d / 2, z)], .028, st, 4, closed=True); [b.tube([(-w / 2, y, z), (w / 2, y, z)], .018, st, 3) for y in (-.05, .05)]
    for i, x in enumerate((-.23, .23)):
        with b.at(x=x): P.turn(b, [(.075, z - .17), (.10, z + .04), (.165, z + .08)], st, n); P.turn(b, [(.172, z + .08), (.178, z + .38), (.150, z + .40), (.10, z + .20), (0, z + .18)], co, n)
        b.tube([(x, -.02, z - .14), (x * 1.4, -.10, z - .34), (x * 1.9, -.2, z - .75)], .014, ir, 3)
        if lit and i == (seed % 2): flame(b, x, 0, z + .36, 2.3, .21, 7, seed)


def wires(b, z0, z1, r1, w=1.05, d=.80, n=16):
    """Steel wires from the corners of the burner frame to the load tapes at the mouth."""
    m = P.plain('wire', '#3a3c40', .5, .4, vary=.05)
    for i in range(n): a = (i + .5) * 2 * math.pi / n; c = (math.copysign(w / 2, math.cos(a)), math.copysign(d / 2, math.sin(a)), z0); b.tube([c, (r1 * math.cos(a), r1 * math.sin(a), z1)], .011, m, 3)


def woven(name, color, band='#6a3a1c', size=.060, kind=3):
    """Wicker with two bands of dark willow woven into it, a zigzag between them (uv in metres, v = height)."""
    w = P.wicker(name, color, size, kind); f0 = w.f; dk = C(band)
    def f(q):
        r = f0(q); u, v = q.uv[:, 0], q.uv[:, 1]; k = step(np.abs(v - .905), .024, .018) + step(np.abs(v - .665), .024, .018); z = np.abs(v - .785 - .070 * (2 * _tri(u / .22) - 1)); k = np.clip(k + step(z, .026, .018), 0, 1) * (v > .5); l = (r['c'] / (C(color) + .02)).mean(1); r['c'] = mix(r['c'], sc(np.broadcast_to(dk, (q.n, 3)), np.clip(l, .2, 1.6)), k * .88); return r
    x = Mat(name, f, avg=C(color) * .7, rough=w.rough, spec=w.spec); x.dens = 1.0; return x


def basket(b, w=2.0, d=1.42, h=1.12, z=0.0, posts=2.25, frame=(1.05, .80), color='#b07c42', trim='#5e2f1c', cyl=True, rim=4, under=True, cover=None, corners=((1, -1), (-1, 1))):
    """Wicker basket: rounded corners, padded leather rim, leather foot on wooden runners, rope handles, padded posts up to the burner frame.
    cover: colours of the cloth round the posts; corners: where the gas bottles stand."""
    wk = woven('wick', color); lt, dk = leather(trim, 'rimleather'), leather('#3c2317', 'footleather'); wd = P.timber('runner', '#8a6440', .4, 3); O = P.rrect(-w / 2, w / 2, -d / 2, d / 2, .20, 2); n = len(O); ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([O, O[:1]]), axis=0), axis=1))]
    with b.at(z=z):
        for y in (-d * .33, 0, d * .33): b.box(-w * .46, w * .46, y - .035, y + .035, 0, .07, wd, 't')
        rows = [(.07, .985, dk), (.17, 1.0, dk), (.18, .985, wk), (.62, 1.0, wk), (h, 1.012, wk)]; sid = b._sid()
        for (z0, k0, _), (z1, k1, m) in zip(rows[:-1], rows[1:]):
            for i in range(n): p, q = O[i], O[(i + 1) % n]; b.face(((p[0] * k0, p[1] * k0, z0), (q[0] * k0, q[1] * k0, z0), (q[0] * k1, q[1] * k1, z1), (p[0] * k1, p[1] * k1, z1)), m, ((ln[i], z0), (ln[i + 1], z0), (ln[i + 1], z1), (ln[i], z1)), .5, False, sid if m is wk else sid + 1)
        for i in range(n): p, q = O[i] * .955, O[(i + 1) % n] * .955; b.face(((q[0], q[1], .50), (p[0], p[1], .50), (p[0], p[1], h), (q[0], q[1], h)), wk, ((ln[i + 1], .5), (ln[i], .5), (ln[i], h), (ln[i + 1], h)), .5, False, sid + 2)
        b.face([(p[0] * .95, p[1] * .95, .52) for p in O], P.plain('basketfloor', '#4a3a2c', .8), [(p[0], p[1]) for p in O]); b.tube([(p[0] * .985, p[1] * .985, h + .02) for p in O], .058, lt, rim, closed=True)
        if under: b.face([(p[0] * .985, p[1] * .985, .07) for p in O[::-1]], wk, [(p[0], p[1]) for p in O[::-1]])
        for y0, sg in ((-d / 2, -1), (d / 2, 1)):
            for x in (-w * .27, w * .27): b.tube([(x - .17, y0 * 1.0, .60), (x - .10, y0 * 1.01 + sg * .05, .47), (x + .10, y0 * 1.01 + sg * .05, .47), (x + .17, y0 * 1.0, .60)], .019, P.plain('ropey', '#b59a6c', .9, .1, vary=.2, scale=20), 3)
        for j, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            m = lt if not cover else cloth_(cover[j % len(cover)]); b.tube([(sx * (w / 2 - .10), sy * (d / 2 - .10), h - .02), (sx * frame[0] / 2, sy * frame[1] / 2, posts)], [.050, .040], m, 5)
        if cyl:
            st = steel()
            for sx, sy in corners:
                with b.at(x=sx * (w / 2 - .24), y=sy * (d / 2 - .26)): P.turn(b, [(.15, .62), (.15, h + .02), (.12, h + .13), (0, h + .17)], st, 6)


def cloth_(color): return P.plain('co' + color.lstrip('#'), color, .9, .1, vary=.16, dirt=.2, scale=7, edge=.2)


# ==================================================================================================== people in the basket (kit_kapadokya_things_folk.py)
SPOT = ((-.60, -.24, -72), (-.60, .27, -108), (.02, -.33, -18), (.34, .10, -80), (.60, -.02, 118))          # at the rim: left front, left back, front, under the burner, right
PILOT = ('pilot', 3, dict(coat='#22304f', hat='#b8322a', hat2='#efe6cf')); CREW_TRIS = 220
_W = (dict(coat='#d9a02f', hat='#efe6cf', hat2='#b8322a'), dict(coat='#2c6f8a', hat='#c8452e')); _F = (dict(coat='#b8322a', skin='#c08e69'), dict(coat='#5a7a4a', hair='#1c1512', skin='#d3a583')); _L = (dict(coat='#efe3c8', hair='#6a3a20', skin='#d8a988'), dict(coat='#b5472c', hair='#1f1410')); _P = dict(coat='#5b4a38', skin='#bd8a66'); _C = dict(coat='#c8452e', hat2='#f1e6cc', hair='#4a2f1c')
RIDE = {'a': (('wave', 0, _W[0]), ('film', 1, _F[1]), ('lean', 2, _L[0]), PILOT), 'b': (('point', 0, _P), ('cheer', 1, _C), ('film', 2, _F[1]), PILOT, ('wave', 4, _W[1])),
        'c': (('film', 0, _F[0]), ('wave', 1, _W[1]), ('point', 2, _P), PILOT), 'd': (('cheer', 0, _C), ('lean', 1, _L[1]), ('wave', 2, _W[0]), PILOT, ('film', 4, _F[0]))}


def riders(b, key, tris=CREW_TRIS):
    import kit_kapadokya_things_folk as FO
    for who, spot, kw in RIDE[key]: x, y, a = SPOT[spot]; FO.folk(b, who, x, y, .07, a, tris + (30 if who in ('wave', 'cheer') else 0), .72, 2.0, **kw)


# ==================================================================================================== whole models
SIZE = dict(a=dict(R=8.55, crown=.70), b=dict(R=8.25, crown=.58), c=dict(R=8.75, crown=.80), d=dict(R=8.40, crown=.64))
COVER = dict(a=(RED, GOLD), b=(NAVY, RED), c=(TURQ, GOLD), d=(BLUE, CREAM))
FR = (1.05, .80)


def shape(key): return Shape(z0=4.35, **SIZE[key])


def balloon(key, lit=False, rows=None):
    b = B('balloon_' + key, 11 + 'abcd'.index(key)); sh = shape(key); envelope(b, key, sh, .55 if lit else 0.0); basket(b, frame=FR, cover=COVER[key], corners=((1, -1), (1, 1))); burner(b, 2.28, *FR, lit=lit, seed=1, n=7); wires(b, 2.28, sh.z0 + .02, float(sh.r(0)), *FR, n=12); riders(b, key); b.extras = dict(kind='far'); return b


def low(key):
    """What hangs under the cloth of balloon_<key>_far: skirt, wires, frame, basket and people in a few faces."""
    b = B(f'balloon_{key}_low', 5); sh = shape(key); k0, k1, k2 = TRIM[key]; skirt(b, sh, nomex(f'env_{key}_sk', k0, k1, 3), n=12, inside=True); wk = woven('wick', '#b07c42'); lt = leather('#5e2f1c', 'rimleather'); wi = P.plain('wire', '#3a3c40', .5, .4, vary=.05); r1 = float(sh.r(0))
    O = P.rrect(-1.0, 1.0, -.71, .71, .24, 1); n = len(O); ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([O, O[:1]]), axis=0), axis=1))]
    for z0, z1, m in ((0, .17, leather('#3c2317', 'footleather')), (.17, 1.07, wk), (1.07, 1.19, lt)):
        for i in range(n): p, q = O[i], O[(i + 1) % n]; k = 1.05 if m is lt else 1.0; b.face(((p[0] * k, p[1] * k, z0), (q[0] * k, q[1] * k, z0), (q[0] * k, q[1] * k, z1), (p[0] * k, p[1] * k, z1)), m, ((ln[i], z0), (ln[i + 1], z0), (ln[i + 1], z1), (ln[i], z1)), .5, False, 3 if m is wk else 0)
    b.face([(p[0], p[1], 0) for p in O[::-1]], wk, [(p[0], p[1]) for p in O[::-1]]); b.face([(p[0], p[1], 1.10) for p in O], P.plain('basketfloor', '#4a3a2c', .8), [(p[0], p[1]) for p in O])
    for j, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))): b.tube([(sx * .90, sy * .61, 1.1), (sx * .52, sy * .40, 2.28)], [.055, .045], cloth_(COVER[key][j % 2]), 3)
    st = steel(); b.box(-.42, .42, -.18, .18, 2.12, 2.68, st); b.tube([(-.52, -.40, 2.28), (.52, -.40, 2.28), (.52, .40, 2.28), (-.52, .40, 2.28)], .035, st, 3, closed=True)
    for i in range(6): a = (i + .5) * math.pi / 3; b.tube([(math.copysign(.52, math.cos(a)), math.copysign(.40, math.sin(a)), 2.28), (r1 * math.cos(a), r1 * math.sin(a), sh.z0 - .1)], .018, wi, 3)
    for who, spot, kw in RIDE[key]:
        x, y, a = SPOT[spot]; co = cloth_(kw['coat']); hd = cloth_(kw['hat'] if kw.get('hat') else kw.get('hair', '#2a1c14')); sk = cloth_(kw.get('skin', '#c79772'))
        with b.at(x=x, y=y, rot=a): b.lathe([(.23, 1.05), (.20, 1.45), (.07, 1.53)], co, 4, a0=45, a1=405); b.lathe([(.095, 1.52), (.10, 1.66)], sk, 4, a0=45, a1=405); b.lathe([(.108, 1.66), (.09, 1.76), (0, 1.80)], hd, 4, a0=45, a1=405)
    return b


def balloon_a(): return balloon('a')
def balloon_b(): return balloon('b')
def balloon_c(): return balloon('c', True)
def balloon_d(): return balloon('d')


MODELS = dict(balloon_a=balloon_a, balloon_b=balloon_b, balloon_c=balloon_c, balloon_d=balloon_d, balloon_a_low=lambda: low('a'), balloon_b_low=lambda: low('b'), balloon_c_low=lambda: low('c'), balloon_d_low=lambda: low('d'))
