"""Street surfaces with the light of a map already in them: assets/tiles/<look>/<name>.webp

    python tools/bake/tiles.py balat                 # all surfaces of a look (list in SETS)
    python tools/bake/tiles.py balat slab step       # some

RGB: the surface in full sun (display colours). Alpha: how dark each point is in the shade compared with the average shade (0.5 = average), so
the game can cross-fade between sun and shade with real relief. Floors: u = along the street, v = into the picture. Walls: v = up.
Relief and colours: assets/textures (tools/textures) or the generators below; both are periodic."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'textures'))
import texkit as tk
from texkit import Canvas, F, lin, mix, ramp, sat, smooth
from built import Pieces, dome, rows
from look import Look, ROOT, tone
from PIL import Image

N = 2048


class Tile:
    """color (linear), normal (x right, y up in the picture, z out), ao, gloss 0..1, size in metres"""
    def __init__(s, color, normal, ao, size, gloss=0.0): s.c, s.n, s.ao, s.size, s.gloss = color, normal, ao, size, gloss


def from_set(name):
    c, n, ao, ro, h = tk.load(name); return Tile(c, n, ao, tk.LIB[name][0], np.clip(0.62 - ro * tk.LIB[name][1], 0, 1))


def done(cv, H, c, ao=None, cavity=.6, even=(.12, .5), size=None, gloss=0.0):
    ao = cv.ao(H, .06, 12, 7) if ao is None else ao; n = cv.normal(H); c = tk.even(cv, c * (1 - cavity * (1 - ao))[..., None], even[0] * cv.size, even[1]); return Tile(tk.resize(c, 1024), tk.nrm(tk.resize(n, 1024)), tk.resize(ao, 1024), cv.size, tk.resize(gloss, 1024) if np.ndim(gloss) else gloss)


def slabs(seed, size=3.0, heights=(.42, .36, .46, .40, .38, .52, .46), wmin=.45, wmax=.95, palette=('#a8a294', '#b3ac9c', '#9c978b', '#bdb5a4', '#a39a89', '#aea899'), gap=.010, jitter=.004, moss=.5, worn=.5, rough=1.0, joint='#5d5446'):
    """Paving slabs of worn stone with sandy joints."""
    cv = Canvas(N, size, seed); rng = np.random.default_rng(seed); h = np.array(heights); h = h / h.sum() * size; P = Pieces(cv, rows(rng, size, h, wmin, wmax, gap, jitter, .01), .014, cv.band(2, .06) * F(.0016) + cv.band(3, .02) * F(.0007), .03); d = P.d; r = lambda k, a=0., b=1.: P.rand(k, a, b); inside = smooth(-.0004, .0014, d)
    chip = smooth(.8, 1.8, cv.band(5, .06) + .5 * cv.band(6, .02)) * smooth(.035, .003, d); bow = cv.band(7, .30) * .0016 + cv.band(8, .10) * .0008; pits = np.clip(-cv.spectral(9, 1.0, 60, 400) - 1.35, 0, 2)
    top = dome(d, r(4, .008, .018)) * .010 + (P.lx * r(10, -1, 1) + P.ly * r(11, -1, 1)) * .010 + r(12, -.0035, .0035) + (bow + cv.spectral(13, 1.6, 24, 300) * .0005) * rough - chip * .006 - pits * .0010; crack = np.zeros((N, N), F)
    lines = []
    for _ in range(7):
        a, b = rng.random(2) * size; th = rng.random() * 6.28; L = [(a, b)]
        for _ in range(rng.integers(5, 11)): th += rng.normal() * .5; a += math.cos(th) * .06; b += math.sin(th) * .06; L.append((a, b))
        lines.append(L)
    D, _ = cv.polylines(lines, .02); crack = smooth(.0035, .0006, D + cv.band(14, .01) * F(.0006)) * inside; top = top - crack * .004; sand = -.004 + cv.spectral(15, 2.0, 8, 200) * .0010 + smooth(-.012, 0, d) * .0016; H = mix(sand, np.maximum(top, sand * .5), inside); ms = smooth(.4, 1.3, cv.spectral(16, 2.2, 3, 16)) * smooth(.004, -.001, H - .001) * (d < .010) * moss; H = H + ms * .003
    ao = cv.ao(H, .05, 14, 8) * .6 + cv.ao(H, .014, 10, 5) * .4; c = P.color(20, palette, .06); g = cv.spectral(21, .7, 120, 420); t = g * .055 + cv.spectral(22, 1.6, 6, 120) * .085 + cv.band(23, .30) * .05; c = c * np.exp(t)[..., None]; c = mix(c, c * .66, sat(pits) * .5 + crack * .7 + chip * .15); w = smooth(-.2, 1.2, cv.band(24, .45) + .4 * r(25, -1, 1)) * worn; c = mix(c * .90, c * 1.10, w)
    stain = smooth(.8, 2.0, cv.spectral(26, 2.2, 3, 40)); c = mix(c, c * np.array([.72, .70, .66], F), stain * .45); js = ramp(cv.spectral(27, 1.2, 20, 260), [(-2, tk.lin(joint) * .6), (0, tk.lin(joint)), (2, tk.lin(joint) * 1.5)]); c = mix(js, c, inside * smooth(-.0005, .003, H - sand)); c = mix(c, ramp(cv.spectral(28, 1.4, 20, 200), [(-2, '#3f4a22'), (0, '#5b6a34'), (2, '#77824a')]), ms * .8)
    for _ in range(26): ix, X, Y = cv.stamp(*(rng.random(2) * size), .035); q = np.hypot(X, Y) / rng.uniform(.009, .022) + cv.band(29, .02)[ix] * .15; c[ix] = mix(c[ix], np.array([.055, .052, .05], F) * rng.uniform(.8, 2.2), (1 - smooth(.75, 1.05, q)) * .55)          # old chewing gum
    return done(cv, H, c, ao, gloss=w * .25)


def asphalt(seed=301, size=4.0, tone_='#6a6864'):
    cv = Canvas(N, size, seed); rng = np.random.default_rng(seed); _, e, i = cv.worley(cv.jitter_points(330, 330, 1, 1.0), k=2); rg = np.random.default_rng(2).random(330 * 330).astype(F)[i]; st = np.sqrt(np.clip(e / .0045, 0, 1)) * (.4 + .6 * rg); H = st * .0024 + cv.band(3, .5) * .0016 + cv.band(4, .12) * .0008; patch = np.zeros((N, N), F); seam = np.zeros((N, N), F)
    for q in ((.7, .6, 1.5, .8), (2.6, 2.4, 1.0, 1.3), (3.2, .5, .7, .55)): ix, X, Y = cv.stamp(q[0], q[1], max(q[2], q[3]) * .75); dd = np.minimum(q[2] / 2 - np.abs(X), q[3] / 2 - np.abs(Y)) + cv.band(5, .05)[ix] * F(.004); patch[ix] = np.maximum(patch[ix], smooth(-.002, .006, dd)); seam[ix] = np.maximum(seam[ix], smooth(.020, .006, np.abs(dd)))
    L = []
    for _ in range(9):
        a, b = rng.random(2) * size; th = rng.random() * 6.28; l = [(a, b)]
        for _ in range(rng.integers(12, 26)): th += rng.normal() * .42; a += math.cos(th) * .09; b += math.sin(th) * .09; l.append((a, b))
        L.append(l)
    D, _ = cv.polylines(L, .03); cr = smooth(.0065, .0012, D + cv.band(6, .02) * F(.0012)); H = H - cr * .007 + seam * .002; base = tk.lin(tone_); c = base * np.exp(cv.spectral(7, 2.0, 3, 120) * .09 + (rg - .5) * .38 * st)[..., None]; c = mix(c, tk.lin('#a9a49a') * (.7 + .5 * rg)[..., None], (rg > .86) * st * .55); c = mix(c, c * .74, patch * .8); c = mix(c, np.array([.028, .028, .03], F), sat(seam * .85 + cr * .8)); dust = smooth(.2, 1.8, cv.spectral(8, 2.2, 2, 30)); c = mix(c, tk.lin('#9a9080'), dust * .28 * (1 - st * .5)); oil = smooth(1.5, 2.6, cv.spectral(9, 2.4, 2, 14)); c = mix(c, c * .55, oil * .7)
    return done(cv, H, c, cavity=.35, even=(.2, .6))


def concrete(seed=311, size=4.0, joints=True, tone_='#a5a199'):
    cv = Canvas(N, size, seed); rng = np.random.default_rng(seed); H = cv.band(1, .6) * .0016 + cv.spectral(2, 1.6, 20, 420) * .00042; pits = np.clip(-cv.spectral(3, .8, 90, 420) - 1.75, 0, 2); H = H - pits * .0022; j = np.zeros((N, N), F)
    if joints:
        for a in (0, 2.0): j = np.maximum(j, smooth(.011, .004, np.abs((cv.x - a + size / 2) % size - size / 2))); j = np.maximum(j, smooth(.011, .004, np.abs((cv.y - a + size / 2) % size - size / 2)))
        H = H - j * .008
    sweep = np.sin((cv.y + cv.band(4, .5) * F(.012)) * 2 * np.pi / size * 420) * .00016; H = H + sweep; L = []
    for _ in range(6):
        a, b = rng.random(2) * size; th = rng.random() * 6.28; l = [(a, b)]
        for _ in range(rng.integers(8, 20)): th += rng.normal() * .38; a += math.cos(th) * .11; b += math.sin(th) * .11; l.append((a, b))
        L.append(l)
    D, _ = cv.polylines(L, .02); cr = smooth(.004, .0008, D + cv.band(6, .02) * F(.0009)); H = H - cr * .005; c = tk.lin(tone_) * np.exp(cv.spectral(7, 2.1, 2, 60) * .075 + cv.spectral(8, 1.0, 60, 420) * .045)[..., None]; panel = np.random.default_rng(9).normal(size=4)[((cv.x // 2).astype(int) % 2) * 2 + (cv.y // 2).astype(int) % 2] if joints else 0; c = c * np.exp(panel * .055)[..., None] if joints else c; c = mix(c, c * .45, sat(pits * .8 + cr * .8 + j * .75)); st = smooth(.7, 2.1, cv.spectral(10, 2.3, 2, 24)); c = mix(c, c * np.array([.70, .66, .60], F), st * .55); wh = smooth(1.1, 2.4, cv.spectral(11, 2.2, 3, 40)); c = mix(c, tk.lin('#cfcac0'), wh * .35)
    return done(cv, H, c, cavity=.4, even=(.25, .4))


def step(seed=321, palette=('#b2ab9b', '#a59e8f', '#bdb6a5', '#aaa292'), size=4.0, worn=1.0, wall=False):
    """One row of long stair stones: v runs over the DEPTH of a tread (0 at the riser behind it, 1 at the nose), four stones long. The picture
    holds eight different treads next to each other in v."""
    K = 8; cv = Canvas(N, size, seed); rng = np.random.default_rng(seed); t = (cv.v * K) % 1; row = np.minimum((cv.v * K).astype(int), K - 1); quads = []
    for k in range(K):
        x = rng.random() * size
        for w in (lambda q: q / q.sum() * size)(rng.uniform(.8, 1.6, rng.integers(3, 5))): quads.append([(x + .004, k * size / K + .001), (x + w - .004, k * size / K + .001), (x + w - .004, (k + 1) * size / K - .001), (x + .004, (k + 1) * size / K - .001)]); x += w
    P = Pieces(cv, quads, .008, cv.band(2, .05) * F(.0009), .02); d = P.d; r = lambda k, a=0., b=1.: P.rand(k, a, b); inside = smooth(-.0004, .0012, d); dish = np.exp(-((((cv.x + size * .1) % size) / size - .5) / .22) ** 2) * worn; chip = smooth(.9, 1.9, cv.band(5, .07) + .5 * cv.band(6, .02)) * smooth(.90, .985, t); pits = np.clip(-cv.spectral(9, 1.0, 60, 400) - 1.4, 0, 2)
    H = dome(d, .010) * .006 + cv.band(7, .25) * .0014 + cv.spectral(13, 1.6, 24, 300) * .0005 + r(12, -.002, .002) - chip * .008 - pits * .0010 - dish * smooth(.3, .9, t) * .004; H = mix(H * 0 - .004, H, inside); g = cv.spectral(21, .7, 120, 420); c = P.color(20, palette, .06) * np.exp(g * .05 + cv.spectral(22, 1.6, 6, 120) * .08)[..., None]; c = mix(c, c * .62, sat(pits) * .5 + chip * .2)
    ao = cv.ao(H, .04, 12, 7); inner = 1 - .62 * np.exp(-t / .16) - .16 * np.exp(-t / .45); nose = smooth(.86, .97, t) * (1 - chip); c = c * (.90 + .24 * nose + .10 * dish * smooth(.2, .8, t))[..., None]; dirt = np.exp(-t / .13) * smooth(-1.4, .8, cv.spectral(24, 1.8, 6, 90)); c = mix(c, tk.lin('#5b5242'), dirt * .62); ms = np.exp(-t / .10) * smooth(.4, 1.4, cv.spectral(25, 2.0, 5, 40)); c = mix(c, tk.lin('#5d6b36'), ms * .6)
    c = c * inner[..., None]; c = mix(tk.lin('#4f473b') * inner[..., None], c, inside); return Tile(tk.resize(c, 1024), tk.nrm(tk.resize(cv.normal(H), 1024)), tk.resize(ao * (.55 + .45 * inner), 1024), size)


def kerb(seed=331, palette=('#b9b3a6', '#aaa497', '#c3bdaf', '#b1aa9b'), size=4.0, h=.5):
    """Long hewn stones, two courses in v (0.5 m of the tile height each side)."""
    cv = Canvas(N, size, seed); rng = np.random.default_rng(seed); quads = []
    for k in range(8):
        x = rng.random() * size
        for w in (lambda q: q / q.sum() * size)(rng.uniform(.7, 1.3, 4)): quads.append([(x + .004, k * h + .003), (x + w - .004, k * h + .003), (x + w - .004, (k + 1) * h - .003), (x + .004, (k + 1) * h - .003)]); x += w
    P = Pieces(cv, quads, .010, cv.band(2, .06) * F(.0014) + cv.band(3, .02) * F(.0006), .02); d = P.d; r = lambda k, a=0., b=1.: P.rand(k, a, b); inside = smooth(-.0004, .0012, d); chip = smooth(.7, 1.7, cv.band(5, .06) + .5 * cv.band(6, .02)) * smooth(.04, .003, d); mark = np.sin((cv.x * .8 + cv.y) * 210 + cv.band(4, .06) * 1.6) * smooth(.0, 1.2, cv.spectral(10, 2, 5, 24)); H = dome(d, .016) * .012 + cv.band(7, .2) * .0014 + mark * .0005 + r(12, -.003, .003) - chip * .008 - np.clip(-cv.spectral(9, 1.0, 60, 400) - 1.35, 0, 2) * .0012; H = mix(H * 0 - .006, H, inside); c = P.color(20, palette, .06) * np.exp(cv.spectral(21, .8, 100, 420) * .06 + cv.spectral(22, 1.8, 6, 120) * .08)[..., None]; c = mix(c, c * .7, chip * .3); c = mix(tk.lin('#6d6455'), c, inside)
    return done(cv, H, c)


def ashlar(seed=341, palette=('#d6b98a', '#c9aa7a', '#dfc49a', '#c2a272', '#d2b283', '#b99a6d'), size=3.0, heights=(.32, .28, .36, .30, .34, .30, .28, .34, .30, .18), wmin=.38, wmax=.8, joint='#a58c66', rough=1.0):
    """Squared stone blocks (Mardin limestone, quay walls)."""
    cv = Canvas(N, size, seed); rng = np.random.default_rng(seed); h = np.array(heights); h = h / h.sum() * size; P = Pieces(cv, rows(rng, size, h, wmin, wmax, .008, .003, .004), .008, cv.band(2, .06) * F(.0012) + cv.band(3, .02) * F(.0006), .03); d = P.d; r = lambda k, a=0., b=1.: P.rand(k, a, b); inside = smooth(-.0004, .0014, d); chip = smooth(.7, 1.7, cv.band(5, .06) + .5 * cv.band(6, .02)) * smooth(.045, .003, d); ang = r(8, .5, 1.1); mark = np.sin((P.lx * np.cos(ang) + P.ly * np.sin(ang)) * 260 + cv.band(4, .05) * 1.5) * smooth(.0, 1.2, cv.spectral(10, 2, 5, 24) + r(11, -1, 1)); pits = np.clip(-cv.spectral(9, 1.1, 50, 380) - 1.3, 0, 2) * r(19, .2, 1.4)
    H = dome(d, r(14, .006, .016)) * .009 + (P.lx * r(15, -1, 1) + P.ly * r(16, -1, 1)) * .012 + r(17, -.004, .004) + cv.band(7, .16) * .0016 * rough + mark * .0006 - chip * .007 - pits * .002; mort = -.002 + cv.spectral(21, 1.8, 8, 300) * .0008; H = mix(mort, H, inside); c = P.color(20, palette, .06) * np.exp(cv.spectral(32, 1.7, 8, 260) * .07 + cv.spectral(33, .8, 100, 400) * .04)[..., None]; c = mix(c, c * .66, sat(pits) * .5 + chip * .15); ru = smooth(.6, 1.9, cv.spectral(34, 2.0, 4, 30) + r(35, -.8, .8)); c = mix(c, c * np.array([.86, .72, .52], F), ru * .5); c = mix(tk.lin(joint) * np.exp(cv.spectral(36, 1.2, 20, 260) * .1)[..., None], c, inside)
    return done(cv, H, c)


def brick(seed=351, palette=('#a4553a', '#94482f', '#b26346', '#8a4430', '#a95c40', '#7c3d2c'), size=2.0):
    cv = Canvas(N, size, seed); rng = np.random.default_rng(seed); n = 26; P = Pieces(cv, rows(rng, size, [size / n] * n, .20, .225, .010, .002, .0), .006, cv.band(2, .03) * F(.0010) + cv.band(3, .01) * F(.0005), .02); d = P.d; r = lambda k, a=0., b=1.: P.rand(k, a, b); inside = smooth(-.0004, .0012, d); chip = smooth(.7, 1.7, cv.band(5, .04) + .5 * cv.band(6, .015)) * smooth(.02, .003, d); pits = np.clip(-cv.spectral(9, 1.0, 60, 420) - 1.3, 0, 2); H = dome(d, .006) * .006 + r(17, -.002, .002) + cv.spectral(13, 1.5, 24, 380) * .0005 - chip * .005 - pits * .0012; mort = -.003 + cv.spectral(21, 1.6, 10, 380) * .0007; H = mix(mort, H, inside)
    c = P.color(20, palette, .09) * np.exp(cv.spectral(32, 1.4, 12, 300) * .08)[..., None]; c = mix(c, c * .6, sat(pits) * .5 + chip * .2); c = mix(c, tk.lin('#cbb9a6'), smooth(1.0, 2.3, cv.spectral(34, 2.0, 3, 40)) * .35); c = mix(tk.lin('#a89c8a') * np.exp(cv.spectral(36, 1.2, 20, 300) * .1)[..., None], c, inside); return done(cv, H, c)


def render_wall(seed=361, base='#cdbb9c', under='#8f6a52', size=4.0, peel=1.05):
    """Old lime render, peeling off a brick and rubble wall."""
    cv = Canvas(N, size, seed); q = cv.spectral(1, 2.6, 1, 9) + .16 * cv.band(2, .09) + .05 * cv.band(8, .025); m = smooth(peel, peel + .03, q); edge = smooth(peel - .10, peel + .0, q) * (1 - m); st = from_set('stonewall'); k = int(size / st.size); big = lambda a: np.tile(tk.resize(a, N // k), (k, k, 1) if a.ndim == 3 else (k, k)); H = cv.band(3, .5) * .003 + cv.spectral(4, 1.8, 16, 380) * .0006 + (1 - m) * .012; cr = None
    n = cv.normal(H); sn = big(st.n); n = tk.nrm(mix(n, tk.blend_normals(n, sn), m)); c = tk.lin(base) * np.exp(cv.spectral(5, 2.1, 2, 90) * .07 + cv.spectral(6, 1.0, 60, 400) * .03)[..., None]; dirt = smooth(.4, 2.0, cv.spectral(7, 2.2, 2, 20, ay=2.5)); c = mix(c, c * np.array([.70, .66, .58], F), dirt * .55); c = mix(c, tk.lin('#e6dccb'), edge * .5); sc = big(st.c); c = mix(c, sc * np.array([1.0, .93, .86], F), m); ao = cv.ao(H, .05, 12, 7) * mix(np.ones((N, N), F), big(st.ao), m); c = c * (1 - .5 * (1 - ao))[..., None]
    return Tile(tk.resize(c, 1024), tk.nrm(tk.resize(n, 1024)), tk.resize(ao, 1024), size)


MAKE = {
    'cobble': lambda: from_set('cobble'), 'stonewall': lambda: from_set('stonewall'), 'planks': lambda: from_set('planks'), 'metal': lambda: from_set('metal'), 'gravel': lambda: from_set('gravel'),
    'slab': lambda: slabs(401), 'asphalt': asphalt, 'concrete': concrete, 'step': step, 'kerb': kerb, 'brick': brick, 'render': render_wall,
    'limeslab': lambda: slabs(411, palette=('#cdb48c', '#d8c19a', '#c2a87f', '#dcc7a2', '#c9b088', '#b89d74'), wmin=.35, wmax=.8, moss=.12, worn=.8, joint='#8a7452'), 'limestep': lambda: step(421, ('#d3bb93', '#c6ad84', '#dcc6a0', '#ccb48b')), 'limekerb': lambda: kerb(431, ('#d6bf97', '#c9b088', '#dfcaa4', '#cfb78f')), 'ashlar': ashlar,
    'darkslab': lambda: slabs(441, palette=('#7d7b78', '#8a8783', '#716f6d', '#93908a', '#85807a', '#7a7876'), moss=.25, joint='#4a443b'), 'darkstep': lambda: step(451, ('#8b8883', '#7f7c78', '#96928b', '#85817b')), 'quay': lambda: ashlar(461, ('#9a968c', '#8c887f', '#a8a398', '#908b80', '#a09a8c'), 4.0, (.5, .5, .5, .5, .5, .5, .5, .5), .7, 1.4, '#6f6a5f', 1.4),
}
WALLS = {'stonewall', 'ashlar', 'brick', 'render', 'quay', 'kerbwall'}
SETS = {
    'balat': ['cobble', 'slab', 'step', 'kerb', 'stonewall', 'render', 'asphalt', 'brick'], 'mardin': ['limeslab', 'limestep', 'limekerb', 'ashlar', 'gravel'],
    'liman': ['asphalt', 'concrete', 'kerb', 'quay', 'step', 'metal', 'planks'], 'istanbul': ['cobble', 'darkslab', 'darkstep', 'kerb', 'stonewall', 'brick', 'asphalt'],
}


def rain(t, look, wet, wall, bump=2.4):
    """Rain on stone at night: dark cool granite with a film of water. The picture is neutral and bright (the strip of the map brings colour and
    darkness), and it glitters where the bumps of the stones face the lamps further down the street."""
    from scipy.ndimage import gaussian_filter as blur
    c = t.c; g = c @ np.array([.3, .59, .11], F); c = mix(np.repeat(g[..., None], 3, 2), c, .55); m = float(g.mean()); c = c * np.array([.95, 1.0, 1.07], F); c = c * ((g / m) ** .3)[..., None]; up = t.n[..., 1] if wall else t.n[..., 2]; film = np.stack([blur(t.n[..., i], 5, mode='wrap') * .75 + blur(t.n[..., i], 1.5, mode='wrap') * .25 for i in range(3)], -1)
    n = film * np.array([bump, bump, 1.0], F); n = n / np.linalg.norm(n, axis=-1, keepdims=True); s = np.zeros(c.shape[:2], F); hollow = np.clip((blur(t.ao, 2, mode='wrap') - .35) / .45, 0, 1)
    for x, y, k, w in ((-.16, .04, 30, .60), (-.34, .12, 22, .50), (-.48, -.08, 70, 1.1), (.10, .16, 60, .30)): h = np.array([x, y, 1.0], F); h /= np.linalg.norm(h); s += w * np.clip(n @ h, 0, 1) ** k
    a = c / m * .060 * ((t.ao * (.45 + .55 * up)) * (.5 + .5 * hollow))[..., None]; sun = a + (s * (.03 + .97 * hollow) * (g / m) ** .5 * .105)[..., None] * np.array([.97, 1.0, 1.04], F); return tone(sun * wet.get('bright', 1.0), 1.0), tone(a, 1.0)


def light(t, look, wall):
    """→ (display colour in the sun, display colour in the shade)"""
    d = np.array([look.dir[0], look.dir[2], -look.dir[1]] if wall else look.dir, np.float32); n = t.n; amb0 = look.zen * .30 + look.mid * .45 + look.hor * .25; amb0 = amb0 * look.power * (0.62 if wall else 0.86); up = n[..., 1] if wall else n[..., 2]
    if look.lamps:                                                             # night: warm lamps from above and the front instead of a sun
        d = np.array([-.35, .62, .70] if wall else [-.30, -.45, .84], np.float32); d /= np.linalg.norm(d); sun = look.lamps[1] * (0.16 if wall else 0.20)
    else: sun = look.sun
    nl = np.clip(n @ d, 0, 1); near = np.clip((t.ao - .35) / .45, 0, 1); lit = t.c * (sun / math.pi * (nl * (.35 + .65 * near))[..., None]); a = t.c * amb0 * (t.ao * (.55 + .45 * up))[..., None]
    if np.ndim(t.gloss) or t.gloss: h = d + np.array([-.3, -.55, .5] if not wall else [-.3, .2, .8], np.float32); h /= np.linalg.norm(h); s = np.clip(n @ h, 0, 1) ** 40; lit = lit + (sun * .020) * (s * t.gloss)[..., None]
    return tone(lit + a, look.exposure), tone(a, look.exposure)


def main():
    a = sys.argv[1:]
    if a[0] == 'uludag': import kit_uludag_tiles; MAKE.update(kit_uludag_tiles.MAKE); WALLS.update(('rockface', 'earthwall')); SETS['uludag'] = list(kit_uludag_tiles.MAKE)
    out = a.pop(a.index('--out') + 1) if '--out' in a else None; a = [v for v in a if v != '--out']; look = Look(a[0]); names = a[1:] or SETS[a[0]]; out = out or os.path.join(ROOT, 'assets', 'tiles', a[0]); os.makedirs(out, exist_ok=True); info = {}
    for n in names:
        t = MAKE[n](); wall = n in WALLS; wet = look.d.get('wet', {}); sun, shade = rain(t, look, wet, wall, 2.4 if n == 'cobble' else 1.1) if n in wet.get('tiles', ()) else light(t, look, wall); ls, lh = sun.mean(-1), shade.mean(-1); r = lh / np.maximum(ls, .02); k = r.mean(); al = np.clip(.5 * r / k, .12, 1); im = np.dstack([sun, al]); im = Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA'); p = os.path.join(out, n + '.webp'); im.save(p, 'WEBP', quality=76, method=5, alpha_quality=50)
        print(f'{a[0]}/{n}: {t.size} m, sun {np.round(sun.reshape(-1, 3).mean(0), 2)}, shade ratio {k:.2f} {np.round(shade.reshape(-1, 3).mean(0) / sun.reshape(-1, 3).mean(0), 2)}, {os.path.getsize(p) // 1024} KB', flush=True)
    if a[0] == 'uludag' and 'trailedge' in names: kit_uludag_tiles.seam(out)


if __name__ == '__main__': main()
