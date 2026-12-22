"""Street surfaces with the light of a map already in them: assets/tiles/<look>/<name>.webp

    python tools/bake/tiles.py balat                 # all surfaces of a look (list in SETS)
    python tools/bake/tiles.py balat slab step       # some

RGB: the surface in full sun (display colours). Alpha: how dark each point is in the shade compared with the average shade (0.5 = average; joints, holes
and cracks are always darker than the tops, water collects there), so the game can cross-fade between sun and shade with real relief.
Floors: u = along the street, v = into the picture. Walls: v = up.
Ground seen from close up (floors.py, kit_uludag_tiles.py) is computed at 4096 and saved at 2048 pixels; weak phones shrink it while they load it
(src/render/street.js). Walls (assets/textures or the generators below) have 1024 pixels: they are never near the camera."""
import math, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'textures'))
import texkit as tk
from texkit import Canvas, F, lin, mix, ramp, sat, smooth
from built import Pieces, dome, rows
from look import Look, ROOT, tone
from PIL import Image
import floors as G

N, OUT = 2048, 2048         # size of the calculation for walls, size of the finished ground


class Tile:
    """color (linear), normal (x right, y up in the picture, z out), ao, gloss 0..1, size in metres"""
    def __init__(s, color, normal, ao, size, gloss=0.0): s.c, s.n, s.ao, s.size, s.gloss = color, normal, ao, size, gloss


def from_set(name):
    c, n, ao, ro, h = tk.load(name); return Tile(c, n, ao, tk.LIB[name][0], np.clip(0.62 - ro * tk.LIB[name][1], 0, 1))


def done(cv, H, c, ao=None, cavity=.6, even=(.12, .5), size=None, gloss=0.0):
    ao = cv.ao(H, .06, 12, 7) if ao is None else ao; n = cv.normal(H); c = tk.even(cv, c * (1 - cavity * (1 - ao))[..., None], even[0] * cv.size, even[1]); return Tile(tk.resize(c, 1024), tk.nrm(tk.resize(n, 1024)), tk.resize(ao, 1024), cv.size, tk.resize(gloss, 1024) if np.ndim(gloss) else gloss)


def ashlar(seed=341, palette=('#d6b98a', '#c9aa7a', '#dfc49a', '#c2a272', '#d2b283', '#b99a6d'), size=3.0, heights=(.32, .28, .36, .30, .34, .30, .28, .34, .30, .18), wmin=.38, wmax=.8, joint='#a58c66', rough=1.0):
    """Squared stone blocks (Mardin limestone, quay walls)."""
    cv = Canvas(N, size, seed); rng = np.random.default_rng(seed); h = np.array(heights); h = h / h.sum() * size; P = Pieces(cv, rows(rng, size, h, wmin, wmax, .008, .003, .004), .008, cv.band(2, .06) * F(.0012) + cv.band(3, .02) * F(.0006), .03); d = P.d; r = lambda k, a=0., b=1.: P.rand(k, a, b); inside = smooth(-.0004, .0014, d); chip = smooth(.7, 1.7, cv.band(5, .06) + .5 * cv.band(6, .02)) * smooth(.045, .003, d); ang = r(8, .5, 1.1); mark = np.sin((P.lx * np.cos(ang) + P.ly * np.sin(ang)) * 260 + cv.band(4, .05) * 1.5) * smooth(.0, 1.2, cv.spectral(10, 2, 5, 24) + r(11, -1, 1)); pits = np.clip(-cv.spectral(9, 1.1, 50, 380) - 1.3, 0, 2) * r(19, .2, 1.4)
    H = dome(d, r(14, .006, .016)) * .009 + (P.lx * r(15, -1, 1) + P.ly * r(16, -1, 1)) * .012 + r(17, -.004, .004) + cv.band(7, .16) * .0016 * rough + mark * .0006 - chip * .007 - pits * .002; mort = -.002 + cv.spectral(21, 1.8, 8, 300) * .0008; H = mix(mort, H, inside); c = P.color(20, palette, .06) * np.exp(cv.spectral(32, 1.7, 8, 260) * .07 + cv.spectral(33, .8, 100, 400) * .04)[..., None]; c = mix(c, c * .66, sat(pits) * .5 + chip * .15); ru = smooth(.6, 1.9, cv.spectral(34, 2.0, 4, 30) + r(35, -.8, .8)); c = mix(c, c * np.array([.86, .72, .52], F), ru * .5); c = mix(tk.lin(joint) * np.exp(cv.spectral(36, 1.2, 20, 260) * .1)[..., None], c, inside)
    return done(cv, H, c)


def render_wall(seed=361, base='#cdbb9c', under='#8f6a52', size=4.0, peel=1.05):
    """Old lime render, peeling off a brick and rubble wall."""
    cv = Canvas(N, size, seed); q = cv.spectral(1, 2.6, 1, 9) + .16 * cv.band(2, .09) + .05 * cv.band(8, .025); m = smooth(peel, peel + .03, q); edge = smooth(peel - .10, peel + .0, q) * (1 - m); st = from_set('stonewall'); k = int(size / st.size); big = lambda a: np.tile(tk.resize(a, N // k), (k, k, 1) if a.ndim == 3 else (k, k)); H = cv.band(3, .5) * .003 + cv.spectral(4, 1.8, 16, 380) * .0006 + (1 - m) * .012; cr = None
    n = cv.normal(H); sn = big(st.n); n = tk.nrm(mix(n, tk.blend_normals(n, sn), m)); c = tk.lin(base) * np.exp(cv.spectral(5, 2.1, 2, 90) * .07 + cv.spectral(6, 1.0, 60, 400) * .03)[..., None]; dirt = smooth(.4, 2.0, cv.spectral(7, 2.2, 2, 20, ay=2.5)); c = mix(c, c * np.array([.70, .66, .58], F), dirt * .55); c = mix(c, tk.lin('#e6dccb'), edge * .5); sc = big(st.c); c = mix(c, sc * np.array([1.0, .93, .86], F), m); ao = cv.ao(H, .05, 12, 7) * mix(np.ones((N, N), F), big(st.ao), m); c = c * (1 - .5 * (1 - ao))[..., None]
    return Tile(tk.resize(c, 1024), tk.nrm(tk.resize(n, 1024)), tk.resize(ao, 1024), size)


MAKE = {
    'stonewall': lambda: from_set('stonewall'), 'render': render_wall, 'ashlar': ashlar, 'quay': lambda: ashlar(461, ('#9a968c', '#8c887f', '#a8a398', '#908b80', '#a09a8c'), 4.0, (.5, .5, .5, .5, .5, .5, .5, .5), .7, 1.4, '#6f6a5f', 1.4),
    'cobble': G.setts, 'slab': lambda: G.paving(401), 'step': G.treads, 'kerb': G.kerbs, 'asphalt': G.asphalt, 'concrete': G.concrete,
    'limeslab': lambda: G.paving(411, palette=('#cdb48c', '#d6bf98', '#c5ac83', '#d9c49f', '#cbb28a', '#bfa57c'), wmin=.35, wmax=.8, moss=.05, joint='#8a7452', kind='lime', polish=.8, soft=.006, gap=.007),
    'limestep': lambda: G.treads(541, ('#d3bb93', '#c6ad84', '#dcc6a0', '#ccb48b'), kind='lime', joint='#7d6849', moss=.05), 'limekerb': lambda: G.kerbs(551, ('#d6bf97', '#c9b088', '#dfcaa4', '#cfb78f'), kind='lime', joint='#86704f'),
}
# the same shapes in darker granite for the old town at night
DARK = {
    'cobble': lambda: G.setts(601, joint='#3b352d', moss=.02), 'darkslab': lambda: G.paving(441, palette=('#7d7b78', '#8a8783', '#716f6d', '#93908a', '#85807a', '#7a7876'), moss=.02, joint='#4a443b'),
    'darkstep': lambda: G.treads(551, ('#8b8883', '#7f7c78', '#96928b', '#85817b'), joint='#443e35', moss=.05), 'kerb': lambda: G.kerbs(561),
}
WALLS = {'stonewall', 'ashlar', 'render', 'quay', 'kerbwall', 'earthwall'}
# Mean display colour of every ground surface. The light strips of the maps were made for these (level.py): change both or none.
MEAN = {
    'balat': {'cobble': (0.577, 0.558, 0.528), 'slab': (0.781, 0.761, 0.712), 'step': (0.743, 0.718, 0.662), 'kerb': (0.824, 0.808, 0.771), 'asphalt': (0.593, 0.576, 0.545)},
    'mardin': {'limeslab': (0.825, 0.717, 0.564), 'limestep': (0.793, 0.679, 0.523), 'limekerb': (0.859, 0.766, 0.628)},
    'liman': {'asphalt': (0.618, 0.616, 0.596), 'concrete': (0.809, 0.804, 0.788), 'kerb': (0.840, 0.835, 0.811), 'step': (0.763, 0.751, 0.709)},
    'istanbul': {'cobble': (0.446, 0.450, 0.453), 'darkslab': (0.592, 0.599, 0.606), 'darkstep': (0.582, 0.589, 0.596), 'kerb': (0.600, 0.608, 0.607)},
    'uludag': {'trail': (0.677, 0.546, 0.391), 'trailedge': (0.509, 0.502, 0.292), 'forestfloor': (0.510, 0.442, 0.268), 'meadow': (0.413, 0.491, 0.249)}
}
SETS = {'balat': ['cobble', 'slab', 'step', 'kerb', 'stonewall', 'render', 'asphalt'], 'mardin': ['limeslab', 'limestep', 'limekerb', 'ashlar'], 'liman': ['asphalt', 'concrete', 'kerb', 'quay', 'step'], 'istanbul': ['cobble', 'darkslab', 'darkstep', 'kerb', 'stonewall'], 'uludag': ['trail', 'trailedge', 'forestfloor', 'meadow', 'earthwall']}


def light(t, look):
    """A wall → (display colour in the sun, display colour in the shade)"""
    d = np.array([look.dir[0], look.dir[2], -look.dir[1]], np.float32); n = t.n; amb0 = (look.zen * .30 + look.mid * .45 + look.hor * .25) * look.power * .62; up = n[..., 1]
    if look.lamps: d = np.array([-.35, .62, .70], np.float32); d /= np.linalg.norm(d); sun = look.lamps[1] * .16          # night: warm lamps from above and the front instead of a sun
    else: sun = look.sun
    nl = np.clip(n @ d, 0, 1); near = np.clip((t.ao - .35) / .45, 0, 1); lit = t.c * (sun / math.pi * (nl * (.35 + .65 * near))[..., None]); a = t.c * amb0 * (t.ao * (.55 + .45 * up))[..., None]
    if np.ndim(t.gloss) or t.gloss: h = d + np.array([-.3, .2, .8], np.float32); h /= np.linalg.norm(h); s = np.clip(n @ h, 0, 1) ** 40; lit = lit + (sun * .020) * (s * t.gloss)[..., None]
    return tone(lit + a, look.exposure), tone(a, look.exposure)


def expose(t, look, mean, gain=None, bump=1.5):
    """A piece of ground → (picture 0..1 with four channels, gain per colour). The gain brings the mean colour to `mean`."""
    wet = look.lamps is not None; ex = 1.0 if wet else look.exposure; lit, a, E = G.rainlight(t, look, bump) if wet else G.daylight(t, look); lit, a, E = tk.resize(lit, OUT), tk.resize(a, OUT), tk.resize(E, OUT); g = np.ones(3, F) if gain is None else gain; T = np.asarray(mean, F)
    for _ in range(14 if gain is None else 0): g = g * (T / tone(lit[::4, ::4] * g, ex).mean((0, 1), dtype=float).astype(F)) ** 1.6
    im = tone(lit * g, ex); r = tone(a * g, ex).mean(-1) / np.maximum(im.mean(-1), .02)
    # What lies in the shadow of its neighbour in the sun picture stays a little dark in the shade too, and everything deep is darker than the tops
    al = np.clip(r / np.median(r), .86, 1.10) * (.60 + .40 * smooth(.30, .92, E / np.percentile(E, 80))); return np.dstack([im, al * (.5 / al.mean())]).astype(F), g


def save(im, path, quality):
    """Writes the picture. Alpha is stored without loss and would need more room than the colours: two by two pixels share one of twelve values."""
    n = im.shape[0]; h = gaussian_filter(im[..., 3].reshape(n // 2, 2, n // 2, 2).mean((1, 3)), .5, mode='wrap'); p, q = np.percentile(h, (.3, 99.7)); h = np.round((np.clip(h, p, q) - p) / (q - p) * 11) / 11 * (q - p) + p; im = np.dstack([im[..., :3], h.repeat(2, 0).repeat(2, 1)])
    Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(path, 'WEBP', quality=quality, method=6, alpha_quality=100)


def main():
    a = sys.argv[1:]; out = a.pop(a.index('--out') + 1) if '--out' in a else None; q = int(a.pop(a.index('--quality') + 1)) if '--quality' in a else 78; a = [v for v in a if not v.startswith('--')]; look = Look(a[0]); names = a[1:] or SETS[a[0]]; out = out or os.path.join(ROOT, 'assets', 'tiles', a[0]); os.makedirs(out, exist_ok=True); make = {**MAKE, **(DARK if look.lamps else {})}; last = None
    if a[0] == 'uludag': import kit_uludag_tiles as K; make.update(K.MAKE)
    if 'trailedge' in names: names = ['trail', 'trailedge'] + [n for n in names if not n.startswith('trail')]          # the border takes light and seam from the trail
    for n in names:
        t = make[n](); p = os.path.join(out, n + '.webp')
        if n in WALLS: sun, shade = light(t, look); lh, ls = shade.mean(-1), sun.mean(-1); r = lh / np.maximum(ls, .02); Image.fromarray((np.clip(np.dstack([sun, np.clip(.5 * r / r.mean(), .12, 1)]), 0, 1) * 255 + .5).astype(np.uint8), 'RGBA').save(p, 'WEBP', quality=76, method=5, alpha_quality=50); im, g = sun, 1
        else:
            im, g = expose(t, look, MEAN[a[0]][n], last[1] if n == 'trailedge' else None, 1.5 if n == 'cobble' else 1.1); im = K.seam(last[0], im) if n == 'trailedge' else im; save(im, p, q)
            if n == 'trail': last = im, g
        print(f'{a[0]}/{n}: {t.size} m, {im.shape[0]} px, mean {np.round(im[..., :3].mean((0, 1), dtype=float), 3)}, gain {np.round(g, 2)}, {os.path.getsize(p) // 1024} KB', flush=True)


if __name__ == '__main__': main()
