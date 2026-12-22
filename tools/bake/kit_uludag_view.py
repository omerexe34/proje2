"""Test picture of the mountain kit: a piece of forest trail as the upright phone shows it (baked pictures only, as in the game)."""
import math, os
import numpy as np
from PIL import Image
from bake import View, shoot
from look import ROOT
import bake as _K
import sky as SKY

_K.range = lambda *a: range(28) if a == (5,) else range(*a)                      # the test picture looks through up to 28 cut-out cards

SL = -0.15                                                                      # the trail falls 15 cm per metre


class Floor: pass


def floor(name, y0, y1, x0=-14., x1=130., size=4.0, rise=0.0, z=0.0, step=4.0):
    """Strip of ground with one of the tiles. rise: height gained per metre away from the trail."""
    p = os.path.join(ROOT, 'assets/tiles/uludag', name + '.webp')
    im = np.asarray(Image.open(p).convert('RGBA'), np.float32).copy() / 255 if os.path.exists(p) else np.ones((8, 8, 4), np.float32) * {'trail': (.62, .48, .33, 1), 'meadow': (.45, .60, .25, 1), 'forestfloor': (.45, .40, .24, 1)}.get(name, (.5, .5, .5, 1)); im[..., 3] = 1; n = im.shape[0]; V, A = [], []
    for x in np.arange(x0, x1, step):
        for y in np.arange(y0, y1 - 1e-6, step):
            a, b = x + step, min(y + step, y1); h = lambda x, y: SL * x + z + rise * (abs(y) - min(abs(y0), abs(y1))); P = [(x, y), (a, y), (a, b), (x, b)]; q = [np.array([(u - x0) % size if u != a else (x - x0) % size + step, (v - y0) % size if v != b else (y - y0) % size + (b - y)]) / size for u, v in P]; Q = [(u, v, h(u, v)) for u, v in P]
            for t in ((0, 1, 2), (0, 2, 3)): V += [Q[i] for i in t]; A += [(q[i][0] * n, (1 - q[i][1]) * n) for i in t]
    m = Floor(); m.V = np.array(V); m.tri = np.arange(len(V)).reshape(-1, 3); m.at = np.array(A, np.float32).reshape(-1, 3, 2); m.rgba = im; m.cut = False; m.name = name; return m


def backdrop(view, look):
    p = os.path.join(ROOT, 'assets/sky/uludag.webp'); w, h = view.size; yy, xx = np.mgrid[0:h, 0:w]; d = view.rays(xx.ravel() + .5, yy.ravel() + .5)
    if not os.path.exists(p): from look import tone; return tone(look.sky(np.column_stack([d[:, :2], np.maximum(d[:, 2], 0)])), look.exposure).reshape(h, w, 3)
    im = np.asarray(Image.open(p).convert('RGB'), np.float32) / 255; a = np.degrees(np.arctan2(d[:, 0], d[:, 1])); e = np.degrees(np.arcsin(d[:, 2])); W = SKY.A1 - SKY.A0; q = np.mod(a - SKY.A0, 2 * W); q = np.where(q > W, 2 * W - q, q); x = np.clip(q / W * im.shape[1], 0, im.shape[1] - 1).astype(int); y = np.clip((SKY.E1 - e) / (SKY.E1 - SKY.E0) * im.shape[0], 0, im.shape[0] - 1).astype(int); return im[y, x].reshape(h, w, 3)


def picture(ms, places, path, look, eye, at, fov=62, size=(540, 1080), aa=2, fog=True):
    v = View(eye, at, fov, size); o, d = shoot(ms, v, aa, None, None, places); bg = backdrop(v, look); c = o[..., :3]
    if fog: f = look.d['fog']; k = np.minimum(f['max'], 1 - np.exp(-d * f['density'] * 1.2))[..., None]; c = c * (1 - k) + np.array([int(f['color'][i:i + 2], 16) / 255 for i in (1, 3, 5)]) * k
    c = c * o[..., 3:] + bg * (1 - o[..., 3:]); Image.fromarray((np.clip(c, 0, 1) * 255).astype(np.uint8)).save(path); print('picture', path, flush=True)


def forest(ms, seed=4, x1=110, dens=1.0):
    """Floors and a forest on both sides → meshes, places."""
    by = {m.name: i for i, m in enumerate(ms)}; ms = list(ms); r = np.random.default_rng(seed); P = []
    for a in (('trail', -1.9, 3.9), ('meadow', 3.9, 8.0, .10), ('meadow', -5.9, -1.9, -.02), ('forestfloor', 8.0, 60.0, .16), ('forestfloor', -45.9, -5.9, -.10)):
        ms.append(floor(a[0], a[1], a[2], rise=a[3] if len(a) > 3 else 0.0, x1=x1, z=.41 if a[1] == 8.0 else -.08 if a[1] == -45.9 else 0)); P.append((len(ms) - 1, 0, 0, 0))
    gz = lambda x, y: SL * x + (.10 * max(0, min(y, 8) - 3.9) + .16 * max(0, y - 8) if y > 0 else -.02 * max(0, -1.9 - y) - .10 * max(0, -5.9 - y))
    put = lambda n, x, y, dz=0, flip=False, tint=None: n in by and P.append((by[n], x, y, gz(x, y) + dz, flip, tint)); any_ = lambda *n: [q for q in n if q in by]; T = any_('fir_a', 'fir_b', 'fir_c', 'fir_d'); used = []
    for i in range(int(900 * dens)):
        x = r.uniform(-9, x1); y = r.choice([1, -1], p=[.62, .38]) * r.uniform(0, 1) ** 1.4 * 30; y = y + 6.2 if y > 0 else y - 5.0
        if any(math.hypot(x - a, y - b) < 2.7 for a, b in used): continue
        used.append((x, y))
        if T: n = T[int(r.integers(len(T)))] if r.random() > .06 or 'beech' not in by else 'beech'; put('snag' if r.random() < .03 else n, x, y, 0, bool(r.random() < .5))
    small = any_('fern_patch', 'grass_patch_a', 'grass_patch_b', 'flowers_yellow', 'flowers_white', 'flowers_purple', 'blueberry', 'shrub_b', 'moss_stones', 'fir_young_b', 'grass_patch_a', 'fern_patch'); mid = any_('fir_young_a', 'shrub_a', 'boulder_a', 'rock_a', 'rock_b', 'rock_c', 'stump', 'log_a')
    for x in np.arange(-8, x1 * .7, .9):
        for y0, y1, L in ((4.2, 6.5, small), (-4.2, -2.3, small), (6, 11, small)):
            if L and r.random() < .72: put(L[int(r.integers(len(L)))], x + r.uniform(-.4, .4), r.uniform(y0, y1), 0, bool(r.random() < .5))
        if mid and r.random() < .22: put(mid[int(r.integers(len(mid)))], x, r.choice([1, -1]) * r.uniform(4.6, 6.5) + .3, -.1, bool(r.random() < .5))
    return ms, P, put, gz


def main(ms, path, look):
    """Three upright pictures side by side: forest trail; hut, barn and ramp; log, bridge and slab."""
    o = []; cam = dict(eye=(-7.5, -.2, 3.6), at=(10, .9, -.9))
    m, P, put, gz = forest(ms, 4); put('kicker_log_m', 9, .9, .05); put('rock_b', 4, 5.2); put('signpost_trail', 5.0, -2.7); picture(m, P, path + '.a.png', look, **cam); o.append(path + '.a.png')
    m, P, put, gz = forest(ms, 9, 90, .75); P = [p for p in P if not (p[2] > 4 and 0 < p[1] < 34 and p[0] < len(ms)) and not (p[2] < -2.2 and 3 < p[1] < 24 and p[0] < len(ms))]; put2 = lambda n, x, y, z: P.append(([q.name for q in ms].index(n), x, y, z))
    put2('hut_a', 4, 6.4, gz(6, 5)); put2('hut_c', 18, 7.6, gz(20, 5)); put2('start_gate', 14, 0, gz(14, 0)); put2('cliff_a', -1, 7.0, gz(0, 6)); [put2('fence_wood', 2 + 2.6 * i, -2.6, gz(2 + 2.6 * i, -2)) for i in range(7)]; put2('spring_fountain', 0.2, 4.6, gz(0, 4)); put2('picnic_table', 8, -4.6, gz(8, -4)); put2('beehives', 12.5, -4.6, gz(12, -4)); put2('cable_pylon', 34, 9, gz(34, 9) - .3); picture(m, P, path + '.b.png', look, **cam); o.append(path + '.b.png')
    m, P, put, gz = forest(ms, 12, 110, .9); P = [p for p in P if not (abs(p[2] - .9) < 5.4 and p[0] < len(ms))]; put2 = lambda n, x, y, z: P.append(([q.name for q in ms].index(n), x, y, z)); put2('log_ride', 0, .9, 1.4); put2('bridge_log', 16, .9, .2); put2('barn_roof', 30, .9, -2.2); put2('rock_slab', 43, .9, -4.0); picture(m, P, path + '.c.png', look, eye=(-7.5, .6, 4.6), at=(12, 1.0, -.6)); o.append(path + '.c.png')
    im = [Image.open(q) for q in o]; w = Image.new('RGB', (sum(i.size[0] for i in im) + 20, im[0].size[1])); x = 0
    for i in im: w.paste(i, (x, 0)); x += i.size[0] + 10
    w.save(path); [os.remove(q) for q in o]
