"""Far scenery of the Balat map: the hillside full of houses behind the street.   python tools/bake/backdrop_balat.py town [--draft]"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look import ROOT, Look  # noqa: E402
from scene import Strip, Thing, render, save  # noqa: E402
import kit_balat as KB  # noqa: E402

PAINT = ['#f2c9b0', '#e8a08c', '#f1d58f', '#bcd6c2', '#9fc3d6', '#e6e0d2', '#d9b6c6', '#c9d38f', '#f0b578', '#b9c6e2', '#efe6d6', '#e9dcc4', '#f3ead9']


def houses(look):
    return [f().mesh() for n, f in KB.PROPS.items() if n.startswith('house')]


def town(look, W=240.0, rows=7, seed=4):
    """Rows of houses up a hill; repeats every W metres."""
    r = np.random.default_rng(seed); M = houses(look); wid = [float(m.V[:, 0].max() - m.V[:, 0].min()) - .16 for m in M]; T = []
    for k in range(rows):
        y = 62 + k * 13 + r.uniform(-1, 1); base = -9 + k * 4.6; x = -W * .2 + r.uniform(0, 6)
        while x < W * 1.35:
            i = r.integers(len(M)); 
            if r.random() < .16: x += r.uniform(2.5, 7)
            z = base + 1.6 * np.sin(x / W * 2 * np.pi * 2 + k) + r.uniform(-.7, .7); T.append((k, i, x, y + r.uniform(-1.5, 1.5), z, PAINT[r.integers(len(PAINT))], 1 + r.uniform(-.06, .08))); x += wid[i]
    out = [];                                                                   # one period, repeated on both sides
    for k, i, x, y, z, t, s in T:
        if 0 <= x < W:
            for q in (-W, 0, W): out.append(Thing(M[i], x + q, y, z, tint=t, sz=s))
    return out


def main():
    a = sys.argv[1:]; look = Look('balat'); draft = '--draft' in a; W = 240.0; H = 52.0; px = (1536 if draft else 4096); size = (px, int(px * H / W)); img = render(town(look, W), look, Strip(W, H, z0=-14, depth=95), size, aa=1 if draft else 2, n_sun=2 if draft else 4, n_sky=4 if draft else 8, haze=('#c3d3df', 260, .8)); o = a[a.index('--out') + 1] if '--out' in a else os.path.join(ROOT, 'assets', 'levels', 'balat', 'town.webp'); save(img, o)


if __name__ == '__main__': main()
