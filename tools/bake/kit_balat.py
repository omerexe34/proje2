"""Houses of Balat (Istanbul): narrow, colourful, with bays over the street. Baked with the light of the level 'balat'.

    python tools/bake/kit_balat.py [names…] [--size 1024] [--draft] [--sheet folder] [--out file.glb]
Without names all props are built. Every house stands with its left front corner at the origin, front towards the camera; the
walls go 4 m below street level, so that houses can stand on a slope.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake import ROOT, Look, bake, lin, save_kit, show
from shape import B
import houses as H, surf as S

DEEP = 7.0                                                             # depth of the houses
BASE = -4.0


def body(b, w, h, k, holes, z0=BASE, side_holes=(), wall=None, deep=DEEP):
    """Front and both side walls. The camera sees left side walls far more often than right ones: windows and details go there
    (side_holes in the axes of `left()`: x from the back of the house, 0, to the street, `deep`)."""
    m = wall or k.wall; b.wall(0, w, z0, h, 0, holes, m, 0.18, k.trim)
    with b.at(x=w, rot=90): b.wall(0, deep, z0, h, 0, [], k.plain, 0.16, k.trim)
    with left(b, deep): b.wall(0, deep, z0, h, 0, list(side_holes), k.plain, 0.16, k.trim)


def left(b, deep=DEEP): return b.at(y=deep, rot=-90)


def house_a(lit=0.0):
    """Three storeys, two-storey bay in the middle, arched door on the right."""
    b = B('house_a', 11); k = H.Kit(11, '#f3eee4', '#fbf8f1', 0.42, '#6d3b2a', lit=lit); w = 5.6; g = 3.35; f = 2.95; h = g + 2 * f; holes = []
    holes.append(H.door(b, 3.95, 0.18, 1.12, 2.65, 0, k, arch=0.42)); holes.append(H.sash_window(b, 0.55, 0.95, 0.92, 1.65, 0, k, arch=0.16, hood='none', grille=True, flowers=False)); holes.append(H.sash_window(b, 2.05, 0.95, 0.92, 1.65, 0, k, arch=0.16, hood='none', grille=True))
    for i in range(2): z = g + i * f + 0.78; holes.append(H.sash_window(b, 4.62 - 0.02, z, 0.66, 1.62, 0, k, frame=0.09, hood='cornice', flowers=i == 0))
    H.cumba(b, 0.55, 3.95, g + 0.05, h - 0.12, k, 0.75, 2, 3, flowers=True)
    b.box(-0.02, w + 0.02, -0.05, 0, BASE, 0.62, k.stone, 'b'); b.cornice(0, w, 0, 0.62, [(0.05, 0), (0.07, 0.02), (0.07, 0.05), (0, 0.09)], k.trim); b.cornice(0, w, 0, g - 0.18, [(0, 0), (0.05, 0.03), (0.06, 0.10), (0.10, 0.14), (0.10, 0.18), (0, 0.22)], k.trim)
    with left(b): sh = [H.sash_window(b, 4.8, g + 0.8, 0.8, 1.5, 0, k, hood='none', frame=0.08), H.sash_window(b, 2.4, g + f + 0.8, 0.8, 1.5, 0, k, hood='none', frame=0.08), H.sash_window(b, 5.3, g + f + 0.8, 0.8, 1.5, 0, k, hood='none', frame=0.08)]; H.ac_unit(b, 3.7, 0, g + f + 0.6, k)
    body(b, w, h, k, holes, side_holes=sh); H.gable_roof(b, 0, w, 0, DEEP, h + 0.10, k, chimney=(1.2, 1.0)); H.gutter(b, -0.15, w + 0.15, -0.43, h + 0.04, k, down=5.42); H.cables(b, 0, w, 0, g + 0.12, k, 3, 1); H.dish(b, 4.9, 1.0, h + 0.55, k)
    return b


def house_b(lit=0.0):
    """Narrow four-storey house, timber boards, open balcony, green grocer below."""
    b = B('house_b', 12); k = H.Kit(12, '#f0ece2', '#fffaf0', 0.5, '#2f5d50', boards=0.17, lit=lit); w = 4.7; g = 3.4; f = 2.85; h = g + 3 * f; holes = []; stripes = S.cloth('aw_green', '#2f7d55', '#f6f1e4', 'stripe', 9)
    holes.append(H.shop(b, 0.35, 4.35, 0.12, 3.0, 0, k, awning=stripes))
    for x in (0.75, 3.05): holes.append(H.sash_window(b, x, g + 0.55, 0.95, 1.85, 0, k, hood='pediment', shutters=k.door))
    H.cumba(b, 0.75, 3.95, g + f, g + 2 * f + 0.05, k, 0.62, 1, 3, flowers=False); holes.append((0.9, 1.8, g + 2 * f + 0.38, g + 2 * f + 2.45, 0)); H.pane(b, 0.9, 1.8, g + 2 * f + 0.38, g + 2 * f + 2.45, 0.1, k, rows=2, cols=2); holes.append((2.9, 3.8, g + 2 * f + 0.38, g + 2 * f + 2.45, 0)); H.pane(b, 2.9, 3.8, g + 2 * f + 0.38, g + 2 * f + 2.45, 0.1, k, rows=2, cols=2); H.balcony(b, 0.72, 3.98, g + 2 * f + 0.46, -0.02, k, 0.62)
    b.box(-0.02, w + 0.02, -0.05, 0, BASE, 0.12, k.stone, 'b'); b.cornice(0, w, 0, g - 0.1, [(0, 0), (0.05, 0.03), (0.06, 0.10), (0.12, 0.14), (0.12, 0.18), (0, 0.22)], k.trim)
    for x in (0.0, w - 0.16): b.box(x, x + 0.16, -0.03, 0, g + 0.12, h, k.trim, 'b')
    with left(b): sh = [H.sash_window(b, 4.4, g + f + 0.7, 0.8, 1.5, 0, k, hood='none', frame=0.08)]
    body(b, w, h, k, holes, side_holes=sh); H.hip_roof(b, 0, w, 0, DEEP, h + 0.08, k, chimney=(3.4, 0.5)); H.gutter(b, -0.35, w + 0.35, -0.47, h + 0.02, k, down=0.15); H.cables(b, 0, w, 0, g + 0.16, k, 2, 2)
    return b


PROPS = {'house_a': house_a, 'house_b': house_b}


def main(props, look, out):
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='*'); a.add_argument('--size', type=int, default=1024); a.add_argument('--draft', action='store_true'); a.add_argument('--sheet'); a.add_argument('--tint', default='#ffffff'); a.add_argument('--out', default=os.path.join(ROOT, out)); q = a.parse_args(); look = Look(look); done = []
    for n in q.names or props:
        t = time.time(); m = props[n]().mesh(); print(n, 'modelled', len(m.tri), 'tris', round(time.time() - t, 1), 's', flush=True); done.append(bake(m, look, 512 if q.draft else q.size, n_sun=6 if q.draft else 10, n_sky=8 if q.draft else 20))
        if q.sheet: show([done[-1]], os.path.join(q.sheet, n + '.png'), places=[(0, 0, 0, 0, False, lin(q.tint) ** (1 / 2.2))])
    if done: save_kit(q.out, done)


if __name__ == '__main__': main(PROPS, 'balat', 'assets/models/kit_balat.glb')
