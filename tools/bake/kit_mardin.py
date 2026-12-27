"""Mardin: the honey-coloured limestone town on the slope above the plain. Baked with the light of the level 'mardin' (golden evening).

    python tools/bake/kit_mardin.py [names …] [--draft] [--sheet folder] [--cache folder] [--pack] [--out file.glb]
Names: see MODELS at the end. Small things share a picture (SETS): naming one member bakes its whole set. With --cache every finished
bake is kept as a file, so that the kit can be baked bit by bit; --pack writes the GLB from all cached models.
"""
import argparse, math, os, pickle, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake as BK  # noqa: E402
import kit_mardin_props as G  # noqa: E402
from atlas import visibility  # noqa: E402
import kit_side_roofs as SR  # noqa: E402
import backs as BB  # noqa: E402
from bake import ROOT, bake, bake_many, save_kit, show  # noqa: E402
import kit_mardin_left as W  # noqa: E402
import kit_mardin_green as GR  # noqa: E402
import kit_mardin_low as LOW  # noqa: E402
from kit_mardin_parts import *  # noqa: E402,F401,F403
import kit_mardin_parts as KP  # noqa: E402
from kit_mardin_need import EXTRA, eyes_of, need  # noqa: E402
import kit_mardin_slim as SL  # noqa: E402
from kit_mardin_parts import BASE, BL, BOUG, BMASS, C, H, K, LOOK, MB, OLD, S, arch_pts, lin, nseg, pointed_arch, rand  # noqa: E402


# ==================================================================================================== houses
def left(b, x, y1): return b.at(x=x, y=y1, rot=-90)


def left_windows(b, x, y1, y0, holes, k, y=0, ring=True):
    """Windows of the left wall. holes as in block(): x from the street corner to the back, arch function in place 5."""
    D = y1 - y0
    with left(b, x, y1):
        for q in holes:
            a, c = D - q[1], D - q[0]; rise = q[4] if len(q) > 4 else 0; fn = q[5] if len(q) > 5 else arch_pts; lights(b, a, c, q[2], q[3] - rise, 0.20, k, rise, fn)
            if rise and ring: b.vouss(fn(a, c, q[3] - rise, rise), 0.20, 0, 0.02, k.trim, n=5)
            b.slab(a - 0.08, c + 0.08, -0.07, 0.02, q[2] - 0.08, q[2], k.trim, 0.015)


def left_twin(b, D, g, h, zt, k):
    with W.side(b, 0, D):
        L = [twin(b, 3.35, 4.72, 1.95, 2.10, 0, k, frame='rope', fw=0.13), arched(b, 5.05, 1.35, 0.80, 1.40, 0, k), stacked_wood(b, 2.65, 0.05, 1.75, 2.75, k, pointed_arch)]
        string(b, 0, D, 0, g - 0.22, k, None, right=False); W.edge(b, D, zt, k); wall_parapet(b, 0.1, D - 0.35, 0.02, h - 0.01, k, 0.50); W.chimney(b, 0.95, 1.15, 4.55, h, k); W.spout(b, 2.75, h - 0.42, k)
        caper(b, 2.55, 6.35, 0.9, 31); jar(b, 4.85, -0.30, 0, k, 0.9); clay_pot(b, 5.55, -0.20, 1.35, k, 0.8, 0); W.meter(b, 6.02, 1.55, k, g - 0.25); W.wash_line(b, 3.05, 5.75, 4.55, k, 21)
    return W.turn(L, D)


def house_twin(lit=0.25):
    """Two storeys: carved portal and barred windows below, two twin windows on slender columns above, palmette frieze, stone lace on the roof."""
    b = MB('house_twin', 21); k = K(21, 'honey', '#2f6d8a', lit=lit); w, g, h = 6.6, 4.0, 8.35; D = 6.5; hs = []
    hs.append(portal(b, 4.15, 0.32, 1.75, 3.15, 0, k, pat='vine')); hs.append(arched(b, 0.85, 1.35, 0.85, 1.45, 0, k)); hs.append(arched(b, 2.45, 1.35, 0.85, 1.45, 0, k))
    zz = string(b, 0, w, 0, g - 0.20, k, 'zig', 0.17)
    for x in (0.72, 3.88): hs.append(twin(b, x, zz + 0.52, 2.0, 2.15, 0, k))
    zt = crown(b, 0, w, 0, h - 0.72, k); lh = left_twin(b, D, g, h, zt, k)
    rf = KP.roofing('rf21', 21, 'lime', (0, w, 0, D), ((3.7, 5.7, 3.7, 5.1, 0.9), (1.0, 2.2, 0.6, 1.5, -0.8)), ((3.0, 3.3, 3.0, 0.3, 0.20), (3.6, 3.7, 6.5, 3.1, 0.20)), ((2.5, 4.7, 5.0, 1.5, 0.42),))
    rh = KP.right_wall(b, w, D, lambda: (dull(b, 1.15, 1.35, 0.80, 1.40, 0, k, 0.4), dull(b, 3.55, 1.35, 0.80, 1.40, 0, k, 0.4), twin(b, 2.75, 4.72, 1.75, 2.0, 0, k, frame='rope', fw=0.12, hooded=False), arched(b, 0.80, 4.90, 0.75, 1.55, 0, k, ring='rope', grille=False, open_shut=k.shut)), k, (g - 0.22,), (2.3, 5.35), 6.05, roof_z=h)
    block(b, 0, w, 0, D, BASE, h, k, hs, lh, right=rh, roof=rf); b.box(-0.03, w + 0.03, -0.06, 0, BASE, 0.32, k.big, 'b'); lace(b, 0, w, 0.03, zt - 0.02, k, 'clover'); KP.rim(b, w, D, h, k, 'rb', 0.30, y0=0.3, seed=21)
    KP.stairhead(b, 0.45, 2.35, 3.85, 5.95, h, 2.05, k, 'r', False, '#3f86a5', rf); KP.aerial(b, 0.85, 5.5, h + 2.15, k); KP.sheets(b, (2.85, 3.15), (6.10, 3.45), h + 1.85, k, 0); KP.drying(b, 4.95, 1.55, h, 1.65, 1.05, 'pepper', k, 8, 3); KP.drying(b, 3.05, 1.30, h, 1.10, 0.95, 'bulgur', k, -6, 4); KP.solar(b, 1.30, 1.95, h, k, 6, 1.6); tank(b, 5.4, 5.55, h, k); KP.roller(b, 3.7, 5.3, h, k, 150)
    tin_pot(b, 3.85, -0.16, 0.0, k, 0, 1.15, 0); tin_pot(b, 3.52, -0.18, 0.0, k, 2, 0.9, 1); b.extras = dict(kind='house', door=5.0, floors=2, wall=w); return b


def left_stair(b, D, h, zt, k):
    with W.side(b, 0, D):
        L = [arched(b, 1.35, 4.45, 0.95, 1.75, 0, k, arch_pts, grille=False, open_shut=k.shut), arched(b, 4.25, 4.45, 0.95, 1.75, 0, k, arch_pts, grille=False, open_shut=k.shut), arched(b, 1.55, 1.30, 0.80, 1.35, 0, k, arch_pts), W.niche(b, 3.55, 0.05, 1.45, 2.45, k, arch_pts)]
        W.edge(b, D, zt, k, 0.22); wall_parapet(b, 0.1, D - 0.35, 0.02, h - 0.01, k, 0.40); string(b, 0, D, 0, 3.55, k, None, right=False); W.wash_line(b, 0.95, 5.55, 3.95, k, 13); tin_pot(b, 4.55, -0.05, 4.45, k, 0, 0.8, 1); tin_pot(b, 4.95, -0.05, 4.45, k, 2, 0.75, 0); W.downpipe(b, 6.12, 0.0, h - 0.45, k); H.ac_unit(b, 2.86, 0.0, 5.75, k)
        vine(b, [(0.42, -0.08, 0), (0.50, -0.08, 2.2), (0.75, -0.08, 4.0), (0.55, -0.08, 6.0), (1.5, -0.08, 7.0), (2.9, -0.08, 7.15)], k, 150, 0.24, 0.15, 0, 0.045, 32, start=0.10, rib=0.34); W.spout(b, 3.35, h - 0.40, k); clay_pot(b, 3.95, -0.22, 0, k, 1.2, 1); clay_pot(b, 4.40, -0.24, 0, k, 0.95, 0)
    return W.turn(L, D)


def house_stair(lit=0.3):
    """An outside stair climbs along the front to the carved door of the upper floor; a dark arched store below the landing, flower tins on the steps."""
    b = MB('house_stair', 22); k = K(22, 'honey', '#3f7a5a', lit=lit); w, h, D = 7.8, 8.0, 6.5; hs = []; ys = -1.25; zl = 3.36; x0, x1, x2 = 0.25, 4.45, 6.55; n = 18
    stairs(b, x0, x1, ys, 0.02, 0, zl, n, k, 'right', ground=BASE)
    hole = (x1 + 0.38, x2 - 0.38, 0.06, 2.55, 0.55, pointed_arch, 1.1); b.awall(x1, x2, BASE, zl - 0.14, ys, [hole], k.wall, 1.1, k.smooth); b.vouss(pointed_arch(hole[0], hole[1], 2.0, 0.55), 0.24, ys, 0.02, k.trim, key=0.03); b.slab(x1 - 0.06, x2 + 0.08, ys - 0.08, 0.02, zl - 0.15, zl, k.step, 0.02)
    with b.at(x=x2, y=ys, rot=90): b.awall(0, -ys, BASE, zl - 0.14, 0, [], k.side)
    with b.at(y=-0.14): shutter_leaf(b, hole[0], hole[1], 0.06, 2.0, 0, k.shut, pointed_arch(hole[0], hole[1], 2.0, 0.55))
    rail_iron(b, [(x0 + 0.12, ys + 0.07, 0.19), (x1, ys + 0.07, zl), (x2 - 0.03, ys + 0.07, zl)], k); rail_iron(b, [(x2 - 0.03, ys + 0.07, zl), (x2 - 0.03, -0.05, zl)], k, knob=False)
    hs.append(portal(b, 4.75, zl + 0.02, 1.45, 2.95, 0, k, fn=arch_pts, dw=1.0, dh=1.95, pat='rope', steps=0, deep=0.30, lamp=False, fw=0.12, fan='rosette')); lantern(b, 6.62, 0, zl + 2.3, k)
    hs.append(twin(b, 1.05, 4.42, 1.85, 2.0, 0, k, fn=arch_pts, frame='palm', fw=0.22)); hs.append(arched(b, 6.85, 1.25, 0.62, 1.15, 0, k, arch_pts))
    string(b, 0, w, 0, 7.02, k, 'braid', 0.20); zt = crown(b, 0, w, 0, h - 0.40, k, None, 0, 0.22)
    lh = left_stair(b, D, h, zt, k); k.side = W.limewash(k.side, 'm22_wash', 2.05, '#b4bfb6', 0.66, 22); block(b, 0, w, 0, D, BASE, h, k, hs, lh); wall_parapet(b, 0, w, 0.02, zt - 0.01, k, 0.42)
    for i, (t, c, f) in enumerate(((2, 0, 0), (5, 1, 1), (8, 3, 0), (11, 2, 3), (14, 4, 0))): tin_pot(b, x0 + (x1 - x0) * (t + .5) / n, -0.16, zl * (t + 1) / n, k, c, 1.0, f)
    clay_pot(b, 6.25, -0.22, zl, k, 1.15, 1); clay_pot(b, 4.68, -0.20, zl, k, 0.9, 0); jar(b, 7.25, -0.42, 0, k, 1.0)
    vine(b, [(7.62, -0.10, 0), (7.60, -0.08, 2.0), (7.45, -0.10, 3.7), (7.3, -0.12, 5.3), (6.6, -0.12, 6.45), (5.2, -0.12, 6.75), (3.9, -0.12, 6.75)], k, 200, 0.24, 0.135, 7, 0.045, 5, start=0.2, rib=0.27)
    laundry(b, (1.2, 2.6, h + 2.2), (5.6, 2.8, h + 2.2), k, 8); [b.tube([(x, 2.7, h), (x, 2.7, h + 2.25)], 0.025, k.pole, 5) for x in (1.2, 5.6)]; dish_tv(b, 6.9, 1.6, h, k); b.extras = dict(kind='house', door=5.5, floors=2, wall=w); return b


def left_terrace(b, D, h1, k):
    with W.side(b, 0, D):
        L = [arched(b, 6.75, 1.40, 0.80, 1.35, 0, k, arch_pts), W.niche(b, 1.55, 0.05, 1.95, 2.75, k)]; string(b, 0, D, 0, h1 - 0.30, k, None, right=False); W.beams(b, 0.5, D - 0.5, h1 - 0.62, k, 8); W.meter(b, 0.55, 1.3, k, h1 - 0.7); jar(b, 3.78, -0.36, 0, k, 0.95); jar(b, 1.10, -0.28, 0, k, 0.66); caper(b, 3.9, 2.95, 1.0, 33); W.spout(b, 4.15, h1 - 0.05, k)
        clay_pot(b, 7.15, -0.18, 1.40, k, 0.85, 1)
    return W.turn(L, D)


def left_terrace2(b, X, D, s1, h1, h2, zc, k):
    d = D - s1
    with W.side(b, X, D):
        L = [arched(b, 3.75, h1 + 0.95, 0.90, 1.70, 0, k, open_shut=k.shut, grille=False)]; W.edge(b, d, zc, k, 0.20); wall_parapet(b, 0.1, d - 0.3, 0.02, h2 - 0.01, k, 0.40); W.chimney(b, 1.35, 1.10, h1 + 0.95, h2, k, 0.34, 1.35); clay_pot(b, 3.25, -0.25, h1, k, 1.1, 1); cushion(b, 4.4, -0.28, h1 + 0.40, 0.9, 0.42, 0.10, fabric(2), n=3); b.slab(3.85, 4.95, -0.52, 0, h1, h1 + 0.40, k.step, 0.02, 'b')
    return W.turn(L, d)


def house_terrace(lit=0.35):
    """The Mardin house: every storey steps back and leaves a terrace. Store with a round arch below, triple window and vine pergola above it,
    a small summer room on top; bed, rugs, jars and flowers on the terraces."""
    b = MB('house_terrace', 23); k = K(23, 'honey', '#80492c', shut='#4d7f94', lit=lit); w, D = 8.8, 8.2; h1, s1, h2, s2, h3 = 4.2, 2.9, 7.9, 5.4, 10.7; hs = []
    # street front
    p = arch_pts(0.75, 3.05, 1.95, 1.05, 12); hs.append((0.75, 3.05, 0.0, 3.0, 1.05, arch_pts, 0.5)); b.vouss(p, 0.30, 0, 0.03, k.trim, 11, 0.03); b.face([(0.75, 0.5, 0), (3.05, 0.5, 0)] + [(q[0], 0.5, q[1]) for q in p[::-1]], k.shut)
    for a, e in ((0.80, 1.88), (1.92, 3.00)):
        for t0, t1 in ((0.08, 0.80), (0.92, 1.85)): H.panel(b, a + 0.07, e - 0.07, t0, t1, 0.5, k.shut, 0.05, 0.02)
    b.box(1.86, 1.94, 0.46, 0.5, 0, 2.95, k.shut, 'bu'); b.slab(0.55, 3.25, -0.22, 0.5, -0.14, 0.0, k.step, 0.02)
    hs.append(portal(b, 6.05, 0.16, 1.6, 2.85, 0, k, pat='braid', dw=1.05, dh=1.9, steps=1, fw=0.15)); hs.append(arched(b, 4.0, 1.25, 0.95, 1.55, 0, k, ring='rope'))
    zt = crown(b, 0, w, 0, h1 - 0.44, k, None, 0, 0.20); lh = left_terrace(b, D, h1, k); base = k.side; k.side = W.painted(base, 'm23_ad', 3.85, 1.95, 0.55, 3.10, W.wool_ad(), 0.42, 5); rh = KP.right_wall(b, w, D, lambda: (dull(b, 1.05, 1.30, 0.80, 1.40, 0, k, 0.4), dull(b, 3.25, 1.30, 0.80, 1.40, 0, k, 0.4), dull(b, 5.65, 1.30, 0.80, 1.40, 0, k, 0.4)), k, (), (1.9,), None, True, h1); block(b, 0, w, 0, D, BASE, h1, k, hs, lh, right=rh, roof=False); k.side = base; b.quad((0, 0, h1), (w, 0, h1), (w, D, h1), (0, D, h1), k.flag)
    lace(b, 0, w, 0.03, h1, k, 'star', 0.80, posts=2.2)
    with left(b, 0.02, s1): lace(b, 0, s1 - 0.12, 0.0, h1, k, 'star', 0.80, posts=2.2, back=True, finial=False)
    # second storey
    X = 1.5; hs = [twin(b, 2.15, h1 + 0.72, 2.75, 2.05, s1, k, frame='star', n=3, fw=0.22, hooded=True), arched(b, 7.55, h1 + 0.85, 0.75, 1.75, s1, k, grille=False, open_shut=k.shut)]; hs.append(portal(b, 5.75, h1 + 0.02, 1.25, 2.6, s1, k, arch_pts, dw=0.92, dh=1.85, pat='zig', steps=0, deep=0.28, lamp=False, fw=0.10, fan='rosette')); zc = crown(b, X, w, s1, h2 - 0.62, k, 'palm', 0.22, 0.20)
    lh = left_terrace2(b, X, D, s1, h1, h2, zc, k); 
    rf = KP.roofing('rf23', 23, 'red', (X, w, s1, D), ((2.0, 3.6, 5.6, 7.4, 0.8), (6.2, 7.6, 3.3, 4.3, -0.6)), ((3.8, 4.6, 8.7, 4.2, 0.22),), ((6.2, 5.2, 3.0, 4.6, 0.40),))
    with b.at(y=s1, z=h1): rh = [(q[0], q[1], q[2] + h1, q[3] + h1, *q[4:]) for q in KP.right_wall(b, w, D - s1, lambda: (arched(b, 0.75, 0.95, 0.80, 1.60, 0, k, ring='rope', grille=False, open_shut=k.shut), arched(b, 3.05, 0.95, 0.80, 1.60, 0, k, ring='rope', grille=False)), k, (), (2.1,), None, True, h2 - h1)]
    block(b, X, w, s1, D, h1, h2, k, hs, lh, right=rh, roof=rf); wall_parapet(b, X, w, s1 + 0.02, zc - 0.01, k, 0.40); KP.rim(b, w, D, h2, k, 'r', 0.28, y0=s1 + 0.3, seed=23)
    # summer room
    X3 = 4.9; hs = [twin(b, 5.6, h2 + 0.75, 1.7, 1.55, s2, k, arch_pts, frame='net', fw=0.13, hooded=False)]; zc = crown(b, X3, w, s2, h3 - 0.36, k, None, 0, 0.18); rf3 = KP.roofing('rf23b', 24, 'lime', (X3, w, s2, D), ((5.6, 6.6, 6.0, 7.0, -0.7),), ((7.0, 6.8, 8.7, 6.4, 0.2),)); block(b, X3, w, s2, D, h2, h3, k, hs, roof=rf3); wall_parapet(b, X3, w, s2 + 0.02, zc - 0.01, k, 0.30); KP.rim(b, w, D, h3, k, 'rb', 0.24, x0=X3, y0=s2 + 0.3, seed=24); KP.solar(b, 6.0, 6.9, h3, k, -5, 1.6); KP.aerial(b, 7.7, 7.6, h3, k, 1.9, 60)
    # life on the terraces
    with b.at(z=h1): pergola(b, 4.95, 8.55, 0.50, 2.25, 2.50, k, 6, (8.39, 0.38))
    b.vine = None; b.vine_as = (4.641, -1.272, h1 + 0.27, 0.909, vine_of(*ARBOUR))                # its leaves are those of terrace_8, a little smaller: x, y, z, size (VINES in src/render/biomes/mardin.js)
    roof_bed(b, 0.95, 5.6, h1, k, 1, 1.0, 1.9); hang_rug(b, 1.15, 2.05, 0.095, h1 + 0.80, k, 2, 1.15, sway=0.12); hang_rug(b, 3.3, 4.1, 0.095, h1 + 0.80, k, 0, 1.0, sway=0.12); jar(b, 5.3, s1 - 0.40, h1, k, 0.95); clay_pot(b, 7.2, s1 - 0.28, h1, k, 1.0, 1)
    for i, x in enumerate((0.35, 2.75, 4.75, 6.6, 8.2)): tin_pot(b, x, 0.12, h1 + 0.80, k, i + 1, 0.72, (0, 2, 1, 0, 3)[i], n=14)
    tank(b, 2.3, 7.5, h2, k, True); KP.sheets(b, (1.95, 5.3), (4.65, 5.5), h2 + 1.8, k, 2); KP.strings(b, (5.3, 5.05), (8.3, 5.05), h2 + 1.95, k, 'eggplant', 8, 0.8); KP.drying(b, 6.75, 4.05, h2, 1.7, 1.05, 'apricot', k, 5, 6); KP.drying(b, 3.3, 4.15, h2, 1.4, 1.0, 'pepper', k, -7, 7); roof_bed(b, 3.75, 7.2, h2, k, 3, 1.75, 1.25); dish_tv(b, 8.2, 6.4, h3, k, 0.36); cat(b, 6.1, 0.10, zt - 0.02 + 0.80, -100); b.extras = dict(kind='house', door=6.85, floors=3, wall=w); return b


def left_iwan(b, D, h, zc, k):
    with W.side(b, 0, D):
        L = [wall_fountain(b, 2.35, 0.05, 1.95, 3.05, 0, k), arched(b, 5.45, 1.35, 0.72, 1.45, 0, k), arched(b, 0.70, 1.55, 0.72, 1.45, 0, k), arched(b, 0.85, 5.00, 0.85, 1.85, 0, k, ring='zig', grille=False)]; W.oriel(b, 2.45, 2.55, 4.75, 2.85, k); W.edge(b, D, zc, k); wall_parapet(b, 0.1, D - 0.35, 0.02, h - 0.01, k, 0.45)
        string(b, 0, 2.30, 0, 4.15, k, 'rope', 0.13, right=False); string(b, 5.15, D, 0, 4.15, k, 'rope', 0.13, left=False, right=False); W.spout(b, 1.95, h - 0.62, k); W.spout(b, 5.85, h - 0.62, k); lantern(b, 5.05, 0, 3.05, k); jar(b, 4.85, -0.34, 0, k, 1.05); jar(b, 4.42, -0.26, 0, k, 0.7); vine(b, [(6.55, -0.10, 0), (6.50, -0.10, 2.2), (6.35, -0.10, 4.4), (6.55, -0.10, 6.2)], k, 120, 0.2, 0.13, 0, 0.04, 34, start=0.12, rib=0.26)
    return W.turn(L, D)


def house_iwan(lit=0.3):
    """House with an iwan: a deep pointed vault open to the street, divans and rugs inside, brass lamps burning, stairs up to it."""
    b = MB('house_iwan', 24); k = K(24, 'honey', '#6b3d28', lit=lit); w, h, D = 9.0, 9.2, 7.0; x0, x1, z0, zt = 2.7, 6.3, 1.12, 7.0; rise = 2.15; dp = 2.7; hs = [(x0, x1, z0, zt, rise, pointed_arch, dp)]; p = pointed_arch(x0, x1, zt - rise, rise, 14)
    frame_arch(b, p, z0, 0, k, 'star', 0.34, 0.06); xc = (x0 + x1) / 2
    b.sweep([(x0 - 0.75, 0.30), (x0 - 0.75, zt + 0.78), (x1 + 0.75, zt + 0.78), (x1 + 0.75, 0.30)], [(0, 0), (0, 0.05), (0.05, 0.05), (0.05, 0.02), (0.17, 0.02), (0.17, 0.07), (0.24, 0.07), (0.27, 0)], 0, k.trim, mats=[None, None, None, k.carve('rope', 0.12), None, None, None])
    for x in (x0 - 0.02, x1 + 0.02): round_win(b, x, zt - 0.05, 0.36, 0, k, 'rosette')
    # inside of the vault
    d0 = xc - 0.55; ih = [(d0, d0 + 1.1, z0, z0 + 2.15, 0, None, 0.2), (x0 + 0.28, x0 + 0.98, z0 + 0.95, z0 + 2.35, 0.35, arch_pts, 0.2), (x1 - 0.98, x1 - 0.28, z0 + 0.95, z0 + 2.35, 0.35, arch_pts, 0.2)]; b.awall(x0, x1, z0, zt, dp, ih, k.wall, 0.2, k.smooth); leaves(b, d0, d0 + 1.1, z0, z0 + 2.15, dp + 0.14, k); frame_rect(b, d0, d0 + 1.1, z0, z0 + 2.15, dp, k, 'vine', 0.17, 0.03, 0.03); lights(b, x0 + 0.28, x0 + 0.98, z0 + 0.95, z0 + 2.0, dp + 0.15, k, 0.35, arch_pts, rnd=0.31); lights(b, x1 - 0.98, x1 - 0.28, z0 + 0.95, z0 + 2.0, dp + 0.15, k, 0.35, arch_pts, rnd=0.62); round_win(b, xc, z0 + 3.35, 0.42, dp, k, 'star'); b.quad((x0, 0, z0), (x1, 0, z0), (x1, dp, z0), (x0, dp, z0), k.flag)
    red = BL.setdefault('divan', S.cloth('divan', '#9c2f2a', '#e8c98a', 'band')); blu = BL.setdefault('cushb', S.cloth('cushb', '#27506b', '#e9d7a8', 'floral', 5)); yel = BL.setdefault('cushy', S.cloth('cushy', '#d9a53c', '#8c2f26', 'check', 6))
    for a, sd in ((x0, 1), (x1, -1)):
        lo, hi = (a, a + 0.72) if sd > 0 else (a - 0.72, a); b.box(lo, hi, 0.55, dp, z0, z0 + 0.36, k.smooth, 'bu'); cushion(b, (lo + hi) / 2, (0.55 + dp) / 2, z0 + 0.36, 0.72, dp - 0.60, 0.15, red, n=3)
        for i, y in enumerate((0.95, 1.65, 2.3)):
            with b.at(x=a + sd * 0.12, y=y, z=z0 + 0.50, ry=sd * 72): cushion(b, 0, 0, -0.03, 0.40, 0.52, 0.13, (blu, yel, blu)[i], n=3)
    b.quad((xc - 0.62, 0.25, z0 + 0.012), (xc + 0.62, 0.25, z0 + 0.012), (xc + 0.62, 2.35, z0 + 0.012), (xc - 0.62, 2.35, z0 + 0.012), kilim(3)); b.lathe([(0.10, 0), (0.05, 0.05), (0.05, 0.26), (0.10, 0.31)], k.brass, 8, xc, 1.15, z0); tray(b, xc, 1.15, z0 + 0.31, 0.36, k, k.brass, tilt=0); ewer(b, xc + 0.05, 1.2, z0 + 0.33, k, 0.75, rot=200)
    for x, y, dr, c in ((xc, 1.0, 1.55, '#ffb347'), (xc - 0.95, 1.5, 1.35, '#ff8f4a'), (xc + 0.95, 1.5, 1.45, '#ffc062')): hang_lamp(b, x, y, zt - 0.25 - abs(x - xc) * 1.25, k, c, 1.25, dr - abs(x - xc) * 0.75, 2.6)
    # stairs and low balustrades in front: they end 0.1 m before the kerb, which lies 1.38 m before the wall
    n = 6; TREAD = 0.21
    for i in range(n): b.slab(xc - 1.15, xc + 1.15, -TREAD * (n - i), 0.02, z0 * (i + 1) / n - 0.19, z0 * (i + 1) / n, k.step, 0.018)
    b.box(xc - 1.15, xc + 1.15, -TREAD * n, 0, BASE, 0.0, k.big, 'bt')
    for a, e in ((x0 + 0.02, xc - 1.18), (xc + 1.18, x1 - 0.02)): lace(b, a, e, 0.04, z0, k, 'arch', 0.72, 0.11, posts=9, finial=False)
    for sd in (-1, 1): b.slab(xc + sd * 1.32 - 0.17, xc + sd * 1.32 + 0.17, -0.55, 0.02, BASE, 0.75, k.trim, 0.02); clay_pot(b, xc + sd * 1.32, -0.30, 0.75, k, 1.1, 0 if sd < 0 else 1)
    # piers left and right, upper windows, roof
    hs += [arched(b, 0.50, 1.35, 0.72, 1.45, 0, k, grille=True), arched(b, 7.78, 1.35, 0.72, 1.45, 0, k, grille=True), arched(b, 0.50, 4.65, 0.72, 1.95, 0, k, ring='zig', grille=False), arched(b, 7.78, 4.65, 0.72, 1.95, 0, k, ring='zig', grille=False, closed=True)]
    zc = crown(b, 0, w, 0, h - 0.76, k, 'niche', 0.30, 0.24); lh = left_iwan(b, D, h, zc, k); 
    rf = KP.roofing('rf24', 25, 'slabs', (0, w, 0, D), ((6.0, 7.6, 1.0, 2.2, 0.7),), ((5.0, 2.0, 8.9, 1.9, 0.22), (4.9, 5.6, 8.9, 5.4, 0.2)), (), 0.72)
    rh = KP.right_wall(b, w, D, lambda: (dull(b, 1.10, 1.35, 0.80, 1.45, 0, k, 0.4), dull(b, 4.70, 1.35, 0.80, 1.45, 0, k, 0.4), arched(b, 1.05, 4.85, 0.85, 1.90, 0, k, ring='zig', grille=False), arched(b, 3.10, 4.85, 0.85, 1.90, 0, k, ring='zig', grille=False, open_shut=k.shut), arched(b, 5.15, 4.85, 0.85, 1.90, 0, k, ring='zig', grille=False)), k, (4.05,), (2.4, 5.0), 6.6, roof_z=h)
    block(b, 0, w, 0, D, BASE, h, k, hs, lh, right=rh, roof=rf); KP.rim(b, w, D, h, k, 'rb', 0.32, y0=0.3, seed=25); b.box(-0.03, xc - 1.15, -0.06, 0, BASE, 0.40, k.big, 'b'); b.box(xc + 1.15, w + 0.03, -0.06, 0, BASE, 0.40, k.big, 'b'); lace(b, 0, w, 0.03, zc - 0.02, k, 'cross', 0.72)
    dome(b, 2.75, 3.7, h, 1.75, k, 1.45, 24, drum=0.70, slices=16, lights_=8); dome(b, 6.75, 4.55, h, 1.15, k, 0.85, 20, drum=0.40); KP.drying(b, 7.3, 1.65, h, 1.5, 1.0, 'grape', k, 6, 8); roof_bed(b, 5.0, 1.75, h, k, 2, 1.8, 1.25); KP.roller(b, 4.7, 5.9, h, k, 20); jar(b, 8.35, 6.35, h, k, 0.8); [pigeon(b, w - 0.12, y, h + 0.34, a, 1.1, c) for y, a, c in ((2.6, -60, True), (2.95, 80, True), (4.7, -20, False))]; jar(b, 8.4, -0.38, 0, k, 0.85); b.extras = dict(kind='house', door=round(xc, 2), floors=2, wall=w); return b


def left_school(b, D, h, z0, zc, k):
    with W.side(b, 0, D):
        zz = string(b, 0, D, 0, 5.02, k, 'star', 0.30, 0.07, right=False); L = [twin(b, x, zz + 0.62, 2.15, 2.55, 0, k, frame=None, sillout=0.13, top='rosette', closed=(0,) if x < 2 else False) for x in (1.05, 4.75)]; L += [arched(b, 1.05, z0 + 0.85, 0.95, 2.05, 0, k, cols=2), arched(b, 3.00, z0 + 0.85, 0.95, 2.05, 0, k, cols=2), arched(b, 6.25, z0 + 0.85, 0.95, 2.05, 0, k, cols=2)]
        W.edge(b, D, zc, k, 0.26); wall_parapet(b, 0.1, D - 0.3, 0.02, h - 0.01, k, 0.60)
        for a in (0.12, 3.72, D - 0.50): b.box(a, a + 0.38, -0.045, 0, zz, h - 0.60, k.smooth, 'btu'); b.slab(a - 0.05, a + 0.43, -0.08, 0.01, h - 0.80, h - 0.60, k.trim); b.slab(a - 0.05, a + 0.43, -0.08, 0.01, zz, zz + 0.22, k.trim)
        W.downpipe(b, 4.42, z0, 4.95, k); sundial(b, 5.18, 3.65, 0.52, k); b.box(-0.0, D, -0.06, 0, BASE, z0 - 0.02, k.big, 'b'); b.slab(4.75, 5.85, -0.62, -0.10, 0, 0.42, k.trim, 0.03); H.foliage(b, 5.1, -0.36, 0.72, 0.34, k, 34, 1); H.foliage(b, 5.52, -0.36, 0.66, 0.30, k, 30, 1)
    return W.turn(L, D)


def sundial(b, x, z, r, k):
    """Carved sundial with a bronze pointer."""
    b.disc(x, z, r, 0, k.carve('rosette', r * 2, 0.03, 2.2), 18, 0.05); b.sweep([(x + r * math.cos(t), z + r * math.sin(t)) for t in -np.arange(18) * math.pi / 9], [(-0.02, 0.05), (0.0, 0.085), (0.05, 0.085), (0.08, 0.0)], 0, k.trim, closed=True); b.tube([(x, 0, z + 0.05), (x + 0.02, -0.34, z - 0.12)], [0.016, 0.008], k.brass, 5)


def school(lit=0.18):
    """Old stone school: five pointed arches along the ground floor with a cool gallery behind, tall twin windows, a crest with the name."""
    b = MB('school', 25); k = K(25, 'pale', '#4a6a58', lit=lit, sash='#6d5a48'); w, h, D = 14.6, 10.0, 8.0; z0 = 0.78; pier = 0.62; aw = (w - 6 * pier) / 5; zs, zt = 3.15, 4.55; dp = 0.55; hs = []; yb = 2.7
    X = [pier + i * (aw + pier) for i in range(5)]
    for i, x in enumerate(X):
        p = pointed_arch(x, x + aw, zs, zt - zs, 12); hs.append((x, x + aw, z0, zt, zt - zs, pointed_arch, dp)); b.vouss(p, 0.30, 0, 0.028, k.trim, 13, 0.03)
    for i in range(6):                                                        # capitals and feet of the piers
        a = i * (aw + pier); lo, hi = (a - 0.0, a + pier); b.slab(lo - 0.05, hi + 0.05, -0.07, dp + 0.03, zs - 0.20, zs, k.trim, 0.025, 'b'); b.slab(lo - 0.05, hi + 0.05, -0.07, dp + 0.03, z0, z0 + 0.24, k.trim, 0.025, 'b')
    ih = []; ds = (1, 3)
    for i in range(5):
        c = X[i] + aw / 2
        if i in ds: ih.append((c - 0.62, c + 0.62, z0, z0 + 2.45, 0, None, 0.22)); leaves(b, c - 0.62, c + 0.62, z0, z0 + 2.45, yb + 0.16, k); frame_rect(b, c - 0.62, c + 0.62, z0, z0 + 2.45, yb, k, 'net', 0.14, 0.03, 0.03)
        else: ih.append((c - 0.62, c + 0.62, z0 + 0.85, z0 + 2.65, 0.62, arch_pts, 0.22)); lights(b, c - 0.62, c + 0.62, z0 + 0.85, z0 + 2.03, yb + 0.18, k, 0.62, arch_pts, 3, 2); b.vouss(arch_pts(c - 0.62, c + 0.62, z0 + 2.03, 0.62), 0.22, yb, 0.02, k.trim, 9); b.slab(c - 0.75, c + 0.75, yb - 0.10, yb, z0 + 0.76, z0 + 0.85, k.trim, 0.015)
    room(b, 0.32, w - 0.32, dp, yb, z0, zt + 0.25, k, ih); b.quad((0, 0, z0), (w, 0, z0), (w, dp, z0), (0, dp, z0), k.flag)
    for i in (0, 2, 4): c = X[i] + aw / 2; hang_lamp(b, c, 1.6, zt + 0.25, k, '#ffc27a', 1.1, 0.75, 2.2, 6)
    for i in (0, 4): c = X[i] + aw / 2; b.slab(c - 0.8, c + 0.8, yb - 0.62, yb - 0.16, z0 + 0.36, z0 + 0.44, k.beam, 0.012); [b.box(c + q - 0.04, c + q + 0.04, yb - 0.58, yb - 0.20, z0, z0 + 0.36, k.beam, 'bt') for q in (-0.6, 0.6)]
    # steps along the three middle arches
    n = 4; a, e = X[1] - 0.25, X[3] + aw + 0.25
    r = np.random.default_rng(4)
    for i in range(n):                                                        # every step of single stones whose worn round nose stands three centimetres before the riser and throws a line of shadow on it
        u, v = a - 0.12 * (n - i), e + 0.12 * (n - i); m = 7 + i % 2; E = [u, *[u + (v - u) * (j + r.uniform(-0.13, 0.13)) / m for j in range(1, m)], v]; y0, t = -0.32 * (n - i), z0 * (i + 1) / n
        for j in range(m):
            q = [c for c, x in (('l', j), ('r', m - 1 - j)) if x]; b.slab(E[j] - (0 if j else 0.03), E[j + 1] + (0 if j < m - 1 else 0.03), y0 - 0.03, y0 + 0.34, t - 0.065, t, k.step if (i + j) % 4 else k.smooth, 0.019, ''.join(['b', *q])); b.box(E[j], E[j + 1], y0, y0 + 0.34, t - z0 / n - 0.005, t - 0.06, k.trim if (i * 3 + j) % 5 else k.step, ''.join(['bt', *q]))
    b.box(a - 0.5, e + 0.5, -0.32 * n + 0.01, 0, BASE, -0.15, k.wall, 'bt'); b.slab(a - 0.56, e + 0.56, -0.32 * n - 0.07, 0, -0.17, 0.0, k.trim, 0.024, 'b')      # foot of the steps: the street falls away, there its wall stands free under a course of its own
    # upper storey
    zz = string(b, 0, w, 0, 5.02, k, 'star', 0.30, 0.07)
    for i, x in enumerate(X): hs.append(twin(b, x - 0.02, zz + 0.62, aw + 0.04, 2.55, 0, k, frame=None, n=2, hooded=True, sillout=0.13, top='rosette', closed=(1,) if i == 3 else False))
    for i in range(6): a = i * (aw + pier); b.box(a + 0.16, a + pier - 0.16, -0.045, 0, zz, h - 0.80, k.smooth, 'btu'); b.slab(a + 0.10, a + pier - 0.10, -0.08, 0.01, h - 0.98, h - 0.80, k.trim, 0.02); b.slab(a + 0.10, a + pier - 0.10, -0.08, 0.01, zz, zz + 0.22, k.trim, 0.02)
    zc = crown(b, 0, w, 0, h - 0.80, k, 'palm', 0.28, 0.26); block(b, 0, w, 0, D, BASE, h, k, hs, left_school(b, D, h, z0, zc, k)); b.box(-0.03, w + 0.03, -0.06, 0, BASE, z0 - 0.02, k.big, 'b')
    # crest over the middle bay
    c = w / 2; W = 2.9; q = [(c - W / 2, 0), (c + W / 2, 0), (c + W / 2, 0.75), (c + W / 2 - 0.22, 0.98)] + [(c + (W / 2 - 0.45) * math.cos(t), 0.98 + 0.80 * math.sin(t)) for t in np.linspace(0.12, math.pi - 0.12, 13)] + [(c - W / 2 + 0.22, 0.98), (c - W / 2, 0.75)]; b.prism([(x, zc - 0.03 + z) for x, z in q], -0.02, 0.30, k.wall); b.sweep([(x, zc - 0.03 + z) for x, z in q[2:]][::-1], [(-0.02, 0), (-0.02, 0.05), (0.05, 0.10), (0.10, 0.10), (0.12, 0.0), (0.12, -0.36)], -0.02, k.trim); letters(b, c - 1.12, c + 1.12, zc + 0.16, zc + 0.66, -0.025, 'TAŞ MEKTEP', k, 0.78); round_win(b, c, zc + 1.18, 0.30, -0.02, k, 'star')
    for a, e in ((0, c - W / 2 - 0.02), (c + W / 2 + 0.02, w)): lace(b, a, e, 0.03, zc - 0.02, k, 'clover', 0.74, posts=2.9)
    for x in (X[0] + aw / 2, X[4] + aw / 2): b.slab(x - 0.55, x + 0.55, -0.62, -0.12, 0, 0.42, k.trim, 0.03); H.foliage(b, x - 0.2, -0.38, 0.72, 0.34, k, 34, 1); H.foliage(b, x + 0.22, -0.36, 0.66, 0.30, k, 30, 1)
    b.extras = dict(kind='large', door=round(X[1] + aw / 2, 2), floors=2, wall=w); return b


def left_shops(b, D, h, k):
    with W.side(b, 0, D):
        L = [arched(b, 0.62, 1.55, 0.80, 1.50, 0, k, arch_pts)]; W.edge(b, D, h - 0.62 + 0.79 - 0.02, k, 0.20); wall_parapet(b, 0.1, D - 0.3, 0.02, h - 0.01, k, 0.34); string(b, 0, D, 0, 3.75, k, None, right=False); W.beams(b, 1.0, D - 0.9, 4.32, k, 7, 0.22); W.spout(b, 1.75, h - 0.55, k); lantern(b, 5.75, 0, 2.95, k)
        soap_tower(b, 5.65, -0.36, 0.0, 0.30, 0.85, '#8f8b4d'); basket(b, 5.05, -0.32, 0.0, 0.20, 0.24, k, soap_mat('#e3d6b4')); caper(b, 0.35, 3.70, 1.0, 35); W.meter(b, 5.55, 1.45, k, 3.7); [b.box(q, q + 0.62, -0.42, -0.02, 0.30 * i, 0.30 * i + 0.28, k.beam, 'b') for i, q in ((0, 2.1), (0, 2.8), (1, 2.45))]
    return W.turn(L, D)


def folded_doors(b, x, sd, z0, z1, k):
    """The wooden shutters of a shop, folded together against the pier at x (sd: 1 the opening lies to the right): three leaves of boards one behind the other like the bellows of an accordion, with cross pieces, iron straps, a ring."""
    m = BL.setdefault('shopleaf', S.wood('shopleaf', '#96683f', 'v', 0.085, 0.45, 26, gap=0.007, vary=0.34)); m.dens = 1.7; c = BL.setdefault('shopbar', S.wood('shopbar', '#7a5030', 'u', 0, 0.45, 27)); h = z1 - z0; w = 0.30
    for i in range(3):
        with b.at(x=x + sd * (0.03 + 0.052 * i), y=0.10 + 0.05 * (i % 2), rot=(90 if sd > 0 else 90) + sd * (-10 if i % 2 else 10)):          # (x of the leaf runs into the shop)
            b.box(0, w, -0.017, 0.017, z0, z1, m, 'u'); s = -1 if sd > 0 else 1
            for t in (0.10, 0.50, 0.86): b.box(0.015, w - 0.015, min(s * 0.017, s * 0.034), max(s * 0.017, s * 0.034), z0 + h * t, z0 + h * t + 0.085, c)
            if i == 2: [b.box(0.0, w * 0.8, min(s * 0.034, s * 0.040), max(s * 0.034, s * 0.040), z0 + h * t + 0.022, z0 + h * t + 0.062, k.iron) for t in (0.10, 0.86)]


def shops(lit=0.5):
    """Three shops of the old bazaar under round arches: coppersmith, soap maker, cloth merchant. Awnings, goods in front, low domes on the roof."""
    b = MB('shops', 26); k = K(26, 'old', '#6b4a30', lit=lit); w, h, D = 12.0, 5.3, 6.5; hs = []; pier = 0.66; aw = (w - 4 * pier) / 3; zs, zt = 2.05, 3.32; dp = 0.45; yb = 3.0; X = [pier + i * (aw + pier) for i in range(3)]
    for x in X: hs.append((x, x + aw, 0.12, zt, zt - zs, arch_pts, dp)); b.vouss(arch_pts(x, x + aw, zs, zt - zs, 12), 0.32, 0, 0.03, k.trim, 13, 0.04)
    b.awall(0, w, BASE, h, 0, hs, k.wall, dp, k.smooth); block_sides(b, 0, w, 0, D, BASE, h, k, left_shops(b, D, h, k), side=W.painted(k.side, 'm26_ad', 4.55, 1.35, 0.75, 3.35, W.soap_ad(), 0.40, 6))
    room(b, 0.30, w - 0.30, dp, yb, 0.12, 3.6, k, wall=k.side); b.quad((0, 0, 0.12), (w, 0, 0.12), (w, dp, 0.12), (0, dp, 0.12), k.flag); b.slab(-0.03, w + 0.03, -0.55, 0.0, -0.30, 0.12, k.step, 0.03); b.box(-0.03, w + 0.03, -0.52, 0, BASE, -0.30, k.big, 'bt')
    for x in (X[1] - pier / 2, X[2] - pier / 2): b.box(x - 0.12, x + 0.12, dp, yb, 0.12, 3.6, k.side, 'btu')         # walls between the shops
    for x in X:                                                                # folded shutter doors, shelves, a lamp
        folded_doors(b, x + 0.03, 1, 0.14, zs - 0.04, k); folded_doors(b, x + aw - 0.03, -1, 0.14, zs - 0.04, k)
        for z in (0.95, 1.45, 1.95, 2.45): b.box(x + 0.12, x + aw - 0.12, yb - 0.36, yb, z, z + 0.035, k.beam, 'bu')
        hang_lamp(b, x + aw / 2, 1.5, 3.6, k, '#ffbe6e', 1.2, 0.75, 4.0, 6)
    r = np.random.default_rng(4)
    for z in (0.985, 1.485, 1.985, 2.485):                                    # shelves: copper, soap, cloth
        for i in range(6): xx = X[0] + 0.35 + (aw - 0.7) * i / 5; (tray(b, xx, yb - 0.06, z + 0.20, 0.19, k, (k.copper, k.brass)[int(r.integers(2))], 9, 78) if (i + int(z * 2)) % 2 else kettle(b, xx, yb - 0.20, z, k, 0.13, (k.copper, k.tin)[int(r.integers(2))], 7))
        for i in range(7): xx = X[1] + 0.30 + (aw - 0.6) * i / 6; c = ('#8d8a4e', '#b39a63', '#d8c9a0', '#7a6240', '#c78d83', '#a9b47c')[int(r.integers(6))]; b.box(xx - 0.15, xx + 0.15, yb - 0.30, yb - 0.04, z, z + 0.16 + 0.16 * r.random(), soap_mat(c), 'bu')
        folded(b, X[2] + 0.18, X[2] + aw - 0.18, yb - 0.34, z, k, 0.36, 0.30, int(z * 7))
    # coppersmith
    copper_goods(b, X[0] + 1.05, -0.02, 0.12, k, 1, 1.55); kettle(b, X[0] + 2.30, -0.20, 0.12, k, 0.30); kettle(b, X[0] + 2.32, -0.20, 0.46, k, 0.24, k.brass); kettle(b, X[0] + 2.30, -0.20, 0.73, k, 0.19)
    for i, (x, z, r_) in enumerate(((0.33, 2.35, 0.25), (0.33, 1.78, 0.22), (0.33, 1.28, 0.18), (X[1] - 0.33, 1.95, 0.25), (X[1] - 0.33, 1.40, 0.19))): tray(b, x, -0.01, z, r_, k, (k.copper, k.brass)[i % 2], 14)
    # soap maker
    for x, y, r_, h_, c in ((0.55, -0.12, 0.33, 0.95, '#8f8b4d'), (1.22, -0.18, 0.30, 0.80, '#bfae7e'), (1.75, 0.02, 0.33, 1.05, '#7d6645'), (2.35, -0.14, 0.30, 0.78, '#c98f86')): soap_tower(b, X[1] + x, y, 0.12, r_, h_, c)
    basket(b, X[1] + 0.95, -0.38, 0.12, 0.17, 0.20, k, soap_mat('#e3d6b4')); basket(b, X[1] + 2.05, -0.38, 0.12, 0.16, 0.18, k, soap_mat('#a9b47c'))
    # cloth merchant
    zr = 2.42; b.tube([(X[2] + 0.12, -0.10, zr), (X[2] + aw - 0.12, -0.10, zr)], 0.018, k.beam, 5)
    for i in range(6): scarf(b, X[2] + 0.36 + 0.42 * i, -0.10, zr, 0.36, 0.95 + 0.25 * ((i * 3) % 4) / 3, fabric(i + 1), i)
    b.slab(X[2] + 0.35, X[2] + 2.35, -0.38, 0.20, 0.52, 0.58, k.beam, 0.01, 'b'); [b.box(X[2] + q - 0.03, X[2] + q + 0.03, -0.34, 0.16, 0.12, 0.52, k.beam, 'tb') for q in (0.42, 2.28)]; bolts(b, X[2] + 0.42, X[2] + 2.28, -0.34, 0.58, k, 3, 0.085, 3, 0.50)
    # signs, awnings
    aws = (S.cloth('aw_r', '#9c4a3a', '#e6d8ba', 'stripe', 8), S.cloth('aw_g', '#5f7f5c', '#e6d8ba', 'stripe', 8), S.cloth('aw_b', '#466f8c', '#e6d8ba', 'stripe', 8))
    for i, (x, t, c) in enumerate(zip(X, ('BAKIRCI', 'SABUNCU', 'KUMAŞÇI'), ('#7c3020', '#2f5a41', '#234a69'))): KP.shop_awning(b, x - 0.12, x + aw + 0.12, 0.0, 3.30 + 0.02 * i, aws[i], k, 1.25, 0.52, 0.24, 8); b.slab(x + 0.25, x + aw - 0.25, -0.07, 0.01, 3.76, 4.24, k.beam, 0.012); letters(b, x + 0.29, x + aw - 0.29, 3.80, 4.20, -0.074, t, k, 0.80, '#f3e3bd', c, frame=False)
    for x, t, c in zip(X, ('BAKIR', 'SABUN', 'KUMAŞ'), ('#7c3020', '#2f5a41', '#234a69')): W.arm_sign(b, x - 0.30, 0, 4.42, 0.95, 0.40, t, k, c)
    zc = crown(b, 0, w, 0, h - 0.62, k, 'braid', 0.20, 0.20); wall_parapet(b, 0, w, 0.02, zc - 0.01, k, 0.34); b.quad((0, 0, h), (w, 0, h), (w, D, h), (0, D, h), k.roof)
    for x in X: dome(b, x + aw / 2, 3.2, h, 1.45, k, 0.95)
    for x, y, a in ((2.2, 0.12, 200), (2.55, 0.14, 20), (7.9, 0.12, 160), (10.6, 0.13, 10)): pigeon(b, x, y, zc + 0.33, a, 1.0, x != 2.55)
    lantern(b, X[1] - pier / 2, 0, 3.25, k); lantern(b, X[2] - pier / 2, 0, 3.25, k); b.extras = dict(kind='shops', door=round(X[1] + aw / 2, 2), floors=1, wall=w); return b


def left_blue(b, D, g, u, h, zc, k):
    with W.side(b, 0, D):
        L = [arched(b, 3.05, 4.14, 1.0, 2.40, 0, k, arch_pts, grille=False, sill_=False, open_shut=k.shut), arched(b, 1.05, 4.85, 0.90, 1.65, 0, k, arch_pts, grille=False, open_shut=k.shut), arched(b, 1.05, 8.15, 0.90, 1.65, 0, k, ring='rope', grille=False, open_shut=k.shut), arched(b, 3.10, 8.15, 0.90, 1.65, 0, k, ring='rope', closed=True), arched(b, 5.05, 8.15, 0.90, 1.65, 0, k, ring='rope', grille=False, open_shut=k.shut), arched(b, 1.15, 1.30, 0.90, 1.45, 0, k, arch_pts), arched(b, 3.10, 1.30, 0.90, 1.45, 0, k, arch_pts)]
        balcony(b, 2.55, 4.55, 4.12, 0, k, 0.80, 'iron', 2); string(b, 0, D, 0, g - 0.28, k, 'net', 0.16, right=False); string(b, 0, D, 0, u - 0.24, k, None, right=False); W.edge(b, D, zc, k); wall_parapet(b, 0.1, D - 0.3, 0.02, h - 0.01, k, 0.45); tin_pot(b, 2.82, -0.62, 4.12, k, 0, 0.95, 1); tin_pot(b, 4.28, -0.62, 4.12, k, 2, 0.9, 0); hang_rug(b, 3.15, 3.95, -0.76, 5.06, k, 2, 0.85, sway=0.15)
        vine(b, [(5.75, -0.10, 0), (5.70, -0.10, 1.8), (5.55, -0.10, 3.4), (5.72, -0.10, 5.2), (5.45, -0.10, 6.5)], k, 230, size=0.10, r0=0.05, seed=36, start=0.12, mats=BOUG, share=(0.45, 0.30, 0.25), rib=0.42, mm=BMASS); W.spout(b, 2.45, h - 0.62, k); clay_pot(b, 4.85, -0.24, 0, k, 1.2, 0); jar(b, 2.55, -0.32, 0, k, 0.9)
    return W.turn(L, D)


def house_blue(lit=0.35):
    """Narrow three-storey house: sheet-iron door and shutters in the blue that keeps the evil eye away, balcony on stone corbels, bougainvillea."""
    b = MB('house_blue', 27); k = K(27, 'pale', '#2c6f9e', shut='#3d88b4', lit=lit, iron_door=True); w, D, h = 6.0, 6.6, 11.3; g, u = 3.75, 7.35; hs = []
    hs.append(portal(b, 3.55, 0.32, 1.70, 2.95, 0, k, pat='rope', dw=1.10, dh=1.95, fan='star')); hs.append(arched(b, 0.95, 1.30, 0.95, 1.50, 0, k, arch_pts)); z1 = string(b, 0, w, 0, g - 0.28, k, 'net', 0.16) + 0.06
    # first floor: French door and window on the balcony, one shut window
    zb = 4.12; balcony(b, 0.40, 3.70, zb, 0, k, 0.98, 'iron', 3); hs.append(arched(b, 0.95, zb + 0.02, 0.98, 2.40, 0, k, arch_pts, grille=False, sill_=False, open_shut=k.shut)); hs.append(arched(b, 2.55, zb + 0.85, 0.85, 1.57, 0, k, arch_pts, grille=False, open_shut=k.shut)); hs.append(arched(b, 4.55, zb + 0.70, 0.90, 1.70, 0, k, arch_pts, closed=True))
    z2 = string(b, 0, w, 0, u - 0.24, k, 'zig', 0.14)
    for i, x in enumerate((0.95, 2.52, 4.55)): hs.append(arched(b, x, z2 + 0.72, 0.90, 1.75, 0, k, ring='rope', grille=False, open_shut=k.shut if i != 1 else None))
    zc = crown(b, 0, w, 0, h - 0.76, k, 'niche', 0.28, 0.24); lh = left_blue(b, D, g, u, h, zc, k); k.side = W.limewash(k.side, 'm27_wash', g - 0.30, '#a3bcc4', 0.55, 27); block(b, 0, w, 0, D, BASE, h, k, hs, lh); b.box(-0.03, w + 0.03, -0.06, 0, BASE, 0.32, k.big, 'b'); lace(b, 0, w, 0.03, zc - 0.02, k, 'arch', 0.76, posts=3.0)
    # bougainvillea from the corner to the balcony and along its rail
    P = [(0.30, -0.14, 0.0), (0.26, -0.13, 1.6), (0.30, -0.14, 3.0), (0.42, -0.55, 4.0), (0.50, -0.98, 4.7), (1.15, -1.02, 5.05), (2.2, -1.0, 5.0)]; vine(b, P, k, 260, size=0.10, r0=0.045, seed=9, start=0.14, mats=BOUG, share=(0.45, 0.30, 0.25), rib=0.30, mm=BMASS); vine(b, [(0.35, -0.06, 3.9), (0.28, -0.06, 5.6), (0.36, -0.06, 6.8)], k, 90, size=0.10, seed=4, mats=BOUG, share=(0.45, 0.30, 0.25), rib=0.25, mm=BMASS)
    for x, i, f in ((1.6, 0, 1), (3.35, 2, 0)): tin_pot(b, x, -0.80, zb, k, i, 0.95, f)
    clay_pot(b, 5.62, -0.24, 0, k, 1.2, 0); jar(b, 2.75, -0.40, 0, k, 0.95); dish_tv(b, 4.9, 1.4, h, k); tank(b, 1.7, 4.0, h, k); b.extras = dict(kind='house', door=4.4, floors=3, wall=w); return b


def left_pigeon(b, D, h, zc, k, bk):
    r = np.random.default_rng(12)
    with W.side(b, 0, D):
        L = [arched(b, 0.70, 1.35, 0.70, 1.15, 0, k, arch_pts), W.niche(b, 2.65, 0.05, 1.75, 2.65, k, arch_pts, k.shut), arched(b, 0.55, 5.35, 0.70, 1.15, 0, k, arch_pts)]; string(b, 0, D, 0, 3.32, k, 'zig', 0.15, right=False); W.edge(b, D, zc, k, 0.20); wall_parapet(b, 0.1, D - 0.3, 0.02, h - 0.01, k, 0.38)
        for j, m in enumerate((5, 5, 4, 3)):                                   # doves on this side as well
            for i in range(m):
                c = 3.55 + (i - (m - 1) / 2) * 0.86; z = 4.30 + j * 0.92; L.append((c - 0.20, c + 0.20, z, z + 0.50, 0.20, arch_pts, 0.32)); b.quad((c - 0.20, 0.32, z), (c + 0.20, 0.32, z), (c + 0.20, 0.32, z + 0.5), (c - 0.20, 0.32, z + 0.5), bk); b.box(c - 0.26, c + 0.26, -0.17, 0, z - 0.08, z, k.trim, 'b')
                if r.random() < 0.45: pigeon(b, c + r.uniform(-0.12, 0.12), -0.07 + (0.16 if r.random() < 0.4 else 0), z, r.choice((-60, -120, 200, -20, 160)), 1.1, r.random() < 0.72)
        W.beams(b, 1.0, 5.3, 8.12, k, 6, 0.30); b.slab(4.75, 5.75, -0.50, 0, 0, 0.42, k.step, 0.03, 'b'); jar(b, 5.05, -0.26, 0.42, k, 0.55); basket(b, 5.48, -0.26, 0.42, 0.18, 0.20, k); caper(b, 1.75, 3.10, 0.9, 37); [b.quad((2.65 + 0.44 * i, 0.155, 0.1), (2.67 + 0.44 * i, 0.155, 0.1), (2.67 + 0.44 * i, 0.155, 2.3), (2.65 + 0.44 * i, 0.155, 2.3), k.black) for i in range(1, 4)]
    return W.turn(L, D)


def pigeon_house(lit=0.0):
    """House of the doves: under one great pointed arch four rows of niches with stone perches, white doves in and out; a stable gate below."""
    b = MB('pigeon_house', 28); k = K(28, 'old', '#6a4a32', shut='#5b6f58', lit=lit, age=0.65); w, D, h = 5.8, 6.0, 9.0; hs = []; hs.append(plank_door(b, 1.75, 0.10, 2.30, 2.75, 0, k, k.door)); hs.append(arched(b, 0.55, 1.45, 0.55, 0.85, 0, k, arch_pts)); hs.append(arched(b, 4.70, 1.45, 0.55, 0.85, 0, k, arch_pts))
    zz = string(b, 0, w, 0, 3.32, k, 'zig', 0.15); x0, x1 = 0.62, w - 0.62; zb, zt = zz + 0.10, 8.15; rise = 2.95; dp = 0.30; p = pointed_arch(x0, x1, zt - rise, rise, nseg(x1 - x0)); hs.append((x0, x1, zb, zt, rise, pointed_arch, dp)); frame_arch(b, p, zb, 0, k, 'net', 0.17, 0.05); r = np.random.default_rng(5); ih = []; holes = []
    nw, nh, dx, dz = 0.44, 0.54, 0.80, 0.85
    for j, m in enumerate((5, 5, 5, 3, 1)):
        for i in range(m): c = w / 2 + (i - (m - 1) / 2) * dx; z = zb + 0.32 + j * dz - (0.08 if j == 4 else 0); ih.append((c - nw / 2, c + nw / 2, z, z + nh, nw / 2, arch_pts, 0.34)); holes.append((c, z))
    b.awall(x0, x1, zb, zt, dp, ih, k.wall, 0.34, k.smooth); bk = BL.setdefault('nichedark', S.flat('nichedark', '#6b5a44', 0.95, 0.2))
    for i, (c, z) in enumerate(holes):
        b.quad((c - nw / 2, dp + 0.34, z), (c + nw / 2, dp + 0.34, z), (c + nw / 2, dp + 0.34, z + nh), (c - nw / 2, dp + 0.34, z + nh), bk); b.box(c - 0.25, c + 0.25, dp - 0.15, dp, z - 0.075, z, k.trim, 'b')
        if r.random() < 0.52: q = r.random(); pigeon(b, c + r.uniform(-0.10, 0.10), dp - 0.05 + (0.16 if q < 0.45 else 0), z, r.choice((-60, -120, 200, -20, 160)), 1.05, r.random() < 0.72)
    # stepped gable with doves, bird tray, straw
    zc = crown(b, 0, w, 0, h - 0.42, k, None, 0, 0.20); n = 5
    for i in range(n): a = w / n * i; t = (0.30, 0.62, 0.95, 0.62, 0.30)[i]; b.box(a, a + w / n, 0.02, 0.30, zc - 0.02, zc + t, k.wall, 'u'); b.slab(a - 0.03, a + w / n + 0.03, -0.03, 0.35, zc + t, zc + t + 0.08, k.trim, 0.02)
    round_win(b, w / 2, zc + 0.52, 0.24, 0.02, k, 'star')
    for x, z, a, c in ((0.35, 0.38, 20, 1), (0.85, 0.38, 170, 1), (1.7, 0.70, 200, 0), (2.75, 1.03, 10, 1), (3.15, 1.03, 185, 1), (4.2, 0.70, 30, 1), (5.4, 0.38, 200, 0)): pigeon(b, x, 0.15, zc + z, a, 1.1, bool(c))
    lh = left_pigeon(b, D, h, zc, k, bk); rf = KP.roofing('rf28', 28, 'earth', (0, w, 0, D), ((0.6, 2.2, 0.8, 2.0, 0.7),), ((3.0, 2.2, 5.7, 2.0, 0.22),), ((3.4, 1.0, 2.8, 3.4, 0.55),))
    rh = KP.right_wall(b, w, D, lambda: (dull(b, 1.05, 1.40, 0.60, 0.95, 0, k, 0.3), dull(b, 3.90, 1.40, 0.60, 0.95, 0, k, 0.3), arched(b, 2.35, 5.10, 0.95, 1.75, 0, k, grille=False, open_shut=k.shut)), k, (3.32,), (1.6, 4.4), 5.5, roof_z=h); block(b, 0, w, 0, D, BASE, h, k, hs, lh, right=rh, roof=rf); KP.rim(b, w, D, h, k, 'rb', 0.28, y0=0.35, seed=28)
    KP.loft(b, 1.95, 4.25, h, k, 38, 2.0, 1.15, 1.6, '#5f93a0', 1); KP.loft(b, 4.45, 4.95, h, k, 20, 1.3, 0.95, 1.25, '#8a9a5b', 2); jar(b, 3.35, 5.45, h, k, 0.7); KP.drying(b, 4.55, 1.75, h, 1.0, 0.75, 'bulgur', k, 10, 9)
    for x, y, a, c in ((2.55, 2.10, 200, True), (3.05, 1.75, 40, True), (3.45, 2.45, 160, False), (3.95, 1.25, 20, True), (4.85, 2.75, 230, True), (2.15, 1.30, 300, False), (5.25, 1.20, 190, True)): pigeon(b, x, y, h, a, 1.1, c)
    [pigeon(b, w - 0.10, y, h + 0.30, a, 1.1, c) for y, a, c in ((2.2, -70, True), (2.6, 60, False), (4.3, 100, True))]; b.box(-0.03, w + 0.03, -0.06, 0, BASE, 0.10, k.big, 'b'); b.slab(4.45, 5.65, -0.55, 0, 0, 0.42, k.step, 0.03, 'b'); jar(b, 5.3, -0.28, 0.42, k, 0.6); basket(b, 4.80, -0.28, 0.42, 0.20, 0.22, k, S.flat('grain', '#d3b36a', 0.95, 0.2)); pigeon(b, 5.02, -0.42, 0.42, 200, 1.1, True); pigeon(b, 0.55, -0.45, 0, 20, 1.1, True); pigeon(b, 0.95, -0.62, 0, 150, 1.1, False)
    b.extras = dict(kind='house', door=2.9, floors=2, wall=w); return b


def left_round(b, D, h, zc, k):
    with W.side(b, 0, D):
        L = [twin(b, 2.45, 4.62, 1.95, 2.05, 0, k, arch_pts, frame='zig', fw=0.13), W.niche(b, 5.25, 4.75, 0.85, 1.75, k, arch_pts, k.shut, 0.12, 0.2), W.niche(b, 0.75, 0.05, 2.15, 2.75, k, arch_pts), arched(b, 3.75, 1.35, 0.85, 1.42, 0, k, arch_pts), arched(b, 5.35, 1.35, 0.85, 1.42, 0, k, arch_pts)]; string(b, 0, D, 0, 3.55, k, 'braid', 0.18, right=False); W.edge(b, D, zc, k); wall_parapet(b, 0.1, D - 0.3, 0.02, h - 0.01, k, 0.42)
        W.chimney(b, 0.75, 1.15, 5.0, h, k, 0.36, 1.25); W.wash_line(b, 3.45, 6.35, 4.30, k, 6); clay_pot(b, 4.15, -0.05, 1.35, k, 0.85, 0); clay_pot(b, 5.78, -0.05, 1.35, k, 0.85, 1); W.spout(b, 4.95, h - 0.52, k); b.slab(3.65, 6.30, -0.50, 0, 0, 0.42, k.step, 0.03, 'b'); jar(b, 4.0, -0.26, 0.42, k, 0.62); cat(b, 5.3, -0.26, 0.42, 160); caper(b, 0.45, 3.35, 0.9, 38); W.downpipe(b, 0.32, 0.0, h - 0.5, k)
    return W.turn(L, D)


def house_round(lit=0.35):
    """Round arches everywhere: a gate wide enough for a donkey below, above it an open loggia on slender columns with a stone balustrade."""
    b = MB('house_round', 29); k = K(29, 'honey', '#4f6f4e', shut='#4f6f4e', lit=lit); w, D, h = 7.2, 6.8, 8.6; hs = []; hs.append(plank_door(b, 0.95, 0.10, 2.05, 2.75, 0, k, k.door)); hs.append(arched(b, 3.85, 1.35, 0.85, 1.42, 0, k, arch_pts)); hs.append(arched(b, 5.55, 1.35, 0.85, 1.42, 0, k, arch_pts))
    zz = string(b, 0, w, 0, 3.55, k, 'braid', 0.18); zf = zz + 0.02; x0, x1 = 0.55, 5.05; hs.append(arcade(b, x0, x1, zf, zf + 1.95, h - 1.0, 0, k, 3)); yb = 2.1; c0 = 1.10
    ih = [(c0, c0 + 1.0, zf, zf + 2.05, 0, None, 0.2), (3.0, 4.3, zf + 0.75, zf + 2.15, 0.45, arch_pts, 0.2)]; room(b, x0 - 0.25, x1 + 0.25, 0.34, yb, zf, h - 0.95, k, ih, k.wall); b.quad((x0, 0, zf), (x1, 0, zf), (x1, 0.34, zf), (x0, 0.34, zf), k.flag); leaves(b, c0, c0 + 1.0, zf, zf + 2.05, yb + 0.14, k); lights(b, 3.0, 4.3, zf + 0.75, zf + 1.70, yb + 0.15, k, 0.45, arch_pts, 3, 2, rnd=0.05); b.vouss(arch_pts(3.0, 4.3, zf + 1.70, 0.45, nseg(1.3)), 0.2, yb, 0.02, k.trim)
    lace(b, x0 + 0.02, x1 - 0.02, 0.06, zf, k, 'round', 0.74, 0.12, posts=1.55, finial=False); hang_lamp(b, 2.7, 1.1, h - 0.95, k, '#ffb861', 1.35, 0.75, 3.4); hang_rug(b, 3.72, 4.62, 0.12, zf + 0.74, k, 1, 0.66, sway=0.12)
    cushion(b, 4.55, 1.35, zf + 0.42, 0.75, 1.3, 0.14, BL.setdefault('divan', S.cloth('divan', '#9c2f2a', '#e8c98a', 'band')), n=3); b.box(4.18, 4.95, 0.70, 2.0, zf, zf + 0.42, k.smooth, 'bu')
    hs.append(twin(b, 5.62, zz + 0.62, 1.12, 1.95, 0, k, arch_pts, frame='rope', fw=0.12, hooded=False, n=2)); zc = crown(b, 0, w, 0, h - 0.70, k, 'scale', 0.24, 0.24); lh = left_round(b, D, h, zc, k); rf = KP.roofing('rf29', 29, 'cement', (0, w, 0, D), ((0.7, 2.6, 3.5, 5.6, 0.9), (3.0, 4.0, 0.6, 1.5, -0.7)), ((3.4, 2.6, 7.1, 1.9, 0.24),), ((4.6, 2.8, 2.6, 1.4, 0.42),))
    rh = KP.right_wall(b, w, D, lambda: (dull(b, 1.00, 1.35, 0.85, 1.42, 0, k, 0.42), dull(b, 4.60, 1.35, 0.85, 1.42, 0, k, 0.42), twin(b, 2.30, 4.62, 1.80, 1.95, 0, k, arch_pts, frame='zig', fw=0.12, hooded=False), arched(b, 5.05, 4.70, 0.80, 1.60, 0, k, arch_pts, grille=False, open_shut=k.shut)), k, (3.55,), (1.7, 4.6), 6.35, roof_z=h); block(b, 0, w, 0, D, BASE, h, k, hs, lh, right=rh, roof=rf); KP.rim(b, w, D, h, k, 'rb', 0.34, y0=0.35, seed=29); b.box(-0.03, w + 0.03, -0.06, 0, BASE, 0.10, k.big, 'b'); wall_parapet(b, 0, w, 0.02, zc - 0.01, k, 0.42)
    # roof: stair house with a dome, washing line; street: bench, pots
    KP.stairhead(b, 4.35, 6.55, 3.55, 5.95, h, 2.0, k, 'f', True, '#7a9a72'); clay_pot(b, 4.45, 3.15, h, k, 1.1, 0); tin_pot(b, 6.35, 3.20, h, k, 1, 1.0, 1); KP.strings(b, (0.75, 5.7), (3.75, 5.9), h + 1.95, k, 'pepper', 8, 0.8); KP.sheets(b, (0.8, 2.35), (4.0, 2.75), h + 1.85, k, 1); KP.crate(b, 3.55, 5.0, h, k, rot=25, fill=KP.heap('apricot')); KP.roller(b, 1.5, 1.2, h, k, 100)
    with b.at(x=w, y=0, rot=90): KP.quilt(b, 1.35, 2.75, 0.12, h - 0.55, h + 0.34, k, 0)
    b.slab(3.55, 6.70, -0.50, 0, -0.06, 0.44, k.step, 0.03, 'b'); b.box(3.58, 6.67, -0.47, 0, BASE, 0.0, k.big, 'bt'); clay_pot(b, 3.80, -0.25, 0.44, k, 1.05, 0); tin_pot(b, 6.40, -0.25, 0.44, k, 1, 0.95, 1); tin_pot(b, 6.08, -0.27, 0.44, k, 3, 0.8, 0); cushion(b, 5.0, -0.26, 0.44, 0.9, 0.40, 0.09, fabric(0), n=3); vine(b, [(0.42, -0.12, 0), (0.40, -0.10, 1.8), (0.55, -0.12, 3.3), (1.6, -0.14, 3.75), (3.0, -0.14, 3.7)], k, 140, 0.22, 0.13, 5, 0.045, 12, start=0.18, rib=0.25); lantern(b, 3.42, 0, 2.55, k)
    b.extras = dict(kind='house', door=2.0, floors=2, wall=w); return b


def left_tall(b, D, h, zc, k):
    with W.side(b, 0, D):
        L = [arched(b, 5.75, 4.95, 0.75, 1.80, 0, k, ring='rope', grille=False, open_shut=k.shut), arched(b, 0.95, 4.95, 0.75, 1.80, 0, k, ring='rope', closed=True), twin(b, 1.05, 8.85, 1.85, 2.05, 0, k, arch_pts, frame='net', fw=0.13), twin(b, 4.55, 8.85, 1.85, 2.05, 0, k, arch_pts, frame='net', fw=0.13), arched(b, 0.95, 1.40, 0.90, 1.60, 0, k, ring='rope'), plank_door(b, 2.65, 0.05, 1.75, 2.85, 0, k, paint('#4a7f96', None, 0.45), pointed_arch, None, 0.30, 0.26), arched(b, 5.45, 1.40, 0.90, 1.60, 0, k, ring='rope')]
        string(b, 0, D, 0, 4.10, k, 'vine', 0.24, 0.06, right=False); string(b, 0, D, 0, 8.10, k, 'braid', 0.18, right=False); W.oriel(b, 2.40, 2.55, 4.75, 2.75, k, 0.62, frame='palm'); W.edge(b, D, zc, k, 0.28); wall_parapet(b, 0.1, D - 0.3, 0.02, h - 0.01, k, 0.50); quoins(b, D, 0, 0.42, 4.05, k, -1); b.box(0, D, -0.05, 0, BASE, 0.40, k.big, 'b')
        W.spout(b, 3.70, h - 0.62, k); clay_pot(b, 4.95, -0.30, 0, k, 1.25, 1); jar(b, 2.35, -0.32, 0, k, 1.0); lantern(b, 4.98, 0, 2.95, k)
    return W.turn(L, D)


def house_tall(lit=0.3):
    """Town house of a wealthy family: three storeys, carved portal, triple window behind a stone balcony on corbels, twin windows above."""
    b = MB('house_tall', 30); k = K(30, 'pale', '#7b3f2a', shut='#6f8a5e', lit=lit); w, D, h = 7.6, 7.2, 12.6; hs = []; hs.append(portal(b, 2.85, 0.45, 1.90, 3.05, 0, k, pat='star', fw=0.22, dw=1.2, dh=2.0, steps=3, fan='rosette', lamp=False)); lantern(b, 2.42, 0, 2.95, k); lantern(b, 5.18, 0, 2.95, k)
    for x in (0.80, 5.85): hs.append(arched(b, x, 1.40, 0.95, 1.65, 0, k, ring='rope'))
    zz = string(b, 0, w, 0, 4.10, k, 'vine', 0.24, 0.06); zf = zz + 0.05; balcony(b, 1.55, 6.05, zf, 0, k, 1.05, 'clover', 4); hs.append(twin(b, 2.15, zf + 0.02, 3.30, 2.75, 0, k, frame='palm', n=3, fw=0.24, sillout=0.02)); hs.append(arched(b, 0.42, zf + 0.75, 0.72, 1.75, 0, k, ring='rope', grille=False)); hs.append(arched(b, 6.46, zf + 0.75, 0.72, 1.75, 0, k, ring='rope', grille=False, closed=True))
    z2 = string(b, 0, w, 0, 8.10, k, 'braid', 0.18); [hs.append(twin(b, x, z2 + 0.62, 1.95, 2.10, 0, k, arch_pts, frame='net', fw=0.14, top='rosette')) for x in (0.95, 4.70)]; round_win(b, w / 2, z2 + 1.95, 0.34, 0, k, 'star'); zc = crown(b, 0, w, 0, h - 0.80, k, 'rosette', 0.30, 0.28)
    lh = left_tall(b, D, h, zc, k); block(b, 0, w, 0, D, BASE, h, k, hs, lh); b.box(-0.03, w + 0.03, -0.06, 0, BASE, 0.40, k.big, 'b'); quoins(b, 0, 0, 0.42, 4.05, k, 1); quoins(b, w, 0, 0.42, 4.05, k, -1); lace(b, 0, w, 0.03, zc - 0.02, k, 'round', 0.80, posts=2.4)
    for x, i, f in ((1.85, 1, 0), (5.72, 3, 1)): tin_pot(b, x, -0.78, zf, k, i, 0.95, f)
    hang_rug(b, 3.35, 4.25, -0.985, zf + 0.90, k, 4, 0.95, sway=0.12); clay_pot(b, 2.42, -0.30, 0, k, 1.3, 1); clay_pot(b, 5.18, -0.30, 0, k, 1.3, 1); dome(b, 2.6, 4.2, h, 1.5, k, 1.15, 20, drum=0.45, slices=14); b.extras = dict(kind='house', door=3.8, floors=3, wall=w); return b


# ==================================================================================================== rideable: roofs, bridge, ramp
FRONT = -1.42                                                          # front walls of the rideable models; the free strip is y = -1.3 … 0.9


def sunny(m):
    """The steep top of the ramp turns away from the low sun; warmer stone keeps it from going blue."""
    q = S.Mat(m.name + '_warm', None, avg=m.avg, rough=m.rough, spec=m.spec); f = m.f; q.dens = getattr(m, 'dens', 1.0)
    def g(p): o = f(p); t = S.step(p.N[:, 2], 0.999, 0.93)[:, None]; o['c'] = (o['c'] * (1 + t * np.array([[0.50, 0.16, -0.30]], np.float32))).astype(np.float32); return o
    q.f = g; return q


def inlay(size=0.30):
    """Band of dark and pale stone let into the paving (flush with it)."""
    key = f'inlay{size}'
    if key in BL: return BL[key]
    def f(q):
        u, v = q.uv[:, 0] / size, q.uv[:, 1]; n = q.fbm(6, 4, 0.62, 3); fine = q.fbm(44, 3, 0.6, 4); x = np.abs(u % 1 - 0.5); y = np.abs(v - 0.5); s8 = np.minimum(np.maximum(x, y), (x + y) * 0.74); A, B_, D_ = S.C('#6f4a35'), S.C('#e3d6b8'), S.C('#4c5a5c'); c = S.mix(np.broadcast_to(B_, (q.n, 3)), np.broadcast_to(A, (q.n, 3)), S.step(s8, 0.335, 0.32)); c = S.mix(c, np.broadcast_to(B_, (q.n, 3)), S.step(s8, 0.215, 0.20)); c = S.mix(c, np.broadcast_to(D_, (q.n, 3)), S.step(s8, 0.125, 0.11)); c = S.mix(c, np.broadcast_to(A, (q.n, 3)), S.step(y, 0.435, 0.445)); c = S.sc(c, (0.72 + 0.42 * n) * (0.92 + 0.16 * fine)); w_ = S.step(q.fbm(1.2, 4, 0.62, 6), 0.52, 0.72); c = S.mix(c, S.C('#c3ad84') * 0.95, w_ * 0.55); return dict(c=c, h=n * 0.003, paint=0.3, rough=0.8)
    m = S.Mat(key, f, avg='#a08a6c', rough=0.8, spec=0.25); m.dens = 1.5; BL[key] = m; return m


def left_roof(b, D, k, kind):
    """Side wall under the landing end of a roof (in the frame y1 = back edge of the roof)."""
    with W.side(b, 0, D + FRONT):
        if kind: L = [twin(b, 3.75, -3.35, 1.95, 2.05, 0, k, frame='star', fw=0.14), arched(b, 1.35, -3.20, 0.85, 1.75, 0, k, ring='rope', open_shut=k.shut, grille=False)]
        else: L = [arched(b, 1.05, -3.20, 0.90, 1.75, 0, k, ring='rope', open_shut=k.shut, grille=False), arched(b, 4.55, -3.20, 0.90, 1.75, 0, k, ring='rope', open_shut=k.shut, grille=False), W.niche(b, 2.62, -3.20, 1.05, 1.95, k)]
        string(b, 0, D, 0, -4.40, k, 'zig' if not kind else 'net', 0.16, right=False); L += [arched(b, 1.20, -7.2, 0.90, 1.60, 0, k), arched(b, 4.40, -7.2, 0.90, 1.60, 0, k)]; W.wash_line(b, 0.7, 3.7, -4.75, k, 40 + kind); W.spout(b, 3.35 if kind else 4.10, -0.62, k); W.spout(b, 0.55, -0.62, k); caper(b, 3.05, -4.05, 1.0, 41 + kind); W.downpipe(b, 6.15, -10, -0.75, k)
        if not kind: tin_pot(b, 4.80, -0.06, -3.20, k, 1, 0.8, 0); tin_pot(b, 5.20, -0.06, -3.20, k, 0, 0.75, 1)
    return W.turn(L, D)


def deck(b, w, k, z=0.0, back=5.2, down=-10.0, holes=(), left_holes=(), pat='palm', ph=0.22, split=1.05):
    """Body of a rideable roof whose surface lies at z: paving, low kerb (6 cm) in front, cornice, front wall and side walls down to `down`."""
    m = BL.setdefault(k.flag.name + '_floor', KP.screed(k.flag.name + '_floor', k.seed, '#d0bf9e', 0.45)); m.floor = True      # plain, few pixels: PAVE brings the joints
    b.quad((0, -1.30, z), (w, -1.30, z), (w, split, z), (0, split, z), m); b.quad((0, split, z), (w, split, z), (w, back, z), (0, back, z), m)      # no patterned band here: the game shows the crisp stones of the street in the light of this picture (kits.js, PAVE), a pattern would only be a blurred stripe
    KP.laid_slab(b, 0, w, [(FRONT, z - 0.10), (FRONT - 0.27, z - 0.10), (FRONT - 0.27, z + 0.040), (FRONT - 0.25, z + 0.06), (-1.316, z + 0.06), (-1.296, z + 0.040), (-1.296, z - 0.03)], k.trim, 1.05, k.seed)      # one smooth edge: single stones became steps and gaps in the net
    ht = 0.095 + (ph if pat else 0) + 0.17 + 0.20; crown(b, 0, w, FRONT, z - 0.10 - ht, k, pat, ph, 0.22, left=True, right=True); b.awall(0, w, down, z - 0.10, FRONT, list(holes), k.wall, 0.35, k.smooth); block_sides(b, 0, w, FRONT, back, down, z, k, left_holes)
    with W.side(b, 0, back):                                                  # the end where the rider lands: a rounded nose of long slabs, a moulding below
        D = back - FRONT; b.cornice(0, D, 0, z - 0.32, [(0, 0), (0.04, 0.02), (0.06, 0.08), (0.12, 0.13), (0.12, 0.19)], k.trim, True, False)
        KP.laid_slab(b, 0, D, [(0.0, z - 0.13), (-0.17, z - 0.13), (-0.17, z - 0.026), (-0.144, z - 0.001), (-0.004, z - 0.001), (0.07, z - 0.004)], k.trim, 0.95, k.seed + 3)      # (reaches a hand under the floor: no black line between the two)
    b.extras = dict(kind='roof', top=[[0.0, z], [float(w), z]], surf='concrete', wall=float(w))


def behind(b, x0, x1, z, k, kind='star', h=0.80, y=1.12, **kw): return lace(b, x0, x1, y, z, k, kind, h, 0.13, fine=True, **kw)      # parapet behind the riding line


def dull(b, x, z, w, h, y, k, rise=0.0, d=0.22):
    """Window in a wall that no rider ever sees from the front: recess, glass with one bar, sill."""
    e = y + 0.22; b.quad((x, e, z), (x + w, e, z), (x + w, e, z + h), (x, e, z + h), k.glass); b.box(x + w / 2 - 0.025, x + w / 2 + 0.025, e - 0.03, e, z, z + h, k.sash, 'btu'); b.box(x - 0.10, x + w + 0.10, y - 0.09, y, z - 0.10, z, k.trim, 'b'); return (x, x + w, z, z + h, rise, arch_pts, 0.22)


ARBOUR = (0.34, 4.30, 1.95, 4.85, 2.45, 22, (4.12, 1.80))                    # the arbour of terrace_8: x, y, height, seed, foot of the trunk


def vine_of(x0, x1, y0, y1, z, seed, trunk): return (x0 - 0.36, x1 + 0.36, y0 - 0.40, y1 + 0.28, z + 0.12, seed, trunk)      # where the leaves of an arbour lie (vine_green)


def pergola(b, x0, x1, y0, y1, z, k, seed=0, trunk=(0, 0)):
    """Vine arbour on a terrace: posts on stone feet with braces, two beams, rafters with carved ends that reach out over the bed, laths, an old trunk that climbs one post. Its leaves and grapes are cut-outs, the model vine_roof (b.vine)."""
    q = 0.050; r = np.random.default_rng(seed); r2 = lambda s_: float(r.uniform(-s_, s_))
    for x in (x0, x1):
        for y in (y0, y1):
            b.bevbox(x - 0.09, x + 0.09, y - 0.09, y + 0.09, 0, 0.13, k.trim, 0.02, 'b'); b.bevbox(x - q, x + q, y - q, y + q, 0.13, z - 0.13, k.beam, 0.014, 'btu')
            for ax in (0, 1): sd = 1 if (x == x0 if ax == 0 else y == y0) else -1; P = [(q * 0.6, z - 0.72), (q * 0.6 + 0.07, z - 0.72), (0.56, z - 0.13), (0.46, z - 0.13)]; b.prism([((x if ax == 0 else y) + sd * u, h) for u, h in P][::sd], (y if ax == 0 else x) - 0.028, (y if ax == 0 else x) + 0.028, k.beam, 'y' if ax == 0 else 'x')
    nose = lambda a, h0, h1, sd: [(a - sd * 0.16, h0), (a - sd * 0.07, h0 + (h1 - h0) * 0.10), (a - sd * 0.02, h0 + (h1 - h0) * 0.42), (a, h0 + (h1 - h0) * 0.62), (a, h1)]          # carved end of a beam
    for y in (y0, y1): lo, hi = x0 - 0.42, x1 + 0.42; b.prism(nose(lo, z - 0.13, z, -1)[::-1] + nose(hi, z - 0.13, z, 1), y - 0.045, y + 0.045, k.beam)
    n = 7
    for i in range(n): x = x0 - 0.20 + (x1 - x0 + 0.40) * i / (n - 1) + r2(0.02); lo, hi = y0 - 0.46 + r2(0.05), y1 + 0.34; b.prism([(u, h) for u, h in nose(lo, z, z + 0.095, -1)[::-1] + nose(hi, z, z + 0.095, 1)], x - 0.032, x + 0.032, k.beam, 'x')
    for i in range(6): y = y0 - 0.30 + (y1 - y0 + 0.52) * i / 5; b.box(x0 - 0.36 + r2(0.08), x1 + 0.36 + r2(0.08), y - 0.022, y + 0.022, z + 0.095, z + 0.120, k.pole)
    X, Y = trunk; st = k.pole
    for j, (dx, f, w) in enumerate(((0.0, 0.0, 1.0), (0.05, 2.2, 0.62))): P = [(X + dx + (0.11 - 0.05 * t / 7) * math.cos(t * 1.45 + f), Y + (0.10 - 0.04 * t / 7) * math.sin(t * 1.45 + f), z * 1.05 * t / 7) for t in range(8)]; b.tube(P, [w * v for v in (0.072, 0.058, 0.052, 0.050, 0.046, 0.041, 0.036, 0.030)], st, 7); b.tube([P[6], (X - 0.35 - 0.3 * j, Y + 0.10 + 0.5 * j, z + 0.10), (X - 1.0 - 0.5 * j, Y + 0.35 + 0.9 * j, z + 0.15), (X - 2.0, Y + 0.5 + 1.1 * j, z + 0.14)], [0.034 * w, 0.028 * w, 0.020 * w, 0.010], st, 5)
    b.vine = vine_of(x0, x1, y0, y1, z, seed, trunk)


def terrace_8(lit=0.4):
    """Roof terrace of 8 m: the bike rides along the front edge; behind the stone parapet the high summer bed, a vine arbour, a small room."""
    b = MB('terrace_8', 31); k = K(31, 'honey', '#7a4a30', shut='#44809b', lit=lit); w = 8.0; F = FRONT; hs = [dull(b, x, z, 0.95, 1.65, F, k, 0.35) for z in (-3.30, -7.20) for x in (0.85, 3.50, 6.20)]; string(b, 0, w, F, -4.62, k, 'zig', 0.16); string(b, 0, w, F, -8.75, k, None)      # nobody ever looks at the front: riders are above it
    lh = left_roof(b, 5.2 - F, k, 0); deck(b, w, k, 0, 5.2, -10, hs, lh, 'palm', 0.22); behind(b, 0, w, 0, k, 'star', posts=2.0)
    # summer room with a dome, bed, arbour
    x0 = 4.75; rh = [arched(b, 5.05, 0.95, 0.80, 1.45, 2.7, k, arch_pts, grille=False, open_shut=k.shut), portal(b, 6.45, 0.02, 1.15, 2.35, 2.7, k, arch_pts, dw=0.86, dh=1.80, pat='rope', steps=0, deep=0.22, lamp=False, fw=0.09, fan='rosette')]; zc = crown(b, x0, w, 2.7, 2.72, k, None, 0, 0.18); block(b, x0, w, 2.7, 5.2, 0, 3.05, k, rh, [(0.8, 1.4, 1.1, 2.1, 0.3, arch_pts)]); left_windows(b, x0, 5.2, 2.7, [(0.8, 1.4, 1.1, 2.1, 0.3, arch_pts)], k); wall_parapet(b, x0, w, 2.72, zc - 0.01, k, 0.26); dome(b, 6.4, 4.0, 3.05, 1.1, k, 0.85, slices=12)
    roof_bed(b, 1.35, 3.6, 0, k, 1, 1.9, 1.35); hang_rug(b, 1.15, 2.10, 1.185, 0.80, k, 2, 0.70, sway=0.10); hang_rug(b, 5.15, 6.15, 1.185, 0.80, k, 3, 0.72, sway=0.10); jar(b, 5.15, 2.30, 0, k, 0.95, 16); jar(b, 4.62, 2.05, 0, k, 0.62, 14, col='#a8674a'); clay_pot(b, 7.70, 2.30, 0, k, 1.2, 0, 22, True); clay_pot(b, 7.15, 2.05, 0, k, 0.9, None, 22, True)
    pergola(b, *ARBOUR[:5], k, *ARBOUR[5:]); hang_lamp(b, 2.4, 3.0, 2.46, k, '#ffb04e', 1.2, 0.35, 2.2, 10)
    for i, x in enumerate((0.40, 2.72, 4.55, 7.40)): tin_pot(b, x, 1.185, 0.80, k, i, 0.80, (0, 1, 3, 2)[i], n=15, fine=True)
    for x, a, c, p in ((3.24, 205, 1, 'stand'), (3.60, 20, 0, 'look'), (6.58, 175, 2, 'peck'), (6.92, 28, 3, 'rest')): pigeon(b, x, 1.185, 0.80, a, 1.08, c, True, p)
    return b


def terrace_12(lit=0.4):
    """Roof terrace of 12 m: behind the parapet a gallery with round arches and lit lamps, a domed room, washing in the wind."""
    b = MB('terrace_12', 32); k = K(32, 'pale', '#2f6d94', shut='#3f86ab', lit=lit); w = 12.0; F = FRONT; hs = []; zf = -4.05
    hs = [dull(b, x, z, 0.95, 1.65, F, k, 0.35) for z in (-3.30, -7.20) for x in (0.95, 3.35, 5.55, 7.75, 10.15)]; string(b, 0, w, F, zf - 0.52, k, 'net', 0.16); string(b, 0, w, F, -8.75, k, None)      # nobody ever looks at the front
    lh = left_roof(b, 5.4 - F, k, 1); deck(b, w, k, 0, 5.4, -10, hs, lh, 'niche', 0.26); behind(b, 0, w, 0, k, 'clover', posts=2.4)
    # behind the parapet: gallery left, domed room right, washing between
    g1 = 5.9; hs = [arcade(b, 0.55, g1 - 0.55, 0.0, 1.95, 3.15, 2.6, k, 3)]; ih = [(2.45, 3.45, 0.0, 2.05, 0, None, 0.2), (0.9, 1.7, 0.8, 2.0, 0.40, arch_pts, 0.2), (4.2, 5.0, 0.8, 2.0, 0.40, arch_pts, 0.2)]; room(b, 0.30, g1 - 0.30, 2.94, 4.5, 0.0, 3.15, k, ih, k.wall); b.quad((0.55, 2.6, 0.004), (g1 - 0.55, 2.6, 0.004), (g1 - 0.55, 2.94, 0.004), (0.55, 2.94, 0.004), k.flag); leaves(b, 2.45, 3.45, 0, 2.05, 4.64, k)
    for x in (0.9, 4.2): lights(b, x, x + 0.8, 0.8, 1.6, 4.65, k, 0.40, arch_pts, rnd=0.1 if x < 2 else 0.4)
    zc = crown(b, 0, g1, 2.6, 3.15, k, 'braid', 0.18, 0.20); 
    with W.side(b, 0, 5.4): L = [arched(b, 0.95, 0.95, 0.90, 1.65, 0, k, arch_pts, grille=False, open_shut=k.shut)]; W.edge(b, 2.8, zc, k, 0.20); lace(b, 0, 2.8, 0.02, zc - 0.01, k, 'arch', 0.60, posts=1.4, back=True, finial=False); W.spout(b, 2.35, 2.55, k, 0.45); jar(b, 2.35, -0.28, 0, k, 0.62); tin_pot(b, 1.40, -0.05, 0.95, k, 2, 0.8, 0)
    block(b, 0, g1, 2.6, 5.4, 0, zc - 0.12, k, hs, W.turn(L, 2.8)); lace(b, 0, g1, 2.62, zc - 0.01, k, 'arch', 0.60, posts=2.9, finial=False); hang_lamp(b, 2.95, 3.5, 3.15, k, '#ffb861', 1.3, 0.6, 3.2)
    cushion(b, 1.35, 3.95, 0.40, 1.3, 0.7, 0.13, BL.setdefault('divan', S.cloth('divan', '#9c2f2a', '#e8c98a', 'band')), n=3); b.box(0.68, 2.02, 3.58, 4.32, 0, 0.40, k.smooth, 'bu'); jar(b, 5.0, 3.6, 0, k, 0.9)
    x2 = 9.35; rh = [twin(b, 9.85, 0.75, 1.55, 1.55, 3.0, k, arch_pts, frame='net', fw=0.12, hooded=False)]; zd = crown(b, x2, w, 3.0, 2.60, k, None, 0, 0.18); block(b, x2, w, 3.0, 5.4, 0, 2.95, k, rh, [(0.8, 1.4, 1.1, 2.1, 0.3, arch_pts)]); left_windows(b, x2, 5.4, 3.0, [(0.8, 1.4, 1.1, 2.1, 0.3, arch_pts)], k); wall_parapet(b, x2, w, 3.02, zd - 0.01, k, 0.24); dome(b, 10.65, 4.3, 2.95, 1.15, k, 0.9, slices=12); laundry(b, (5.95, 3.1, 1.95), (9.3, 3.1, 1.95), k, 17); KP.sheets(b, (6.05, 4.2), (9.25, 4.2), 2.0, k, 0); tank(b, 8.6, 4.95, 0, k, True); KP.drying(b, 7.6, 2.15, 0, 1.5, 0.95, 'pepper', k, 4, 2); KP.crate(b, 6.72, 2.55, 0, k, rot=20, fill=KP.heap('apricot'))
    hang_rug(b, 1.35, 2.30, 1.185, 0.80, k, 1, 0.70, sway=0.10); hang_rug(b, 8.55, 9.55, 1.185, 0.80, k, 4, 0.72, sway=0.10); jar(b, 9.05, 2.50, 0, k, 0.90, 16); jar(b, 9.60, 2.20, 0, k, 0.62, 14, col='#a8674a'); clay_pot(b, 6.10, 2.0, 0, k, 1.2, 1, 22, True); clay_pot(b, 11.55, 2.4, 0, k, 1.2, 0, 22, True); clay_pot(b, 11.0, 2.15, 0, k, 0.9, None, 22, True)
    for i, x in enumerate((0.42, 3.50, 5.98, 7.65, 10.45)): tin_pot(b, x, 1.185, 0.80, k, i, 0.80, (1, 0, 2, 3, 0)[i], n=15, fine=True)
    for x, a, c, p in ((4.30, 195, 0, 'stand'), (4.68, 170, 1, 'peck'), (5.28, 30, 1, 'look'), (11.02, 200, 2, 'stand'), (11.40, 15, 0, 'rest')): pigeon(b, x, 1.185, 0.80, a, 1.08, c, True, p)
    return b


def left_bridge(b, D, k):
    with W.side(b, 0, D + FRONT):
        L = [arched(b, 0.75, 3.65, 0.80, 1.15, 0, k, arch_pts, grille=False, open_shut=k.shut), arched(b, 3.35, 3.65, 0.80, 1.15, 0, k, arch_pts, grille=False, open_shut=k.shut), W.niche(b, 1.45, 0.05, 1.75, 2.65, k), arched(b, 3.95, 1.35, 0.75, 1.35, 0, k)]; string(b, 0, D, 0, 3.10, k, None, right=False); W.spout(b, 2.45, 4.85, k); lantern(b, 3.55, 0, 2.60, k); jar(b, 1.10, -0.32, 0, k, 0.95); clay_pot(b, 3.45, -0.26, 0, k, 1.2, 0); b.box(0, D, -0.05, 0, BASE, 0.30, k.big, 'b'); caper(b, 5.0, 3.05, 0.8, 44)
    return W.turn(L, D)


def arch_bridge_10(lit=0.6):
    """Abbara: a house built across the lane. The bike rides over its roof; below, the lane runs through a pointed vault with ribs, a lamp, a door
    and steps at its end. z = 0 is the lane, the riding line lies at 5.4 m."""
    b = MB('arch_bridge_10', 33); k = K(33, 'honey', '#35759a', shut='#35759a', lit=lit); w, H_ = 10.0, 5.4; F = FRONT; x0, x1 = 3.0, 7.0; dp = 5.1; yb = F + dp; zc, rs = 3.18, 2.32; hs = [(x0, x1, 0.0, zc, rs, pointed_arch, dp)]; p = pointed_arch(x0, x1, zc - rs, rs, nseg(4.0)); b.vouss(p, 0.30, F, 0.04, k.trim, 17, 0.03)
    for yy in (F + 1.75, F + 3.45):                                            # ribs of the vault on short half pillars
        q = [(x0, 0.0)] + list(p) + [(x1, 0.0)]; b.sweep(q, [(-0.20, 0), (-0.20, 0.30), (0, 0.30)], yy, k.trim, ends=False)
        for a, c in ((x0, x0 + 0.26), (x1 - 0.26, x1)): b.slab(a, c, yy - 0.35, yy + 0.02, zc - rs - 0.12, zc - rs, k.trim, 0.015, '')
    c = 5.35; ih = [(c - 0.55, c + 0.55, 0.72, 2.75, 0, None, 0.25)]; b.awall(x0, x1, 0.0, zc, yb, ih, k.wall, 0.25, k.smooth); leaves(b, c - 0.55, c + 0.55, 0.72, 2.75, yb + 0.16, k); frame_rect(b, c - 0.55, c + 0.55, 0.72, 2.75, yb, k, 'vine', 0.16, 0.03, 0.03)
    for i in range(4): b.slab(c - 1.05 - 0.0, c + 1.05, yb - 0.32 * (4 - i), yb, 0.18 * i, 0.18 * (i + 1), k.step, 0.015, 'b')
    b.quad((x0 - 0.0, F - 0.5, 0.0), (x1, F - 0.5, 0.0), (x1, yb, 0.0), (x0, yb, 0.0), k.flag); b.box(x0, x1, F - 0.5, F, BASE, 0, k.big, 'btu'); hang_lamp(b, 5.0, F + 1.15, zc - 0.05, k, '#ffb24e', 1.5, 0.75, 5.0); hang_lamp(b, 4.4, F + 4.3, zc - 0.35, k, '#ffb24e', 1.2, 0.55, 3.4, 6)
    jar(b, 3.45, F + 1.0, 0, k, 0.95); jar(b, 6.62, F + 2.4, 0, k, 0.8); b.slab(3.02, 3.42, F + 2.0, F + 3.1, 0, 0.42, k.step, 0.02, 'b'); cat(b, 3.24, F + 2.5, 0.42, -70); H.pot_plant(b, 6.35, F + 4.4, 0, k, 1.0, 0)
    # piers: door left, wall fountain right
    hs.append(portal(b, 0.75, 0.16, 1.45, 2.65, F, k, pat='braid', dw=0.98, dh=1.80, steps=1, fw=0.13, deep=0.36, lamp=False)); lantern(b, 2.62, F, 2.45, k); hs.append(wall_fountain(b, 7.78, 0.0, 1.35, 2.55, F, k)); lantern(b, 7.38, F, 2.45, k)
    # room over the lane, cornice, roof
    string(b, 0, w, F, 3.42 + 0.10, k, None)
    for i, x in enumerate((0.95, 2.95, 4.62, 6.29, 8.29)): hs.append(arched(b, x, 3.84, 0.76, 0.82, F, k, arch_pts, rise=0.30, ring='vouss', grille=False, cols=2, open_shut=k.shut if i in (0, 4) else None))
    deck(b, w, k, H_, 4.1, BASE, hs, left_bridge(b, 4.1 - F, k), None, 0, 1.05); lace(b, 0, w, 3.85, H_, k, 'cross', 0.80, posts=2.4); b.box(-0.02, x0, F - 0.05, F, BASE, 0.30, k.big, 'b'); b.box(x1, w + 0.02, F - 0.05, F, BASE, 0.30, k.big, 'b')
    for x, y, f in ((0.8, 3.3, 0), (1.35, 3.45, 1), (8.9, 3.3, 0)): clay_pot(b, x, y, H_, k, 1.1, f)
    jar(b, 9.45, 3.2, H_, k, 0.9); hang_rug(b, 4.1, 5.1, 3.915, H_ + 0.80, k, 2, 0.74, sway=0.1); hang_rug(b, 6.0, 6.9, 3.915, H_ + 0.80, k, 1, 0.74, sway=0.1); [pigeon(b, x, 3.9, H_ + 0.80, a, 1.1, c, False, p) for x, a, c, p in ((2.4, 200, 0, 'stand'), (2.75, 30, 1, 'look'), (7.9, 160, 2, 'peck'))]
    b.extras.update(kind='bridge', passage=[x0, x1, zc]); return b


def stone_ramp():
    """Kicker of stone slabs, 4 m long, 1.4 m high, 2.4 m wide: a piece of an old stair bridge with a riding surface of tooled stone, side stones, a
    step at the entrance and masonry with a small arch below. The riding line follows the surface exactly."""
    b = MB('stone_ramp', 34); k = K(34, 'old', age=0.6, size=0.44, course=0.235); L, h, n = 4.0, 1.4, 10; R = (L * L + h * h) / 2 / h; t = math.asin(L / R); P = [(round(-L / 2 + R * math.sin(t * i / n), 4), round(R - R * math.cos(t * i / n), 4)) for i in range(n + 1)]; P[-1] = (L / 2, h); y0, y1 = -1.20, 1.20; T = 0.14; c = 0.025; k.rock = hewn('m34_rock', 35, 0.7, BLOCK, joints=False); m = W.tooled('ramp_top', 34); m.dens = 2.6; ins = sunny(inlay(0.40)); m = sunny(m); g = hewn('m34_edge', 34, 0.30, OLD, vary=0.10, worn=0.0, rough=0.2); S_ = np.concatenate([[0], np.cumsum([math.dist(P[i], P[i + 1]) for i in range(n)])]); zb = lambda z: max(z - T, -0.9); nl = 3
    for i in range(n):
        (a, za), (e, ze) = P[i], P[i + 1]; u, v = S_[i], S_[i + 1]; band = i in (1, n - 1); w_ = y1 - y0 - 2 * c; b.face(((a, y0 + c, za), (e, y0 + c, ze), (e, y1 - c, ze), (a, y1 - c, za)), ins if band else m, ((0, 0), (0, 1), (w_, 1), (w_, 0)) if band else ((u, y0 + c), (v, y0 + c), (v, y1 - c), (u, y1 - c)), 0.0, False, 7)
        r = (i // 2 * 0.37 + 0.11) % 1; ua, ue = (i % 2) * 0.5, (i % 2) * 0.5 + 0.5
        b.face(((a, y0, za - c), (e, y0, ze - c), (e, y0 + c, ze), (a, y0 + c, za)), g, ((ua, 0), (ue, 0), (ue, 0), (ua, 0)), r); b.face(((a, y0, zb(za)), (e, y0, zb(ze)), (e, y0, ze - c), (a, y0, za - c)), g, ((ua, 0), (ue, 0), (ue, 0), (ua, 0)), r)
        b.face(((e, y1, ze - c), (a, y1, za - c), (a, y1 - c, za), (e, y1 - c, ze)), g, None, r)
        if ze > T: b.face(((a, y0 + 0.08, zb(za)), (e, y0 + 0.08, zb(ze)), (e, y0, zb(ze)), (a, y0, zb(za))), g, rnd=r)
    b.quad((-L / 2, y1, -0.9), (-L / 2, y0, -0.9), (-L / 2, y0, -T), (-L / 2, y1, -T), k.wall)
    for q in range(nl): u0, u1 = y1 - (y1 - y0) * q / nl, y1 - (y1 - y0) * (q + 1) / nl; b.slab(-L / 2 - 0.06, -L / 2 + 0.01, u1 + 0.004, u0 - 0.004, -T, -0.004, g, 0.02, 'r'); b.quad((L / 2, u1, h - T), (L / 2, u0, h - T), (L / 2, u0, h), (L / 2, u1, h), g, 0.3 + 0.2 * q)
    xr = L / 2 - 0.07; yw = y0 + 0.07; ax0, ax1 = 1.02, 1.72; zf = lambda x: float(np.interp(x, [q[0] for q in P], [q[1] for q in P])) - T; xs = [q[0] for q in P if q[1] > T - 0.9]
    b.face([(-L / 2, yw, -0.9), (ax0, yw, -0.9), (ax0, yw, zf(ax0))] + [(x, yw, zf(x)) for x in xs[::-1] if x < ax0 - 1e-6], k.wall); b.face([(ax1, yw, -0.9), (xr, yw, -0.9), (xr, yw, zf(xr))] + [(x, yw, zf(x)) for x in xs[::-1] if ax1 + 1e-6 < x < xr] + [(ax1, yw, zf(ax1))], k.wall)
    ar = arch_pts(ax0, ax1, 0.22, 0.35, 8); b.face([(ax0, yw, 0.22)] + [(q[0], yw, q[1]) for q in ar[1:]] + [(ax1, yw, zf(ax1))] + [(x, yw, zf(x)) for x in xs[::-1] if ax0 + 1e-6 < x < ax1 - 1e-6] + [(ax0, yw, zf(ax0))], k.wall); b.quad((ax0, yw, -0.9), (ax1, yw, -0.9), (ax1, yw, 0), (ax0, yw, 0), k.big); b.vouss(ar, 0.13, yw, 0.02, k.trim, 9, 0.02); dk = yw + 0.55; sid = b._sid()
    for q0, q1 in zip([(ax0, 0.0)] + ar, ar + [(ax1, 0.0)]): b.quad((q0[0], dk, q0[1]), (q1[0], dk, q1[1]), (q1[0], yw, q1[1]), (q0[0], yw, q0[1]), k.smooth, smooth=sid)
    b.face([(ax0, dk, 0), (ax1, dk, 0)] + [(q[0], dk, q[1]) for q in ar[::-1]], k.wall); b.quad((ax0, yw, 0), (ax1, yw, 0), (ax1, dk, 0), (ax0, dk, 0), k.flag); b.quad((xr, yw, -0.9), (xr, y1, -0.9), (xr, y1, h - T), (xr, yw, h - T), k.wall); jar(b, 1.36, yw + 0.30, 0, k, 0.46)
    # side stones: they stand 7 cm above the slabs, outside the 2.4 m that are ridden
    for ya, yb in ((y0 - 0.15, y0 + 0.004), (y1 - 0.004, y1 + 0.15)):
        for i in range(n):
            (a, za), (e, ze) = P[i], P[i + 1]; r = (i // 2 * 0.41 + 0.23) % 1; h_ = 0.07; q = 0.022; ta = h_ if i else 0.0; te = h_; ua, ue = (i % 2) * 0.5 + 0.004, (i % 2) * 0.5 + 0.496; U, Ur = ((ua, 0), (ue, 0), (ue, 1), (ua, 1)), ((ue, 0), (ua, 0), (ua, 1), (ue, 1))
            b.face(((a, ya, zb(za)), (e, ya, zb(ze)), (e, ya, ze + te - q), (a, ya, za + ta - q)), g, U, r); b.face(((a, ya, za + ta - q), (e, ya, ze + te - q), (e, ya + q, ze + te), (a, ya + q, za + ta)), g, U, r); b.face(((a, ya + q, za + ta), (e, ya + q, ze + te), (e, yb, ze + te), (a, yb, za + ta)), g, U, r); b.face(((e, yb, ze - 0.02), (a, yb, za - 0.02), (a, yb, za + ta), (e, yb, ze + te)), g, Ur, r)
        b.quad((L / 2, ya, h - T), (L / 2, yb, h - T), (L / 2, yb, h + 0.07), (L / 2, ya, h + 0.07), g, 0.4); KP.post8(b, -L / 2 + 0.02, (ya + yb) / 2 + (-0.05 if ya < 0 else 0.05), [(0.150, -0.9), (0.150, 0.215), (0.172, 0.235), (0.172, 0.275), (0.135, 0.312)], KP.keen(g, 0.4)); KP.knob(b, -L / 2 + 0.02, (ya + yb) / 2 + (-0.05 if ya < 0 else 0.05), 0.300, k.smooth, 1.05, 11)
    for q, z in ((-0.30, 0.0), (0.45, 0.0)): b.blob(q, yw - 0.12, 0.03, 0.17, 0.14, 0.10, k.rock, int(q * 10) + 9, 0.32, 8, 5); H.foliage(b, q + 0.24, yw - 0.08, 0.07, 0.15, k, 14, None)
    for x, y, s_, f in ((-1.75, 1.42, 0.9, 0), (0.35, 1.45, 1.15, 1), (1.65, 1.48, 1.3, 0)):
        clay_pot(b, x, y, 0, k, s_, f, 20, True)
    with BB.own(b, 42):                                                         # the side one sees from the terraces above and in the mirror: masonry up to the side stones, undersides of all that sticks out
        yb = y1 + 0.09; zz = lambda x: float(np.interp(x, [q[0] for q in P], [q[1] for q in P])); b.face([(xr, yb, -0.9), (-L / 2, yb, -0.9), (-L / 2, yb, zz(-L / 2) - 0.02)] + [(x, yb, zz(x) - 0.02) for x, _ in P[1:-1]] + [(xr, yb, zz(xr) - 0.02)], k.wall); b.quad((xr, y1, -0.9), (xr, yb, -0.9), (xr, yb, h - 0.05), (xr, y1, h - 0.05), k.wall); b.quad((-L / 2, yb, -0.9), (-L / 2, y1, -0.9), (-L / 2, y1, -0.02), (-L / 2, yb, -0.02), k.wall)
        BB.foot(b, -L / 2, xr, yw, yb, -0.9); b.quad((xr, y1 + 0.15, h - T), (L / 2, y1 + 0.15, h - T), (L / 2, y0 - 0.15, h - T), (xr, y0 - 0.15, h - T), g, 0.4); b.quad((L / 2, y1 + 0.15, h - T), (xr, y1 + 0.15, h - T), (xr, y1 + 0.15, h), (L / 2, y1 + 0.15, h), g, 0.4)
        for i in range(n):
            (a, za), (e, ze) = P[i], P[i + 1]; b.face(((a, y1 + 0.15, za - 0.02), (e, y1 + 0.15, ze - 0.02), (e, yb, ze - 0.02), (a, yb, za - 0.02)), g, None, 0.4); b.face(((a, y0, zb(za)), (e, y0, zb(ze)), (e, y0 - 0.15, zb(ze)), (a, y0 - 0.15, zb(za))), g, None, 0.4)
    for x in (-1.0, 1.0): b.lathe([(0.10, -0.9), (0.10, 0.28), (0.092, 0.31), (0.075, 0.34), (0.075, zf(x) + T + 0.53), (0.095, zf(x) + T + 0.55)], KP.keen(k.trim, 0.5), 16, x, 1.36, 0); KP.knob(b, x, 1.36, zf(x) + T + 0.55, k.smooth, 0.92, 11)      # guard stones behind the riding line
    ir = KP.keen(k.iron, 0.3); R0, R1 = (-1.0, 1.36, zf(-1.0) + T + 0.40), (1.0, 1.36, zf(1.0) + T + 0.40); s_ = (R1[2] - R0[2]) / 2.0          # hand rail: a round bar from post to post, each end held by a ring and a bracket
    for x, _, z in (R0, R1): b.lathe([(0.072, z - 0.045), (0.094, z - 0.040), (0.094, z + 0.040), (0.072, z + 0.045)], ir, 12, x, 1.36, 0); sd = 1 if x < 0 else -1; b.tube([(x + sd * 0.070, 1.36, z + sd * s_ * 0.07), (x + sd * 0.150, 1.36, z + sd * s_ * 0.15)], 0.031, ir, 8, True)
    b.tube([(-0.90, 1.36, R0[2] + 0.10 * s_), (0.90, 1.36, R1[2] - 0.10 * s_)], 0.020, ir, 6); b.extras = dict(kind='ramp', top=[list(q) for q in P], surf='cobble', width=2.4); return b


# ==================================================================================================== walls
ROWS = (0.46, 0.52, 0.42, 0.55, 0.47, 0.50, 0.44, 0.54, 0.48, 0.45, 0.53, 0.49, 0.50)      # the same courses in every retaining wall: any two stand next to each other


COURSES = -0.17 - np.concatenate([[0], np.cumsum(ROWS)])


def fit(za, zb): return max(z for z in COURSES if z <= za + 0.02), min(z for z in COURSES if z >= zb - 0.02)      # lower and upper bed joint around a height: a plate between them leaves no gap


def boulders(b, L, z1, z0, m, seed, gaps=(), bulge=(0.035, 0.085), size=0.92):
    """Wall of big bossed blocks, each a body of its own: x 0 … L, from z1 down to z0. gaps: (xa, xb, za, zb) left free. The block that sits on
    the joint between two walls is the same in all of them."""
    r = np.random.default_rng(seed); z = z1; j = 0

    def stone(xa, xb, za, zb, tone_, d, le, re_):
        e = 0.045; ya = -d; a, c = xa + (e if le else 0), xb - (e if re_ else 0); f, g = za + e * 0.9, zb - e * 0.7; sid = b._sid(); q = [(a + r.uniform(0, 0.02) * le, ya, f + r.uniform(0, 0.02)), (c - r.uniform(0, 0.02) * re_, ya, f + r.uniform(0, 0.02)), (c - r.uniform(0, 0.02) * re_, ya, g - r.uniform(0, 0.02)), (a + r.uniform(0, 0.02) * le, ya, g - r.uniform(0, 0.02))]; o = [(xa, 0, za), (xb, 0, za), (xb, 0, zb), (xa, 0, zb)]; m0 = ((a + c) / 2 + r.uniform(-0.12, 0.12) * (c - a), ya - (0.012 + 0.030 * r.random()) * (1 if le and re_ else 0), (f + g) / 2 + r.uniform(-0.1, 0.1) * (g - f))
        for i in range(4): k = (i + 1) % 4; b.face((q[i], q[k], m0), m, None, tone_, False, sid)
        for i in range(4):
            if (i == 3 and not le) or (i == 1 and not re_): continue
            k = (i + 1) % 4; b.face((o[i], o[k], q[k], q[i]), m, None, tone_, False, sid)
        if not le: b.quad((xa, 0, za), (xa, ya, za), (xa, ya, zb), (xa, 0, zb), m, tone_)
        if not re_: b.quad((xb, ya, za), (xb, 0, za), (xb, 0, zb), (xb, ya, zb), m, tone_)
    while z > z0 + 0.02:
        za = max(z0, z - ROWS[j % len(ROWS)]); t = float(rand(np.array([j]), seed=77)[0]); d = 0.05 + 0.03 * t; half = 0.34 + 0.16 * t; free = [(0.0, L)]
        for g in gaps:
            if g[2] < z - 0.02 and g[3] > za + 0.02: free = [q for f in free for q in ((f[0], min(f[1], g[0])), (max(f[0], g[1]), f[1])) if q[1] - q[0] > 0.02]
        for f0, f1 in free:
            odd = j % 2; a, c = f0, f1; w0, w1 = (half if odd and f0 == 0.0 else 0), (half if odd and f1 == L else 0)
            if w0 and w1 == 0 and c - a - w0 < 0.30: w0 = c - a
            if w1 and w0 == 0 and c - a - w1 < 0.30: w1 = c - a
            if w0: stone(a, a + w0, za, z, t, d, False, w0 < f1 - f0 or f1 < L); a += w0
            if w1: stone(c - w1, c, za, z, t, d, True, False); c -= w1
            if c - a < 0.05: continue
            n = max(1, int(round((c - a) / (size * (0.85 + 0.3 * r.random()))))); w = 1 + (r.random(n) - 0.5) * 0.7; X = a + np.concatenate([[0], np.cumsum(w)]) / w.sum() * (c - a)
            for i in range(n): stone(X[i], X[i + 1], za, z, r.random(), r.uniform(*bulge), True, True)
        z = za; j += 1


def drain(b, x, z, k, w=0.56, h=0.70):
    """Arched outlet of a drain with a stone lip; → gap for boulders()"""
    xa, xb = x - w / 2 - 0.30, x + w / 2 + 0.30; za, zb = fit(z - 0.18, z + h + 0.24); b.awall(xa, xb, za, zb, -0.03, [(x - w / 2, x + w / 2, z, z + h, w / 2, arch_pts, 0.75)], k.block, 0.75, k.block); b.vouss(arch_pts(x - w / 2, x + w / 2, z + h - w / 2, w / 2, nseg(w)), 0.20, -0.03, 0.05, k.trim, 9, 0.02); dk = BL.setdefault('hole', S.flat('hole', '#2a241d', 0.95, 0.2)); b.quad((x - w / 2, 0.72, z), (x + w / 2, 0.72, z), (x + w / 2, 0.72, z + h), (x - w / 2, 0.72, z + h), dk)
    b.slab(x - w / 2 - 0.06, x + w / 2 + 0.06, -0.30, 0.02, z - 0.13, z, k.trim, 0.025, ''); [b.tube([(x + q, 0.10, z), (x + q, 0.10, z + h - 0.02 - abs(q) * 0.5)], 0.013, k.iron, 4) for q in (-0.14, 0.0, 0.14)]
    for c, f in (((xa, 0, za), True), ((xb, 0, za), False)): b.face([(c[0], 0.0, za), (c[0], -0.03, za), (c[0], -0.03, zb), (c[0], 0.0, zb)], k.block, flip=not f)
    b.quad((xa, -0.03, zb), (xb, -0.03, zb), (xb, 0, zb), (xa, 0, zb), k.block)
    return (xa, xb, za, zb)


def retaining(name, H_, seed, things):
    """Front of the street terrace, 6 m long: top edge z = 0, face y = 0, going down H_ metres. Ends fit any other piece."""
    b = MB(name, seed); k = K(seed, 'old', age=0.65); k.rock = hewn(f'm{seed}_rock', seed, 0.75, OLD, joints=False, vary=0.30); k.rock.bump = 2.2; k.block = ashlar(f'm{seed}_blk', seed + 3, 0.46, 0.27, 0.7, OLD, wear=0.6); n = 7; r = np.random.default_rng(1); w = 1 + (r.random(n) - 0.5) * 0.4; X = np.concatenate([[0], np.cumsum(w)]) / w.sum() * 6.0
    for i in range(n): b.slab(X[i] + (0.004 if i else 0), X[i + 1] - (0.004 if i < n - 1 else 0), -0.13, 0.34, -0.17, 0.0, k.trim, 0.022, '')
    gaps = things(b, k); boulders(b, 6.0, -0.17, -H_, k.rock, seed, gaps); b.quad((0, 0.5, -H_), (0, 0, -H_), (0, 0, -0.17), (0, 0.5, -0.17), k.side); b.quad((6, 0, -H_), (6, 0.5, -H_), (6, 0.5, -0.17), (6, 0, -0.17), k.side); b.extras = dict(kind='retaining', wall=6.0, drop=H_); return b


def retaining_a():
    def f(b, k): g = [drain(b, 4.35, -2.40, k)]; [caper(b, *q) for q in ((1.15, -0.72, 1.25, 1), (2.75, -1.62, 0.9, 2), (5.45, -0.70, 0.8, 3), (0.45, -2.10, 0.8, 4))]; H.foliage(b, 4.02, -0.33, -2.42, 0.13, k, 14, None); return g
    return retaining('retaining_a', 3.0, 41, f)


def niche_wall(b, x, w, z0, h, k, kind):
    """Blind pointed arch in a retaining wall: an old bricked-up cellar with a barred window, or a shelf for the water jars. → gap"""
    rise = w * 0.62; p = pointed_arch(x, x + w, z0 + h - rise, rise, nseg(w)); xa, xb = x - 0.42, x + w + 0.42; zz, zb = fit(z0 - 0.16, z0 + h + 0.40); b.awall(xa, xb, zz, zb, -0.04, [(x, x + w, z0, z0 + h, rise, pointed_arch, 0.5)], k.block, 0.5, k.block); b.vouss(p, 0.32, -0.04, 0.05, k.trim, 13, 0.03); c = x + w / 2
    if kind == 'window': H0 = (c - 0.34, c + 0.34, z0 + 0.75, z0 + 1.62, 0.34, arch_pts, 0.3); b.awall(x, x + w, z0, z0 + h, 0.46, [H0], k.wall, 0.3, k.smooth); lights(b, *H0[:3], z0 + 1.28, 0.70, k, 0.34, arch_pts, rnd=0.05); bars(b, *H0[:3], z0 + 1.50, 0.50, k); b.vouss(arch_pts(c - 0.34, c + 0.34, z0 + 1.28, 0.34, 8), 0.16, 0.46, 0.02, k.trim, 7)
    else: b.awall(x, x + w, z0, z0 + h, 0.46, [], k.wall); jar(b, c - 0.36, 0.20, z0, k, 0.95); jar(b, c + 0.38, 0.22, z0, k, 0.78); jar(b, c + 0.02, 0.05, z0, k, 0.42, handles=False)
    b.slab(x - 0.05, x + w + 0.05, -0.16, 0.46, z0 - 0.14, z0, k.trim, 0.02, '')
    for X, f in ((xa, True), (xb, False)): b.face([(X, 0.0, zz), (X, -0.04, zz), (X, -0.04, zb), (X, 0.0, zb)], k.block, flip=not f)
    b.quad((xa, -0.04, zb), (xb, -0.04, zb), (xb, 0, zb), (xa, 0, zb), k.block); return (xa, xb, zz, zb)


def retaining_b():
    def f(b, k): g = [niche_wall(b, 1.25, 1.75, -3.90, 2.82, k, 'jars'), drain(b, 4.75, -3.34, k, 0.5, 0.62)]; [caper(b, *q) for q in ((4.25, -0.75, 1.35, 5), (0.55, -1.20, 0.9, 6), (5.35, -1.72, 0.8, 7), (3.75, -2.70, 0.9, 8))]; return g
    return retaining('retaining_b', 4.5, 42, f)


def retaining_c():
    def f(b, k): g = [niche_wall(b, 3.45, 1.60, -3.36, 2.30, k, 'window'), drain(b, 1.35, -4.81, k, 0.6, 0.78)]; [caper(b, *q) for q in ((0.95, -0.72, 1.1, 9), (2.35, -1.70, 1.35, 10), (5.55, -3.60, 1.0, 11), (0.45, -2.70, 0.8, 12), (3.20, -4.40, 1.0, 13))]; vine(b, [(2.80, -0.12, -6.0), (2.75, -0.12, -4.2), (2.95, -0.12, -3.0), (2.70, -0.12, -2.2)], k, 130, size=0.12, r0=0.035, seed=14, start=0.12, rib=0.26); return g
    return retaining('retaining_c', 6.0, 43, f)


def garden_wall():
    """Garden wall 6 m long with an arched gate; a bougainvillea hangs over the top (put a pomegranate_tree behind it)."""
    b = MB('garden_wall', 44); k = K(44, 'old', '#4f7d5c', age=0.6); L, h = 6.0, 2.35; g = plank_door(b, 3.05, 0.12, 1.45, 2.20, -0.10, k, paint('#3f7a6a', None, 0.45), arch_pts, None, 0.38, 0.24, wicket=False); x0, x1, zt = 2.62, 4.93, 2.95; b.awall(x0, x1, BASE, zt, -0.10, [g], k.wall, 0.38, k.smooth); block_sides(b, x0, x1, -0.10, 0.42, BASE, zt, k, side=k.wall); b.quad((x0, -0.1, zt), (x1, -0.1, zt), (x1, 0.42, zt), (x0, 0.42, zt), k.smooth); b.cornice(x0, x1, -0.10, zt - 0.05, [(0, 0), (0.05, 0.03), (0.08, 0.09), (0.12, 0.14), (0.12, 0.22), (-0.1, 0.25)], k.trim); b.box(x0 - 0.02, x1 + 0.02, -0.06, 0.42, zt - 0.02, zt + 0.17, k.trim, 'bu'); b.prism([(x0 - 0.02, zt + 0.17), (x1 + 0.02, zt + 0.17), ((x0 + x1) / 2, zt + 0.62)], -0.06, 0.42, k.wall); b.sweep([(x0 - 0.04, zt + 0.15), ((x0 + x1) / 2, zt + 0.63), (x1 + 0.04, zt + 0.15)], [(-0.02, 0), (-0.02, 0.08), (0.06, 0.10), (0.08, 0.0), (0.08, -0.46)], -0.06, k.trim); round_win(b, (x0 + x1) / 2, zt + 0.33, 0.15, -0.06, k, 'star')
    for a, c in ((0.0, x0), (x1, L)):
        b.awall(a, c, BASE, h - 0.10, 0.0, [], k.wall); n = max(1, int(round((c - a) / 0.72)))
        r = np.random.default_rng(int(a * 10) + 5)
        for i in range(n):                                                    # worn cover stones, one of them broken
            u, v = a + (c - a) * i / n, a + (c - a) * (i + 1) / n; d, t, q = r.uniform(-0.016, 0.018), r.uniform(-0.014, 0.014), r.uniform(-0.02, 0.012); v = v - (0.20 if i == n - 2 and a == 0 else 0)
            b.prism([(-0.09 + q, h - 0.12), (0.41 + q, h - 0.12), (0.41 + q, h - 0.05 + d), (0.22, h + 0.055 + d + t), (0.10, h + 0.058 + d - t), (-0.09 + q, h - 0.05 + d)], u + 0.005, v - 0.005, k.trim, 'x')
        m = max(2, int(round((c - a) / 0.66))); zb = -0.30
        for q in range(2):                                                    # two courses of big rough blocks at the foot, standing out unevenly
            h_ = (0.44, 0.36)[q]; E = [a + (c - a) * (i + (0 if i in (0, m) else r.uniform(-0.17, 0.17))) / m for i in range(m + 1)]
            for i in range(m): d = r.uniform(0.02, 0.07); b.bevbox(E[i] + 0.006, E[i + 1] - 0.006, -d, 0.02, zb + 0.006, zb + h_ - 0.006, k.big if (i + q) % 3 else k.trim, 0.026, 'b')
            zb += h_
        for i in range(int((c - a) * 2.2)): u, z = r.uniform(a + 0.2, c - 0.5), r.uniform(0.75, h - 0.5); b.bevbox(u, u + r.uniform(0.24, 0.44), -r.uniform(0.010, 0.030), 0.01, z, z + r.uniform(0.16, 0.26), k.trim if i % 2 else k.smooth, 0.016, 'b')
    b.quad((0, 0.32, BASE), (0, 0, BASE), (0, 0, h - 0.1), (0, 0.32, h - 0.1), k.wall); b.quad((L, 0, BASE), (L, 0.32, BASE), (L, 0.32, h - 0.1), (L, 0, h - 0.1), k.wall); lantern(b, 2.86, -0.10, 2.35, k, 0.9); b.box(-0.0, x0, -0.05, 0, BASE, -0.30, k.big, 'blr'); b.box(x1, L, -0.05, 0, BASE, -0.30, k.big, 'blr'); caper(b, 5.45, h - 0.10, 0.75, 46); [G.tuft(b, x, 0.12, h + 0.02, k, 1.1, 8, 60 + i) for i, x in enumerate((0.45, 1.93, 5.55))]
    vine(b, [(1.95, 0.35, 1.8), (1.75, 0.10, 2.5), (1.15, -0.10, 2.35), (0.95, -0.14, 1.55)], k, 170, size=0.10, r0=0.03, seed=15, mats=BOUG, share=(0.45, 0.30, 0.25), rib=0.36, mm=BMASS); clay_pot(b, 5.45, -0.30, 0, k, 1.25, 0); jar(b, 2.30, -0.34, 0, k, 0.9)
    b.extras = dict(kind='wall', wall=L, door=3.78, light=True); return b


def stair_wall():
    """Wall beside a flight of steps: 6 m long, its top goes down in six steps of 0.42 m to the right (slope of the game's stairs, 0.16 : 0.38)."""
    b = MB('stair_wall', 45); k = K(45, 'honey', age=0.55); n = 6; dz = 0.42; h = 1.05; t = 0.34
    for i in range(n):
        a, c, z = float(i), float(i + 1), h - dz * i; b.awall(a, c, z - 6.0, z - 0.12, 0.0, [], k.wall); b.quad((c, 0, z - dz - 0.12), (c, t, z - dz - 0.12), (c, t, z - 0.12), (c, 0, z - 0.12), k.wall); b.slab(a + 0.10, c + 0.05, -0.07, t + 0.05, z - 0.12, z, k.trim, 0.025, ''); b.slab(a - 0.0, a + 0.24, -0.05, t + 0.03, z - 0.55, z + 0.10, k.trim, 0.02, 'u'); b.lathe([(0.065, 0), (0.10, 0.09), (0.085, 0.17), (0.0, 0.25)], k.smooth, 7, a + 0.12, t / 2, z + 0.10)
        b.sweep([(a + 0.34, z - 0.62), (a + 0.34, z - 0.24), (c - 0.10, z - 0.24), (c - 0.10, z - 0.62)], [(-0.02, 0), (-0.02, 0.012), (0.012, 0.018), (0.03, 0)], 0.0, k.trim, closed=True); b.face([(a + 0.36, -0.004, z - 0.60), (c - 0.12, -0.004, z - 0.60), (c - 0.12, -0.004, z - 0.26), (a + 0.36, -0.004, z - 0.26)], k.carve(('star', 'vine', 'palm')[i % 3], 0.34), ((0, 0), (0.52, 0), (0.52, 1), (0, 1)), 0.0)
    b.quad((0, t, h - 6), (0, 0, h - 6), (0, 0, h - 0.12), (0, t, h - 0.12), k.wall); caper(b, 2.55, h - dz * 2 - 0.80, 0.9, 16); caper(b, 4.70, h - dz * 4 - 0.75, 0.75, 17); clay_pot(b, 3.60, t / 2, h - dz * 3, k, 0.9, 0); tin_pot(b, 0.70, t / 2, h, k, 3, 0.85, 1); cat(b, 5.55, t / 2, h - dz * 5, -80); b.extras = dict(kind='wall', wall=6.0, slope=-0.42, light=True); return b


BUILD = {'house_twin': house_twin, 'house_stair': house_stair, 'house_terrace': house_terrace, 'house_iwan': house_iwan, 'school': school, 'shops': shops, 'house_blue': house_blue, 'pigeon_house': pigeon_house, 'house_round': house_round, 'house_tall': house_tall, 'terrace_8': terrace_8, 'terrace_12': terrace_12, 'arch_bridge_10': arch_bridge_10, 'stone_ramp': stone_ramp}
SIZE = {'stone_ramp': (2048, 896), 'house_terrace': (1024, 2048), 'house_iwan': (1024, 2048), 'house_tall': (1024, 2048), 'terrace_8': (1024, 1792), 'school': (2048, 1024), 'shops': (2048, 1024), 'terrace_12': (2048, 1024), 'arch_bridge_10': (2048, 768)}
SETS = {'garden': ((1024, 1408), {**GR.TREES, **{n: (lambda n: lambda: GR.leaves(n, MODELS['terrace_8']))(n) for n in GR.LEAVES}, **{n + '_leaf': (lambda n: lambda: GR.climber(n, MODELS[n]))(n) for n in KP.CLIMBERS}}), 'goods': ((1024, 1792), {n: G.PROPS[n] for n in ('clay_jars', 'jar_tall', 'jar_jug', 'jar_wide', 'jar_lying', 'jar_pair', 'carpet_rail', 'copper_stand', 'tea_table', 'donkey', 'hanging_lamps', 'lamp_string', 'washing_cross')}),
        'yard': ((1024, 1024), {'garden_wall': garden_wall, 'stair_wall': stair_wall, 'stone_fountain': G.PROPS['stone_fountain']}), 'low': ((2048, 1024), LOW.MODELS), 'side_roofs': (SR.SIZE, SR.make('mardin'))}
BUILD = {n: BB.standing(f, BASE if n not in ('terrace_8', 'terrace_12') else -10.0, FRONT if n.startswith(('terrace', 'arch')) else 0.0) if n != 'stone_ramp' else f for n, f in BUILD.items()}
BUILD = {n: (lambda f: lambda *a, **k: KP.leafy(f(*a, **k)))(f) for n, f in BUILD.items()}      # vines, capers and flower pots are seen from both ends of the street
MODELS = {**BUILD, **{n: f for _, q in SETS.values() for n, f in q.items()}}




# ==================================================================================================== command line
def VIS(m, cams, sc=None, step=0.10, parts=None, **kw): return visibility(m, cams, sc, step, parts, **kw)


BK.visibility = VIS                                                    # finer test: here small bits of wall look out between frames and rosettes


def weight(d):
    """Detail per triangle: as many pixels as the camera of the game really shows it with (kit_mardin_need.py), a little more for carved and woven work."""
    w = np.clip(need(d), 0.08, 4.0) ** 0.8; dens = np.array([getattr(x, 'dens', 1.0) for x in d.mats])[d.mat]; w = w * np.clip(dens, 0.8, 1.7) ** 0.45; big = np.bincount(d.poly, d.area)[d.poly] > 0.8; Z = d.V[d.tri][:, :, 2].mean(1); side = (np.abs(d.fn[:, 0]) > 0.8) & big; ridden = d.extras.get('kind') in ('roof', 'bridge')
    w = np.where(side, np.minimum(w, np.where(Z < -0.05, 0.85, 1.5) if ridden else 1.7), np.where((d.fn[:, 2] > 0.8) & big, np.minimum(w, 1.7), w)); w = np.where(side, w / 0.62, w)      # large plain faces must not eat the picture of the small things beside the rider
    w = np.minimum(w, np.array([getattr(x, 'cap', 9.0) for x in d.mats])[d.mat]); floor = np.array([getattr(x, 'floor', False) for x in d.mats])[d.mat]; return np.where(floor, 0.42, w)


def ALL(m, vis, sc, parts, min_vis, _f=BK.really_seen):
    """weight() alone decides about the pixels: whatever is seen at all counts as seen well."""
    v = _f(m, vis, sc, parts, min_vis); return np.where(v > min_vis, np.maximum(v, 0.6), v) if ALL.on else v


ALL.on = False; BK.really_seen = ALL; SL.hook(weight)


def switch(on):
    """Our own weights, light nets below fine pictures (kit_mardin_slim.py)."""
    ALL.on = SL.S.on = on; KP.HULL.on = on


def calm(rgba):
    """The paint mask without its fine noise, which would cost a third of the file and nobody sees."""
    from scipy.ndimage import uniform_filter
    p = 1 - rgba[..., 3]; on = (p > 0.04).astype(np.float32); q = np.where(on > 0, uniform_filter(p * on, 9) / np.maximum(uniform_filter(on, 9), 1e-3), 0); out = rgba.copy(); out[..., 3] = 1 - np.round(q * 16) / 16; return out


def save_cache(folder, ms):
    """Finished bakes as small files (without their materials)."""
    os.makedirs(folder, exist_ok=True)
    for m in ms: q = {n: getattr(m, n, None) for n in ('name', 'V', 'tri', 'uvt', 'at', 'rgba', 'cut', 'dens', 'extras', 'anim')}; q['box'] = getattr(m, 'box', (m.V.min(0), m.V.max(0))); q['atlas'] = getattr(m, 'atlas', m.name); pickle.dump(q, open(os.path.join(folder, m.name + '.pkl'), 'wb'), 4)


def load_cache(folder, names=None):
    """Finished bakes back from their files, in the order of MODELS."""
    out = []
    for n in names or [n for n in MODELS if os.path.exists(os.path.join(folder, n + '.pkl'))]: m = type('Baked', (), {})(); m.__dict__.update(pickle.load(open(os.path.join(folder, n + '.pkl'), 'rb'))); out.append(m)
    return out


# Width, height, depth and left end that the rows of houses along the street go by: as they were when the trails were laid out, whatever small thing sticks out further today
SPAN = {'house_twin': (7.57, 10.3, 7.21, -0.68), 'house_stair': (8.74, 10.25, 8.09, -0.68), 'copper_stand': (2.85, 1.98, 1.1, -1.42), 'tea_table': (2.09, 0.64, 1.81, -1.05), 'donkey': (1.83, 1.75, 0.63, -1.05), 'hanging_lamps': (2.33, 2.5, 0.69, -1.17), 'lamp_string': (6.5, 3.2, 0.5, -3.25), 'house_terrace': (10.09, 11.51, 8.86, -0.68), 'house_iwan': (10.06, 10.85, 9.09, -0.77), 'school': (15.62, 11.82, 9.59, -0.71), 'shops': (12.9, 6.85, 7.99, -0.66), 'house_blue': (7.23, 12.7, 8.17, -0.94), 'pigeon_house': (6.54, 10.31, 7.01, -0.5), 'house_round': (8.17, 11.95, 7.61, -0.68), 'house_tall': (8.71, 14.13, 8.7, -0.77), 'terrace_8': (8.94, 4.5, 7.68, -0.68), 'terrace_12': (12.94, 4.45, 7.45, -0.68), 'arch_bridge_10': (10.9, 6.48, 6.14, -0.64), 'stone_ramp': (4.14, 1.51, 3.17, -2.12), 'clay_jars': (3, 1.25, 1.18, -1.73), 'carpet_rail': (4.58, 1.5, 0.67, -2.48), 'garden_wall': (6, 3.67, 1.06, 0), 'stair_wall': (6.05, 1.58, 0.69, 0), 'stone_fountain': (2.48, 3.74, 1.35, -1.24)}


def main():
    a = argparse.ArgumentParser(); a.add_argument('names', nargs='*'); a.add_argument('--draft', action='store_true'); a.add_argument('--sheet'); a.add_argument('--cache'); a.add_argument('--pack', action='store_true'); a.add_argument('--solo', action='store_true', help='bake members of a set alone (modelling)'); a.add_argument('--quality', type=int, default=74); a.add_argument('--tint', default='#ffffff'); a.add_argument('--out', default=os.path.join(ROOT, 'assets/models/kit_mardin.glb')); q = a.parse_args(); done = []; o = dict(n_sun=6, n_sky=8) if q.draft else dict(n_sun=10, n_sky=18); d = 2 if q.draft else 1; jobs = []
    for n in q.names or [*BUILD, *SETS]:                                      # a member of a set stands for its whole set
        j = n if n in BUILD or n in SETS or q.solo else next(s for s, (_, m) in SETS.items() if n in m)
        if j not in jobs: jobs.append(j)
    for n in jobs if not q.pack else ():
        t = time.time()
        if n == 'garden': (W, H_), _ = SETS[n]; r = GR.bake_trees(LOOK, W // d, H_ // d, MODELS['terrace_8'], {n: MODELS[n] for n in KP.CLIMBERS}, **o); [setattr(m, 'atlas', 'mardin_garden') for m in r]
        elif n == 'side_roofs': r = SR.bake_pair('mardin', LOOK, q.draft)
        elif n in SETS: (W, H_), fs = SETS[n]; switch(True); KP.CUT.on = True; ms = [f().mesh() for f in fs.values()]; print(n, 'modelled', {m.name: len(m.tri) for m in ms}, flush=True); low = dict(cams=np.concatenate([LOW.eyes(), LOW.eyes(True)])) if n == 'low' else {}; EXTRA.update({m.name: LOW.eyes(m.name.endswith('_f')) for m in ms if not len(eyes_of(m.name))} if n == 'low' else {}); r = bake_many(ms, LOOK, W // d, H_ // d, weight=weight, low=1.0, **low, **o); switch(False); [setattr(m, 'atlas', 'mardin_' + n) for m in r]
        else: W, H_ = SIZE.get(n, (1024, 1024)); switch(True); KP.CUT.on = True; m = MODELS[n](); ex = GR.shade_of(m); m = m.mesh(); print(n, 'modelled', len(m.tri), 'tris', flush=True); r = [bake(m, LOOK, W // d, H_ // d, weight=weight, low=1.0, extra=ex, **o)]; switch(False); r[0].atlas = 'mardin_' + n
        print(n, round(time.time() - t), 's', {m.name: len(m.tri) for m in r}, flush=True); done += r
        if q.cache: save_cache(q.cache, r)
        if q.sheet: [show([m], os.path.join(q.sheet, m.name + '.png'), places=[(0, 0, 0, 0, False, lin(q.tint) ** (1 / 2.2))], bg='#c9d3dc') for m in r]
    if q.pack: done = load_cache(q.cache)
    for i in {id(m.rgba): m.rgba for m in done if not m.cut}.values(): i[...] = calm(i)
    for m in done:
        if m.name in SPAN: w, h, dp, x0 = SPAN[m.name]; m.box = (np.array([x0, 0.0, 0.0]), np.array([x0 + w, dp, h]))
        if m.name == 'clay_jars': m.anim = None          # (its few blades of grass stand still: only so the page draws the jars together with the other goods)
    if q.pack: save_kit(q.out, done, q.quality)
    elif not q.cache and not q.draft and not q.names: save_kit(q.out, done, q.quality)


if __name__ == '__main__': main()
