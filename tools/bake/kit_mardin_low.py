"""The lower quarter of Mardin and Midyat: five houses made to be looked down on from the street above them. Unturned: x runs with the street, the street lies at y = D, the valley at y = 0. What counts are the roofs:
half-round domes, terraces with beds, carpets and washing, doves and their loft, courts with a basin, fruit that dries in the sun. z = 0 is the paving of the lane before the
house, which falls with the street: doors stand in the middle, walls go 2.6 m deeper. Every house has a twin for afar (name + '_f', about 200 triangles) in the same picture:
mardin.js draws that one from 42 m on and in the rows further down, where a box with photographs had flat domes."""
import math
import numpy as np
import kit_mardin_life as LF
import kit_mardin_parts as KP
import surf as S
from kit_mardin_parts import BL, K, MB, arch_pts, clay_pot, cushion, hang_rug, kilim, quoins, roof_bed, stairs, tank, tin_pot
from kit_mardin_life import jar, pigeon

D, BASE = 8.4, -2.6


class H:
    """A house near (every thing modelled) or far (the same shapes, few faces)."""
    def __init__(s, name, seed, tone, far, **kw): s.far = far; s.b = MB(name + ('_f' if far else ''), seed); s.k = K(seed, tone, **kw); s.seed = seed

    def side(s, at, L, z0, z1, op=(), m=None):
        """A wall; op: openings (kind, x, z, width, height[, colour])."""
        b, k = s.b, s.k; m = m or k.wall
        with b.at(**at):
            if s.far:
                b.quad((0, 0, z0), (L, 0, z0), (L, 0, z1), (0, 0, z1), m)
                for o in op:
                    t, x, z, w, h = o[:5]; c = KP.paint(o[5], None, .45) if len(o) > 5 and o[5][0] == '#' else BL.setdefault('farglass', S.flat('farglass', '#3b3029', .4)); r = min(w / 2, h * .4); p = [(x, z), (x + w, z)] + (arch_pts(x, x + w, z + h - r, r, 3)[::-1] if t != 'flat' else [(x + w, z + h), (x, z + h)]); b.face([(u, -.015, v) for u, v in p], c)
                return
            hs = []
            for o in op:
                t, x, z, w, h = o[:5]
                if t == 'win': hs.append(KP.arched(b, x, z, w, h, 0, k, arch_pts, ring=None, grille=False, open_shut=k.shut if len(o) > 5 else None)); b.vouss(arch_pts(x, x + w, z + h - w / 2, w / 2, 8), .22, 0, .006, k.trim)
                elif t == 'twin': hs.append(KP.twin(b, x, z, w, h, 0, k, arch_pts, frame='rope', fw=.12, hooded=False))
                elif t == 'door': hs.append(KP.plank_door(b, x, z, w, h, 0, k, KP.paint(o[5], None, .45), wicket=False))
                elif t == 'arch': hs.append((x, x + w, z, z + h, w / 2, arch_pts, .45)); b.vouss(arch_pts(x, x + w, z + h - w / 2, w / 2, 8), .24, 0, .006, k.trim); b.quad((x, .45, z), (x + w, .45, z), (x + w, .45, z + h), (x, .45, z + h), BL.setdefault('deepshade', S.flat('deepshade', '#4a3a2c', .95, dirt=0)))
            b.awall(0, L, z0, z1, 0, hs, m, .30, k.smooth)

    def block(s, x0, x1, y0, y1, z1, z0=BASE, st=(), le=(), ri=(), va=(), roof=None, rim='rblf', rh=.30, crown=True, path=(), wet=(), patches=()):
        """Four walls and a flat roof with a low wall round it. st, le, ri, va: openings to the street, to the rider (left), away from him, to the valley; x of each from the left as one stands before that wall."""
        b, k = s.b, s.k; up = rh if s.far else 0; s.side(dict(x=x1, y=y1, rot=180), x1 - x0, z0, z1 + up, st); s.side(dict(x=x0, y=y1, rot=-90), y1 - y0, z0, z1 + up, le); s.side(dict(x=x1, y=y0, rot=90), y1 - y0, z0, z1 + up, ri, k.side); s.side(dict(x=x0, y=y0), x1 - x0, z0, z1 + up, va, k.side)
        b.quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), LF.roofing(f'lr{s.seed}_{int(x0 * 10)}_{int(z1 * 10)}', s.seed + int(x0 * 3), roof or 'lime', (x0, x1, y0, y1), patches, wet, path))
        r = np.random.default_rng(s.seed + int(z1 * 10)); t = .22
        for q in rim:
            m, L = {'r': (dict(x=x1, y=y0, rot=90), y1 - y0), 'b': (dict(x=x1, y=y1, rot=180), x1 - x0), 'l': (dict(x=x0, y=y1, rot=-90), y1 - y0), 'f': (dict(x=x0, y=y0), x1 - x0)}[q]
            with b.at(z=z1, **m):
                if s.far: b.quad((0, 0, rh), (L, 0, rh), (L, t, rh), (0, t, rh), k.trim); b.quad((L, t, 0), (0, t, 0), (0, t, rh), (L, t, rh), k.side); continue
                b.box(0, L, 0, t, 0, rh - .07, k.side, 'u'); n = max(2, int(round(L / .92)))
                for i in range(n): a, c = L * i / n, L * (i + 1) / n; d, u = r.uniform(-.010, .012), r.uniform(-.012, .012); b.slab(a + .004, c - .004, -.05 + u, t + .045 + u, rh - .07, rh + d, k.trim, .022, '')
        if crown and not s.far:
            with b.at(x=x1, y=y1, rot=180): KP.crown(b, 0, x1 - x0, 0, z1 - .34, k, 'scale', .20, .14, left=True, right=True)

    def dome(s, x, y, z, r, drum=.30, slices=0, windows=0, h=None):
        b, k = s.b, s.k; h = h or r * .96
        if not s.far: LF.dome(b, x, y, z, r, k, h, 18, drum=drum, slices=slices, lights_=windows); return
        m = LF.dome_stone(k, x, y, z + drum + .02, r, h, k.seed); n = 14 if r > 1 else 9; b.lathe([(r * 1.08, 0), (r * 1.08, drum)], k.trim, n, x, y, z); b.lathe([(r * 1.08, drum)] + [(r * math.cos(t), drum + .02 + h * math.sin(t)) for t in ((.33, .68, 1.06) if r > 1 else (.48, .98))] + [(0, drum + h + .02)], m, n, x, y, z)

    def tub(s, x, y, z, m): s.cube(x - .34, x + .34, y - .28, y + .28, z, z + .54, s.k.beam); s.b.lathe([(0, .5), (.47, .52), (.47, 1.24), (.2, 1.42), (0, 1.43)], m, 7, x, y, z)          # water tank on its stand

    def cube(s, x0, x1, y0, y1, z0, z1, m, top=None): b = s.b; b.box(x0, x1, y0, y1, z0, z1, m, 'bu' if top else 'b'); top and b.quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), top)

    def bed(s, x, y, z, seed=0, rot=0):
        if not s.far: roof_bed(s.b, x, y, z, s.k, seed, rot=rot); return
        with s.b.at(x=x, y=y, z=z, rot=rot): s.cube(-.95, .95, -.67, .67, .38, .64, s.k.beam, kilim(seed))

    def rug(s, x, y, z, w, d, seed, rot=0):
        with s.b.at(x=x, y=y, z=z, rot=rot): s.b.quad((-w / 2, -d / 2, .012), (w / 2, -d / 2, .012), (w / 2, d / 2, .012), (-w / 2, d / 2, .012), kilim(seed))

    def head(s, x0, x1, y0, y1, z, h, side='l', dome_=False, color='#3f86a5'):
        """The little house where the stairs come up."""
        if not s.far: LF.stairhead(s.b, x0, x1, y0, y1, z, h, s.k, side, dome_, color); return
        b, k = s.b, s.k; s.cube(x0, x1, y0, y1, z, z + h, k.side, k.trim); m = {'l': (dict(x=x0, y=y1, rot=-90), y1 - y0), 'b': (dict(x=x1, y=y1, rot=180), x1 - x0), 'f': (dict(x=x0, y=y0), x1 - x0), 'r': (dict(x=x1, y=y0, rot=90), y1 - y0)}[side]
        with b.at(z=z, **m[0]): a = m[1] / 2 - .4; b.quad((a, -.015, 0), (a + .8, -.015, 0), (a + .8, -.015, 1.78), (a, -.015, 1.78), KP.paint(color, None, .45))
        if dome_: s.dome((x0 + x1) / 2, (y0 + y1) / 2, z + h, min(x1 - x0, y1 - y0) * .46, .12)

    def wash(s, p, q, z, seed=0):
        """Washing between two poles, folded by the wind; seen from the street it hangs across the view."""
        if not s.far:
            LF.sheets(s.b, p, q, z, s.k, seed, .0); return
        b = s.b; p, q = np.asarray(p, float), np.asarray(q, float); L = math.dist(p, q); d = (q - p) / L; t = .15
        for i, (w, h, c) in enumerate(((1.3, 1.2, '#efeade'), (.6, .75, '#b9c8d6'), (1.1, 1.05, '#e9dfc8'), (1.2, 1.1, '#c9a27c'))):
            if t + w > L: break
            a, c_ = p + d * t, p + d * (t + w); m = BL.setdefault('fw' + c, S.flat('fw' + c, c, .9, dirt=.1)); P = [(*a, z - h), (*c_, z - h), (*c_, z), (*a, z)]; b.quad(*P, m); b.quad(*P[::-1], m); t += w + .12

    def doves(s, P):
        if s.far: return
        for x, y, z, rot, white in P: pigeon(s.b, x, y, z, rot, 1.0, white)

    def jars(s, P):
        for i, (x, y, z, h, c) in enumerate(P):
            if s.far: h > .85 and s.b.lathe([(h * .22, 0), (h * .33, h * .5), (0, h * .98)], KP.clay(c), 5, x, y, z)
            else: jar(s.b, x, y, z, s.k, h, None, True, c, 0, 40 + 70 * i, True, ('kup', 'genis')[i % 2], [], i)

    def pots(s, P):
        for i, (x, y, z, q, f) in enumerate(P):
            if s.far: q > 1.12 and s.b.lathe([(.18 * q, 0), (.30 * q, .5 * q), (0, .85 * q)], KP.leafmass('lowgreen', ('#4f7a35', '#6d9444', '#3f6630', '#86a94f'), .06, 5), 5, x, y, z)
            elif i % 2: tin_pot(s.b, x, y, z, s.k, i, q, f)
            else: clay_pot(s.b, x, y, z, s.k, q, f)

    def dry(s, x, y, z, w, d, kind, rot=0, seed=0):
        if not s.far: LF.drying(s.b, x, y, z, w, d, kind, s.k, rot, seed); return
        with s.b.at(x=x, y=y, z=z, rot=rot): w, d = w * .84, d * .82; s.b.quad((-w / 2, -d / 2, .03), (w / 2, -d / 2, .03), (w / 2, d / 2, .03), (-w / 2, d / 2, .03), LF.heap(kind))

    def done(s, w, h): b = s.b; b.extras = dict(kind='prop' if s.far else 'quarter', wall=w, ridge=round(h, 2)); b.anim = [(0., 0., 0.)] * len(b.anim) if hasattr(b, 'anim') else None; return b


# ==================================================================================================== the five houses
def domes(far=False):
    """Old bath: two great domes, one folded, one with small windows, a little one beside them, doves on the edge."""
    o = H('low_domes', 601, 'honey', far, age=.6); w, h = 8.6, 3.4; b, k = o.b, o.k
    o.block(0, w, 0, D, h, st=(('win', 1.15, .75, .85, 1.5), ('door', 3.5, -.45, 1.5, 2.6, '#5d7f8c'), ('win', 6.6, 1.15, .85, 1.5)), le=(('win', 1.5, 1.2, .8, 1.4), ('win', 4.6, 1.2, .8, 1.4)), va=o.far and (('win', 1.6, 1.1, .85, 1.5), ('win', 5.8, 1.1, .85, 1.5)) or (), roof='lime', path=((1, 7.4, 7.6, 7.2, .4),), wet=((4.4, 4.0, 4.4, 8.3, .3),), patches=((6.6, 8.0, 5.2, 6.6, .7),))
    o.dome(2.55, 3.2, h, 1.95, .42, 0 if far else 14); o.dome(6.35, 2.55, h, 1.45, .62, windows=0 if far else 8); o.dome(6.55, 5.75, h, .82, .22)
    o.rug(3.0, 6.75, h, 1.9, 1.2, 2, 4); o.jars(((.75, 7.45, h, .95, '#b97a52'), (1.35, 7.75, h, .62, '#d0a67a'))); o.pots(((7.95, 7.8, h, 1.15, 0), (7.45, 7.9, h, 1.0, 1)))
    if not far: cushion(b, 2.35, 7.15, h + .012, .5, .42, .16, KP.fabric(1), 8); cushion(b, 3.05, 7.2, h + .012, .5, .42, .16, KP.fabric(3), -6)
    o.doves(((4.45, 8.28, h + .31, 200, True), (4.8, 8.30, h + .31, 150, False), (5.25, 8.27, h + .31, 100, True), (.12, 5.2, h + .31, 80, True), (4.3, 4.9, h, 240, False), (4.75, 5.3, h, 20, True)))
    return o.done(w, h + 1.2)


def terrace(far=False):
    """House in two steps: before the upper rooms a terrace with bed, carpet, tea and flowers."""
    o = H('low_terrace', 602, 'honey', far, door='#4f7f6a', shut='#4f7f6a', age=.5); w, h0, h1 = 9.6, 2.9, 5.9; b, k = o.b, o.k; m = 5.2
    o.block(0, m, 0, D, h0, st=(('door', .3, -.45, 1.4, 2.5, '#8a4f35'), ('win', 3.0, .95, .85, 1.4)), le=(('win', 2.0, 1.0, .8, 1.4),), roof='slabs', rim='lbf', rh=.62, path=((.8, 4.6, 4.9, 4.4, .5),))
    o.block(m, w, 0, D, h1, st=(('win', 1.7, .55, .85, 1.45), ('twin', 1.25, h0 + .55, 1.8, 1.8)), va=o.far and (('win', .9, h0 + .6, .85, 1.5), ('win', 2.6, h0 + .6, .85, 1.5)) or (), le=(('win', 1.0, h0 + .75, .85, 1.55, 's'), ('door', 3.55, h0 + .04, 1.1, 2.25, '#3f7f9c'), ('win', 5.9, h0 + .75, .85, 1.55, 's')), roof='lime', rh=.34, patches=((m + 1, m + 2.4, 5.0, 6.2, -.6),))
    o.dome(m + 2.1, 2.6, h1, 1.25, .34); o.bed(1.55, 2.1, h0, 1, 0); o.rug(3.1, 5.9, h0, 2.5, 1.7, 5, 90)
    if far: o.cube(2.75, 3.45, 5.55, 6.25, h0 + .05, h0 + .36, k.beam)
    else:
        for i, (x, y, r) in enumerate(((2.25, 5.3, 80), (2.3, 6.4, 100), (3.95, 5.9, 90))): cushion(b, x, y, h0 + .012, .62, .5, .15, KP.fabric(i * 2 + 1), r)
        b.lathe([(.10, 0), (.05, .05), (.05, .24), (.10, .28)], k.brass, 8, 3.1, 5.9, h0); KP.tray(b, 3.1, 5.9, h0 + .29, .36, k, k.brass, tilt=0); KP.ewer(b, 3.15, 5.95, h0 + .31, k, .7, rot=150)
        with b.at(x=0, y=D, rot=-90): hang_rug(b, 4.7, 5.6, .10, h0 + .64, k, 4, .9)
    o.pots(((.55, 7.8, h0, 1.25, 1), (1.05, 7.95, h0, 1.0, 0), (4.75, 7.9, h0, 1.2, 0), (4.8, .5, h0, 1.1, 2), (4.85, 1.0, h0, .95, 1))); o.jars(((.6, .6, h0, 1.0, '#b97a52'), (m + .6, 7.6, h1, .8, '#a2603f')))
    if far: o.tub(m + 3.3, 5.7, h1, k.white)
    else: tank(b, m + 3.3, 5.7, h1, k); LF.aerial(b, m + 3.9, .7, h1, k, 1.9, 15)
    o.doves(((5.0, 8.26, h0 + .63, 170, True), (3.3, 8.26, h0 + .63, 30, False), (m + .11, 4.0, h1 + .35, 90, True))); return o.done(w, h1 - .4)


def court(far=False):
    """Three wings round a court with an eight-sided basin; arches on the shady side, a wall with a gate to the lane."""
    o = H('low_court', 603, 'honey', far, door='#7b4a34', shut='#6f8a5e', age=.55); w, h = 10.4, 3.6; b, k = o.b, o.k; x0, x1, y0, c = 2.9, 7.7, 2.7, .35
    o.block(0, x0, 0, D, h - .5, st=(('win', 1.0, 1.3, .85, 1.4),), le=(('win', 1.6, 1.2, .8, 1.4), ('win', 4.9, 1.2, .8, 1.4)), ri=(('win', 3.4, 1.05, .8, 1.5, 's'), ('win', 5.9, 1.05, .8, 1.5, 's')), roof='lime', path=((1.4, .8, 1.4, 7.8, .4),))
    o.block(x1, w, 0, D, h + .3, st=(('win', .9, .8, .85, 1.5),), le=(('win', .9, 1.15, .8, 1.5, 's'), ('door', 2.35, c + .05, 1.2, 2.2, '#4a7f96'), ('win', 4.3, 1.15, .8, 1.5, 's')), roof='cement', wet=((9.0, 2.0, 9.0, 8.2, .3),))
    o.block(x0, x1, 0, y0, h + .5, st=(('arch', .35, c, 1.15, 2.4), ('arch', 1.82, c, 1.15, 2.4), ('arch', 3.29, c, 1.15, 2.4)), roof='lime', rim='bf', crown=True)
    b.quad((x0, y0, c), (x1, y0, c), (x1, D - .3, c), (x0, D - .3, c), LF.roofing('lcourt', 77, 'slabs', (x0, x1, y0, D - .3), (), ((5.3, 5.4, 5.3, 8.0, .5),), ((5.3, 3.0, 5.3, 8.0, .6),), .7))
    CW = 1.95; o.side(dict(x=x1, y=D, rot=180), x1 - x0, BASE, c + CW, (('door', 1.65, -.35, 1.5, 2.3, '#7b4a34'),)); b.quad((x0, D - .3, c), (x1, D - .3, c), (x1, D - .3, c + CW), (x0, D - .3, c + CW), k.wall)
    if far: b.quad((x0, D - .3, c + CW), (x1, D - .3, c + CW), (x1, D, c + CW), (x0, D, c + CW), k.trim)
    else: LF.coping(b, x0, x1, D - .35, D + .05, c + CW - .05, c + CW + .05, k)
    water = BL.setdefault('basin', S.flat('basin', '#5f97a0', .08, dirt=0)); n = 8; P = [(5.3 + .98 * math.cos(t), 5.45 + .98 * math.sin(t)) for t in np.arange(n) * 2 * math.pi / n + math.pi / 8]; q = [(5.3 + (x - 5.3) * .80, 5.45 + (y - 5.45) * .80) for x, y in P]
    for i in range(n): j = (i + 1) % n; b.quad((*P[i], c), (*P[j], c), (*P[j], c + .46), (*P[i], c + .46), k.smooth); b.quad((*P[i], c + .46), (*P[j], c + .46), (*q[j], c + .46), (*q[i], c + .46), k.trim); b.quad((*q[j], c + .30), (*q[i], c + .30), (*q[i], c + .46), (*q[j], c + .46), k.smooth)
    b.face([(*p, c + .32) for p in q], water)
    if not far: b.lathe([(.16, 0), (.10, .10), (.07, .42), (.26, .56), (.28, .62), (0, .56)], k.smooth, 10, 5.3, 5.45, c + .30); cushion(b, 3.35, 3.9, c + .40, .62, 1.8, .14, KP.fabric(2)); b.box(3.0, 3.70, 2.95, 4.85, c, c + .40, k.beam, 'b')
    else: o.cube(3.0, 3.70, 2.95, 4.85, c, c + .50, k.beam, KP.fabric(2))
    o.jars(((7.2, 3.15, c, 1.05, '#b97a52'), (6.75, 3.05, c, .7, '#a2603f'))); o.pots(((3.4, 7.7, c, 1.4, 1), (3.95, 7.75, c, 1.15, 0), (7.25, 7.7, c, 1.4, 0), (4.05, 5.1, c, 1.1, 2), (6.55, 5.9, c, 1.1, 1)))
    o.bed(1.45, 5.6, h - .5, 3, 90); None if far else o.wash((9.35, 1.0), (8.9, 4.6), h + .3 + 1.75, 1); o.head(8.5, 10.1, 5.9, 7.7, h + .3, 1.95, 'l', True, '#7a9a72'); o.doves(((4.2, D - .16, c + CW + .06, 120, True), (6.9, D - .16, c + CW + .06, 60, False), (3.02, 2.0, h - .19, 60, True))); return o.done(w, h + .3)


def loft(far=False):
    """Tall house of a dove breeder: the loft on the roof, doves everywhere, washing, a dish."""
    o = H('low_loft', 604, 'honey', far, door='#5f93a0', shut='#5f93a0', age=.75); w, h = 7.0, 4.4; b, k = o.b, o.k
    o.block(0, w, 0, D, h, st=(('win', .75, 1.35, .8, 1.5, 's'), ('door', 2.8, -.45, 1.4, 2.5, '#4d7d74'), ('win', 5.45, 1.6, .8, 1.5, 's')), le=(('win', 1.4, 1.7, .8, 1.5, 's'), ('win', 4.3, 1.7, .8, 1.5, 's')), va=o.far and (('win', 1.2, 1.7, .8, 1.5), ('win', 4.8, 1.7, .8, 1.5)) or (), roof='earth', path=((1.2, 7.4, 5.0, 3.0, .5),), wet=((.6, 1.0, 6.4, .6, .25),), patches=((4.2, 6.0, 5.8, 7.4, .8),))
    if far: o.cube(4.7, 5.85, 1.5, 3.4, h, h + 1.58, KP.paint('#5f93a0', None, .6), k.zinc)
    else: LF.loft(b, 5.25, 2.45, h, k, -90, 1.9, 1.1, 1.55, '#5f93a0', 3); LF.straw(b, 4.1, 2.4, h, .55, .42, .05, 3, 24); LF.crate(b, 5.6, 4.2, h, k, rot=15, fill=LF.heap('bulgur'))
    o.wash((2.3, 1.1), (2.2, 6.2), h + 1.85, 0); o.head(4.75, 6.6, 5.7, 7.9, h, 1.95, 'l', False, '#3f86a5'); o.rug(1.15, 7.0, h, 1.0, 1.5, 6, 10); o.pots(((.55, 7.9, h, 1.2, 0), (6.4, 5.2, h, 1.1, 1))); o.jars(((.6, .65, h, .9, '#a2603f'),))
    if far: o.cube(3.0, 3.5, 7.3, 7.8, h, h + .45, BL.setdefault('chairblue', S.flat('chairblue', '#3f7fa6', .6)))
    else: KP.dish_tv(b, 6.45, 4.6, h + .5, k, .42, -40); KP.cat(b, 3.3, 7.5, h, 200)
    o.doves(((3.6, 1.6, h, 30, True), (3.9, 2.1, h, 140, False), (4.2, 2.9, h, 200, True), (3.5, 2.8, h, 90, True), (3.1, 8.28, h + .31, 170, True), (3.5, 8.28, h + .31, 190, False), (4.0, 8.28, h + .31, 150, True), (.12, 3.4, h + .31, 90, False), (.12, 3.9, h + .31, 60, True), (5.6, 6.3, h + 2.07, 100, True)))
    return o.done(w, h)


def harvest(far=False):
    """Long low house: a stone barrel vault on the valley side, before it a roof on which peppers, apricots and wheat dry."""
    o = H('low_harvest', 605, 'pale', far, door='#7a3f2c', age=.6); w, h = 9.2, 3.3; b, k = o.b, o.k; R, yc = 1.75, 2.2
    o.block(0, w, 0, D, h, st=(('win', .9, .7, .85, 1.5), ('arch', 3.5, -.45, 2.2, 3.0), ('win', 7.1, 1.15, .85, 1.5)), le=(('win', 1.6, 1.15, .8, 1.4),), va=o.far and (('win', 1.6, 1.0, .85, 1.5), ('win', 6.0, 1.0, .85, 1.5)) or (), roof='lime', path=((.8, 5.0, 8.4, 5.0, .4),), wet=((8.6, 7.6, 1.0, 7.9, .25),))
    n = 5 if far else 14; T = np.linspace(0, math.pi, n + 1); sid = b._sid(); X0, X1 = .55, 6.3; st = KP.hewn('lowvault', 9, .55, KP.PALE)
    for i in range(n): (ya, za), (yb, zb) = ((yc + R * math.cos(t), h + .55 + R * math.sin(t)) for t in (T[i], T[i + 1])); b.quad((X1, ya, za), (X1, yb, zb), (X0, yb, zb), (X0, ya, za), st, smooth=sid)
    for x, f in ((X0, 0), (X1, 1)): p = [(x, yc + R * math.cos(t), h + .55 + R * math.sin(t)) for t in T] + [(x, yc - R, h), (x, yc + R, h)]; b.face(p if f else p[::-1], k.wall)
    b.quad((X1, yc + R, h), (X0, yc + R, h), (X0, yc + R, h + .55), (X1, yc + R, h + .55), k.wall); b.quad((X0, yc - R, h), (X1, yc - R, h), (X1, yc - R, h + .55), (X0, yc - R, h + .55), k.wall)
    with b.at(x=X0, y=yc + R, z=h, rot=-90):
        if far: b.face([(1.2, -.015, 0), (2.3, -.015, 0)] + [(u, -.015, v) for u, v in arch_pts(1.2, 2.3, 1.15, .55, 6)[::-1]], KP.paint('#7a3f2c', None, .45))
        else: b.vouss(arch_pts(1.15, 2.35, 1.12, .6, 8), .18, 0, .03, k.trim); b.face([(1.15, -.012, 0), (2.35, -.012, 0)] + [(u, -.012, v) for u, v in arch_pts(1.15, 2.35, 1.12, .6, 8)[::-1]], KP.paint('#7a3f2c', None, .45)); [b.box(1.2, 2.3, -.04, -.012, z, z + .09, k.beam, 'b') for z in (.3, 1.05)]
    o.dry(2.0, 6.3, h, 2.1, 1.7, 'pepper', 5, 1); o.dry(4.5, 6.5, h, 2.0, 1.6, 'apricot', -6, 2); o.dry(6.9, 6.2, h, 2.0, 1.8, 'bulgur', 8, 3)
    if not far: LF.strings(b, (7.1, 1.0), (7.0, 4.1), h + 1.9, k, 'pepper', 9, .8); LF.strings(b, (8.4, 1.2), (8.3, 4.1), h + 1.9, k, 'eggplant', 8, .7); LF.roller(b, .95, 4.9, h, k, 70); LF.crate(b, 3.3, 7.6, h, k, rot=12, fill=LF.heap('apricot')); LF.crate(b, 5.8, 7.7, h, k, rot=-20, fill=LF.heap('pepper')); KP.basket(b, 8.6, 7.7, h, .26, .24, k, LF.heap('grape'))
    else: [o.cube(x - .04, x + .04, 1.1, 4.0, h + 1.15, h + 1.9, LF.heap(q)) for x, q in ((7.05, 'pepper'), (8.35, 'eggplant'))]
    o.jars(((.75, 7.7, h, .9, '#b97a52'),)); o.pots(((8.7, 5.2, h, 1.15, 1),)); o.doves(((1.6, yc, h + .55 + R, 90, True), (2.1, yc, h + .55 + R, 60, False), (4.6, 8.28, h + .31, 170, True), (6.2, 8.28, h + .31, 200, True))); return o.done(w, h + .9)


def garden(far=True):
    """Walled garden between the houses further down: beds, a path, round crowns of figs and pomegranates over the wall. Only for afar."""
    o = H('low_garden', 606, 'old', True); w = 8.0; b, k = o.b, o.k; r = np.random.default_rng(66); earth = LF.roofing('lgarden', 81, 'earth', (0, w, 0, D), (), (), (), .8); g = [KP.leafmass(f'lowcrown{i}', c, .30, 7 + i) for i, c in enumerate((('#46692f', '#6f9446', '#3a5a2a', '#8aa655'), ('#5a7244', '#8a9a62', '#4a6238', '#a3ae78')))]; bed = KP.leafmass('lowbed', ('#5f8a3a', '#7fa54a', '#4a7030', '#94b45c'), .10, 5)
    for at, L in ((dict(x=w, y=D, rot=180), w), (dict(x=0, y=D, rot=-90), D), (dict(x=w, y=0, rot=90), D), (dict(x=0, y=0), w)):
        with b.at(**at): b.quad((0, 0, BASE), (L, 0, BASE), (L, 0, 1.55), (0, 0, 1.55), k.wall); b.quad((0, 0, 1.55), (L, 0, 1.55), (L, .3, 1.55), (0, .3, 1.55), k.trim); b.quad((L, .3, .2), (0, .3, .2), (0, .3, 1.55), (L, .3, 1.55), k.wall)
    b.quad((.2, .2, .35), (w - .2, .2, .35), (w - .2, D - .2, .35), (.2, D - .2, .35), earth)
    for x, y, u, v in ((1.2, 1.1, 2.4, 2.2), (4.6, 5.0, 2.4, 2.2)): b.quad((x, y, .47), (x + u, y, .47), (x + u, y + v, .47), (x, y + v, .47), bed)
    for i, (x, y, q) in enumerate(((1.7, 6.2, 1.55), (5.9, 2.0, 1.75), (3.6, 3.9, 1.15), (7.0, 6.9, 1.0))): b.blob(x, y, .9 + q, q, q * .95, q * .92, g[i % 2], i, .30, 7, 4)
    return o.done(w, 1.6)


def plain(far=True):
    """Only for afar: a flat roof with the little house over the stairs, a lower part beside it with an arbour."""
    o = H('low_plain', 607, 'pale', True, age=.6); w, h = 9.0, 4.3
    o.block(0, 5.6, 0, D, h, st=(('win', 1.0, 1.5, .85, 1.4), ('win', 3.4, 1.5, .85, 1.4)), le=(('win', 1.6, 1.5, .85, 1.4), ('win', 5.0, 1.5, .85, 1.4)), va=(('win', 1.2, 1.5, .85, 1.4), ('win', 3.4, 1.5, .85, 1.4)), roof='cement', path=((1.0, 7.4, 3.0, 2.0, .5),)); o.head(3.3, 5.2, 1.0, 3.2, h, 2.0, 'l', False, '#7b4a34'); o.rug(1.7, 5.4, h, 1.5, 2.2, 6, 0)
    o.block(5.6, w, 0, D, h - 1.5, st=(('door', 1.2, -.3, 1.2, 2.3, '#4f7f6a'),), va=(('win', 1.3, .8, .85, 1.4),), roof='lime', rim='rbf'); g = KP.leafmass('lowvine', ('#6f9a3a', '#93b552', '#567f2c', '#b3c86a'), .22, 4); o.cube(5.9, 8.7, 3.6, 6.9, h + .15, h + .42, g, g); [o.cube(x - .06, x + .06, y - .06, y + .06, h - 1.5, h + .2, o.k.beam) for x, y in ((6.1, 6.7), (8.5, 6.7))]
    return o.done(w, h)


def single(far=True):
    """Only for afar: one great dome over a square house, a low wing with a flat roof."""
    o = H('low_single', 608, 'honey', True, age=.7); w, h = 8.2, 3.9
    o.block(0, 5.9, 0, D, h, st=(('win', 1.0, 1.2, .85, 1.5), ('win', 3.7, 1.2, .85, 1.5)), le=(('win', 1.7, 1.2, .85, 1.5), ('win', 5.2, 1.2, .85, 1.5)), va=(('win', 1.3, 1.2, .85, 1.5), ('win', 3.6, 1.2, .85, 1.5)), roof='lime'); o.dome(2.95, 3.9, h, 2.35, .7)
    o.block(5.9, w, .8, D, h - 1.0, st=(('door', .6, -.3, 1.2, 2.3, '#3f7f9c'),), va=(('win', .7, 1.0, .85, 1.4),), roof='slabs', rim='rbf'); o.tub(7.0, 2.0, h - 1.0, o.k.white); return o.done(w, h + 1.6)


def upper(far=True):
    """Only for afar: two storeys with an open gallery of arches, before them a terrace."""
    o = H('low_upper', 609, 'pale', True, age=.5); w, h0, h1 = 9.4, 2.8, 6.3
    o.block(0, w, 0, 4.9, h1, st=(('arch', 1.0, h0 + .1, 1.5, 2.5), ('arch', 3.0, h0 + .1, 1.5, 2.5), ('arch', 5.0, h0 + .1, 1.5, 2.5), ('win', 7.4, h0 + .9, .85, 1.5)), le=(('win', 2.0, h0 + .9, .85, 1.5),), va=(('win', 1.4, h0 + .9, .85, 1.5), ('win', 4.2, h0 + .9, .85, 1.5), ('win', 7.0, h0 + .9, .85, 1.5)), roof='red'); o.block(0, w, 4.9, D, h0, st=(('win', 1.3, .9, .85, 1.4), ('door', 4.0, -.3, 1.3, 2.4, '#8a4f35'), ('win', 7.0, .9, .85, 1.4)), le=(('win', 1.2, .9, .85, 1.4),), roof='slabs', rim='rbl')
    o.rug(4.6, 6.6, h0, 2.2, 1.5, 3); o.pots(((.7, 7.9, h0, 1.3, 1), (8.8, 7.8, h0, 1.25, 0))); return o.done(w, h1 - .8)


def tower(far=True):
    """Only for afar: a narrow high house with a small dome on the stairs."""
    o = H('low_tower', 610, 'old', True, age=.6); w, h = 6.0, 6.6
    o.block(0, w, .6, 7.4, h, st=(('win', .9, 1.2, .85, 1.5), ('win', 3.9, 1.2, .85, 1.5), ('win', .9, 4.0, .85, 1.6), ('win', 3.9, 4.0, .85, 1.6)), le=(('win', 1.4, 4.0, .85, 1.6), ('win', 4.2, 4.0, .85, 1.6), ('win', 2.8, 1.2, .85, 1.5)), va=(('win', .9, 4.0, .85, 1.6), ('win', 3.9, 4.0, .85, 1.6)), roof='lime'); o.head(3.4, 5.5, 1.3, 3.5, h, 2.0, 'l', True, '#4f7f6a'); o.jars(((.8, 6.7, h, .95, '#b97a52'),)); return o.done(w, h)


HOUSES = {'low_domes': domes, 'low_terrace': terrace, 'low_court': court, 'low_loft': loft, 'low_harvest': harvest}
MODELS = {**HOUSES, **{n + '_f': (lambda f: lambda: f(True))(f) for n, f in HOUSES.items()}, **{f'low_{f.__name__}_f': f for f in (garden, plain, single, upper, tower)}}


def eyes(far=False):
    """Where the rider's eyes are, seen from a house: he rides 6 m above its lane, 3.7 m his camera above him, and the street rises behind. Beside the wall, up the street, a little ahead, in jumps; some places all round
    for the views that turn away. The twins: from 40 m on, from three rows, and from the street in front of the row on the hill (its valley side)."""
    if far: return np.array([(-d, y, z + .21 * d) for d in (42, 60, 90, 140) for y, z in ((12, 9.6), (15, 9.6), (26, 16), (40, 16.5))] + [(-d, -41, .21 * d - 1) for d in (30, 45, 70, 110)] + [(-15, -30, 12), (30, 15, 11)], np.float32)
    P = [(x, y, 9.6 - .22 * x + u) for x in (-38, -30, -23, -17, -12, -8, -4.5, -1.5, 2, 6) for y in (11.8, 13.4, 15.8) for u in (0, 2.4)]
    return np.array(P + [(x, y, 10.) for x in (20, 32) for y in (11.5, 15)] + [(-20, -18, 13), (28, -18, 13)], np.float32)
