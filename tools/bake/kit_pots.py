"""Potted plants of Istanbul's streets for kits whose picture is opaque: no cut-out, so they stay in the one draw of their kit and cost the phone no second look at a pixel.
A leaf cluster is a picture of a whole spray, painted leaf by leaf (kit_street_green.Spray, the leaves of the street trees), on ONE flat card that is cut along the tips and gaps of
the painted leaves (`outline`); what shows between the leaves is the dark inside of the bush. Cards lie like shingles around a small dark core, their normals are those of the bush.

    import kit_pots as KP
    KP.potted(b, x, y, z, 'geranium', 'clay', s=1.0, look=(-.5, .75, .45))          # look: roughly where it is seen from
    python tools/bake/kit_pots.py folder                                            # the painted sprays with their outlines, one sheet
    python tools/bake/kit_pots.py smaller part_balat_edge_rail.glb 68               # the picture of a newly baked part, before graft.py
"""
import functools
import math
import os
import sys
import types
import numpy as np
import kit_street_parts as P
import surf as S
from kit_street_green import SHAPES, Spray, scatter
from noise import cells, step
from surf import C, Mat, mix, sc

TAU = 2 * math.pi
def light(look): P.Now.look, P.Now.lit = look, look.lit          # before baking: the light that wanders through the leaves


AIR = [0.]


def air(k): AIR[0] = k          # before building: how far leaves sway in the wind (weight, 0 … 1); 0: they stand still and the file needs no column for it


def sway(b, z=None, h=1., k=1.):
    """What is built inside sways, the more the further it is above or below z (h: from there on in full)."""
    w = AIR[0] * k; return b.moving(wind=0. if not w else w if z is None else lambda p: w * min(1., abs(p[2] - z) / h))
UP = np.array((0., 0., 1.))
unit = lambda v: np.asarray(v, float) / (np.linalg.norm(v) + 1e-9)


# ---------------------------------------------------------------------------------------------------- painted sprays (origin: middle of the lower edge)
def _rose(s, cx, cy, R, shape, L, n, col, br, r, squash=(.75, 1.), dead=.02, ring=None, vein=.3, turn=0., jit=14, fold=.2):
    """n leaves around (cx, cy), their feet at R from it, tips outwards."""
    for i in range(n): a = 360 * (i + turn) / n + r.normal(0, jit); t = math.radians(a); s.leaf(cx + R * math.sin(t), cy + R * math.cos(t), a + r.normal(0, 10), L * r.uniform(.88, 1.1), shape, *col, br * r.uniform(.88, 1.12), r.uniform(*squash), fold, dead, ring=ring, vein=vein)


def p_geranium(seed):
    """Round scalloped leaves with a darker ring."""
    s = Spray(.28, .28, 330, seed); r = s.r; G = ('#47752a', '#8db34a')
    for R, L, n, br in ((.052, .082, 7, .50), (.034, .080, 6, .74), (.006, .076, 4, 1.0), (.040, .062, 3, 1.08)): _rose(s, 0, .14, R, 'geranium', L, n, G, br, r, (.80, 1.), .03, True, .25, r.random())
    return s.done()


def p_head(a, b, eye='#f6ead2', R=.056, n=(12, 15), petal=.021, five=5):
    """Ball of many small flowers, seen from above and the side: lit on top, shaded below."""
    def f(seed):
        s = Spray(.15, .15, 300, seed); r = s.r
        for k in range(9): t = 360 * k / 9 + r.normal(0, 9); s.leaf(.030 * math.sin(math.radians(t)), .075 + .030 * math.cos(math.radians(t)), t, .036, 'petal', a, b, .55, 1., .1, 0., vein=0)
        for ly, m, q0, br in ((0, n[0], R, .80), (1, n[1], R * .84, 1.)):
            for i in range(m):
                t = i * 2.39996 + seed; q = q0 * math.sqrt((i + .5) / m); x, y = q * math.sin(t), .075 + q * math.cos(t) * .95; g = r.uniform(0, 72); w = br * r.uniform(.86, 1.12) * (1 + 3.2 * (y - .075)); z = petal * r.uniform(.9, 1.12)
                for k in range(five): s.leaf(x, y, g + 360 / five * k, z, 'petal', a, b, w, 1. if five == 5 else 1.25, .15, 0., vein=0)
                s.dot(x, y, .0028, eye, eye, w)
        return s.done()
    return f


def p_hydrangea(seed):
    """Broad pointed leaves with clear ribs."""
    s = Spray(.32, .32, 320, seed); r = s.r; G = ('#3f6e2c', '#86ad4c')
    for R, L, n, br in ((.030, .125, 7, .50), (.012, .115, 6, .78), (.0, .092, 4, 1.05)): _rose(s, 0, .16, R, 'broad', L, n, G, br, r, (.82, 1.), .02, None, .42, r.random())
    return s.done()


def p_basil(seed):
    """Small light leaves in little crosses, dense."""
    s = Spray(.24, .24, 340, seed); r = s.r; G = ('#5b8a2a', '#a6cb55')
    for m, q0, br in ((15, .083, .50), (15, .072, .78), (13, .060, 1.02)):
        for i in range(m):
            t = i * 2.39996 + seed + m; q = q0 * math.sqrt((i + .5) / m); x, y = q * math.sin(t), .12 + q * math.cos(t); g = r.uniform(0, 90)
            for k in range(4): s.leaf(x, y, g + 90 * k, r.uniform(.026, .036), 'broad', *G, br * r.uniform(.86, 1.14), 1., .28, 0., vein=.25)
    return s.done()


def p_oleander(a, b):
    """Long narrow leaves in whorls, a loose head of flowers at the tip."""
    def f(seed):
        s = Spray(.36, .40, 320, seed); r = s.r; G = ('#47693a', '#92ab66')
        s.twig([(0, .02), (.004, .14), (0, .27)], .0036, .0022, '#8a8a5c')
        for y, L, n, br, w in ((.07, .165, 7, .50, 78), (.13, .165, 8, .62, 74), (.17, .150, 7, .86, 70), (.22, .130, 6, 1.02, 62)):
            for i in range(n): g = -w + 2 * w * (i + r.random() * .6) / (n - .4); s.leaf(r.normal(0, .004), y + r.normal(0, .010), g * 1.35, L * r.uniform(.85, 1.08), 'blade', *G, br * r.uniform(.86, 1.12), r.uniform(.8, 1.), .15, .02, vein=.5)
        for i in range(11):
            t = i * 2.39996 + seed; q = .060 * math.sqrt((i + .5) / 11); x, y = q * math.sin(t), .275 + q * math.cos(t) * .8; g = r.uniform(0, 72); w = .74 + .30 * i / 11 + r.normal(0, .05)
            for k in range(5): s.leaf(x, y, g + 72 * k, .027, 'petal', a, b, w, 1.05, .1, 0., vein=0)
            s.dot(x, y, .0036, '#f7e3b8', '#f0b8a0', w)
        return s.done()
    return f


def p_olive(seed):
    """End of an olive branch: nine twigs, long and short ones by turns, narrow grey-green leaves in pairs, silver undersides, a few fruits."""
    s = Spray(.36, .36, 330, seed); r = s.r; G = ('#4c5f34', '#8f9d6e'); K = 9; A = [-128 + 256 * (k + .5) / K + r.normal(0, 6) for k in range(K)]; Q = [(1.06 if k % 2 == seed % 2 else .66) * r.uniform(.86, 1.10) for k in range(K)]
    for ly, br, side in ((0, .50, 11), (1, .78, 6), (2, 1.05, 0)):
        for k, a0 in enumerate(A):
            a1 = a0 + r.uniform(-side, side); L = .235 * Q[k] * (1 - .30 * abs(a0) / 100) * (.90 if ly == 0 else 1); t = math.radians(a1); p = np.array((.004 * r.normal(), .100)); pts = [p]; n = 9 if Q[k] > .8 else 6
            for i in range(n): t += math.radians(r.normal(0, 4) - .5 * np.sign(a0)); pts.append(pts[-1] + L / n * np.array([math.sin(t), math.cos(t)]))
            s.twig(pts, .0026, .0010, '#7d7a62')
            for i in range(1, n + 1):
                d = pts[i] - pts[i - 1]; g = math.degrees(math.atan2(d[0], d[1]))
                for sg in ((-1, 1) if i < n else (0,)): s.leaf(*pts[i], g + sg * r.uniform(24, 50), r.uniform(.043, .056) * (1.10 - .035 * i), 'olive', *(('#9fa98d', '#bcc5ac') if r.random() < .14 else G), br * r.uniform(.86, 1.14), 1.25, .12, .01, vein=.25)
            if ly == 2 and k % 2: i = int(r.integers(2, 5)); s.dot(pts[i][0] + .010, pts[i][1] - .012, .0100, '#5b6b2a', '#33253a', 1, .8)
    return s.done()


def p_lemon(fruit=3):
    """Glossy pointed leaves with a pale rib, lemons between them, a few white blossoms."""
    def f(seed):
        s = Spray(.36, .36, 330, seed); r = s.r; G = ('#2f6226', '#77a840')
        for R, L, n, br in ((.078, .098, 9, .48), (.050, .100, 8, .72)): _rose(s, 0, .18, R, 'laurel', L, n, G, br, r, (.95, 1.2), .01, None, .45, r.random(), 16)
        k0 = r.random() * 360
        for i in range(fruit):
            t = math.radians(k0 + 360 * i / max(1, fruit) + r.normal(0, 14)); x, y = .080 * math.sin(t), .175 + .078 * math.cos(t); a = r.normal(0, 24); u = np.array((math.sin(math.radians(a)), math.cos(math.radians(a))))
            for q, w in ((-.030, .010), (.030, .010)): s.dot(x + u[0] * q, y + u[1] * q, w, '#d9ab1c', '#e3b92a', .92, 1., 0)
            s.dot(x, y, .0345, '#efc21f', '#f7d53a', 1.05, .86, .55); s.leaf(x + r.normal(0, .008), y + .042, r.choice((-1, 1)) * r.uniform(60, 100), .062, 'laurel', *G, 1.02, 1.05, .2, 0., vein=.45)
        for R, L, n, br in ((.020, .078, 5, .96), (.002, .064, 4, 1.10)): _rose(s, 0, .19, R, 'laurel', L, n, G, br, r, (.95, 1.2), .01, None, .45, r.random(), 20)
        for i in range(3):
            x, y = r.uniform(-.09, .09), r.uniform(.10, .27)
            for k in range(5): s.leaf(x, y, 72 * k + seed * 9, .015, 'petal', '#efe9d8', '#fffdf4', 1., 1., .1, 0., vein=0)
        return s.done()
    return f


def p_ivy(seed):
    """Patch of ivy, tips downwards and sideways."""
    s = Spray(.34, .34, 330, seed); r = s.r; G = ('#2c5a2a', '#76a04c')
    for R, L, n, br in ((.088, .080, 9, .48), (.060, .080, 8, .70), (.030, .076, 6, .92), (.0, .064, 4, 1.10)): _rose(s, 0, .17, R, 'ivy', L, n, G, br, r, (.86, 1.05), .02, None, .55, r.random(), 20)
    return s.done()


def p_ivy_fine(seed):
    """The same for walls that are seen up close: many small leaves in four layers, from the dark inside to single light ones, tips downwards and outwards. (As large as leaves of the pots they were a few flat dark plates.)"""
    s = Spray(.34, .34, 420, seed); r = s.r; G = ('#24502a', '#86ad50')
    for m, q0, br in ((24, .138, .42), (22, .126, .66), (17, .100, .94), (9, .070, 1.20)):
        for i in range(m): t = i * 2.39996 + seed * 1.7 + m; q = q0 * math.sqrt((i + .5) / m); x, y = q * math.sin(t), .17 + q * math.cos(t); s.leaf(x, y, math.degrees(math.atan2(x, y - .13)) * .8 + r.normal(0, 24), r.uniform(.040, .054), 'ivy', *G, br * r.uniform(.80, 1.20), r.uniform(.9, 1.05), .22, .02, vein=.55)
    return s.done()


def p_vine(seed):
    """Vine leaves with five lobes, lit through."""
    s = Spray(.46, .46, 330, seed); r = s.r; G = ('#4a6d28', '#a3b850')
    for R, L, n, br in ((.092, .128, 8, .52), (.062, .128, 7, .76), (.022, .118, 5, 1.0)): _rose(s, 0, .23, R, 'fig', L, n, G, br, r, (.86, 1.05), .04, None, .40, r.random(), 20)
    return s.done()


def p_grapes(seed):
    """A bunch of dark grapes, tip down."""
    s = Spray(.15, .22, 340, seed); r = s.r
    for br, k in ((.6, 1.), (1., .84)):
        for i in range(34): t = r.random(); w = .046 * (1 - .78 * t) * k; s.dot(r.uniform(-w, w), .185 - .155 * t, r.uniform(.0105, .0130), '#3a2450', '#6d4a80', br * r.uniform(.8, 1.2), 1., .5)
    s.twig([(0, .185), (.002, .215)], .003, .002, '#7a7a4a'); return s.done()


def p_strand(shape='ivy', G=('#2c5a2a', '#7da653'), L=.066, flower=None):
    """One long shoot that hangs down: leaves left and right of a stalk; the lower edge of the picture is its root."""
    def f(seed):
        s = Spray(.17, .56, 560, seed); r = s.r; x = lambda y: .014 * math.sin(y * 13 + seed); n = 11; s.twig([(x(y), y) for y in np.linspace(.0, .52, 8)], .0026, .0012, '#7a7a4a')
        for ly, br in ((0, .55), (1, 1.)):
            for i in range(n):
                y = .020 + .485 * (i + .5 * ly) / n; k = 1.12 - .45 * y / .5
                for sg in ((-1, 1) if ly == 0 else ((-1) ** i,)): s.leaf(x(y) + sg * .008, y, sg * r.uniform(48, 86), L * k * r.uniform(.9, 1.1), shape, *G, br * r.uniform(.86, 1.14), 1., .2, .02, vein=.5)
                if flower and ly and i % 2:
                    for q in range(6): t = 60 * q + r.normal(0, 8); s.leaf(x(y) + .012 * sg, y, t, .024, 'petal', *flower, r.uniform(.8, 1.1), 1.1, .1, 0., vein=0)
        s.leaf(x(.5), .500, r.normal(0, 14), L * .72, shape, *G, 1.05, 1., .2, 0., vein=.5); return s.done()
    return f


def p_bougain(a='#b3267c', b='#ee6cb0', share=.80):
    """Papery bracts in threes around a tiny white flower, a few green leaves behind and between."""
    def f(seed):
        s = Spray(.36, .36, 330, seed); r = s.r; G = ('#3d6b28', '#86ab48')
        _rose(s, 0, .18, .092, 'broad', .070, 9, G, .62, r, (.95, 1.15), .02, None, .3, r.random(), 16)
        for m, q0, br in ((17, .120, .55), (17, .108, .82), (13, .090, 1.05)):
            for i in range(m):
                t = i * 2.39996 + seed + m; q = q0 * math.sqrt((i + .5) / m); x, y = q * math.sin(t), .18 + q * math.cos(t); g = r.uniform(0, 120); w = br * r.uniform(.86, 1.14)
                if r.random() > share: _rose(s, x, y, .004, 'broad', .050, 3, G, w, r, (1., 1.1), 0., None, .3, r.random()); continue
                for k in range(3): s.leaf(x, y, g + 120 * k + r.normal(0, 8), r.uniform(.038, .046), 'broad', a, b, w, 1.12, .30, 0., vein=.30)
                s.dot(x, y, .0042, '#fbf3da', '#ffffff', w)
        return s.done()
    return f


SHAPES.setdefault('broad', (np.array([(0, 0), (.16, .06), (.27, .20), (.315, .36), (.29, .54), (.20, .74), (.08, .92), (0, 1.0), (-.08, .92), (-.20, .74), (-.29, .54), (-.315, .36), (-.27, .20), (-.16, .06)]), [(0, .94), (34, .62), (52, .40)], .05))


# ---------------------------------------------------------------------------------------------------- outlines
def _fewer(P, n):
    """Closed outline with n corners: again and again the corner that changes the area least is left out."""
    P = [tuple(p) for p in P]
    while len(P) > n: m = len(P); a = [abs((P[i][0] - P[i - 1][0]) * (P[(i + 1) % m][1] - P[i - 1][1]) - (P[(i + 1) % m][0] - P[i - 1][0]) * (P[i][1] - P[i - 1][1])) for i in range(m)]; P.pop(int(np.argmin(a)))
    return np.array(P)


def outline(p, n=12, K=72):
    """Corners (u, v), counter-clockwise, v upwards, that follow the tips and the gaps of a painted spray around its middle."""
    a = p[..., 3] > .5; h, w = a.shape; ys, xs = np.nonzero(a); cx, cy = np.median(xs), np.median(ys); t = (np.arctan2(-(ys - cy), xs - cx) / TAU * K).astype(int) % K; R = np.zeros(K); np.maximum.at(R, t, np.hypot(xs - cx, ys - cy)); z = np.nonzero(R)[0]; R = np.interp(np.arange(K), z, R[z], period=K); e = (np.arange(K) + .5) / K * TAU
    Q = _fewer(np.column_stack([cx + R * np.cos(e), cy - R * np.sin(e)]), n); return np.column_stack([Q[:, 0] / w, 1 - Q[:, 1] / h])


def strip(p, n=6):
    """Left and right border (u0, u1, v) at n + 1 heights of a long spray."""
    a = p[..., 3] > .5; h, w = a.shape; out = []
    for i in range(n + 1):
        v = .015 + (.965 - .015) * i / n; y0, y1 = (int((1 - min(1, v + q)) * h) for q in (.055, -.02)); y1 = max(y1, y0 + 2); xs = np.nonzero(a[max(0, y0):min(h, y1)].any(0))[0]; l, r = (xs.min() / w, (xs.max() + 1) / w) if len(xs) else (.45, .55); k = 1. if i % 2 else .55; m = (l + r) / 2
        if i == n: k = .25
        out.append((m + (l - m) * k, m + (r - m) * k, v))
    return out


def _rim(p, Q, long):
    """1 along the cut border of a cluster, 0 in its inside."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as nd
    h, w = p.shape[:2]; q = [(x[0], x[2]) for x in Q] + [(x[1], x[2]) for x in Q[::-1]] if long else Q; im = Image.new('L', (w, h), 0); ImageDraw.Draw(im).polygon([(u * w, (1 - v) * h) for u, v in q], fill=1); d = nd.distance_transform_edt(np.asarray(im)); return np.clip(1.35 - d / (.11 * min(w, h)), 0, 1).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- materials
def sprays(name, paint, count=3, n=12, size=(.28, .28), dark=.26, soft=.42, rough=.56, spec=.16, w=1.25, long=False, seed=1, relief=1.0, gap='#2c4219'):
    """Opaque material of leaf cards. uv: u + 2 · number of the picture, v. .cut_ holds the outlines, .size metres of the whole picture."""
    pics = [paint(seed * 10 + i) for i in range(count)]; cut_ = [strip(p, n) if long else outline(p, n) for p in pics]; pads = [np.pad(np.dstack([q, _rim(q, Q, long)]), ((1, 1), (1, 1), (0, 0)), mode='edge') for q, Q in zip(pics, cut_)]; avg = np.mean([(q[..., :3] * q[..., 3:4]).sum((0, 1)) / q[..., 3].sum() for q in pics], 0)

    def f(q):
        k = np.floor(q.uv[:, 0] / 2 + 1e-4).astype(int); u, v = np.clip(q.uv[:, 0] - 2 * k, 0, 1), np.clip(q.uv[:, 1], 0, 1); o = np.zeros((q.n, 6), np.float32)
        for i in np.unique(k): m = k == i; o[m] = S.sample(pads[i % len(pads)], u[m], v[m], False, 1.9)
        a = np.clip(o[:, 3] * 1.25 - .12, 0, 1); c = sc(mix(mix(o[:, :3] * dark if gap is None else np.broadcast_to(C(gap) * .8, (q.n, 3)), o[:, :3] * .74, o[:, 5]), o[:, :3], a), .88 + .24 * q.rnd); return dict(c=c, h=o[:, 4] * relief * a - .010 * (1 - a), paint=0., rough=np.where(a > .5, rough, .9).astype(np.float32), a=np.ones(q.n, np.float32), emit=scatter(c))
    m = Mat(name, f, avg=avg * .7, rough=rough, spec=spec, soft=soft); m.pics, m.size, m.long, m.w, m.detail = pics, size, long, w, 1.55 * w; m.cut_ = cut_; return m


def inside(name, a='#31501f', b='#5d8436', size=.05):
    """Dark inside of a bush: leaves in the shade, seen only between the outer ones."""
    A, B2 = C(a), C(b)

    def f(q): _, e, r, _ = cells(q.P, size, .95, 3); c = sc(mix(A, B2, r), .34 + .30 * step(e, 0, size * .3)); return dict(c=c, h=.02 * r * size / .05, paint=0., rough=.9, emit=scatter(c, .06))
    m = Mat(name, f, avg=(A + B2) * .2, rough=.9, spec=.05); m.w = .6; return m


_made = {}
def once(key, f):
    """Every spray is painted once, then all models of a run share it."""
    if key not in _made: _made[key] = f()
    return _made[key]


LEAF = dict(
    geranium=lambda: sprays('kp_geranium', p_geranium, 3, 11, (.28, .28)), hydrangea=lambda: sprays('kp_hydrangea', p_hydrangea, 3, 12, (.32, .32)), basil=lambda: sprays('kp_basil', p_basil, 3, 11, (.24, .24)), olive=lambda: sprays('kp_olive', p_olive, 3, 16, (.36, .36), soft=.45, gap='#46523a'), lemon=lambda: sprays('kp_lemon', p_lemon(3), 3, 13, (.36, .36), rough=.50, spec=.22),
    lemon_leaf=lambda: sprays('kp_lemon_leaf', p_lemon(0), 2, 12, (.36, .36), rough=.50, spec=.22, seed=4), oleander=lambda: sprays('kp_oleander', p_oleander('#d8457e', '#f59ab8'), 3, 13, (.36, .40)), oleander_white=lambda: sprays('kp_oleander_w', p_oleander('#ead9d2', '#fffaf2'), 3, 13, (.36, .40), seed=2), ivy=lambda: sprays('kp_ivy', p_ivy, 3, 12, (.34, .34)), ivy_fine=lambda: sprays('kp_ivy_fine', p_ivy_fine, 3, 12, (.34, .34), gap='#1f3318'),
    strand=lambda: sprays('kp_strand', p_strand(), 3, 6, (.17, .56), long=True), bougain=lambda: sprays('kp_bougain', p_bougain(), 4, 12, (.36, .36), soft=.55), bougain_leaf=lambda: sprays('kp_bougain_leaf', p_bougain(share=.30), 2, 12, (.36, .36), seed=3),
    vine=lambda: sprays('kp_vine', p_vine, 3, 12, (.46, .46), soft=.7), vine_strand=lambda: sprays('kp_vine_strand', p_strand('fig', ('#4a6d28', '#a3b850'), .088), 2, 6, (.17, .56), long=True, soft=.6, seed=7), grapes=lambda: sprays('kp_grapes', p_grapes, 2, 8, (.15, .22), gap=None, dark=.4, soft=.2, rough=.4, spec=.3),
    red=lambda: sprays('kp_red', p_head('#b8152c', '#ee3f4a'), 2, 9, (.15, .15), gap=None, dark=.5, soft=.5), pink=lambda: sprays('kp_pink', p_head('#cf3f78', '#f593b8'), 2, 9, (.15, .15), gap=None, dark=.5, soft=.5, seed=2), salmon=lambda: sprays('kp_salmon', p_head('#d8502c', '#f79a66'), 2, 9, (.15, .15), gap=None, dark=.5, soft=.5, seed=3), white=lambda: sprays('kp_white', p_head('#dcd6c6', '#fffdf6', '#c9d29a'), 2, 9, (.15, .15), gap=None, dark=.5, soft=.5, seed=4),
    hyd_blue=lambda: sprays('kp_hyd_blue', p_head('#5a6fc8', '#a9b8f0', '#e8ecff', .060, (15, 20), .0165, 4), 2, 10, (.15, .15), gap=None, dark=.5, soft=.45, seed=5), hyd_pink=lambda: sprays('kp_hyd_pink', p_head('#b95fb4', '#eda6d6', '#fdeaf6', .060, (15, 20), .0165, 4), 2, 10, (.15, .15), gap=None, dark=.5, soft=.45, seed=6))
leaf = lambda n: once(n, LEAF[n])
CORE = dict(green=('#31501f', '#5d8436'), grey=('#3b4630', '#6d7a58'), silver=('#4c5a3a', '#7d8a62'), magenta=('#4a1c3a', '#7c2c60'), light=('#3f6420', '#739a3c'))
core = lambda n='green': once('core_' + n, lambda: inside('kp_in_' + n, *CORE[n]))


# ---------------------------------------------------------------------------------------------------- cards
def _ready(b):
    """The builder remembers its cards; its mesh gets the round normals of the bushes."""
    if hasattr(b, 'leafcards'): return b.leafcards
    b.leafcards = []; plain = b.mesh

    def mesh(s):
        m = plain(); of = np.full(len(s.f), -1)
        for i, (f0, f1, _) in enumerate(s.leafcards): of[f0:f1] = i
        ci = of[m.poly]; k = np.nonzero(ci >= 0)[0]
        if len(k): O = np.array([c[2] for c in s.leafcards])[ci[k]]; q = m.cn[k] * .42 + O[:, None] * .88; m.cn[k] = q / (np.linalg.norm(q, axis=2, keepdims=True) + 1e-9)
        return m
    b.mesh = types.MethodType(mesh, b); return b.leafcards


def card(b, p, g, n, m, size=1., out=None, pic=None, dome=0.):
    """One cluster with its middle at p; g: where its tips grow, n: where its visible side looks, out: normal for the light. dome: middle raised by that share of its size."""
    L = _ready(b); n = unit(n); g = np.asarray(g, float); g = g - n * (g @ n); g = unit(g if np.linalg.norm(g) > 1e-4 else np.cross(n, (1., .2, 0))); sd = np.cross(g, n); k = int(b.r.integers(len(m.pics))) if pic is None else pic % len(m.pics); Q = m.cut_[k]; w, h = m.size[0] * size, m.size[1] * size; at = lambda u, v, e=0.: tuple(np.asarray(p, float) + sd * (u - .5) * w + g * (v - .5) * h + n * e); f0 = len(b.f); rnd = float(b.r.random())
    if not dome: b.face([at(u, v) for u, v in Q], m, [(2 * k + u, v) for u, v in Q], rnd)
    else:
        sid = b._sid(); c = Q.mean(0)
        for i in range(len(Q)): u, v = Q[i], Q[(i + 1) % len(Q)]; b.face([at(*c, dome * h), at(*u), at(*v)], m, [(2 * k + c[0], c[1]), (2 * k + u[0], u[1]), (2 * k + v[0], v[1])], rnd, False, sid)
    L.append((f0, len(b.f), b.M[:3, :3] @ unit(n if out is None else out)))


def shoot(b, pts, n, m, size=1., pic=None):
    """A long shoot along the points (root first), its visible side towards n: a strip whose borders follow the leaves."""
    L = _ready(b); P = np.asarray(pts, float); n = unit(n); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); k = int(b.r.integers(len(m.pics))) if pic is None else pic % len(m.pics); R = m.cut_[k]; w = m.size[0] * size; rows = []; sid = b._sid(); f0 = len(b.f); rnd = float(b.r.random())
    for u0, u1, v in R: t = v * s[-1]; q = np.array([np.interp(t, s, P[:, j]) for j in range(3)]); d = np.array([np.interp(min(t + .02, s[-1]), s, P[:, j]) - np.interp(max(t - .02, 0), s, P[:, j]) for j in range(3)]); sd = unit(np.cross(unit(d), n)); rows.append((tuple(q + sd * (u0 - .5) * w), tuple(q + sd * (u1 - .5) * w), (2 * k + u0, v), (2 * k + u1, v)))
    for a, c in zip(rows, rows[1:]): b.face((a[0], a[1], c[1], c[0]), m, (a[2], a[3], c[3], c[2]), rnd, False, sid)
    L.append((f0, len(b.f), b.M[:3, :3] @ unit(n + UP * .35)))


def ball(b, c, q, m, seed=0, n=6, k=4): b.blob(*c, *q, m, seed, .30, n, k)


def bush(b, c, q, m, n, size, look, up=.55, face=.55, low=-.35, sink=.80, roll=.55, dark=None, heart=.64, back=-.25, seg=(6, 3), droop=0., rear=None, even=0.):
    """n clusters like shingles around the ellipsoid (c, q) on the side one sees; a small dark core closes the view through. rear: so many large ones for the mirror, which sees the bush
    from the other end of the street (a back for every card would cost five times as much)."""
    r = b.r; c, q, look = np.asarray(c, float), np.asarray(q, float), unit(look); N = max(n * 6, 60); i = np.arange(N) + .5; z = 1 - 2 * i / N; a = i * 2.39996 + r.uniform(0, TAU); D = np.column_stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z]); D = D[(D @ look > back) & (D[:, 2] > low)]
    if dark is not None: ball(b, c, q * heart, dark, int(r.integers(999)), *seg)
    pick = [int(np.argmax(D @ look))]; E = D * q / q.max()                     # as far from each other as possible
    while len(pick) < min(n, len(D)): d = np.min(np.linalg.norm(E[:, None] - E[pick][None], axis=2), axis=1) * r.uniform(.85, 1.15, len(D)); pick.append(int(np.argmax(d)))
    for d in D[pick]:
        nn = unit(unit(d / q) * (1 - face) + look * face + r.normal(0, .16, 3)); g = d * .9 + UP * (up - droop) + r.normal(0, roll, 3) * .6; k = size * r.uniform(.86, 1.14); card(b, c + d * q * sink * r.uniform(.92, 1.08), g, nn, m, k, d * .85 * (1 - even) + UP * (.30 + .40 * even) + look * (.10 + .50 * even))          # (even: under a lamp one half of a loose crown was blue-black and the other pale)


    for i in range(max(1, round(n / 5)) if rear is None else rear):
        nr = max(1, round(n / 5)) if rear is None else rear; o = (i + .5) / nr * 2 - 1; d = unit((-1.36 * look[0], look[1] * (.56 + .3 * r.random()), .45 * o + .15)); p = c + d * q * .66 + np.array((-.9 * o * max(0., q[0] - q[1]), 0, 0)); card(b, p, UP + r.normal(0, .5, 3), unit((-look[0] * 1.2, look[1], look[2] * .8)), m, size * 1.18, unit((-.9 * look[0], .8 * look[1], .7)))


def heads(b, c, q, m, n, size, look, dome=.16, low=.0, stand=1.05, side=.9):
    """Flower heads that stand out of the leaves, most of them on top and towards the viewer."""
    r = b.r; c, q, look = np.asarray(c, float), np.asarray(q, float), unit(look); done = []
    for t in range(n * 40):
        d = unit(r.normal(size=3) * side + look * .55 + UP * .45)
        if d[2] < low or d @ look < -.15: continue
        p = c + d * q * stand * r.uniform(.94, 1.08)
        if any(np.linalg.norm(p - o) < size * .13 for o in done): continue
        done.append(p); card(b, p, UP + r.normal(0, .5, 3), unit(d * .45 + look * .60 + UP * .10), m, size * r.uniform(.84, 1.12), d * .8 + UP * .4, None, dome)
        if len(done) == n: return


class no_backs:
    """While a model with leaf cards is baked, the baker adds no backs: `closed` has put in the needed ones."""
    def __enter__(s): s.old = os.environ.get('BAKE_SHUT'); os.environ['BAKE_SHUT'] = '0'
    def __exit__(s, *a): os.environ.pop('BAKE_SHUT') if s.old is None else os.environ.update(BAKE_SHUT=s.old)


leafy = lambda m: any(hasattr(x, 'cut_') for x in m.mats)


def closed(m, cards=False):
    """Backs for the solid parts that a real camera sees from behind (shut.py), none for the leaf cards: a bush has leaves of its own on that side. cards: for them as well (bunches in pails that stand free)."""
    import shut as SH
    from bake import real
    from shape import Mesh
    k, _ = SH.behind(m, real()); k &= ~np.array([hasattr(x, 'cut_') and not cards or x.name.startswith('kp_in') for x in m.mats])[m.mat]
    if not k.any(): return m
    o = Mesh.join([m, SH.twins(m, k)], m.name); o.extras, o.lights = m.extras, m.lights; print(f'  {m.name}: {int(k.sum())} backs', flush=True); return o


# ---------------------------------------------------------------------------------------------------- pots
def soil(): return once('soil', lambda: Mat('kp_soil', lambda q: (lambda n, c: dict(c=mix(sc(np.broadcast_to(C('#33241a'), (q.n, 3)), .55 + .7 * n), C('#8d7c66'), (c[2] > .93) * .55), h=.010 * n + .004 * c[2], paint=0., rough=.42 + .4 * n))(q.fbm(26, 4, .6, 1), cells(q.P, .020, .95, 2)), avg='#33241a', rough=.6, spec=.25))


def clay(i=0):
    """Fired clay: lime and damp creep up from the foot, the rim is rubbed pale and chipped."""
    A = C(('#b8643c', '#a4532f', '#c57a50')[i])

    def f(q): n = q.fbm(5, 4, .6, 7 + i); m = q.fbm(24, 3, .6, 9 + i); c = sc(np.broadcast_to(A, (q.n, 3)), .74 + .48 * n); c = mix(c, C('#dccbb4'), step(n * .55 + m * .45, .56, .72) * .55); w = step(q.edge * .8 + m * .5, .72, .95); c = mix(c, C('#dba283'), w * .8); c = mix(c, C('#4b5a34'), step(q.fbm(9, 3, .6, 12 + i) - q.ao * .25, .42, .60) * .45); return dict(c=sc(c, .80 + .20 * q.ao), h=-.0015 * w - .0008 * m, paint=0., rough=.88)
    return once(f'clay{i}', lambda: Mat(f'kp_clay{i}', f, avg=A * .8, rough=.88, spec=.12))


PAINT = dict(blue='#2f6f9e', green='#3f7d62', yellow='#d8a62c', red='#b23a2e', white='#e4ded0', turquoise='#2f8f92')
def painted(col):
    """Oil paint on sheet iron or an old bucket: chips on every edge, rust and runs below them."""
    A = C(PAINT[col])

    def f(q): n = q.fbm(6, 4, .62, 21); m = q.fbm(30, 3, .6, 22); run = q.fbm(1, 3, .6, 23, P=q.P * np.array((34., 34., 2.2), np.float32)); k = step(q.edge * .75 + m * .55, .82, .92); ru = step(run * .7 + n * .3, .60, .74) * .55; c = sc(np.broadcast_to(A, (q.n, 3)), .80 + .40 * n); c = mix(c, C('#8a4f2c'), ru); c = mix(c, sc(np.broadcast_to(C('#6b4430'), (q.n, 3)), .7 + .6 * m), k); return dict(c=sc(c, .82 + .18 * q.ao), h=(1 - k) * .0014, paint=0., rough=mix(np.full(q.n, .38, np.float32), .9, np.maximum(k, ru)))
    return once('paint_' + col, lambda: Mat('kp_paint_' + col, f, avg=A * .85, rough=.4, spec=.4))


def _tin_art(body, band, title, kind, seed):
    """Front of an 18 litre oil tin: a band with an olive branch, product words only."""
    from PIL import Image, ImageDraw
    from lettering import write
    W, H = 360, 540; im = Image.new('RGB', (W, H), body); d = ImageDraw.Draw(im); d.rectangle((0, 150, W, 400), fill=band); d.rectangle((0, 158, W, 164), fill=body); d.rectangle((0, 386, W, 392), fill=body)
    for (x, y, sz, t, c, f) in ((W / 2, 82, 84, title, band, 'BarlowCondensed-800i'), (W / 2, 356, 40, kind, body, 'BarlowCondensed-700'), (W / 2, 468, 46, '18 LİTRE', band, 'BarlowCondensed-600')): write(im, t, (x, y), sz, c, f, max_width=W - 40)
    r = np.random.default_rng(seed); pts = [(70 + 220 * t, 270 - 40 * math.sin(t * 3.0)) for t in np.linspace(0, 1, 12)]; d.line(pts, fill='#5d5a33', width=6)
    for i, (x, y) in enumerate(pts[1:]):
        for sg in (-1, 1): a = math.radians(-20 + sg * 62 + r.normal(0, 8)); u = np.array((math.cos(a), math.sin(a))); v = np.array((-u[1], u[0])); p = np.array((x, y)); d.polygon([tuple(p), tuple(p + u * 26 + v * 9), tuple(p + u * 54), tuple(p + u * 26 - v * 9)], fill=('#6f8a3a', '#53702c')[(i + (sg > 0)) % 2])
        if i % 3 == 1: d.ellipse((x - 13, y + 8, x + 13, y + 42), fill='#3c4a22')
    return im


TINS = dict(gold=('#c9992e', '#f1e6c4', 'Zeytinyağı', 'RİVİERA'), green=('#2f6a45', '#efe4bf', 'Zeytinyağı', 'NATÜREL SIZMA'), red=('#b0382c', '#f3e3bd', 'Zeytinyağı', 'YEMEKLİK'))
def tin_skin(col):
    """→ printed side, plain metal of the same paint."""
    from lettering import art
    body, band, a, k = TINS[col]; return once('tin_' + col, lambda: S.printed('kp_tin_' + col, art(_tin_art(body, band, a, k, 3)), .45, .42)), once('tinm_' + col, lambda: _tin_metal(col, body))


def _tin_metal(col, body): PAINT['tin_' + col] = body; return painted('tin_' + col)


def pot(b, x, y, z, kind, s=1., turn=0., n=9):
    """Clay pot, painted bucket or oil tin with wet soil; → height of the soil, inner radius. kind: 'clay', 'clay1', 'clay2', 'bucket:blue', 'tin:gold', 'glazed:turquoise'."""
    k, _, col = kind.partition(':'); sl = soil()
    if k == 'tin':
        pr, me = tin_skin(col or 'gold'); w, h = .115 * s, .345 * s
        with b.at(x=x, y=y, z=z, rot=turn):
            for i in range(4):
                a = TAU * i / 4; u = lambda p, q, zz: (p * math.cos(a) - q * math.sin(a), p * math.sin(a) + q * math.cos(a), zz); b.quad(u(-w, -w, 0), u(w, -w, 0), u(w, -w, h), u(-w, -w, h), pr); e = w - .012 * s; b.quad(u(w, w, h), u(-w, w, h), u(-e, e, h - .002), u(e, e, h - .002), me)
            e = w - .010 * s; b.quad((-e, -e, h - .040 * s), (e, -e, h - .040 * s), (e, e, h - .040 * s), (-e, e, h - .040 * s), sl)
            for i in range(4): a = TAU * i / 4; u = lambda p, q, zz: (p * math.cos(a) - q * math.sin(a), p * math.sin(a) + q * math.cos(a), zz); b.quad(u(e, -e, h - .04 * s), u(-e, -e, h - .04 * s), u(-e, -e, h), u(e, -e, h), me)
        return z + h - .040 * s, w * .9
    if k == 'bucket': m, p, t, ri = painted(col or 'blue'), [(.098, 0), (.142, .262), (.151, .284), (.140, .284), (.132, .245)], .245, .132
    elif k == 'glazed': m, p, t, ri = painted(col or 'turquoise'), [(.085, 0), (.152, .10), (.160, .18), (.138, .255), (.150, .278), (.122, .245)], .245, .124
    else: m, p, t, ri = clay(int(k[4:] or 0)), [(.092, 0), (.128, .195), (.148, .198), (.147, .252), (.122, .215)], .215, .122
    with b.at(rot=0):
        b.lathe([(a * s, c * s) for a, c in p], m, n, x, y, z); b.face([(x + ri * s * math.cos(TAU * i / n), y + ri * s * math.sin(TAU * i / n), z + t * s) for i in range(n)], sl, rnd=.5)
    if k == 'bucket': c, w_ = math.cos(math.radians(turn)), math.sin(math.radians(turn)); b.tube([(x + .150 * s * c * u, y + .150 * s * w_ * u, z + s * (.262 + v)) for u, v in ((-1, 0), (-.80, -.13), (0, -.165))], .0045 * s, S.flat('kp_wire', '#5a5650', .5), 3)
    return z + t * s, ri * s


# ---------------------------------------------------------------------------------------------------- plants: (x, y) of the pot, t: height of its soil, s: size
def _trunk(b, x, y, t, h, s, m, lean=.02):          # to the middle of the crown
    b.tube([(x, y, t - .02), (x + lean * s, y - lean * .4 * s, t + h * .5), (x - lean * .5 * s, y, t + h)], [.017 * s, .013 * s, .010 * s], m, 4)


def bark(): return once('bark', lambda: S.flat('kp_bark', '#7b6850', .9, vary=.35))


def geranium(b, x, y, t, s, look, col='red', n=9, h=6): q = np.array((.165, .165, .125)) * s; c = (x, y, t + .100 * s); bush(b, c, q, leaf('geranium'), n, .92 * s, look, dark=core()); heads(b, (x, y, t + .135 * s), q * (1.05, 1.05, 1.10), leaf(col), h, .92 * s, look, .10)
def hydrangea(b, x, y, t, s, look, col='hyd_blue', n=8, h=5): q = np.array((.195, .195, .150)) * s; c = (x, y, t + .125 * s); bush(b, c, q, leaf('hydrangea'), n, .92 * s, look, dark=core()); heads(b, (x, y, t + .150 * s), q * (1.0, 1.0, 1.12), leaf(col), h, 1.32 * s, look, .26)
def basil(b, x, y, t, s, look, n=11): q = np.array((.150, .150, .150)) * s; bush(b, (x, y, t + .120 * s), q, leaf('basil'), n, .82 * s, look, dark=core('light'), up=.35)


def oleander(b, x, y, t, s, look, n=9, col='oleander'):
    for a in (.4, 2.5, 4.6): b.tube([(x, y, t - .02), (x + .05 * s * math.cos(a), y + .05 * s * math.sin(a), t + .24 * s)], .010 * s, bark(), 3)
    q = np.array((.200, .200, .260)) * s; bush(b, (x, y, t + .400 * s), q, leaf(col), n, 1.0 * s, look, dark=core(), up=.95, roll=.40, low=-.6, heart=.62)


def tree(b, x, y, t, s, look, kind='olive', n=10, h=.46, fine=1.):
    """Small standard tree: thin trunk, loose crown of two lumps. fine: size of the clusters (a larger tree has more leaves, not larger ones)."""
    dk = core('grey' if kind == 'olive' else 'green'); m = leaf(kind); ev = 0.
    if kind == 'olive': n, fine, ev, dk = round(n * 1.75), fine * .74, .72, core('silver')          # (more and smaller sprays, all in the same light: a few large ones were hard-edged boards)
    _trunk(b, x, y, t, h * s, s, bark()); q = np.array((.195, .195, .180)) * s; r = b.r; bush(b, (x, y, t + (h + .10) * s), q, m, n - n // 4 - 1, .90 * s * fine, look, dark=dk, low=-.7, up=.45, heart=.60, even=ev); a = r.uniform(-.5, .5); bush(b, (x + .07 * s * math.cos(a), y + .05 * s, t + (h + .27) * s), q * .70, m if kind != 'lemon' else leaf('lemon_leaf'), n // 4 + 1, .78 * s * fine, look, dark=dk, up=.9, heart=.55, seg=(5, 3), even=ev)


def lemon(b, x, y, t, s, look, n=10, **kw): tree(b, x, y, t, s, look, 'lemon', n, **kw)
def olive(b, x, y, t, s, look, n=10, **kw): tree(b, x, y, t, s, look, 'olive', n, **kw)


def bougain(b, x, y, t, s, look, n=11):
    """A bush in a pot, long shoots over the rim."""
    q = np.array((.215, .215, .200)) * s; _trunk(b, x, y, t, .20 * s, s, bark()); bush(b, (x, y, t + .230 * s), q, leaf('bougain'), n - 2, .92 * s, look, dark=core('magenta'), low=-.55, up=.35); bush(b, (x, y, t + .10 * s), q * (.95, .95, .5), leaf('bougain_leaf'), 2, .78 * s, look, low=-.4, up=-.4)


def trailing(b, x, y, t, s, look, ri, tails=5, L=.42, top=4):
    """Ivy: a low tuft in the pot, shoots that hang over its rim on the side one sees."""
    look = unit(look); a0 = math.atan2(look[1], look[0]); r = b.r; bush(b, (x, y, t + .045 * s), np.array((.130, .130, .080)) * s, leaf('ivy'), top, .72 * s, look, dark=core(), seg=(6, 3))
    for i in range(tails):
        a = a0 + (i - (tails - 1) / 2) * 1.9 / max(1, tails - 1) + r.normal(0, .08); d = np.array((math.cos(a), math.sin(a), 0)); l = L * s * r.uniform(.72, 1.15); R = ri * 1.28; o = np.array((x, y, t)); shoot(b, [o + d * ri * .3 + UP * .05 * s, o + d * R * .95 + UP * .075 * s, o + d * (R + .035 * s) + UP * .01 * s, o + d * (R + .045 * s) - UP * l * .5, o + d * (R + .02 * s + .02 * r.normal()) - UP * l], d + UP * .25 + look * .3, leaf('strand'), .92 * s)


def swaying(k):
    """The whole plant sways alike (it is tied to a wall or a lattice)."""
    def f(g):
        @functools.wraps(g)
        def h(b, *a, **q):
            with sway(b, k=k): return g(b, *a, **q)
        return h
    return f


@swaying(.4)
def climber(b, path, y, m, width=.5, size=1.25, step_=.36):
    """Ivy flat on a wall that looks to -y, along the points path (x, z) from the top down."""
    r = b.r; P = np.asarray(path, float); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); n = max(2, round(s[-1] / step_ * 1.7))
    for i in range(n): t = (i + .5) / n; w = width * (.55 + .45 * math.sin(t * 9 + 1)) * (1 - .55 * t); x, z = np.interp(t * s[-1], s, P[:, 0]), np.interp(t * s[-1], s, P[:, 1]); card(b, (x + w * (-.5 if i % 2 else .5) * r.uniform(.5, 1.1), y - .02 - .03 * (i % 3) - .01 * r.random(), z), (r.normal(0, .7), 0, -1), (r.normal(0, .10), -1, r.normal(.06, .08)), m, size * (1.12 - .35 * t) * r.uniform(.88, 1.12), (0, -.85, .45))


@swaying(.8)
def arbour(b, x0, x1, y0, y1, z, look, rows=3, grapes=6, hang=7):
    """Vine on a pergola: large clusters on top, some below it, shoots and grapes along the edges one sees."""
    r = b.r; look = unit(look); m, st, gr = leaf('vine'), leaf('vine_strand'), leaf('grapes'); cx = round((x1 - x0) / .50)
    for j in range(rows):
        for i in range(cx): x = x0 + (x1 - x0) * (i + .5 + .3 * (j % 2) + r.normal(0, .12)) / cx; y = y0 + (y1 - y0) * (j + .5 + r.normal(0, .12)) / rows; card(b, (x, y, z + .10 + .07 * r.random()), (*look[:2] * 1.0 + r.normal(0, .5, 2), 0), UP * .85 + look * .55 + r.normal(0, .14, 3), m, 1.42 * r.uniform(.88, 1.1), UP * .8 + look * .5)
    for i in range(cx): x = x0 + (x1 - x0) * (i + .5) / cx; card(b, (x + r.normal(0, .06), y0 + .02, z + .02 - .05 * r.random()), (r.normal(0, .4), -.1, -1), look + (0, look[1], .1), m, .98 * r.uniform(.85, 1.15), look + UP * .5)
    for i in range(3): card(b, (x0 - .02, y0 + (y1 - y0) * (i + .5) / 3, z + .02), (-.1, r.normal(0, .4), -1), (-1, -.35, .35), m, 1.05, (-.8, -.3, .5))
    for i in range(cx // 2): card(b, (x0 + (x1 - x0) * (i + .5) / (cx // 2), y0 + (y1 - y0) * r.uniform(.25, .75), z - .10), r.normal(0, 1, 3), (-.45, -.35, -1), m, 1.35, (-.3, -.4, -.7))
    for i in range(hang): x = x0 + (x1 - x0) * (i + .5 + r.normal(0, .15)) / hang; l = r.uniform(.30, .62); shoot(b, [(x, y0 + .06, z + .06), (x + .02, y0 - .05, z + .03), (x + .03, y0 - .06, z - l * .5), (x + r.normal(0, .03), y0 - .05, z - l)], (-.35, -.9, .3), st, 1.05)
    for i in range(grapes): x = x0 + (x1 - x0) * (i + .3 + .4 * r.random()) / grapes; y = y0 + r.uniform(.02, .5); card(b, (x, y, z - .19), UP, (look[0], look[1], .05), gr, 1.15, look)


@swaying(.5)
def boxful(b, x0, x1, y, z, look, cols=('red', 'pink'), size=.86, deep_=.12, side=2):
    """Geraniums in a long box; z: its upper edge."""
    L = x1 - x0; m = (x0 + x1) / 2; q = np.array((L * .47, deep_, .105)); n = max(3, round(L / .19)); bush(b, (m, y, z + .055), q, leaf('geranium'), n, size, look, dark=core(), heart=.74, seg=(6, 3), rear=1); [heads(b, (m, y, z + .09), q, leaf(c), max(2, round(L / .26 / len(cols))), size, look, .0) for c in cols]
    for i in range(side): x = x0 + L * (i + .5 + .25 * b.r.normal()) / side; s = -1 if look[1] < 0 else 1; shoot(b, [(x, y, z + .02), (x + .01, y + s * deep_ * .8, z + .02), (x + .02, y + s * (deep_ * .86 + .01), z - .12), (x + .02, y + s * deep_ * .86, z - .30)], (.05, s, .3), leaf('strand'), .74)


@swaying(.6)
def hedge(b, x0, x1, y, z, h, m, look, size=1.36, low=.25):
    """Climbing flowers on a lattice: dense along its top, long and short tails below."""
    r = b.r; W = x1 - x0; k = max(3, round(W / .33)); done = 0
    for i in range(k):
        x = x0 + W * (i + .5) / k; q = .5 + .5 * math.sin(x * 1.9 + .7) * math.sin(x * .7 + .4); d = (.30 + .70 * q) * (h - low); c = max(1, round(d / .40))
        for j in range(c): card(b, (x + r.normal(0, .07), y - .05 - .05 * (j % 2) - .03 * r.random(), z + h + .06 - d * (j + .25) / c + r.normal(0, .03)), (r.normal(0, .6), 0, 1 if j == 0 else -1), unit((look[0] * .35 + r.normal(0, .12), -1, .30 + .3 * (j == 0))), m, size * (1.08 - .30 * j / max(1, c)) * r.uniform(.9, 1.12), (-.15, -.75, .55)); done += 1
    return done


# ---------------------------------------------------------------------------------------------------- cut flowers of the flower seller
def _cut(s, x, y, R, kind, a, b, w, r):
    """One blossom, seen from above and a little from the front."""
    g = r.uniform(0, 360)

    def ring(m, q, L, br, sq, sh='petal', a=a, b=b):
        for k in range(m): u = g + 360 * k / m + r.normal(0, 60 / m); v = math.radians(u); s.leaf(x + q * R * math.sin(v), y + q * R * math.cos(v), u, L * R * r.uniform(.92, 1.08), sh, a, b, w * br, sq, .2, 0., vein=0)
    if kind == 'rose': [ring(*q) for q in ((6, .32, .72, .60, 1.7), (5, .22, .62, .80, 1.7), (4, .12, .48, 1.0, 1.8), (3, .02, .34, 1.14, 1.9))]; s.dot(x, y, .09 * R, a, a, w * .5)
    elif kind == 'daisy': ring(14, .16, .86, 1., .62); s.dot(x, y, .30 * R, '#dc9f1a', '#f0bf30', w)
    elif kind == 'gerbera': ring(17, .18, .84, .80, .62); ring(13, .12, .58, 1.06, .62); s.dot(x, y, .24 * R, '#5a2f1a', '#7a4a22', w); s.dot(x, y, .10 * R, '#d9b45a', '#d9b45a', w)
    elif kind == 'carn': [ring(*q, 'geranium') for q in ((9, .44, .52, .62, 1.), (8, .30, .48, .82, 1.), (6, .14, .42, 1.0, 1.), (3, .02, .32, 1.12, 1.))]
    elif kind == 'sun': ring(15, .34, .72, .82, 1.5, 'blade'); ring(13, .34, .60, 1.05, 1.4, 'blade'); s.dot(x, y, .44 * R, '#2f1c10', '#4a2d16', w); [s.dot(x + .36 * R * math.sin(k * .7), y + .36 * R * math.cos(k * .7), .07 * R, '#8a5a20', '#a8742c', w) for k in range(9)]
    elif kind == 'lilac':
        for k in range(46): q = r.random(); s.dot(x + r.normal(0, .34 * R) * (1.25 - q), y + R * (2.1 * q - 1.0), .17 * R * (1.2 - .5 * q), a, b, w * r.uniform(.72, 1.18))
    else:                                                                                  # tulip: a cup of three petals in front of two
        v = r.normal(0, 9)
        for o, br, sq in ((-19, .58, 1.), (19, .62, 1.), (-9, .84, 1.05), (10, .92, 1.05), (0, 1.10, .95)): s.leaf(x + .014 * R * o, y - .95 * R, v + o + r.normal(0, 2), 2.0 * R, 'laurel', a, b, w * br, 1.42 * sq, .3, 0., vein=0)


def p_bunch(kind, cols, n=10, R=.045, G=('#3a6428', '#7fa445')):
    """A whole bunch as one looks down on it: leaves around and between the blossoms, the upper ones in front."""
    def f(seed):
        s = Spray(.36, .36, 330, seed); r = s.r; y0 = .175
        for m, q, L, br in ((13, .070, .098, .46), (11, .060, .088, .74), (7, .030, .080, .95)):
            for k in range(m): u = 360 * (k + r.random() * .6) / m; v = math.radians(u); s.leaf(q * math.sin(v), y0 + q * math.cos(v), u + r.normal(0, 9), L * r.uniform(.85, 1.12), 'blade' if kind == 'tulip' else 'laurel', *G, br, 1.1, vein=.25)
        for i in range(n - 1, -1, -1):
            q = .118 * math.sqrt((i + .5) / n); v = i * 2.39996 + seed; x, y = q * math.sin(v), y0 + .006 + q * math.cos(v); a, b = cols[(i + seed) % len(cols)]; _cut(s, x, y, R * r.uniform(.92, 1.10), kind, a, b, r.uniform(.90, 1.06) * (1. + 1.5 * (y - y0)), r)
        return s.done()
    return f


RED, PINK, WHITE, YELLOW, VIOLET, ORANGE = ('#8f0f18', '#c9222a'), ('#d06a8c', '#efa3b8'), ('#e9e2d2', '#fbf7ee'), ('#d99a14', '#f3c63a'), ('#6b4a9c', '#a07fc6'), ('#cf5a1c', '#ee8a34')
BUNCH = dict(rose_red=('rose', [RED]), rose_pink=('rose', [PINK, WHITE]), rose_tea=('rose', [('#d8941c', '#f6cd52')]), tulip=('tulip', [RED, YELLOW], 11, .043), tulip_pink=('tulip', [('#b03a72', '#e07aa4'), VIOLET], 11, .043), daisy=('daisy', [WHITE], 11, .042), gerbera=('gerbera', [ORANGE, PINK, YELLOW], 8, .052),
             carn=('carn', [('#c02a5a', '#e8648a'), WHITE], 10, .045), sun=('sun', [YELLOW], 7, .058), lilac=('lilac', [VIOLET], 9, .052))


def bunch_(k, dens=2.2):
    """dens: how much finer than wood and tin around it the picture is (a blossom is 8 cm wide)"""
    def f(): m = sprays('kp_b_' + k, p_bunch(*BUNCH[k]), 2, 13, (.36, .36), soft=.38, rough=.6, spec=.12, w=1.25, relief=1.4); m.dens = dens; return m
    return once('bunch_' + k, f)


def bunch(b, x, y, z, k, s=1., look=(0, -.72, .69)):
    """Cut flowers in a pail whose rim is at z: one large card domed towards the viewer, smaller ones left, right and behind."""
    look = unit(look); m = bunch_(k); r = b.r; c = np.array((x, y, z + .085 * s)); dark = core(); dark.dens = .5; ball(b, c - (0, 0, .03 * s), np.array((.085, .085, .080)) * s, dark, int(r.integers(999)), 6, 3); sd = unit(np.cross(look, UP)); i = int(r.integers(2))
    card(b, c + look * .060 * s, UP + sd * r.normal(0, .25), look + r.normal(0, .05, 3), m, s * r.uniform(.94, 1.04), look * .6 + UP * .5, i, dome=.13)
    for q in (-1, 1): d = unit(sd * q + look * .35 + UP * .12); card(b, c + d * .070 * s - UP * .012, UP + r.normal(0, .2, 3), d, m, .80 * s, d * .7 + UP * .5, 1 - i, dome=.12)
    d = unit(-look * (1, 1, 0) + UP * .75); card(b, c + d * .055 * s, UP * .4 + r.normal(0, .3, 3), d, m, .82 * s, d * .5 + UP * .6, i)


KINDS = dict(geranium=geranium, hydrangea=hydrangea, basil=basil, oleander=oleander, lemon=lemon, olive=olive, bougain=bougain)


def potted(b, x, y, z, plant, kind='clay', s=1., look=(-.5, .75, .45), turn=None, size=1., n=9, **kw):
    """A pot with its plant; size: of the plant against the pot."""
    t, ri = pot(b, x, y, z, kind, s, float(b.r.uniform(-14, 14)) if turn is None else turn, n)
    with sway(b, t, .70 * s * size):
        if plant == 'ivy': trailing(b, x, y, t, s * size, look, ri, **kw)
        else: KINDS[plant](b, x, y, t, s * size, np.asarray(look, float), **kw)


# ---------------------------------------------------------------------------------------------------- looking at them
def row_a(): return _row(('geranium', 'clay', {}), ('basil', 'tin:gold', {}), ('hydrangea', 'bucket:blue', {}), ('ivy', 'clay1', {}))
def row_b(): return _row(('oleander', 'bucket:white', {}), ('lemon', 'clay2', dict(s=1.25)), ('olive', 'tin:green', {}), ('bougain', 'glazed:turquoise', {}))


def _row(*L):
    from shape import B
    b = B('row', 5)
    for i, (p, k, kw) in enumerate(L): potted(b, .62 * i, 0, 0, p, k, look=(-.45, -.75, .45), **kw)
    return b


def smaller(path, quality):
    """Saves the pictures of a part file again with less quality: leaves have five times the edges of a wall and hide what is lost."""
    import io, json, struct
    from PIL import Image
    from graft import read
    J, D = read(path); P_ = {J['images'][i]['bufferView'] for i in range(len(J['images']))}; out = bytearray(); a = os.path.getsize(path)
    for i, v in enumerate(J['bufferViews']):
        o = v.get('byteOffset', 0); d = D[o:o + v['byteLength']]
        if i in P_: f = io.BytesIO(); Image.open(io.BytesIO(d)).save(f, 'WEBP', quality=quality, method=6); d = min(d, f.getvalue(), key=len)
        out += b'\0' * (-len(out) % 4); v['byteOffset'], v['byteLength'] = len(out), len(d); out += d
    out += b'\0' * (-len(out) % 4); J['buffers'][0]['byteLength'] = len(out); js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(out)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(out), b'BIN\0') + bytes(out))
    print(f'{path}: {a / 1024:.0f} → {os.path.getsize(path) / 1024:.0f} KB')


if __name__ == '__main__' and sys.argv[1] == 'smaller': smaller(sys.argv[2], int(sys.argv[3]))
elif __name__ == '__main__':
    from PIL import Image, ImageDraw
    from look import Look
    light(Look('balat')); tiles = []
    for n in (sys.argv[2:] or LEAF):
        m = leaf(n)
        for p, Q in list(zip(m.pics, m.cut_))[:2]:
            a = p[..., 3:4]; im = Image.fromarray((np.clip(p[..., :3] * (a * .74 + .26), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)); w, h = im.size; d = ImageDraw.Draw(im); q = [(u * w, (1 - v) * h) for u, v in (Q if not m.long else [(x[0], x[2]) for x in Q] + [(x[1], x[2]) for x in Q[::-1]])]; d.line(q + q[:1], fill='#ffe040', width=2); mk = Image.new('L', im.size, 0); ImageDraw.Draw(mk).polygon(q, fill=1); mk = np.asarray(mk) > 0; k = p[..., 3] > .5; d.text((3, 2), f'{n} {len(q)} full {k[mk].mean():.2f} kept {k[mk].sum() / k.sum():.2f}', fill='white'); im.thumbnail((300, 300)); tiles.append(im)
    W = 6; H = (len(tiles) + W - 1) // W; sh = Image.new('RGB', (W * 304, H * 304), '#50585c'); [sh.paste(t, (i % W * 304, i // W * 304)) for i, t in enumerate(tiles)]; sh.save(sys.argv[1] + '/pots_sprays.jpg', quality=88); print(sh.size)
