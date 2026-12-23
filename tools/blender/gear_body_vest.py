"""The four chest protectors, moulded with gear_body_relief.py: 'yaris' = tall race vest, 'hafif' = slim and short, 'zirh' = full armour with lapping plates and shoulder cups,
'retro' = glossy white nineties roost guard. Numbers: millimetres on the shell, u from the middle line, v up from the hips."""
from gear_body_relief import *
from gear_body_parts import Item, flip, vent  # noqa: F401
from gear_body_tex import MARK

qt, qb = (lambda v: float(quarter(v))), quarter_back                          # shoulder line, from the middle of the front and of the back
P0 = lambda p, *a: poly(p, *a)


# --------------------------------------------------------------------------------------------------------------------- shared
K = float(os.environ.get('GEAR_K', 2.9))                                       # pixels per mm; fewer for a quick look


def sides(name, k=0, extra=0, band=0):
    """The sheet, the item and the two half charts of a vest: the back at the top, the front turned by half a turn below it, so that both shoulders find room; extra: mm on the right, band: mm between them for more charts."""
    k = k or K; w, h = (int(math.ceil(x / 16)) * 16 for x in ((471 + extra) * k, (443 + band) * k)); S = Sheet(w, h); I = Item(None); I.name = name
    return S, I, Relief(S, 'back', (-3, 266, 92, 545), (4, 2), k, 1, 1), Relief(S, 'front', (-3, 266, 78, 545), (2 + 468 * k, h - 2), k, -1, -1)


def vest(p0, p1, qt=qt, v0=497, v1=541):
    """Outline of a vest half: neck p0, shoulder, arm hole p1; -> (outline that runs on past the middle of the shoulder, where the mesh ends)."""
    m = [v1 + (v0 - v1) * i / 6 for i in range(7)]; a, b = np.array(p0[-1][:2]), np.array(p1[0][:2]); A, B = np.array([qt(v1), v1]), np.array([qt(v0), v0]); e = lambda P, Q: Q + (Q - P) / np.linalg.norm(Q - P) * 26
    return half([*p0, (*A, 0), (*e(a, A), 0), (*e(b, B), 0), (*B, 0), *p1]), half([*p0, *[(qt(v) + 1.4, v, 0) for v in m], *p1])


def armpit(q):
    """Skin weights of the front half: its outer edge goes along with the shirt, which is pushed forward by the arms on the bars."""
    q = np.asarray(q, float); T = shell('torso', WEAR[0]); e = sstep(90, 150, np.abs(q[:, 0])); k = (.95 * sstep(375 - 145 * e, 445 - 145 * e, q[:, 1]))[:, None]; return T.weights(q, 'front', 0) * (1 - k) + T.weights(q, 'front', True) * k


LOOSE = dict(baran=10.0)                                                       # wide flannel shirt: more room below the front plates
bow = lambda h, k, w: (lambda u, v: h + k * (1 - np.clip(u / w, 0, 1) ** 2))
flat = lambda h: (lambda u, v: h + 0 * u)
YB = lambda pts: (lambda v: np.interp(v, *np.array(sorted(pts), float).T))


def finish(I, *halves, **k):
    for s in halves:
        q = qt if s.side == 'front' else qb; s.use(); s.mesh(wall=lambda p: p[0] > q(p[1]) - 1 and p[1] > 488, **k)
        for p in s.bake(I, weights=armpit if s.side == 'front' else None): p.fit = (lambda r, q: LOOSE.get(r, 0) * sstep(330, 400, q[:, 1]) * sstep(520, 480, q[:, 1])) if s.side == 'front' else None
        print('  ', s.side, s.tris, 'triangles', len(s.pits), 'openings per half', flush=True)


PITCH, OPEN, SLOPE = 21.5, 11.5, .52                                           # one set of slanted vents runs over all plates of a side
MATT, SATIN, GLOSS = .74, .50, .24


def slats(r, zone, floor, v0, code=2, pitch=PITCH, open_=OPEN, slope=SLOPE, shade=.62, rad=2.4, notch=None, **k):
    """notch: (u, v0, v1) = between these heights the vents end at u."""
    for C in gills(zone, pitch, open_, slope, v0, **k):
        if notch and C[:, 0].max() > notch[0] and notch[1] < C[C[:, 0] > notch[0]][:, 1].mean() < notch[2]:
            C = clip_half(C, np.array([-1.0, 0]), -notch[0])
            if len(C) < 3 or np.ptp(C[:, 0]) < 14: continue
            C = tidy(C)
        r.opening(C, floor, rad, .9, 4.5, 'net', code, shade)


def cover(r, pitch=2.9, a=.80):
    """Stretch mesh drawn over the soft foam."""
    q = (slice(0, None), slice(0, None)); d = r.dist; r.net(q, np.clip(-d - 6, 0, 1) * a, 's', .95, .88, pitch); r.O += (1 - r.O) * .5


def framed(r, P, top, w=8.0, drop=1.7, code=0, rough=MATT, c=1.8, line=None, inner=None, soft=1.3, hmax=36):
    """Plate with a raised flat border and a sunk field; line: colour of a thin inlay beside the border. -> the outline of the field"""
    r.plate(P, top, c, c * .9, code=code, rough=rough, hmax=hmax, turn=23); f = inner if inner is not None else off(P, -w); r.step(f, -drop, soft, None, None, shade=.10)
    if line is not None: r.groove(off(f, -soft - 1.6), 1.5, -.35, True, .3, None, line, .42)
    return f


def chevrons(r, y, w, h, tilt, code=1, rough=.34, lap=5.0, v=.55, groove=True):
    """Ridge of segments that lap over each other downwards. y: their upper edges and the last lower one; w(v): half width."""
    n = len(y) - 1
    for i in range(n - 1, -1, -1):
        a, b = y[i], y[i + 1] - (lap if i < n - 1 else 0); wa, wb = float(w(a)), float(w(b)); P = half([(0, a, 2), (wa * .8, a, 3), (wa, a - 4, 3), (wb, b + v * wb, 2), (wb * .2, b, 2), (0, b, 1)]); top = lambda u, vv, a=a, b=b: h + tilt * np.clip((a - vv) / (a - b), 0, 1) - np.maximum(u - 3, 0) * .16
        r.plate(P, top, 1.1, .9, 5.0, code, rough, hmax=30, turn=34, loops=2)
        if groove: r.groove(np.array([(wb * .62, b + v * wb * .62 + 4.5), (0, b + 4.5), (-wb * .62, b + v * wb * .62 + 4.5)]), 1.1, -.5)


def frame_at(path, t):
    c = spline(path).astype(float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; T = unit(np.gradient(c, axis=0)); p = np.array([np.interp(t, l, c[:, i]) for i in (0, 1)]); d = unit(np.array([np.interp(t, l, T[:, i]) for i in (0, 1)])); return p, d, np.array([-d[1], d[0]])


def rect(path, t, l, w, r=2.5):
    p, d, n = frame_at(path, t); return ccw(round_poly([p - d * l / 2 - n * w / 2, p + d * l / 2 - n * w / 2, p + d * l / 2 + n * w / 2, p - d * l / 2 + n * w / 2], r))


def slider(r, path, t, w, l=19.0, up=3.4, code='k', rough=.42):
    """Ladder buckle that sits across a strap: two bars, the strap runs through its windows."""
    p, d, n = frame_at(path, t); h = float(np.median(r.look(np.array([p + n * x for x in (-w * .3, 0, w * .3)])))); r.plate(rect(path, t, l, w + 9, 3.2), h + up, 1.3, 1.1, 6.0, code, rough, turn=46, hmax=60, loops=2)
    for s in (-1, 1): r.opening(rect(path, t + s * l * .21, l * .20, w - 1, .8), h - .3, .8, .5, 5, None, 'k', real=False, rough=.8)


def shoulder(r, path, w=36, t0=4.0, end=30.0, code='k', stripe=(11.5, 2.2, 2), at=26.0, soft=9.0):
    """Woven strap over the shoulder: comes out from under the plate, runs through a buckle; its sewn end lies on top."""
    r.webbing(path, w, 1.7, t0, code=code, soft=soft, stripe=stripe); r.webbing(path, w - 3, 1.5, at - 4, at + end, code=code, soft=2.0, seam=True); p, d, n = frame_at(path, at + end - 6); r.stitch(rect(path, at + end - 8, 9, w - 9, .5), step=3.0, code=None) if False else None; slider(r, path, at, w)


def wing(r, P, zone, floor, v0, top=13.2, line=None, **k): f = framed(r, P, top, 7.0, 1.5, line=line); slats(r, zone, floor, v0, **k); return f


def seams(r, L):
    for l in L: r.groove(np.array(l, float), 1.6, -.9, clip=r.dist + 9); r.stitch(np.array(l, float) + [2.4, 0], False, code=None, step=3.6)


def side_strap(S, I, at, k, uf, ub, v, w, hf, hb, hm=5.0, t=34.0, stripe=(13.0, 2.4, 2), code='k', ends=False):
    """Elastic strap between the front and the back plate, on a chart of its own: woven, with a ladder buckle; it stretches between the two plates, the shirt below goes along (bodygear.js)."""
    e = qt(v) + qb(v) - ub; a, b, y = uf + t - 10, uf + t + 10, w / 2 + 4.5; r = Relief(S, 'front', (uf - 13, e + 13, v - y - 6, v + y + 6), at, k, 1, 1, swap=True); top = lambda u, vv: hm + (hf - hm) * (1 - sstep(8, 46, u - uf)) + (hb - hm) * (1 - sstep(8, 46, e - u)) - .012 * (vv - v) ** 2 * (w / 40) ** -2
    o = poly([(uf - 6, v - w / 2, 0), (a, v - w / 2, .5), (a, v - y, 2.5), (b, v - y, 2.5), (b, v - w / 2, .5), (e + 6, v - w / 2, 0), (e + 6, v + w / 2, 0), (b, v + w / 2, .5), (b, v + y, 2.5), (a, v + y, 2.5), (a, v + w / 2, .5), (uf - 6, v + w / 2, 0)], .5); r.body(o, None, top, .9, .80, code, thin_=2.2); q = (slice(0, None), slice(0, None)); c = r.cov(r.dist); r.weave(q, c * (np.abs(r.V - v) < w / 2), r.U, r.V - v, w, 2.3, .05, stripe)
    path = [(uf - 6, v), (e + 6, v)]; tl = (uf + t - 6, uf + t + 38); r.step(poly([(tl[0], v - w / 2 + 1.5), (tl[1], v - w / 2 + 1.5), (tl[1], v + w / 2 - 1.5), (tl[0], v + w / 2 - 1.5)], 1.5), 1.4, .6, None, None, True); r.stitch(poly([(tl[1] - 11, v - w / 2 + 5), (tl[1] - 3, v - w / 2 + 5), (tl[1] - 3, v + w / 2 - 5), (tl[1] - 11, v + w / 2 - 5)], .5), code=None, step=3.0); slider(r, path, t + 6, w, 18)

    if ends:                                                               # sewn on, a box of stitches with a cross
        for x in (uf - 3, e - 9): B = poly([(x, v - w / 2 + 4), (x + 12, v - w / 2 + 4), (x + 12, v + w / 2 - 4), (x, v + w / 2 - 4)], .5); r.stitch(B, code=2, step=3.0); r.stitch(np.array([(x, v - w / 2 + 4), (x + 12, v + w / 2 - 4)]), False, code=2, step=3.0); r.stitch(np.array([(x + 12, v - w / 2 + 4), (x, v + w / 2 - 4)]), False, code=2, step=3.0)

    def ww(q):
        q = np.asarray(q, float); W = np.zeros((len(q), len(BONES)))
        for s in (1, -1): m = (q[:, 0] * s) >= 0; x = sstep(uf + 6, e - 6, np.abs(q[m, 0]))[:, None]; W[m] = armpit([(uf * s, v)]) * (1 - x) + shell('torso', WEAR[0]).weights([(ub * s, v)], 'back') * x
        return W
    r.mesh(tol=.7, size=40, edge=(22, 30)); r.bake(I, weights=ww, name='side strap'); print('   strap', r.tris, 'triangles'); return r


def clip_plate(r, P, top, inlay, screws, code=0):
    """Hard end piece that holds a side strap: satin, screwed, with a small coloured inlay."""
    r.plate(P, top, 1.8, 1.5, 6.0, code, .46, turn=34, hmax=40); r.step(off(P, -4.5), -.8, .8, None, .60, shade=.1); r.plate(inlay, top + .4, .9, .7, 4.0, 2, .30, turn=60, hmax=60, loops=2)
    for c in screws: r.screw(c, 3.3)


# --------------------------------------------------------------------------------------------------------------------- yaris
def yaris():
    """Six-sided centre plates with slanted vents and a ridge of lapping segments, blades that run up into the shoulder straps, side wings with the clips of the elastic straps."""
    S, I, b, f = sides('chest_yaris', band=48); k = b.k
    # ---- back
    b.body(*vest([(0, 490, 40), (50, 494, 40), (100, 511, 20)], [(189, 488, 16), (175, 440, 34), (172, 396, 40), (188, 344, 40), (199, 300, 40), (196, 236, 44), (178, 172, 44), (138, 132, 44), (70, 112, 60), (0, 107, 60)], qb)); cover(b); b.tape(a=.12)
    cen = half([(0, 479, 14), (47, 479, 13), (61, 468, 11), (99, 387, 13), (97, 364, 14), (81, 308, 50), (52, 147, 14), (38, 128, 13), (0, 124, 14)]); bl = P0([(102, 484, 9), (150, 480, 12), (163, 444, 16), (160, 402, 24), (141, 352, 13), (124, 341, 11), (113, 354, 11), (111, 386, 16), (78, 460, 12)]); wi = P0([(112, 326, 14), (148, 334, 16), (178, 310, 18), (187, 284, 20), (184, 228, 22), (166, 182, 20), (142, 160, 18), (80, 147, 14), (69, 156, 11), (96, 298, 22)])
    BS = [(118, 446), (128, 474), (143, 499), (168, 515), (qb(518), 518), (qb(518) + 60, 518)]; shoulder(b, BS, 36, 6, 34, at=56); b.foam(off(b.full, -12), keep=[cen, bl, wi, rect(BS, 90, 150, 38)])
    framed(b, cen, bow(14.5, 3.4, 90), 8.5, 1.6, line=2); slats(b, [(29, 466), (50, 466), (87, 387), (84, 362), (69, 306), (40, 149), (33, 139), (14, 139), (18, 250), (22, 400), (28, 430)], 4.5, 143, least=15)
    chevrons(b, [452, 414, 370, 326, 282, 238, 194, 134], YB([(452, 15), (420, 16), (350, 15), (230, 12), (134, 7)]), 18.5, 3.0); bd = half([(0, 474, 4), (17, 474, 5), (22, 462, 6), (16, 436, 6), (0, 428, 5)]); b.plate(bd, 23.0, 1.5, 1.3, 6.0, 1, GLOSS); b.emblem(MARK, (0, 453), 13, .8)
    framed(b, bl, 14.0, 7.0, 1.5); slats(b, [(100, 470), (139, 467), (149, 440), (146, 405), (131, 366), (125, 364), (125, 388), (95, 456)], 4.5, 143)
    framed(b, wi, 13.6, 7.0, 1.5); slats(b, [(112, 313), (145, 320), (166, 303), (172, 282), (170, 232), (155, 192), (137, 174), (88, 161), (84, 166), (108, 296)], 4.5, 143, notch=(141, 212, 268)); clip_plate(b, P0([(147, 266, 9), (189, 266, 9), (191, 214, 9), (147, 214, 9)], 9), 19.5, P0([(171, 256), (181, 256), (182, 224), (171, 224)], 2.5), [(158.5, 254), (158.5, 226)])
    # ---- front
    f.body(*vest([(0, 450, 50), (48, 452, 30), (86, 472, 26)], [(182, 488, 16), (171, 440, 34), (171, 396, 36), (187, 342, 36), (200, 292, 34), (199, 216, 34), (188, 160, 32), (158, 124, 32), (108, 118, 50), (60, 100, 50), (0, 88, 60)])); cover(f); f.tape(a=.12)
    cen = half([(0, 430, 12), (44, 430, 13), (57, 420, 12), (90, 338, 14), (88, 316, 15), (72, 256, 50), (49, 138, 14), (37, 122, 13), (0, 118, 14)]); bl = P0([(92, 484, 9), (148, 480, 11), (160, 440, 16), (157, 396, 24), (139, 314, 13), (122, 300, 11), (110, 312, 11), (106, 346, 16), (70, 424, 13), (70, 438, 11)]); wi = P0([(106, 284, 14), (142, 296, 16), (176, 276, 18), (188, 250, 20), (186, 196, 22), (169, 160, 20), (140, 146, 16), (82, 140, 13), (72, 149, 11), (92, 256, 20)])
    FS = [(112, 440), (122, 470), (139, 496), (166, 514), (qt(518), 518), (qt(518) + 60, 518)]; shoulder(f, FS, 36, 6, 34, at=58); f.foam(off(f.full, -12), keep=[cen, bl, wi, rect(FS, 90, 150, 38)])
    framed(f, cen, bow(14.5, 5.0, 84), 8.5, 1.6, line=2); slats(f, [(17, 330), (76, 336), (75, 318), (60, 256), (37, 148), (32, 134), (12, 131), (14, 230)], 4.5, 126, least=15); slats(f, [(28, 416), (45, 416), (77, 336), (30, 332)], 4.5, 126, least=13); bd = half([(0, 412, 5), (17, 411, 7), (24, 392, 9), (18, 356, 8), (0, 344, 7)]); f.plate(bd, 22.5, 2.0, 1.6, 6.0, 1, GLOSS); f.step(off(bd, -3.2), -.5, .6, None, .30); f.emblem(MARK, (0, 379), 19, .8)
    framed(f, bl, 13.6, 7.0, 1.5); slats(f, [(92, 470), (137, 467), (147, 438), (143, 398), (129, 326), (122, 324), (118, 350), (82, 428), (82, 438)], 4.5, 126)
    framed(f, wi, 13.2, 7.0, 1.5); slats(f, [(106, 272), (140, 282), (165, 268), (174, 248), (172, 200), (159, 172), (136, 159), (88, 154), (85, 158), (103, 256)], 4.5, 126, notch=(141, 212, 268)); clip_plate(f, P0([(147, 266, 9), (189, 266, 9), (191, 214, 9), (147, 214, 9)], 9), 19.0, P0([(171, 256), (181, 256), (182, 224), (171, 224)], 2.5), [(158.5, 254), (158.5, 226)])
    chevrons(f, [336, 292, 246, 200, 128], YB([(336, 12), (300, 12), (128, 6)]), 19.5, 2.6); finish(I, b, f, tol=.85, gap=7); side_strap(S, I, (96 * k, 215 * k), k, 183, 184, 240, 38, 14.0, 14.5); return S, dict(chest_yaris=(I, 'Chest'))


def pad(r, P, top, holes=True, c=4.0, code='s', rough=.88, pitch=12.5, rad=3.0, seam=True):
    """Soft foam pad with a round edge, punched holes of one size, a seam round it."""
    r.plate(P, top, c, c * .9, 5.0, code, rough, round_=True, wear=0, hmax=24, turn=22); r.O += 0
    if holes: r.foam(off(P, -2), pitch, rad, 3.6, clear=4.0)
    if seam: r.stitch(off(P, 3.6), code=None, step=3.6)


# --------------------------------------------------------------------------------------------------------------------- hafif
def hafif():
    """Slim vest: thin foam under stretch mesh, soft punched pads, one slim vented plate in front and behind, narrow straps."""
    S, I, b, f = sides('chest_hafif', band=48); k = b.k
    b.body(*vest([(0, 484, 40), (46, 488, 36), (96, 511, 20)], [(181, 488, 16), (162, 440, 34), (154, 396, 40), (158, 340, 44), (158, 290, 40), (146, 236, 40), (116, 194, 40), (62, 170, 50), (0, 164, 60)], qb), h=6.6, r=3.3); cover(b, 2.7); b.tape(6.0, a=.12)
    cen = half([(0, 470, 12), (40, 470, 13), (54, 460, 12), (88, 384, 14), (86, 364, 15), (72, 312, 50), (46, 196, 13), (34, 184, 12), (0, 180, 12)]); up = P0([(102, 480, 11), (138, 477, 13), (147, 440, 18), (140, 396, 30), (142, 358, 16), (114, 344, 13), (104, 352, 12), (104, 384, 18), (76, 456, 13)]); lo = P0([(100, 326, 13), (142, 341, 16), (144, 296, 24), (134, 250, 20), (106, 216, 20), (76, 203, 13), (69, 212, 12)])
    BS = [(119, 440), (128, 472), (143, 499), (168, 515), (qb(518), 518), (qb(518) + 60, 518)]; pad(b, up, 10.6); pad(b, lo, 10.6); shoulder(b, BS, 27, 30, 30, stripe=(8.4, 1.8, 2), at=60, soft=5.0)
    framed(b, cen, bow(11.8, 2.8, 80), 7.0, 1.4, line=2); slats(b, [(17, 456), (43, 456), (76, 383), (74, 362), (61, 311), (36, 206), (29, 196), (10, 196), (13, 300), (17, 400)], 3.6, 196, pitch=20.0, open_=10.5, least=14); chevrons(b, [420, 380, 334, 288, 242, 191], YB([(420, 11), (340, 11), (191, 6)]), 15.0, 2.4)
    bd = half([(0, 462, 5), (16, 461, 6), (21, 447, 7), (15, 408, 6), (0, 400, 5)]); b.plate(bd, 19.0, 1.7, 1.4, 6.0, 1, GLOSS); b.emblem(MARK, (0, 432), 15, .8)
    f.body(*vest([(0, 440, 50), (46, 442, 34), (84, 466, 26)], [(174, 488, 16), (160, 440, 34), (156, 392, 40), (160, 338, 44), (158, 296, 40), (140, 254, 38), (104, 230, 38), (50, 216, 50), (0, 212, 60)]), h=6.6, r=3.3); cover(f, 2.7); f.tape(6.0, a=.12)
    cen = half([(0, 418, 12), (42, 418, 13), (55, 409, 12), (89, 336, 14), (87, 319, 14), (62, 242, 16), (50, 230, 12), (0, 226, 12)]); up = P0([(94, 476, 11), (132, 474, 13), (145, 438, 18), (142, 392, 30), (144, 342, 15), (114, 322, 13), (102, 332, 12), (101, 352, 16), (75, 422, 13)]); lo = P0([(100, 304, 12), (144, 323, 15), (143, 298, 18), (128, 262, 18), (102, 243, 16), (81, 238, 12), (77, 246, 11)])
    FS = [(112, 430), (122, 466), (139, 495), (166, 514), (qt(518), 518), (qt(518) + 60, 518)]; pad(f, up, 10.6); pad(f, lo, 10.6); shoulder(f, FS, 27, 30, 30, stripe=(8.4, 1.8, 2), at=62, soft=5.0)
    framed(f, cen, bow(11.8, 3.2, 80), 7.0, 1.4, line=2); slats(f, [(17, 312), (78, 330), (75, 316), (52, 246), (44, 240), (9, 240)], 3.6, 244, pitch=20.0, open_=10.5, least=14); slats(f, [(27, 404), (45, 404), (77, 334), (29, 322)], 3.6, 244, pitch=20.0, open_=10.5, least=13)
    bd = half([(0, 402, 5), (16, 401, 7), (23, 382, 9), (17, 346, 8), (0, 334, 7)]); f.plate(bd, 19.0, 2.0, 1.6, 6.0, 1, GLOSS); f.step(off(bd, -3.2), -.5, .6, None, .30); f.emblem(MARK, (0, 369), 18, .8)
    finish(I, b, f); side_strap(S, I, (96 * k, 218 * k), k, 142, 142, 292, 25, 8.6, 8.6, 4.0, stripe=(8.0, 1.8, 2), ends=True); return S, dict(chest_hafif=(I, 'Chest'))


# ---------------------------------------------------------------------------------------------------------------------- zirh
def arm_w(sd):
    def f(q): W = np.zeros((len(q), len(BONES))); W[:, BI['upperArm' + sd]] = 0.8; W[:, BI['clav' + sd]] = 0.2; return W
    return f


def cup_strap(S, I, x, y, k, v, w=22):
    """Elastic band round the upper arm that holds a shoulder cup; one chart for both arms."""
    U = 2 * float(np.interp(v, np.arange(-190, 372, 5.0), Shell.table['arm'][0]['quarter'])) - 40; r = Relief(S, 'back', (-3, U / 2 + 4, v - w / 2 - 4, v + w / 2 + 4), (x, y), k, 1, 1, 'armR', True); o = half([(0, v + w / 2, 0), (U / 2, v + w / 2, 0), (U / 2, v - w / 2, 0), (0, v - w / 2, 0)], .5); r.body(o, None, 2.2, .9, .8, 'k', thin_=2.0); q = (slice(0, None), slice(0, None)); r.weave(q, r.cov(r.dist), r.U, r.V - v, w, 2.3, .05, (w / 2 - 5.5, 1.6, 2)); r.mesh(tol=.7, size=30, edge=(16, 30)); return r


def zirh():
    """Full armour: centre plates in segments that lap over each other like tiles, blades, wings and shoulder cups with a lame."""
    S, I, b, f = sides('chest_zirh', 2.75 * K / 2.9, 152, 48); k = b.k
    b.body(*vest([(0, 490, 40), (50, 494, 40), (100, 511, 20)], [(189, 488, 16), (175, 440, 34), (172, 396, 40), (188, 344, 40), (199, 300, 40), (196, 236, 44), (178, 172, 44), (138, 132, 44), (70, 112, 60), (0, 107, 60)], qb)); cover(b); b.tape(a=.12)
    bl = P0([(102, 484, 9), (150, 480, 12), (163, 444, 16), (160, 402, 24), (141, 352, 13), (124, 341, 11), (113, 354, 11), (111, 386, 16), (78, 460, 12)]); wi = P0([(112, 326, 14), (148, 334, 16), (178, 310, 18), (187, 284, 20), (184, 228, 22), (166, 182, 20), (142, 160, 18), (80, 147, 14), (69, 156, 11), (96, 298, 22)]); BS = [(118, 446), (128, 474), (143, 499), (168, 515), (qb(518), 518), (qb(518) + 60, 518)]; shoulder(b, BS, 36, 6, 34, at=56)

    def tile(s, o, y1, y0, zone, v0, h=13.0, tilt=5.0, line=None):
        o = half(o); top = lambda u, v: h + tilt * np.clip((y1 - v) / (y1 - y0), 0, 1) + 3.0 * (1 - np.clip(u / 90, 0, 1) ** 2); framed(s, o, top, 7.5, 1.6, line=line); slats(s, zone, 4.5, v0, least=15, pitch=20.5, open_=11.0)
    for o, y1, y0, z in [([(0, 210, 8), (38, 214, 11), (61, 202, 11), (52, 140, 13), (40, 125, 12), (0, 119, 12)], 214, 119, [(14, 186), (35, 190), (47, 184), (40, 146), (32, 139), (11, 134)]), ([(0, 290, 8), (48, 296, 11), (76, 281, 11), (66, 212, 13), (57, 197, 12), (0, 178, 10)], 296, 178, [(16, 262), (43, 268), (62, 260), (53, 216), (47, 208), (14, 197)]), ([(0, 376, 8), (62, 381, 12), (94, 363, 12), (82, 292, 14), (72, 276, 12), (0, 254, 10)], 381, 254, [(18, 346), (54, 352), (79, 344), (68, 297), (61, 288), (17, 273)]), ([(0, 480, 12), (47, 480, 13), (61, 470, 12), (99, 388, 14), (95, 364, 13), (0, 338, 10)], 480, 338, [(22, 464), (49, 464), (85, 388), (81, 376), (19, 357)])]: tile(b, o, y1, y0, z, 143, line=2)
    chevrons(b, [452, 412, 366, 320, 276, 234, 192, 128], YB([(452, 15), (420, 16), (350, 15), (230, 12), (128, 7)]), 21.5, 3.2, lap=6.0); bd = half([(0, 474, 4), (17, 474, 5), (22, 462, 6), (16, 436, 6), (0, 428, 5)]); b.plate(bd, 25.5, 1.5, 1.3, 6.0, 1, GLOSS); b.emblem(MARK, (0, 453), 13, .8)
    framed(b, bl, 14.0, 7.0, 1.5); slats(b, [(100, 470), (139, 467), (149, 440), (146, 405), (131, 366), (125, 364), (125, 388), (95, 456)], 4.5, 143)
    framed(b, wi, 13.6, 7.0, 1.5); slats(b, [(112, 313), (145, 320), (166, 303), (172, 282), (170, 232), (155, 192), (137, 174), (88, 161), (84, 166), (108, 296)], 4.5, 143, notch=(141, 212, 268)); clip_plate(b, P0([(147, 266, 9), (189, 266, 9), (191, 214, 9), (147, 214, 9)], 9), 19.5, P0([(171, 256), (181, 256), (182, 224), (171, 224)], 2.5), [(158.5, 254), (158.5, 226)])
    f.body(*vest([(0, 450, 50), (48, 452, 30), (86, 472, 26)], [(182, 488, 16), (171, 440, 34), (171, 396, 36), (187, 342, 36), (200, 292, 34), (199, 216, 34), (188, 160, 32), (158, 124, 32), (108, 118, 50), (60, 100, 50), (0, 88, 60)])); cover(f); f.tape(a=.12)
    bl = P0([(92, 484, 9), (148, 480, 11), (160, 440, 16), (157, 396, 24), (139, 314, 13), (122, 300, 11), (110, 312, 11), (106, 346, 16), (72, 424, 13), (72, 438, 11)]); wi = P0([(106, 284, 14), (142, 296, 16), (176, 276, 18), (188, 250, 20), (186, 196, 22), (169, 160, 20), (140, 146, 16), (84, 140, 13), (76, 149, 11), (94, 256, 20)]); FS = [(112, 440), (122, 470), (139, 496), (166, 514), (qt(518), 518), (qt(518) + 60, 518)]; shoulder(f, FS, 36, 6, 34, at=58)
    for o, y1, y0, z in [([(0, 262, 8), (46, 266, 11), (75, 253, 11), (55, 142, 13), (42, 124, 12), (0, 117, 12)], 266, 117, [(14, 238), (41, 242), (60, 235), (43, 150), (34, 138), (11, 133)]), ([(0, 324, 8), (56, 329, 12), (91, 312, 12), (81, 262, 14), (72, 246, 12), (0, 228, 10)], 329, 228, [(17, 297), (50, 302), (77, 294), (68, 266), (61, 258), (15, 246)]), ([(0, 420, 12), (47, 420, 13), (60, 411, 12), (96, 336, 14), (92, 314, 13), (0, 288, 10)], 420, 288, [(29, 408), (47, 408), (82, 336), (78, 326), (18, 306), (20, 330)])]: tile(f, o, y1, y0, z, 126, line=2)
    bd = half([(0, 408, 5), (17, 407, 7), (24, 389, 9), (18, 354, 8), (0, 342, 7)]); f.plate(bd, 23.5, 2.0, 1.6, 6.0, 1, GLOSS); f.step(off(bd, -3.2), -.5, .6, None, .30); f.emblem(MARK, (0, 376), 19, .8)
    framed(f, bl, 13.6, 7.0, 1.5); slats(f, [(92, 470), (137, 467), (147, 438), (143, 398), (129, 326), (122, 324), (118, 350), (84, 428), (84, 438)], 4.5, 126)
    framed(f, wi, 13.2, 7.0, 1.5); slats(f, [(106, 272), (140, 282), (165, 268), (174, 248), (172, 200), (159, 172), (136, 159), (90, 154), (88, 158), (104, 256)], 4.5, 126, notch=(141, 212, 268)); clip_plate(f, P0([(147, 266, 9), (189, 266, 9), (191, 214, 9), (147, 214, 9)], 9), 19.0, P0([(171, 256), (181, 256), (182, 224), (171, 224)], 2.5), [(158.5, 254), (158.5, 226)])
    finish(I, b, f, tol=1.1, gap=8, size=40); side_strap(S, I, (96 * k, 215 * k), k, 183, 184, 240, 38, 14.0, 14.5)
    # shoulder cups: a dome with vents, a lame below it that moves with the arm; one design for both arms
    x0 = 470 * k; dome = lambda a, w, d=0: (lambda u, v: a - w * (u / 74) ** 2 - d * sstep(20, 76, v)); o = P0([(-58, 44, 18), (-30, 72, 22), (30, 72, 22), (58, 44, 18), (74, -4, 20), (62, -42, 14), (0, -60, 12), (-62, -42, 14), (-74, -4, 20)])
    c = Relief(S, 'front', (-82, 82, -68, 80), (x0, 2), k, 1, 1, 'armR', False); c.body(off(o, 4), None, dome(15, 11, 6), 3.2, .88, 's', under=(-2.0, 6.0)); c.tape(5.0, a=.12); g = dome(20.5, 11, 6); fr = framed(c, off(o, -2.5), g, 8.0, 1.6, line=2); z = [(-40, 46), (40, 46), (54, 2), (44, -26), (0, -40), (-44, -26), (-54, 2)]
    for sg in (1, -1):
        for C in gills(np.array([(9, 46), (38, 46), (54, 4), (44, -24), (9, -37)], float), 19.0, 10.0, .52, -44, least=15): c.opening(C * [sg, 1], lambda u, v: g(u, v) - 11, 2.4, .9, 4.5, 'net', 2, .62)
    l = Relief(S, 'front', (-76, 76, -58, 38), (x0, 2 + 170 * k), k, 1, 1, 'armR', False); ol = P0([(-62, 28, 12), (62, 28, 12), (67, -10, 14), (53, -33, 12), (0, -49, 12), (-53, -33, 12), (-67, -10, 14)]); l.body(off(ol, 3.4), None, dome(8.5, 7), 3.0, .88, 's', under=(-2.0, 6.0)); l.tape(5.0, a=.12); gl = lambda u, v: 13.5 - 7 * (u / 74) ** 2 - .05 * v; framed(l, off(ol, -2.5), gl, 7.0, 1.4); pl = P0([(-34, -8, 6), (34, -8, 6), (28, -22, 6), (0, -31, 6), (-28, -22, 6)]); l.plate(pl, lambda u, v: gl(u, v) + 1.6, 1.4, 1.2, 5, 1, GLOSS)
    for x in (-52, 52): l.screw((x, -4), 3.4)
    P = [('arm' + d, 'front', s, 94 * s) for d, s in (('R', 1), ('L', -1))]; c.use(); l.use(); c.mesh(tol=.7, size=40, edge=(18, 22)); l.mesh(tol=.7, size=46, edge=(20, 24)); c.bake(I, places=[(*q, 284, arm_w(q[0][-1])) for q in P], name='cup'); l.bake(I, places=[(*q, 236, arm_w(q[0][-1])) for q in P], name='lame'); print('   cup', c.tris, 'lame', l.tris)
    t = cup_strap(S, I, x0, 2 + 326 * k, k, 214); t.bake(I, places=[('arm' + d, 'front', 1, (94 + 2 * Q90(214)) * s, 0, 'upperArm' + d) for d, s in (('R', 1), ('L', -1))], name='arm strap'); return S, dict(chest_zirh=(I, 'Chest'))


Q90 = lambda v: float(quarter(v, 'arm'))


# --------------------------------------------------------------------------------------------------------------------- retro
def retro():
    """White nineties roost guard: smooth glossy shells with a rolled rim, louvres, rivets, a coloured shield in the middle, foam behind, webbing. Colour 0 = the plastic (bodygear.js feeds it with
    old ivory), 1 = main colour, 2 = second, 3 = accent."""
    S, I, b, f = sides('chest_retro', 2.75 * K / 2.9, 152, 48); k = b.k; b.tint = f.tint = (0, 1, 0)
    b.body(*vest([(0, 480, 40), (50, 486, 38), (98, 511, 20)], [(185, 488, 16), (174, 440, 34), (172, 396, 40), (164, 320, 50), (140, 244, 50), (108, 184, 40), (56, 150, 40), (0, 144, 50)], qb), h=7.0, r=3.4); cover(b, 3.1); b.tape(6.0)
    f.body(*vest([(0, 438, 50), (50, 442, 36), (84, 466, 26)], [(179, 488, 16), (171, 440, 34), (171, 386, 40), (164, 322, 46), (140, 252, 46), (104, 194, 40), (50, 166, 36), (0, 162, 50)]), h=7.0, r=3.4); cover(f, 3.1); f.tape(6.0)

    def shell_(s, out, ce, slots, riv, w=188.0):
        o = half(out); dome = lambda u, v: 11.0 + 9.0 * np.sqrt(np.clip(1 - (u / w) ** 2, 0, 1)); s.plate(o, dome, 3.4, 3.2, 6.0, 0, .20, round_=True, hmax=26, turn=16); q = s.win(o, 3); d = s.sd(o, q=q); z = 1.7 * np.clip(np.minimum((-d - 1.5) / 1.6, (9.5 + d) / 2.6), 0, 1); s.H[q] += z * (d < 0); s.E[q] -= z * (d < 0)          # rolled rim
        c = half(ce); s.step(c, 4.6, 5.0, None, None, True, hmax=28, turn=18); s.paint(s.cov(s.sd(off(c, -7.0))), 1, .22); s.groove(off(c, -7.0), 1.1, -.8, True); s.groove(off(c, -11.5), 1.6, -.25, True, .3, None, 3, .3)
        for P in slots:                                                    # louvres: the plastic rises behind every slot
            C, P = P, P0(P, 5); q = s.win(P, 16); d = s.sd(P, q=q); m = P.mean(0); up = sstep(-4, 9, s.V[q] - m[1] - .28 * (s.U[q] - m[0])); z = 4.0 * up * sstep(0, 1, np.clip(1 - np.maximum(d, 0) / 13, 0, 1)); s.H[q] += z; s.loop(off(P, 11), 40, 40, True); s.opening(np.array(C, float), 6.0, 4.0, 1.2, 4.0, 'net', 'k', 1.0)
        for x in riv: s.screw(x, 4.6)
    BS = [(118, 446), (133, 484), (150, 504), (172, 516), (qb(518), 518), (qb(518) + 60, 518)]; FS = [(114, 440), (130, 484), (147, 504), (171, 515), (qt(518), 518), (qt(518) + 60, 518)]; shoulder(b, BS, 32, 10, 32, stripe=(9.5, 2.2, 1), at=66, soft=6.0); shoulder(f, FS, 32, 10, 32, stripe=(9.5, 2.2, 1), at=70, soft=6.0)
    shell_(b, [(0, 466, 20), (52, 471, 26), (92, 490, 18), (149, 486, 20), (164, 446, 30), (163, 396, 40), (154, 318, 50), (131, 246, 50), (100, 196, 40), (50, 164, 36), (0, 160, 40)], [(0, 446, 14), (36, 446, 18), (52, 408, 30), (46, 320, 50), (32, 216, 18), (22, 202, 16), (0, 200, 14)], [[(68 - 2 * j, 434 - 47 * j), (140 - 8 * j, 456 - 47 * j), (138 - 8 * j, 441 - 47 * j), (67 - 2 * j, 417 - 47 * j)] for j in range(4)], [(136, 474), (150, 396), (112, 226), (50, 180)])
    shell_(f, [(0, 424, 20), (48, 428, 26), (84, 452, 22), (102, 474, 16), (147, 473, 18), (161, 436, 30), (160, 384, 40), (153, 322, 50), (130, 258, 46), (98, 210, 40), (46, 183, 36), (0, 179, 40)], [(0, 404, 14), (34, 405, 18), (49, 370, 28), (43, 300, 50), (31, 230, 18), (22, 218, 16), (0, 216, 14)], [[(65 - 2 * j, 398 - 45 * j), (136 - 7 * j, 420 - 45 * j), (134 - 7 * j, 405 - 45 * j), (64 - 2 * j, 382 - 45 * j)] for j in range(3)], [(130, 460), (147, 372), (108, 244), (46, 198)], 184.0)
    for s, c, z in ((b, (0, 284), 21), (f, (0, 332), 19)): s.emblem(MARK, c, z, 1.0, 0)
    finish(I, b, f, tol=.55); side_strap(S, I, (96 * k, 218 * k), k, 150, 148, 306, 26, 10.0, 10.0, 4.0, stripe=(8.0, 2.0, 1), ends=True)
    # big round shields on the arms
    x0 = 470 * k; o = P0([(-66, 38, 30), (-34, 74, 34), (34, 74, 34), (66, 38, 30), (70, -10, 36), (50, -66, 30), (0, -84, 36), (-50, -66, 30), (-70, -10, 36)]); c = Relief(S, 'front', (-80, 80, -94, 84), (x0, 2), k * .84, 1, 1, 'armR', False); c.tint = (0, 1, 0); c.body(off(o, 3.6), None, 6.0, 2.6, .88, 'k', under=(-2.0, 6.0)); c.tape(4.5); g = lambda u, v: 20 - 13 * (u / 74) ** 2 - 7 * sstep(20, 80, np.abs(v)); c.plate(off(o, -1), g, 3.4, 3.2, 6.0, 0, .20, round_=True, hmax=24, turn=16); q = c.win(o, 3); d = c.sd(off(o, -1), q=q); z = 1.6 * np.clip(np.minimum((-d - 1.5) / 1.6, (9.5 + d) / 2.6), 0, 1) * (d < 0); c.H[q] += z; c.E[q] -= z
    i = P0([(-40, 38, 24), (40, 38, 24), (44, -10, 26), (0, -56, 20), (-44, -10, 26)]); c.step(i, 4.0, 5.0, None, None, True); c.paint(c.cov(c.sd(off(i, -7))), 1, .22); c.groove(off(i, -7), 1.1, -.8, True); c.groove(off(i, -11.5), 1.6, -.25, True, .3, None, 3, .3)
    for x in ((-47, 46), (47, 46)): c.screw(x, 4.6)
    c.use(); c.mesh(tol=.7, size=40, edge=(18, 20)); c.bake(I, places=[('arm' + d, 'front', s, 94 * s, 268, arm_w(d)) for d, s in (('R', 1), ('L', -1))], name='shield'); t = cup_strap(S, I, x0, 2 + 326 * k, k, 214); t.bake(I, places=[('arm' + d, 'front', 1, (94 + 2 * Q90(214)) * s, 0, 'upperArm' + d) for d, s in (('R', 1), ('L', -1))], name='arm strap'); print('   shield', c.tris, 'arm strap', t.tris); return S, dict(chest_retro=(I, 'Chest'))


ALL = dict(chest_hafif=hafif, chest_yaris=yaris, chest_zirh=zirh, chest_retro=retro)
