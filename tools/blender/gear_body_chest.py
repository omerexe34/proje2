"""The four chest protectors, sculpted as relief (gear_body_sculpt.py): 'yaris' = tall race vest, 'hafif' = the same idea slim and short, 'zirh' = with plates that lap over
each other and shoulder cups, 'retro' = glossy white nineties roost guard. Numbers: millimetres on the shell, u from the middle line, v up from the hips."""
from gear_body_sculpt import *
from gear_body_tex import MARK

qt, qb = (lambda v: float(quarter(v))), quarter_back                          # shoulder line, from the middle of the front and of the back


# --------------------------------------------------------------------------------------------------------------------- shared
def sides(name, k=3.2, extra=0, soft=.04):
    """The sheet, the item and the two half charts of a vest: the back at the top, the front turned by half a turn below it, so that both shoulders find room; extra: mm on the right for more charts."""
    w, h = (int(math.ceil(x / 16)) * 16 for x in ((467 + extra) * k, 439 * k)); S = Sheet(w, h); S.mask[:14, w - 14:] = [0, 0, 1, 1]; S.o[:14, w - 14:] = [1, .3, 0]; I = Item(None); I.name = name
    return S, I, Sculpt(S, 'back', (-3, 262, 96, 545), (4, 2), k, 1, 1, soft=soft), Sculpt(S, 'front', (-3, 262, 82, 545), (2 + 464 * k, h - 2), k, -1, -1, soft=soft)


def vest(p0, p1, qt=qt, v0=499, v1=539):
    """Outline of a vest half: neck p0, shoulder, arm hole p1; -> (outline that runs on past the middle of the shoulder, where the mesh ends)."""
    m = [v1 + (v0 - v1) * i / 4 for i in range(5)]; a, b = np.array(p0[-1][:2]), np.array(p1[0][:2]); A, B = np.array([qt(v1), v1]), np.array([qt(v0), v0]); e = lambda P, Q: Q + (Q - P) / np.linalg.norm(Q - P) * 26
    return half([*p0, (*A, 0), (*e(a, A), 0), (*e(b, B), 0), (*B, 0), *p1]), half([*p0, *[(qt(v) + 1.4, v, 0) for v in m], *p1])


def armpit(q):
    """Skin weights of the front half: its outer edge goes along with the shirt, which is pushed forward by the arms on the bars."""
    q = np.asarray(q, float); T = shell('torso', WEAR[0]); e = sstep(90, 150, np.abs(q[:, 0])); k = (.95 * sstep(375 - 145 * e, 445 - 145 * e, q[:, 1]))[:, None]; return T.weights(q, 'front', 0) * (1 - k) + T.weights(q, 'front', True) * k


def finish(S, I, b, f, tol=1.6, lift=5.0, **k):
    f.H += (lift * sstep(110, 165, np.abs(f.U)) * sstep(250, 330, f.V) * sstep(480, 430, f.V)).astype(np.float32)          # room for the folds at the armpit
    for s, q in ((f, qt), (b, qb)): s.low(tol=tol, fine=(462, 21), **k); p = s.bake(I, weights=armpit if s is f else None, wall=lambda p: p[0] > q(p[1]) - 1 and p[1] > 490); p.fit = (lambda r, q: LOOSE.get(r, 0) * sstep(330, 400, q[:, 1]) * sstep(520, 480, q[:, 1])) if s is f else None; print(s.side, s.tris, 'openings', getattr(s, 'nh', 0), len(s.pits), flush=True)


def emblem(I, S, side, c, size, h0, h):
    """The only mark, a stepped bolt, as a raised part of its own."""
    p = I.part('torso', side, rigid=0.0); p.baked = True; plate(p, thin(ccw(round_poly(MARK * size + np.asarray(c, float), .5)), 60, 60), h, h0, .7, size=0, raw=True, uv=lambda q: np.tile([1 - 7 / S.W, 7 / S.H], (len(q), 1)))


def badge_(s, P):
    """Smooth field in the main colour for the mark."""
    d = s.sd(P); s.relief(1.6 * np.clip(-d / 2.2, 0, 1)); s.paint(s.cov(d + .3), 0, .36)


def taper(pts): y, w = np.array(sorted(pts)).T; return lambda v: float(np.interp(v, y, w))


def bow(h, k, w): return lambda u, v: h + k * (1 - np.clip(u / w, 0, 1) ** 2)


def chamfer(s, P, edge, top, w=9.0): return edge + (top - edge) * np.clip(-s.sd(P) / w, 0, 1)


def lines(s, L): [s.groove(np.array(l, float), 1.3, -1.1) for l in L]


def spine(s, sp, y0, pitch, h=20.0, step=3.6, code=1):
    """Ridge of overlapping segments."""
    s.plate(sp, lambda u, v: h - np.maximum(u - 6, 0) * .34, 1.2, code, .28, foot=1.0); d = s.sd(sp); t = ((s.V + .55 * np.abs(s.U) - y0) / pitch) % 1; e = np.clip(np.minimum(t * pitch / 1.6, (1 - t) * 1.1), 0, 1); s.relief(step * (e - .75) * np.clip(-d / 1.5, 0, 1)); s.O *= 1 - .5 * np.clip(1 - t * pitch / 3, 0, 1) * (d < 0)


def wings(s, front, dy, sv=0):
    """Side shell: smooth arm for the buckle between two sunk perforated fields, three slots, the pivot buckle itself."""
    P = lambda p, *a: poly([(x[0], x[1] + dy, *x[2:]) for x in p], *a); w = P([(105, 315, 12), (138, 328, 14), (176, 310, 14), (188, 285, 14), (186, 225, 14), (166, 189, 14), (74, 177, 12), (62, 187, 10), (90, 291, 20)] if front else [(108, 332, 12), (144, 342, 14), (180, 316, 14), (187, 288, 14), (184, 226, 14), (166, 174, 16), (144, 154, 14), (76, 142, 12), (65, 152, 10), (94, 308, 20)]); s.plate(w, chamfer(s, w, 10.2, 14.4), 1.6, 0, .40)
    top = P([(108, 306), (137, 317), (171, 300), (173, 294), (126, 280), (100, 288)] if front else [(112, 322), (141, 331), (172, 309), (175, 299), (124, 282), (104, 294)], 6); bot = P([(174, 214), (160, 202), (80, 191), (74, 198), (84, 228), (108, 234)] if front else [(174, 212), (158, 180), (140, 165), (84, 154), (78, 160), (92, 222), (110, 232)], 6)
    for z in (top, bot): s.field(z, -2.6, 5.0, (0, .72), .42); s.loop(off(z, .3)); s.grid(z, 8.6, 21, 3.6, 7.6, 4.0, (), None, .3, 2, fade=14, small=.34, real=2, rim=.6)
    for q in ([(157, 292), (159, 285), (127, 274), (121, 281)], [(107, 269), (113, 267), (112, 243), (105, 241)], [(122, 235), (127, 242), (161, 224), (159, 216)]): s.slot(P(q, 1.5), 5.0, real=False)
    s.plate(P([(190, 279), (156, 279), (139, 267), (139, 245), (156, 233), (190, 233)], 10), 20.5, 2.6, (1, .8), .22); s.relief(-2.0 * np.clip(-s.sd(P([(185, 274), (159, 274), (144, 264), (144, 248), (159, 238), (185, 238)], 7)) / 2.2, 0, 1)); hx = P([(174, 268), (154, 268), (148, 261), (148, 251), (154, 244), (174, 244)], 3); d = s.sd(hx); s.relief(3.0 * np.clip(-d / 4, 0, 1)); s.paint(s.cov(d), 1, .16)


LOOSE = dict(baran=10.0)                                                       # wide flannel shirt: more room below the front plates


def side_straps(I, vf, vb, uf=174, ub=178, w=38, h=(17, 13, 8, 6, 8, 13, 17), n=14, clip=False):
    """Elastic side straps: they stretch evenly between the front and the back plate; the shirt below goes along with them (bodygear.js)."""
    for s in (1, -1):
        e = qt(vf) + qb(vb) - ub; m = (vf + vb) / 2

        def w_(q, a=uf, b=e, s=s): k = sstep(a + 6, b - 6, np.abs(np.asarray(q, float)[:, 0]))[:, None]; return armpit([(uf * s, vf)]) * (1 - k) + shell('torso', WEAR[0]).weights([(ub * s, vb)], 'back') * k
        path = flip([(uf, vf), (uf + 22, vf + (m - vf) * .2), (qt(m), m), (e - 20, vb), (e, vb)], s); I.web('front', path, w, list(h), n, t=2.0, small=True, weights=w_, buckle_at=(*path[1], h[1] - 4) if clip else None, bang=0 if s > 0 else 180)


def shoulder_strap(s, path, w=44, patch=True, end=3):
    """Padded strap with webbing on top, over the shoulder: sewn end, a woven patch, quilted padding on the shoulder itself."""
    to = lambda h: (lambda u, v, Z: Z + (h - Z) * sstep(150, 190, u)); s.band(path, w + 7, 3.0, 3.0, 's', .8, weave=False, t0=end + 6, top=to(10.0), loops=False, stitch=False); d, t, x, L = s.band(path, w, 2.2, 1.2, 'k', .9, t0=end, top=to(12.0), weave=False)
    web = s.cov(d - w / 2) * (t > end); a, b = (27, 52) if patch else (1e3, 1e4); low = web * (t < a); mid = web * (t >= a) * (t < b); far = web * (t >= b); k = 2 * math.pi / 2.2; s.relief(.16 * low * np.cos(k * x) + .22 * mid * np.cos(k * t / 1.25 + math.pi * (np.floor(x / 2.0) % 2))); s.A += mid * .30 + low * .05; s.R += (.62 - s.R) * mid
    p, r = (np.abs(((t + g * x * 1.15) / 21.0) % 1 - .5) * 21 for g in (1, -1)); q = np.minimum(p, r); s.relief(far * (1.9 * np.clip(q / 4.2, 0, 1) ** .6 - .9)); s.O *= 1 - far * .4 * np.clip(1 - q, 0, 1)
    for y in (a, b): m = web * np.clip(1.3 - np.abs(t - y), 0, 1); s.relief(-.8 * m); s.O *= 1 - .4 * m


BB = [(0, 490, 30), (46, 494, 24), (98, 510, 18)], [(188, 487, 16), (175, 440, 26), (172, 396, 30), (186, 348, 26), (198, 306, 24), (196, 240, 24), (180, 176, 24), (142, 134, 26), (72, 112, 40), (0, 106, 60)], qb
FB = [(0, 450, 40), (46, 451, 22), (84, 470, 22)], [(182, 487, 16), (171, 440, 28), (171, 396, 30), (187, 342, 26), (200, 292, 24), (199, 216, 24), (188, 160, 22), (158, 122, 22), (108, 122, 40), (60, 100, 40), (0, 88, 60)]
BL = ((150, 388), (184, 366)), ((156, 372), (192, 346)), ((172, 340), (199, 330)), ((180, 208), (194, 190)), ((160, 158), (174, 146)), ((112, 146), (118, 118)), ((60, 134), (62, 106))
FL = ((153, 380), (184, 356)), ((158, 362), (194, 336)), ((174, 310), (202, 298)), ((184, 190), (198, 176)), ((160, 146), (172, 130)), ((108, 138), (112, 122)), ((58, 128), (60, 100))
BS = [(118, 454), (128, 480), (145, 501), (170, 515), (qb(518), 518), (qb(518) + 60, 518)]; FS = [(112, 449), (124, 476), (142, 498), (168, 514), (qt(518), 518), (qt(518) + 60, 518)]           # shoulder straps


NET = dict(rough=.36, fcode='k', frough=.5)                             # satin ribs, near black lattice between them
MESH, MESHF = (8.8, 36, 5.6, 12.0), (7.6, 31, 4.8, 10.4)                        # lattice: half pitch across, pitch along, half width and half height of an opening


def blades(b, f):
    """Upper plates that run up into the straps."""
    u = poly([(98, 494, 8), (152, 490, 12), (166, 446, 14), (162, 402, 20), (142, 352, 12), (124, 341, 10), (112, 354, 10), (110, 384, 14), (73, 468, 10)]); i = poly([(98, 482, 8), (142, 479, 10), (151, 444, 12), (147, 404, 16), (131, 364, 8), (124, 364, 8), (122, 390, 14), (90, 462, 14)]); b.frame(u, i, 10.5, 18.5, 11.0, **NET); b.grid(i, *MESH, 4.0, (), None, .30, 2, fade=15, small=.34, real=2)
    u = poly([(90, 490, 8), (152, 486, 10), (163, 440, 14), (160, 394, 20), (140, 310, 10), (122, 294, 10), (107, 306, 10), (103, 342, 12), (68, 424, 12), (67, 438, 10)]); i = poly([(91, 478, 8), (142, 474, 10), (150, 438, 12), (146, 392, 20), (130, 326, 8), (121, 318, 8), (116, 328, 8), (114, 350, 12), (80, 428, 10), (80, 440, 8)]); f.frame(u, i, 10.0, 18.0, 11.0, **NET); f.grid(i, *MESHF, 4.0, (), None, .30, 2, fade=14, small=.34, real=2)


# --------------------------------------------------------------------------------------------------------------------- yaris
def yaris():
    """Six-sided centre plates of moulded lattice between raised ribs, blades running up into the shoulder straps, side wings with pivot buckles, coloured lining."""
    S, I, b, f = sides('chest_yaris'); b.body(*vest(*BB)); f.body(*vest(*FB)); lines(b, BL); lines(f, FL); wings(b, 0, 0); wings(f, 1, -34); blades(b, f)
    cen = half([(0, 480, 10), (46, 480, 12), (61, 470, 10), (99, 384, 12), (97, 364, 12), (80, 308, 30), (52, 146, 12), (38, 128, 12), (0, 124, 10)]); inn = half([(0, 466, 10), (37, 466, 10), (47, 459, 8), (82, 380, 10), (81, 366, 10), (65, 306, 30), (38, 157, 10), (28, 144, 10), (0, 142, 10)]); b.frame(cen, inn, 11.0, 20.5, bow(11.0, 3.5, 80), **NET)
    sp = half([(0, 463, 4), (14, 462, 6), (17, 440, 10), (14, 330, 60), (9, 170, 10), (6, 148, 4), (0, 146, 4)]); b.grid(inn, *MESH, 4.0, [sp], None, .30, 2, fade=15, small=.34, real=2); spine(b, sp, 146, 53, code=0)
    cen = half([(0, 430, 10), (44, 430, 12), (56, 421, 10), (89, 338, 12), (87, 318, 12), (71, 256, 30), (48, 136, 12), (37, 121, 12), (0, 117, 10)]); inn = half([(0, 416, 10), (35, 416, 10), (43, 410, 8), (73, 336, 10), (72, 320, 10), (57, 256, 30), (35, 148, 10), (28, 138, 10), (0, 135, 10)]); f.frame(cen, inn, 12.0, 21.5, bow(12.0, 5.5, 74), **NET)
    badge = half([(0, 386, 4), (15, 380, 5), (19, 360, 5), (15, 338, 5), (0, 331, 4)]); f.grid(inn, *MESHF, 4.0, [badge], None, .30, 2, fade=17, small=.30, real=2); badge_(f, badge); f.slot(poly([(77, 246), (83, 245), (62, 162), (56, 163)], 2), 4.0, 1.4, 2, .9, real=False)
    shoulder_strap(b, BS); shoulder_strap(f, FS); finish(S, I, b, f); side_straps(I, 222, 256, w=44); emblem(I, S, 'front', (0, 359), 15, 17, 21.6); emblem(I, S, 'back', (0, 441), 9.5, 17, 21.6); return S, I


# --------------------------------------------------------------------------------------------------------------------- hafif
def hafif():
    """Slim vest: thin foam with soft perforated pads, one slim centre plate in front and behind, narrow straps."""
    S, I, b, f = sides('chest_hafif')
    b.body(*vest([(0, 484, 30), (44, 488, 22), (96, 510, 18)], [(180, 487, 16), (162, 440, 26), (155, 396, 36), (158, 340, 36), (158, 290, 30), (146, 236, 30), (116, 194, 30), (62, 170, 40), (0, 164, 50)], qb), h=6.4, r=3.0); f.body(*vest([(0, 440, 40), (46, 442, 24), (82, 464, 24)], [(174, 487, 16), (160, 440, 26), (156, 392, 34), (160, 338, 34), (158, 296, 30), (140, 254, 30), (104, 230, 30), (50, 216, 40), (0, 212, 50)]), h=6.4, r=3.0)
    soft = lambda s, p, holes=1, **k: (s.plate(poly(p), chamfer(s, poly(p), 7.4, 11.0, 6.0), 1.6, 's', .74), s.grid(off(poly(p), -5), 8.8, 30, 4.4, 9.0, 3.4, (), None, .30, 2, fade=16, small=.30, real=2, **k) if holes else None)
    soft(b, [(100, 484, 10), (142, 480, 12), (151, 440, 16), (144, 396, 30), (147, 356, 16), (112, 340, 12), (102, 348, 10), (102, 384, 14), (72, 460, 12)]); soft(b, [(98, 326, 10), (146, 344, 14), (148, 296, 20), (138, 250, 16), (106, 216, 16), (72, 204, 10), (66, 212, 10)])
    cen = half([(0, 470, 8), (40, 470, 12), (54, 460, 10), (88, 384, 12), (86, 366, 12), (72, 312, 30), (46, 196, 12), (34, 184, 10), (0, 180, 8)]); inn = half([(0, 458, 8), (33, 458, 9), (43, 450, 8), (73, 380, 9), (72, 367, 9), (59, 312, 30), (35, 206, 9), (27, 197, 8), (0, 195, 8)]); b.frame(cen, inn, 8.6, 15.5, bow(8.6, 3.0, 74), 2.8, **NET)
    badge = half([(0, 451, 4), (14, 446, 5), (18, 428, 5), (14, 408, 5), (0, 402, 4)]); b.grid(inn, *MESH, 3.4, [badge], None, .30, 2, fade=15, small=.34, real=2); badge_(b, badge)
    soft(f, [(94, 480, 10), (136, 477, 12), (149, 438, 16), (146, 392, 30), (150, 340, 14), (112, 318, 12), (101, 328, 10), (100, 350, 14), (72, 424, 12)]); soft(f, [(98, 304, 10), (150, 326, 14), (149, 298, 16), (132, 262, 16), (102, 242, 14), (78, 238, 10), (74, 246, 10)])
    cen = half([(0, 418, 8), (42, 418, 12), (55, 409, 10), (89, 336, 12), (87, 319, 12), (62, 242, 14), (50, 230, 10), (0, 226, 8)]); inn = half([(0, 406, 8), (35, 406, 9), (43, 400, 8), (74, 333, 9), (73, 321, 9), (50, 252, 10), (42, 244, 8), (0, 242, 8)]); f.frame(cen, inn, 8.6, 15.5, bow(8.6, 3.4, 74), 2.8, **NET)
    badge = half([(0, 372, 4), (15, 366, 5), (19, 346, 5), (15, 324, 5), (0, 317, 4)]); f.grid(inn, *MESHF, 3.4, [badge], None, .30, 2, fade=16, small=.30, real=2); badge_(f, badge)
    shoulder_strap(b, BS, 36, False); shoulder_strap(f, FS, 36, False); finish(S, I, b, f); side_straps(I, 292, 292, 134, 132, 25, (12, 11, 11, 10, 11, 11, 12), 14, True); emblem(I, S, 'front', (0, 345), 15, 13.6, 18.4); emblem(I, S, 'back', (0, 427), 14, 11.5, 15.8); return S, I


# ---------------------------------------------------------------------------------------------------------------------- zirh
def zirh():
    """The full version: centre plates in segments that lap over each other like tiles, blades, wings and shoulder cups with two lames."""
    S, I, b, f = sides('chest_zirh', 2.9, 152); b.body(*vest(*BB)); f.body(*vest(*FB)); lines(b, BL); lines(f, FL); wings(b, 0, 0); wings(f, 1, -34); blades(b, f)
    def tile(s, o, i, y1, y0, h=0.0, grid=True, sp=(), real=2, dv=0.0):
        t = np.clip((y1 - s.V) / (y1 - y0), 0, 1); o, i = half(o), half(i); s.frame(o, i, 10.0 + 4.5 * t + h, 17.5 + 4.0 * t + h, 10.0 + 3.0 * t + h, 3.0, **NET)
        if grid: s.grid(i, *(MESH if s.side == 'back' else MESHF), 4.0, sp, None, .30, 2, fade=13, small=.34, real=real, dv=dv)
    spi = lambda a, c, w: half([(0, a, 4), (w, a - 1, 5), (w + 2, (a + c) / 2, 14), (w * .55, c + 3, 4), (0, c, 3)])
    B = [([(0, 480, 10), (46, 480, 12), (61, 470, 10), (99, 386, 12), (95, 366, 10), (56, 350, 14), (0, 336, 6)], [(0, 465, 10), (36, 465, 10), (45, 458, 8), (79, 383, 9), (76, 374, 9), (50, 364, 12), (0, 352, 5)], 480, 336, (463, 356, 15)), ([(0, 366, 10), (60, 372, 10), (92, 356, 10), (80, 288, 12), (74, 276, 10), (44, 264, 12), (0, 252, 6)], [(0, 350, 8), (52, 356, 10), (74, 346, 8), (64, 291, 9), (60, 284, 8), (40, 277, 10), (0, 267, 5)], 372, 252, (334, 270, 13)), ([(0, 282, 10), (46, 288, 10), (74, 274, 10), (64, 208, 12), (58, 197, 10), (34, 187, 12), (0, 176, 6)], [(0, 264, 8), (40, 270, 8), (58, 262, 8), (49, 211, 8), (45, 205, 8), (30, 199, 10), (0, 190, 5)], 288, 176, (250, 193, 12)), ([(0, 204, 10), (36, 208, 10), (59, 196, 10), (50, 136, 12), (40, 124, 10), (0, 118, 8)], [(0, 188, 8), (30, 192, 8), (43, 184, 8), (36, 144, 8), (30, 137, 8), (0, 132, 6)], 208, 118, (174, 135, 10))]
    for o, i, y1, y0, z in B[::-1]: q = spi(*z); tile(b, o, i, y1, y0, 0, True, [q])
    for o, i, y1, y0, z in B: q = spi(*z); d = b.sd(q); b.plate(q, lambda u, v: 18.5 + 5.0 * np.clip((z[0] - v) / (z[0] - z[1]), 0, 1) - np.maximum(u - 5, 0) * .4, 1.2, 0, .36, foot=1.0)
    F = [([(0, 418, 10), (48, 418, 12), (61, 409, 10), (98, 334, 12), (94, 316, 10), (56, 300, 14), (0, 286, 6)], [(0, 403, 10), (37, 403, 10), (45, 397, 8), (78, 331, 9), (75, 322, 9), (50, 313, 12), (0, 301, 5)], 418, 286), ([(0, 316, 10), (56, 322, 10), (91, 306, 10), (80, 258, 12), (74, 248, 10), (44, 238, 12), (0, 228, 6)], [(0, 300, 8), (48, 306, 10), (72, 296, 8), (64, 263, 9), (59, 256, 8), (40, 251, 10), (0, 243, 5)], 322, 228), ([(0, 256, 10), (46, 260, 10), (76, 248, 10), (55, 140, 12), (45, 125, 10), (0, 117, 6)], [(0, 238, 8), (40, 242, 8), (58, 234, 8), (40, 148, 8), (33, 140, 8), (0, 133, 5)], 260, 117)]
    badge = half([(0, 386, 4), (15, 380, 5), (19, 360, 5), (15, 338, 5), (0, 331, 4)])
    for j, (o, i, y1, y0) in list(enumerate(F))[::-1]: tile(f, o, i, y1, y0, 0, True, [badge] if j == 0 else ())
    badge_(f, badge); shoulder_strap(b, BS); shoulder_strap(f, FS); finish(S, I, b, f, 1.9); side_straps(I, 222, 256, w=44); emblem(I, S, 'front', (0, 359), 15, 11, 15.6); emblem(I, S, 'back', (0, 441), 9.5, 17, 20.8)
    # shoulder cup: dome with a lattice window, two lames below it; one design for both arms
    k = S.W, 2.9; x0 = 470 * 2.9; dome = [(-58, 44, 12), (-30, 70, 16), (30, 70, 16), (58, 44, 12), (74, -4, 14), (64, -40, 10), (0, -58, 8), (-64, -40, 10), (-74, -4, 14)]; o = poly(dome); hh = lambda a, w, d=0: (lambda u, v: a - w * (u / 74) ** 2 - d * sstep(20, 74, v))
    c = Sculpt(S, 'front', (-81, 81, -66, 78), (x0, 2), 2.9, 1, 1, 'armR', False); c.body(off(o, 4), None, 3.0, 2.0, lambda u, v: 15 - 11 * (u / 74) ** 2 - 6 * sstep(20, 74, v), 3.0); g = hh(18, 11, 6)(c.U, c.V); i = poly([(-34, 44, 10), (34, 44, 10), (50, 2, 10), (42, -20, 8), (0, -34, 8), (-42, -20, 8), (-50, 2, 10)]); c.frame(o, i, g, g + 7.0, g + 1.5, 3.0, **NET); c.grid(i, *MESH, 4.0, (), None, .30, 2, fade=14, small=.34, real=2)
    l = Sculpt(S, 'front', (-74, 74, -56, 34), (x0, 2 + 166 * 2.9), 2.9, 1, 1, 'armR', False); o = poly([(-62, 26, 8), (62, 26, 8), (66, -10, 10), (52, -32, 8), (0, -48, 6), (-52, -32, 8), (-66, -10, 10)]); l.body(off(o, 3), None, 2.5, 2.0, lambda u, v: 9 - 7 * (u / 74) ** 2, 2.4); l.lines = []; g = 10.5 - 7 * (l.U / 74) ** 2 - .05 * l.V; l.plate(o, chamfer(l, o, g, g + 4.5, 10.0), 1.6, 0, .28, loops=(1, 0), hmax=70, turn=45); l.relief(-1.6 * np.clip(1.6 - np.abs(l.sd(o) + 14), 0, 1))
    c.low(tol=2.0, size=40); l.low(tol=2.2, size=46); P = [('arm' + d, 'front', s, 94 * s) for d, s in (('R', 1), ('L', -1))]; c.bake(I, -4, places=[(*q, 284, arm_w(q[0][-1])) for q in P]); l.bake(I, -3, places=[(*q, v, w(q[0][-1])) for q in P for v, w in ((240, arm_w), (200, lambda d: 'upperArm' + d))]); print('cup', c.tris, 'lame', l.tris)
    for d, s in (('R', 1), ('L', -1)): band(I.part('arm' + d, 'ang', 'BLACK', weights='upperArm' + d), 178, 80 * s, 22, 2.0, n=6)
    return S, I


# --------------------------------------------------------------------------------------------------------------------- retro
def retro():
    """White nineties motocross plastic. Colour 0 = the plastic (bodygear.js feeds it with old ivory), 1 = main colour, 2 = second, 3 = accent."""
    S, I, b, f = sides('chest_retro', 2.9, 152); b.tint = f.tint = (0, 1, 0)
    b.body(*vest([(0, 480, 30), (48, 486, 24), (98, 510, 18)], [(184, 487, 16), (174, 440, 26), (172, 396, 36), (164, 320, 44), (140, 244, 44), (108, 184, 30), (56, 150, 30), (0, 144, 40)], qb), lining=2.5, h0=4.0, h=7.0, code='k', line=1); f.body(*vest([(0, 438, 40), (48, 442, 24), (82, 464, 24)], [(178, 487, 16), (171, 440, 28), (171, 386, 34), (164, 322, 40), (140, 252, 40), (104, 194, 30), (50, 166, 26), (0, 162, 40)]), lining=2.5, h0=4.0, h=7.0, code='k', line=1)
    def shell(s, out, ce, slots, riv, w=188):
        o = half(out); dome = lambda u, v: 10.0 + 9.0 * np.sqrt(np.clip(1 - (u / w) ** 2, 0, 1)); s.plate(o, dome, 3.0, 0, .22); d = s.sd(o); s.relief(1.5 * np.clip(np.minimum(-d / 1.5 - .6, (8 + d) / 2.5), 0, 1)); c = half(ce); d = s.sd(c); s.H += (6.0 * sstep(0, 1, np.clip(-d / 9, 0, 1))).astype(np.float32); s.loop(off(c, .5)); s.loop(off(c, -8.5)); s.paint(s.cov(d + 10.5), 1, .24); s.relief(-.9 * np.clip(1.6 - np.abs(d + 10.5), 0, 1))
        for q in slots:
            q = poly(q, 6); d = s.sd(q); m = q.mean(0); up = sstep(-4, 9, s.V - m[1] - .28 * (s.U - m[0])); s.H += (4.2 * up * sstep(0, 1, np.clip(1 - np.maximum(d, 0) / 12, 0, 1))).astype(np.float32); s.slot(q, 4.0, 2.2, 'k', .9); s.loop(off(q, 11), hmax=60, turn=60)
        for x in riv: d = np.hypot(s.U - x[0], s.V - x[1]); s.relief(1.8 * np.sqrt(np.clip(1 - (d / 5.2) ** 2, 0, 1)) - .8 * np.clip(1.5 - np.abs(d - 6.2), 0, 1)); s.paint(s.cov(d - 5.2), 'k', .3)
    shoulder_strap(b, [(116, 452), (134, 488), (168, 514), (qb(518), 518), (qb(518) + 60, 518)], 34, False); shoulder_strap(f, [(116, 446), (131, 490), (168, 513), (qt(518), 518), (qt(518) + 60, 518)], 34, False)
    shell(b, [(0, 466, 14), (52, 471, 18), (92, 492, 14), (150, 490, 16), (167, 446, 24), (166, 396, 34), (156, 318, 46), (132, 246, 44), (100, 194, 30), (50, 162, 26), (0, 158, 20)], [(0, 446, 10), (36, 446, 14), (52, 408, 24), (46, 320, 40), (32, 216, 14), (22, 202, 12), (0, 200, 10)], [[(66 - 2 * k, 434 - 47 * k), (142 - 8 * k, 456 - 47 * k), (140 - 8 * k, 438 - 47 * k), (65 - 2 * k, 414 - 47 * k)] for k in range(4)], [(134, 476), (154, 404), (116, 224), (52, 178)])
    shell(f, [(0, 424, 14), (48, 428, 18), (84, 454, 16), (102, 478, 10), (148, 477, 14), (165, 436, 24), (164, 384, 34), (156, 322, 44), (132, 258, 40), (98, 208, 30), (46, 181, 26), (0, 177, 20)], [(0, 404, 10), (34, 405, 14), (49, 370, 22), (43, 300, 40), (31, 230, 14), (22, 218, 12), (0, 216, 10)], [[(63 - 2 * k, 398 - 45 * k), (138 - 7 * k, 420 - 45 * k), (136 - 7 * k, 403 - 45 * k), (62 - 2 * k, 379 - 45 * k)] for k in range(3)], [(128, 456), (150, 380), (110, 242), (48, 196)], 184)
    finish(S, I, b, f, 1.9)
    side_straps(I, 306, 306, 140, 138, 26, (12, 11, 11, 10, 11, 11, 12), 14, True); emblem(I, S, 'front', (0, 326), 17, 22, 29.0); emblem(I, S, 'back', (0, 344), 19, 21, 27.4)
    # big round shields on the arms
    o = poly([(-66, 38, 26), (-34, 74, 30), (34, 74, 30), (66, 38, 26), (70, -10, 30), (50, -66, 26), (0, -84, 30), (-50, -66, 26), (-70, -10, 30)]); c = Sculpt(S, 'front', (-78, 78, -92, 82), (470 * 2.9, 2), 2.9, 1, 1, 'armR', False); c.body(off(o, 3.5), None, 2.0, 4.0, 6.0, 2.4, 'k', line=1); c.plate(o, lambda u, v: 20 - 13 * (u / 74) ** 2 - 7 * sstep(20, 80, np.abs(v)), 3.0, 0, .22); d = c.sd(o); c.relief(1.4 * np.clip(np.minimum(-d / 1.5 - .6, (8 + d) / 2.5), 0, 1))
    i = poly([(-40, 38, 20), (40, 38, 20), (44, -10, 20), (0, -56, 16), (-44, -10, 20)]); d = c.sd(i); c.H += (4.5 * sstep(0, 1, np.clip(-d / 9, 0, 1))).astype(np.float32); c.loop(off(i, .5)); c.loop(off(i, -8.5)); c.paint(c.cov(d + 10.5), 1, .24); c.relief(-.9 * np.clip(1.6 - np.abs(d + 10.5), 0, 1))
    for x in ((-48, 44), (48, 44)): d = np.hypot(c.U - x[0], c.V - x[1]); c.relief(1.8 * np.sqrt(np.clip(1 - (d / 5.2) ** 2, 0, 1)) - .8 * np.clip(1.5 - np.abs(d - 6.2), 0, 1)); c.paint(c.cov(d - 5.2), 'k', .3)
    c.low(tol=2.0, size=40); c.bake(I, -4, places=[('arm' + d, 'front', s, 94 * s, 268, arm_w(d)) for d, s in (('R', 1), ('L', -1))]); print('cup', c.tris)
    for d, s in (('R', 1), ('L', -1)): band(I.part('arm' + d, 'ang', 'BLACK', weights='upperArm' + d), 190, 80 * s, 22, 2.0, n=6)
    return S, I


def arm_w(sd):
    def f(q): W = np.zeros((len(q), len(BONES))); W[:, BI['upperArm' + sd]] = 0.8; W[:, BI['clav' + sd]] = 0.2; return W
    return f


def band(p, v, a0, w, h=-2.0, t=1.6, n=10, gap=34):
    """Webbing around a limb, open under the plate that sits at angle a0."""
    a = np.linspace(a0 + gap, a0 + 360 - gap, n + 1); m = n + 1; s = np.linspace(0, 1, m) * 330
    for g, (d1, h1, v1, d2, h2, v2) in enumerate(((-w / 2, h + t, 19.2, w / 2, h + t, .8), (w / 2, h + t, 1.6, w / 2 - .3, h - 2, .8), (-w / 2 + .3, h - 2, 19.2, -w / 2, h + t, 18.4))): p.add(np.r_[np.c_[a, np.full(m, v + d1)], np.c_[a, np.full(m, v + d2)]], np.r_[np.full(m, h1), np.full(m, h2)], np.vstack([bk('web', s, np.full(m, v1)), bk('web', s, np.full(m, v2))]), [f for i in range(n) for f in ((i, i + 1, m + i), (i + 1, m + i + 1, m + i))], g)
    return p


ALL = dict(chest_hafif=hafif, chest_yaris=yaris, chest_zirh=zirh, chest_retro=retro)
