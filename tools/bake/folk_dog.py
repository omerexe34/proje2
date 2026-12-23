"""Folk, part 3: the big sandy shepherd dog with the dark muzzle. One body with fur in the relief, tongue, collar with a small bell; bones for spine, legs, ears, jaw, tongue and tail."""
import math
import numpy as np
import kit_crowd_body as K
from kit_crowd_body import F32, Sweep, V, box, capsule, ellipsoid, mesh, nrm, plane, rot_axis, smax, smin, sphere, step, vnormals
from kit_crowd_bake import Part
from folk_kit import Rig
from noise import cells, fbm
from look import lin

AR = lambda P: np.asarray(P, F32)
def mixc(a, b, t): return a + (np.asarray(b, F32) - a) * np.clip(t, 0, 1).astype(F32)[:, None]

SAND, SAND2, CREAM, DARK, BLACK = (lin(q) for q in ('#b98a57', '#74512f', '#dcc6a1', '#211814', '#14100e'))
EYE, EYE_R, LOOK = np.array((.1335, .0425, .0555)), .0172, nrm(V(.80, .56, .16))                                                    # eyeball in head space (left one) and where it looks
E1 = nrm(np.cross(V(0, 0, 1), LOOK)); E2 = np.cross(LOOK, E1); E1, E2 = E1 * math.cos(-.10) + E2 * math.sin(-.10), E2 * math.cos(-.10) - E1 * math.sin(-.10)          # along the lids (outwards, a little up) and across them
MUZZLE = [(.100, 0, .020), (.150, 0, .017), (.205, 0, .013), (.250, 0, .012), (.274, 0, .014)]
JAW = [(.030, 0, -.040), (.100, 0, -.058), (.170, 0, -.073), (.228, 0, -.080)]
EAR = [(.004, .060, .098), (.002, .087, .091), (.014, .0985, .050), (.028, .0955, -.002), (.036, .0905, -.030)]
LEGS = dict(F=[(.300, .105, .500), (.215, .112, .365), (.262, .106, .160), (.272, .106, .052), (.330, .106, .030)], B=[(-.315, .100, .510), (-.205, .128, .335), (-.395, .116, .195), (-.372, .114, .052), (-.314, .114, .030)])
RAD = dict(F=[.090, .066, .046, .041], B=[.122, .074, .041, .040])
TAIL = [(-.425, 0, .585), (-.520, 0, .660), (-.560, 0, .775), (-.505, 0, .880), (-.395, 0, .905), (-.330, 0, .850)]
HEAD, PITCH, HS = V(.490, 0, .800), 10.0, 1.22


class Dog:
    def __init__(s, fine=.0042):
        s.fine = fine; s.R = rot_axis(V(0, 1, 0), math.radians(PITCH)); r = s.rig = Rig(); b = r.bone
        for n, p, at in (('hips', None, (-.30, 0, .55)), ('spine', 'hips', (-.10, 0, .60)), ('chest', 'spine', (.12, 0, .58)), ('neck', 'chest', (.33, 0, .63)), ('head', 'neck', HEAD)): b(n, p, at)
        b('jaw', 'head', s.h((.050, 0, -.020))); b('tongue', 'jaw', s.h((.186, .002, -.056))); b('tongue2', 'tongue', s.h((.226, .005, -.072)))
        for S, m in (('L', 1), ('R', -1)): b('ear' + S, 'head', s.h((.020, .074 * m, .082)))
        p = 'hips'
        for i in range(5): b(f'tail{i}', p, TAIL[i]); p = f'tail{i}'
        for k, (top, par) in dict(F=('up', 'chest'), B=('up', 'hips')).items():
            for S, m in (('L', 1), ('R', -1)):
                q = [V(x, y * m, z) for x, y, z in LEGS[k]]; b('up' + k + S, par, q[0]); b('low' + k + S, 'up' + k + S, q[1]); b('paw' + k + S, 'low' + k + S, q[2]); b('toe' + k + S, 'paw' + k + S, q[3])
        s.parts = []; s.body(); s.tongue(); s.collar(); s.tag()
    def h(s, p): return HEAD + s.R @ np.asarray(p, float) * HS
    def loc(s, P): q = (np.asarray(P, float) - HEAD) @ s.R / HS; q[:, 0] = np.where(q[:, 0] > .100, .100 + (q[:, 0] - .100) / .885, q[:, 0]); return AR(q)          # (the muzzle is a little shorter than its description)
    def extras(s): return dict(dog=1, ground=0.0)

    # ---- shape
    def headf(s, P):
        q = P.copy(); y = np.abs(q[:, 1]); q[:, 1] = y; d = ellipsoid(q, (.050, 0, .046), (.102, .080, .069)); d = smin(d, ellipsoid(q, (.058, .050, -.002), (.066, .035, .054)), .028); d = smin(d, ellipsoid(q, (.108, .031, .0835), (.030, .021, .0120)), .018)          # skull, cheeks, brows
        d = smin(d, s.muzzle(P), .020); d = smin(d, ellipsoid(q, (.205, .0265, -.010), (.054, .0165, .024)), .010); d = smax(d, -ellipsoid(q, (.158, .058, .050), (.024, .016, .016)), .014); d = d + .0028 * np.exp(-(y / .006) ** 2) * step(.02, .06, P[:, 0]) * step(.150, .115, P[:, 0]) * (P[:, 2] > .07)          # muzzle, lips that hang, a hollow under the eye, a furrow in the forehead
        v = q - EYE.astype(F32); er = np.sqrt((v * v).sum(1)); lid = np.maximum(er - .0210, -(v @ LOOK) - .004); d = smin(d, lid, .007); d = smax(d, -np.maximum(s.almond(q), er - .034), .0016); d = np.minimum(d, np.maximum(er - EYE_R, -(v @ LOOK) - .006))
        n = ellipsoid(q, (.2800, 0, .0305), (.0150, .0215, .0160)); n = smin(n, ellipsoid(q, (.2780, .0150, .0250), (.0110, .0095, .0110)), .004); n = smax(n, -capsule(q, (.2960, .0088, .0290), (.2840, .0185, .0235), .0042, .0022), .0015); n = n + .0014 * np.exp(-(y / .0016) ** 2) * (P[:, 2] < .034); d = smin(d, n, .0025); d = d + .0022 * np.exp(-(y / .0018) ** 2) * step(.262, .275, P[:, 0]) * (P[:, 2] < .016)          # wet nose with wings and slits, the groove below it
        jaw = Sweep(JAW, V(0, 0, 1), [(.020, .032, .046, .046, 2.2), (.014, .026, .037, .037, 2.3), (.0115, .0185, .0285, .0285, 2.4), (.0085, .0125, .0190, .0190, 2.2)], 40)(P); gap = smax(np.abs(P[:, 2] + .028 + .10 * P[:, 0]) - .010 - .05 * np.clip(P[:, 0] - .09, 0, .2), np.maximum(.092 - P[:, 0], y - .032), .004); d = smin(d, jaw, .018); d = smax(d, -gap, .004)
        for a, b, w in s.teeth(): d = np.minimum(d, capsule(q, a, b, w, .0014))
        return smin(d, s.earf(q), .006)
    def muzzle(s, P): return Sweep(MUZZLE, V(0, 0, 1), [(.050, .036, .058, .058, 2.2), (.036, .038, .0435, .0435, 2.4), (.0305, .037, .0385, .0385, 2.5), (.0265, .032, .0335, .0335, 2.4), (.0150, .022, .0230, .0230, 2.2)], 40)(P)
    def teeth(s): return ((.250, .0225, -.016), (.252, .0225, -.0320), .0044), *(((x, .0300, -.022), (x, .0290, -.0285), .0042) for x in (.196, .180, .163)), *(((.262, y, -.016), (.264, y, -.0232), .0028) for y in (.0045, .0125))
    def almond(s, q): v = q - EYE.astype(F32); a, b = v @ E1, v @ E2; k = np.clip(1 - (np.abs(a) / .0182) ** 2.0, 0, 1); return np.maximum(np.maximum(b - .0136 * k, -b - .0108 * k), -(v @ LOOK)) * .9          # the slit between the lids (negative inside)
    def earf(s, q): return Sweep(EAR, V(1, 0, 0), [(.030, .034, .0110, .0110, 2.2), (.040, .041, .0080, .0080, 2.4), (.036, .036, .0054, .0054, 2.4), (.021, .021, .0044, .0044, 2.3), (.006, .006, .0036, .0036, 2)], 40)(q)
    def bodyf(s, P):
        q = P.copy(); y = np.abs(q[:, 1]); q[:, 1] = y
        t = Sweep([(-.440, 0, .555), (-.375, 0, .560), (-.260, 0, .560), (-.120, 0, .565), (.020, 0, .550), (.150, 0, .530), (.260, 0, .535), (.345, 0, .560), (.390, 0, .580)], V(0, 0, 1), [(.050, .070, .058, .058, 2), (.110, .118, .124, .124, 2.1), (.130, .122, .148, .148, 2.2), (.126, .126, .154, .154, 2.2), (.136, .160, .172, .172, 2.2), (.166, .192, .184, .184, 2.2), (.164, .182, .168, .168, 2.1), (.118, .122, .116, .116, 2.1), (.062, .070, .064, .064, 2)], 200); d = t(P)
        n = Sweep([(.250, 0, .580), (.360, 0, .655), (.450, 0, .740), (.520, 0, .810)], V(-.6, 0, .8), [(.122, .160, .146, .146, 2), (.124, .138, .140, .140, 2), (.106, .106, .120, .120, 2), (.070, .064, .086, .086, 2)], 120); d = smin(d, n(P), .05)
        for k, sh in (('F', .035), ('B', .05)):
            L, R = LEGS[k], RAD[k]; l = capsule(q, L[0], L[1], R[0], R[1]); l = smin(l, capsule(q, L[1], L[2], R[1] * .92, R[2]), .02); l = smin(l, capsule(q, L[2], L[3], R[2], R[3]), .012); a = V(*L[3]); pw = ellipsoid(q, a + V(.026, 0, -.014), (.066, .048, .036)); toes = np.full(len(P), 1., F32)
            for i, yy in enumerate((-.027, -.009, .009, .027)): toes = smin(toes, ellipsoid(q, a + V(.062 - .010 * abs(i - 1.5), yy, -.024), (.0285, .0112, .0205)), .0012)
            for i, yy in enumerate((-.027, -.009, .009, .027)): c_ = a + V(.086 - .010 * abs(i - 1.5), yy, -.027); toes = np.minimum(toes, capsule(q, c_, c_ + V(.015, 0, -.012), .0052, .0022))          # claws
            l = smin(l, smin(pw, toes, .006), .012); l = smax(l, .002 - P[:, 2], .006)
            if k == 'F': l = smin(l, ellipsoid(q, (.250, .100, .455), (.090, .058, .115)), .03)
            else: l = smin(l, ellipsoid(q, (-.300, .100, .420), (.100, .060, .130), rot_axis(V(0, 1, 0), math.radians(-24))), .03); l = smin(l, sphere(q, (-.412, .116, .200), .024), .012)
            d = smin(d, l, sh)
        tl = Sweep(TAIL, V(0, 1, 0), [(.050, .050, .047, .047, 2), (.060, .064, .054, .054, 2), (.068, .080, .060, .060, 2), (.064, .080, .058, .058, 2), (.046, .054, .043, .043, 2), (.008, .008, .008, .008, 2)], 140); return smin(d, tl(P), .025)
    # the lie of the hair: from the nose backwards, down the legs, along the tail
    def flow(s, P):
        x, y, z = P.T; f = np.stack([-np.ones(len(P)), 0 * y, -.30 + 0 * z], 1); leg = step(.42, .30, z)[:, None]; f = f * (1 - leg) + V(-.12, 0, -1) * leg; T = AR(TAIL); a = ((P[:, None] - (T[:-1] + T[1:])[None] / 2) ** 2).sum(-1); i = a.argmin(1); tl = (step(.115, .085, np.sqrt(a.min(1))) * step(-.40, -.46, x))[:, None]; f = f * (1 - tl) + nrmr(T[1:] - T[:-1])[i] * tl; nk = (step(.26, .40, x) * step(.60, .70, z))[:, None]; f = f * (1 - nk) + V(-.75, 0, -.65) * nk; ch = (step(.27, .37, x) * step(.72, .62, z) * step(.30, .40, z))[:, None]; f = f * (1 - ch) + V(-.10, 0, -1) * ch; return AR(nrmr(f))
    def hair(s, P, f, fine=520, n=4, d=.0035, seed=3):
        """Hair that lies along f: noise blurred along the lie of the hair. fine: hairs per metre across, 2 n d: length of a lock. → about -1 … 1"""
        o = np.zeros(len(P), F32)
        for i in range(-n, n + 1): o += fbm(AR(P + f * (d * i)), fine, 1, .5, seed)
        return (o / (2 * n + 1) - .5) * 1.55 * math.sqrt(2 * n + 1)
    def whole(s, P):
        far = plane(P, HEAD + V(-.16, 0, -.10), (-.75, 0, -.6)); d = s.bodyf(P); near = far < .30; hd = np.full(len(P), 1., F32); hd[near] = s.headf(s.loc(P[near])) * HS; d = smin(d, hd, .035); hq = s.loc(P); x, y, z = P.T; fur = step(.09, -.03, hq[:, 0]) * step(.07, .20, z)
        amp = .0008 * step(.16, .32, x) * step(.54, .62, z) * step(.46, .38, x) + .0012 * step(-.42, -.47, x) * step(.56, .62, z) + .0008 * step(-.34, -.42, x) * step(.30, .38, z) * step(.54, .46, z); i = np.nonzero((np.abs(d) < .02) & (fur * amp > 1e-4))[0]          # tufts at the neck, the thighs and the tail; elsewhere the coat is short and lies close
        if len(i): f = s.flow(P[i]); d = np.array(d); d[i] -= (fur * amp)[i] * s.hair(P[i], f, 62, 3, .016, 5)
        return d

    def body(s):
        A, T = mesh(s.whole, V(-.70, -.24, -.01), V(.90, .24, 1.06), s.fine); A, T = K.components(A, T); s.add('body', A, T, s.fur, 7600, s.skin(A, T), keep=.4 + .6 * step(-.05, .05, s.loc(A)[:, 0]) + .3 * step(.09, .05, A[:, 2]))
    def fur(s, Q, X, N):
        P = AR(Q); q = s.loc(P); x, y, z = P.T; hx, hy, hz = q[:, 0], np.abs(q[:, 1]), q[:, 2]; qe = AR(np.stack([hx, hy, hz], 1)); f = s.flow(P); f = f - N * (f * N).sum(1)[:, None]; l_ = np.linalg.norm(f, axis=1, keepdims=True); f = AR(np.where(l_ > .12, f / (l_ + 1e-9), np.cross(N, (0, 1, 0)))); st = s.hair(P, f, 700, 5, .0028); st2 = s.hair(P, f, 210, 4, .0080, 8);          # (the hair lies in the skin, whatever way it turns)
        big = (fbm(P, 6, 3, .5, 5) - .5) * 2; head = step(-.02, .04, hx) * (z > .60); M = lambda c, d, k: mixc(c, d, k)
        c = np.tile(SAND, (len(P), 1)) * (1 + .10 * big)[:, None]; back = step(.56, .72, z + .06 * big) * step(-.70, -.40, x) * step(.46, .20, x); c = M(c, SAND2, back * (.46 + .10 * np.clip(st2, -1, 1))); low = step(.50, .36, z + .05 * big); c = M(c, CREAM, .62 * low); belly = step(.47, .41, z + .05 * big) * step(-.36, -.2, x) * step(.36, .24, x) * (np.abs(y) < .12); chest = step(.27, .36, x) * step(.70, .54, z) * np.exp(-(y / .085) ** 2); paw = step(.20, .10, z + .06 * big); c = M(c, CREAM * 1.05, np.maximum(np.maximum(.9 * belly, .92 * chest), .92 * paw)); c = M(c, CREAM, .22 * step(-.40, -.44, x) * step(.80, .68, z) * step(.50, .58, z) * (x > -.52)); tip = np.linalg.norm(P - AR(TAIL[-1]), axis=1); c = M(c, DARK, .72 * step(.13, .02, tip + .02 * st2))
        ear = np.clip(step(.0065, .0010, s.earf(qe)) * step(.112, .088, hz + .010 * st2) * (z > .6), 0, 1); mz = step(.118, .172, hx + .008 * st2 + .008 * big - .10 * np.clip(hz - .045, 0, .04)) * head; und = step(.075, .13, hx) * step(-.005, -.030, hz) * head; eyes = head * np.exp(-((hx - .132) / .034) ** 2 - ((hy - .043) / .024) ** 2 - ((hz - .056) / .021) ** 2); c = M(c, DARK, np.clip(np.maximum(np.maximum(.95 * mz, .95 * und), np.maximum(.93 * ear, .22 * eyes)), 0, .95)); c = M(c, SAND2 * .8, .45 * head * np.exp(-(hy / .010) ** 2) * step(.080, .110, hz) * (hx < .12)); c = M(c, CREAM, .70 * head * np.exp(-((hx - .122) / .012) ** 2 - ((hy - .030) / .011) ** 2) * (hz > .076))          # light spots over the eyes: raised brows
        k = np.where(hx > .16, .55, 1.) * np.where(z < .05, .6, 1.); c = c * np.clip(1 + k * (.34 * st + .11 * st2), .35, 1.8)[:, None]; hgt = k * (.00030 * st + .00022 * st2); ro = np.full(len(P), .84, F32)
        t_ = z < .062; a = np.where(x > 0, LEGS['F'][3][0], LEGS['B'][3][0]); yy = np.abs(y) - np.where(x > 0, LEGS['F'][3][1], LEGS['B'][3][1]); gr = t_ * step(.040, .056, x - a) * np.exp(-(np.minimum(np.abs(yy), np.minimum(np.abs(yy - .018), np.abs(yy + .018))) / .0020) ** 2); c = c * (1 - .62 * gr)[:, None]; i_ = np.clip(np.round((yy + .027) / .018), 0, 3); claw = (z < .034) & (x - a > .0845 - .010 * np.abs(i_ - 1.5)) & (np.abs(yy + .027 - .018 * i_) < .0062); c = np.where(claw[:, None], lin('#2b2320'), c); ro = np.where(claw, .4, ro); c = np.where(((z < .006) & (N[:, 2] < -.5))[:, None], BLACK * 1.8, c)
        nose = (hx > .262) & (np.minimum(ellipsoid(qe, (.2800, 0, .0305), (.0158, .0222, .0168)), ellipsoid(qe, (.2780, .0150, .0250), (.0118, .0103, .0118))) < .0006); c = np.where(nose[:, None], BLACK * (1 + .5 * fbm(P, 420, 1, .5, 2))[:, None], c); hole = nose & (capsule(qe, (.2960, .0088, .0290), (.2840, .0185, .0235), .0052, .0030) < 0); c = np.where(hole[:, None], BLACK * .15, c); ro = np.where(nose, .16, ro); hgt = np.where(nose, .0005 * (fbm(P, 700, 1, .5, 4) - .5), hgt)
        v = qe - EYE.astype(F32); er = np.sqrt((v * v).sum(1)); al = s.almond(qe); front = (v @ LOOK) > 0; eye = (np.abs(er - EYE_R) < .0012) & front & (al < .0006) & (z > .6); rim = (er < .0262) & front & (al < .0017) & ~eye & (z > .6); c = np.where(rim[:, None], lin('#3a281c'), c); ro = np.where(rim, .35, ro); a, b = v @ E1, v @ E2; an = np.hypot(a, b) / .0126; ic = lin('#a4622a') * (.55 + .75 * fbm(np.stack([np.arctan2(b, a) * 3, an, 0 * a], 1).astype(F32), 1.5, 2, .5, 3))[:, None]; ey = np.where((an < 1)[:, None], ic * (1 - .7 * step(.72, 1, an))[:, None], lin('#a8917c')); ey = np.where((an < .44)[:, None], BLACK * .15, ey); ey = ey * (1 - .35 * step(.0055, .0125, b))[:, None]; ey = np.where(((np.hypot(a + .0034, b - .0046) < .0031) | (np.hypot(a - .0040, b + .0040) < .0013))[:, None], .95, ey); c = np.where(eye[:, None], ey, c); ro = np.where(eye, .08, ro)
        mouth = (hx > .096) & (hy < .0335) & (np.abs(hz + .028 + .10 * hx) < .0135 + .05 * np.clip(hx - .09, 0, .2)) & (z > .55); c = np.where(mouth[:, None], lin('#8a3a3b') * np.interp(hx, [.09, .22], [.45, 1.])[:, None], c); ro = np.where(mouth, .30, ro); tooth = np.min([capsule(qe, a, b, w + .0006, .0020) for a, b, w in s.teeth()], 0) < .0006; tooth &= z > .55; c = np.where(tooth[:, None], lin('#f3ead6'), c); ro = np.where(tooth, .25, ro); lip = head * (np.abs(np.abs(hz + .028 + .10 * hx) - .0145 - .05 * np.clip(hx - .09, 0, .2)) < .0028) * (hx > .10) * ~tooth; c = M(c, BLACK, .85 * lip)
        hgt = np.where(mouth | eye | tooth | rim | claw, 0, hgt); return np.clip(c, .003, .85), hgt.astype(F32), ro.astype(F32)

    def tag(s):
        """The round mark that street dogs in Turkey wear in the ear when the town has vaccinated them (nothing is written on it)."""
        c = V(.012, .1045, .040); n = nrm(V(-.10, 1, .22)); f = lambda P: np.maximum(np.abs((P - c) @ n) - .0016, np.linalg.norm((P - c) - ((P - c) @ n)[:, None] * n, axis=1) - .0125); A, T = mesh(f, c - .02, c + .02, .0016); yel = lin('#e8a81c')
        def col(Q, X, N): r = np.linalg.norm(AR(Q) - c, axis=1); return np.where((r < .0032)[:, None], yel * .45, yel * (1 - .25 * (np.abs(r - .0095) < .0012))[:, None]), 0 * r, np.full(len(Q), .4, F32)
        s.add('tag', AR(HEAD + A @ s.R.T * HS), T, col, 40, s.rig.one(len(A), 'earL'), Q=A)
    def tongue(s):
        sw = Sweep([(.066, 0, -.036), (.130, 0, -.0465), (.180, .002, -.0575), (.212, .004, -.0655), (.229, .006, -.0830), (.231, .007, -.1080)], [(0, 0, 1), (0, 0, 1), (.2, 0, 1), (.7, 0, .7), (1, 0, .2), (1, 0, 0)], [(.0060, .0060, .022, .022, 2.4), (.0058, .0058, .0265, .0265, 2.4), (.0056, .0056, .0290, .0290, 2.4), (.0056, .0056, .0300, .0300, 2.4), (.0054, .0054, .0290, .0290, 2.4), (.0044, .0044, .0190, .0190, 2.2)], 40); A, T = mesh(lambda P: sw(P), V(.03, -.045, -.14), V(.27, .055, -.02), .0026); a, b = lin('#dd7378'), lin('#bd4c55')          # broad, from deep in the mouth over the front teeth
        def col(Q, X, N): P = AR(Q); g = fbm(P, 180, 2, .5, 3); m = np.exp(-((P[:, 1] - np.interp(P[:, 0] - P[:, 2], [.12, .34], [.0, .007])) / .0035) ** 2); c = mixc(np.tile(a, (len(P), 1)), b, .7 * m) * (.90 + .20 * g)[:, None]; return c, g * .0005, np.full(len(P), .30, F32)
        i = s.rig.ix; W = s.rig.zero(len(A)); t = step(.172, .205, A[:, 0]); u = step(-.066, -.088, A[:, 2]) * t; W[:, i['jaw']] = 1 - t; W[:, i['tongue']] = t - u; W[:, i['tongue2']] = u; s.add('tongue', AR(HEAD + A @ s.R.T * HS), T, col, 190, W, Q=A)
    def collar(s):
        c, ax = V(.402, 0, .690), nrm(V(.70, 0, .71)); u = V(0, 1, 0); w = np.cross(ax, u); B = np.stack([ax, u, w], 1)
        def ring(P): q = (P - c) @ B; a = np.arctan2(q[:, 2], q[:, 1]); r = np.hypot(q[:, 1] / 1.0, q[:, 2] / 1.02); return q, a, r
        L = np.linspace(0, 2 * math.pi, 73)[:-1]; rad = np.array([K_dist(s.whole, c, u * math.cos(a) + w * math.sin(a)) for a in L]); rad = np.convolve(np.r_[rad[-6:], rad, rad[:6]], np.ones(13) / 13, 'valid')
        def f(P): q, a, r = ring(P); R = np.interp(a % (2 * math.pi), np.r_[L, 2 * math.pi], np.r_[rad, rad[0]]) + .004; b = np.hypot(np.maximum(np.abs(q[:, 0]) - .0150, 0), r - R) - .0052; g = V(0, 0, 0) + c + w * -0; bell = sphere(P, s.bell, .0215); bell = smax(bell, -box(P, s.bell - V(0, 0, .016), (.030, .0025, .008), .001), .002); return np.minimum(b, bell).astype(F32)
        low = w * np.sign(w[2]) * -1; k = np.argmin([abs((u * math.cos(a) + w * math.sin(a)) @ low - 1) for a in L]); s.bell = c + low * (rad[k] + .022) + V(0, 0, -.006); A, T = mesh(f, c - .20, c + .20, .0046); red, brass = lin('#a5262a'), lin('#c99a3c')
        def col(Q, X, N): P = AR(Q); q, a, r = ring(P); bl = np.linalg.norm(P - s.bell, axis=1) < .0235; g = fbm(P, 120, 2, .5, 3); st = np.abs(np.abs(q[:, 0]) - .0115) < .0012; stripe = (np.abs((a * 9 / math.pi) % 1 - .5) < .22) & (np.abs(q[:, 0]) < .0050); c_ = np.tile(red, (len(P), 1)); c_ = np.where(stripe[:, None], lin('#e8d9b0'), c_); c_ = np.where(st[:, None], red * .5, c_); c_ = np.where(bl[:, None], np.where((N[:, 2] < -.2)[:, None] & (np.abs(P[:, 1] - s.bell[1]) < .004)[:, None], brass * .12, brass), c_); return np.clip(c_ * (.85 + .3 * g)[:, None], .003, .8), g * .0004, np.where(bl, .30, .75).astype(F32)
        s.add('collar', A, T, col, 420, s.rig.one(len(A), 'neck'))
    def add(s, name, A, T, col, tris, W, keep=None, Q=None): p = Part(name, A, T, A if Q is None else Q, col, tris, keep, None, dens=1.0); p.W = W; p.floor = .25; s.parts.append(p)

    # ---- weights: by the way to every bone
    def weights(s, P):
        r, i = s.rig, s.rig.ix; W = r.zero(len(P)); q = s.loc(P); ln = [(n, r.at[n]) for n in ('hips', 'spine', 'chest', 'neck', 'head')]; x = P[:, 0]; a, b, c = step(-.26, -.02, x), step(-.06, .20, x), step(.24, .44, x + .55 * (P[:, 2] - .60)); hd = step(-.055, .035, q[:, 0] + .25 * q[:, 2]) * step(.62, .68, P[:, 2] + .35 * (x - .5)); W[:, i['hips']] = 1 - a; W[:, i['spine']] = a * (1 - b); W[:, i['chest']] = a * b * (1 - c); W[:, i['neck']] = a * b * c * (1 - hd); W[:, i['head']] = a * b * c * hd
        for S, m in (('L', 1), ('R', -1)):
            for k, par in (('F', 'chest'), ('B', 'hips')):
                L = [V(X, Y * m, Z) for X, Y, Z in LEGS[k]]; y = P[:, 1] * m; w = step(.515, .400, P[:, 2]) if k == 'F' else step(.545, .400, P[:, 2] - .10 * np.clip(-.32 - x, 0, .1)); w = w * step(.015, .060, y) * (step(.10, .19, x) if k == 'F' else step(0, -.12, x + .06 + .10 * step(.38, .50, P[:, 2]))); w = np.where(P[:, 2] < .33, (y > 0) * ((x > -.05) if k == 'F' else (x < -.05)), w); t = np.zeros(len(P))
                for j in (1, 2, 3):                                                                    # across each joint, along the line that halves it
                    d = nrm(nrm(L[j] - L[j - 1]) + nrm(L[j + 1] - L[j])); ww = (.052, .042, .022)[j - 1]; t = np.where((t >= j - 1), j - 1 + step(-ww, ww, (P - L[j]) @ d) * (t >= j - 1), t)
                names = [n + k + S for n in ('up', 'low', 'paw', 'toe')]; old = W.copy(); W *= (1 - w)[:, None]
                for j, n in enumerate(names): W[:, i[n]] += w * np.clip(1 - np.abs(t - j), 0, 1)
            e = step(.078, .090, np.abs(q[:, 1])) * (q[:, 1] * m > 0) * step(.105, .070, q[:, 2]) * (q[:, 0] < .08) * (q[:, 0] > -.05) * (q[:, 2] > -.045) * hd; W[:, i['ear' + S]] = W[:, i['head']] * e; W[:, i['head']] *= 1 - e
        j = step(-.024, -.040, q[:, 2] + .10 * q[:, 0]) * step(.030, .095, q[:, 0]) * hd; W[:, i['jaw']] = W[:, i['head']] * j; W[:, i['head']] *= 1 - j
        from rider_a_sdf import nearest_on_polyline
        d, t = nearest_on_polyline(AR(P), [V(*p) for p in TAIL]); tl = step(.100, .070, d) * step(-.405, -.455, x - .3 * np.clip(P[:, 2] - .66, 0, .5)) * (P[:, 2] > .50); tl = np.where((P[:, 2] > .76) & (x < -.2), 1, tl); W *= (1 - tl)[:, None]
        for k in range(5): W[:, i[f'tail{k}']] += tl * np.clip(1 - np.abs(np.clip(t, .5, 4.5) - .5 - k), 0, 1)
        return W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    def skin(s, A, T):
        """Loose skin where the legs join the body, firm everywhere else."""
        W = s.soft(s.weights(A), T); z, x = A[:, 2], A[:, 0]; k = (step(.20, .30, z) * step(.34, .26, x))[:, None]; return W * (1 - k) + s.soft(W, T, 130) * k
    def soft(s, W, T, n=22):
        """Weights flow a little along the skin: no folds that tear."""
        from scipy import sparse; e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(W),) * 2).tocsr(); A.data[:] = 1; A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for _ in range(n): W = .4 * W + .6 * (A @ W)
        return W


def nrmr(a): return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
def K_dist(f, c, d):
    """How far it is from c to the surface along d."""
    t = np.linspace(.03, .22, 120); v = f(AR(c + t[:, None] * d)); k = np.nonzero(v > 0)[0]; return t[k[0]] if len(k) else .14
def group(own, P): h = (own == 0) & (P[:, 0] + P[:, 2] > 1.135) & (P[:, 0] > .30); return np.where(h, 1 + (P[:, 1] > 0), 0)                # the head: two halves of its own
def detail(own, P, N): h = np.clip((P[:, 0] - .46) / .08, 0, 1) * (P[:, 2] > .66); return .84 + .22 * np.clip(N[:, 2], 0, 1) + .10 * np.clip(-N[:, 0], 0, 1) + .95 * h - .12 * np.clip(-N[:, 2], 0, 1)
