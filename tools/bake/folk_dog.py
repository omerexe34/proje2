"""Folk, part 3: the big sandy shepherd dog with the dark muzzle. One body with fur in the relief, tongue, collar with a small bell; bones for spine, legs, ears, jaw, tongue and tail."""
import math
import numpy as np
import kit_crowd_body as K
from kit_crowd_body import F32, Sweep, V, box, capsule, ellipsoid, mesh, nrm, plane, rot_axis, smax, smin, sphere, step, vnormals
from kit_crowd_bake import Part
from folk_kit import Rig, near_w
import folk_coat as CO
from noise import cells, fbm
from look import lin

AR = lambda P: np.asarray(P, F32)
def mixc(a, b, t): return a + (np.asarray(b, F32) - a) * np.clip(t, 0, 1).astype(F32)[:, None]

SAND, SAND2, CREAM, DARK, BLACK, GUARD, DUST, SADDLE, PAD = (lin(q) for q in ('#c49c64', '#8a6843', '#dcc59c', '#241d1a', '#14100e', '#4c3926', '#84705a', '#49331f', '#3b2f2b'))
EYE, EYE_R, LOOK = np.array((.1335, .0425, .0555)), .0172, nrm(V(.80, .56, .16))                                                    # eyeball in head space (left one) and where it looks
E1 = nrm(np.cross(V(0, 0, 1), LOOK)); E2 = np.cross(LOOK, E1); E1, E2 = E1 * math.cos(-.10) + E2 * math.sin(-.10), E2 * math.cos(-.10) - E1 * math.sin(-.10)          # along the lids (outwards, a little up) and across them
MUZZLE = [(.100, 0, .020), (.150, 0, .017), (.205, 0, .013), (.250, 0, .012), (.274, 0, .014)]
JAW = [(.030, 0, -.040), (.100, 0, -.058), (.170, 0, -.073), (.228, 0, -.080)]
EAR = [(.018, .056, .086), (.018, .081, .084), (.029, .0950, .052), (.041, .0995, -.002), (.047, .0970, -.034)]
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
        s.S = s.shapes(); s.parts = []; s.body(); s.tongue(); s.collar(); s.tag()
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
        return d
    def muzzle(s, P): return Sweep(MUZZLE, V(0, 0, 1), [(.050, .036, .058, .058, 2.2), (.036, .038, .0435, .0435, 2.4), (.0305, .037, .0385, .0385, 2.5), (.0265, .032, .0335, .0335, 2.4), (.0150, .022, .0230, .0230, 2.2)], 40)(P)
    def teeth(s): return ((.250, .0225, -.016), (.252, .0225, -.0320), .0044), *(((x, .0300, -.022), (x, .0290, -.0285), .0042) for x in (.196, .180, .163)), *(((.262, y, -.016), (.264, y, -.0232), .0028) for y in (.0045, .0125))
    def almond(s, q): v = q - EYE.astype(F32); a, b = v @ E1, v @ E2; k = np.clip(1 - (np.abs(a) / .0172) ** 2.0, 0, 1); return np.maximum(np.maximum(b - .0104 * k, -b - .0086 * k), -(v @ LOOK)) * .9          # the slit between the lids (negative inside)
    def earf(s, q):
        """The left ear: set on low at the side, folded, a rounded triangle that curves around the cheek like a shell (both edges lie closer to the head than its middle)."""
        if not hasattr(s, 'ear'): s.ear = Sweep(EAR, V(1, 0, 0), [(.030, .034, .0120, .0120, 2.2), (.041, .043, .0088, .0088, 2.4), (.039, .039, .0058, .0058, 2.4), (.026, .025, .0047, .0047, 2.3), (.008, .008, .0036, .0036, 2)], 60)
        p = np.array(q, F32); E = AR(EAR)[::-1]; p[:, 1] += 7. * np.clip(p[:, 0] - np.interp(p[:, 2], E[:4, 2], E[:4, 0]), -.046, .046) ** 2 * step(.088, .062, p[:, 2]); return s.ear(p)
    def bodyf(s, P):
        """Ribcage deep and a little pointed below, loin drawn up, broad flat thighs, hocks with their tendon, dry lower legs, large round paws."""
        q = P.copy(); y = np.abs(q[:, 1]); q[:, 1] = y; e = q.copy(); e[:, 1] = y * (1 + .34 * step(.53, .37, q[:, 2]) * step(-.12, .08, q[:, 0])); d = s.S['torso'](e); d = smin(d, s.S['neck'](P), .05)
        blade = capsule(q, (.262, .104, .520), (.168, .062, .672), .062, .044); arm = capsule(q, (.296, .108, .500), (.216, .117, .372), .060, .044); tri = ellipsoid(q, (.196, .104, .462), (.070, .046, .088), rot_axis(V(0, 1, 0), math.radians(8))); f = smin(smin(arm, tri, .035), s.S['fore'](q), .02); f = smin(f, s.paw(q, LEGS['F'][3]), .012)
        h = smin(s.S['thigh'](q), s.S['shank'](q), .040); h = smin(h, capsule(q, (-.362, .110, .435), (-.354, .118, .288), .046, .027), .050); h = smin(h, s.S['cannon'](q), .012); h = smin(h, sphere(q, (-.434, .116, .214), .0200), .012); h = smin(h, capsule(q, (-.372, .119, .300), (-.425, .116, .216), .017, .012), .018); h = smin(h, s.paw(q, LEGS['B'][3]), .012)
        d = smin(d, blade, .045); d = smin(d, f, .036); d = smin(d, h, .050); d = smin(d, ellipsoid(q, (-.418, .052, .588), (.044, .040, .056)), .03); return smin(d, s.S['tail'](P), .030)
    def paw(s, q, at):
        a = V(*at); pw = ellipsoid(q, a + V(.024, 0, -.013), (.058, .0375, .035)); toes = np.full(len(q), 1., F32); T_ = [(i, yy) for i, yy in enumerate((-.027, -.009, .009, .027))]
        for i, yy in T_: toes = smin(toes, ellipsoid(q, a + V(.062 - .010 * abs(i - 1.5), yy, -.024), (.0295, .0104, .0215)), .0006)
        for i, yy in T_: c_ = a + V(.086 - .010 * abs(i - 1.5), yy, -.027); toes = np.minimum(toes, capsule(q, c_, c_ + V(.013, 0, -.012), .0050, .0022))          # claws
        return smax(smin(pw, toes, .003), .002 - q[:, 2], .006)
    def shapes(s):
        z, f = V(0, 0, 1), V(1, 0, 0); return dict(
            torso=Sweep([(-.462, 0, .568), (-.400, 0, .574), (-.300, 0, .570), (-.200, 0, .572), (-.100, 0, .566), (0, 0, .556), (.10, 0, .548), (.20, 0, .550), (.29, 0, .556), (.365, 0, .566), (.415, 0, .578)], z,
                        [(.056, .050, .050, .050, 2), (.102, .080, .096, .096, 2.1), (.138, .098, .126, .126, 2.2), (.148, .088, .112, .112, 2.2), (.155, .116, .114, .114, 2.2), (.164, .148, .134, .134, 2.2), (.180, .172, .152, .152, 2.2), (.194, .184, .156, .156, 2.2), (.186, .178, .142, .142, 2.1), (.136, .134, .108, .108, 2.1), (.070, .066, .062, .062, 2)], 240),
            neck=Sweep([(.220, 0, .590), (.345, 0, .660), (.445, 0, .742), (.520, 0, .810)], V(-.6, 0, .8), [(.128, .176, .138, .138, 2), (.130, .150, .144, .144, 2), (.112, .116, .126, .126, 2), (.072, .066, .088, .088, 2)], 120),
            fore=Sweep([(.208, .117, .392), (.226, .113, .310), (.248, .109, .225), (.261, .106, .160), (.268, .106, .105), (.272, .106, .052)], f, [(.048, .050, .038, .043), (.043, .046, .036, .041), (.034, .037, .030, .034), (.035, .037, .033, .035), (.029, .032, .029, .030), (.033, .031, .033, .033)], 80),
            thigh=Sweep([(-.352, .045, .612), (-.342, .084, .556), (-.312, .106, .478), (-.272, .117, .405), (-.240, .121, .350)], f, [(.025, .025, .018, .018), (.088, .080, .044, .050), (.120, .104, .050, .077), (.108, .102, .047, .069), (.074, .078, .041, .053)], 100),
            shank=Sweep([(-.236, .121, .352), (-.284, .122, .294), (-.340, .119, .243), (-.396, .116, .196)], f, [(.062, .066, .040, .050), (.054, .062, .035, .042), (.037, .045, .030, .034), (.030, .034, .026, .029)], 80),
            cannon=Sweep([(-.402, .116, .206), (-.394, .115, .150), (-.383, .114, .100), (-.372, .114, .050)], f, [(.029, .033, .025, .027), (.027, .028, .024, .025), (.028, .029, .026, .027), (.032, .031, .032, .032)], 50),
            tail=Sweep(TAIL, V(0, 1, 0), [(.052, .052, .050, .050, 2), (.045, .045, .044, .044, 2), (.040, .040, .040, .040, 2), (.034, .034, .034, .034, 2), (.026, .026, .026, .026, 2), (.010, .010, .010, .010, 2)], 140))
    # the lie of the hair: from the nose backwards, down the neck, over the back, down the legs, along the tail
    def flow(s, P, N=None):
        x, y, z = np.asarray(P, float).T; sy = np.clip(y / .05, -1, 1); q = s.loc(P); hx, hy, hz = q.astype(float).T; f = np.stack([-np.ones(len(x)), .22 * sy * step(.62, .72, z), -.28 - .40 * step(.66, .48, z)], 1)
        def to(k, *v): nonlocal f; g = np.stack([np.broadcast_to(np.asarray(a, float), len(x)) for a in v], 1); f = f * (1 - k)[:, None] + nrmr(g) * k[:, None]
        to(step(.24, .38, x + .4 * (z - .6)) * step(.44, .54, z), -.62, .30 * sy, -.72); to(step(.29, .37, x) * step(.66, .56, z), -.12, .25 * sy, -1.); to(step(.50, .40, z) * step(.04, .12, x), -.16, 0, -1.); to(step(-.18, -.30, x) * step(.66, .54, z), -.50, .10 * sy, -.85); to(step(-.12, -.18, x) * step(.34, .30, z), -.62, 0, -.80); to(step(-.12, -.18, x) * step(.215, .19, z), .12, 0, -1.); to(step(.49, .44, z) * step(.11, .05, np.abs(y)) * step(-.2, -.1, x) * step(.25, .15, x), -1., 0, 0)
        head = step(-.05, .03, hx + .4 * hz) * (z > .62); to(head, -.9 + .3 * step(.05, -.02, hz), .25 * sy + 0 * x, .30 * step(.03, .07, hz) - .55 * step(.03, -.02, hz)); e = step(.008, .002, s.earf(AR(np.stack([hx, np.abs(hy), hz], 1)))) * (z > .6); to(e, .20, .10 * sy, -1.)
        T = AR(TAIL); a = ((np.asarray(P)[:, None] - (T[:-1] + T[1:])[None] / 2) ** 2).sum(-1); i = a.argmin(1); k = (step(.115, .080, np.sqrt(a.min(1))) * step(-.40, -.46, x - .25 * np.clip(z - .62, 0, 1))); k = np.where((z > .76) & (x < -.2), 1., k); g = nrmr(T[1:] - T[:-1])[i]; f = f * (1 - k)[:, None] + g * k[:, None]
        if N is not None: N = np.asarray(N, float); f = f - N * (f * N).sum(1)[:, None]; l_ = np.linalg.norm(f, axis=1, keepdims=True); f = np.where(l_ > .10, f / (l_ + 1e-9), nrmr(np.cross(N, (0, 1, 0))))
        return f
    def long(s, P, N):
        """How long the hair is, 0 (face, lower legs) … 1 (neck, breeches) … 1.5 (tail)."""
        x, y, z = np.asarray(P, float).T; n = np.asarray(N, float); hx = s.loc(P)[:, 0]; ay = np.abs(y); L = np.full(len(x), .34); m = lambda k, v: np.maximum(L, v * k)
        L = m(step(.16, .30, x) * step(.50, .58, z) * step(.05, -.05, hx), .84); L = m(step(.24, .33, x) * step(.36, .44, z) * step(.75, .65, z), .80); back = step(-.24, -.36, x + .10 * (z - .45)) * step(-.05, -.45, n[:, 0]) * step(.29, .37, z) * step(.66, .58, z); L = m(back, .62); L = m(step(-.32, -.42, x) * step(.52, .60, z), .50); L = m(step(.52, .44, z) * step(-.1, -.6, n[:, 2]) * step(-.24, -.14, x) * step(.30, .20, x), .62); L = m(step(.05, .12, x) * step(-.2, -.6, n[:, 0]) * step(.14, .22, z) * step(.46, .38, z), .55)
        low = step(.34, .24, z) * (1 - back); L = L * (1 - .72 * low); T = AR(TAIL); a = ((np.asarray(P)[:, None] - (T[:-1] + T[1:])[None] / 2) ** 2).sum(-1); i = a.argmin(1); k = step(.105, .075, np.sqrt(a.min(1))) * step(-.42, -.47, x - .25 * np.clip(z - .62, 0, 1)); k = np.where((z > .76) & (x < -.2), 1., k); L = L * (1 - k) + k * np.array([.60, .66, .66, .60, .50])[i]; h = step(-.06, .03, hx) * (z > .62); return np.clip(L * (1 - h) + .10 * h, .06, 1.6)
    def whole(s, P):
        far = plane(P, HEAD + V(-.16, 0, -.10), (-.75, 0, -.6)); d = s.bodyf(P); near = far < .30; hd = np.full(len(P), 1., F32); q = s.loc(P[near]); hd[near] = s.headf(q) * HS; d = smin(d, hd, .035); q[:, 1] = np.abs(q[:, 1]); hd[near] = s.earf(q) * HS; return smin(d, hd, .0055)

    def body(s):
        A, T = mesh(s.whole, V(-.70, -.24, -.01), V(.90, .24, 1.06), s.fine); A, T = K.components(A, T); N = vnormals(A, T); s.W = s.skin(A, T); lg = s.long(A, N); s.mesh = A, T, N, lg; hx = s.loc(A)[:, 0]; face = step(-.02, .05, hx) * (A[:, 2] > .62); lo = step(.36, .22, A[:, 2]) * step(.6, .4, lg)
        s.clumps = CO.scatter(A, T, N, s.flow, .015 + .046 * lg, .0046 + .0118 * lg, 2.0, 3, .20); s.hairs = CO.scatter(A, T, N, s.flow, (.0130 + .0150 * lg) * (1 - .45 * face), (.0021 + .0010 * lg) * (1 - .35 * face), 3.0, 4, .17)
        s.add('body', A, T, s.fur, 5700, s.W, keep=.42 + .58 * step(-.05, .05, hx) * (A[:, 2] > .6) + .25 * step(.09, .05, A[:, 2]) + .12 * lo)
    def cards(s, count=1090):
        """Locks at neck, chest, breeches, belly and tail."""
        A, T, N, lg = s.mesh; x, z = A[:, 0], A[:, 2]; hx = s.loc(A)[:, 0]; ch = np.clip((lg - .27) / .6, 0, 1.4) ** 1.2 * step(.02, -.05, hx) * step(.20, .28, z); tl = np.where((z > .60) & (x < -.42) | (z > .76) & (x < -.2), 1., 0.); ch = np.maximum(ch, .20 * step(.44, .52, z) * step(.02, -.05, hx)); ch = np.where(tl > 0, ch * 1.1, ch); q = A - V(.402, 0, .690); e = s.loc(A); e[:, 1] = np.abs(e[:, 1]); ch = ch * step(.024, .040, np.abs(q @ nrm(V(.70, 0, .71)))) * step(.020, .034, s.earf(AR(e))); return CO.locks(A, T, N, s.W, s.flow, .020 + (.034 - .010 * tl) * lg, ch, count, 6, rise=.08 + .03 * tl, wide=.30 - .06 * tl)          # (none under the collar and the ears)
    def fur(s, Q, X, N):
        P = AR(Q); N = AR(N); q = s.loc(P); x, y, z = P.T; hx, hy, hz = q[:, 0], np.abs(q[:, 1]), q[:, 2]; qe = AR(np.stack([hx, hy, hz], 1)); lg = s.long(P, N).astype(F32); u1, e1, t1, _ = s.clumps.at(P, N); u2, e2, t2, _ = s.hairs.at(P, N)
        big = (fbm(P, 6, 3, .5, 5) - .5) * 2; mid = (fbm(P, 22, 2, .5, 6) - .5) * 2; head = step(-.02, .04, hx) * (z > .60); M = lambda c, d, k: mixc(c, d, k); rag = .035 * (u1 - .5) + .020 * mid          # borders between two colours run out in locks
        c = np.tile(SAND, (len(P), 1)) * (1 + .06 * big + .05 * mid)[:, None]; back = step(.54, .70, z + .025 * big + rag) * step(-.62, -.42, x) * step(.50, .26, x); nk = step(.20, .32, x) * step(.62, .74, z) * step(.02, -.06, hx); c = M(c, SAND2, .74 * back + .40 * nk * (1 - back)); sad = step(.605, .700, z + .035 * big + 1.3 * rag) * step(-.50, -.36, x + .5 * rag) * step(.34, .16, x + .5 * rag); c = M(c, SADDLE, np.clip(.86 * sad * (.78 + .55 * (t1 - .5)), 0, .95)); low = step(.44, .22, z + .05 * big + rag); c = M(c, CREAM, .30 * low); belly = step(.48, .42, z + .05 * big + rag) * step(-.36, -.2, x) * step(.36, .24, x) * (np.abs(y) < .12); chest = step(.25, .35, x) * step(.72, .56, z + rag) * np.exp(-(y / .10) ** 2); paw = step(.24, .10, z + .06 * big + rag); breech = step(-.33, -.41, x) * step(.60, .50, z) * step(.24, .32, z); c = M(c, CREAM * 1.06, np.maximum(np.maximum(.85 * belly, .80 * chest), np.maximum(.20 * paw, .40 * breech)))
        T = AR(TAIL); tl = np.where((z > .60) & (x < -.40) | (z > .76) & (x < -.2), 1., 0.) * step(.60, .66, z - .3 * (x + .45)); tip = np.linalg.norm(P - T[-1], axis=1); sg = ((P[:, None] - (T[:-1] + T[1:])[None] / 2) ** 2).sum(-1).argmin(1); dd = (T[1:] - T[:-1])[sg]; ax = T[:-1][sg] + dd * np.clip(((P - T[:-1][sg]) * dd).sum(1) / (dd * dd).sum(1), 0, 1)[:, None]; inn = step(-.014, .014, ((P - ax) * nrmr(V(-.45, 0, .775) - ax)).sum(1)); c = M(c, SAND2, .50 * tl * inn); c = M(c, CREAM, .55 * tl * (1 - inn)); c = M(c, DARK, .85 * step(.115, .035, tip + .5 * rag) * tl)          # above like the back, below light, the end dark
        guard = np.clip(back + .8 * nk + .45 * tl, 0, 1) * step(.45, .85, u2) * step(.50, .72, t2); c = M(c, GUARD, .70 * guard)          # dark tips of the longer hair on the back, the neck and the tail
        ear = np.clip(step(.0065, .0010, s.earf(qe)) * step(.112, .088, hz + .4 * rag) * (z > .6), 0, 1); mz = step(.098, .172, hx + .35 * rag + .012 * big - .10 * np.clip(hz - .045, 0, .04)) * head; mz = mz * (1 - .45 * step(.45, .85, t2) * step(.23, .13, hx)); und = step(.070, .125, hx) * step(-.002, -.030, hz + .2 * rag) * head; eyes = head * np.exp(-((hx - .136) / .040) ** 2 - ((hy - .044) / .027) ** 2 - ((hz - .054) / .026) ** 2); cheek = head * np.exp(-((hx - .085) / .045) ** 2 - ((hz - .005) / .035) ** 2) * step(.03, .05, hy)
        c = M(c, SAND2 * .8, .45 * head * np.exp(-(hy / .012) ** 2) * step(.076, .106, hz) * (hx < .13)); c = M(c, DARK * 1.6, .32 * cheek); c = M(c, DARK, np.clip(np.maximum(np.maximum(.96 * mz, .95 * und), np.maximum(.93 * ear, .80 * eyes)), 0, .96)); c = M(c, SAND, .40 * head * np.exp(-((hx - .120) / .012) ** 2 - ((hy - .030) / .011) ** 2) * (hz > .078))          # a lighter spot over each eye: raised brows
        bare = step(.262, .250, hx) * np.where(hx > .16, .6, 1.); kc = (.62 + .26 * np.clip(lg, 0, .95)) * bare * (1 - .30 * tl); ks = .62 * bare; m1 = 1 + kc * (.62 * (u1 - .52) + .46 * (t1 - .5) - .30 * (e1 * e1 - .3)); m2 = 1 + ks * (.52 * (u2 - .5) + .60 * (t2 - .5) - .28 * (e2 * e2 - .3)); c = c * np.clip(m1 * m2, .35, 1.7)[:, None]
        hgt = bare * ((.0003 + .0015 * np.clip(lg - .15, 0, .8)) * (1 - .4 * tl) * (.75 * u1 + .55 * (1 - e1 * e1)) + .00026 * (.5 * u2 + (1 - e2 * e2))); ro = np.full(len(P), .86, F32)
        dust = step(.17, .03, z + .05 * mid + .03 * big); c = M(c, DUST, .62 * dust); c = M(c, DUST * .55, .45 * step(.055, .012, z + .02 * mid)); c = M(c, DUST, .35 * step(.18, .55, fbm(P, 60, 2, .5, 12) - .28) * step(.44, .22, z)); c = M(c, DUST * .9, .22 * belly * step(.1, .5, mid + .3))          # the road: dust at paws and lower legs, splashes further up
        t_ = z < .062; a = np.where(x > 0, LEGS['F'][3][0], LEGS['B'][3][0]); yy = np.abs(y) - np.where(x > 0, LEGS['F'][3][1], LEGS['B'][3][1]); gr = t_ * step(.040, .056, x - a) * np.exp(-(np.minimum(np.abs(yy), np.minimum(np.abs(yy - .018), np.abs(yy + .018))) / .0020) ** 2); c = c * (1 - .62 * gr)[:, None]; i_ = np.clip(np.round((yy + .027) / .018), 0, 3); claw = (z < .034) & (x - a > .0845 - .010 * np.abs(i_ - 1.5)) & (np.abs(yy + .027 - .018 * i_) < .0062); c = np.where(claw[:, None], lin('#2b2320'), c); ro = np.where(claw, .4, ro); sole = step(.016, .009, z) * step(-.25, -.55, N[:, 2]); pad = np.min([np.hypot((x - a - .012) / .0185, yy / .0210)] + [np.hypot((x - a - .060 + .010 * abs(k - 1.5)) / .0125, (yy - w) / .0066) for k, w in enumerate((-.027, -.009, .009, .027))], 0); c = M(c, DUST * .80, .8 * sole); c = M(c, PAD, sole * step(1.08, .92, pad)); ro = np.where((sole > .5) & (pad < 1), .62, ro)          # pads: a large one and four for the toes
        nose = (hx > .262) & (np.minimum(ellipsoid(qe, (.2800, 0, .0305), (.0158, .0222, .0168)), ellipsoid(qe, (.2780, .0150, .0250), (.0118, .0103, .0118))) < .0006); c = np.where(nose[:, None], BLACK * (1 + .5 * fbm(P, 420, 1, .5, 2))[:, None], c); hole = nose & (capsule(qe, (.2960, .0088, .0290), (.2840, .0185, .0235), .0052, .0030) < 0); c = np.where(hole[:, None], BLACK * .15, c); ro = np.where(nose, .22, ro); hgt = np.where(nose, .0005 * (fbm(P, 700, 1, .5, 4) - .5), hgt)
        v = qe - EYE.astype(F32); er = np.sqrt((v * v).sum(1)); al = s.almond(qe); front = (v @ LOOK) > 0; eye = (np.abs(er - EYE_R) < .0012) & front & (al < .0006) & (z > .6); rim = (er < .0262) & front & (al < .0024) & ~eye & (z > .6) & (np.abs(v @ E1) < .0186); c = np.where(rim[:, None], BLACK * 1.4, c); ro = np.where(rim, .35, ro); a, b = v @ E1, v @ E2; an = np.hypot(a, b) / .0134; ic = lin('#63401f') * (.60 + .70 * fbm(np.stack([np.arctan2(b, a) * 3, an, 0 * a], 1).astype(F32), 1.5, 2, .5, 3))[:, None]; ey = np.where((an < 1)[:, None], ic * (1 - .8 * step(.70, 1, an))[:, None], lin('#43322a')); ey = np.where((an < .50)[:, None], BLACK * .15, ey); ey = ey * (1 - .5 * step(.0030, .0095, b))[:, None]; ey = np.where(((np.hypot(a + .0034, b - .0040) < .0021) | (np.hypot(a - .0036, b + .0036) < .0009))[:, None], .92, ey); c = np.where(eye[:, None], ey, c); ro = np.where(eye, .08, ro)
        mouth = (hx > .096) & (hy < .0335) & (np.abs(hz + .028 + .10 * hx) < .0135 + .05 * np.clip(hx - .09, 0, .2)) & (z > .55); c = np.where(mouth[:, None], lin('#8a3a3b') * np.interp(hx, [.09, .22], [.45, 1.])[:, None], c); ro = np.where(mouth, .30, ro); tooth = np.min([capsule(qe, a, b, w + .0006, .0020) for a, b, w in s.teeth()], 0) < .0006; tooth &= z > .55; c = np.where(tooth[:, None], lin('#efe4cc'), c); ro = np.where(tooth, .25, ro); lip = head * (np.abs(np.abs(hz + .028 + .10 * hx) - .0145 - .05 * np.clip(hx - .09, 0, .2)) < .0012 + .0018 * step(.100, .150, hx)) * step(.098, .140, hx) * ~tooth; c = M(c, BLACK, .85 * lip)
        hgt = np.where(mouth | eye | tooth | rim | claw, 0, hgt); return np.clip(c, .003, .85), hgt.astype(F32), ro.astype(F32)

    def tag(s):
        """The round mark that street dogs in Turkey wear in the ear when the town has vaccinated them (nothing is written on it)."""
        s.earf(np.zeros((1, 3), F32)); k = int(np.argmin(np.abs(s.ear.C[:, 2] - .038))); n = s.ear.W[k].astype(float) * np.sign(s.ear.W[k][1]); c = s.ear.C[k].astype(float) + n * (s.ear.R[k][2] - .0006); f = lambda P: np.maximum(np.abs((P - c) @ n) - .0016, np.linalg.norm((P - c) - ((P - c) @ n)[:, None] * n, axis=1) - .0125); A, T = mesh(f, c - .02, c + .02, .0016); yel = lin('#e8a81c')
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
    def add(s, name, A, T, col, tris, W, keep=None, Q=None): p = Part(name, A, T, A if Q is None else Q, col, tris, keep, None, dens=1.0); p.W = W; p.floor = .42; s.parts.append(p)

    # ---- weights: by the way to every bone
    def weights(s, P):
        r, i = s.rig, s.rig.ix; W = r.zero(len(P)); q = s.loc(P); limb = s.limbs(P); ln = [(n, r.at[n]) for n in ('hips', 'spine', 'chest', 'neck', 'head')]; x = P[:, 0]; a, b, c = step(-.26, -.02, x), step(-.06, .20, x), step(.24, .44, x + .55 * (P[:, 2] - .60)); hd = step(-.055, .035, q[:, 0] + .25 * q[:, 2]) * step(.62, .68, P[:, 2] + .35 * (x - .5)); W[:, i['hips']] = 1 - a; W[:, i['spine']] = a * (1 - b); W[:, i['chest']] = a * b * (1 - c); W[:, i['neck']] = a * b * c * (1 - hd); W[:, i['head']] = a * b * c * hd
        for S, m in (('L', 1), ('R', -1)):
            for k, par in (('F', 'chest'), ('B', 'hips')):
                L = [V(X, Y * m, Z) for X, Y, Z in LEGS[k]]; w = limb[k + S]; t = np.zeros(len(P))
                for j in (1, 2, 3):                                                                    # across each joint, along the line that halves it
                    d = nrm(nrm(L[j] - L[j - 1]) + nrm(L[j + 1] - L[j])); ww = (.060 if k == 'F' else .092, .042, .022)[j - 1]; g = step(-ww, ww, (P - L[j]) @ d)
                    if k == 'B' and j == 1: v = P - L[1]; e1 = nrm(L[0] - L[1]); e2 = nrm(L[2] - L[1]); full = math.acos(e1 @ e2); e2 = nrm(e2 - (e2 @ e1) * e1); an = np.arctan2(v @ e2, v @ e1); h_ = step(.03, .09, np.hypot(v @ e1, v @ e2)) * (an > 0) * (an < full) * step(0, .30, an / full) * step(1, .70, an / full); g = g + h_ * (np.clip((an / full - .06) / .88, 0, 1) - g)
                    t = np.where((t >= j - 1), j - 1 + g * (t >= j - 1), t)
                names = [n + k + S for n in ('up', 'low', 'paw', 'toe')]; old = W.copy(); W *= (1 - w)[:, None]
                for j, n in enumerate(names): W[:, i[n]] += w * np.clip(1 - np.abs(t - j), 0, 1)
            e = step(.0034, .0008, s.earf(AR(np.stack([q[:, 0], np.abs(q[:, 1]), q[:, 2]], 1)))) * (q[:, 1] * m > 0) * step(.098, .066, q[:, 2]) * (P[:, 2] > .6); W *= (1 - e)[:, None]; W[:, i['ear' + S]] += e
        j = step(-.024, -.040, q[:, 2] + .10 * q[:, 0]) * step(.030, .095, q[:, 0]) * hd; W[:, i['jaw']] = W[:, i['head']] * j; W[:, i['head']] *= 1 - j
        from rider_a_sdf import nearest_on_polyline
        d, t = nearest_on_polyline(AR(P), [V(*p) for p in TAIL]); tl = step(.100, .070, d) * step(-.405, -.455, x - .3 * np.clip(P[:, 2] - .66, 0, .5)) * (P[:, 2] > .50); tl = np.where((P[:, 2] > .76) & (x < -.2), 1, tl); W *= (1 - tl)[:, None]
        for k in range(5): W[:, i[f'tail{k}']] += tl * np.clip(1 - np.abs(np.clip(t, .5, 4.5) - .5 - k), 0, 1)
        return W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    def limbs(s, P):
        """How far the skin goes with each leg: all of it below, none at the middle line and the back, and in between it runs out evenly over croup, flank and shoulder like heat
        in a sheet (worked out on a coarse skin)."""
        from scipy import sparse; from scipy.sparse.linalg import splu; from scipy.spatial import cKDTree
        if not hasattr(s, '_limbs'):
            A, T = mesh(s.whole, V(-.70, -.24, -.01), V(.90, .24, 1.06), .0105); A, T = K.components(A, T); x, y, z = A.T; e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); G_ = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(A),) * 2).tocsr(); G_.data[:] = 1; Lp = (sparse.diags(np.asarray(G_.sum(1)).ravel()) - G_).tocsr(); out = {}
            for S, m in (('L', 1), ('R', -1)):
                for k in 'FB':
                    a, b = (V(*(np.array(p) * [1, m, 1])) for p in LEGS[k][:2]); d = b - a; t = np.clip(((A - a) @ d) / (d @ d), 0, 1); r = np.linalg.norm(A - a - t[:, None] * d, axis=1); ym = y * m
                    if k == 'F': one = (ym > .02) & (x > .02) & ((z < .345) | (t > .62) & (r < .085) & (ym > .07) & (z < .43)); no = (ym < .020) | (z > .640) | (x < -.03) | (x > .425)
                    else: one = (ym > .02) & (x < -.05) & ((z < .345) | (t > .55) & (r < .115) & (z < .405)); no = (ym < .016) | (z > .600) | (x > .045) | (x < -.445) & (z > .56)
                    no &= ~one; fix = one | no; f = ~fix; lu = splu(Lp[f][:, f].tocsc()); w = one.astype(float); w[f] = lu.solve(-(Lp[f][:, fix] @ w[fix])); out[k + S] = np.clip(w, 0, 1)
            s._limbs = cKDTree(A), out
        tr, out = s._limbs; d, j = tr.query(P, k=6); g = 1 / (d + 1e-3) ** 2; g /= g.sum(1, keepdims=True); return {n: (w[j] * g).sum(1) for n, w in out.items()}
    def skin(s, A, T): return s.soft(s.weights(A), T)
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
