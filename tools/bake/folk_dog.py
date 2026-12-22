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

SAND, SAND2, CREAM, DARK, BLACK = (lin(q) for q in ('#c08f56', '#96683a', '#e6d1ab', '#33261e', '#17110e'))
LEGS = dict(F=[(.300, .105, .500), (.215, .112, .365), (.262, .106, .160), (.272, .106, .052), (.330, .106, .030)], B=[(-.315, .100, .510), (-.205, .128, .335), (-.395, .116, .195), (-.372, .114, .052), (-.314, .114, .030)])
RAD = dict(F=[.090, .066, .046, .041], B=[.122, .074, .041, .040])
TAIL = [(-.425, 0, .585), (-.520, 0, .660), (-.560, 0, .775), (-.505, 0, .880), (-.395, 0, .905), (-.330, 0, .850)]
HEAD, PITCH, HS = V(.490, 0, .800), 10.0, 1.22


class Dog:
    def __init__(s):
        s.R = rot_axis(V(0, 1, 0), math.radians(PITCH)); r = s.rig = Rig(); b = r.bone
        for n, p, at in (('hips', None, (-.30, 0, .55)), ('spine', 'hips', (-.10, 0, .60)), ('chest', 'spine', (.12, 0, .58)), ('neck', 'chest', (.33, 0, .63)), ('head', 'neck', HEAD)): b(n, p, at)
        b('jaw', 'head', s.h((.050, 0, -.020))); b('tongue', 'jaw', s.h((.205, .006, -.050))); b('tongue2', 'tongue', s.h((.262, .016, -.078)))
        for S, m in (('L', 1), ('R', -1)): b('ear' + S, 'head', s.h((.020, .074 * m, .082)))
        p = 'hips'
        for i in range(5): b(f'tail{i}', p, TAIL[i]); p = f'tail{i}'
        for k, (top, par) in dict(F=('up', 'chest'), B=('up', 'hips')).items():
            for S, m in (('L', 1), ('R', -1)):
                q = [V(x, y * m, z) for x, y, z in LEGS[k]]; b('up' + k + S, par, q[0]); b('low' + k + S, 'up' + k + S, q[1]); b('paw' + k + S, 'low' + k + S, q[2]); b('toe' + k + S, 'paw' + k + S, q[3])
        s.parts = []; s.body(); s.tongue(); s.collar()
    def h(s, p): return HEAD + s.R @ np.asarray(p, float) * HS
    def loc(s, P): return AR((np.asarray(P, float) - HEAD) @ s.R / HS)
    def extras(s): return dict(dog=1, ground=0.0)

    # ---- shape
    def headf(s, P):
        q = P.copy(); y = np.abs(q[:, 1]); q[:, 1] = y; d = ellipsoid(q, (.070, 0, .044), (.108, .086, .076)); d = smin(d, ellipsoid(q, (.125, .034, .064), (.036, .030, .024)), .02)
        mz = Sweep([(.120, 0, .020), (.170, 0, .018), (.225, 0, .012), (.268, 0, .008), (.286, 0, .008)], V(0, 0, 1), [(.040, .036, .056, .056, 2.5), (.036, .034, .050, .050, 2.6), (.032, .034, .046, .046, 2.6), (.030, .030, .040, .040, 2.5), (.020, .022, .026, .026, 2.3)], 40); d = smin(d, mz(P), .022); d = smin(d, ellipsoid(q, (.225, .026, -.016), (.050, .022, .024)), .012)
        d = smin(d, ellipsoid(q, (.052, .054, -.010), (.066, .036, .052)), .03); d = smax(d, -ellipsoid(q, (.158, .050, .056), (.020, .014, .014)), .012); d = smin(d, sphere(q, (.143, .0425, .0580), .0190), .003)
        d = smin(d, ellipsoid(P, (.287, 0, .026), (.0175, .0240, .0175)), .004); d = smax(d, -sphere(q, (.303, .0095, .022), .0055), .003)
        jaw = smin(capsule(P, (.040, 0, -.050), (.150, 0, -.068), .040, .031), capsule(P, (.150, 0, -.068), (.232, 0, -.080), .031, .024), .02); gap = smax(np.abs(P[:, 2] + .028 + .10 * P[:, 0]) - .010 - .05 * np.clip(P[:, 0] - .09, 0, .2), np.maximum(.092 - P[:, 0], y - .032 - 0 * y), .004); d = smin(d, jaw, .022); d = smax(d, -gap, .004)
        for x, z0, z1 in ((.262, -.012, -.036), (.236, -.056, -.034)): d = np.minimum(d, capsule(q, (x, .0225, z0), (x + .002, .0225, z1), .0058, .0018))
        return smin(d, s.earf(q), .007)
    def earf(s, q):
        R = rot_axis(V(1, 0, 0), math.radians(-9)) @ rot_axis(V(0, 1, 0), math.radians(-12)); e = ellipsoid(q, (.004, .0900, .030), (.046, .0100, .064), R); e = smax(e, plane(q, (.0, 0, -.020), (.55, 0, -1)), .016); return smin(e, ellipsoid(q, (.010, .076, .080), (.036, .024, .013), rot_axis(V(1, 0, 0), math.radians(-28))), .018)
    def bodyf(s, P):
        q = P.copy(); y = np.abs(q[:, 1]); q[:, 1] = y
        t = Sweep([(-.440, 0, .555), (-.375, 0, .560), (-.260, 0, .560), (-.120, 0, .565), (.020, 0, .550), (.150, 0, .530), (.260, 0, .535), (.345, 0, .560), (.390, 0, .580)], V(0, 0, 1), [(.050, .070, .058, .058, 2), (.110, .118, .124, .124, 2.1), (.130, .122, .148, .148, 2.2), (.126, .126, .154, .154, 2.2), (.136, .160, .172, .172, 2.2), (.166, .192, .184, .184, 2.2), (.164, .182, .168, .168, 2.1), (.118, .122, .116, .116, 2.1), (.062, .070, .064, .064, 2)], 48); d = t(P)
        n = Sweep([(.250, 0, .580), (.360, 0, .655), (.450, 0, .740), (.520, 0, .810)], V(-.6, 0, .8), [(.122, .160, .146, .146, 2), (.124, .138, .140, .140, 2), (.106, .106, .120, .120, 2), (.070, .064, .086, .086, 2)], 40); d = smin(d, n(P), .05)
        for k, sh in (('F', .035), ('B', .05)):
            L, R = LEGS[k], RAD[k]; l = capsule(q, L[0], L[1], R[0], R[1]); l = smin(l, capsule(q, L[1], L[2], R[1] * .92, R[2]), .02); l = smin(l, capsule(q, L[2], L[3], R[2], R[3]), .012); a = V(*L[3]); pw = ellipsoid(q, a + V(.026, 0, -.014), (.066, .048, .036)); toes = np.full(len(P), 1., F32)
            for i, yy in enumerate((-.027, -.009, .009, .027)): toes = smin(toes, ellipsoid(q, a + V(.062 - .010 * abs(i - 1.5), yy, -.024), (.029, .0125, .021)), .003)
            l = smin(l, smin(pw, toes, .008), .012); l = smax(l, .002 - P[:, 2], .006)
            if k == 'F': l = smin(l, ellipsoid(q, (.250, .100, .455), (.090, .058, .115)), .03)
            else: l = smin(l, ellipsoid(q, (-.300, .100, .420), (.100, .060, .130), rot_axis(V(0, 1, 0), math.radians(-24))), .03); l = smin(l, sphere(q, (-.412, .116, .200), .024), .012)
            d = smin(d, l, sh)
        tl = Sweep(TAIL, V(0, 1, 0), [(.048, .048, .046, .046, 2), (.054, .054, .050, .050, 2), (.062, .062, .055, .055, 2), (.060, .060, .054, .054, 2), (.046, .046, .043, .043, 2), (.012, .012, .012, .012, 2)], 24); return smin(d, tl(P), .025)
    # the lie of the hair: from the nose backwards, down the legs, along the tail
    def flow(s, P):
        x, y, z = P.T; f = np.stack([-np.ones(len(P)), 0 * y, -.30 + 0 * z], 1); leg = step(.42, .30, z)[:, None]; f = f * (1 - leg) + V(-.12, 0, -1) * leg; T = AR(TAIL); a = ((P[:, None] - (T[:-1] + T[1:])[None] / 2) ** 2).sum(-1); i = a.argmin(1); tl = (step(.115, .085, np.sqrt(a.min(1))) * step(-.40, -.46, x))[:, None]; f = f * (1 - tl) + nrmr(T[1:] - T[:-1])[i] * tl; nk = (step(.26, .40, x) * step(.60, .70, z))[:, None]; f = f * (1 - nk) + V(-.75, 0, -.65) * nk; return AR(nrmr(f))
    def hair(s, P, a, b, seed=3):
        """Streaks along the hair: a across, b along (per metre)."""
        f = s.flow(P); n = fbm(AR(P), 9, 2, .5, 11) - .5; u = (P * f).sum(1); Q = P * a - f * (u * (a - b))[:, None] + (n * 2.0)[:, None]; return fbm(AR(Q), 1.0, 3, .55, seed) - .5
    def whole(s, P):
        far = plane(P, HEAD + V(-.16, 0, -.10), (-.75, 0, -.6)); d = s.bodyf(P); near = far < .30; hd = np.full(len(P), 1., F32); hd[near] = s.headf(s.loc(P[near])) * HS; d = smin(d, hd, .035); hq = s.loc(P); fur = step(.10, -.02, hq[:, 0]) * step(.10, .16, P[:, 2]); amp = .0035 + .007 * (step(.18, .34, P[:, 0]) * step(.56, .62, P[:, 2]) * step(.44, .38, P[:, 0]) + step(-.42, -.47, P[:, 0]) * step(.56, .62, P[:, 2]) + .8 * step(-.30, -.38, P[:, 0]) * step(.30, .36, P[:, 2]) * step(.52, .46, P[:, 2])); return d - fur * amp * 2.2 * s.hair(P, 34, 7)

    def body(s):
        A, T = mesh(s.whole, V(-.68, -.24, -.01), V(.90, .24, 1.06), .0058); A, T = K.components(A, T); s.add('body', A, T, s.fur, 5000, s.skin(A, T), keep=.4 + .6 * step(-.05, .05, s.loc(A)[:, 0]))
    def fur(s, Q, X, N):
        P = AR(Q); q = s.loc(P); x, y, z = P.T; hx, hy, hz = q[:, 0], np.abs(q[:, 1]), q[:, 2]; st = s.hair(P, 210, 16); st2 = s.hair(P, 70, 9, 8); big = fbm(P, 7, 3, .55, 5) - .5; head = step(-.02, .04, hx) * (z > .60)
        c = np.tile(SAND, (len(P), 1)); saddle = step(.60, .70, z + .10 * big) * step(-.62, -.40, x) * step(.42, .2, x); c = mixc(c, SAND2, .75 * saddle); belly = step(.47, .40, z + .08 * big) * step(-.36, -.2, x) * step(.36, .24, x) * (np.abs(y) < .11); front = step(.30, .37, x) * step(.62, .54, z); c = mixc(c, CREAM, np.maximum(belly, .75 * front)); c = mixc(c, CREAM, .80 * step(.30, .10, z + .10 * big)); c = mixc(c, CREAM, .25 * step(-.40, -.44, x) * step(.80, .70, z) * step(.52, .60, z) * (x > -.5)); c = mixc(c, DARK, .75 * step(.12, .02, np.linalg.norm(P - AR(TAIL[-1]), axis=1)))
        qe = np.stack([hx, hy, hz], 1).astype(F32); c = mixc(c, DARK, .94 * step(.006, .001, s.earf(qe)) * step(.105, .080, hz) * (z > .6)); mask = step(.135, .185, hx + .05 * st2) * head; lower = step(.085, .15, hx) * step(-.005, -.03, hz) * head; c = mixc(c, DARK * .75, np.maximum(mask, lower) * .97); c = mixc(c, DARK, .60 * head * np.exp(-((hx - .150) / .030) ** 2 - ((hy - .042) / .022) ** 2 - ((hz - .054) / .020) ** 2)); c = mixc(c, SAND2, .40 * head * np.exp(-(hy / .010) ** 2) * step(.10, .14, hz + hx * .5) * (hx < .13)); c = mixc(c, CREAM, .30 * head * np.exp(-((hx - .118) / .012) ** 2 - ((hy - .034) / .014) ** 2) * (hz > .06))
        k = np.where(hx > .13, .35, 1.) * np.where(z < .06, .5, 1.); c = c * (1 + k * (1.15 * st + .55 * st2 + .25 * big))[:, None]; hgt = k * (.0030 * st + .0032 * st2); ro = np.full(len(P), .88, F32)
        nose = ellipsoid(AR(q), (.287, 0, .026), (.0185, .0250, .0185)) < .0008; c = np.where(nose[:, None], BLACK * .8, c); hole = np.hypot(np.hypot(hy - .0095, hz - .022), np.maximum(0, .296 - hx)) < .0065; c = np.where(hole[:, None], BLACK * .2, c); ro = np.where(nose, .28, ro)
        ex, ey, ez = hx - .143, hy - .0425, hz - .0580; er = np.sqrt(ex ** 2 + ey ** 2 + ez ** 2); vv = AR(nrm(V(.55, .80, .18))); side = np.stack([ex, ey, ez], 1) @ vv; off = np.sqrt(np.maximum(er ** 2 - side ** 2, 0)); eye = (er < .0198) & (side > 0) & (off < .0158) & (ez + .10 * ex < .0122 + .50 * (ex - .010)) & (ez + .10 * ex > -.0125); lid = (er < .026) & (side > 0) & (off < .0192) & (ez + .10 * ex < .0158 + .50 * (ex - .010)) & ~eye & (z > .6); c = np.where(lid[:, None], BLACK * .8, c); c = np.where(eye[:, None], np.where((off < .0082)[:, None], BLACK * .2, lin('#7a4617')), c); gl = eye & (np.sqrt((ez - .0048) ** 2 + (ex - .0145) ** 2 + (ey - .0110) ** 2) < .0036); c = np.where(gl[:, None], lin('#ffffff'), c); ro = np.where(eye, .10, ro)
        mouth = (hx > .096) & (hy < .0335) & (np.abs(hz + .028 + .10 * hx) < .0125 + .05 * np.clip(hx - .09, 0, .2)) & (z > .55); c = np.where(mouth[:, None], lin('#7c2f30') * np.interp(hx, [.09, .22], [.35, 1.])[:, None], c); ro = np.where(mouth, .35, ro); qf = np.stack([hx, hy, hz], 1).astype(F32); tooth = np.minimum(capsule(qf, (.262, .0225, -.018), (.264, .0225, -.036), .0058, .0018), capsule(qf, (.236, .0225, -.052), (.238, .0225, -.034), .0058, .0018)) < .0008; c = np.where(tooth[:, None], lin('#f3ead6'), c)
        a = np.abs(np.where(x > 0, x - LEGS['F'][3][0], x - LEGS['B'][3][0]) - .080); claw = (z < .032) & (z > .008) & (a < .016) & (N[:, 0] > .75); c = np.where(claw[:, None], c * .28, c); c = np.where(((z < .006) & (N[:, 2] < -.5))[:, None], BLACK * 1.6, c); hgt = np.where(mouth | nose | eye | tooth, 0, hgt); return np.clip(c, .003, .85), hgt.astype(F32), ro.astype(F32)

    def tongue(s):
        sw = Sweep([(.085, 0, -.044), (.160, .003, -.046), (.222, .008, -.050), (.258, .015, -.068), (.268, .020, -.105), (.264, .023, -.142)], V(0, 0, 1), [(.004, .004, .018, .018, 2.4), (.0048, .0048, .022, .022, 2.4), (.0052, .0052, .024, .024, 2.4), (.0055, .0055, .024, .024, 2.4), (.0052, .0052, .024, .024, 2.4), (.004, .004, .013, .013, 2.2)], 40); A, T = mesh(lambda P: sw(P), V(.06, -.04, -.17), V(.30, .06, -.02), .0028); a, b = lin('#d9696f'), lin('#b8464f')
        def col(Q, X, N): P = AR(Q); g = fbm(P, 180, 2, .5, 3); m = np.exp(-((P[:, 1] - np.interp(P[:, 0] - P[:, 2], [.2, .4], [.006, .022])) / .0035) ** 2); c = mixc(np.tile(a, (len(P), 1)), b, .7 * m) * (.88 + .24 * g)[:, None]; return c, g * .0005, np.full(len(P), .30, F32)
        i = s.rig.ix; W = s.rig.zero(len(A)); t = step(.195, .225, A[:, 0]); u = step(-.060, -.090, A[:, 2]) * t; W[:, i['jaw']] = 1 - t; W[:, i['tongue']] = t - u; W[:, i['tongue2']] = u; s.add('tongue', AR(HEAD + A @ s.R.T * HS), T, col, 190, W, Q=A)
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
                    d = nrm(nrm(L[j] - L[j - 1]) + nrm(L[j + 1] - L[j])); ww = (.045, .026, .018)[j - 1]; t = np.where((t >= j - 1), j - 1 + step(-ww, ww, (P - L[j]) @ d) * (t >= j - 1), t)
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
