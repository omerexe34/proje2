"""rider_b: garments. Quad cages laid around the body like sewing patterns (closed torso tube with set-in sleeves; pelvis tube that
splits into two legs), draped with an XPBD cloth simulation on the posed body, from the rest pose into a riding pose.

A garment is a cage subdivided once (= game mesh, L1) and three times (= high-poly, L3). Subdivision keeps parent vertices first,
so L1 is a vertex subset of L3 and both share one UV layout: baking needs no ray casts.
"""
import math, os, time
from dataclasses import dataclass, field
import numpy as np
from scipy.interpolate import PchipInterpolator
import rider_b_native as nv
from rider_b_rig import Build, Skeleton, SIDES, unit, V as Vec, blend_pose
from rider_b_body import Body, Ring, torso_rows, body_weights, smooth_weights, top4, lbs, lbs_inverse, dqs, sstep, BI, BONES
from rider_b_mesh import *


@dataclass
class TopStyle:
    """Jersey, T-shirt or shirt."""
    ease: float = 0.014                       # gap to the ribcage
    hang: float = 0.96                        # how much of the chest girth the waist keeps (1 = straight tube)
    hem: tuple = (0.010, -0.012, -0.095)       # hem height above the hip joints: front, side, back
    sleeve_end: float = 1.90                  # 1 = elbow, 2 = wrist
    sleeve_r: tuple = ((0.0, 0.070), (0.35, 0.068), (0.7, 0.063), (1.0, 0.060), (1.4, 0.055), (1.75, 0.045), (2.0, 0.036))     # radius along the arm
    cuff_r: float = 0.0375
    neck_r: float = 0.012                     # gap collar to neck
    collar_h: float = 0.020
    slack: tuple = (1.030, 1.055)             # rest length factor of torso / sleeves along the limb


@dataclass
class BottomStyle:
    waist: float = 0.100                      # top edge above the hip joints
    leg_end: float = 1.875                    # 1 = knee, 2 = ankle
    ease: float = 0.010
    leg_ease: tuple = ((0.0, 0.010), (0.5, 0.011), (0.85, 0.009), (1.0, 0.008), (1.25, 0.012), (1.6, 0.014), (2.0, 0.010))
    cuff_r: float = 0.046
    slack: float = 1.035


NT, NA, NB, NTOP = 28, 4, 4, 2       # torso columns; armhole: bottom, front/back and top edges  → 14 sleeve columns


class Cage:
    """Vertices added by key; quads by keys; per-vertex notes used later for weights, UVs and design."""

    def __init__(self): self.v, self.k, self.f, self.tag, self.info = [], {}, [], [], []

    def add(self, key, p, info=None):
        if key not in self.k: self.k[key] = len(self.v); self.v.append(np.asarray(p, float)); self.info.append(info or {})
        return self.k[key]

    def quad(self, *keys, tag=''): self.f.append([self.k[q] for q in keys]); self.tag.append(tag)

    def arrays(self):
        V = np.array(self.v); F, self.flipped = consistent(V, np.array(self.f)); return V, F, np.array(self.tag)


def ring_curve(a, f, b, p, n=720):
    """Superellipse section → (n, 2) points (x front, y left) and cumulative arc length, starting at the front centre."""
    t = np.linspace(0, 2 * math.pi, n + 1); d = np.where(np.cos(t) > 0, f, b)
    r = (np.abs(np.cos(t)) ** p / d ** p + np.abs(np.sin(t)) ** p / a ** p) ** (-1 / p)
    P = np.stack([r * np.cos(t), r * np.sin(t)], 1); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return P, s / s[-1]


def ring_at(a, f, b, p, frac):
    P, s = ring_curve(a, f, b, p); frac = np.asarray(frac) % 1.0
    return np.stack([np.interp(frac, s, P[:, 0]), np.interp(frac, s, P[:, 1])], -1)


def top_cage(body: Body, st: TopStyle):
    """Quad cage of a long- or short-sleeved top in the rest pose."""
    sk, b = body.sk, body.b; J = sk.J; H = J['hips'][2]; c = Cage(); k = b.torso / 0.525
    rows = np.array(torso_rows(b)); chest = rows[np.argmax(rows[:, 1] * (rows[:, 0] > 0.3 * k))]
    ip = [PchipInterpolator(rows[:, 0], rows[:, i]) for i in range(1, 5)]
    xc = lambda z: np.interp(z - H, body.trunk.t, body.trunk.P[:, 0])
    sh = {s: J['upperArm' + s] for s, _ in SIDES}; zap = sh['L'][2] - 0.112
    def sec(z):
        zz = np.clip(z - H, 0.0, 0.40 * k); a, f, bk, p = (float(i(zz)) for i in ip); e = st.ease
        return max(a + e, st.hang * (chest[1] + e)), max(f + e + 0.004, st.hang * 0.97 * (chest[2] + e)), max(bk + e, st.hang * 0.93 * (chest[3] + e)), p
    nr = 9; fr = np.arange(NT) / NT
    ang = np.cos(2 * math.pi * fr); hem = H + np.where(ang > 0, st.hem[1] + (st.hem[0] - st.hem[1]) * ang ** 2, st.hem[1] + (st.hem[2] - st.hem[1]) * ang ** 2)
    for j in range(nr + 1):
        for i in range(NT):
            z = hem[i] + (zap - hem[i]) * (j / nr) ** 0.97; x, y = ring_at(*sec(z), fr[i]); c.add(('t', i, j), (xc(z) + x, y, z), dict(part='torso', row=j))
    for j in range(nr):
        for i in range(NT): c.quad(('t', i, j), ('t', (i + 1) % NT, j), ('t', (i + 1) % NT, j + 1), ('t', i, j + 1), tag='torso')
    # hem lip, turned inside
    for i in range(NT):
        p = c.v[c.k['t', i, 0]]; ctr = np.array([xc(p[2]), 0, p[2]]); c.add(('tl', i), p + unit(ctr - p) * 0.006 + Vec(0, 0, 0.016), dict(part='lip'))
    for i in range(NT): c.quad(('tl', i), ('tl', (i + 1) % NT), ('t', (i + 1) % NT, 0), ('t', i, 0), tag='lip')
    # yoke above the armpits. half = number of front columns from the centre to the armhole
    half = (NT // 2 - NA) // 2; nk = 2                                           # nk: column of the neck point
    off_f = [(.068, -.035, -.108), (.083, -.042, -.063), (.078, -.035, -.018), (.060, -.018, .024), (.033, 0, .054)]
    off_b = [(-.052, -.030, -.108), (-.092, -.036, -.068), (-.094, -.027, -.020), (-.070, -.014, .024), (-.034, 0, .054)]
    N = J['neck']; rn = 0.063 + 0.012 * b.fat + st.neck_r
    neckf = [N + (0.076 + st.neck_r, 0, -0.012), N + (0.064 + st.neck_r, 0.044, 0.004), N + (0.030, rn + 0.004, 0.036)]          # front neckline centre → side front
    neckb = [N + (-0.066 - st.neck_r, 0, 0.040), N + (-0.056 - st.neck_r, 0.042, 0.043), N + (-0.034, rn + 0.002, 0.049)]
    necks = N + (-0.002, rn + 0.008, 0.046)
    if b.bust: pass
    for s, sg in SIDES:
        S = sh[s]; m = np.array([1, sg, 1.0]); col = lambda i: (i * sg) % NT                                   # signed column → ring index
        fk = [c.v[c.k['t', col(half), nr]]] + [S * [1, sg, 1] + np.array(o) for o in off_f[1:]]
        bk = [c.v[c.k['t', col(NT // 2 - half), nr]]] + [S * [1, sg, 1] + np.array(o) for o in off_b[1:]]
        fk[0] = fk[0] * m; bk[0] = bk[0] * m
        tops = S * [1, sg, 1] + np.array([0.0, 0.004, 0.066])
        # top lines (row nk+… along the shoulder): front line, ridge, back line; from armhole (0) to neck (half - nk)
        L = half - nk
        for h in range(L + 1):
            w = h / L; up = 0.012 * math.sin(math.pi * w)
            for nme, A, B in (('f', fk[4], neckf[2]), ('r', tops, necks), ('b', bk[4], neckb[2])):
                c.add(('s', s, nme, h), (np.array(A) * (1 - w) + np.array(B) * w + (0, 0, up - 0.012 * w * (1 - w) * 4)) * m, dict(part='yoke'))
        for h in range(L):
            for p, q in (('f', 'r'), ('r', 'b')):
                a = [('s', s, p, h), ('s', s, q, h), ('s', s, q, h + 1), ('s', s, p, h + 1)]; c.quad(*(a if sg < 0 else a[::-1]), tag='yoke')
        for side, K, neck, base in (('f', fk, neckf, 0), ('b', bk, neckb, NT // 2)):
            for r in range(1, 5):
                w = r / 4
                for i in range(0, half + 1):                                      # columns centre → armhole
                    key = ('y', side, i * sg if i else 0, r)
                    if r == 4 and i >= nk: c.k[key] = c.k[('s', s, side, half - i)]; continue
                    cc = i if side == 'f' else NT // 2 - i
                    lo = c.v[c.k['t', col(cc), nr]] * m; edge = np.array(K[r]); topc = np.array(neck[min(i, 2)]) if i <= nk else None
                    if i == half: p = edge
                    else:
                        tip = np.array(neck[i]) if i < nk else np.array(c.v[c.k[('s', s, side, half - i)]]) * m
                        u = i / half; p = lo * (1 - w) + tip * w; straight = (np.array(K[0]) * (1 - w) + np.array(K[4]) * w)
                        p = p + (edge - straight) * u ** 2 + (np.array([0.020 if side == 'f' else -0.026, 0, 0]) * math.sin(math.pi * w) * (1 - u ** 2))
                    c.add(key, p * m, dict(part='yoke'))
            kk = lambda i, r: ('t', col(i if side == 'f' else NT // 2 - i), nr) if r == 0 else ('y', side, i * sg if i else 0, r)
            for r in range(4):
                for i in range(half):
                    a = [kk(i, r), kk(i + 1, r), kk(i + 1, r + 1), kk(i, r + 1)]; fl = (sg > 0) == (side == 'f'); c.quad(*(a if fl else a[::-1]), tag='yoke')
        # sleeve: 14 columns, index 0 = top, 1..5 front (top → armpit), 7 = under the arm, 9..13 back
        hole = [('s', s, 'r', 0), ('s', s, 'f', 0)] + [('y', 'f', half * sg, r) for r in (3, 2, 1)] + [('t', col(i), nr) for i in range(half, half + NA + 1)] + [('y', 'b', half * sg, r) for r in (1, 2, 3)] + [('s', s, 'b', 0)]
        ns = len(hole); arm = getattr(body, 'arm' + s); HP = np.array([c.v[c.k[h]] for h in hole])
        t0, x0, y0, _ = arm.local(HP); a0 = np.unwrap(np.arctan2(y0, x0)); r0 = np.hypot(x0, y0)
        # column 0 (shoulder top) lies near angle 90°; go round evenly, with the winding found on the armhole itself
        sgn = np.sign(a0[3] - a0[0]); a1 = a0[0] + sgn * np.arange(ns) * 2 * math.pi / ns; a1 += np.mean(a0 - a1)
        rad = PchipInterpolator([q[0] for q in st.sleeve_r], [q[1] for q in st.sleeve_r]); nl = max(4, int(round(15 * (st.sleeve_end - 0.12) / 1.78)))
        for j in range(1, nl + 1):
            w = j / nl; ww = w ** 0.92; e = sstep(0, 0.55, w)
            t = t0 * (1 - ww) + st.sleeve_end * ww; a = a0 * (1 - e) + a1 * e; r = r0 * (1 - e) + rad(np.clip(t, 0, 2)) * e
            if j == nl: r = np.full(ns, st.cuff_r)
            i = np.clip(np.searchsorted(arm.t, t, side='right') - 1, 0, len(arm.t) - 2); f = ((t - arm.t[i]) / (arm.t[i + 1] - arm.t[i]))[:, None]; lp = lambda A: A[i] * (1 - f) + A[i + 1] * f
            P = lp(arm.P) + r[:, None] * (np.cos(a)[:, None] * lp(arm.F) + np.sin(a)[:, None] * lp(arm.O))
            for q in range(ns): c.add(('a', s, q, j), P[q], dict(part='sleeve' + s, row=j))
        key = lambda q, j: hole[q % ns] if j == 0 else ('a', s, q % ns, j)
        for j in range(nl):
            for q in range(ns):
                a = [key(q, j), key(q + 1, j), key(q + 1, j + 1), key(q, j + 1)]; c.quad(*(a if sg < 0 else a[::-1]), tag='sleeve' + s)
        for q in range(ns):                                                          # cuff lip
            p = c.v[c.k['a', s, q, nl]]; ctr = np.mean([c.v[c.k['a', s, i, nl]] for i in range(ns)], 0); ax = unit(ctr - np.mean([c.v[c.k['a', s, i, nl - 1]] for i in range(ns)], 0))
            c.add(('al', s, q), p + unit(ctr - p) * 0.005 - ax * 0.014, dict(part='lip'))
        for q in range(ns):
            a = [('a', s, q, nl), ('a', s, (q + 1) % ns, nl), ('al', s, (q + 1) % ns), ('al', s, q)]; c.quad(*(a if sg < 0 else a[::-1]), tag='lipsleeve' + s)
        c.k['hole' + s] = [c.k[h] for h in hole]; c.k['nl'] = nl
    # collar: ring of 12 around the neck, front centre first, towards the left
    ring = [('y', 'f', 0, 4), ('y', 'f', 1, 4), ('s', 'L', 'f', L), ('s', 'L', 'r', L), ('s', 'L', 'b', L), ('y', 'b', 1, 4), ('y', 'b', 0, 4), ('y', 'b', -1, 4), ('s', 'R', 'b', L), ('s', 'R', 'r', L), ('s', 'R', 'f', L), ('y', 'f', -1, 4)]
    RP = np.array([c.v[c.k[r]] for r in ring]); ctr = RP.mean(0); nn = unit(J['head'] - J['neck'] + Vec(0.03, 0, 0)); h = st.collar_h
    for lv, (up, inn) in enumerate(((h * 0.55, 0.002), (h, 0.006), (h * 0.55, 0.013))):
        for i, p in enumerate(RP):
            o = p - ctr; o -= nn * o.dot(nn); c.add(('c', i, lv + 1), p + nn * up - unit(o) * inn, dict(part='collar'))
    kk = lambda i, lv: ring[i % 12] if lv == 0 else ('c', i % 12, lv)
    for lv in range(3):
        for i in range(12): c.quad(kk(i, lv), kk(i + 1, lv), kk(i + 1, lv + 1), kk(i, lv + 1), tag='collar' if lv < 2 else 'lipcollar')
    c.ring, c.nr, c.half, c.nk = ring, nr, half, nk
    return c


def bottom_cage(body: Body, st: BottomStyle):
    """Quad cage of trousers or shorts: 28 columns at the waist, 14 + 4 around each leg."""
    sk, b = body.sk, body.b; J = sk.J; H = J['hips'][2]; c = Cage(); rows = np.array(torso_rows(b)); ip = [PchipInterpolator(rows[:, 0], rows[:, i]) for i in range(1, 5)]
    xc = lambda z: np.interp(z - H, body.trunk.t, body.trunk.P[:, 0]); fr = np.arange(NT) / NT; nr = 6
    # the ring where the legs part: front / side / back height
    ang = np.cos(2 * math.pi * fr); low = H + np.where(ang > 0, -0.055 + (-0.096 + 0.055) * ang ** 2, -0.055 + (-0.100 + 0.055) * ang ** 2)
    for j in range(nr + 1):
        for i in range(NT):
            z = H + st.waist + (low[i] - H - st.waist) * (j / nr); zz = max(z - H, -0.06); a, f, bk, p = (float(q(zz)) for q in ip); e = st.ease
            x, y = ring_at(a + e, f + e, bk + e, p, fr[i]); c.add(('p', i, j), (xc(max(z, H - 0.06)) + x, y, z), dict(part='pelvis', row=j))
    for j in range(nr):
        for i in range(NT): c.quad(('p', i, j + 1), ('p', (i + 1) % NT, j + 1), ('p', (i + 1) % NT, j), ('p', i, j), tag='pelvis')
    for i in range(NT):
        p = c.v[c.k['p', i, 0]]; ctr = np.array([xc(p[2]), 0, p[2]]); c.add(('pl', i), p + unit(ctr - p) * 0.006 - Vec(0, 0, 0.012), dict(part='lip'))
    for i in range(NT): c.quad(('p', i, 0), ('p', (i + 1) % NT, 0), ('pl', (i + 1) % NT), ('pl', i), tag='lip')
    zc = H - 0.128
    for q, (x, dz) in enumerate(((0.050, 0.010), (-0.008, 0.0), (-0.064, 0.006))): c.add(('cr', q), (x, 0, zc + dz), dict(part='crotch'))
    for s, sg in SIDES:
        leg = getattr(body, 'leg' + s); col = lambda i: (i * sg) % NT
        top = [('p', col(i), nr) for i in range(NT // 2 + 1)] + [('cr', 2), ('cr', 1), ('cr', 0)]; ns = len(top); HP = np.array([c.v[c.k[h]] for h in top])
        t0, x0, y0, _ = leg.local(HP); a0 = np.unwrap(np.arctan2(y0, x0)); r0 = np.hypot(x0, y0)
        a1 = np.radians(-50 + 20 * np.arange(ns)); a0 += 2 * math.pi * np.round((a1.mean() - a0.mean()) / (2 * math.pi))
        t0 = np.minimum(t0, 0.36); ez = PchipInterpolator([q[0] for q in st.leg_ease], [q[1] for q in st.leg_ease]); nl = max(4, int(round(19 * (st.leg_end - 0.2) / 1.675)))
        for j in range(1, nl + 1):
            w = j / nl; ww = w ** 0.97; e = sstep(0, 0.40, w); t = t0 * (1 - ww) + st.leg_end * ww; a = a0 * (1 - e) + a1 * e
            r = r0 * (1 - e) + (leg.radius(np.clip(t, 0, 2), a % (2 * math.pi)) + ez(np.clip(t, 0, 2))) * e
            if j == nl: r = np.full(ns, st.cuff_r) if st.cuff_r else r
            i = np.clip(np.searchsorted(leg.t, t, side='right') - 1, 0, len(leg.t) - 2); f = ((t - leg.t[i]) / (leg.t[i + 1] - leg.t[i]))[:, None]; lp = lambda A: A[i] * (1 - f) + A[i + 1] * f
            P = lp(leg.P) + r[:, None] * (np.cos(a)[:, None] * lp(leg.F) + np.sin(a)[:, None] * lp(leg.O))
            for q in range(ns): c.add(('l', s, q, j), P[q], dict(part='leg' + s, row=j))
        key = lambda q, j: top[q % ns] if j == 0 else ('l', s, q % ns, j)
        for j in range(nl):
            for q in range(ns):
                a = [key(q, j), key(q + 1, j), key(q + 1, j + 1), key(q, j + 1)]; c.quad(*(a[::-1] if sg > 0 else a), tag='leg' + s)
        for q in range(ns):
            p = c.v[c.k['l', s, q, nl]]; ctr = np.mean([c.v[c.k['l', s, i, nl]] for i in range(ns)], 0); ax = unit(ctr - np.mean([c.v[c.k['l', s, i, nl - 1]] for i in range(ns)], 0))
            c.add(('ll', s, q), p + unit(ctr - p) * 0.005 - ax * 0.014, dict(part='lip'))
        for q in range(ns):
            a = [('l', s, q, nl), ('l', s, (q + 1) % ns, nl), ('ll', s, (q + 1) % ns), ('ll', s, q)]; c.quad(*(a[::-1] if sg > 0 else a), tag='lipleg' + s)
        c.k['nl'] = nl
    c.nr = nr
    return c


# ---- drape -------------------------------------------------------------------------------------------------------

def cloth_constraints(V, F, axis=None, slack=None, stretch=1e-8, shear=2e-7, bend=4e-7):
    """Distance constraints (edges, quad diagonals) and bending triples of a quad mesh from its rest shape.
    axis: per-vertex limb direction, slack: per-vertex factor: how much longer the cloth is than the limb along that direction."""
    F = np.asarray(F); n = len(V); E, FE, cnt = edges_of(F); d = V[E[:, 1]] - V[E[:, 0]]; L = np.linalg.norm(d, axis=1)
    D = np.concatenate([F[:, [0, 2]], F[:, [1, 3]]]); dd = V[D[:, 1]] - V[D[:, 0]]; Ld = np.linalg.norm(dd, axis=1)
    def slackened(e, d, l):
        if axis is None: return l
        a = axis[e].mean(1); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9); c2 = ((d * a).sum(1) / np.maximum(l, 1e-12)) ** 2
        return l * (1 + (slack[e].mean(1) - 1) * c2)
    # bending: opposite edges at every regular interior vertex
    # corner k of a face: its neighbours are k-1 and k+1; the edge opposite to e=(v,a) at v belongs to the faces not touching e
    # opposite neighbours at every interior vertex: next[v, a] = b when some face has … a, v, b …
    v = F.ravel(); a = np.roll(F, 1, 1).ravel(); b = np.roll(F, -1, 1).ravel(); o = np.lexsort((a, v)); v, a, b = v[o], a[o], b[o]
    key = v.astype(np.int64) * n + a; val = np.bincount(v, minlength=n)
    def nxt(vv, aa):
        k = vv.astype(np.int64) * n + aa; i = np.minimum(np.searchsorted(key, k), len(key) - 1); return np.where(key[i] == k, b[i], -1)
    T = []
    for m in np.unique(val):
        if m < 4: continue
        s = np.nonzero(val[v] == m)[0]; vv, st = v[s], a[s]; cur = st.copy()
        for _ in range(m // 2): cur = np.where(cur >= 0, nxt(vv, np.maximum(cur, 0)), -1)
        ok = (cur >= 0) & (st < cur) if m % 2 == 0 else (cur >= 0); T.append(np.stack([st[ok], vv[ok], cur[ok]], 1))
    T = np.concatenate(T)
    T = np.array(T, np.int32); c = (V[T[:, 0]] + V[T[:, 1]] + V[T[:, 2]]) / 3; h0 = np.linalg.norm(V[T[:, 1]] - c, axis=1)
    C = np.concatenate([E, D]); rest = np.concatenate([slackened(E, d, L), slackened(D, dd, Ld)])
    cs = np.concatenate([np.full(len(E), stretch), np.full(len(D), shear)]); cc = np.concatenate([np.full(len(E), stretch * 4), np.full(len(D), shear * 2)])
    rng = np.random.default_rng(3); p = rng.permutation(len(C)); q = rng.permutation(len(T))                    # random order: no directional bias in Gauss-Seidel
    return C[p], rest[p], cs[p], cc[p], (T[q], h0[q], np.full(len(T), bend))


class Collider:
    """The posed body: dual-quaternion skinned so that bent joints keep their volume."""

    def __init__(self, body: Body, V, F):
        self.sk = body.sk; self.V, self.F = V, F
        W = body_weights(self.sk, V); self.W = smooth_weights(W, F, 10)
        self.bvh = nv.BVH(V, F)

    def at(self, M): return dqs(self.V, self.W, M)


@dataclass
class Fabric:
    """Physical constants of a cloth (SI)."""
    mass: float = 0.20                       # kg/m2
    stretch: float = 1500.0                  # N/m
    shear: float = 60.0                      # N/m
    bend: float = 4e-6                       # N m


def drape(col: Collider, rest, F, W, pin, poses, fabric=Fabric(), motion=50, settle=30, sub=20, thick=0.0035, axis=None, slack=None,
          friction=0.3, damp=3.0, selfr=0.0, start=None, gravity=(0, 0, -9.8), force=None, log=''):
    """Simulates one garment level. poses(t): bone matrices for t in 0..1. start: initial positions (then the body does not move).
    → positions in the final pose."""
    t0 = time.time(); E, _, _ = edges_of(F); h = float(np.median(np.linalg.norm(rest[E[:, 1]] - rest[E[:, 0]], axis=1))); m = fabric.mass * h * h
    C, L, cs, cc, bend_ = cloth_constraints(rest, F, axis, slack, stretch=m / fabric.stretch, shear=m / fabric.shear, bend=m * h * h / (9 * fabric.bend))
    n = len(rest); X = np.ascontiguousarray((rest if start is None else start).copy()); Vel = np.zeros_like(X); w = np.ones(n); w[pin >= 0.999] = 0
    dt = 1 / 60 / sub; tc = time.time() - t0
    ts = ([sstep(0, 1, i / motion) for i in range(motion + 1)] if start is None else [1.0]) + [1.0] * settle
    M = poses(ts[0]); B0 = col.at(M); P0 = lbs(rest, W, M); last = ts[0]
    if start is None: X[:] = rest
    col.bvh.move(B0); pw = np.where(pin > 0, pin ** 2, 0.0); npairs = 0
    for i, t in enumerate(ts[1:]):
        if t != last: M = poses(t); B1 = col.at(M); P1 = lbs(rest, W, M)
        else: B1, P1 = B0, P0
        npairs = max(npairs, nv.cloth_run(col.bvh, B0, B1, X, Vel, w, C, L, cs, cc, sub, dt, bend=bend_, damp=damp + (8.0 if i > len(ts) - 10 else 0), thick=thick, friction=friction, recol=max(5, sub // 3),
                     pin0=P0, pin1=P1, pinw=pw, selfr=selfr, X0=rest, gravity=gravity, force=force))
        B0, P0, last = B1, P1, t
    if log:
        pr = np.zeros(8); nv.LIB.get_prof(nv._d(pr)); print('   contact %.1f s, self %.1f, constraints %.1f, collide %.1f' % tuple(pr[:4]))
        ne = len(E); d = np.linalg.norm(X[C[:, 0]] - X[C[:, 1]], axis=1) / L; e = cs == cs.min()
        print(f'  {log}: {n} verts, h {h * 1000:.1f} mm, {len(ts) - 1} frames × {sub}, {tc:.1f} + {time.time() - t0 - tc:.1f} s, self pairs {npairs}, strain {(d[e] - 1).mean() * 100:.1f} % (95 %: {np.percentile(d[e] - 1, 95) * 100:.1f} %)', flush=True)
    return X
