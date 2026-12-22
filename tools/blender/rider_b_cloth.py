"""rider_b: garments. Quad cages laid around the body like sewing patterns (closed torso tube with set-in sleeves; pelvis tube that
splits into two legs), draped with an XPBD cloth simulation on the posed body, from the rest pose into a riding pose.

A garment is a cage subdivided once (= game mesh, L1) and three times (= high-poly, L3). Subdivision keeps parent vertices first,
so L1 is a vertex subset of L3 and both share one UV layout: baking needs no ray casts.
"""
import copy, math, os, time
from dataclasses import dataclass, field
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
import rider_b_native as nv
from rider_b_rig import Build, Skeleton, SIDES, unit, V as Vec, blend_pose
from rider_b_body import Body, Ring, torso_rows, body_weights, smooth_weights, top4, lbs, lbs_inverse, dqs, sstep, BI, BONES
from rider_b_mesh import *


@dataclass
class TopStyle:
    """Jersey, T-shirt or shirt."""
    ease: float = 0.014                       # gap to the ribcage
    hip_ease: float = 0.024                   # extra room at the hem, for hips and trousers
    hang: float = 0.96                        # how much of the chest girth the waist keeps (1 = straight tube)
    hem: tuple = (0.006, -0.008, -0.118)       # hem height above the hip joints: front, side, back
    sleeve_end: float = 1.90                  # 1 = elbow, 2 = wrist
    sleeve_r: tuple = ((0.0, 0.068), (0.35, 0.064), (0.7, 0.059), (1.0, 0.056), (1.4, 0.049), (1.75, 0.041), (2.0, 0.0355))     # radius along the arm
    cuff_r: float = 0.0375
    neck_r: float = 0.012                     # gap collar to neck
    collar_h: float = 0.020
    slack: tuple = (1.060, 1.135)             # rest length factor of torso / sleeves along the limb
    girth: tuple = (1.055, 1.075)             # the same around them
    hem_girth: float = 1.0                    # the same at the hem
    hug: float = 0.007                        # largest gap between the hem and what is worn below it, at the back (more in front)
    bend: float = 1.2e-6                      # N m; 1e-6 thin sports knit … 1e-5 flannel
    gust: float = 12.0                        # m/s2, shakes the cloth while it settles
    via: bool = False                         # drape through a deep crouch
    hem_stiff: float = 14.0                   # the hem is folded and stitched: so much stiffer than the cloth


@dataclass
class BottomStyle:
    waist: float = 0.100                      # top edge above the hip joints
    leg_end: float = 1.930                    # 1 = knee, 2 = ankle
    ease: float = 0.010
    leg_ease: tuple = ((0.0, 0.010), (0.5, 0.011), (0.85, 0.009), (1.0, 0.007), (1.25, 0.009), (1.6, 0.010), (2.0, 0.008))
    cuff_r: float = 0.0445
    slack: float = 1.130
    girth: float = 1.060
    bend: float = 1.5e-6
    gust: float = 12.0
    via: bool = True


WAIST = 0.100                       # trouser waist above the hip joints
NT, NA, NB, NTOP = 28, 4, 4, 2       # torso columns; armhole: bottom, front/back and top edges  → 14 sleeve columns


class Cage:
    """Vertices added by key; quads by keys; per-vertex notes used later for weights, UVs and design."""

    def __init__(self): self.v, self.k, self.f, self.tag, self.info, self.limb = [], {}, [], [], [], {}

    def add(self, key, p, info=None):
        if key not in self.k: self.k[key] = len(self.v); self.v.append(np.asarray(p, float)); self.info.append(info or {})
        return self.k[key]

    def note(self, side, keys, t, a, r):
        """Limb coordinates of cage vertices: position along the limb, angle around it, mean radius of the ring."""
        d = self.limb.setdefault(side, {}); r = float(np.mean(r))
        for k, ti, ai in zip(keys, np.broadcast_to(t, len(keys)), np.broadcast_to(a, len(keys))): d[self.k[k]] = (float(ti), math.cos(ai), math.sin(ai), r)

    def limb_table(self, side, ring):
        """(n, 4) table for all vertices; away from the limb it is measured on the body part `ring`."""
        t, x, y, _ = ring.local(np.array(self.v)); h = np.maximum(np.hypot(x, y), 1e-6); A = np.stack([t, x / h, y / h, np.minimum(h, .12)], 1)
        for i, q in self.limb[side].items(): A[i] = q
        return A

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
        zz = np.clip(z - H, 0.0, 0.40 * k); a, f, bk, p = (float(i(zz)) for i in ip); e = st.ease + st.hip_ease * (1 - sstep(-.02, .17 * k, z - H))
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
        t0, x0, y0, _ = arm.local(HP); a0 = np.unwrap(np.arctan2(y0, x0)); r0 = np.hypot(x0, y0); c.note(s, hole, t0, a0, r0)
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
            c.note(s, [('a', s, q, j) for q in range(ns)], t, a, r); a_end, r_end = a, r
        key = lambda q, j: hole[q % ns] if j == 0 else ('a', s, q % ns, j)
        for j in range(nl):
            for q in range(ns):
                a = [key(q, j), key(q + 1, j), key(q + 1, j + 1), key(q, j + 1)]; c.quad(*(a if sg < 0 else a[::-1]), tag='sleeve' + s)
        for q in range(ns):                                                          # cuff lip
            p = c.v[c.k['a', s, q, nl]]; ctr = np.mean([c.v[c.k['a', s, i, nl]] for i in range(ns)], 0); ax = unit(ctr - np.mean([c.v[c.k['a', s, i, nl - 1]] for i in range(ns)], 0))
            c.add(('al', s, q), p + unit(ctr - p) * 0.005 - ax * 0.014, dict(part='lip'))
        for q in range(ns):
            a = [('a', s, q, nl), ('a', s, (q + 1) % ns, nl), ('al', s, (q + 1) % ns), ('al', s, q)]; c.quad(*(a if sg < 0 else a[::-1]), tag='lipsleeve' + s)
        c.note(s, [('al', s, q) for q in range(ns)], st.sleeve_end, a_end, r_end); c.k['hole' + s] = [c.k[h] for h in hole]; c.k['nl'] = nl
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
        a1 = np.radians(-50 + 20 * np.arange(ns)); a0 += 2 * math.pi * np.round((a1.mean() - a0.mean()) / (2 * math.pi)); c.note(s, top, t0, a0, r0)
        t0 = np.minimum(t0, 0.36); ez = PchipInterpolator([q[0] for q in st.leg_ease], [q[1] for q in st.leg_ease]); nl = max(4, int(round(19 * (st.leg_end - 0.2) / 1.675)))
        for j in range(1, nl + 1):
            w = j / nl; ww = w ** 0.97; e = sstep(0, 0.40, w); t = t0 * (1 - ww) + st.leg_end * ww; a = a0 * (1 - e) + a1 * e
            r = r0 * (1 - e) + (leg.radius(np.clip(t, 0, 2), a % (2 * math.pi)) + ez(np.clip(t, 0, 2))) * e
            if j == nl: r = np.full(ns, st.cuff_r) if st.cuff_r else r
            i = np.clip(np.searchsorted(leg.t, t, side='right') - 1, 0, len(leg.t) - 2); f = ((t - leg.t[i]) / (leg.t[i + 1] - leg.t[i]))[:, None]; lp = lambda A: A[i] * (1 - f) + A[i + 1] * f
            P = lp(leg.P) + r[:, None] * (np.cos(a)[:, None] * lp(leg.F) + np.sin(a)[:, None] * lp(leg.O))
            for q in range(ns): c.add(('l', s, q, j), P[q], dict(part='leg' + s, row=j))
            c.note(s, [('l', s, q, j) for q in range(ns)], t, a, r); a_end, r_end = a, r
        key = lambda q, j: top[q % ns] if j == 0 else ('l', s, q % ns, j)
        for j in range(nl):
            for q in range(ns):
                a = [key(q, j), key(q + 1, j), key(q + 1, j + 1), key(q, j + 1)]; c.quad(*(a[::-1] if sg > 0 else a), tag='leg' + s)
        for q in range(ns):
            p = c.v[c.k['l', s, q, nl]]; ctr = np.mean([c.v[c.k['l', s, i, nl]] for i in range(ns)], 0); ax = unit(ctr - np.mean([c.v[c.k['l', s, i, nl - 1]] for i in range(ns)], 0))
            c.add(('ll', s, q), p + unit(ctr - p) * 0.005 - ax * 0.014, dict(part='lip'))
        for q in range(ns):
            a = [('l', s, q, nl), ('l', s, (q + 1) % ns, nl), ('ll', s, (q + 1) % ns), ('ll', s, q)]; c.quad(*(a[::-1] if sg > 0 else a), tag='lipleg' + s)
        c.note(s, [('ll', s, q) for q in range(ns)], st.leg_end, a_end, r_end); c.k['nl'] = nl
    c.nr = nr
    return c


# ---- drape -------------------------------------------------------------------------------------------------------

def cloth_constraints(V, F, axis=None, slack=None, girth=None, stiff=None, stretch=1e-8, shear=2e-7, bend=4e-7):
    """Distance constraints (edges, quad diagonals) and bending triples of a quad mesh from its rest shape.
    axis: per-vertex limb direction; slack, girth: per-vertex factors: how much larger the cloth is than the cage along / around the limb;
    stiff: per-vertex factor of the bending stiffness (hems and seams are several layers thick)."""
    F = np.asarray(F); n = len(V); E, FE, cnt = edges_of(F); d = V[E[:, 1]] - V[E[:, 0]]; L = np.linalg.norm(d, axis=1)
    D = np.concatenate([F[:, [0, 2]], F[:, [1, 3]]]); dd = V[D[:, 1]] - V[D[:, 0]]; Ld = np.linalg.norm(dd, axis=1)
    def slackened(e, d, l):
        if axis is None: return l
        a = axis[e].mean(1); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9); c2 = ((d * a).sum(1) / np.maximum(l, 1e-12)) ** 2
        return l * (1 + (slack[e].mean(1) - 1) * c2 + (0 if girth is None else (girth[e].mean(1) - 1) * (1 - c2)))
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
    return C[p], rest[p], cs[p], cc[p], (T[q], h0[q], np.full(len(T), bend) / (1.0 if stiff is None else stiff[T[q, 1]]))


class Collider:
    """The posed body: dual-quaternion skinned so that bent joints keep their volume."""

    def __init__(self, body: Body, V, F):
        self.sk = body.sk; self.V, self.F = V, F
        W = body_weights(self.sk, V); self.W = smooth_weights(W, F, 10)
        self.bvh = nv.BVH(V, F); self.off = None

    def at(self, M): return dqs(self.V, self.W, M)

    def wearing(self, X, F, gap=.001, reach=.045, most=.026):
        """The body with a garment on (cloth X, F in the rest pose): remembers how far that cloth stands off the skin, for the next layer."""
        N = vertex_normals(self.V, self.F); t = nv.tris_of(F); d, tr, _ = nv.BVH(X, F).rays(self.V - N * .001, N, reach); fn = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]); ok = (tr >= 0) & ((fn[tr] * N).sum(1) > 0)
        off = np.where(ok, d + gap, 0.0); A = lap_matrix(self.F, len(N))
        for _ in range(6): off = np.maximum(off, np.minimum(A @ off, off + .002))
        for _ in range(6): off = .5 * off + .5 * (A @ off)
        c = Collider.__new__(Collider); c.sk, c.F, c.W, c.V = self.sk, self.F, self.W, self.V; c.bvh = nv.BVH(c.V, c.F); c.off = np.minimum(off, most); return c

    def stand_off(self, X):
        """Extra distance to keep for cloth points X (the tree must be in the current pose)."""
        if self.off is None: return 0.0
        tr, ba, _, _, _ = self.bvh.closest(X, .08); return np.where(tr >= 0, (self.off[nv.tris_of(self.F)[tr]] * ba).sum(1), 0.0)


@dataclass
class Fabric:
    """Physical constants of a cloth (SI)."""
    mass: float = 0.20                       # kg/m2
    stretch: float = 1500.0                  # N/m
    shear: float = 60.0                      # N/m
    bend: float = 4e-6                       # N m


def drape(col: Collider, rest, F, W, pin, poses, fabric=Fabric(), motion=50, settle=30, sub=20, thick=0.0035, axis=None, slack=None, girth=None, stiff=None,
          friction=0.3, damp=3.0, selfr=0.0, start=None, gravity=(0, 0, -9.8), gust=0.0, seed=1, log=''):
    """Simulates one garment level. poses(t): bone matrices for t in 0..1. start: initial positions (then the body does not move).
    → positions in the final pose."""
    t0 = time.time(); E, _, _ = edges_of(F); h = float(np.median(np.linalg.norm(rest[E[:, 1]] - rest[E[:, 0]], axis=1))); m = fabric.mass * h * h
    C, L, cs, cc, bend_ = cloth_constraints(rest, F, axis, slack, girth, stiff, stretch=m / fabric.stretch, shear=m / fabric.shear, bend=m * h * h / (9 * fabric.bend))
    n = len(rest); X = np.ascontiguousarray((rest if start is None else start).copy()); Vel = np.zeros_like(X); w = np.ones(n); w[pin >= 0.999] = 0
    dt = 1 / 60 / sub; tc = time.time() - t0
    ts = ([sstep(0, 1, i / motion) for i in range(motion + 1)] if start is None else [1.0]) + [1.0] * settle
    M = poses(ts[0]); B0 = col.at(M); P0 = lbs(rest, W, M); last = ts[0]
    if start is None: X[:] = rest
    col.bvh.move(B0); pw = np.where(pin > 0, pin ** 2, 0.0); npairs = 0; rng = np.random.default_rng(seed); K = rng.normal(size=(14, 3)); K *= (2 * math.pi / rng.uniform(.07, .26, 14) / np.linalg.norm(K, axis=1))[:, None]; D_ = rng.normal(size=(14, 3)); D_ /= np.linalg.norm(D_, axis=1, keepdims=True); om = rng.uniform(4, 16, 14); ph = rng.uniform(0, 6.28, 14); nf = len(ts) - 1; last_th = thick
    for i, t in enumerate(ts[1:]):
        force = None; g = gust * float(np.clip((nf * .80 - i) / (nf * .25), 0, 1))
        if g > 0: force = np.concatenate([g * .6 * np.sin(X @ K.T + om * i / 60 + ph) @ D_, np.ones((n, 1))], 1)                                                 # turbulent air, dies down before the end
        if t != last: M = poses(t); B1 = col.at(M); P1 = lbs(rest, W, M)
        else: B1, P1 = B0, P0
        th = np.minimum(thick + col.stand_off(X), np.maximum(thick, last_th + .002)) if col.off is not None else thick; last_th = th
        npairs = max(npairs, nv.cloth_run(col.bvh, B0, B1, X, Vel, w, C, L, cs, cc, sub, dt, bend=bend_, damp=damp + (8.0 if i > len(ts) - 10 else 0), thick=th, friction=friction, recol=max(5, sub // 3),
                     pin0=P0, pin1=P1, pinw=pw, selfr=selfr, X0=rest, gravity=gravity, force=force))
        B0, P0, last = B1, P1, t
    if log:
        pr = np.zeros(8); nv.LIB.get_prof(nv._d(pr)); print('   contact %.1f s, self %.1f, constraints %.1f, collide %.1f' % tuple(pr[:4]))
        ne = len(E); d = np.linalg.norm(X[C[:, 0]] - X[C[:, 1]], axis=1) / L; e = cs == cs.min()
        print(f'  {log}: {n} verts, h {h * 1000:.1f} mm, {len(ts) - 1} frames × {sub}, {tc:.1f} + {time.time() - t0 - tc:.1f} s, self pairs {npairs}, strain {(d[e] - 1).mean() * 100:.1f} % (95 %: {np.percentile(d[e] - 1, 95) * 100:.1f} %)', flush=True)
    return X


# ---- whole garments ----------------------------------------------------------------------------------------------

@dataclass
class Garment:
    """L1 = game mesh, L3 = high-poly in the riding pose the cloth was draped in. pat: smooth pattern positions (graphics are printed on these)."""
    kind: str
    cage: Cage
    V0: np.ndarray
    F0: np.ndarray
    T0: np.ndarray                              # face tags of the cage
    pat: np.ndarray                             # L1 pattern positions
    F1: np.ndarray
    W: np.ndarray                               # L1 skin weights, 4 per vertex
    X3: np.ndarray                              # L3 positions in the riding pose
    F3: np.ndarray
    rest: np.ndarray = None                     # L1 in the rest pose
    N: np.ndarray = None
    P1: np.ndarray = None                       # L1 in the riding pose, with normals
    N1: np.ndarray = None

    def finish(self, sim, smooth_it=6):
        """Rest geometry that the engine's linear blend skinning turns back into the draped shape, with matching normals."""
        n1 = len(self.pat); self.X3 = smooth(self.X3, self.F3, smooth_it, 0.5, -0.52); self.P1 = self.X3[:n1]; self.N1 = vertex_normals(self.P1, self.F1)
        self.rest, B = lbs_inverse(self.P1, self.W, sim); N = np.linalg.solve(B[:, :3, :3], self.N1[..., None])[..., 0]; self.N = N / np.linalg.norm(N, axis=1, keepdims=True); return self

    def edges(self, *chains):
        """L1 edges along chains of cage vertices (lists of L0 vertex ids)."""
        E, _, _ = edges_of(self.F0); lut = {(int(a), int(b)): len(self.V0) + i for i, (a, b) in enumerate(E)}; out = []
        for ch in chains:
            for a, b in zip(ch[:-1], ch[1:]): m = lut[min(a, b), max(a, b)]; out += [(a, m), (m, b)]
        return out


def push_out(col, V, F, gap, M=None, it=4, keep=None):
    """Moves vertices that start inside (or too close to) the body outwards."""
    b = nv.BVH(col.at(M or {b: np.eye(4) for b in BONES}), col.F); V = V.copy()
    for _ in range(it):
        _, _, _, n, sd = b.closest(V, .08); d = np.maximum(gap - sd, 0)
        if keep is not None: d = d * ~keep
        if not (d > 1e-4).any(): break
        d = np.maximum(d, lap_matrix(F, len(V)) @ d); V += n * d[:, None]
    return V


def untangle(X, ref, F, limit=48.0, rounds=6, it=10, keep=None):
    """Smooths places where the cloth is folded much more sharply than in its pattern `ref` (crumpled or caught cloth)."""
    E, FE, _ = edges_of(F); f = np.repeat(np.arange(len(F)), 4); e = FE.ravel(); o = np.argsort(e, kind='stable'); es, fs = e[o], f[o]; first = np.r_[True, es[1:] != es[:-1]]; i = np.nonzero(first)[0]; i = i[np.r_[i[1:], len(es)] - i == 2]; ed, a, b = es[i], fs[i], fs[i + 1]
    def bend(V): n = face_normals(V, F); n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); return np.degrees(np.arccos(np.clip((n[a] * n[b]).sum(1), -1, 1)))
    b0 = bend(ref); A = lap_matrix(F, len(X)); X = X.copy()
    for r in range(rounds):
        w = np.zeros(len(X)); hot = bend(X) - b0 > limit; w[E[ed[hot]].ravel()] = 1
        if keep is not None: w[keep] = 0
        if not w.any(): break
        for _ in range(3): w = np.maximum(w, .8 * (A @ w))
        w = np.clip(w * 1.6, 0, 1)[:, None]
        for _ in range(it): X = X * (1 - w) + (.5 * X + .5 * (A @ X)) * w
    return X


def tuck(under, over, deep=.013):
    """Draws the hidden part of the inner garment in, so that it can never show through the outer one. Works on the draped high-poly."""
    X, F, O = under.X3, under.F3, over.X3; N = vertex_normals(X, F); tree = nv.BVH(O, over.F3); _, tr, _ = tree.rays(X + N * .0005, N, .05); inside = tree.closest(X, .05)[4]; covered = ((tr >= 0) | (inside < .001)).astype(float)
    k = over.cage.k; ring = [k['t', i % NT, 0] for i in range(NT + 1)]; e = over.edges(ring); P1 = O[[a for a, _ in e]]; P1 = np.concatenate([P1 * (1 - t) + np.roll(P1, -1, 0) * t for t in (0, .25, .5, .75)]); d = cKDTree(P1).query(X)[0]
    A = lap_matrix(F, len(X)); s = covered * sstep(.018, .060, d)
    for _ in range(12): s = np.minimum(A @ s, covered + .3 * s)
    under.X3 = X - N * (deep * s)[:, None]; return under


def follow(over: Garment, under: Garment, sk, poses, sim, step=.2, log=True):
    """Skin weights for the part of `over` that lies on `under`: per vertex the mix of its own weights, the pelvis, the lower spine and the
    weights of the garment right below it that keeps the gap between the two closest to the draped one in all `poses`.
    Both must be finished. → over, with new weights and rest shape."""
    H = sk.J['hips'][2]; nb = over.W.shape[1]; n = len(over.pat); z = over.pat[:, 2] - H; arm = over.W[:, [BI[b + s] for b in ('upperArm', 'foreArm') for s in 'RL']].sum(1); sel = np.nonzero((z < WAIST + .05) & (arm < .02))[0]
    A = lap_matrix(over.F1, n); own = np.zeros(n); own[sel] = 1; P1 = over.P1[sel]; one = lambda b: np.eye(nb)[BI[b]][None]
    # weights of the lower garment under every vertex, smoothed so that neighbours never follow different legs
    tr, ba = nv.BVH(under.P1, under.F1).closest(over.P1, .3)[:2]; low = (under.W[nv.tris_of(under.F1)[tr]] * ba[..., None]).sum(1)
    for _ in range(10): low = .4 * low + .6 * (A @ low)
    S = [over.W[sel], np.repeat(one('hips'), len(sel), 0), np.repeat(one('spine1'), len(sel), 0), low[sel]]; m = int(round(1 / step)); K = np.array([(m - a - b - c, a, b, c) for a in range(m + 1) for b in range(int(.6 * m) + 1) for c in range(m + 1) if a + b + c <= m]) / m
    mix = lambda k: sum(np.reshape(q, (-1, 1)) * s for q, s in zip(k, S)); C = [(w, lbs_inverse(P1, w, sim)[0]) for w in (mix(k) for k in K)]; g0 = np.clip(nv.BVH(under.P1, under.F1).closest(P1, .2)[4], .004, .060); cost = np.zeros((len(K), len(sel))); before = []
    for M in poses:
        t = nv.BVH(lbs(under.rest, under.W, M), under.F1)
        for k, (w, r) in enumerate(C):
            sd = t.closest(lbs(r, w, M), .2)[4]; cost[k] += np.minimum((sd - g0) ** 2, .05 ** 2) + 5 * np.maximum(.0025 - sd, 0) ** 2
            if k == 0: before.append(sd)
    full = np.zeros((n, len(K))); full[sel] = cost.T
    for _ in range(5): full = .5 * full + .5 * (A @ full)
    q = np.zeros((n, 4)); q[:, 0] = 1; q[sel] = K[full[sel].argmin(1)]; fade = (1 - sstep(WAIST - .02, WAIST + .05, z)) * own; base = np.eye(4)[0]
    for _ in range(8): q = np.where(own[:, None] > 0, .4 * q + .6 * (A @ q), base)
    q = base + fade[:, None] * (q - base); out = copy.copy(over); out.W = over.W.copy(); out.W[sel] = top4(mix(q[sel].T))
    out.rest, B = lbs_inverse(out.P1, out.W, sim); N = np.linalg.solve(B[:, :3, :3], out.N1[..., None])[..., 0]; out.N = N / np.linalg.norm(N, axis=1, keepdims=True)
    if log:
        after = [nv.BVH(lbs(under.rest, under.W, M), under.F1).closest(lbs(out.rest, out.W, M)[sel], .2)[4] for M in poses]; i = z[sel] < .02; f = lambda L: ' / '.join(f'{x * 1000:.0f}' for x in np.percentile(np.array(L)[:, i], (0, 2, 5, 50, 95, 100))); print(f'  hem gap over {len(poses)} poses, mm (min / 2 % / 5 % / median / 95 % / max): {f(before)}  →  {f(after)};  mean mix own/hips/spine/below {np.round(q[sel][i].mean(0), 2)}', flush=True)
    return out


def simulate(kind, st, body, col, sim, via=None, fabric=None, frames=(60, 26, 0), sub=20, under=None, log=True):
    """Cage → draped garment, simulated on L2 (15 000 points) and, if frames[2] > 0, refined on L3. under: a garment worn below; where the two overlap they share their skin weights, so that neither pushes through the other in any pose.
    via: a more extreme pose on the way; the creases it makes partly stay in the cloth."""
    sk = body.sk; J = sk.J; H = J['hips'][2]; top = kind == 'top'; c = top_cage(body, st) if top else bottom_cage(body, st); V0, F0, T0 = c.arrays(); part = np.array([i.get('part', '') for i in c.info]); n = len(V0)
    pin = np.zeros(n); axis = np.zeros((n, 3)); axis[:] = (0, 0, 1); slack = np.ones(n); girth = np.ones(n); arm = {s: np.zeros(n) for s in 'RL'}; thick = np.full(n, .0035); coll = np.zeros(n); stiff = np.ones(n); row = np.array([i.get('row', 9) for i in c.info])
    def spare(side, m, sl, gi, at, share):
        """Slack and girth of a sleeve or leg, with the given share of the extra cloth along the limb."""
        q = np.interp([c.limb[side][i][0] for i in np.nonzero(m)[0]], at, share); slack[m] = 1 + (sl - 1) * q; girth[m] = 1 + (gi - 1) * q
    if top:
        nl = c.k['nl']; slack[:] = 1 + (st.slack[0] - 1) * (1 - sstep(.30, .42, V0[:, 2] - H)); girth[:] = 1 + (st.girth[0] - 1) * (1 - .6 * sstep(.36, .46, V0[:, 2] - H)); girth[(part == 'lip') | ((part == 'torso') & (row <= 1))] = st.hem_girth
        for s in 'RL':
            m = part == 'sleeve' + s; arm[s][m] = 1; arm[s][c.k['hole' + s]] = 1
            for q in range(14):
                lip, end = c.k['al', s, q], c.k['a', s, q, nl]; arm[s][lip] = 1
                if st.sleeve_end > 1.5: pin[lip] = 1; pin[end] = .8
            du, df = unit(J['foreArm' + s] - J['upperArm' + s]), unit(J['hand' + s] - J['foreArm' + s]); low = ((V0 - J['foreArm' + s]) @ unit(du + df)) > 0; axis[m] = np.where(low[m][:, None], df, du); spare(s, m, st.slack[1], st.girth[1], (0, .5, 1.0, 1.35, st.sleeve_end), (.75, .85, 1, .85, .15))
        pin[part == 'collar'] = 1; coll[part == 'collar'] = 1; stiff[(part == 'lip') | ((part == 'torso') & (row == 0))] = st.hem_stiff; stiff[(part == 'torso') & (row == 1)] = 1 + (st.hem_stiff - 1) * .12
        for i in c.ring: pin[i if isinstance(i, int) else c.k[i]] = .5; coll[c.k[i]] = .8
        tz = (part == 'torso') | (part == 'lip'); thick = np.where(tz, np.interp(V0[:, 2] - H, [.08, .16], [.0060, .0040]), thick)
    else:
        nl = c.k['nl']
        for i in range(NT): pin[c.k['pl', i]] = 1; pin[c.k['p', i, 0]] = 1; pin[c.k['p', i, 1]] = .3
        for s in 'RL':
            m = part == 'leg' + s
            if st.cuff_r:
                for q in range(18): pin[c.k['ll', s, q]] = 1; pin[c.k['l', s, q, nl]] = 1
            dt, ds = unit(J['shin' + s] - J['thigh' + s]), unit(J['foot' + s] - J['shin' + s]); low = ((V0 - J['shin' + s]) @ unit(dt + ds)) > 0; axis[m] = np.where(low[m][:, None], ds, dt); spare(s, m, st.slack, st.girth, (0, .8, 1.1, 1.5, st.leg_end), (.9, 1, 1, .8, .25))
            kn = np.exp(-(np.linalg.norm(V0 - J['shin' + s] - (.05, 0, 0), axis=1) / .10) ** 2); slack += np.where(m, .05 * kn * (V0[:, 0] > J['shin' + s][0]), 0)                       # pre-shaped knees
        seat = np.clip((-V0[:, 0] - .01) / .05, 0, 1) * np.exp(-((V0[:, 2] - H + .055) / .085) ** 2); slack += .09 * seat * (part != 'lip')                                             # stretch panel over the seat
    attrs = [arm['R'], arm['L'], pin, axis, slack, thick, coll, girth, stiff]; V, F = V0, F0; L = []
    for _ in range(3): V, F, _, _, attrs = subdivide(V, F, attrs=attrs); L.append((V, F, attrs))
    def weights(V, F, A):
        W = smooth_weights(body_weights(sk, V, arm_mask={'R': A[0], 'L': A[1]}), F, 6)
        for a, b in (('hand', 'foreArm'), ('foot', 'shin')):                                 # cuffs stay on the limb; hands and feet move freely in them
            for s in 'RL': W[:, BI[b + s]] += W[:, BI[a + s]]; W[:, BI[a + s]] = 0
        if top and under is not None:
            uV, uF, uW = under.pat, under.F1, under.W; tr, ba, _, _, _ = nv.BVH(uV, uF).closest(V, .3); T = nv.tris_of(uF); U = (uW[T[tr]] * ba[..., None]).sum(1); f = (1 - sstep(H + WAIST - .045, H + WAIST + .035, V[:, 2])) * (1 - np.maximum(A[0], A[1])); W = W * (1 - f[:, None]) + U * f[:, None]; W = smooth_weights(W, F, 3)
        if top: k = A[6][:, None]; C = np.zeros_like(W); C[:, BI['chest']] = .86; C[:, BI['neck']] = .14; W = W * (1 - k) + C * k
        return W
    path = (lambda t: blend_pose(sk, None, sim, t)) if via is None else (lambda t: blend_pose(sk, None, via, t / .62) if t < .62 else blend_pose(sk, via, sim, (t - .62) / .38))
    (V1, F1, A1), (V2, F2, A2), (V3, F3, A3) = L; W1, W2, W3 = (weights(*l) for l in L)
    if under is not None: under = copy.copy(under).finish(sim); col = col.wearing(under.rest, under.F1)
    kw = dict(fabric=fabric or Fabric(bend=st.bend), sub=sub, friction=.15 if top else .3); R2 = push_out(col, V2, F2, A2[5] + .002, keep=A2[2] > .2); R3 = push_out(col, V3, F3, A3[5] + .002, keep=A3[2] > .2)
    X2 = drape(col, R2, F2, W2, A2[2], path, motion=frames[0], settle=frames[1], axis=A2[3], slack=A2[4], girth=A2[7], stiff=A2[8], selfr=.007, thick=A2[5], gust=st.gust, log=kind + ' L2' if log else '', **kw)
    if not frames[2]: X3 = refine(X2, F2, 1)[0]
    else: X3 = drape(col, R3, F3, W3, A3[2], path, settle=frames[2], axis=A3[3], slack=A3[4], girth=A3[7], stiff=A3[8], selfr=.0042, thick=A3[5], start=refine(X2, F2, 1)[0], log=kind + ' L3' if log else '', **kw)
    if under is not None:                                                                 # lie on the real garment below
        q = nv.BVH(under.X3, under.F3); A = lap_matrix(F3, len(X3)); body_ = np.maximum(A3[0], A3[1]) < .5
        for _ in range(4):
            _, _, _, nr, sd = q.closest(X3, .03); d = np.where(body_ & (V3[:, 2] < H + WAIST + .02), np.clip(.0042 - sd, 0, .02), 0.0); d = np.maximum(d, A @ d); X3 = X3 + nr * d[:, None]
        f = V3[:, 0] / np.maximum(np.hypot(V3[:, 0], V3[:, 1]), .02); lim = np.interp(f, (-.6, .1, .6, 1), (st.hug, st.hug * 1.8, .030, .045)); low = body_ * (1 - sstep(H + WAIST - .06, H + WAIST + .06, V3[:, 2]))           # the hem lies on the seat, so that it does not stick out when the hips open
        for _ in range(3):
            _, _, _, nr, sd = q.closest(X3, .12); d = np.maximum(sd - lim, 0) * .85 * low
            for _ in range(8): d = .5 * d + .5 * (A @ d)
            X3 = X3 - nr * d[:, None]
    X3 = untangle(X3, V3, F3, keep=A3[2] > .5)
    return Garment(kind, c, V0, F0, T0, V1, F1, top4(W1), X3, F3)
