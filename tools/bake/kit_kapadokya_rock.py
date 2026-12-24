"""The soft rock of Cappadocia: tuff in thin beds of cream, rose and ochre, rilled by rain, with a grey crust, and the dark basalt that lies on top.
Materials: tuff(), basalt(), soil(). Shapes: Skin (rock surface over a field of rays, with carved fronts and real openings), Cone, Face, hat().

A carved front (Panel) is an upright plane cut into the rock. Inside `with panel.at(b):` x runs along the plane, y into the rock, z up, so everything of
kit_mardin_parts (windows, doors, balconies …) that is made for a wall at y = 0 fits; the openings go into panel.holes."""
import math
from contextlib import contextmanager
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
from scipy.spatial import Delaunay
from surf import C, Mat, mix, sc
from noise import cells, fbm, rand, step
from kit_kapadokya_less import fewer, weld
from kit_uludag_rocks import chunk, rockform
from shape import B, arch_pts

TAU = 2 * math.pi
HUES = ('#e9dcc6', '#efe6d6', '#e2d3bb', '#ddc9ad',   '#dfbfa8', '#d9ab92', '#e4cab5', '#d3a187',   '#e6d2ae', '#d9b98a', '#e2c9a2', '#cfa878',   '#c98a70', '#c08d58', '#f4ecde', '#b9a794')
#        cream, white ash, sand, warm sand            pale rose, rose, flesh, dusty rose             straw, ochre, light ochre, dark ochre         thin lines: red, rust, chalk, grey
ZONES = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11))


# ---------------------------------------------------------------------------------------------------- beds
class Beds:
    """The layers of the rock: the same ones for shape and colour. Zones of a few metres have one hue; thin beds in them differ a little, a few thin lines much. Hard ones stand out and are paler."""
    def __init__(s, seed=5, z0=-6.0, z1=60.0, mean=.42, order=(1, 0, 2, 0, 1, 0, 2, 1, 0, 0, 2)):
        r = np.random.default_rng(seed); z = z0; Z, H, K, T = [], [], [], []; last = -1; zone = 0; end = z0 + 3.4
        while z < z1:
            if z > end: zone += 1; end = z + float(r.uniform(1.5, 3.9))
            g = ZONES[order[zone % len(order)]]; line = last < 12 and r.random() < .15; t = float(r.uniform(.05, .13)) if line else float(np.clip(r.lognormal(math.log(mean), .70), .09, 1.8)); k = int(r.choice((12, 13, 14, 15), p=(.30, .25, .30, .15))) if line else int(r.choice([q for q in g if q != last])); Z.append(z); H.append(float(r.random() ** (.7 if line else 1.6))); K.append(k); T.append(float(r.uniform(.92, 1.07))); last = k; z += t
        s.z = np.array(Z); s.hard = np.array(H); s.hue = np.array(K); s.tone = np.array(T); s.col = np.array([C(h) for h in HUES], np.float32)

    def at(s, z): return np.clip(np.searchsorted(s.z, z) - 1, 0, len(s.z) - 1)

    def ledge(s, z, soft=.10):
        """How far each height stands out (0..1): square bands with worn edges."""
        z = np.asarray(z, float); i = s.at(z); nx = np.append(s.z[1:], s.z[-1] + 1); lo, hi = z - s.z[i], nx[i] - z; k = np.clip(np.minimum(lo, hi) / soft, 0, 1); k = k * k * (3 - 2 * k); a = np.where(lo < hi, s.hard[np.maximum(i - 1, 0)], s.hard[np.minimum(i + 1, len(s.z) - 1)]); return s.hard[i] * (.5 + .5 * k) + a * (.5 - .5 * k)

    def color(s, z, soft=.030):
        i = s.at(z); nx = np.append(s.z[1:], s.z[-1] + 1); lo, hi = z - s.z[i], nx[i] - z; k = (.5 + .5 * np.clip(np.minimum(lo, hi) / soft, 0, 1))[:, None]; j = np.where(lo < hi, np.maximum(i - 1, 0), np.minimum(i + 1, len(s.z) - 1)); a = s.col[s.hue[i]] * s.tone[i][:, None]; b = s.col[s.hue[j]] * s.tone[j][:, None]; return (a * k + b * (1 - k)).astype(np.float32)


BEDS = Beds()
def bent(P, amp=.34, seed=3):
    """The beds are never quite level: height of a point within the undisturbed layers."""
    return P[:, 2] + (fbm(P * (1, 1, .3), .16, 3, .5, seed) - .5) * 2.4 * amp + (fbm(P, .9, 3, .55, seed + 1) - .5) * .30 * amp + P[:, 0] * .012


# ---------------------------------------------------------------------------------------------------- materials
def _beds(zz, t, seed):
    """Thin beds of about t metres with sharp borders → random number of the bed, height within it (metres), its number."""
    k = zz / t + 2.4 * fbm(np.column_stack([zz * .31 / t, np.full(len(zz), seed * .37), np.zeros(len(zz))]).astype(np.float32), 1, 2, .5, seed); i = np.floor(k); return rand(i, seed=seed), (k - i) * t, i


def tuff(name='tuff', seed=0, beds=None, crust=.5, cut=0.0, rills=1.0, lichen=.4, tint=1.0, dust=.8, soot=(), drip=(), warm=0.0, worn=None, pitch=.040, fine=1.0, contrast=1.0, avg=None, land=None):
    """Ash in thin sharp beds, full of small stones, with holes the weather has eaten out, cracks along the joints and shadows under every bed that stands out.
    crust: share of the grey-brown weathered skin; cut: 1 = fresh face with the strokes of the pick, 0 = weathered; rills: channels of the rain;
    soot: (x, y, z, radius) smoke above openings and chimneys; drip: (x, y, z, width) shadow and dark run-off below a hat; worn: f(q) → 0..1 polished by tyres."""
    beds = beds or BEDS; s = seed * 19 + 11

    def f(q):
        P = q.P; mid = q.fbm(2.1, 5, .60, s + 1); fn = q.fbm(13, 4, .62, s + 2); gr = q.fbm(60, 2, .6, s + 3); big = q.fbm(.42, 4, .58, s); zz = bent(P) + (mid - .5) * .07 + (fn - .5) * .022; up = np.clip(q.N[:, 2], -1, 1); side = np.clip(1 - np.abs(up) * 1.25, 0, 1); wall_ = step(np.abs(up), .97, .80); raw = 1 - cut; flat_ = 1 - .85 * cut * step(np.abs(q.NG[:, 2]), .50, .80)
        # beds: the great ones, plates of a hand or two, leaves of a few fingers; every one with its own tone and a sharp border
        i = beds.at(zz); nx = np.append(beds.z[1:], beds.z[-1] + 1); lo, hi = zz - beds.z[i], nx[i] - zz; own = beds.hard[i]; over = beds.hard[np.minimum(i + 1, len(nx) - 1)]; split = step(rand(i, seed=s + 30), .22, .42) * wall_; r1, a1, _ = _beds(zz, .21, s + 31); r2, a2, n2 = _beds(zz, .062, s + 32)
        c = beds.color(zz, .010); c = sc(c, 1 + contrast * ((r1 - .5) * .17 + (r2 - .5) * (.12 + .20 * split))); c = mix(c, c * C('#e8b490') * 1.10, contrast * step(r2, .90, .92) * split * .60); c = mix(c, C('#f6efe2'), contrast * step(r2, .13, .11) * split * .40); c = sc(c, (.90 + .20 * big) * (.90 + .20 * mid))
        # stones in the ash: pale pumice, dark splinters, pepper of a few millimetres
        X = P + (fn[:, None] - .5) * .045; f1, _, q1, _ = cells(X, .16, .95, s + 6); rich = step(rand(i, seed=s + 33), .45, .62); z1 = .016 + .040 * np.abs(q1 * 7.3 % 1) ** 2.2; cl = step(f1, z1 + .004, z1 - .004) * (q1 > .96 - .34 * rich); f2, _, q2, _ = cells(X + 7, .062, .95, s + 7); cl2 = step(f2, .017, .011) * (q2 > .86 - .30 * rich); f3, _, q3, _ = cells(P + 3, .027, .95, s + 8); pep = step(f3, .0105, .0055)
        c = mix(c, mix(C('#f7f0e4'), C('#7d665a'), ((q1 * 13.7 % 1) > .55) * 1.), cl * .66 * flat_); c = mix(c, mix(C('#efe3d0'), C('#75604f'), ((q2 * 17.3 % 1) > .50) * 1.), cl2 * .58 * flat_); c = mix(c, c * .58, pep * (q3 > .76) * .85); c = mix(c, c * 1.16 + .03, pep * (q3 < .22) * .85); c = sc(c, (.83 + .34 * fn) * (.86 + .28 * gr)); h = .010 * fn + .003 * gr + .009 * cl * flat_ + .004 * cl2 * flat_ + raw * wall_ * (.022 * (r1 - .5) + .014 * split * (r2 - .5)) - .002 * pep * (q3 > .76)
        # beds that stand out: a shadow under each, a bright worn edge on top; here and there broken away
        part = step(q.fbm(1.25, 4, .6, s + 34), .36, .50); jump = np.clip((over - own) * 2.0, -1, 1) * raw * wall_ * part; sh = np.clip(jump, 0, 1) * step(hi, .15, .0) ** 1.3; lip = np.clip(-jump, 0, 1) * step(hi, .040, .012); c = sc(c, 1 - .56 * sh); c = mix(c, c * 1.22 + .035, lip * .85); h = h - .030 * sh + .008 * lip
        nk = step(a2, .010, .003) * step(rand(n2, seed=s + 35), .74, .78) * step(q.fbm(1.7, 3, .6, s + 36), .50, .56) * wall_ * raw; c = sc(c, 1 - .60 * nk); h = h - .010 * nk
        # holes: wider than high, dark under their upper edge, a pale lip below
        W = (P + (fn[:, None] - .5) * .07) * (1, 1, 1.45); where = step(q.fbm(.80, 3, .6, s + 37) + .10 * (.5 - own), .50, .60) * flat_ * wall_ * (1 - .8 * cut); pit = np.zeros(q.n, np.float32); edge_ = pit.copy()
        for size, r0, r_, share, sd in ((.42, .050, .085, .50, 40), (.19, .026, .034, .50, 41), (.085, .012, .012, .42, 42)):
            d, _, a, ctr = cells(W, size, .8, s + sd); rr = r0 + r_ * (a * 9.7 % 1) ** 2; on = (a < share) * where; low_ = np.clip((ctr[:, 2] - W[:, 2]) / rr, -1, 1); k = step(d, rr * 1.03, rr * .80) * on; pit = np.maximum(pit, k * (.80 - .34 * step(low_, .0, .9))); edge_ = np.maximum(edge_, on * step(np.abs(d / rr - 1.14), .17, .05) * step(low_, .35, .75))
        c = sc(c, 1 - .92 * pit); c = mix(c, c * 1.20 + .04, edge_ * .8); h = h - .050 * pit + .006 * edge_
        # cracks along the joints, a finger wide
        J = P + np.column_stack([(mid - .5) * .34 + (fn - .5) * .05, (big - .5) * .5 + (fn - .5) * .05, (mid - .5) * .2]).astype(np.float32); _, e1, _, _ = cells(J * (1, 1, .30), 1.15, .95, s + 43); _, e2, _, _ = cells(J * (1, 1, .62) + 9, .46, .95, s + 44); on1, on2 = step(q.fbm(.75, 3, .6, s + 45), .43, .49), step(q.fbm(1.3, 3, .6, s + 46), .56, .61); cr = np.maximum(step(e1, .0125, .0045) * on1, .7 * step(e2, .008, .003) * on2) * (1 - .7 * cut) * wall_; c = sc(c, 1 - .68 * cr); lit = np.maximum(step(np.abs(e1 - .028), .012, .004) * on1, 0) * raw * wall_; c = mix(c, c * 1.12 + .015, lit * .7); h = h - .030 * cr
        # rain: only the channels that are really there, and thin runs below edges
        wet = side * raw * rills
        if land is None: ri = q.fbm((3.1, 3.1, .22), 3, .55, s + 8, ridged=True); ch = step(ri, .62, .84); h = h - wet * .060 * ch; c = sc(c, 1 - wet * .26 * ch)
        else:
            x, y, _, _ = land.pull(P); fl, dn, hl, op = (land.at(n, x, y) for n in ('flow', 'dent', 'hollow', 'sky')); ch = step(fl + (fn - .5) * .10, .36, .62) * step(up, .80, .55); rib = step(-dn / land.d, .10, .75); low_ = step(dn / land.d, .10, .80)
            c = sc(c, 1 - rills * .20 * ch); c = mix(c, c * C('#f0dccc') * .96, ch * .4); c = mix(c, c * 1.17 + .018, rib * .50 * (1 - .5 * step(up, .75, .95))); c = sc(c, .36 + .64 * op)
        st = step(q.fbm((4.6, 4.6, .42), 3, .6, s + 10), .62, .70) * step(q.fbm(.9, 3, .6, s + 47), .52, .62) * side * raw; c = mix(c, c * C('#b7a090'), st * .34)
        # crust: grey-brown skin where the weather has worked longest, with a broken edge along beds and cracks
        v = q.fbm(.85, 6, .64, s + 11) + .085 * (r1 - .5) + .10 * np.clip(up, 0, 1); t = .60 - .16 * crust; sk = step(v, t - .010, t + .010) * raw * (crust > 0); cc = sc(mix(C('#ab927d'), C('#86725f'), step(mid, .35, .7)), .74 + .50 * fn); c = mix(c, mix(c * .86, cc, .42), sk * (.40 + .50 * crust)); ed = step(np.abs(v - t + .012), .012, .003) * raw * (crust > 0); c = sc(c, 1 - .26 * ed); h = h + .014 * sk
        if lichen > 0:
            g = step(q.fbm(6.5, 6, .68, s + 12) + .07 * big + .05 * up, .69, .73) * (1 - .8 * cut); c = mix(c, C('#8d8a70'), g * lichen * .75); o = step(q.fbm(8.5, 6, .66, s + 13), .73, .77) * raw; c = mix(c, C('#c08a3e'), o * lichen * .7); g2 = step(q.fbm(11, 5, .66, s + 14), .70, .75) * raw; c = mix(c, C('#5f564c'), g2 * lichen * .6)
        if cut > 0:
            _, e, ci, _ = cells(np.column_stack([q.u, q.v, np.zeros(q.n)]).astype(np.float32) + (mid[:, None] - .5) * .5, .85, .9, s + 15); a = np.radians(np.array([62., 48., 118., 70., 132., 55.])[np.clip(ci * 6, 0, 5).astype(int)]); w = (q.u * np.cos(a) + q.v * np.sin(a)) + (mid - .5) * .10 + (fn - .5) * .010; k = w / pitch; fr = k - np.floor(k); line = np.floor(k).astype(np.int64); rr = (np.sin(line * 12.9898 + ci * 311.1) * 43758.5453) % 1; stroke = np.where(fr < .72, fr / .72, (1 - fr) / .28); gap = step(q.fbm((8, 8, 8), 3, .6, s + 16), .30, .42)
            c = mix(c, c * 1.10 + .02, cut * .7); c = sc(c, 1 + cut * gap * ((stroke - .55) * .20 + (rr - .5) * .10)); h = h + cut * gap * (.0085 * stroke + .004 * rr) + cut * .006 * step(e, 0, .06)
        # dirt: earth near the ground, smoke, the shadow of the hat
        lo_ = step(q.z + (mid - .5) * .9, .80, -.05) * dust * (.35 + .65 * side); c = mix(c, sc(np.broadcast_to(C('#c2a182'), (q.n, 3)), .72 + .5 * fn), lo_ * .48); un = step(q.up, .45, .02) * side; c = sc(c, 1 - .16 * un * mid * 2)
        for x_, y_, z_, r in soot: d = np.sqrt((q.x - x_) ** 2 + (q.y - y_) ** 2 * .5 + np.where(q.z > z_, (q.z - z_) * .45, (q.z - z_) * 1.6) ** 2) / r + (mid - .5) * .7; k_ = step(d, 1.0, .15); c = mix(c, C('#3d342d'), k_ * .72)
        for x_, y_, z_, w in drip: d = np.sqrt((q.x - x_) ** 2 + (q.y - y_) ** 2); k_ = step(z_ - q.z + (q.fbm((6.0, 6.0, .3), 3, .6, s + 17) - .5) * 3.0, w * 1.7, .0) * (q.z < z_ + .3) * (d < w * 3); c = mix(c, c * C('#8d7c70'), k_ * .70); c = sc(c, 1 - .60 * step(z_ - q.z + (fn - .5) * .2, w * 1.05, .10) * (d < w * 3) * (q.z < z_ + .3))
        if land is not None and hasattr(land, 'tal'):                            # what lies at the foot: sand, gravel, broken pieces, each with its own colour
            tal = land.at('tal', x, y); peb = land.pick('peb', x, y); g1, _, k1, _ = cells(X + 5, .075, .95, s + 50); gv = step(g1, .030, .022) * (k1 > .42); sand = sc(mix(C('#c9a985'), C('#ab8a69'), step(mid, .40, .62)), (.66 + .60 * fn) * (.86 + .28 * gr)); sand = mix(sand, sc(mix(C('#ecdcc2'), C('#7a6657'), (k1 * 9.1 % 1)), .80 + .40 * fn), gv * .85); own_ = sc(mix(mix(C('#eadabf'), C('#c79f7d'), step(peb, .30, .36)), C('#7c6a5c'), step(peb, .78, .82)), (.70 + .50 * fn) * (.86 + .28 * gr)); own_ = mix(own_, own_ * 1.18 + .02, step(up, .55, .85)); ston = step(peb, .02, .03)
            c = mix(c, sc(mix(sand, own_, ston), .40 + .60 * op), tal); h = h * (1 - tal) + tal * (.012 * fn + .012 * gv * (1 - ston))
        c = mix(c, c * 1.28 + .016, q.edge * .55); c = sc(c, 1 - .36 * step(q.ao, .12, .95)); pt = np.zeros(q.n, np.float32) if worn is None else np.asarray(worn(q), np.float32); c = mix(c, sc(np.broadcast_to(C('#d9c4a8'), (q.n, 3)), .80 + .30 * fn), pt * .55); h = h * (1 - .7 * pt)
        if warm: c = c * mix(np.ones(3, np.float32), np.array((1.06, .98, .90), np.float32), np.full(q.n, warm, np.float32))
        return dict(c=np.clip(c, 0, .92), h=h * fine, paint=tint, rough=.93)
    m = Mat(name, f, avg=C('#d9c2a6') * .92 if avg is None else avg, rough=.93, spec=.12); m.land = land; return m


def basalt(name='basalt', seed=0, c=('#3d3733', '#514943', '#675f56'), lichen=.6, tint=0.0):
    """Dark ignimbrite and basalt of the hats: cracked slabs with ochre and pale lichen, dust of the pale rock in the joints."""
    A, B2, D = (C(x) for x in c); s = seed * 23 + 5

    def f(q):
        w = np.stack([q.fbm(1.6, 3, .6, s + k) for k in (1, 2, 3)], 1) - .5; X = q.P + w * .35; big = q.fbm(.9, 4, .6, s + 4); mid = q.fbm(4.2, 5, .62, s + 5); fn = q.fbm(20, 4, .62, s + 6); gr = q.fbm(70, 2, .6, s + 7); _, e0, r0, _ = cells(X * (1, 1, 2.2), .62, .95, s + 8); _, e1, r1, _ = cells(X * (1, 1, 1.6) + 5, .20, .95, s + 9); up = np.clip(q.N[:, 2], -.3, 1)
        cr = np.maximum(step(e0, .016, .004) * step(mid, .36, .56), .45 * step(e1, .009, .002) * step(big, .45, .6)); c = mix(mix(A, B2, step(mid * .6 + r0 * .4, .25, .7)), D, step(big + .14 * up, .5, .8) * .75); c = sc(c, (.66 + .52 * mid) * (.78 + .44 * fn) * (.86 + .28 * gr) * (.88 + .24 * r1)); c = mix(c, C('#8a6f58'), step(q.fbm(1.7, 5, .6, s + 10), .56, .76) * .42)
        li = step(q.fbm(5.0, 6, .68, s + 11) + .10 * up, .66, .73) * lichen; c = mix(c, C('#b9b79f'), li * .62); oc = step(q.fbm(6.4, 6, .66, s + 12) + .05 * up, .69, .75) * lichen; c = mix(c, C('#c4862f'), oc * .72); c = mix(c, c * .22, cr); st = step(q.fbm((5, 5, .7), 4, .6, s + 13), .54, .76) * (1 - np.abs(q.NG[:, 2])); c = sc(c, 1 - .30 * st); c = mix(c, c * 1.55 + .012, q.edge * .60); c = sc(c, 1 - .5 * step(q.ao, .1, .9)); h = .040 * mid + .012 * fn + .018 * r1 * step(e1, 0, .05) - .026 * cr + .002 * gr
        return dict(c=c, h=h, paint=tint, rough=.88)
    return Mat(name, f, avg=(A + B2) * .5, rough=.88, spec=.22)


def soil(name='ksoil', seed=0, c='#c3a181', grass=.5, tint=0.0):
    """Pale earth of the foot: dust, small stones, dry grass."""
    A = C(c)

    def f(q):
        s = seed * 13 + 1; n = q.fbm(6, 5, .62, s); big = q.fbm(.9, 4, .6, s + 1); f1, e, r, _ = cells(q.P + (n[:, None] - .5) * .04, .09, .95, s + 2); st = step(f1, .034, .024) * (r > .78); c = sc(np.broadcast_to(A, (q.n, 3)), (.62 + .66 * n) * (.84 + .32 * big)); c = mix(c, sc(mix(C('#8c7b6b'), C('#e0d0b8'), r), .75 + .5 * n), st * .8); g = step(q.fbm(1.9, 5, .64, s + 5) + .10 * np.clip(q.N[:, 2], 0, 1), .56, .70) * grass; c = mix(c, sc(mix(C('#8f8a4e'), C('#c4b06a'), q.fbm(30, 3, .6, s + 6)), .6 + .7 * n), g * .8); return dict(c=sc(c, 1 - .45 * step(q.ao, .1, .9)), h=.022 * n + .018 * st + .012 * g * q.fbm(40, 2, .6, s + 7), paint=tint, rough=.95)
    return Mat(name, f, avg=A * .85, rough=.95, spec=.05)


# ---------------------------------------------------------------------------------------------------- skin of rock with carved fronts
def outline(h, seg=.26):
    """Polygon of an opening (xa, xb, za, zb[, rise[, arch function[, depth]]]), counter-clockwise from the lower left, edges cut into pieces."""
    a, b, c, d = h[:4]; rise = h[4] if len(h) > 4 else 0; fn = (h[5] if len(h) > 5 else None) or arch_pts; n = max(6, 2 * int(round((b - a) / .22))) if rise else 0; top = [(x, z) for x, z in fn(a, b, d - rise, rise, min(n, 12))][::-1] if rise else [(b, d), (a, d)]; P = [(a, c), (b, c)] + top; o = []
    for p, q in zip(P, P[1:] + P[:1]):
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        if L < 1e-6: continue
        m = max(1, int(round(L / seg))); o += [(p[0] + (q[0] - p[0]) * i / m, p[1] + (q[1] - p[1]) * i / m) for i in range(m)]
    return np.array(o)


def grown(P, d):
    """Convex outline moved outwards by d (inwards when negative)."""
    n = len(P); a = P - np.roll(P, 1, 0); b = np.roll(P, -1, 0) - P; na = np.column_stack([a[:, 1], -a[:, 0]]) / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9); nb = np.column_stack([b[:, 1], -b[:, 0]]) / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9); m = na + nb; k = (m * na).sum(1, keepdims=True); return P + m * d / np.maximum(k, .5)


class Panel:
    """Upright plane cut into the rock. o: point of the plane at x = 0, z = 0; t: direction of x; n: outwards."""
    def __init__(s, rock, o, t, n, out, mat, side): s.rock, s.o, s.t, s.n, s.out, s.mat, s.side = rock, o, t, n, out, mat, side; s.holes = []

    @contextmanager
    def at(s, b):
        with b.at(x=s.o[0], y=s.o[1], rot=math.degrees(math.atan2(s.t[1], s.t[0]))): yield b

    def spot(s, a, z, d=0.0):
        """Point of the model for a point of the plane (d: metres in front of it)."""
        return tuple(s.o[:2] + s.t[:2] * a + s.n[:2] * d) + (z,)


class Skin:
    """Rock over a field of rays: ray(u, v) → start and direction, rho(u, v) → length; flat(u, v) → the same points unrolled into a plane (metres)."""
    fine = .56                                                                 # formed with triangles of .56 × step, then thinned out to as many as `step` would give
    def __init__(s, b, mat, seed=0, step_=.34, jit=.17): s.b, s.mat, s.seed, s.size, s.step, s.jit = b, mat, seed, step_, step_ * s.fine, jit; s.panels = []; s.r = np.random.default_rng(seed + 77)
    goal = None                                                                # triangles of the finished skin, if not taken from `step`
    def care(s, P): return np.interp(P[:, 2], (-4, -2, -1, -.3, 4, 12), (.03, .12, .7, 1.3, 1.2, .8))              # more triangles where the riders are, hardly any deep under the ground
    def pos(s, u, v): o, e = s.ray(np.asarray(u, float), np.asarray(v, float)); return o + e * s.rho(np.asarray(u, float), np.asarray(v, float))[:, None]
    def row_of(s, u, z): return z                                              # row v on which the height z lies in the direction u

    def panel(s, u, w, z0, z1, mat, side=None, inset=.10, rise=0.0, fn=None, turn=0.0, plan=None, to=None):
        """Front around the direction u, w metres wide. The plane lies `inset` behind the innermost point of the rock there. turn: degrees away from the
        direction of the rock; to: direction in which the front looks (degrees), e.g. -90 = to the street."""
        o, e = s.ray(np.array([u]), np.array([(z0 + z1) / 2])); a = math.atan2(e[0, 1], e[0, 0]) + math.radians(turn) if to is None else math.radians(to); n = np.array([math.cos(a), math.sin(a), 0]); t = np.array([-n[1], n[0], 0]); out = outline((-w / 2, w / 2, z0, z1, rise, fn), .30); U = np.linspace(u - s.span(w), u + s.span(w), 240)
        A, V = np.meshgrid(U, np.linspace(z0, z1, 12)); A, Z = A.ravel(), V.ravel(); V = s.row_of(A, Z); g = out[out[:, 1] > z1 - rise - 1e-3]; g = g[np.argsort(g[:, 0])]; lid = lambda x: np.interp(x, g[:, 0], g[:, 1]) + (.01 if rise else 9); P = s.pos(A, V); o, e = s.ray(A, V); c = s.pos(np.array([u]), s.row_of(np.array([u]), np.array([(z0 + z1) / 2])))[0]; den = e @ n; d = 0.0
        for _ in range(4):                                                     # only the rays that really go through the front count
            k = ((c + n * d - o) @ n) / np.where(den > .12, den, 9e9); a = (o + e * k[:, None] - c) @ t; m = (den > .12) & (np.abs(a) < w / 2) & (Z < lid(a))
            if not m.any(): print(f'{s.b.name}: no rock for a front of {w} m at z = {z0:.1f}', flush=True); break
            d = float(((P[m] - c) @ n).min()) - inset
        d = d if plan is None else plan; O = c + n * d; O[2] = 0; p = Panel(s, O, t, n, out, mat, side or mat); s.panels.append(p); return p

    def _uv(s, p, A):
        """(u, v) of points (a, z) of the plane of a panel."""
        c = s.seek(p); U = np.linspace(c - s.span(p.out[:, 0].max() * 2 + 1.5), c + s.span(p.out[:, 0].max() * 2 + 1.5), 900); o, e = s.ray(U, np.zeros(900)); den = e @ p.n; ok = den > .12; k = ((p.o - o) @ p.n)[ok] / den[ok]; a = ((o[ok] + e[ok] * k[:, None]) - p.o) @ p.t; i = np.argsort(a); u = np.interp(A[:, 0], a[i], U[ok][i]); return u, s.row_of(u, A[:, 1])

    def rim(s, p, u, v):
        """Edge of the rock around a front: follows the rock, but worked round by hand, without the small teeth of the surface."""
        o, e = s.ray(u, v); r = s.rho(u, v); pl = ((p.o - o) @ p.n) / np.maximum(e @ p.n, .15); d = r - pl; w = np.array([1, 2, 3, 4, 3, 2, 1.]) / 16; m = sum(k * np.roll(d, i - 3) for i, k in enumerate(w)); return o + e * np.maximum(pl + .03, pl + .82 * m + .18 * d)[:, None]

    def grid(s, v0, v1):
        """Jittered rows of points; subclasses give the length of a row."""
        o = []; z = v0; rows = []
        while z < v1 - .4 * s.step: rows.append(z); z += s.step * (.92 if z > -.4 else 2.6)
        rows.append(v1)
        for j, z in enumerate(rows):
            u0, u1, L = s.row(z); n = max(4, int(round(L / s.step / (1 if z > -.4 else .5)))); t = (np.arange(n + 1) if j in (0, len(rows) - 1) or j % 2 == 0 else np.concatenate([[0], np.arange(n) + .5, [n]])) / n; u = u0 + (u1 - u0) * t; v = np.full(len(u), z); m = np.zeros(len(u), bool); m[1:-1] = j not in (0, len(rows) - 1); u = u + m * s.r.uniform(-s.jit, s.jit, len(u)) * (u1 - u0) / n; v = v + m * s.r.uniform(-s.jit, s.jit, len(u)) * s.step; o.append(np.column_stack([u, v, np.full(len(u), j in (0, len(rows) - 1)) * (1 + (j > 0))]))
        return np.concatenate(o)

    def build(s, v0, v1, thick=.30):
        """Rock around the fronts, slanted edges from the rock to the fronts, the fronts with their openings, the reveals of the openings."""
        G = s.grid(v0, v1); U, V, tag = G[:, 0], G[:, 1], G[:, 2].astype(int); P = s.pos(U, V); F = s.flat(U, V); L = [(p, np.array(p.out, float), [outline(h) for h in p.holes]) for p in s.panels]
        for turn in range(7):                                                  # until every edge of the fronts and openings is an edge of the triangles
            uv = [s._uv(p, A) for p, A, _ in L]; Q = [s.flat(*q) for q in uv]; keep = np.ones(len(U), bool)
            for q in Q: d, ins = near(F, q); keep &= ~ins & ((d > .42 * s.step) | (tag > 0))
            X = np.concatenate([F[keep], *Q]); T = Delaunay(X).simplices; at = int(keep.sum()); bad = 0
            N = []
            for i, (p, A, H) in enumerate(L):
                m = missing(T, at, len(A), len(X)); at += len(A); f = fill(A, H); bad += len(m) + sum(len(q) for q in f[1]); N.append((p, halve(A, sorted(set(m) | set(f[1][0]))), [halve(h, q) for h, q in zip(H, f[1][1:])]) if m or any(f[1]) else L[i])
            if not bad or turn == 6: break
            L = N
        if bad:
            cross = [(i, j) for i in range(len(Q)) for j in range(len(Q)) if i != j and near(Q[i], Q[j])[1].any()]; print(f'{s.b.name}: {bad} edges of fronts are missing' + (f'; fronts that overlap: {[(round(float(s.panels[i].o[0]), 1), round(float(s.panels[i].out[:, 1].min()), 1), round(float(s.panels[j].o[0]), 1), round(float(s.panels[j].out[:, 1].min()), 1)) for i, j in cross]}' if cross else ''), flush=True)
        K = tag[keep]; n = len(K); Y = np.concatenate([P[keep], *[s.rim(p, *q) for (p, _, _), q in zip(L, uv)]]) if L else P[keep]; K = np.concatenate([K, np.zeros(len(X) - n, int)]); T = T[~((K[T] == 1).all(1) | (K[T] == 2).all(1))]; c = X[T].mean(1)
        for q in Q: T, c = (lambda g: (T[g], c[g]))(~near(c, q)[1])
        a, c, e = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]; ar = (c[:, 0] - a[:, 0]) * (e[:, 1] - a[:, 1]) - (c[:, 1] - a[:, 1]) * (e[:, 0] - a[:, 0]); T = T[np.abs(ar) > 1e-6]; ar = ar[np.abs(ar) > 1e-6]; T[ar * s.hand < 0] = T[ar * s.hand < 0][:, ::-1]
        V_, G, first = weld(Y, T); V_, G = fewer(V_, G, s.goal or max(60, int(len(G) * s.fine ** 2 * .74)), first >= n, s.care(V_)); sid = s.b._sid(); [s.b.face(tuple(map(tuple, V_[t])), s.mat, None, .5, False, sid) for t in G]; at = n
        for p, A, H in L:
            q = Y[at: at + len(A)]; at += len(A); g = np.array([p.spot(x, z) for x, z in A]); m = len(A); sid = s.b._sid(); d = np.roll(A, -1, 0) - A; d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            for i in range(m):                                                  # slanted edge
                j = (i + 1) % m; sid = s.b._sid() if i and d[i] @ d[i - 1] < .8 else sid
                for t in ((q[i], q[j], g[j]), (q[i], g[j], g[i])):
                    if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-5: s.b.face(tuple(map(tuple, t)), p.side, None, .5, False, sid)
            I = np.concatenate([A, *H]); I = np.array([p.spot(x, z) for x, z in I]); [s.b.face(tuple(map(tuple, I[t])), p.mat, None, .5) for t in fill(A, H)[0]]
            for h, B_ in zip(p.holes, H):                                        # reveals of the openings
                dp = h[6] if len(h) > 6 and h[6] else thick; m = len(B_); sm = s.b._sid(); top = h[3] - (h[4] if len(h) > 4 else 0) - 1e-6
                for i in range(m): (a, z), (c, w) = B_[i], B_[(i + 1) % m]; arc = z >= top and w >= top and len(h) > 4 and h[4]; s.b.face((p.spot(a, z), p.spot(c, w), p.spot(c, w, -dp), p.spot(a, z, -dp)), p.side, None, .5, False, sm if arc else 0)


def near(P, L):
    """Distance of points to a closed line and whether they lie inside it."""
    d = np.full(len(P), 1e9); ins = np.zeros(len(P), bool)
    for a, c in zip(L, np.roll(L, -1, 0)): e = c - a; t = np.clip(((P - a) @ e) / max(e @ e, 1e-12), 0, 1); d = np.minimum(d, np.linalg.norm(P - a - t[:, None] * e, axis=1)); ins ^= ((a[1] > P[:, 1]) != (c[1] > P[:, 1])) & (P[:, 0] < e[0] * (P[:, 1] - a[1]) / (e[1] if abs(e[1]) > 1e-12 else 1e-12) + a[0])
    return d, ins


def missing(T, at, m, N):
    """Which edges i → i + 1 of a closed line (points at … at + m) are no edge of a triangle."""
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); E = E[:, 0].astype(np.int64) * N + E[:, 1]; i = at + np.arange(m); j = at + (np.arange(m) + 1) % m; return list(np.nonzero(~np.isin(np.minimum(i, j).astype(np.int64) * N + np.maximum(i, j), E))[0])


def halve(A, idx):
    """Closed line with extra points in the middle of the given edges."""
    o = []
    for i, p in enumerate(A): o.append(p); o += [(p + A[(i + 1) % len(A)]) / 2] if i in idx else []
    return np.array(o)


def fill(A, H):
    """Triangles of a polygon with openings (visible from the front) and, per line, the edges that are still missing."""
    X = np.concatenate([A, *H]); T = Delaunay(X).simplices; at = 0; bad = []
    for L in (A, *H): bad.append(missing(T, at, len(L), len(X))); at += len(L)
    c = X[T].mean(1); on = near(c, A)[1]
    for h in H: on &= ~near(c, h)[1]
    T = T[on]; a, c, e = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]; ar = (c[:, 0] - a[:, 0]) * (e[:, 1] - a[:, 1]) - (c[:, 1] - a[:, 1]) * (e[:, 0] - a[:, 0]); T = T[np.abs(ar) > 1e-7]; ar = ar[np.abs(ar) > 1e-7]; T[ar < 0] = T[ar < 0][:, ::-1]; return T, bad


class Cone(Skin):
    """Wide cone: radius R at the ground, `neck` at the height H, hollow flank (curve > 1), buttresses and channels of the rain.
    With a land (kit_kapadokya_rain) it is what the rain has left around the axis x, y; others: axes of its neighbours (x, y[, share of the way]), it ends
    between them; n: triangles."""
    hand = -1; flare = .6                                                      # how much wider it gets per metre below its land
    def __init__(s, b, mat, x, y, H, R=3.5, neck=.5, seed=0, curve=1.06, squash=(1, 1), lean=(0, 0), ribs=1.0, foot=.55, step_=.34, arc=(-205., 25.), z0=-4.0, beds=.10, land=None, others=(), n=None):
        super().__init__(b, mat, seed, step_); s.x, s.y, s.H, s.R, s.neck, s.curve, s.sq, s.lean, s.ribs, s.foot, s.arc, s.beds, s.land, s.goal = x, y, H, R, neck, curve, squash, lean, ribs, foot, (math.radians(arc[0]), math.radians(arc[1])), beds, land, n
        if land is not None: s._table(others)
        z = np.linspace(z0, H, 400); r = s.mean(z); L = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))]); s.kk = (r[0] - r[-1]) / L[-1]; s._z, s._s = z, r[-1] / s.kk + L[-1] - L

    def _table(s, others):
        """How far the rock reaches in every direction at every height."""
        g = s.land; s.tv = np.arange(g.floor + .15, s.H + .05, .05); U, V = np.meshgrid(np.linspace(-math.pi, math.pi, 721), s.tv); u = U.ravel(); e = np.column_stack([np.cos(u), np.sin(u)]); far = np.full(len(u), 40.0)
        for q in others: d = np.array([q[0] - s.x, q[1] - s.y]); l = float(np.hypot(*d)); c = e @ d / l; far = np.where((c > .02) & (V.ravel() > (q[3] if len(q) > 3 else -99)), np.minimum(far, (l * (q[2] if len(q) > 2 else .5) + .35) / np.maximum(c, .02)), far)
        T = g.first(np.tile([s.x, s.y], (len(u), 1)), e, V.ravel(), far).reshape(U.shape); s.T = np.maximum(gaussian_filter(median_filter(np.pad(T, ((0, 0), (4, 4)), 'wrap'), (5, 7), mode='nearest')[:, 4:-4], (.8, 1.0), mode=('nearest', 'wrap')), .10); s.tm = np.maximum.accumulate(s.T.mean(1)[::-1])[::-1] + np.linspace(1e-3, 0, len(s.tv)); s.R = float(np.interp(0.0 if s.tv[0] < 0 else s.tv[0] + .5, s.tv, s.tm))

    def mean(s, z):
        z = np.asarray(z, float)
        if s.land is not None: return np.interp(z, s.tv, s.tm) + np.clip(s.tv[0] - z, 0, 99) * s.flare
        t = np.clip(z / s.H, -.6, 1); return s.neck + (s.R - s.neck) * np.where(t >= 0, (1 - np.clip(t, 0, 1)) ** s.curve, 1 - t * .9) + s.foot * np.exp(-np.clip(z, -.25, 99) / .55) * .8

    def ray(s, u, v): t = np.clip(v / s.H, 0, 1.2); return np.column_stack([s.x + s.lean[0] * t, s.y + s.lean[1] * t, v]), np.column_stack([np.cos(u) * s.sq[0], np.sin(u) * s.sq[1], np.zeros(len(u))])

    def reach(s, u, v): return map_coordinates(s.T, [np.clip((v - s.tv[0]) / .05, 0, len(s.tv) - 1), np.mod(u + math.pi, TAU) / TAU * 720], order=1, mode='nearest') + np.clip(s.tv[0] - v, 0, 99) * s.flare
    def rho(s, u, v):
        if s.land is not None: return s.reach(u, v)
        r = s.mean(v); k = np.clip(r / s.R, .18, 1.2); c, d = np.cos(u), np.sin(u); g = lambda a, h, o, sd, ridged=False: fbm(np.column_stack([c * a + sd, d * a, v * h]).astype(np.float32), 1, o, .55, s.seed * 7 + sd, ridged=ridged) - .5
        big = g(.95, .05, 2, 1); but = g(1.75, .06, 2, 2); fl = -g(2.7, .06, 1, 3, True); P = np.column_stack([s.x + c * r, s.y + d * r, v]).astype(np.float32); led = BEDS.ledge(bent(P)) - .35
        return np.maximum(.12, r * (1 + s.ribs * (.52 * big + .55 * but)) + s.ribs * k ** .8 * .95 * fl + s.beds * 1.5 * led * np.clip(k * 1.6, .4, 1) + .16 * (fbm(P, .95, 2, .5, s.seed + 9) - .5))

    def span(s, w): return w / max(.8, s.R * .8)
    def seek(s, p): return p.u
    def panel(s, deg, w, z0, z1, mat, **kw): u = math.radians(deg); p = super().panel(u, w, z0, z1, mat, **kw); p.u = u; return p
    def flat(s, u, v): q = np.interp(v, s._z, s._s); a = (u - (s.arc[0] + s.arc[1]) / 2) * s.kk; return np.column_stack([q * np.sin(a), q * np.cos(a)])
    def row(s, z): return s.arc[0], s.arc[1], float(s.mean(z)) * (s.arc[1] - s.arc[0])

    def tip(s, h=.16, n=9, low=.03):
        """Point of a cone without a hat: closes the uppermost row. low: it begins so much under it (thinned skins end lower than their last row)."""
        U = np.linspace(s.arc[0], s.arc[1], n + 1); Q = s.pos(U, np.full(n + 1, float(s.H) - low)); sid = s.b._sid(); top = (s.x, s.y, s.H + h); [s.b.face((tuple(map(float, Q[i])), tuple(map(float, Q[i + 1])), top), s.mat, None, .5, False, sid) for i in range(n)]

    def on(s, at, z, out=0.0):
        """Point of the finished surface in the direction `at` (degrees)."""
        u, v = np.array([math.radians(float(at))]), np.array([float(z)]); o, e = s.ray(u, v); return tuple(map(float, (o + e * (s.rho(u, v)[0] + out))[0]))


class At(float):
    """Direction (degrees) of a place on a Crag, with the way its front looks."""
    def __new__(c, v, to): o = float.__new__(c, v); o.to = to; return o


class Crag(Cone):
    """Rock over a rectangular base (half widths a and c): upright for `wall` metres, then it comes together to a peak of radius `neck` at H.
    bow > 1: hollow flanks. front(x), left(y): places for panels and pipes (x from the left edge of the base, y from its front)."""
    def __init__(s, b, mat, x, y, a, c, z0, H, neck=.5, seed=0, wall=0.0, bow=1.0, batter=.05, **kw):
        s.a, s.c, s.z0, s.wall, s.bow, s.batter = a, c, z0, wall, bow, batter; super().__init__(b, mat, x, y, H, (a + c) / 2, neck, seed, z0=min(z0, -4.0) if z0 < .5 else z0 - 1.0, foot=0, **kw); s.R = min(a, c)

    def k(s, z): z = np.asarray(z, float); t = np.clip((z - s.z0 - s.wall) / (s.H - s.z0 - s.wall), 0, 1); return (1 - t) ** s.bow * (1 - s.batter * np.clip(z - s.z0, -1, s.wall) / max(s.a, .1))
    def mean(s, z): return super().mean(z) if s.land is not None else s.neck + ((s.a + s.c) / 2 - s.neck) * s.k(z)

    def rho(s, u, v):
        if s.land is not None: return s.reach(u, v)
        c, d = np.cos(u), np.sin(u); k = np.clip(s.k(v), 0, 1.1); p = 2 + 5.0 * np.clip(k, 0, 1) ** 1.6; r0 = (np.abs(c / s.a) ** p + np.abs(d / s.c) ** p) ** (-1 / p); r = s.neck + (r0 - s.neck) * k; X = np.column_stack([s.x + c * r, s.y + d * r, v]).astype(np.float32); g = lambda q, o, sd, ridged=False: fbm(q.astype(np.float32), 1, o, .5, s.seed * 7 + sd, ridged=ridged) - .5; w = r / max(s.a, .1); e = np.column_stack([c * s.a, d * s.a, v * .10]); f = np.clip(w * 1.3, .15, 1) ** .8
        return np.maximum(.10, r + s.ribs * f * (1.0 * g(e / 3.4, 2, 1) + .62 * g(e / 1.7, 2, 2) - .60 * g(e / 1.25, 1, 3, True)) + s.beds * 1.5 * (BEDS.ledge(bent(X)) - .35) * np.clip(w * 1.6, .4, 1) + .16 * g(X * .95, 2, 9))

    def front(s, x): return At(math.degrees(math.atan2(-s.c, x - s.a)), -90)
    def left(s, y): return At(math.degrees(math.atan2(y - s.c, -s.a)) - (0 if y <= s.c else 360), 180)
    def panel(s, at, w, z0, z1, mat, **kw): kw.setdefault('to', getattr(at, 'to', None)); return super().panel(float(at), w, z0, z1, mat, **kw)


class Rock(Cone):
    """Rock of a cave house on a land: upright walls over a rectangle (edges x0, x1, y0, y1), a peak at x, y. front(x), left(y): places for panels and pipes there."""
    flare = .04
    def __init__(s, b, mat, land, x, y, H, x0, y0, x1=None, y1=None, neck=.4, seed=0, arc=(-235., 55.), step_=.40, z0=None, n=2000, others=()): s.x0, s.y0, s.x1, s.y1 = x0, y0, x1, y1; super().__init__(b, mat, x, y, H, neck=neck, seed=seed, arc=arc, step_=step_, z0=(land.floor - .5 if z0 is None else z0), land=land, others=others, n=n); s.R = min(x - x0, y - y0)
    def _table(s, others):
        """As for a cone, but it stays behind the walls of the house, as if they had been cut away there."""
        super()._table(others); u = np.linspace(-math.pi, math.pi, 721); c, d = np.cos(u), np.sin(u); wob = .10 * (fbm(np.column_stack([np.repeat(s.tv, 721) * .9, np.tile(u * 2, len(s.tv)), np.zeros(721 * len(s.tv))]).astype(np.float32), 1, 3, .5, s.seed) - .2).reshape(s.T.shape)
        s.T = np.minimum(s.T, np.where(c < -.02, (s.x - s.x0 - wob) / np.maximum(-c, .02), 99)); s.T = np.minimum(s.T, np.where(d < -.02, (s.y - s.y0 - wob) / np.maximum(-d, .02), 99))
        if s.x1: s.T = np.minimum(s.T, np.where(c > .02, (s.x1 - s.x - wob) / np.maximum(c, .02), 99))
        if s.y1: s.T = np.minimum(s.T, np.where(d > .02, (s.y1 - s.y - wob) / np.maximum(d, .02), 99))
    def front(s, x): return Spot(math.degrees(math.atan2(s.y0 - s.y, x - s.x)), -90, 0, x)
    def left(s, y): return Spot(math.degrees(math.atan2(y - s.y, s.x0 - s.x)) - (0 if y <= s.y else 360), 180, 1, y)

    def aim(s, at, z):
        """Direction in which the surface at the height z lies at the wanted x (or y); of several places the one farthest out."""
        if not isinstance(at, Spot): return float(at)
        c = -math.pi if at.axis else -math.pi / 2; u = np.linspace(max(c - 1.45, s.arc[0]), c + 1.45, 581); P = s.pos(u, np.full(len(u), float(z))); d = np.abs(P[:, at.axis] - at.want); return math.degrees(float(u[np.argmin(d + .02 * (P[:, 1 - at.axis] - P[:, 1 - at.axis].min()))]))
    def panel(s, at, w, z0, z1, mat, **kw): kw.setdefault('to', getattr(at, 'to', None)); return super().panel(s.aim(at, (z0 + z1) / 2), w, z0, z1, mat, **kw)
    def on(s, at, z, out=0.0): return super().on(s.aim(at, z), z, out)


class Spot(At):
    """Place on the front (axis 0) or the left side (axis 1) of a Rock: the direction depends on the height, because the rock leans back."""
    def __new__(c, v, to, axis, want): o = float.__new__(c, v); o.to, o.axis, o.want = to, axis, want; return o


def saddle(L, p, q):
    """Height of the lowest place between two peaks."""
    t = np.linspace(.1, .9, 60); return float(L.at('form', p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t).min())


class Face(Skin):
    """Rock wall along a line of plan points (x, y): the visible side lies on the right of the walking direction (from left to right: towards the street)."""
    hand = 1
    def __init__(s, b, mat, plan, seed=0, step_=.34, batter=.10, flute=.35, wide=1.6, ledges=.16, big=.5, top=None, depth=1.2, foot=.35, r=.5, land=None, H=None, level=None, n=None, steep=None):
        """land: the wall is what the rain has left in front of the line that lies `depth` behind the plan, up to its crest there; H: name of the topmost row; level: up to
        this height the rows are level, above they rise and fall with the crest; steep: a flank that would run along the rays becomes a slope of this steepness (else its
        edge gets teeth)."""
        super().__init__(b, mat, seed, step_); s.land, s.H, s.level, s.goal, s.steep = land, H, level, n, steep; s.batter, s.flute, s.wide, s.ledges, s.big, s.top, s.depth, s.foot = batter, flute, wide, ledges, big, top, depth, foot; P = [np.array(p, float) for p in plan]; o = [P[0]]; ln = [float(np.linalg.norm(c - a)) for a, c in zip(P, P[1:])]; D = [(c - a) / l for a, c, l in zip(P, P[1:], ln)]; ha = [0] + [math.acos(max(-1, min(1, float(-D[i - 1] @ D[i])))) / 2 for i in range(1, len(P) - 1)] + [0]; T = [r / math.tan(h) if 0 < h < math.pi / 2 - .004 else 0.0 for h in ha]
        for i, l in enumerate(ln): q = min(1.0, .97 * l / max(T[i] + T[i + 1], 1e-9)); T[i] *= q; T[i + 1] *= q
        for i in range(1, len(P) - 1):                                         # true arcs: rays never cross as long as depth <= r
            p, t = P[i], T[i]
            if t <= 0: o += [p]; continue
            d0, d1 = -D[i - 1], D[i]; ra = t * math.tan(ha[i]); bi = (d0 + d1) / np.linalg.norm(d0 + d1); M = p + bi * ra / math.sin(ha[i]); a0, a1 = p + d0 * t - M, p + d1 * t - M; an = math.atan2(a0[0] * a1[1] - a0[1] * a1[0], float(a0 @ a1)); o += [M + np.array([a0[0] * math.cos(g) - a0[1] * math.sin(g), a0[0] * math.sin(g) + a0[1] * math.cos(g)]) for g in np.linspace(0, an, max(2, int(abs(an) / .16) + 2))]
        o = np.array(o + [P[-1]]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))]); s.L = float(L[-1]); s.u = np.linspace(0, s.L, max(60, int(s.L / .05))); s.p = np.column_stack([np.interp(s.u, L, o[:, i]) for i in (0, 1)]); d = np.gradient(s.p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); k = 9; pad = np.pad(d, ((k, k), (0, 0)), 'edge'); d = np.column_stack([np.convolve(pad[:, i], np.ones(2 * k + 1) / (2 * k + 1), 'valid') for i in (0, 1)]); d /= np.linalg.norm(d, axis=1, keepdims=True); s.nn = np.column_stack([d[:, 1], -d[:, 0]])

        if land is not None: s._table()

    def _table(s):
        """Crest over the inner line and how far the rock reaches from there."""
        g = s.land; o = s.p - s.nn * s.depth; s.crest = np.maximum(g.at('form', o[:, 0], o[:, 1]) - .01, s.level + .4); s.tv = np.arange(g.floor + .15, s.H + 1e-6, .05); U, V = np.meshgrid(s.u, s.tv); u, v = U.ravel(), V.ravel(); q, e = s.ray(u, v); s.T = np.maximum(gaussian_filter(median_filter(g.first(q[:, :2], e[:, :2], q[:, 2], 40.0).reshape(U.shape), (5, 5)), (.8, .8)), .02)
        if s.steep:
            T, a, c = s.T, s.steep * s.L / (len(s.u) - 1), s.steep * .05
            for _ in (0, 1):
                for i in range(1, T.shape[1]): T[:, i] = np.maximum(T[:, i], T[:, i - 1] - a)
                for i in range(T.shape[1] - 2, -1, -1): T[:, i] = np.maximum(T[:, i], T[:, i + 1] - a)
                for i in range(1, len(T)): T[i] = np.maximum(T[i], T[i - 1] - c)

    def height(s, u, v):
        if s.land is None or not hasattr(s, 'crest'): return v
        v = np.asarray(v, float); return np.where(v <= s.level, v, s.level + (v - s.level) / (s.H - s.level) * (np.interp(u, s.u, s.crest) - s.level))

    def row_of(s, u, z):
        if s.land is None: return z
        z = np.asarray(z, float); return np.where(z <= s.level, z, s.level + (z - s.level) * (s.H - s.level) / (np.interp(u, s.u, s.crest) - s.level))

    def ray(s, u, v): p = np.column_stack([np.interp(u, s.u, s.p[:, i]) for i in (0, 1)]); e = np.column_stack([np.interp(u, s.u, s.nn[:, i]) for i in (0, 1)]); e /= np.linalg.norm(e, axis=1, keepdims=True); return np.column_stack([p - e * s.depth, s.height(u, v)]), np.column_stack([e, np.zeros(len(u))])

    def rho(s, u, v):
        if s.land is not None: return map_coordinates(s.T, [np.clip((np.asarray(v, float) - s.tv[0]) / .05, 0, len(s.tv) - 1), np.asarray(u) / s.L * (len(s.u) - 1)], order=1, mode='nearest') + np.clip(s.tv[0] - np.asarray(v, float), 0, 99) * .3
        o, e = s.ray(u, v); P = (o + e * s.depth).astype(np.float32); Q = P * (1 / s.wide, 1 / s.wide, .10 / s.wide); fl = .5 - fbm(Q, 1, 2, .45, s.seed * 5 + 1, ridged=True); bg = fbm(P * (.22, .22, .10), 1, 3, .55, s.seed * 5 + 2) - .5; led = BEDS.ledge(bent(P)) - .35; sm = fbm(P, .95, 2, .5, s.seed + 9) - .5; zz = np.asarray(v, float); back = 0 if s.top is None else np.interp(zz, *s.top); k = 1.0 if s.top is None else np.clip(1.15 - back / s.depth, .10, 1) ** .7; y = -s.batter * zz + k * (s.flute * 1.4 * fl + s.big * 2 * bg + s.ledges * 1.5 * led + .14 * sm) + s.foot * np.exp(-np.clip(zz, -.2, 99) / .5)
        return np.maximum(.05, s.depth + y - back)

    def on(s, u, z, out=0.0):
        """Point of the finished surface."""
        u, v = np.array([float(u)]), np.array([float(z)]); v = np.asarray(s.row_of(u, v), float); o, e = s.ray(u, v); return tuple(map(float, (o + e * (s.rho(u, v)[0] + out))[0]))

    def build(s, v0, v1, thick=.30):
        super().build(v0, v1, thick)
        if s.top is not None: P = s.pos(np.linspace(0, s.L, max(12, int(s.L / 1.1))), np.full(max(12, int(s.L / 1.1)), float(v1))); s.b.face([tuple(map(float, p)) for p in P], s.mat, None, .5)      # lid

    def span(s, w): return w * 1.05
    def seek(s, p): return p.u
    def panel(s, u, w, z0, z1, mat, **kw): p = super().panel(u, w, z0, z1, mat, **kw); p.u = u; return p
    def flat(s, u, v): return np.column_stack([u, v])
    def row(s, z): return 0.0, s.L, s.L


def thin(b, n, make, mat, **kw):
    """What make(builder) forms, thinned out to n triangles, as one piece with soft normals. kw: placement for b.at."""
    q = B('thin', 1); make(q); m = q.mesh(); V, T, _ = weld(m.V, m.tri); V, T = fewer(V, T, n); sid = b._sid(); rn = float(b.r.random())
    with b.at(**kw): [b.face(tuple(map(tuple, V[t])), mat, None, rn, False, sid) for t in T]


def hat(b, x, y, z, r, mat, seed=0, h=None, tilt=(5, -4), rot=0, kind='slab', n=None):
    """Basalt that lies on a neck and is wider than it: a 'slab' broken from a bed, with a second piece on it, or a 'wedge', thick at one end and worn to an edge at the
    other. Angular, never round. z: underside."""
    q = np.random.default_rng(seed + 31); pl = dict(x=x, y=y, rx=tilt[0], ry=tilt[1]); m = int(q.integers(5, 8)); A = np.linspace(0, TAU, m, endpoint=False) + q.uniform(-.30, .30, m); cut = [((math.cos(a), math.sin(a), q.uniform(-.35, .45)), q.uniform(.70, .93)) for a in A]; a = math.radians(rot)
    if kind == 'wedge': h = h or .34 + .32 * r; g = q.uniform(0, TAU); cut += [((.52 * math.cos(g), .52 * math.sin(g), 1), .50), ((.30 * math.cos(g + 2.4), .30 * math.sin(g + 2.4), 1), .66), ((.75 * math.cos(g - 1.5), .75 * math.sin(g - 1.5), 1), .74)]
    else: h = h or .24 + .24 * r; cut += [((.16, .05, 1), .64), ((-.52, .24, 1), .70), ((.38, -.50, 1), .68)]
    thin(b, n or 170, lambda t: rockform(t, 0, 0, 0, r, r * .90, h * 1.15, mat, seed, 3, 2, .065, flat=cut + [((0, 0, -1), .44)], rot=rot, low=-9), mat, z=z + h * .40, **pl)
    if r > 1.2 and kind == 'slab': g = q.uniform(0, TAU); thin(b, 80, lambda t: rockform(t, r * .22 * math.cos(g), r * .22 * math.sin(g), h * .86, r * .56, r * .46, h * .80, mat, seed + 5, 3, 3, .06, flat=[((math.cos(a + .5), math.sin(a + .5), .3), .74) for a in A] + [((.3, .2, 1), .66), ((-.5, -.2, 1), .72)], rot=rot + 40, low=-.3), mat, z=z + h * .40, **pl)
