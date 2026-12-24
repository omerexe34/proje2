"""The faces of the four riders: who they are and what their skin looks like. Built on tools/human; rider_hair.py grows their hair, rider_face_glb.py puts everything into assets/models/face_<rider>.glb.

    $BAKE_PY tools/human/rider_face.py make all [size=2048]    heads, eyes, hair and pictures → assets/models/face_<rider>.glb
    $BAKE_PY tools/human/rider_face.py look all [size=1024]    skin and shape alone from three sides → tmp/made/face_look_<rider>.jpg
    h = person('kaan'); s = skin('kaan', 2048)
"""
import os, sys
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human as H, marks as K
nrm, step = K.nrm, K.step

# look: shapes from -1 to 1 (human.names()); mood: how the face looks when nothing happens: awake, friendly, lips closed (smile would part them), the upper lid a little over the iris
# brow: middle line from the nose outwards and half its height, mm on the average person (upper lid at y 733); eye: iris outside, iris inside
WHO = dict(
    kaan=dict(sex='m', age=24, muscle=.60, weight=.34, height=1.80, mood={'mouth-corner-puller': .05, 'closed': .0, 'eye-slit': .20}, crook=.16,
              look=dict(mouth_angles_up=.20, head_rectangular=.30, head_oval=.30, chin_width=.05, chin_prominent=.35, chin_height=.10, cheek_bones=.55, cheek_volume=-.40, nose_scale_horiz=-.50, nose_point_width=-.35, nose_flaring=-.25, nose_scale_vert=.05, nose_hump=.10, nose_scale_depth=-.20, eye_scale=1.10, forehead_scale_vert=-.35, eyebrows_trans_forward=-.30, mouth_scale_horiz=.05, mouth_lowerlip_volume=.10, ear_wing=-.35, ear_scale=-.10),
              tone='#cca186', red=.90, lips=.28, lip_color='#b27563', lashline=.70, beard=.32, seed=3, moles=2, hair='#17100b', eye=('#1f1208', '#442815'), hairline=dict(up=-22, corner=0),
              brow=([(12, 742.3), (22, 743.4), (32, 744.1), (41, 744.0), (48, 742.8), (54, 740.8)], [2.8, 3.9, 4.0, 3.5, 2.7, 1.8]), brow_tone=1.5),
    defne=dict(sex='f', age=22, muscle=.42, weight=.38, height=1.70, mood={'mouth-corner-puller': .07, 'closed': .0, 'eye-slit': .24},
               look=dict(mouth_angles_up=.44, head_oval=.55, head_invertedtriangular=.30, head_scale_horiz=-.12, chin_triangle=.45, chin_width=-.40, chin_height=-.25, cheek_bones=.45, cheek_volume=-.20, nose_scale_horiz=-.45, nose_scale_vert=-.20, nose_volume=-.30, nose_flaring=-.20, nose_point_width=-.10, nose_scale_depth=-.55, eye_scale=1.28, eye_corner2_up=.35, eyebrows_trans_forward=-.30, mouth_upperlip_volume=.22, mouth_lowerlip_volume=.16, mouth_cupidsbow=.25, mouth_scale_horiz=.05, mouth_trans_forward=-.25, forehead_scale_vert=-.35, ear_scale=-.40, ear_wing=-.45, neck_scale_horiz=-.15),
               tone='#dcae99', red=1.05, lips=.50, lip_color='#b9766a', lip_soft=1., beard=0., seed=5, moles=1, freckles=.90, hair='#3b2417', eye=('#22170a', '#54371a'), lashline=1.0, hairline=dict(up=-25, corner=1.5, wild=5.),
               brow=([(13.5, 744.8), (22, 745.9), (32, 746.6), (42, 746.4), (49, 745.0), (55, 742.2)], [1.8, 2.6, 2.7, 2.3, 1.8, 1.2]), brow_tone=1.75, brow_many=1.10, brow_base=.80),
    baran=dict(sex='m', age=31, muscle=.72, weight=.62, height=1.90, mood={'mouth-corner-puller': .06, 'closed': .0, 'eye-slit': .26},
               look=dict(mouth_angles_up=.15, head_square=.45, head_scale_horiz=.20, head_fat=.15, chin_width=.50, chin_prominent=.10, cheek_volume=.15, cheek_bones=.25, nose_scale_horiz=.02, nose_volume=.08, nose_flaring=-.20, nose_hump=.35, nose_scale_vert=.15, eye_scale=.90, eye_trans_out=.10, eyebrows_trans_forward=-.20, mouth_scale_horiz=.12, mouth_lowerlip_volume=.10, ear_scale=.20, neck_scale_horiz=.30),
               tone='#ae856a', red=1.10, lips=.46, lip_color='#8c5a4e', lip_soft=.9, lashline=.65, beard=.10, seed=7, moles=1, hair='#2a1a11', eye=('#1f1208', '#3f2612'), hairline=dict(up=-17, corner=4),
               brow=([(11.5, 742.0), (21, 743.1), (31, 743.7), (41, 743.6), (50, 742.1), (56, 739.7)], [3.3, 4.6, 4.7, 4.1, 3.2, 2.1]), brow_tone=1.35),
    deniz=dict(sex='m', age=19, muscle=.40, weight=.30, height=1.66, mood={'mouth-corner-puller': .10, 'closed': .0, 'eye-slit': .22}, crook=.24,
               look=dict(mouth_angles_up=.38, head_diamond=.35, head_oval=.30, head_invertedtriangular=.40, chin_width=-.35, chin_triangle=.20, chin_prominent=.10, cheek_bones=.60, cheek_volume=-.10, nose_scale_horiz=-.28, nose_scale_vert=-.10, nose_point_up=.12, nose_volume=-.12, nose_flaring=-.20, nose_scale_depth=-.30, eye_scale=1.20, eye_trans_out=.20, eye_corner2_up=.10, eyebrows_trans_forward=-.30, mouth_scale_horiz=.05, mouth_lowerlip_volume=.25, mouth_upperlip_volume=.12, ear_wing=.35, ear_scale=.05),
               tone='#aa846a', red=.80, lips=.30, lip_color='#96634f', lashline=.70, beard=.10, seed=9, moles=2, hair='#2b1a0f', eye=('#1e231c', '#474d3a'), hairline=dict(up=-19, corner=-3),
               brow=([(12.5, 743.0), (21, 744.3), (31, 745.0), (41, 744.9), (48, 743.7), (54, 741.5)], [2.4, 3.3, 3.4, 2.9, 2.2, 1.5]), brow_tone=1.5),
)
NAMES = list(WHO)


def person(who):
    w = WHO[who]; h = H.Human(w['sex'], w['age'], muscle=w['muscle'], weight=w['weight'], height=w['height'], origin=dict(caucasian=1.), look=w['look'], mood=w['mood'])
    if w.get('crook'): h.points = h.points + (h.shapes(**{'mouth-corner-puller': w['crook'] * .75}) - h.shapes()) * step(-6, 14, h.points[:, :1] * 1000)      # he smiles more with one side
    i, side, k, top, low = H._lip(); p = h.points; x = np.linspace(0, .032, 33); line = lambda q: (lambda o: np.interp(x, np.abs(p[q, 0])[o], p[q, 1][o]))(np.argsort(np.abs(p[q, 0])))      # the mood has drawn the lips apart by a hair: they touch, with a little pressure
    gap = np.clip(np.minimum(*(line(q) for q in top)) - np.maximum(*(line(q) for q in low)) + .0003, 0, .003); d = side * k * np.interp(np.abs(p[i, 0]), x, gap) / 2; h.points = p.copy(); h.points[i, 1] -= d; h.shut = np.zeros(len(p)); h.shut[i] = -d; return h


def curve(pts, half, n=160):
    """Middle line of a brow → points, share of the length, half width, direction."""
    p = np.array(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, 1, n); q = np.stack([PchipInterpolator(s / s[-1], p[:, i])(t) for i in (0, 1)], 1); g = np.gradient(q, axis=0); return q, t, PchipInterpolator(s / s[-1], half)(t), g / np.linalg.norm(g, axis=1, keepdims=True)


def brows(Q, r, c, hg, ro, w, rng):
    """Brows of single fine hairs over a faint shade: near the nose they stand up, then they lie down along the line, the upper ones downwards, the lower ones upwards; the tail has no shade and fewer and shorter hairs and so runs out into the skin."""
    q, t, th, g = curve(*w['brow']); P = r.P; hc = np.clip(Q.lin(w['hair']) * w['brow_tone'], 0, .3); ax = np.stack([np.abs(P[:, 0]), P[:, 1]], 1); i = np.nonzero((P[:, 2] > 90) & (P[:, 1] > 725) & (P[:, 1] < 765) & (ax[:, 0] < 70))[0]; d, j = cKDTree(q).query(ax[i])
    s = step(1.5, .1, d / th[j]) * step(-.02, .30, t[j]) * step(.92, .45, t[j]) * .50 * w.get('brow_base', 1.); c[i] = c[i] * (1 - s[:, None]) + (c[i] * .30 + hc * .55) * s[:, None]; veil = np.ones(len(c), np.float32); veil[i] = 1 - .8 * s
    nn = np.stack([-g[:, 1], g[:, 0]], 1); n = int(900 * w.get('brow_many', 1.) * (.40 + .15 * max(w['brow'][1]))); v = np.linspace(0, 1, 200); cdf = np.cumsum(np.interp(v, [0, .08, .22, .55, .80, 1], [.40, .85, 1.1, 1., .52, .10])); cdf /= cdf[-1]; at = cKDTree(ax[i])
    for side in (1, -1):
        u = np.interp(rng.random(n), cdf, v); o = np.clip(rng.normal(0, .50, n), -1.15, 1.15); k = (u * (len(t) - 1)).astype(int); a = q[k] + nn[k] * (o * th[k])[:, None] + rng.normal(0, .30, (n, 2)); z = P[i][at.query(a, 12)[1], 2].max(1)                    # (the foremost skin there: roots must not fall into the fold of the lid)
        ang = np.radians(np.interp(u, [0, .08, .22, .45, .75, 1], [82, 64, 38, 17, 5, -6]) - o * np.interp(u, [0, .25, 1], [4, 20, 24]) + rng.normal(0, 8, n)); d2 = g[k] * np.cos(ang)[:, None] + nn[k] * np.sin(ang)[:, None]; first = np.stack([side * d2[:, 0], d2[:, 1], np.zeros(n)], 1); lay = np.array([side * .96, -.16, 0]); state = [first]
        def way(x, N): e = state[0]; state[0] = nrm(e * .80 + lay * .20); return e
        L = rng.uniform(4.6, 8.4, n) * np.interp(u, [0, .12, .6, .85, 1], [.70, 1, .95, .70, .46]); a3 = np.stack([side * a[:, 0], a[:, 1], z], 1); a3 = Q.locate(r.k)(a3, 16)[0]; op = np.interp(u, [0, .10, .28, .70, .90, 1], [.40, .62, .82, .78, .60, .42]) * rng.uniform(.55, 1.05, n) * (1 - .25 * np.abs(o))
        cov, v2, hh = Q.strokes(r, a3, way, L, rng.uniform(.12, .20, n), np.clip(op, 0, 1), rng.uniform(.6, 1.9, n), 5, stiff=.25); col = np.clip(hc[None] * v2[:, None], 0, .75); c = Q._over(c, cov, col); hg = hg + hh * .30; ro = ro * (1 - .35 * cov) + .62 * .35 * cov; veil = veil * (1 - .95 * cov)
    return c, hg, ro, veil                                                                 # veil: how much bare skin is left; hair on the skin must not mirror the bright room like the skin does (that made the brows grey)


def lids(m, e, c, hg, ro, w):
    """Round the eyes: the wet inner edge of the lids, the line of the lashes, the crease of the upper lid and the soft groove under the lower one. e: number of the edge ring round the eye (3.5 = front edge of the lids, 5.6 = crease)."""
    U = m['lid_up'] / np.maximum(m['lids'], 1e-3); on = np.clip(m['lids'] * 4, 0, 1); D = 1 - U; B = lambda a, s: np.exp(-((e - a) / s) ** 2) * on; T = lambda q, *k: 1 - np.clip(q, 0, 1)[:, None] * np.array(k, np.float32); tone = c[(m['forehead'] > .6)].mean(0)
    q = step(3.7, 3.0, e) * on; edge = tone * np.array([1.02, .70, .64], np.float32); c = c * (1 - .8 * q[:, None]) + edge * .8 * q[:, None]; c = c * T(step(1.7, .8, e) * on, .45, .55, .55) * T(q * U, .50, .56, .56); ro = ro * (1 - .7 * q * D) + .30 * .7 * q * D      # the edge of the lower lid is pale and moist and shines, that of the upper one lies in its own shade
    k = w.get('lashline', .7); c = c * T(B(3.75, .80) * U * k, .90, .94, .95) * T(B(3.85, .55) * D * .34 * k, .75, .85, .88)
    f = B(5.7, .50) * U; c = c * T(f, .30, .44, .48) * T(B(6.6, 1.0) * U * .5, .14, .20, .22) * T(B(7.4, 1.0) * D, .04, .08, .09); hg = hg - .30 * f - .05 * B(7.4, 1.0) * D; return c.astype(np.float32), hg, ro


def form(who, r, h, m, c):
    """The light of a ceiling, painted into the skin: what looks up and forwards and is not in the shade of brow, nose, lip or chin stays light, all else gets darker and redder. The lamps of the workshop come from everywhere and would leave a face flat."""
    import paint as Q, rider_face_glb as B
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh
    from scipy.ndimage import gaussian_filter
    low = Q.raster('head', 384); f = low.m.shaped(h.points); X = B.warp(who, B.axes(h)(f.v)); sc = rtcore_scene.EmbreeScene(); keep = TriangleMesh(sc, X[f.tri()[0]].astype(np.float32)); q, n = low.at(X), nrm(low.at(H.normals(X, f.f))); go = np.flatnonzero((low.P[:, 2] > 5) & (low.P[:, 1] > 590)); out = np.ones(len(q), np.float32); q, n = q[go], n[go]
    rng = np.random.default_rng(5); d = nrm(rng.normal(size=(150, 3))); d = d[d @ np.array([.50, .866, 0]) > -.35]; d = np.concatenate([d, d * (1, 1, -1)]); L = .10 + np.clip(d @ np.array([.57, .82, 0]), 0, 1) ** 1.5; o, full = np.zeros(len(go)), 0.; s = (q + n * .6).astype(np.float32)
    for v, l in zip(d, L): t = sc.run(s, np.broadcast_to(v.astype(np.float32), s.shape).copy(), output=1); o += l * np.clip(n @ v, 0, 1) * np.where(t['primID'] < 0, 1, np.clip(t['tfar'] / 160, 0, 1) ** 2)
    fh = m_low = low.masks()[0]['forehead'][go] > .6; out[go] = o / o[fh].mean(); a = np.clip(r.pick(Q.grow(gaussian_filter(low.image(out), 1.1), r.S)), .12, 1.12); a = 1 + (a - 1) * step(8, 45, r.P[:, 2]) * step(604, 632, r.P[:, 1]) * (1 - .6 * m['lids']); k = FORM[who]
    c = c * (1 - step(.40, .80, m['nostrils'])[:, None] * np.array([.62, .74, .76], np.float32))      # the openings of the nose are holes, not a smudge
    return (c * np.stack([a ** (k * .78), a ** (k * 1.04), a ** (k * 1.12)], 1)).astype(np.float32)


def grain(Q, r, m, c, hg, w):
    """What tells skin from plastic: pores on nose, cheeks, forehead and chin, a fine uneven grain, a few small red or brown spots. All of it is fine: larger clouds look like dirt."""
    P = r.P; s = w['seed']; X, Y = np.abs(P[:, 0]), P[:, 1]; f = step(20, 70, P[:, 2]) * step(612, 640, Y) * (1 - m['lips']) * (1 - .8 * m['lids']) * (1 - m['ears']); oily = np.clip(np.exp(-(X / 13) ** 2) * step(680, 688, Y) * step(745, 725, Y) + .85 * np.exp(-((X - 27) / 13) ** 2 - ((Y - 698) / 15) ** 2) + .55 * np.exp(-(X / 38) ** 2 - ((Y - 775) / 18) ** 2) + .6 * np.exp(-(X / 16) ** 2 - ((Y - 633) / 11) ** 2) + .18, 0, 1) * f
    d, _, i, _ = Q.cells(P, 1.55, .9, s + 61); pore = np.exp(-(d / (.24 + .16 * i)) ** 2) * (i > .3) * oily; fine = (Q.fbm(P, 1.05, 2, seed=s + 62) - .5) * (.35 + .65 * f); mid = (Q.fbm(P, .42, 2, seed=s + 63) - .5) * f; c = c * np.exp(-(pore[:, None] * np.array([.15, .22, .24], np.float32) + (.20 * fine + .09 * mid)[:, None] * np.array([.8, 1.05, 1.15], np.float32))); hg = hg - .05 * pore
    rng = np.random.default_rng(s + 64); p, _ = Q.scatter(r, (f * step(8, 22, X) * (1 - m['brows']) * (P[:, 2] > 60)).astype(np.float32), .10, rng)
    for q in p[:9]: k = rng.uniform(.35, .8); a = np.exp(-((np.linalg.norm(P - q, axis=1) / k) ** 2)) * rng.uniform(.10, .26); c = c * (1 - a[:, None] * (np.array([.25, 1., .9], np.float32) if rng.random() < .6 else np.array([.7, .95, 1.05], np.float32)))
    return c.astype(np.float32), hg


FORM = dict(kaan=.50, defne=.40, baran=.50, deniz=.48)          # how strong the light from above is painted (1 = as computed)
LOCKS = .3
NAPE = dict(kaan=([-45, -8, 8, 18, 26, 31, 34], [684, 685, 689, 698, 709, 721, 738]), baran=([-45, -8, 8, 18, 26, 31, 34], [671, 672, 676, 687, 703, 719, 738]))      # clean line at the nape and up behind the ear: mm back, mm up


def ear_mm(P):
    """Millimetres to the root of the ear."""
    from paint import raster
    from scipy.spatial import cKDTree
    r = raster('head', 512)
    if not hasattr(r, '_ears'): r._ears = cKDTree(r.P[r.masks()[0]['ears'] > .6])
    return r._ears.query(P, workers=-1)[0]


def hairline(who, P, edge):
    """Millimetres inside the hair (negative: skin): the common line, bent for every rider, never a straight edge."""
    from paint import fbm
    o = WHO[who]['hairline']; X = np.abs(P[:, 0]); front = step(40, 90, P[:, 2]); e = edge - o['up'] * front - o['corner'] * np.exp(-((X - 40) / 13) ** 2) * front; s = WHO[who]['seed']; Y, Z = P[:, 1], P[:, 2]
    calm = 1 - .65 * step(46, 34, Z) * (who in NAPE); e = e + ((fbm(P, .16, 3, seed=s + 95) - .5) * 9 + (fbm(P, .55, 2, seed=s + 96) - .5) * 5) * calm + o.get('wild', 0) * 2 * (fbm(P, .045, 2, seed=s + 97) - .5) * front
    e = np.maximum(e, np.minimum(ear_mm(P) - 4, np.minimum((Y - (712 if who in NAPE else 682)) * .8, np.interp(Y, [684, 698, 712, 735, 739], [16, 27, 36, 44, 64]) - Z)))                # close above and behind the ear, no bare ring
    if who == 'defne': e = np.where((Z > 57) & (Y < 750), np.minimum(e, (Y - 714) * .28 + np.clip((np.interp(Y, [703, 716, 730, 750], [63, 69, 78, 97]) - Z) * .5, -9, 4) + (fbm(P, .22, 2, seed=s + 98) - .5) * 5), e)
    if who == 'deniz': e = np.where((Z > 60) & (Y < 742), np.minimum(e, (Y - 699) * .24 + np.clip((np.interp(Y, [692, 705, 718, 742], [67, 72, 79, 96]) - Z) * .6, -9, 4) + (fbm(P, .22, 2, seed=s + 98) - .5) * 4), e)      # the sideburn gets narrower and thinner downwards
    return np.where(Z < 34, np.minimum(e, (Y - np.interp(Z, *NAPE[who])) * .9), e) if who in NAPE else e


def depth(r, m, c, ro):
    """What soft light leaves on a face, so that it does not look flat under the lamps of the workshop: darker and redder in the hollows (sockets, beside the nose, corners of the mouth, under lip, chin and jaw),
    lighter on bridge, cheek bones, forehead and chin; fuller colour; gloss where skin is oily (nose, forehead, lower lip)."""
    P = r.P; X, Y, Z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; f = step(60, 90, Z); G = lambda x, y, sx, sy: np.exp(-((X - x) / sx) ** 2 - ((Y - y) / sy) ** 2) * f
    def line(a, b, s): a, b = np.array(a, float), np.array(b, float); q = np.stack([X, Y], 1) - a; e = b - a; t = np.clip((q @ e) / (e @ e), 0, 1); return np.exp(-(((q - t[:, None] * e) ** 2).sum(1)) / s ** 2) * f
    d = .19 * G(31, 739, 17, 4.0) + .20 * G(16, 731, 5.5, 8) + .03 * G(33, 713.5, 15, 3.5) + .24 * line((12.5, 717), (20, 692), 3.6) + .20 * G(21, 688.5, 3, 5.5) + .13 * line((24, 685), (31, 665), 3.2) + .32 * G(0, 643.5, 15, 3.4) + .26 * G(27, 659, 4.5, 3.6) + .12 * G(54, 678, 11, 17) + .08 * G(63, 760, 9, 16)
    d = d + .12 * step(60, 78, X) * step(640, 660, Y) * (1 - m['ears'])
    g = .08 * np.exp(-(X / 4.2) ** 2) * step(700, 712, Y) * step(742, 728, Y) * step(126, 140, Z) + .08 * G(46, 706, 12, 7) + .06 * G(0, 778, 26, 12) + .06 * G(0, 629, 9, 6) + .07 * G(0, 693, 5, 5)
    d = np.clip(d, 0, .6)[:, None] * np.array([.78, .98, 1.05], np.float32); c = c * (1 - np.clip(d, 0, .65)) * (1 + g)[:, None]; l = (c @ np.array([.3, .59, .11], np.float32))[:, None]; c = np.clip(l + (c - l) * 1.05, 0, 1)
    oil = np.clip(np.exp(-(X / 11) ** 2) * step(684, 692, Y) * step(738, 722, Y) * step(118, 134, Z) + .75 * G(0, 776, 30, 15) + .4 * G(46, 706, 12, 7) + .5 * G(0, 629, 10, 7) + 1.1 * m['lips'] * step(664, 656, Y), 0, 1); return c.astype(np.float32), ro - .15 * oil


# How strong muscles, larynx (mm) and nape cords are
THROAT = dict(kaan=(1., 2.9, 1.), defne=(.62, .55, .55), baran=(.95, 2.4, 1.15), deniz=(1.05, 2.7, .9))


def relief(who, X, at):
    """What makes a throat out of a tube. X: points of the finished neck in mm of the game's axes, at(name) → landmark. → mm for the normal picture, mm for the outline, tone (share of light that is missing).
    In front the two muscles from behind the ear to the notch between the collar bones, the hollows beside them, the notch, the larynx, two faint folds; behind the cords of the nape, the groove between them and the hollow under the skull."""
    import rider_face_glb as B
    from paint import fbm
    mus, lar, cord = THROAT[who]; y = X[:, 1]; z = np.abs(X[:, 2]); a = B.angle(who, X); lobe, thr = at('ear_lobe_l'), at('throat'); edge = B.COLLAR[who][0]; E = lambda q, w: np.exp(-(q / w) ** 2); front = step(105, 70, a)
    top, low = np.array([lobe[0] - 10, lobe[1] - 4, abs(lobe[2]) - 7]), np.array([0, edge + 4, 6.5]); t = np.linspace(-.05, 1.15, 90)[:, None]; L = top + (low - top) * t; way = B.angle(who, L); o = np.argsort(L[:, 1]); d = np.radians(a - np.interp(y, L[o, 1], way[o])) * 50; u = np.interp(y, L[o, 1], t[o, 0]); w = np.interp(u, [0, .35, .75, 1], [8.5, 10, 7.5, 4.6]); on = np.interp(u, [-.02, .14, .42, .85, 1.1], [0, .55, 1.25, 1.9, 1.7]) * mus * step(150, 118, a)
    m = on * E(d, w); f1, f2 = on * E(d + 1.75 * w, w), on * E(d - 2.0 * w, 1.15 * w); mm = m - .50 * f1 - .38 * f2; geo = .9 * m - .25 * f1; tone = .105 * f1 * (.45 + .55 * step(.2, .6, u)) + .075 * f2 - .022 * m
    n = E(z, 8.5) * E(y - edge - 9, 10); mm = mm - 2.1 * n; geo = geo - .8 * n; tone = tone + .19 * n
    yl = thr[1] - 14; rise = step(yl + 13, yl + 1, y) * step(yl - 25, yl - 1, y); b = E(z, 7.8) * rise * step(90, 60, a); mm = mm + lar * (.72 * b - .22 * E(z, 3) * E(y - yl - 7, 4)); geo = geo + lar * 1.7 * b; tone = tone + .040 * lar * (E(z - 15, 5.5) * rise + .8 * E(z, 9) * E(y - yl + 22, 6)) - .015 * lar * b
    P = np.stack([X[:, 2], y * .25, X[:, 0]], 1); q = (.35 + .65 * fbm(P, .035, 2, seed=5 + len(who))) * front
    for h, k in ((thr[1] - 3, 1.), (thr[1] - 34, .8)): g = E(y - h - .16 * z - 2.5 * (fbm(P, .03, 2, seed=8) - .5), 1.7) * q * k; mm = mm - .20 * g; tone = tone + .045 * g
    back = step(118, 146, a) * step(-22, -40, y); c = np.interp(y, [-120, -45], [18.5, 13.5]); m = E(z - c, 8.5) * cord; g = E(z, 6.0) * cord; h = E(y + 60, 11) * E(z, 17); mm = mm + back * (1.25 * m - .9 * g - 1.1 * h); geo = geo + back * (1.1 * m - .5 * g - .6 * h); tone = tone + back * (.055 * g + .020 * h - .020 * m + .075 * E(z - c - 17, 9))
    return mm, geo, tone


def around(who, r, m, X, rays=72, far=190.):
    """How much light head, shoulders and collar keep away from the neck, 0 … 1 (the small occlusion of paint.py only reaches 45 mm): rays into the half room of every point of the finished neck, light from above counts more."""
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh
    from scipy.ndimage import gaussian_filter
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'blender'))
    from rider_a_round import File, joints
    f = File(f'assets/models/rider_{who}.glb'); J = f.j['nodes']; up = {c: i for i, n in enumerate(J) for c in n.get('children', [])}; i = next(k for k, n in enumerate(J) if n.get('name') == 'headCenter'); hc = np.zeros(3)
    while i is not None: hc = hc + np.array(J[i].get('translation', (0, 0, 0)), float); i = up.get(i)
    sc = rtcore_scene.EmbreeScene(); keep = [TriangleMesh(sc, X[m.tri()[0]].astype(np.float32))]
    for n in J:
        if 'mesh' in n and (n['name'] == 'Jersey' or (who == 'deniz' and n['name'] == 'Body')): keep += [TriangleMesh(sc, ((f.get(p['attributes']['POSITION'])[f.get(p['indices']).reshape(-1, 3).astype(int)].astype(float) - hc) * 1000).astype(np.float32)) for p in f.j['meshes'][n['mesh']]['primitives']]
    q, n = r.at(X), nrm(r.at(H.normals(X, m.f))); go = np.flatnonzero(q[:, 1] < 0); out = np.ones(len(q), np.float32); q, n = q[go], n[go]; g = nrm(np.cross(n, np.where(np.abs(n[:, 1:2]) < .9, [[0, 1., 0]], [[1., 0, 0]]))); f_ = np.cross(n, g); rng = np.random.default_rng(4); s, o = (q + n * .8).astype(np.float32), np.zeros(len(go))
    for i in range(rays): a, z = rng.random(len(q)) * 6.2832, (i + rng.random(len(q))) / rays; c = np.sqrt(z); d = f_ * (c * np.cos(a))[:, None] + g * (c * np.sin(a))[:, None] + n * np.sqrt(1 - z)[:, None]; t = sc.run(s, d.astype(np.float32), output=1); o += (.30 + .70 * step(-.35, .65, d[:, 1])) * np.where(t['primID'] < 0, 1, np.minimum(t['tfar'] / far, 1) ** .8) / rays
    out[go] = np.clip(o / .59, 0, 1); return gaussian_filter(r.image(out), 1.6)


def neck(who, r, h, c, hg, occlusion, m):
    """Shade and relief of the neck → colour, height, occlusion. The shade is warm and only half of what the rays say: the live light of the game adds its own."""
    import paint as Q, rider_face_glb as B
    from scipy.ndimage import gaussian_filter
    k = h.marks(); G = B.axes(h); low = Q.raster('head', 384); f = low.m.shaped(h.points); X = B.warp(who, G(f.v)); far = Q.grow(around(who, low, f, X), r.S); p = r.at(X); mm, _, tone = relief(who, p, lambda q: G(k[q])); Z, Y = r.P[:, 2], r.P[:, 1]
    w = step(7, -12, Y - np.interp(Z, [-10, 12, 30, 45, 60, 80, 100, 125], [800, 700, 676, 657, 643, 630, 620, 612])) * (1 - m['ears']); s = np.clip(1 - r.pick(far), 0, 1) * w; a = B.angle(who, p); y0 = G(k['chin_low'])[1]; u = np.interp(a, [0, 40, 75, 105, 130], [y0, y0 + 7, y0 + 30, y0 + 58, y0 + 66]) - p[:, 1]; jaw = np.exp(-(np.clip(u, 0, None) / 44) ** 1.35) * step(-15, 9, u) * step(138, 96, a) * (1 - .30 * step(40, 80, a)) * w      # darkest right under the jaw, gone two or three fingers lower
    d = np.clip(SHADE[who][0] * s + SHADE[who][1] * jaw + 1.5 * tone * w, -.05, .70)[:, None] * np.array([.88, 1.02, .98], np.float32); spot = Q.fbm(p, .07, 3, seed=len(who)) - .5
    q = (w * step(88, 62, a) * step(-112, -138, p[:, 1]))[:, None]; c = c * (1 - .75 * q) + .75 * q * r.pick(gaussian_filter(r.image(c), (r.S / 340, r.S / 340, 0))); hg = hg * (1 - .7 * q[:, 0])      # where the throat was drawn down, spots and pores would become streaks
    c = c * (1 - d) * (1 + (.10 * spot * w)[:, None] * np.array([.6, 1, 1.2], np.float32)); l = (c @ np.array([.3, .59, .11], np.float32))[:, None]; c = np.clip(l + (c - l) * (1 + .10 * s)[:, None], 0, 1); return c.astype(np.float32), hg + mm * w, np.clip(occlusion * np.maximum(1 - 1.15 * r.image(s) - .35 * r.image(jaw), .15), 0, 1)


SHADE = dict(kaan=(.92, .44), defne=(.76, .34), baran=(.86, .38), deniz=(.56, .36))           # how much of the missing light is painted, and the shade right under the jaw


def skin(who, S=2048):
    """→ dict(color, height, rough, occlusion): skin, lips, brows, the short hair that grows on the skin and the shade under the long hair."""
    import paint as Q, rider_hair as R
    w = WHO[who]; h = person(who); s = Q.skin(h, 'head', S, tone=w['tone'], seed=w['seed'], red=w['red'], lips=w['lips'], lip_color=w['lip_color'], lip_soft=w.get('lip_soft', .35), hair=w['hair'], brows=False, beard=w['beard'], scalp=0., freckles=w.get('freckles', 0.), moles=w['moles'], wrinkles=.75, blotch=.9, veins=0.)
    r = Q.raster('head', S); m, ring = r.masks(); rng = np.random.default_rng(w['seed'] + 40); c, hg, ro = Q.lin(r.pick(s['color'])).astype(np.float32), r.pick(s['height']).copy(), r.pick(s['rough']).copy(); P = r.P
    c, hg = grain(Q, r, m, c, hg, w); c, hg, ro = lids(m, ring['ring_eye'], c, hg, ro, w); c = form(who, r, h, m, c); c, ro = depth(r, m, c, ro); c, hg, dark = neck(who, r, h, c, hg, s['occlusion'], m); c, hg, ro, veil = brows(Q, r, c, hg, ro, w, rng); c, hg, ro, bare = R.paint(Q, who, r, c, hg, ro, m, rng); bare = bare * veil
    from scipy.ndimage import gaussian_filter1d
    long_ = (np.linalg.norm(r.du, axis=1) / np.maximum(np.linalg.norm(r.dv, axis=1), 1e-9))[r.t]; k = step(3.2, 6.5, long_); fine = lambda v, s: v * (1 - k.reshape((-1,) + (1,) * (v.ndim - 1))) + r.pick(gaussian_filter1d(r.image(v), s * S / 2048, axis=0)) * k.reshape((-1,) + (1,) * (v.ndim - 1)); c, hg = fine(c, 6), fine(hg, 6)      # at the back of the head a picture point is ten times wider than high: fine detail there would come out of the compression as streaks
    if who in NAPE: dark = dark * (1 - LOCKS * r.image((step(-7, 9, R.cut(who, r.P)) * step(44, 34, r.P[:, 2]) * step(690, 700, r.P[:, 1])).astype(np.float32)))      # the ends of the locks shade the scalp between them: no light flecks
    return dict(color=Q.srgb(r.image(np.clip(c, 0, 1))), height=r.image(hg), rough=np.clip(r.image(ro), .2, .95), occlusion=dark, bare=r.image(bare), raster=r)


def eye(who, S=512):
    """One picture for both eyes: a light grey-pink white that gets darker and redder towards both corners, the soft shade of the upper lid over the upper third of the ball, iris with fibres, dark at its rim and lighter below, one small highlight."""
    from paint import fbm, lin, srgb
    w = WHO[who]; n = S * 2; y, x = np.mgrid[0:n, 0:n].astype(np.float32); x, y = (x + .5) / n - .5, .5 - (y + .5) / n; r, a = np.hypot(x, y), np.arctan2(y, x); ri = float(H.eye_uv(23.6)); t = r / ri; ps = lambda B, z, o=3: fbm(np.stack([np.cos(a) * B, np.sin(a) * B, z], 2).reshape(-1, 3), 1., o, seed=w['seed'] + 7).reshape(n, n) - .5
    out, inn = lin(w['eye'][0]), lin(w['eye'][1]); fib, fine, wide = ps(9., t * .9), ps(26., t * 1.4, 2), ps(3., t * 2.); k = np.clip(step(.98, .42, t + .16 * wide), 0, 1)[..., None]; col = out * (1 - k) + inn * k; col = col * np.clip(1 + 1.15 * fib + .8 * fine, .3, 2.1)[..., None]
    col = col * (1 - .86 * step(.70, 1.0, t))[..., None] * (1 + .75 * np.clip(-(y / ri) * step(1., .3, t) + .02, -.6, 1))[..., None]; pu = step(.455, .385, t + .02 * fib)[..., None]; col = col * (1 - pu) + .003 * pu
    wh = np.broadcast_to(lin('#ad9d90'), (n, n, 3)) * (1 + .10 * ps(2., r * 6))[..., None]; side = step(.10, .27, np.abs(x) + .3 * np.abs(y))[..., None]; wh = wh * (1 - side * np.array([.48, .62, .63], np.float32)); vein = np.clip(1 - np.abs(ps(7., r * 9., 4)) / .018, 0, 1) * step(.16, .30, r); wh = wh * (1 - .20 * vein[..., None] * np.array([.2, 1, 1], np.float32))
    k = step(1.07, .92, t)[..., None]; c = wh * (1 - k) + col * k; c = c * (1 - .28 * np.exp(-((t - 1.05) / .09) ** 2))[..., None]; v = y / ri + .10 * (x / ri) ** 2; c = c * (1 - .60 * step(-.25, .62, v))[..., None] * (1 - .22 * step(-.62, -1.2, v))[..., None]
    g = np.exp(-(((x + .30 * ri) / (.115 * ri)) ** 2 + ((y - .22 * ri) / (.10 * ri)) ** 2) ** 2); c = c + .85 * g[..., None]
    return srgb(np.clip(c, 0, 1).reshape(S, 2, S, 2, 3).mean((1, 3)))


def look(who, S=1024, size=(460, 560)):
    import preview
    h = person(who); k = h.marks(); at = (k['eye_l'] + k['eye_r']) / 2 + (0, -.012, -.050); s = skin(who, S); q = lambda n, z=1: H.part(n, z).shaped(h.points); e = eye(who)
    t = [dict(mesh=q('head'), color=s['color'], rough=s['rough'], height=s['height']), dict(mesh=q('sockets'), color='#9a5a4c'), dict(mesh=q('eyes'), color=e, kind='eye', rough=.12), dict(mesh=q('mouth'), color='#6a322e'), dict(mesh=q('teeth'), color='#d8cfc0', kind='plain', rough=.25)]
    preview.sheet([[dict(things=t, yaw=y, pitch=p, at=at, span=.285) for y, p in ((0, 0), (35, 4), (90, 0))]], f'tmp/made/face_look_{who}.jpg', size=size, samples=5, light=.72)


def every(fn, names, *a):
    """One process for each rider."""
    import multiprocessing as mp
    if len(names) == 1: return fn(names[0], *a)
    c = mp.get_context('spawn'); L = [c.Process(target=fn, args=(n, *a)) for n in names]; [p.start() for p in L]; [p.join() for p in L]
    if any(p.exitcode for p in L): sys.exit(1)


if __name__ == '__main__':
    os.makedirs('tmp/made', exist_ok=True); o = dict(a.split('=') for a in sys.argv[2:] if '=' in a); what = sys.argv[1]; names = next((a for a in sys.argv[2:] if '=' not in a), 'all'); names = NAMES if names == 'all' else names.split(',')
    if what == 'look': every(look, names, int(o.get('size', 1024)))
    elif what == 'make': import rider_face_glb; every(rider_face_glb.make, names, int(o.get('size', 2048)))
    else: sys.exit('unknown: ' + what)
