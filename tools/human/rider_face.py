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
    kaan=dict(sex='m', age=24, muscle=.60, weight=.34, height=1.80, mood={'mouth-corner-puller': .36, 'closed': -.10, 'eye-slit': .09}, crook=.30,
              look=dict(mouth_angles_up=.48, head_rectangular=.30, head_oval=.30, chin_width=.05, chin_prominent=.35, chin_height=.10, cheek_bones=.40, cheek_volume=-.30, nose_scale_horiz=-.35, nose_point_width=-.25, nose_scale_vert=.05, nose_hump=.10, nose_scale_depth=-.20, eye_scale=1.35, forehead_scale_vert=-.35, eyebrows_trans_forward=-.30, mouth_scale_horiz=.20, mouth_lowerlip_volume=.10, ear_wing=-.35, ear_scale=-.10),
              tone='#d3a685', red=.90, lips=.28, lip_color='#b27563', lashline=.70, beard=.32, seed=3, moles=2, hair='#17100b', eye=('#33200f', '#6a4224'), hairline=dict(up=-9, corner=0),
              brow=([(12, 742.4), (22, 743.6), (32, 744.2), (42, 744.1), (49, 743.0), (54.5, 740.9)], [2.6, 3.8, 4.1, 3.6, 2.6, 1.2]), brow_tone=1.35),
    defne=dict(sex='f', age=22, muscle=.42, weight=.38, height=1.70, mood={'mouth-corner-puller': .35, 'closed': -.10, 'eye-slit': .09},
               look=dict(mouth_angles_up=.48, head_oval=.55, head_invertedtriangular=.30, head_scale_horiz=-.12, chin_triangle=.30, chin_width=-.40, chin_height=-.25, cheek_bones=.45, cheek_volume=.05, nose_scale_horiz=-.35, nose_scale_vert=-.20, nose_volume=-.15, nose_point_up=.20, nose_point_width=-.10, nose_scale_depth=-.55, eye_scale=1.35, eye_corner2_up=.35, eyebrows_trans_forward=-.30, mouth_upperlip_volume=.10, mouth_lowerlip_volume=.08, mouth_cupidsbow=.25, mouth_scale_horiz=.12, mouth_trans_forward=-.25, forehead_scale_vert=-.35, ear_scale=-.40, ear_wing=-.45, neck_scale_horiz=-.15),
               tone='#e0b097', red=1.05, lips=.50, lip_color='#b9766a', lip_soft=1., beard=0., seed=5, moles=1, freckles=.90, hair='#3b2417', eye=('#2e2212', '#70502a'), lashline=1.0, hairline=dict(up=-13, corner=1.5, wild=5.),
               brow=([(13.5, 744.8), (22, 745.9), (32, 746.6), (42, 746.4), (49, 745.0), (55, 742.2)], [1.5, 2.4, 2.6, 2.2, 1.6, .7]), brow_tone=1.55, brow_many=1.35, brow_base=.62),
    baran=dict(sex='m', age=31, muscle=.72, weight=.62, height=1.90, mood={'mouth-corner-puller': .37, 'closed': -.08, 'eye-slit': .09},
               look=dict(mouth_angles_up=.48, head_square=.45, head_scale_horiz=.20, head_fat=.15, chin_width=.50, chin_prominent=.10, cheek_volume=.30, cheek_bones=.10, nose_scale_horiz=.20, nose_volume=.25, nose_hump=.35, nose_scale_vert=.15, eye_scale=.90, eye_trans_out=.10, eyebrows_trans_forward=-.20, mouth_scale_horiz=.30, mouth_lowerlip_volume=.20, ear_scale=.20, neck_scale_horiz=.30),
               tone='#c28e69', red=1.10, lips=.36, lip_color='#ab6e5a', lashline=.65, beard=.10, seed=7, moles=1, hair='#2a1a11', eye=('#33200f', '#62401f'), hairline=dict(up=0, corner=5),
               brow=([(11.5, 742.0), (21, 743.1), (31, 743.7), (41, 743.6), (50, 742.1), (56, 739.7)], [3.2, 4.6, 4.8, 4.2, 3.1, 1.5]), brow_tone=1.2),
    deniz=dict(sex='m', age=19, muscle=.40, weight=.30, height=1.66, mood={'mouth-corner-puller': .34, 'closed': -.10, 'eye-slit': .09},
               look=dict(mouth_angles_up=.48, head_diamond=.35, head_oval=.30, head_invertedtriangular=.40, chin_width=-.35, chin_triangle=.20, chin_prominent=.10, cheek_bones=.60, cheek_volume=.05, nose_scale_horiz=-.05, nose_scale_vert=-.10, nose_point_up=.20, nose_volume=.05, nose_scale_depth=-.30, eye_scale=1.4, eye_trans_out=.20, eye_corner2_up=.10, eyebrows_trans_forward=-.30, mouth_scale_horiz=.15, mouth_lowerlip_volume=.40, mouth_upperlip_volume=.20, ear_wing=.35, ear_scale=.05),
               tone='#b98c66', red=.80, lips=.30, lip_color='#a0684f', lashline=.70, beard=.10, seed=9, moles=2, hair='#2b1a0f', eye=('#272c24', '#5f6446'), hairline=dict(up=-13, corner=-3),
               brow=([(12.5, 743.0), (21, 744.3), (31, 745.0), (41, 744.9), (48, 743.7), (54, 741.5)], [2.2, 3.3, 3.5, 3.0, 2.1, 1.0]), brow_tone=1.4),
)
NAMES = list(WHO)


def person(who):
    w = WHO[who]; h = H.Human(w['sex'], w['age'], muscle=w['muscle'], weight=w['weight'], height=w['height'], origin=dict(caucasian=1.), look=w['look'], mood=w['mood'])
    if w.get('crook'): h.points = h.points + (h.shapes(**{'mouth-corner-puller': w['crook'] * .75}) - h.shapes()) * step(-6, 14, h.points[:, :1] * 1000)      # he smiles more with one side
    return h


def curve(pts, half, n=160):
    """Middle line of a brow → points, share of the length, half width, direction."""
    p = np.array(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, 1, n); q = np.stack([PchipInterpolator(s / s[-1], p[:, i])(t) for i in (0, 1)], 1); g = np.gradient(q, axis=0); return q, t, PchipInterpolator(s / s[-1], half)(t), g / np.linalg.norm(g, axis=1, keepdims=True)


def brows(Q, r, c, hg, ro, w, rng):
    """Brows of single hairs: they stand up near the nose, then lie down along the line; soft at the root, no drawn tail."""
    q, t, th, g = curve(*w['brow']); P = r.P; hc = np.clip(Q.lin(w['hair']) * w['brow_tone'], 0, .3); ax = np.stack([np.abs(P[:, 0]), P[:, 1]], 1); i = np.nonzero((P[:, 2] > 90) & (P[:, 1] > 725) & (P[:, 1] < 765) & (ax[:, 0] < 70))[0]; d, j = cKDTree(q).query(ax[i])
    s = step(1.35, .0, d / th[j]) * step(.0, .38, t[j]) * step(1.0, .66, t[j]) * .44 * w.get('brow_base', 1.); c[i] = c[i] * (1 - s[:, None]) + (c[i] * .30 + hc * .55) * s[:, None]
    nn = np.stack([-g[:, 1], g[:, 0]], 1); n = int(980 * w.get('brow_many', 1.) * (.45 + .13 * max(w['brow'][1])))
    for side in (1, -1):
        u = np.clip(rng.beta(1.12, 1.15, n), 0, .995); o = np.clip(rng.normal(0, .47, n), -1, 1); k = (u * (len(t) - 1)).astype(int); a = q[k] + nn[k] * (o * th[k])[:, None] + rng.normal(0, .25, (n, 2)); z = K.surface_z(np.clip(a[:, 0], 0, 60), a[:, 1]) if False else 141 - .012 * a[:, 0] ** 2 + 4
        ang = np.radians(np.interp(u, [0, .08, .22, .45, .75, 1], [78, 62, 36, 17, 6, -4]) - o * np.interp(u, [0, .25, 1], [4, 20, 26]) + rng.normal(0, 7, n)); d2 = g[k] * np.cos(ang)[:, None] + nn[k] * np.sin(ang)[:, None]; first = np.stack([side * d2[:, 0], d2[:, 1], np.zeros(n)], 1); lay = np.array([side * .97, -.10, 0]); state = [first]
        def way(x, N): e = state[0]; state[0] = nrm(e * .80 + lay * .20); return e
        L = rng.uniform(5.0, 8.4, n) * np.interp(u, [0, .12, .7, 1], [.72, 1, .92, .66]); a3 = np.stack([side * a[:, 0], a[:, 1], z], 1); a3 = Q.locate(r.k)(a3, 16)[0]; op = np.interp(u, [0, .10, .28, .80, 1], [.40, .64, .88, .85, .5]) * rng.uniform(.7, 1.05, n)
        cov, v, hh = Q.strokes(r, a3, way, L, rng.uniform(.15, .24, n), np.clip(op, 0, 1), rng.uniform(.6, 1.8, n), 5, stiff=.25); col = np.clip(hc[None] * v[:, None], 0, .75); c = Q._over(c, cov, col); hg = hg + hh * .34; ro = ro * (1 - .35 * cov) + .62 * .35 * cov
    return c, hg, ro


LOCKS = .3
NAPE = dict(kaan=([-45, -8, 8, 18, 26, 31, 34], [684, 685, 689, 698, 709, 721, 738]), baran=([-45, -8, 8, 18, 26, 31, 34], [671, 672, 676, 687, 703, 719, 738]))      # clean line at the nape and up behind the ear: mm back, mm up


def ear_mm(P):
    """Millimetres to the root of the ear."""
    from paint import raster
    from scipy.spatial import cKDTree
    r = raster('head', 512)
    if not hasattr(r, '_ears'): r._ears = cKDTree(r.P[r.masks()[0]['ears'] > .6])
    return r._ears.query(P)[0]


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
    d = .32 * G(31, 739, 17, 4.0) + .34 * G(16, 731, 5.5, 8) + .10 * G(33, 713.5, 15, 3.5) + .24 * line((12.5, 717), (20, 692), 3.6) + .20 * G(21, 688.5, 3, 5.5) + .13 * line((24, 685), (31, 665), 3.2) + .32 * G(0, 643.5, 15, 3.4) + .26 * G(27, 659, 4.5, 3.6) + .12 * G(54, 678, 11, 17) + .08 * G(63, 760, 9, 16)
    d = d + .12 * step(60, 78, X) * step(640, 660, Y) * (1 - m['ears'])
    g = .08 * np.exp(-(X / 4.2) ** 2) * step(700, 712, Y) * step(742, 728, Y) * step(126, 140, Z) + .08 * G(46, 706, 12, 7) + .06 * G(0, 778, 26, 12) + .06 * G(0, 629, 9, 6) + .07 * G(0, 693, 5, 5)
    d = np.clip(d, 0, .6)[:, None] * np.array([.78, .98, 1.05], np.float32); c = c * (1 - np.clip(d, 0, .65)) * (1 + g)[:, None]; l = (c @ np.array([.3, .59, .11], np.float32))[:, None]; c = np.clip(l + (c - l) * 1.16, 0, 1)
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
    w = step(7, -12, Y - np.interp(Z, [-10, 12, 30, 45, 60, 80, 100, 125], [800, 700, 676, 657, 643, 630, 620, 612])) * (1 - m['ears']); s = np.clip(1 - r.pick(far), 0, 1) * w; a = B.angle(who, p); y0 = G(k['chin_low'])[1]; u = np.interp(a, [0, 40, 75, 105, 130], [y0, y0 + 7, y0 + 30, y0 + 58, y0 + 66]) - p[:, 1]; jaw = np.exp(-(np.clip(u, 0, None) / 36) ** 1.35) * step(-15, 9, u) * step(138, 96, a) * (1 - .30 * step(40, 80, a)) * w      # darkest right under the jaw, gone two or three fingers lower
    d = np.clip(SHADE[who][0] * s + SHADE[who][1] * jaw + tone * w, -.05, .68)[:, None] * np.array([.88, 1.02, .98], np.float32); spot = Q.fbm(p, .07, 3, seed=len(who)) - .5
    q = (w * step(88, 62, a) * step(-112, -138, p[:, 1]))[:, None]; c = c * (1 - .75 * q) + .75 * q * r.pick(gaussian_filter(r.image(c), (r.S / 340, r.S / 340, 0))); hg = hg * (1 - .7 * q[:, 0])      # where the throat was drawn down, spots and pores would become streaks
    c = c * (1 - d) * (1 + (.10 * spot * w)[:, None] * np.array([.6, 1, 1.2], np.float32)); l = (c @ np.array([.3, .59, .11], np.float32))[:, None]; c = np.clip(l + (c - l) * (1 + .10 * s)[:, None], 0, 1); return c.astype(np.float32), hg + mm * w, np.clip(occlusion * np.maximum(1 - 1.15 * r.image(s) - .35 * r.image(jaw), .15), 0, 1)


SHADE = dict(kaan=(.80, .32), defne=(.64, .24), baran=(.74, .24), deniz=(.48, .28))           # how much of the missing light is painted, and the shade right under the jaw


def skin(who, S=2048):
    """→ dict(color, height, rough, occlusion): skin, lips, brows, the short hair that grows on the skin and the shade under the long hair."""
    import paint as Q, rider_hair as R
    w = WHO[who]; h = person(who); s = Q.skin(h, 'head', S, tone=w['tone'], seed=w['seed'], red=w['red'], lips=w['lips'], lip_color=w['lip_color'], lip_soft=w.get('lip_soft', .35), hair=w['hair'], brows=False, beard=w['beard'], scalp=0., freckles=w.get('freckles', 0.), moles=w['moles'], wrinkles=.75, blotch=.9, veins=0.)
    r = Q.raster('head', S); m, ring = r.masks(); rng = np.random.default_rng(w['seed'] + 40); c, hg, ro = Q.lin(r.pick(s['color'])).astype(np.float32), r.pick(s['height']).copy(), r.pick(s['rough']).copy(); P = r.P
    q = m['lid_edge'] * .55; pale = Q.lin(w['tone']) * np.array([.80, .62, .56], np.float32); c = c * (1 - q[:, None]) + pale * q[:, None]                       # the edge of the lids: a little darker and warmer than the skin, not red
    if w.get('lashline'): q = w['lashline'] * m['lash_line'] * m['lid_up']; c = c * (1 - q[:, None] * np.array([.75, .80, .82], np.float32))
    c, ro = depth(r, m, c, ro); c, hg, dark = neck(who, r, h, c, hg, s['occlusion'], m); c, hg, ro = brows(Q, r, c, hg, ro, w, rng); c, hg, ro = R.paint(Q, who, r, c, hg, ro, m, rng)
    from scipy.ndimage import gaussian_filter1d
    long_ = (np.linalg.norm(r.du, axis=1) / np.maximum(np.linalg.norm(r.dv, axis=1), 1e-9))[r.t]; k = step(3.2, 6.5, long_); fine = lambda v, s: v * (1 - k.reshape((-1,) + (1,) * (v.ndim - 1))) + r.pick(gaussian_filter1d(r.image(v), s * S / 2048, axis=0)) * k.reshape((-1,) + (1,) * (v.ndim - 1)); c, hg = fine(c, 6), fine(hg, 6)      # at the back of the head a picture point is ten times wider than high: fine detail there would come out of the compression as streaks
    if who in NAPE: dark = dark * (1 - LOCKS * r.image((step(-7, 9, R.cut(who, r.P)) * step(44, 34, r.P[:, 2]) * step(690, 700, r.P[:, 1])).astype(np.float32)))      # the ends of the locks shade the scalp between them: no light flecks
    return dict(color=Q.srgb(r.image(np.clip(c, 0, 1))), height=r.image(hg), rough=np.clip(r.image(ro), .2, .95), occlusion=dark, raster=r)


def eye(who, S=512):
    """One picture for both eyes: a warm white that gets darker towards the corners and under the upper lid, iris with fibres, dark ring and more light in its lower half."""
    from paint import fbm, lin, srgb
    w = WHO[who]; n = S * 2; y, x = np.mgrid[0:n, 0:n].astype(np.float32); x, y = (x + .5) / n - .5, .5 - (y + .5) / n; r, a = np.hypot(x, y), np.arctan2(y, x); ri = float(H.eye_uv(23.6)); t = r / ri; ps = lambda B, z, o=3: fbm(np.stack([np.cos(a) * B, np.sin(a) * B, z], 2).reshape(-1, 3), 1., o, seed=w['seed'] + 7).reshape(n, n) - .5
    out, inn = lin(w['eye'][0]), lin(w['eye'][1]); fib, fine, wide = ps(9., t * .9), ps(26., t * 1.4, 2), ps(3., t * 2.); k = np.clip(step(1.02, .40, t + .16 * wide), 0, 1)[..., None]; col = out * (1 - k) + inn * k; col = col * np.clip(1 + 1.25 * fib + .9 * fine, .25, 2.2)[..., None]
    col = col * (1 - .72 * step(.80, 1.0, t))[..., None] * (1 + .55 * np.clip(-(y / ri) * step(1., .3, t) + .10, -.55, 1))[..., None]; pu = step(.445, .375, t + .02 * fib)[..., None]; col = col * (1 - pu) + .004 * pu
    wh = np.broadcast_to(lin('#cdc3ba'), (n, n, 3)) * (1 + .10 * ps(2., r * 6))[..., None]; side = step(.15, .40, r)[..., None]; wh = wh * (1 - side * np.array([.14, .36, .36], np.float32)); vein = np.clip(1 - np.abs(ps(7., r * 9., 4)) / .018, 0, 1) * step(.17, .34, r); wh = wh * (1 - .22 * vein[..., None] * np.array([.2, 1, 1], np.float32))
    k = step(1.06, .95, t)[..., None]; c = wh * (1 - k) + col * k; c = c * (1 - .30 * np.exp(-((t - 1.03) / .07) ** 2))[..., None]; lid = 1 - .62 * step(.045, .165, y) - .10 * step(-.05, .07, y); c = c * lid[..., None] * (1 - .25 * step(-.10, -.20, y))[..., None] * (1 - .30 * step(.17, .30, np.abs(x)))[..., None]
    g = np.exp(-(((x + .30 * ri) / (.17 * ri)) ** 2 + ((y - .30 * ri) / (.15 * ri)) ** 2) ** 2); c = c + 1.0 * g[..., None] + (.035 * np.exp(-(((x - .28 * ri) / (.34 * ri)) ** 2 + ((y + .46 * ri) / (.18 * ri)) ** 2)))[..., None]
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
