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
               tone='#e0b097', red=1.05, lips=.62, lip_color='#bd6a62', beard=0., seed=5, moles=1, freckles=.90, hair='#3b2417', eye=('#2e2212', '#70502a'), lashline=1.0, hairline=dict(up=-6, corner=-1),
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
    calm = 1 - .65 * step(46, 34, Z) * (who in NAPE); e = e + ((fbm(P, .16, 3, seed=s + 95) - .5) * 9 + (fbm(P, .55, 2, seed=s + 96) - .5) * 5) * calm
    e = np.maximum(e, np.minimum(ear_mm(P) - 4, np.minimum((Y - (712 if who in NAPE else 682)) * .8, np.interp(Y, [684, 698, 712, 735, 739], [16, 27, 36, 44, 64]) - Z)))                # close above and behind the ear, no bare ring
    return np.where(Z < 34, np.minimum(e, (Y - np.interp(Z, *NAPE[who])) * .9), e) if who in NAPE else e


def depth(r, m, c, ro):
    """What soft light leaves on a face, so that it does not look flat under the lamps of the workshop: darker and redder in the hollows (sockets, beside the nose, corners of the mouth, under lip, chin and jaw),
    lighter on bridge, cheek bones, forehead and chin; fuller colour; gloss where skin is oily (nose, forehead, lower lip)."""
    P = r.P; X, Y, Z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; f = step(60, 90, Z); G = lambda x, y, sx, sy: np.exp(-((X - x) / sx) ** 2 - ((Y - y) / sy) ** 2) * f
    def line(a, b, s): a, b = np.array(a, float), np.array(b, float); q = np.stack([X, Y], 1) - a; e = b - a; t = np.clip((q @ e) / (e @ e), 0, 1); return np.exp(-(((q - t[:, None] * e) ** 2).sum(1)) / s ** 2) * f
    d = .32 * G(31, 739, 17, 4.0) + .34 * G(16, 731, 5.5, 8) + .10 * G(33, 713.5, 15, 3.5) + .24 * line((12.5, 717), (20, 692), 3.6) + .20 * G(21, 688.5, 3, 5.5) + .13 * line((24, 685), (31, 665), 3.2) + .32 * G(0, 643.5, 15, 3.4) + .26 * G(27, 659, 4.5, 3.6) + .12 * G(54, 678, 11, 17) + .08 * G(63, 760, 9, 16)
    d = d + .40 * step(-.30, -.86, r.N[:, 1]) * step(20, 50, Z) * step(642, 626, Y) + .16 * step(628, 600, Y) * step(-30, 20, Z) + .12 * step(60, 78, X) * step(640, 660, Y) * (1 - m['ears'])
    g = .08 * np.exp(-(X / 4.2) ** 2) * step(700, 712, Y) * step(742, 728, Y) * step(126, 140, Z) + .08 * G(46, 706, 12, 7) + .06 * G(0, 778, 26, 12) + .06 * G(0, 629, 9, 6) + .07 * G(0, 693, 5, 5)
    d = np.clip(d, 0, .6)[:, None] * np.array([.78, .98, 1.05], np.float32); c = c * (1 - np.clip(d, 0, .65)) * (1 + g)[:, None]; l = (c @ np.array([.3, .59, .11], np.float32))[:, None]; c = np.clip(l + (c - l) * 1.16, 0, 1)
    oil = np.clip(np.exp(-(X / 11) ** 2) * step(684, 692, Y) * step(738, 722, Y) * step(118, 134, Z) + .75 * G(0, 776, 30, 15) + .4 * G(46, 706, 12, 7) + .5 * G(0, 629, 10, 7) + 1.1 * m['lips'] * step(664, 656, Y), 0, 1); return c.astype(np.float32), ro - .15 * oil


def skin(who, S=2048):
    """→ dict(color, height, rough, occlusion): skin, lips, brows, the short hair that grows on the skin and the shade under the long hair."""
    import paint as Q, rider_hair as R
    w = WHO[who]; h = person(who); s = Q.skin(h, 'head', S, tone=w['tone'], seed=w['seed'], red=w['red'], lips=w['lips'], lip_color=w['lip_color'], hair=w['hair'], brows=False, beard=w['beard'], scalp=0., freckles=w.get('freckles', 0.), moles=w['moles'], wrinkles=.75, blotch=.9, veins=0.)
    r = Q.raster('head', S); m, ring = r.masks(); rng = np.random.default_rng(w['seed'] + 40); c, hg, ro = Q.lin(r.pick(s['color'])).astype(np.float32), r.pick(s['height']).copy(), r.pick(s['rough']).copy(); P = r.P
    q = m['lid_edge'] * .55; pale = Q.lin(w['tone']) * np.array([.80, .62, .56], np.float32); c = c * (1 - q[:, None]) + pale * q[:, None]                       # the edge of the lids: a little darker and warmer than the skin, not red
    if w.get('lashline'): q = w['lashline'] * m['lash_line'] * m['lid_up']; c = c * (1 - q[:, None] * np.array([.75, .80, .82], np.float32))
    c, ro = depth(r, m, c, ro); c, hg, ro = brows(Q, r, c, hg, ro, w, rng); c, hg, ro = R.paint(Q, who, r, c, hg, ro, m, rng)
    return dict(color=Q.srgb(r.image(np.clip(c, 0, 1))), height=r.image(hg), rough=np.clip(r.image(ro), .2, .95), occlusion=s['occlusion'], raster=r)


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
