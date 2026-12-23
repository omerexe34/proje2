"""Posed hands, head and jaw. Fingers turn about their real joints (joint helpers of the source) with the source's bone weights; afterwards the skin is relaxed so that bent joints keep their volume.

    h.mesh('hand_l', 2, pose=dict(hand_l='grip'))                         # open, relaxed, point, grip (round a bar of 32 mm), fist, pinch, thumb_up, wave, hold (a stick of 24 mm)
    h.mesh('eyes', 1, pose=dict(eyes=(10, -5)))                            # looks 10 degrees to the person's left and 5 up
    h.posed(hand_r=dict(fingers=[(20, 30, 15)] * 4, spread=(-6, -1, 4, 9), thumb=(20, 10, 15), wrist=(10, 0)), head=dict(turn=25, nod=-10, tilt=5))
fingers: index, middle, ring, little = (knuckle, middle, end joint) in degrees, 0 = stretched, 90 = right angle; spread: sideways, + = towards the little finger;
thumb = (across the palm, towards the palm at the root, middle joint, end joint); wrist = (bend towards the palm, towards the little finger)."""
import math
import numpy as np
import human as H
from human import nrm, rot, V3

HANDS = dict(
    open=dict(fingers=[(4, 4, 2), (3, 4, 2), (4, 5, 3), (6, 6, 4)], spread=(-7, -1, 6, 14), thumb=(-6, -4, 4, 2)),
    wave=dict(fingers=[(2, 5, 3), (2, 5, 3), (3, 6, 4), (5, 8, 5)], spread=(-10, -2, 8, 19), thumb=(-16, -8, 3, 0)),
    relaxed=dict(fingers=[(18, 24, 12), (24, 28, 14), (28, 31, 16), (32, 33, 17)], spread=(-3, 0, 3, 7), thumb=(6, 8, 12, 12)),
    point=dict(fingers=[(3, 5, 3), (68, 88, 42), (72, 90, 45), (74, 88, 45)], spread=(-2, 0, 1, 3), thumb='middle'),
    fist=dict(fingers=[(76, 98, 58), (80, 100, 60), (82, 99, 60), (84, 95, 58)], spread=(-1, 0, 1, 2), thumb='index+middle'),
    thumb_up=dict(fingers=[(76, 98, 58), (80, 100, 60), (82, 99, 60), (84, 95, 58)], spread=(-1, 0, 1, 2), thumb=(-20, -16, -2, -8)),
    pinch=dict(fingers=[(46, 42, 22), (40, 38, 20), (34, 34, 18), (30, 30, 16)], spread=(0, 0, 2, 5), thumb=(32, 20, 18, 14)))


class Hand:
    """Axes of one hand in the rest pose: `x` along the hand to the fingers, `y` towards the little finger, `z` out of the back of the hand; origin = wrist joint."""
    def __init__(s, h, side, p):
        s.h, s.side, s.p = h, side, p; j = lambda q: h.joint(f'{side}-{q}', p); s.J = {(f, k): j(f'finger-{f}-{k}') for f in range(1, 6) for k in range(1, 5)}; s.w = j('hand'); s.elbow = j('elbow'); mid = (s.J[2, 1] + s.J[3, 1] + s.J[4, 1] + s.J[5, 1]) / 4
        s.x = nrm(mid - s.w); y = s.J[5, 1] - s.J[2, 1]; s.y = nrm(y - (y @ s.x) * s.x); s.z = np.cross(s.x, s.y) * (1 if side == 'l' else -1); s.sg = 1 if side == 'l' else -1; back = s.J[3, 1] - s.w
        # +z must be the back of the hand: fingers of the source are bent a little towards the palm
        c = sum(((s.J[f, 4] - s.J[f, 1]) @ s.z) for f in range(2, 6)); s.flip = c > 0
        if s.flip: s.z = -s.z
        s.R0 = np.stack([s.x, s.y, s.z], 1); s.t = .5 * np.linalg.norm(h.joint(f'{side}-finger-3-1', p) - s.w)
    def local(s, q): return (np.asarray(q) - s.w) @ s.R0
    def bend_axis(s, d):
        """Axis about which a finger with direction d bends towards the palm (right hand rule)."""
        a = np.cross(d, s.z) if True else 0; return nrm(a) * 1.
    def rest(s, f):
        """Rest angles of a finger: sideways, and the three bends."""
        q = [s.J[f, k] for k in range(1, 5)]; d = [nrm(q[i + 1] - q[i]) for i in range(3)]; side = math.degrees(math.atan2(d[0] @ s.y, d[0] @ s.x)); lat = nrm(np.cross(s.z, nrm(d[0] - (d[0] @ s.z) * s.z))); up = [math.degrees(math.atan2(-(e @ s.z), e @ nrm(d[0] - (d[0] @ s.z) * s.z))) for e in d]; return side, [up[0], up[1] - up[0], up[2] - up[1]]


def _chain(s, spec, W, P):
    """Applies angles to a hand → points."""
    d = H.data(); L = 'L' if s.side == 'l' else 'R'; b = lambda k: d['bid'][f'{k}.{L}']; T = {}; out = P.copy(); acc = np.zeros_like(P); tot = np.zeros(len(P))
    def turn(M, axis, deg, at): R = rot(axis, deg); return R @ M[0], R @ (M[1] - at) + at
    I = (np.eye(3), np.zeros(3)); act = lambda M, q: M[0] @ q + M[1]; move = {}
    fold = spec.get('palm', 0.)
    for f in range(2, 6):
        side0, r = s.rest(f); a = spec['fingers'][f - 2]; sp = spec['spread'][f - 2]; M = I; q = [s.J[f, k] for k in range(1, 5)]
        if fold and f >= 4: ax = s.x; M = turn(M, ax, fold * (f - 3) * .5 * (1 if np.cross(s.x, s.y) @ s.z > 0 else -1) * -1, s.w)                       # the little finger side closes towards the palm
        zf = M[0] @ s.z; at = act(M, q[0]); dirz = np.cross(s.x, s.y); sgn = 1 if dirz @ s.z > 0 else -1; k = 1 - min(max(a[0], 0) / 80, 1) * .75; M = turn(M, s.z, sgn * (sp - side0) * k, at)
        for i in range(3):
            at = act(M, q[i]); dr = nrm(act(M, q[i + 1]) - at); flat = nrm(dr - (dr @ s.z) * s.z) if i == 0 and abs(dr @ s.z) < .95 else dr
            if i == 0: lat = nrm(np.cross(flat, s.z))
            # bending: from the outside of the hand towards the palm: turn about lat so that dr goes towards -z
            t = np.cross(lat, dr); sg = 1 if t @ -s.z > 0 or (abs(t @ s.z) < 1e-6) else -1
            if i == 0: sg0 = 1 if np.cross(lat, flat) @ s.z < 0 else -1
            M = turn(M, lat, sg0 * (a[i] - r[i]), at); move[f, i] = M
    # thumb: root (saddle joint), middle, end
    q = [s.J[1, k] for k in range(1, 5)]; th = spec['thumb']; M = I; d0 = nrm(q[1] - q[0]); cr = 1 if np.cross(s.x, s.y) @ s.z > 0 else -1; g3 = isinstance(th, (str, dict)); th = (0, 0, 0, 0) if g3 else th; M = turn(M, s.x, cr * th[0], q[0]); at = q[0]; M = turn(M, s.z, cr * th[1] * .55, at); M = turn(M, s.y, cr * th[1] * .55, at); M = turn(M, nrm(act(M, q[1]) - act(M, q[0])), cr * spec.get('roll', th[0] * .55), act(M, q[0])); move[1, 0] = M
    nail = _thumb_nail(s)
    if g3: M, th = _thumb_ik(s, spec['thumb'], move, nail, spec); move[1, 0] = M
    for i in (1, 2):
        at = act(M, q[i]); dr = nrm(act(M, q[i + 1]) - at); n = nrm(M[0] @ nail); lat = nrm(np.cross(dr, n)); g = 1 if np.cross(lat, dr) @ n < 0 else -1; M = turn(M, lat, g * th[i + 1], at); move[1, i] = M
    for f in range(1, 6):
        for i in range(3):
            w = W[:, b(f'finger{f}-{i + 1}')]; k = w > 0; R, t = move[f, i]; acc[k] += w[k, None] * (P[k] @ R.T + t); tot += w
    out = acc + (1 - tot)[:, None] * P; return out, move, tot


def _thumb_ik(s, goal, move, nail, spec):
    """The thumb lies over a finger ('index', 'middle', 'index+middle') with its inside, or its tip goes to a point (dict(tip=, out=)); round a bar (spec['bar'] = middle, direction, radius) it keeps clear of it."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    q = [s.J[1, k] for k in range(1, 5)]; act = lambda M, x: M[0] @ x + M[1]; k = np.linalg.norm(s.J[3, 1] - s.w) / .0966; rt, rf = .0105 * k, .0082 * k; bar = spec.get('bar'); segs = []; knee = None; rt *= .70 if bar is None and isinstance(goal, str) and '+' in goal else 1          # (in a fist it is pressed flat on the fingers)
    for f in range(2, 6):
        a = [act(move[f, 0], s.J[f, 1])] + [act(move[f, i], s.J[f, i + 2]) for i in range(3)]; segs += [(a[i], a[i + 1]) for i in range(3)]
    if isinstance(goal, dict): tip, out = np.asarray(goal['tip'], float), nrm(np.asarray(goal['out'], float))
    else:
        fs = [dict(index=2, middle=3, ring=4)[g] for g in goal.split('+')]; pts, o = [], []
        for f in fs:
            i = 2 if bar is not None else 1; a, b = act(move[f, i], s.J[f, i + 1]), act(move[f, i], s.J[f, i + 2]); m = a + (b - a) * (.45 if bar is not None else .5); c = bar[0] + bar[1] * ((m - bar[0]) @ bar[1]) if bar is not None else (act(move[f, 0], s.J[f, 1]) + act(move[f, 0], s.J[f, 2])) / 2; u = m - c; ax = nrm(b - a); u = nrm(u - (u @ ax) * ax); pts.append(m + u * (rf + rt * .75)); o.append(u)
        tip, out = np.mean(pts, 0), nrm(np.mean(o, 0))
        if bar is None and len(fs) > 1: tip, knee = pts[-1] + (pts[0] - pts[-1]) * .15, pts[0]                 # a fist: the thumb crosses the first finger with its joint and ends under the next
    lat0 = lambda M, i: nrm(np.cross(nrm(act(M, q[i + 1]) - act(M, q[i])), nrm(M[0] @ nail)))
    def chain(x):
        R = Rotation.from_rotvec(s.R0 @ x[:3]).as_matrix(); M = (R, q[0] - R @ q[0]); Ms = [M]
        for i in (1, 2):
            at = act(M, q[i]); dr = nrm(act(M, q[i + 1]) - at); n = nrm(M[0] @ nail); lat = nrm(np.cross(dr, n)); g = 1 if np.cross(lat, dr) @ n < 0 else -1; T = rot(lat, g * x[2 + i] * 57.3); M = (T @ M[0], T @ (M[1] - at) + at); Ms.append(M)
        return Ms
    def gap(a, b, c, d):                                                       # distance of two short lines, by samples
        t = np.linspace(0, 1, 5); A = a + (b - a) * t[:, None]; B = c + (d - c) * t[:, None]; return np.sqrt(((A[:, None] - B[None]) ** 2).sum(2).min())
    def res(x):
        Ms = chain(x); p = [q[0], act(Ms[0], q[1]), act(Ms[1], q[2]), act(Ms[2], q[3])]; pad = p[3] + (p[2] - p[3]) * .25; e = [*((pad - tip) * 260), *(np.cross(nrm(Ms[2][0] @ nail), out) * .9), (1 - nrm(Ms[2][0] @ nail) @ out) * .9, *(x[:3] * .28), (x[3] - .35) * .35, (x[4] - .45) * .35]
        if knee is not None: e[3:7] = [v * .35 for v in e[3:7]]; e += [*((p[2] - knee) * 90)]
        for a, b in ((p[1], p[2]), (p[2], p[3])):
            for c, d in segs[:9]: e.append(max(rt + rf - gap(a, b, c, d), 0) * 420)
            if bar is not None:
                t = np.linspace(.1, 1, 5)[:, None]; w = a + (b - a) * t - bar[0]; w = w - (w @ bar[1])[:, None] * bar[1]; g = np.linalg.norm(w, axis=1) - bar[2] - rt; e += [*(np.minimum(g, 0) * 500), *(np.maximum(g, 0) * 25)]
        return np.array(e)
    best = None; cr = 1 if np.cross(s.x, s.y) @ s.z > 0 else -1
    for g0 in ((cr * .7, -cr * .1, cr * .3), (cr * 1.1, cr * .2, cr * .5), (cr * .4, -cr * .5, cr * .2), *([] if knee is None else [(cr * .9, cr * .6, cr * 1.0), (cr * .3, cr * .5, -cr * .4), (-cr * .3, cr * .4, cr * .3)])):
        o = least_squares(res, [*g0, .5, .6], bounds=([-1.6] * 3 + [-.1, -.15], [1.6] * 3 + [1.05, 1.25]), max_nfev=120)
        if best is None or o.cost < best.cost: best = o
    x = best.x; return chain(x)[0], (0, 0, x[3] * 57.3, x[4] * 57.3)


def _thumb_nail(s):
    """Direction the thumb nail looks to: away from the palm and from the fingers."""
    q = [s.J[1, k] for k in range(1, 5)]; d = nrm(q[3] - q[1]); m = np.nonzero(H.data()['mask'][H.data()['mask_names'].tolist().index('fingernails')] > 128)[0]; c = s.p[m]; near = m[np.linalg.norm(c - q[3], axis=1) < .02]
    n = (s.p[near].mean(0) - (q[2] + q[3]) / 2) if len(near) else s.z; return nrm(n - (n @ d) * d)


def _relax(P0, P1, tot, turns=10, back=1.):
    """Delta mush: smooths the moved skin and puts the details of the rest pose back in the turned frames."""
    d = H.data(); F = d['F'][d['part'] == 0]; near = np.zeros(len(P0), bool); near[F[(tot[F] > .001).any(1)].ravel()] = True; f = F[near[F].all(1)]; vi, g = np.unique(f, return_inverse=True); g = g.reshape(-1, 4); a, b = P0[vi], P1[vi]; from scipy.sparse import coo_matrix
    e = np.concatenate([g[:, [i, (i + 1) % 4]] for i in range(4)]); e = np.unique(np.sort(e, 1), axis=0); n = len(vi); L = coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(n, n)).tocsr(); L = coo_matrix((1 / np.maximum(np.asarray(L.sum(1)).ravel(), 1), (np.arange(n), np.arange(n))), shape=(n, n)) @ L; edge = np.ones(n); _, _, c = H._edges(g); u = H._edges(g)[0][c == 1]; edge[u.ravel()] = 0; k = edge[:, None]
    def smooth(x):
        for _ in range(turns): x = x + (L @ x - x) * .6 * k
        return x
    def frame(x): n = H.normals(x, g); t = np.zeros_like(x); q = g; np.add.at(t, q[:, 0], x[q[:, 1]] - x[q[:, 0]]); np.add.at(t, q[:, 1], x[q[:, 1]] - x[q[:, 0]]); np.add.at(t, q[:, 2], x[q[:, 2]] - x[q[:, 3]]); np.add.at(t, q[:, 3], x[q[:, 2]] - x[q[:, 3]]); t = nrm(t - (t * n).sum(1, keepdims=True) * n); return np.stack([t, np.cross(n, t), n], 2)
    sa, sb = smooth(a), smooth(b); A, B = frame(sa), frame(sb); dl = np.einsum('nji,nj->ni', A, a - sa); out = P1.copy(); out[vi] = sb + np.einsum('nij,nj->ni', B, dl) * back; return out


def grip(h, side, bar=.032, gap=.0, p=None, thumb=None):
    """Finger angles with which a hand closes round a bar: every finger bone bends until the skin of its inside touches. → spec, middle of the bar, its direction (both in the axes of the person, rest pose)"""
    p = h.points if p is None else p; s = Hand(h, side, p); R = bar / 2 + gap; k = np.linalg.norm(s.J[3, 1] - s.w) / .0966; thick = [.0100 * k, .0088 * k, .0078 * k, .0070 * k]; L = lambda q: s.local(q)
    j2, j5 = L(s.J[2, 1]), L(s.J[5, 1]); t = nrm(np.array([j5[0] - j2[0] + .006 * k, j5[1] - j2[1], 0.])); m = (L(s.J[2, 1]) + L(s.J[3, 1]) + L(s.J[4, 1]) + L(s.J[5, 1])) / 4; c = m + np.array([-.0095 * k, 0, -(.0118 * k + R + .0030 * k)])        # a finger's breadth behind the knuckles, across the palm
    ang = []
    for f in range(2, 6):
        side0, r = s.rest(f); q = [L(s.J[f, i]) for i in range(1, 5)]; ln = [np.linalg.norm(q[i + 1] - q[i]) for i in range(3)]; o = c + t * ((q[0][1] - c[1]) / t[1]); P2 = np.array([q[0][0] - o[0], q[0][2] - o[2]]); a = 0.; res = []; pos = P2.copy()          # in the plane across the bar
        for i in range(3):
            best = 95 if i < 2 else 65; need = R + (thick[i] + thick[i + 1]) / 2 * .93
            for x in np.arange(0, 110 if i < 2 else 68, 1.):
                b = math.radians(a + x); d = np.array([math.cos(b), -math.sin(b)]); u = np.clip(-(pos @ d), 0, ln[i]); g = np.linalg.norm(pos + d * u)
                if g < need and u > ln[i] * .12: best = max(x - 1, 0); break                                      # this bone touches
            a += best; b = math.radians(a); pos = pos + np.array([math.cos(b), -math.sin(b)]) * ln[i]; res.append(float(best))
        ang.append(tuple(res))
    mid, ax = s.w + s.R0 @ c, nrm(s.R0 @ t); return dict(fingers=ang, spread=(0, 0, 0, 0), thumb=thumb or 'index+middle', bar=(mid, ax, R)), mid, ax


def hand(h, side, spec, p):
    """→ points with the posed hand, transforms of the fingers {(finger 1 … 5, bone 0 … 2): (R, t)}"""
    spec = dict(HANDS[spec]) if isinstance(spec, str) and spec in HANDS else spec
    if isinstance(spec, str) and spec in ('grip', 'hold'): spec = grip(h, side, .032 if spec == 'grip' else .024, p=p)[0]
    spec = {**HANDS['relaxed'], **spec}; s = Hand(h, side, p); d = H.data(); W = d['W']; o, move, tot = _chain(s, spec, W, p); o = _relax(p, o, tot, 6)
    L = 'L' if side == 'l' else 'R'; J = d['joint']
    for (f, i), (R, t) in move.items():
        for k in ([i + 1, 4] if i == 2 else [i + 1]): o[J[f'{side}-finger-{f}-{k}']] = R @ p[J[f'{side}-finger-{f}-{k}']] + t
    if spec.get('wrist'):
        a, b = spec['wrist']; R = rot(s.y, -a * (1 if np.cross(s.x, s.y) @ s.z > 0 else -1) * -1) @ rot(s.z, b * (1 if np.cross(s.x, s.y) @ s.z > 0 else -1)); w = W[:, [i for i, q in enumerate(d['bones']) if q.endswith('.' + L) and q.startswith(('wrist', 'metacarpal', 'finger'))]].sum(1); w[[i for k, i in J.items() if k.startswith((f'{side}-finger', f'{side}-hand-'))]] = 1; o = o + w[:, None] * ((o - s.w) @ R.T + s.w - o)
    return o, move


def head(h, spec, p):
    """turn + = to the person's left, nod + = down, tilt + = to the left shoulder; the neck shares the way."""
    d = H.data(); W = d['W']; J = d['joint']; a, b = p[J['neck']], p[J['head']]; ch = [('neck01', a), ('neck02', a + (b - a) * .4), ('neck03', a + (b - a) * .75), ('head', b)]; part = [.18, .2, .22, .4]; M = (np.eye(3), np.zeros(3)); out = np.zeros_like(p); face = [i for i, q in enumerate(d['bones']) if q.startswith(('head', 'jaw', 'levator', 'oculi', 'orbicularis', 'oris', 'risorius', 'special', 'temporalis', 'tongue', 'eye'))]; w0 = W.copy(); jh = [i for k, i in J.items() if k in ('head', 'head-2', 'jaw', 'mouth', 'l-eye', 'r-eye', 'tongue-1', 'tongue-2', 'tongue-3', 'tongue-4') or 'lid' in k or 'target' in k]; rest = np.ones(len(p))
    for (k, at), q in zip(ch, part):
        R = rot((0, 1, 0), spec.get('turn', 0) * q) @ rot((1, 0, 0), spec.get('nod', 0) * q) @ rot((0, 0, 1), -spec.get('tilt', 0) * q); at2 = M[0] @ at + M[1]; M = (R @ M[0], R @ (M[1] - at2) + at2); w = W[:, face].sum(1) if k == 'head' else W[:, d['bid'][k]]; w = w.copy()
        eyes = np.unique(d['F'][d['part'] >= 1]) if k == 'head' else []
        if k == 'head': w[eyes] = 1; w[jh] = 1
        out += w[:, None] * (p @ M[0].T + M[1]); rest -= w
    return out + np.clip(rest, 0, 1)[:, None] * p


def gaze(h, v, p):
    """Eyes look v = (to the person's left, down) degrees; the upper lid follows a little."""
    d = H.data(); p = p.copy(); up = nrm(p[d['joint']['head-2']] - p[d['joint']['head']]); lat = nrm(p[d['joint']['l-eye']] - p[d['joint']['r-eye']])
    for s in 'lr': e = np.unique(d['F'][d['part'] == d['parts'].index('eye_' + s)]); c = p[e].mean(0); R = rot(up, v[0]) @ rot(lat, v[1]); e = np.append(e, d['joint'][s + '-eye-target']); p[e] = (p[e] - c) @ R.T + c
    return p


def apply(h, pose, p=None):
    p = (h.points if p is None else p).copy()
    for k, v in pose.items():
        if k in ('hand_l', 'hand_r'): p = hand(h, k[-1], v, p)[0]
        elif k == 'hands': p = hand(h, 'r', v, hand(h, 'l', v, p)[0])[0]
        elif k == 'head': p = head(h, v, p)
        elif k == 'eyes': p = gaze(h, v, p)
        else: raise KeyError(k)
    return p
