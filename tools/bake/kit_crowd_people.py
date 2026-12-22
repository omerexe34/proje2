"""Spectators, part 6: puts a person together from a description (see kit_crowd_cast.py): body, clothes, head, hands, shoes, things in the hands."""
import hashlib
import math
import os
import numpy as np
import kit_crowd_body as K
import kit_crowd_cloth as C
import kit_crowd_wear as W
from kit_crowd_bake import Part
from kit_crowd_body import BI, BONES, F32, Build, Figure, Flesh, Sweep, V, box, capsule, ellipsoid, ev, hand_solid, lbs, mesh, nrm, plane, rot_axis, smax, smin, step, vnormals
from kit_crowd_head import Face, Head


CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tmp', 'crowd', 'drape')


def turn(P): P = np.asarray(P, float); return np.stack([P[:, 1], -P[:, 0], P[:, 2]], 1)                # body axes → builder axes (front = −y)


class Person:
    def __init__(s, d, seed=1, fast=False, at=(0, 0), yaw=0.0):
        """at, yaw: place and turn in a group (builder axes, degrees, + = towards the right hand of the viewer)."""
        s.d = d; s.at_ = np.array([at[0], at[1], 0.0]); s.Rz = rot_axis(V(0, 0, 1), math.radians(yaw)); s.fig = Figure(d.get('build', Build()), d['pose']); s.k = s.fig.s; s.J, s.M = s.fig.at(1); s.fl = Flesh(s.fig, s.J, s.M); s.hz = s.fig.J0['hips'][2]; s.parts = []; s.layers = []; s.seed = seed; s.fast = fast; s.hop = d.get('hop', .5); s.body()

    def world(s, P): return turn(P) @ s.Rz.T + s.at_

    # ---- movement: whole body hops, arms swing
    def move(s, V_, arm=None):
        """arm: (side, weight along the arm 0 shoulder … 1 hand) per point, or None for the trunk."""
        z = np.clip(V_[:, 2] / 1.6, 0, 1.3); w = s.d.get('sway', .10) * z ** 2; o = np.zeros((len(V_), 3), F32); o[:, 1] = s.hop
        if arm is not None:
            sd, a = arm
            for S, m in (('L', 1), ('R', -1)): k = np.where(sd == m, a, 0); w = w + k * max(0, s.d['pose']['arm' + S].get('wave', 0) - s.d.get('sway', .10) * .9)
        o[:, 2] = np.clip(w, 0, 1); return o

    def along(s, P):
        """Side and place along the arm (0 shoulder … 1 wrist) of points in the pose."""
        best = np.full(len(P), 1e9); sd = np.zeros(len(P)); a = np.zeros(len(P))
        for S, m in (('L', 1), ('R', -1)):
            q = [s.J['upperArm' + S], s.J['foreArm' + S], s.J['hand' + S]]; L = [np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])]; T = sum(L)
            for i in (0, 1): ab = q[i + 1] - q[i]; t = np.clip((P - q[i]) @ ab / (ab @ ab), 0, 1); d = np.linalg.norm(P - q[i] - t[:, None] * ab, axis=1); k = d < best; best = np.where(k, d, best); sd = np.where(k, m, sd); a = np.where(k, (t * L[i] + (L[0] if i else 0)) / T, a)
        return sd, step(.12, .95, a)

    def add(s, name, V_, T, Q, col, tris, keep=None, arm=None, dens=1.0, soft=0.0, move=None): s.parts.append(Part(name, s.world(V_), T, Q, col, tris, keep, s.move(V_, arm) if move is None else move, dens=dens, soft=soft))

    # ---- body
    def body(s):
        d = s.d
        for w in d['wear']: s.garment(**w)
        s.head(); s.hands(); s.shoes()
        if d.get('shins'): s.shins(d['shins'], d.get('socks'))
        for p in d.get('props', ()): getattr(s, 'prop_' + p[0])(*p[1:])

    def garment(s, kind, cut, col, tris=300, long=1.04, around=1.02, bend=5e-6, soft=1.2e-5, pins='', post=None, h=.012, keep=None, extra=(), dens=1.0, thick=.004, levels=1, under=True, settle=700):
        p = getattr(C, kind)(s.fig, **cut); e = p.s[p.on > .5].max() if (p.on > .5).any() else 1; pf = []
        for q in pins.split():
            q, *a = q.split('='); a = [float(x) for x in a[0].split(',')] if a else []; pf.append({'neck': C.pin_neck, 'cuff': C.pin_cuff, 'waist': C.pin_waist, 'sleeve': lambda k=160: (lambda p: k * step(.02, .10, p.s) * p.on + .75 * k * step(p.hz + .37 * s.k, p.hz + .45 * s.k, p.V[:, 2])), 'legs': lambda k=30: (lambda p: k * p.on), 'all': lambda k=40: (lambda p: 0 * p.s + k), 'hem': lambda k=300, z=-.1: (lambda p: k * step(p.hz + (z + .05) * s.k, p.hz + z * s.k, p.V[:, 2]) * (p.on < .5))}[q](*a))
        lg = long if callable(long) else (lambda p: 1 + (long - 1) * (step(.15, .35, p.s) * p.on if p.kind == 'top' else step(s.fig.l['th'] * .85, s.fig.l['th'] * 1.5, p.s) if p.kind == 'legs' else 1))
        s._drape(p, long=lg, around=around, pins=(lambda p: sum(f(p) for f in pf)) if pf else None, extra=[C.layer(*l) for l in s.layers[-2:]] if under else (), bend=bend, soft=soft, seed=s.seed, steps=4 if s.fast else 7, settle=250 if s.fast else settle, thick=thick + s.d.get('gap', 0))
        V_, T, A = C.finish(p, levels=levels); s.layers.append((p.X, p.T)); s.last = p
        if post: V_ = post(p, V_, T, A)
        f = getattr(W, col[0])(s.hz, s.k, **col[1]); arm = s.along(V_) if p.kind == 'top' else None
        if arm is not None: arm = (arm[0], arm[1] * step(.2, .8, A['on']))
        s.add(kind, V_, T, A, f, tris, keep=np.maximum(.42 * (A['rim'] > .01) + .5, 0 if keep is None else keep(p, A)), arm=arm, dens=dens)
        if cut.get('open_'):                                                         # an open garment shows its inside: a second skin that looks inwards
            q = dict(A); g = lambda Q, X, N: ((lambda r: (r[0] * .72,) + tuple(r[1:]))(f(Q, X, N))); s.add('inside', V_ - vnormals(V_, T) * .0045, T[:, ::-1], q, g, max(40, tris // 3), keep=.42 * (A['rim'] > .01) + .4, arm=arm, dens=dens * .55)
        elif p.kind == 'top':                                                        # and neck hole and cuffs show theirs
            e = A['s'].max(); k_ = (A['P'][:, 2] > s.hz + .31 * s.k) & (np.abs(A['P'][:, 1]) < .13 * s.k) | (A['on'] > .5) & (A['s'] > e - .06); t = T[k_[T].all(1)]; u, i = np.unique(t, return_inverse=True); i = i.reshape(-1, 3); X = (V_ - vnormals(V_, T) * .004)[u]; g = lambda Q, X, N: ((lambda r: (r[0] * .7,) + tuple(r[1:]))(f(Q, X, N))); s.add('inside', X, i[:, ::-1], {a: b[u] for a, b in A.items()}, g, 54, keep=.5 + 0 * A['s'][u], arm=(arm[0][u], arm[1][u]), dens=dens * .5)
        for x in extra: getattr(s, 'extra_' + x[0])(p, *x[1:])

    def _drape(s, p, **a):
        """The simulation, with its result kept on disk (the key is everything that goes in)."""
        h = hashlib.sha1(); fv = lambda x: np.broadcast_to(np.asarray(x(p) if callable(x) else x, F32), len(p.V)).round(5).tobytes(); [h.update(np.asarray(x, F32).round(5).tobytes()) for x in (p.V, p.T, p.W, *[s.M[b] for b in BONES], *[l[0] for l in s.layers[-2:]])]; [h.update(fv(a[k])) for k in ('long', 'around')]; h.update(fv(a['pins']) if a['pins'] else b'-'); h.update(repr(s.fig.r).encode()); h.update(repr([(k, a[k]) for k in sorted(a) if k not in ('long', 'around', 'pins', 'extra')]).encode()); f = os.path.join(CACHE, h.hexdigest()[:20] + '.npy')
        if os.path.exists(f): p.X = np.load(f); return
        C.drape(p, **a); os.makedirs(CACHE, exist_ok=True); np.save(f, p.X)

    # ---- things sewn to a garment: built in the rest pose and carried along by neck and chest
    def _carry(s, P, w=.35): Wt = np.zeros((len(P), len(BONES))); t = step(s.hz + .47 * s.k, s.hz + .60 * s.k, P[:, 2]) * w; Wt[:, BI['neck']] = t; Wt[:, BI['chest']] = 1 - t; return lbs(P, Wt, s.M)

    def extra_hood(s, p, color, tris=110):
        k, hz = s.k, s.hz; th = np.linspace(0, 2 * math.pi, 25)[:-1]; b = .5 - .5 * np.cos(th); C_ = np.stack([-.010 + .092 * np.cos(th) * (1 + .15 * b) - .012 * b, .100 * np.sin(th), .497 + .040 * np.sin(b * math.pi) + .018 * b], 1); r = .019 + .023 * b ** .8; o = V(0, 0, hz)
        def f(P): q = (P - o) / k; d, t = K_near(q, C_); rr = np.interp(t, np.arange(25), np.r_[r, r[0]]); d = d - rr; d = smin(d, ellipsoid(q, (-.140, 0, .455), (.046, .105, .085)), .035); d = smax(d, -(np.hypot((q[:, 0] - .30 * (q[:, 2] - .50) + .004) / .064, q[:, 1] / .064) - 1) * .064, .010); a = np.arctan2(q[:, 1], -q[:, 0] - .05); return (d + .0035 * np.sin(a * 5 + q[:, 2] * 60) * step(.02, -.03, q[:, 0])) * k
        A, T = mesh(f, o + V(-.25, -.20, .32) * k, o + V(.16, .20, .64) * k, .006); s.add('hood', s._carry(A), T, dict(P=A), W.plain(color, .88, .28), tris)

    def extra_collar(s, p, color, tris=90, up=.034, down=.045, spread=.75, r=.071, col=None, z=.522, point=.022):
        """Shirt collar that is folded over."""
        k = s.k; n = 48; t = np.linspace(-math.pi + spread * .30, math.pi - spread * .30, n); fr = step(1.6, 2.9, np.abs(t)); rows = [(r, -.012, 0), (r + .001, up * .5, 0), (r + .003, up, 0), (r + .008, up + .004, 0), (r + .014, up - .004, 0), (r + .020, up * .45, .3), (r + .027 + .0, -down * .35 + up * .2, .7), (r + .034, -down * .62 + up * .2, 1.0)]; P = []
        for q, zz, e in rows: a = t * (1 + .0 * e); rr = q + .004 * fr * e; P.append(np.stack([-np.cos(a) * rr * 1.04 + .30 * (zz) + fr * e * .012 - .006, np.sin(a) * rr * 1.0 * (1 + .10 * fr * e), z + zz + .012 * np.cos(a) * 1.4 - fr * e * point], 1))
        P = np.stack(P) * k + V(0, 0, s.hz); m = len(rows); I = np.arange(m * n).reshape(m, n); q = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4); T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); X = P.reshape(-1, 3); X = s._carry(X, .5); N = vnormals(X, T); c = X.mean(0)
        if (N * (X - c)).sum() < 0: T = T[:, ::-1]
        X2, T2, A = C.hem(X, T, P.reshape(-1, 3), depth=.004, thick=.003); n_ = len(A); f = W.plain(color, .84, .12) if col is None else getattr(W, col[0])(s.hz, s.k, **col[1]); Q = dict(P=A, s=np.zeros(n_), on=np.zeros(n_)); s.add('collar', X2, T2, Q, f, tris, keep=np.full(n_, .8)); s.add('inside', X2 - vnormals(X2, T2) * .003, T2[:, ::-1], Q, f, 40, dens=.5)

    # ---- head, hands, feet
    def head(s):
        f = s.d['face']; h = s.h = Head(f); o, R = s.fig.head_frame(); g = s.k * f.size; loc = lambda P: ((P - o.astype(F32)) @ R.astype(F32)) / g; out = lambda Q: Q @ R.T * g + o; tr = lambda Q: s.fl.trunk(out(Q)) / g; lo = V(-.14, -.13, -.17)
        fa = lambda Q: smin(h.face(Q), tr(Q), .036); A, T = mesh(fa, lo, V(.15, .13, .26), .0036); A, T = C.clip(A, T, lambda Q: -.135 - Q[:, 2]); keep = .32 + .68 * step(.03, .075, A[:, 0]) * step(-.02, .01, A[:, 2]) * step(.19, .15, A[:, 2]) * step(.075, .05, np.abs(A[:, 1])); keep = np.maximum(keep, .9 * step(.068, .076, np.abs(A[:, 1])) * step(.03, .05, A[:, 2]) * step(.155, .14, A[:, 2])); keep = np.maximum(keep, .74 * step(.03, .045, np.abs(A[:, 1])) * step(-.05, -.03, A[:, 2]) * step(.08, .06, A[:, 2])); keep = keep * np.where(A[:, 2] < -.05, .6, 1); t = s.d.get('tris', {}); s.add('head', out(A), T, A, lambda Q, X, N: h.skin_colour(Q), t.get('head', 310), keep=keep, dens=2.6)
        if h.hair(A[:9].astype(F32)) is not None and f.hat != 'scarf': A, T = mesh(h.hair, V(-.19, -.15, -.18), V(.16, .15, .30), .0046); A, T = K.components(A, T, 2); s.add('hair', out(A), T, A, lambda Q, X, N: h.hair_colour(Q), t.get('hair', 170 if f.style in ('long', 'pony') else 120), dens=1.15)
        if f.hat: A, T = mesh(h.hatf, V(-.18, -.2, -.20), V(.21, .2, .32), .0046); A, T = K.components(A, T, 2 if f.hat == 'beanie' else 1); s.add('hat', out(A), T, A, lambda Q, X, N: h.hat_colour(Q), t.get('hat', 190 if f.hat == 'scarf' else 130), dens=1.15)

    def hands(s):
        sk = s.d['face'].skin
        for S, m in (('L', 1), ('R', -1)):
            fg = s.d.get('fingers', {}).get(S, 'open'); f = hand_solid(s.fig, S, fg); w = s.J['hand' + S]; e = s.J['foreArm' + S]; u = nrm(w - e); g = lambda P: smin(f(P), s.fl.arm(P, S), .016); A, T = mesh(g, np.minimum(w, e) - .22, np.maximum(w, e) + .22, .0034, slack=2.0); bare = s.d.get('bare', .16); A, T = C.clip(A, T, lambda P: -plane(P, w - u * bare * s.k, u)); A, T = K.components(A, T); Q = ((A - f.o) @ f.R) / f.k; H = K.Hand(1.0); H.ang = K.FINGERS[fg] if isinstance(fg, str) else fg; H.FING = [(a, b, c, d) for a, b, c, d in K.Hand.FING]; keep = .25 + .75 * step(.05, .09, Q[:, 0]); sd = np.full(len(A), m)
            s.add('hand', A, T, Q, W.hand_skin(sk, H, s.seed), s.d.get('tris', {}).get('hand', 122), keep=keep, arm=(sd, s.along(A)[1]), dens=1.25)

    def shoes(s):
        d = dict(kind='sneaker', a='#e9e4da', b='#c8452f', sole='#f3efe6'); d.update(s.d.get('shoes', {})); k = s.k; ln = d.pop('long', 1.0); boot = d.pop('boot', 0); col = W.shoe(**d); sneaker = d['kind'] == 'sneaker'; so = .028 if sneaker else .015
        def f(P):
            y = P[:, 1] - .006 * np.sin(np.clip(P[:, 0] / .2, 0, 1) * math.pi); q = np.stack([P[:, 0], y, P[:, 2]], 1); toe = np.interp(P[:, 0], [-.07, 0, .07, .14, .205], [.031, .033, .037, .0435, .036]); hh = .004 + .010 * step(.14, .21, P[:, 0]); u = smin(ellipsoid(q, (.125, 0, .030 + so * .5), (.080, .044, .036 if sneaker else .032)), ellipsoid(q, (.045, 0, .046), (.090, .040, .052)), .03); u = smin(u, ellipsoid(q, (-.028, 0, .050), (.042, .036, .056)), .02); u = smin(u, capsule(q, (-.010, 0, .06), (-.012, 0, .098 + .10 * boot), .040, .043), .025); u = smax(u, .004 - P[:, 2], .003)
            x0, x1 = -.071, .209; cx = np.clip(P[:, 0], x0 + toe, x1 - toe); r2 = np.hypot(P[:, 0] - cx, y) - toe - (.004 if sneaker else .002); z0 = hh * (sneaker * 1.0) * .8; b = np.maximum(r2, np.abs(P[:, 2] - (z0 + so) / 2 - .001) - (so - z0) / 2); b = np.hypot(np.maximum(r2 + .004, 0), np.maximum(np.abs(P[:, 2] - (z0 + so) / 2) - (so - z0) / 2 + .004, 0)) + np.minimum(np.maximum(r2 + .004, np.abs(P[:, 2] - (z0 + so) / 2) - (so - z0) / 2 + .004), 0) - .004; u = u + .0016 * (np.sin(P[:, 0] * 480) > .1) * (np.abs(P[:, 1]) < .022) * (P[:, 0] > .035) * (P[:, 0] < .13) * -1 * sneaker; return smin(u, b, .004)
        A, T = mesh(f, V(-.09, -.07, -.01), V(.24, .07, .17 + .10 * boot), .0045)
        for S, m in (('L', 1), ('R', -1)):
            R = s.fig.G['foot' + S]; o = s.J['foot' + S] - R @ V(0, 0, s.fig.ank); B = A * [k * ln, m * k * ln, k * ln] @ R.T + o; Q = A.copy(); s.add('shoe', B, T if m > 0 else T[:, ::-1], Q, col, s.d.get('tris', {}).get('shoe', 62), dens=.95)

    def shins(s, color, socks=None):
        sk = W.skin(s.d['face'].skin, s.seed) if color == 'skin' else W.plain(color, .8, .1); so = W.plain(socks, .9, .15) if socks else None; ank = s.fig.ank
        for S in 'LR':
            f = lambda P: s.fl.leg(P, S); a, b = s.J['shin' + S], s.J['foot' + S]; A, T = mesh(f, np.minimum(a, b) - .14, np.maximum(a, b) + .14, .006); A, T = C.clip(A, T, lambda P: plane(P, a + V(0, 0, .09), V(0, 0, 1))); A, T = C.clip(A, T, lambda P: plane(P, b - V(0, 0, .03), V(0, 0, -1))); A, T = K.components(A, T); u = nrm(b - a); L_ = np.linalg.norm(b - a); t = (A - a) @ u
            col = lambda Q, X, N: ((lambda r, w: (np.where((Q[:, 3] > L_ - .13)[:, None], w[0] * (1 - .25 * (np.sin(Q[:, 3] * 700) > 0)[:, None] * (Q[:, 3] < L_ - .10)[:, None]), r[0]), r[1], r[2]))(sk(Q[:, :3], X, N), so(Q[:, :3], X, N)) if so else sk(Q[:, :3], X, N)); s.add('leg', A, T, np.column_stack([A, t]), col, 44)

    # ---- props
    def _hand_place(s, S, x=.09, z=-.02, y=0.0): X, Y, Z = s.fig.grip[S]; k = s.k; return s.J['hand' + S] + (X * x + Y * y + Z * z) * k, X, Y, Z

    def solid(s, name, f, lo, hi, col, tris, S=None, h=.004, dens=1.2):
        A, T = mesh(f, lo, hi, h); arm = None if S is None else (np.full(len(A), 1 if S == 'L' else -1), np.ones(len(A))); s.add(name, A, T, A, col, tris, arm=arm, dens=dens)

    def prop_phone(s, S='R', color='#1b1d22'):
        """A telephone held upright in front of the face, the lens looks where the person looks."""
        c, X, Y, Z = s._hand_place(S, .092, -.046); up = nrm(X * .75 + V(0, 0, .8)); fw = nrm(V(*s.d.get('aim', (1, 0, 0)))); fw = nrm(fw - up * fw.dot(up)); sd = np.cross(up, fw); R = np.stack([fw, sd, up], 1); land = s.d.get('land', False); hs = V(.0045, .078, .037) if land else V(.0045, .037, .078); c = c + up * .018
        f = lambda P: box(P, c, hs, .004, R); A, T = mesh(f, c - .11, c + .11, .0034); Q = (A - c) @ R; B0 = W.lin(color)
        def col(Q, X_, N): P = np.asarray(Q, F32); c_ = np.tile(B0, (len(P), 1)); u, v = (P[:, 2], P[:, 1]) if land else (P[:, 1], P[:, 2]); cam = (P[:, 0] > .003) & (np.abs(u + .020) < .013) & (np.abs(v - .056) < .017); c_ = np.where(cam[:, None], .02, c_); l = cam & (np.hypot(u + .020, np.abs(v - .056) - .008) < .0055); c_ = np.where(l[:, None], .20, c_); scr = (P[:, 0] < -.003) & (np.abs(u) < .033) & (np.abs(v) < .073); c_ = np.where(scr[:, None], np.array([.30, .42, .50]) * (1 + .5 * np.sin(v * 60))[:, None], c_); return c_, 0 * v, np.full(len(P), .25, F32), np.where(scr, 1.2, 0)
        s.add('phone', A, T, Q, col, 44, arm=(np.full(len(A), 1 if S == 'L' else -1), np.ones(len(A))), dens=1.3)

    def prop_bell(s, S='R', color='#b98d3f'):
        """Goat bell with a leather loop."""
        c, X, Y, Z = s._hand_place(S, .085, -.022); dn = nrm(Y * -1 * 0 + V(0, 0, -1) + .45 * V(*s.d.get('swing', (.3, .4, 0)))); u = nrm(np.cross(dn, V(1, .2, 0))); w = np.cross(dn, u); R = np.stack([u, w, dn], 1); top = c + dn * .055; bk = lambda P: (P - top) @ R
        def f(P): q = bk(P); t = np.clip(q[:, 2] / .105, 0, 1); a, b = .024 + .026 * t ** .8, .017 + .020 * t ** .8; d = (np.hypot(q[:, 0] / a, q[:, 1] / b) - 1) * b; d = smax(d, np.abs(q[:, 2] - .0525) - .0525, .008); return np.maximum(d, -np.maximum((np.hypot(q[:, 0] / (a - .004), q[:, 1] / (b - .004)) - 1) * b, .085 - q[:, 2]))
        A, T = mesh(f, top - .13, top + .13, .0036); M0 = W.lin(color)
        def col(Q, X_, N): P = np.asarray(Q, F32); g = W.fbm(P, 40, 3, .6, 4); c_ = M0 * (.7 + .6 * g)[:, None]; c_ = np.where((np.abs(P[:, 2] - .084) < .004)[:, None], c_ * .55, c_); c_ = np.where((P[:, 2] > .098)[:, None], c_ * 1.3, c_); return np.clip(c_, .004, .8), g * .001, np.full(len(P), .34, F32)
        s.add('bell', A, T, bk(A), col, 60, arm=(np.full(len(A), 1 if S == 'L' else -1), np.ones(len(A))), dens=1.3)
        g_ = lambda P: capsule(P, c, top + dn * .006, .0085); s.solid('strap', g_, np.minimum(c, top) - .03, np.maximum(c, top) + .03, W.plain('#4a2f1d', .7), 14, S)


def K_near(P, pts): from rider_a_sdf import nearest_on_polyline; return nearest_on_polyline(np.asarray(P, F32), pts, True)


# ---------------------------------------------------------------------------------------------------- things that belong to two people
def banner(L, R, kind='cloth', text='HAYDİ!', ground='#b8322a', ink='#f6efe0', h=.62, move=(.3, .35), lift=0.0, poles=False, over=.0):
    """Cloth or cardboard between the inner hands of two people (builder axes; L stands on the left of the picture). → Parts"""
    from lettering import art, canvas, write
    from noise import fbm
    a, b = L, R; W_ = b[0] - a[0] + 2 * over; n, m = 97, 41; px = 900; H_ = int(px * h / W_); im = canvas(px, H_, ground); rg = np.random.default_rng(len(text))
    write(im, text, (px / 2, H_ * .51), H_ * .70, ink, font='BarlowCondensed-800i', max_width=px * .82); pic = art(im)[..., :3].astype(F32)
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m)); u, v = u.ravel(), v.ravel(); I = np.arange(n * m).reshape(m, n); q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4); T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); x = a[0] - over + W_ * u; top = a[2] + (b[2] - a[2]) * u + lift; yy = a[1] + (b[1] - a[1]) * u
    if kind == 'cloth':
        e = np.minimum(u, 1 - u); sag = (0 if poles else .055) * (4 * u * (1 - u)); z = top - sag - h * v * (1 - (.0 if poles else .05) * (1 - 4 * u * (1 - u))); r1, r2 = np.hypot(u * W_, v * h + .02), np.hypot((1 - u) * W_, v * h + .02); t1, t2 = np.arctan2(v * h + .02, u * W_), np.arctan2(v * h + .02, (1 - u) * W_)
        f = .020 * np.sin(t1 * 11) * np.exp(-r1 / .45) * np.clip(r1 / .1, 0, 1) + .020 * np.sin(t2 * 11 + 1) * np.exp(-r2 / .45) * np.clip(r2 / .1, 0, 1) + .022 * np.sin(u * 13 + v * 1.6) * (.25 + .75 * v) * np.clip(e / .08, 0, 1) + .010 * np.sin(u * 29 - v * 3) * v; y = yy - f - .03 * np.sin(u * math.pi)
    else: z = top - h * v + .006 * np.sin(u * 5); y = yy + .012 * np.sin(u * 4 + v * 2) + .02 * v
    P = np.stack([x, y, z], 1); mv = np.zeros((len(P), 3), F32); mv[:, 1] = move[0]; mv[:, 2] = move[1]; g = fbm(np.stack([u * 9, v * 4, 0 * u], 1).astype(F32), 6, 3, .6, 3); Q = np.stack([u, v], 1)
    def look(back):
        def col(Q, X, N):
            u, v = np.clip(Q[:, 0], 0, 1), np.clip(Q[:, 1], 0, 1); i, j = np.clip((v * H_).astype(int), 0, H_ - 1), np.clip((u * px).astype(int), 0, px - 1); c = pic[i, j].copy(); w = np.stack([u * W_ * 60, v * h * 60, 0 * u], 1).astype(F32); g = fbm(w, 1.0, 2, .5, 4); e = np.minimum(np.minimum(u, 1 - u) * W_, np.minimum(v, 1 - v) * h)
            if kind == 'cloth': c = c * (.86 + .24 * g)[:, None]; c = np.where((np.abs(e - .018) < .003)[:, None], c * .6, c)
            else: c = c * (.84 + .28 * g)[:, None] * (1 - .10 * (np.sin(v * h * 900) > .6))[:, None]; c = np.where((np.abs(u - .5) < .003)[:, None], c * .6, c)
            if back: c = (.25 * c + .75 * W.lin(ground)) * .85 if kind == 'cloth' else np.tile(W.lin('#a98455'), (len(u), 1)) * (.84 + .28 * g)[:, None]
            return np.clip(c, .004, .85), g * .0004, np.full(len(u), .88, F32)
        return col
    o = [Part('banner', P, T, Q, look(False), 90 if kind == 'cloth' else 12, None, mv, dens=1.0), Part('banner_back', P + [0, .004, 0], T[:, ::-1], Q, look(True), 60 if kind == 'cloth' else 12, None, mv, dens=.45)]
    if poles:
        for c in (a, b): f = lambda P: capsule(P, V(c[0], c[1], c[2] - .32), V(c[0], c[1], c[2] + lift + .05), .0125); A, F = mesh(f, V(c[0] - .04, c[1] - .04, c[2] - .37), V(c[0] + .04, c[1] + .04, c[2] + lift + .10), .008); w = np.zeros((len(A), 3), F32); w[:, 1:] = move; o.append(Part('pole', A, F, A, W.plain('#a5814f', .75, .3), 16, None, w, dens=.7))
    return o
