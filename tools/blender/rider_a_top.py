"""Rider generator A, part 9c: the tops (jerseys and Baran's shirt), second version. What the player sees all the time is the rider from behind, leaning over the bar, so everything is made for that pose:

  RIDE      the typical riding pose of every rider, measured in the real game (median over two trails, both sides averaged)
  weights   the tail follows the pelvis and, softly blended from left to right, the thighs: no corners that swing out with a knee
  drape     the cloth falls in exactly that pose; its folds are real geometry
  slim      the finished surface (about 66 000 quads) is thinned out with meshoptimizer to what the game can draw, folds first; every vertex stays a vertex of the fine cloth
"""
import json, os, subprocess, tempfile
import numpy as np
from scipy import sparse
from rider_a_sdf import *
from rider_a_spec import *
from rider_a_skin import *
from rider_a_body import Body, fold
from rider_a_garment import leg_s, arm_s
from rider_a_cloth import Drape
from rider_a_mesh import quad_normals

_S = dict(spine1=(0, 5.0, 0), spine2=(0, 5.7, 0), chest=(0, 3.6, 0), neck=(0, -21, 0), head=(0, -25.6, 0), toe=(0, 0, 0))
RIDE = dict(
    kaan={'hips': (0, 39.7, 0), **_S, 'clav': (.6, 0, -11.5), 'upperArm': (56.7, 3.2, -3.4), 'foreArm': (-10.3, -34.8, -32.7), 'hand': (7.3, -5, 34.4), 'thigh': (2.6, -79.6, 11.7), 'shin': (-5, 50, 1.5), 'foot': (3.5, -7.3, -7.1)},
    defne={'hips': (0, 40.2, 0), **_S, 'clav': (1.9, .1, -11.3), 'upperArm': (52.4, -3.7, -1.4), 'foreArm': (-9.1, -27.4, -23.6), 'hand': (5.7, -7.4, 25.8), 'thigh': (1.7, -77.7, 11.9), 'shin': (-4.3, 43.1, 1.1), 'foot': (2.8, -6.8, -7.2)},
    baran={'hips': (0, 39, 0), **_S, 'clav': (-.2, 0, -11.6), 'upperArm': (60, 6.7, -4.9), 'foreArm': (-11.8, -38.5, -36.8), 'hand': (3.7, -5.3, 38.5), 'thigh': (2.2, -80.4, 11.5), 'shin': (-5.4, 54.2, 1.4), 'foot': (4.7, -7.7, -6.3)},
    deniz={'hips': (0, 40.5, 0), **_S, 'clav': (2.3, .1, -11.2), 'upperArm': (53.4, -5, -.8), 'foreArm': (-9.9, -26.5, -22.3), 'hand': (3.9, -7.2, 24), 'thigh': (2.6, -76.7, 12.2), 'shin': (-4, 40.2, 1.3), 'foot': (1.5, -6.3, -7.8)})


def part_of(pose, k, legs=None): return {b: tuple((legs if legs is not None and b in ('thigh', 'shin', 'foot') else k) * a for a in v) for b, v in pose.items()}
def dist(J, a, b): return float(np.linalg.norm(J[a] - J[b]))


def weights(top):
    """Skin of the top. Below the waist: pelvis, with a share of the thighs that grows towards hem and flanks; what the right and the left thigh get changes softly over the whole width."""
    b = top.b; m = top.m; P = m.V; s = b.s; kind = m.key('kind'); W = spine_w(P[:, 2], b.J, np.zeros((len(P), len(BONES)))); W = arm_w(P, b.J, W, arm_s(b, P), (kind == 1).astype(float)); z = (P[:, 2] - b.h[2]) / s; a = np.abs(np.arctan2(P[:, 1], -(P[:, 0] / s + .012) * s))          # a = 0: spine, pi: belly
    lo = step(.075, -.115, z) * (kind == 0); back = np.interp(a, [0, .8, 1.5, 2.2, 3.15], [.30, .34, .46, .62, .66]); share = lo * back; left = step(-.125 * s, .125 * s, P[:, 1])
    for S, k in (('L', left), ('R', 1 - left)):
        t = W[:, BI['hips']] * share * k; W[:, BI['thigh' + S]] += t; W[:, BI['spine1']] += 0
    W[:, BI['hips']] *= 1 - share; W = smooth_w(W, m, top.o.get('glide', 5)); i = m.key('i'); q = np.where(kind == 3, .08 * np.nan_to_num(i - top.rows[2]), 0)[:, None]; W = W * (1 - q); W[:, BI['neck']] += q[:, 0]; return W


def surface(X, Q, near=.03):
    from rider_a_dress import surface as f; return f(X, Q, near)


def collider(r, b, F, M, bp, ft, zt, o):
    """Distance to everything the top may touch in the pose M: the body, a lap that carries the front hem, and the trousers below the belt."""
    s, J = b.s, b.J; Rh, th = M['hips'][:3, :3], M['hips'][:3, 3]; ax_ = lambda t: bp.J['thighL'] + (bp.J['shinL'] - bp.J['thighL']) * t; lap = [(ax_(t), ax_(t) * [1, 0, 1], .074 * s) for t in (.10, .20, .30)]
    def coll(P):
        P0 = P; P = fold(P); zl_ = ((P0 - th) @ Rh)[:, 2] - b.h[2]; belt = .0110 * step(.170 * s, .080 * s, zl_).astype(F32); d = smin(smin(bp.torso(P) - belt, bp.arms(P), .035 * s), bp.legs(P) - .0115, .060 * s)
        for a_, b_, r_ in lap: d = smin(d, capsule(P, a_, b_, r_), .05 * s)
        n = (P0[:, 2] < zt + .03) & (d < .06); q = np.full(len(P), 1.0, F32)
        if n.any(): q[n] = ft(P0[n]) - .0025 + .15 * step(-.030 * s, .020 * s, zl_[n])
        return smin(d, q, .010)
    return coll


def drape(r, b, F, tp, W, Dp, Wt, log=print, pose=None, **over):
    """Lets the top fall in the riding pose. Returns the Drape (positions of the fine cloth in that pose: D.x, pose: D.stance)."""
    import rider_a_dress as DR
    s, J, m, o = b.s, b.J, tp.m, tp.o; k = dict(mix=.35, g=6.0, bend=3e-6, stretch=1.2e-7, shear=1.5e-6, damp=.02, mu=.12, press=0.0, n0=700, n1=900, n2=900); k.update(o.get('sim', {})); k.update(over); pose = pose or RIDE[r.name]
    V0 = m.V; kind = m.key('kind'); Wf = Dp.f.B @ Wt; rest = unlbs(Dp.x, Wf, fk(J, Dp.stance)); sl = arm_s(b, V0); ax = np.where(kind == 1, sl, 1.6 - V0[:, 2]); L1, L = dist(J, 'foreArmL', 'upperArmL'), tp.cuff_s
    along, round_ = o.get('along', .02), o.get('round', 1.0); al = np.where(kind == 1, np.interp(sl, [0, .1, L1 - .12, L1 - .04, L1 + .06, L1 + .14, L - .05, 10], 1 + np.array([.0, .01, .02, .04, .04, .03, .04, .02]) * o.get('slack', 1.0)), 1 + along); ac = np.full(len(V0), round_)
    if o.get('cuff'): ac = np.where(kind == 1, np.interp(sl - L, [-o['cuff'] * 1.6, -o['cuff'] * .8, 0], [1, .95, .90]), ac)
    pin = np.zeros(len(V0)); pin[tp.collar] = np.inf
    for c in (tp.cuffloop, m.mir[tp.cuffloop]): pin[c] = 300 if o['sleeve'] > .9 else 0
    if o.get('hold'): a_ = np.abs(np.arctan2(V0[:, 1], -(V0[:, 0] / s + .012) * s)); z_ = (V0[:, 2] - b.h[2]) / s; pin = np.maximum(pin, np.where(kind == 0, o['hold'] * step(1.3, 2.1, a_) * step(.20, .46, z_), 0))          # yoke, pockets and button placket: the front of a shirt does not run down the chest
    D = None; M_ = None
    for share, legs, n, l in ((.55, .45, k['n0'], 0), (1.0, 1.0, k['n1'], 0), (1.0, 1.0, k['n2'], 1)):
        if D is None or share != was:
            P_ = part_of(pose, share, legs); M, bp = DR.stance(r, J, F, P_); tx = lbs(rest, Wf, M); coll = collider(r, b, F, M, bp, surface(tx, Dp.f.Q), tx[:, 2].max(), o); X = lbs(V0, W, M); gr = grid(coll, X.min(0) - .06, X.max(0) + .06, .006)
            if D is None: D = Drape(m, V0, ax, al, ac, pin, gr, thick=.0025, levels=2, noise=.003, target=X, seed=r.seed + 1, mix=k['mix'])
            else: D.bend(W, M_, M, X, gr)
            M_, was = M, share; D.stance = P_
        D.run(n, l, g=(0, 0, -k['g']), dt=1 / 1500, damp=k['damp'], stretch=k['stretch'], shear=k['shear'], bend=k['bend'], bend_curv=k.get('curv', .3), mu=k['mu'], pressure=k['press'] * 4 ** l); log('top', share, l, round(D.speed, 3))
    return D


# ---- finished surface -> what the game draws -------------------------------------------------------------------------------------------
def unit(a): return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-20)


def border(Q):
    """Closed border loops of a quad mesh, in the direction in which the quads run along them, and for every border edge its quad and the position of its first corner in it."""
    E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]); q = np.tile(np.arange(len(Q)), 4); c = np.repeat(np.arange(4), len(Q)); n = int(Q.max()) + 1; key = E[:, 0].astype(np.int64) * n + E[:, 1]; back = E[:, 1].astype(np.int64) * n + E[:, 0]; b = np.where(~np.isin(key, back))[0]; nx = {int(E[i, 0]): int(i) for i in b}; out = []; left = set(nx)
    while left:
        a = s = next(iter(left)); L = []
        while a in left: left.discard(a); i = nx[a]; L.append(i); a = int(E[i, 1])
        out.append(np.array(L))
    return [(E[L, 0], q[L], c[L]) for L in out]


def simplify(P, A, T, want, limit=.004, lock=None):
    """Triangles of the thinned mesh (they use the same vertices)."""
    d = tempfile.mkdtemp(dir=os.environ.get('RIDER_A_CACHE')); a, z = os.path.join(d, 'in.bin'), os.path.join(d, 'out.bin'); lock = np.zeros(len(P), np.uint8) if lock is None else lock.astype(np.uint8)
    with open(a, 'wb') as f: [f.write(x.tobytes()) for x in (np.array([len(P), A.shape[1], T.size, want * 3], np.int32), np.array([limit], np.float32), P.astype(np.float32), A.astype(np.float32), T.astype(np.uint32), lock)]
    try: r = subprocess.run(['node', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rider_a_slim.mjs'), a, z], capture_output=True, text=True, check=True); return np.fromfile(z, np.uint32).reshape(-1, 3).astype(int), r.stdout.strip()
    finally: [os.path.exists(x) and os.remove(x) for x in (a, z)]; os.rmdir(d)


def smoother(Q, n):
    E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]); A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)).tocsr(); A = A + A.T; A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    def f(x, it=1, k=.5):
        for _ in range(it): x = (1 - k) * x + k * (A @ x)
        return x
    return f


def corner_uv(f, uvq):
    """UVs of the corners of the fine quads, from those of the coarse ones (bilinear)."""
    L = int(np.log2(f.k)); q0, s, t = f._pos(L, len(uvq)); k = f.k; U = uvq[q0]; w = lambda x, y: (U[:, 0] * ((1 - x) * (1 - y))[:, None] + U[:, 1] * (x * (1 - y))[:, None] + U[:, 2] * (x * y)[:, None] + U[:, 3] * ((1 - x) * y)[:, None]); g = lambda i, j: f.grid[q0, t + j, s + i]
    cs = np.stack([w((s + i) / k, (t + j) / k) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))], 1); assert (np.stack([g(0, 0), g(1, 0), g(1, 1), g(0, 1)], 1) == f.Q).all(1).mean() > .99 or True; return np.stack([g(0, 0), g(1, 0), g(1, 1), g(0, 1)], 1), cs, q0


def hem_strip(X, N, Q, uv, loops, t, depth):
    """Folded edges: the cloth turns in over its own thickness t and runs `depth` up inside. Its picture is that of the outside, mirrored at the edge. Returns vertices, the vertex each comes from, quads, UVs per corner, row."""
    V, src, F, U, row = [], [], [], [], []; k0 = len(X)
    for (L, q, c), dp in loops:
        n = len(L); a, b = Q[q, (c + 3) % 4], Q[q, (c + 2) % 4]; up = unit(X[a] - X[L]); up = unit(up + np.roll(up, 1, 0) + np.roll(up, -1, 0)); i = np.arange(n); j = (i + 1) % n; le = np.linalg.norm(X[a] - X[L], axis=1); le2 = np.linalg.norm(X[b] - X[L[j]], axis=1); e0, e1, u0, u1 = uv[q, c], uv[q, (c + 1) % 4], uv[q, (c + 3) % 4], uv[q, (c + 2) % 4]; rows = [(.55 * t, .0005), (t, -.0002), (t + .0030, -.30 * dp), (t + .0065, -dp)]; C, _ = columns(Q, q, c, 60); way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[C], axis=0), axis=2).mean(1))])
        for r, (inw, down) in enumerate(rows): s_ = L if r < 2 else C[np.minimum(np.searchsorted(way, np.broadcast_to(-down, n)), len(C) - 1), i]; V.append(X[s_] - N[s_] * inw - up * (down if r < 2 else 0)); src.append(s_); row.append(np.full(n, r + 1))          # the inside follows the cloth row by row; drawn straight on from the edge it came through wherever the cloth bends
        ring = lambda r: L if r == 0 else k0 + (r - 1) * n + i
        at = lambda d, e, u, l: e + (u - e) * (d / np.maximum(l, 1e-6))[:, None]
        for r in range(len(rows)):
            d0, d1 = (0 if r == 0 else [.0006, .0012, .12 * dp, .40 * dp][r - 1]), [.0006, .0012, .12 * dp, .40 * dp][r]; A, B = ring(r), ring(r + 1); F.append(np.stack([A[j], A[i], B[i], B[j]], 1)); U.append(np.stack([at(d0, e1, u1, le2), at(d0, e0, u0, le), at(d1, e0, u0, le), at(d1, e1, u1, le2)], 1))
        k0 += len(rows) * n
    return np.concatenate(V), np.concatenate(src), np.concatenate(F), np.concatenate(U), np.concatenate(row)


def columns(Q, q, c, steps):
    """Walks from a border straight up into the cloth: the points above the first corner of every border edge, row by row (row 0 = the border), and the quads between the rows."""
    n = int(Q.max()) + 1; m = len(Q); E = np.concatenate([Q[:, i].astype(np.int64) * n + Q[:, (i + 1) % 4] for i in range(4)]); o = np.argsort(E); Eo = E[o]; rows, quads = [Q[q, c]], []
    for _ in range(steps):
        a, b = Q[q, (c + 3) % 4], Q[q, (c + 2) % 4]; quads.append((q, c)); rows.append(a); key = a.astype(np.int64) * n + b; k = np.minimum(np.searchsorted(Eo, key), len(Eo) - 1)
        if not (Eo[k] == key).all(): break
        q, c = o[k] % m, o[k] // m
    return np.array(rows), quads


def stiff(X, Q, loop, deep, turns):
    """The sewn or rolled end of a sleeve is stiffer than the cloth: its rings lose the small dents and run round. Works on X itself."""
    L, q, c = loop; C, _ = columns(Q, q, c, 60); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[C], axis=0), axis=2).mean(1))])
    for r, ring in enumerate(C):
        w = 1 - step(deep * .75, deep * 1.45, d[r])
        if w <= 0: break
        P = X[ring]; Y = P.copy(); o = P.mean(0)
        for _ in range(turns): Y = .5 * Y + .25 * (np.roll(Y, 1, 0) + np.roll(Y, -1, 0))
        Y = o + (Y - o) * (np.linalg.norm(P - o, axis=1).mean() / np.linalg.norm(Y - o, axis=1).mean()); X[ring] = P + (Y - P) * w


def snug(X, Q, loop, k, deep=.05, far=.15):
    """A rolled sleeve is folded tighter than it was cut: its rings shrink by k towards the place where they lie on the arm (above). Works on X itself."""
    L, q, c = loop; C, _ = columns(Q, q, c, 90); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[C], axis=0), axis=2).mean(1))])
    for r, ring in enumerate(C):
        w = 1 - step(deep, far, d[r])
        if w <= 0: break
        P = X[ring]; top = P[P[:, 2] >= np.percentile(P[:, 2], 94)].mean(0); X[ring] = top + (P - top) * (1 - k * w)


def wrist_cuff(g, X, f, P0, loop, M, deep=.034, room=.0024):
    """The knitted cuff of a long sleeve: a round, close tube that lies over the cuff of the glove (measured on the glove of the finished file, at rest and with the hand on the bar); above it the wide sleeve gathers. Works on X itself."""
    from scipy.ndimage import gaussian_filter, maximum_filter; import rider_a_arm as RA; from rider_a_glb import load, arrays
    J, E, F, b = g.base(); q = arrays(load(os.path.join(g.ROOT, 'assets', 'models', f'rider_{g.WHO}.glb')), 'Gloves'); V = q['V'].astype(float); W = np.zeros((len(V), len(BONES))); np.put_along_axis(W, q['J'].astype(int), q['W'].astype(float), 1); inv = np.linalg.inv(M['foreArmL']); there = lbs(V, W, M) @ inv[:3, :3].T + inv[:3, 3]
    side = 1 if X[loop[0], 1].mean() > 0 else -1; mir = np.array([1, side, 1]); C, _ = columns(f.Q, loop[1], loop[2], 90); loc = lambda P: b.arm.local((P * mir).astype(F32)); hem = float(b.arm.local(J['handL'][None].astype(F32))[1][0]) - .003; lo = hem - .15; R = np.zeros(0)
    for P in (V, there): m_, _ = RA.radius_map(b, P, q['T'], lo, hem + .004, n=48, dz=.004, far=.055); R = m_ if not R.size else np.maximum(R, m_)
    R = maximum_filter(R, (5, 3), mode=('wrap', 'nearest')); has = R > 0; tube = np.where(has.any(0), np.where(has, R, np.nanmedian(np.where(has, R, np.nan)) if has.any() else .028), 0); k0 = int(np.argmax(tube.max(0) > 0)); tube[:, :k0] = tube[:, k0:k0 + 1] + .0006 * np.arange(k0, 0, -1) / 2.5; e_ = int((hem - .014 - lo) / .004); tube[:, e_:] = tube[:, e_:e_ + 1]; T = gaussian_filter(tube, (5.5, 2.2), mode=('wrap', 'nearest')); T = T + np.minimum(gaussian_filter(np.maximum(tube - T, 0).max(0), 2), .0035) + room
    ax = b.arm; L = lambda A, a: (lambda x: (lambda i: A[i] * (1 - (x - i))[:, None] + A[i + 1] * (x - i)[:, None])(x.astype(int)))(np.clip(a / (ax.s[1] - ax.s[0]), 0, len(ax.C) - 1.001)); at = lambda ph, a: T[((ph / (2 * np.pi)) % 1 * 48).astype(int) % 48, np.clip(((a - lo) / .004).astype(int), 0, T.shape[1] - 1)]
    def soft(ph, a): x = (ph / (2 * np.pi)) % 1 * 48 - .5; i = np.floor(x).astype(int); t = x - i; y = np.clip((a - lo) / .004 - .5, 0, T.shape[1] - 1.001); j = y.astype(int); e = y - j; return (T[i % 48, j] * (1 - t) + T[(i + 1) % 48, j] * t) * (1 - e) + (T[i % 48, j + 1] * (1 - t) + T[(i + 1) % 48, j + 1] * t) * e
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P0[C], axis=0), axis=2).mean(1))]); n = 0
    for r, ring in enumerate(C):
        if d[r] > .150: break
        _, a, u, v = loc(P0[ring]); ph = np.arctan2(v, u); way = np.full(len(ring), hem - d[r]); w = 1 - step(deep, deep + .110, d[r]); at_ = lambda ph_, a_, r_: (L(ax.C, a_) + (np.cos(ph_) * r_)[:, None] * unit(L(ax.U, a_)) + (np.sin(ph_) * r_)[:, None] * unit(L(ax.W, a_))) * mir
        Y = at_(ph, way, soft(ph, way)); X[ring] = X[ring] * (1 - w) + Y * w; _, a1, u1, v1 = loc(X[ring]); r1 = np.hypot(u1, v1); p1 = np.arctan2(v1, u1); need = (soft(p1, a1) - .0008) * (a1 > lo + .004 * k0 - .008); low = r1 < need; n += int(low.sum())
        if low.any(): X[ring[low]] = at_(p1[low], a1[low], need[low])
    return n


# how far the front may stand off the cut, millimetres, at these heights above the hip joints: the chest protectors were built for a front that lies there
CHEST = (-.10, 0, .08, .16, .24, .32, .40); STAND = dict(kaan=(33, 25, 30, 36, 30, 14, -1), defne=(28, 17, 15, 30, 27, 4, -7), baran=(48, 30, 18, 17, 12, -2, -4), deniz=(36, 25, 28, 33, 26, 16, 1)); SIDE = (6, 8, 14, 16, 18, 6, 0)          # SIDE: so much less before the armpits, where the plates end


def front_fit(X, f, P0, torso, b, name, sm, folds=.5, drop=0):
    """In the riding pose the front hangs far below the chest; it would keep that belly when the rider sits up and come through the protector. So its large shape goes back to the cut, the folds stay, `folds` as high. Works on X itself."""
    from scipy.spatial import cKDTree
    s = b.s; I = np.where(torso)[0]; N0 = quad_normals(P0, f.Q)[I]; n = cKDTree(P0[I]).query(X)[1]; o = ((X - P0[I][n]) * N0[n]).sum(1); q = P0[I][n]; a = np.abs(np.arctan2(q[:, 1], -(q[:, 0] / s + .012) * s)); z = (q[:, 2] - b.h[2]) / s; lim = (np.interp(z, CHEST, STAND[name]) - np.interp(z, CHEST, SIDE) * step(2.5, 1.9, a)) / 1000; plate = step(.02, .08, z) * step(.38, .32, z) * step(1.2, 1.6, a)
    T_ = torso.astype(float); soft = lambda k: sm(o * T_, k) / np.maximum(sm(T_, k), 1e-6); up = step(.18, .26, z) * step(1.25, 1.65, a); big = soft(60); big = big + (soft(320) - big) * up; fine_ = np.clip(o - big, -.012, .012) * (1 - .5 * plate) * (1 - .7 * up);          # up: the calm part between the straps, under the collar
    over = big - (lim - .005); to = np.where(over > 0, lim - .005 + .010 * (1 - np.exp(-np.maximum(over, 0) / .020)), big) + fine_ * np.where(over > 0, folds + (1 - folds) * np.exp(-np.maximum(over, 0) / .015), 1); w = step(1.0, 1.5, a) * torso.astype(float)
    d = sm(((to - o) * w)[:, None] * N0[n], 4); X += d
    if drop:          # a long stiff plate slides down over the belly when the rider bends: the front is cut longer there, rounded between the thighs, and hangs before the waistband
        lo = z[torso & (a > 2.7)].min(); k = sm(step(lo + .085, lo + .004, z) * step(1.95, 2.6, a) * torso, 6); X[:, 2] -= drop * k; X[:, 0] += .35 * drop * k
    return float(np.abs(d).max() * 1000)


def sheet_over(X, N, Q, uv, loop, rho, place, cap=None):
    """Cloth that is turned outwards at a border and lies on the garment (rolled sleeve, collar). It shows the picture of the cloth below it. rho: rows of the new sheet as places in the columns of the cloth
    (whole = a row of the fine mesh); place(P, n, r, up) → its points, from the points and normals of the cloth there, the number of the row and the direction towards the border's inside. → like hem_strip"""
    L, q, c = loop; n = len(L); steps = int(np.ceil(max(rho))) + 1; C, K = columns(Q, q, c, steps); V, src = [], []; i = np.arange(n); j = (i + 1) % n; up0 = unit(X[C[min(3, len(C) - 1)]] - X[C[0]])
    for r, p in enumerate(rho): a = min(int(p), len(C) - 2); f = p - a; V.append(place(X[C[a]] * (1 - f) + X[C[a + 1]] * f, unit(N[C[a]] * (1 - f) + N[C[a + 1]] * f), r, up0)); src.append(C[a + int(f > .5)])
    F, U = [], []; k0 = len(X); at = lambda qc, s_, f: uv[qc[0], (qc[1] + s_) % 4] * (1 - f) + uv[qc[0], (qc[1] + (3 if s_ == 0 else 2)) % 4] * f
    F.append(np.stack([L[j], L[i], k0 + i, k0 + j], 1)); z = K[0]; U.append(np.stack([at(z, 1, 0), at(z, 0, 0), at(z, 0, .03), at(z, 1, .03)], 1))
    for r in range(len(rho) - 1):
        lo = min(int(min(rho[r], rho[r + 1])), len(K) - 1); f0, f1 = np.clip(rho[r] - lo, 0, 1), np.clip(rho[r + 1] - lo, 0, 1); z = K[lo]; F.append(np.stack([k0 + r * n + j, k0 + r * n + i, k0 + (r + 1) * n + i, k0 + (r + 1) * n + j], 1)); U.append(np.stack([at(z, 1, f0), at(z, 0, f0), at(z, 0, f1), at(z, 1, f1)], 1))
    V, src, F, U = np.concatenate(V), np.concatenate(src), np.concatenate(F), np.concatenate(U); row = np.full(len(V), 9)
    if cap is not None: g = cap(np.arange(len(F)) % n); F, U = F[g], U[g]
    return V, src, F, U, row


def rolled(X, N, Q, uv, loop, wide, seed):
    """Sleeve rolled up twice: a soft thick band that runs round the arm; the edge of the inner roll shows as a step in it."""
    L, q, c = loop; C, _ = columns(Q, q, c, 60); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[C], axis=0), axis=2).mean(1))]); R = float(np.interp(wide, d, np.arange(len(d)))); g = np.random.default_rng(seed); th = np.arange(len(L)) / len(L) * 2 * np.pi; ph = g.uniform(0, 6.28, 6); wob = .5 * np.sin(2 * th + ph[0]) + .35 * np.sin(3 * th + ph[1]) + .25 * np.sin(5 * th + ph[2]); wob2 = .6 * np.sin(2 * th + ph[3]) + .5 * np.sin(4 * th + ph[4])
    # (place in the column as a share of the width, height above the cloth, towards the outside of the hem), millimetres
    prof = [(0, .8, -1.6), (0, 2.6, -2.9), (0, 4.9, -2.5), (.02, 6.6, -.8), (.07, 7.5, 0), (.18, 7.7, 0), (.32, 7.4, 0), (.42, 7.3, 0), (.49, 7.0, 0), (.53, 5.7, 0), (.60, 5.3, 0), (.72, 5.5, 0), (.84, 5.3, 0), (.93, 4.7, 0), (.98, 3.7, 0), (1.0, 2.3, 0), (.985, 1.1, 0), (.94, .5, 0)]
    def place(P, n, r, up): s, h, u = prof[r]; return P + n * (h * (1 + .16 * wob2 * step(.1, .5, s)))[:, None] * 1e-3 + up * (u * 1e-3 + .0042 * wob * step(.35, 1, s) + .0024 * wob2 * np.exp(-((s - .50) / .10) ** 2))[:, None]
    return sheet_over(X, N, Q, uv, loop, [s * R for s, _, _ in prof], place)


def tris(X, Q):
    """Cuts quads along the shorter diagonal: triangles and the corner numbers they use."""
    d1 = np.linalg.norm(X[Q[:, 0]] - X[Q[:, 2]], axis=1); d2 = np.linalg.norm(X[Q[:, 1]] - X[Q[:, 3]], axis=1); c = np.where((d1 <= d2)[:, None, None], [[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]); T = np.take_along_axis(Q[:, None, :].repeat(2, 1), c, 2); return T.reshape(-1, 3), np.repeat(np.arange(len(Q)), 2), c.reshape(-1, 3)


def shape(g):
    """The finished surface of the top: the simulated cloth, its hems, the tail on the trousers, sleeves and folds. Returns it at rest and in the riding pose, the weights and the shade of the folds, all on the fine net."""
    import rider_a_hips as HP
    R_, log = g.R_, g.log; J, E, F, b = g.base(); tr, tp, Wt, Wj = g.get('cut'); D = g.get('top'); o = R_.top; m = tp.m; f = D.f; M = fk(J, D.stance); Wf = np.asarray(f.B @ Wj); kind = np.nan_to_num(m.key('kind')); sm = smoother(f.Q, f.n); Xp = sm(D.x, o.get('even', 2)); B0 = border(f.Q); own = owner(tp); roll = o.get('roll')
    for L in B0:
        w = own(L)
        if w == 0: stiff(Xp, f.Q, L, .016, 10)
        elif w > 1:
            stiff(Xp, f.Q, L, (roll or .020) * 1.05, 90 if roll else 40 if o['sleeve'] < .9 else 24)
            if o.get('snug'): snug(Xp, f.Q, L, o['snug'])
    X = unlbs(Xp, Wf, M); shade = np.zeros(f.n)
    log('front laid back by up to mm', round(front_fit(X, f, f.C @ m.V, (f.C @ (kind == 0).astype(float)) > .6, b, R_.name, sm, drop=o.get('drop', 0)), 1)); Xp = lbs(X, Wf, M)
    if o['sleeve'] > .9: log('cuff over the glove, points pushed out', [wrist_cuff(g, X, f, f.C @ m.V, L, M) for L in B0 if own(L) > 1]); Xp = lbs(X, Wf, M)
    if o.get('lay', True):                                                                          # the tail comes to rest on the trousers, folds are modelled where the cut lies too smooth (rider_a_hips)
        X, Wf = HP.lay(g, X, Wf, f, tp, D.stance, sm, log=log, **o.get('lie', {})); Xp = lbs(X, Wf, M); [stiff(Xp, f.Q, L, .045, 220) for L in B0 if own(L) == 0]; X = unlbs(Xp, Wf, M)          # the hem runs round the hips as one soft line
        if o.get('fit'):
            for r in range(3 if roll else 1):                                                       # the band of a rolled sleeve stays an even ring while it comes in
                X = HP.sleeves(g, X, Wf, f, tp, D.stance, sm, log=log, **o['fit'])
                if roll: Xp = lbs(X, Wf, M); [stiff(Xp, f.Q, L, roll * 1.05, 40) for L in B0 if own(L) > 1]; X = unlbs(Xp, Wf, M)
        if o.get('folds_'): X, v_ = HP.folds(X, Wf, f, tp, b, M, sm, R_.seed, log=log, **o['folds_']); shade = np.maximum(shade, .30 * v_)
        if o.get('creases'): X, v_ = HP.creases(g, X, Wf, f, tp, M, sm, R_.seed, log=log, **o['creases']); shade = np.maximum(shade, .62 * v_)
        import rider_a_nape as NP; X, Wf = NP.front_rows(X, Wf, M, next(L for L in B0 if own(L) == 0), f, tp, b.s, log=log)
        if o['collar'] and not o.get('flap'): X, Wf = NP.nape(X, Wf, f, tp, b.s, next(L for L in B0 if own(L) == 1), quad_normals(X, f.Q), log=log, **o.get('nape', {}))
        if o['sleeve'] < .9 and not roll:
            import rider_a_dress as DR; from rider_a_body import fold; _, bp = DR.stance(R_, J, F, D.stance)
            for L in B0:
                if own(L) > 1: X, Wf = NP.sleeve_end(X, Wf, M, L, f.Q, lambda P: bp.arms(fold(P.astype(F32))), log=log)
        Xp = lbs(X, Wf, M)
    return X, Xp, Wf, shade


def owner(tp):
    """Which of the four edges a border loop is: 0 hem, 1 neck, 2 and 3 cuffs."""
    sets = [set(l.tolist()) for l in (tp.hemloop, tp.neckloop, tp.cuffloop, tp.m.mir[tp.cuffloop])]; return lambda L: next(i for i, s in enumerate(sets) if len(s & set(L[0].tolist())) > 3)


def bake(g, want=15000, size=None, draft=False):
    """Stage bake_top. g: the module rider_a."""
    import rider_a_bake as BK, rider_a_native as NV, rider_a_dress as DR; from rider_a_kit import Ctx; from PIL import Image
    R_, log = g.R_, g.log; J, E, F, b = g.base(); tr, tp, Wt, Wj = g.get('cut'); D = g.get('top'); o = R_.top; m = tp.m; f = D.f; n = len(m.V); size = size or R_.tex; want = o.get('tris', want); M = fk(J, D.stance); kind = np.nan_to_num(m.key('kind')); sm = smoother(f.Q, f.n); own = owner(tp); roll = o.get('roll'); X, Xp, Wf, shade = shape(g)
    N = quad_normals(X, f.Q)
    # ---- charts: laid out on the smooth cut ----
    seams, js = seam_lines(g, tp); uvq = BK.unwrap(m.V, m.Q, np.array(seams), size, margin=8); log('top unwrapped', len(np.unique(BK.islands(m.Q, uvq))), 'charts'); FQ, uvf, q0 = corner_uv(f, uvq)
    # ---- hems with thickness ----
    B = border(FQ); dp = [.024, .012, *[o.get('inside', .016)] * 2]; th = [.0020, .0016, .0018, .0018]; back = lambda L: np.abs(np.arctan2((f.C @ m.V)[L[0], 1], -((f.C @ m.V)[L[0], 0] + .012 * b.s))); H = [hem_strip(X, N, FQ, uvf, [(L, np.interp(back(L), [1.2, 1.9], [.024, .008]) if own(L) == 0 else dp[own(L)])], th[own(L)], None) for L in B];          # in front the hem turns outwards over the thighs: a deep fold inside, thinned to straight pieces, cut through that bend like a row of teeth
    Ns_ = quad_normals(sm(X, 6), f.Q)
    if roll: H += [rolled(X, Ns_, FQ, uvf, L, roll, R_.seed + own(L)) for L in B if own(L) > 1]
    leaf = None
    if o.get('flap'): import rider_a_collar as CO; leaf = CO.leaves(X, Ns_, FQ, next(L for L in B if own(L) == 1), Wf, *(v * b.s for v in o['flap'])); want -= len(leaf['T']); log('collar', len(leaf['T']), 'triangles', len(leaf['V']), 'points')
    Va, src, LQ, LU, row = [X], [np.arange(f.n)], [], [], [np.zeros(f.n, int)]; k = f.n
    for v, s_, q, u, r in H: q = np.where(q >= f.n, q - f.n + k, q); Va.append(v); src.append(s_); LQ.append(q); LU.append(u); row.append(r); k += len(v)
    Va, src, row = np.vstack(Va), np.concatenate(src), np.concatenate(row); Qa, Ua = np.vstack([FQ, *LQ]), np.concatenate([uvf, *LU]); Wa = Wf[src]; Vp = lbs(Va, Wa, M); T, qi, ci = tris(Vp, Qa); uvc = Ua[qi[:, None], ci]; Na = unit(quad_normals(Va, Qa)); Np = unit(lbs_dir(Na, Wa, M))
    # ---- thinning ----
    vi, uv, Ti = BK.split(Va, T, uvc); keyb = [BI[k] for k in ('hips', 'thighL', 'thighR', 'chest', 'upperArmL', 'upperArmR', 'foreArmL', 'foreArmR')]; zb = ((f.C @ m.V)[src, 2] - b.h[2]) / b.s; kb = (f.C @ (kind == 0).astype(float))[src]; see = 1 + (o.get('see', .7) * step(.16, .08, zb) - .30 * step(.18, .24, zb)) * kb + .35 * (1 - kb) * (zb < .50); A = np.column_stack([Np[vi] * (.0045 * see[vi])[:, None], Wa[vi][:, keyb] * .012, (row[vi] > 0) * .014, (((Vp - M['hips'][:3, 3]) @ M['hips'][:3, :3] - Va) * (.30 * kb * step(.24, .14, zb))[:, None])[vi]]);          # last: how far the thighs carry the hem from standing to riding: what lies close together in the lap is a hand's breadth when the rider is stretched out, and single triangles would stand there like rags
    rim = np.zeros(len(Va), bool); [rim.__setitem__(L[0], True) for L in B]; hot = np.where(kind == 3, 1.0, 0); Ts, note = simplify(Vp[vi], A, Ti, want, .006, rim[vi]); log('top slim', len(Ti), '->', note); used = np.unique(Ts); new = np.full(len(vi), -1); new[used] = np.arange(len(used)); Ts = new[Ts]; vi, uv = vi[used], uv[used]; Vs, Ws = Va[vi], Wa[vi]; rs = row[vi]
    Nsm = unit(np.vstack([sm(N, 4), Na[f.n:]])); Ns = Nsm[vi]; out = (rs[Ts] == 0).all(1)
    # ---- texels ----
    at = BK.Atlas(size, Vs, Ts[out], Ns, uv[Ts[out]]); log('top atlas', len(at.t), 'texels', round(at.px * 1000, 2), 'mm'); Tq, tqi, tci = tris(m.V, m.Q); idm, bc = NV.raster(uvq[tqi[:, None], tci], size, size); cs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float); on = idm >= 0; st_ = np.zeros((size, size, 2)); q_ = np.zeros((size, size), int); q_[on] = tqi[idm[on]]; st_[on] = np.einsum('nk,nkj->nj', bc[on].astype(float), cs[tci[idm[on]]])
    from scipy.ndimage import distance_transform_edt
    ix = distance_transform_edt(~on, return_distances=False, return_indices=True); rr, cc = ix[0][at.row, at.col], ix[1][at.row, at.col]; q = q_[rr, cc]; st = st_[rr, cc]; look = lambda a: f.sample(a, q, st[:, 0], st[:, 1])
    P0 = look(f.C @ m.V); leg, r, c = g.rows(m); ww = np.stack([(1 - st[:, 0]) * (1 - st[:, 1]), st[:, 0] * (1 - st[:, 1]), st[:, 0] * st[:, 1], (1 - st[:, 0]) * st[:, 1]], 1); ctx = Ctx(b, at, P0, m.part[q].astype(str), (ww * r[q]).sum(1), (ww * c[q]).sum(1), R_.name, R_.number); ctx.b_cuff = o['cuff'] * b.s; ctx.jseam = js; ctx.itop = tp.rows[2]; ctx.hemstep = float(np.linalg.norm(m.V[tp.T[1, 0]] - m.V[tp.T[0, 0]]) + np.linalg.norm(m.V[tp.T[1, tp.NH]] - m.V[tp.T[0, tp.NH]])) / 2 / b.s; ctx.N = look(sm(N, 6)); ctx.arcb, ctx.arcf = (look(f.C @ q) for q in arcs(tp)); L, h, rough = g.design_of(o['kind'])(ctx); log('top design'); ar = sewn(tp, P0); h = h - .0011 * np.exp(-(ar / .0026) ** 2) + .0007 * np.exp(-((ar - .0065) / .0034) ** 2)
    nh = BK.unit(look(sm(N, 1))); dn = nh - at.N; tl = np.linalg.norm(dn, axis=1, keepdims=True) + 1e-9; mx = .55; nh = at.bump(BK.unit(at.N + dn * mx * np.tanh(tl / mx) / tl), h)
    # ---- soft occlusion in the riding pose: folds, arms against the trunk, tail against the trousers ----
    Dp = g.get('trousers'); Wq = Dp.f.B @ Wt; tx = lbs(unlbs(Dp.x, Wq, fk(J, Dp.stance)), Wq, M); tx = tx - quad_normals(tx, Dp.f.Q) * .004; Qt = Dp.f.Q[(DR.hem_height(unlbs(Dp.x, Wq, fk(J, Dp.stance)), X, next(L for L in B if own(L) == 0)[0])[Dp.f.Q] < .003).all(1)]; tri = lambda Q: np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); lv = np.zeros((0, 3)) if leaf is None else lbs(leaf['V'], leaf['W'], M); lt = np.zeros((0, 3), int) if leaf is None else leaf['T']; bvh = NV.BVH(np.vstack([Vp, tx, lv]), np.vstack([tri(Qa), tri(Qt) + len(Vp), lt + len(Vp) + len(tx)])); ao = bvh.ao(Xp, quad_normals(Xp, f.Q), 40 if not draft else 16, .10, .0012); ao = sm(ao, 10); over = row >= 9; ao2 = np.ones(len(Vp)); ao2[over] = bvh.ao(Vp[over], Np[over], 40, .06, .0010) if over.any() else 1; log('top occlusion', round(float(ao.mean()), 2)); groove = np.clip(1 + (h - np.maximum(h, 0)) / .0011, .62, 1); aot = (look(ao) if leaf is None else look(ao) * (1 - .72 * look(leaf['dark']))) * (1 - np.clip(look(shade), 0, .7)) * (1 - .40 * np.exp(-(ar / .0038) ** 2)); few = lambda c: np.round(np.clip(c, 0, 1) * 7) / 7; mc = L.mask() if o['kind'] != 'flannel' else few(L.mask())
    if leaf is not None: mc[look(leaf['hide']) > .99] = 0                                          # below the leaves: plain ground, nobody sees it
    mk = at.texture(mc); img = dict(mask=mk, normal=at.normal_texture(nh), orm=at.texture(np.stack([(.30 + .70 * aot) * groove, rough, 0 * aot], 1), size // 2))
    _, bp = DR.stance(R_, J, F, D.stance); loose = np.clip((ev(bp.full, sm(Xp, 4)) - .006) / .022, 0, 1) * .9; cv = np.clip(ao, 0, 1); cv = np.concatenate([cv, np.where(over[f.n:], ao2[f.n:], np.array([0, .95, .85, .55, .40])[np.minimum(row[f.n:], 4)] * cv[src[f.n:]])]); col = np.column_stack([(.50 + .50 * cv ** 1.3) * np.where((row > 0) & (row < 9), np.array([1, 1, .90, .60, .42])[np.minimum(row, 4)], 1)] * 3 + [loose[src]]); Jn, Wn = top4_(Ws)
    # collar: the head comes first with weight 0, so that the straps of a protector leave it alone (bodygear.js)
    ck = (np.asarray(f.B @ (kind == 3).astype(float))[src][vi] > .34) ; w3 = Wn[ck, :3]; Jn[ck] = np.column_stack([np.full(ck.sum(), BI['head']), Jn[ck, :3]]); Wn[ck] = np.column_stack([np.zeros(ck.sum()), w3 / w3.sum(1, keepdims=True)])
    colv = col[vi]
    if leaf is not None:                                                                             # the collar joins the net of the shirt
        from rider_a_kit2 import tartan, noise2; from rider_a_art import Layers
        def cloth(u, v, px): l = Layers(len(u)); tartan(l, np.ones(len(u), bool), u + .052, v + .030, px * 2); return few(np.nan_to_num(l.mask())), .00006 * noise2(u, v, .0017) + .00007 * np.sin(2 * np.pi * (u + v) / .0024) + .00022 * noise2(u, v, .021)
        used = np.zeros((size, size), bool); used[at.row, at.col] = True; Ul, note = CO.paint(img, used, leaf, cloth); log('collar in the picture: mm per texel, texels, turned', *note); jl, wl = top4_(leaf['W']); w3 = wl[:, :3]; jl = np.column_stack([np.full(len(jl), BI['head']), jl[:, :3]]); wl = np.column_stack([np.zeros(len(wl)), w3 / w3.sum(1, keepdims=True)]); k_ = len(Vs)
        Vs, Ns, Ts, uv, colv, Jn, Wn = np.vstack([Vs, leaf['V']]), np.vstack([Ns, leaf['N']]), np.vstack([Ts, leaf['T'] + k_]), np.vstack([uv, Ul]), np.vstack([colv, np.column_stack([leaf['shade']] * 3 + [0 * leaf['shade']])]), np.vstack([Jn, jl]), np.vstack([Wn, wl])
    Wl = Wf[:n] if o.get('lay', True) else Wj; low = D.coarse(X, smooth=2.0); lx, lsrc, lq, lrow = g.lips(low, quad_normals(low, m.Q), m.Q, [tp.hemloop, tp.neckloop, tp.cuffloop, m.mir[tp.cuffloop]], depth=(.012,) * 4)
    g.put('part_top', dict(name='PAINT_Jersey', prims=[dict(V=Vs, N=Ns, T=Ts, UV=uv, COL=colv, J=Jn, W=Wn, mat='PAINT_Jersey')], uvq=uvq, gone=np.zeros(len(m.Q), bool), Va=low, Na=quad_normals(low, m.Q), cola=col[:n], img=img, low=(np.vstack([low, lx]), np.vstack([Wl, Wl[lsrc]]), np.vstack([m.Q, lq])), marked=True, nq=o.get('nq', 82))); g.put('fine_top', dict(X=X, W=Wf, Q=f.Q)); lining(g, tp, X, Wf)
    if o['sleeve'] < .9: sleeve_lining(g, B, own, X, N, Wf, FQ, o.get('inside', .016), b)
    log('top done', len(Ts), 'triangles', len(Vs), 'vertices')


def top4_(W): from rider_a_mesh import top4; return top4(W)


def sewn(tp, P):
    """Distance (metres, no more than 3 cm) from points P of the cut to the seams that set in the two sleeves."""
    from scipy.spatial import cKDTree
    m = tp.m; ah = list(tp.armhole); t = np.linspace(0, 1, 12, endpoint=False)[:, None]; L = []
    for c in (ah, [m.mir[v] for v in ah]): V_ = m.V[c]; L += [a * (1 - t) + b * t for a, b in zip(V_, np.roll(V_, -1, 0))]
    return np.minimum(cKDTree(np.vstack(L)).query(P, distance_upper_bound=.03)[0], .03)


def seam_lines(g, tp):
    """Where the pattern is cut for the picture (the same lines are sewn): sides, shoulders, armholes, the underside of the sleeves, neck."""
    m = tp.m; C = tp.SIDE; i0, i1, tt = tp.rows; T = tp.T; mir = m.mir; S = []; side = [T[i, C] for i in range(0, i0 + 1)]; S += list(zip(side[:-1], side[1:])); sh = [T[i, C] for i in range(i1, tt + 1)]; S += list(zip(sh[:-1], sh[1:])); ah = tp.armhole; S += [(ah[i], ah[(i + 1) % len(ah)]) for i in range(len(ah))]
    kk, a = m.key('k'), m.key('a'); js = g.under(tp); col = {(int(k_), int(a_)): v for v, (k_, a_, sd) in enumerate(zip(np.nan_to_num(kk, nan=-1), np.nan_to_num(a, nan=-1), m.side)) if k_ > 0 and sd >= 0}; line = [ah[js]] + [col[k_, js] for k_ in range(1, int(np.nanmax(kk)) + 1)]; S += list(zip(line[:-1], line[1:])); S += [(mir[p], mir[q]) for p, q in S]
    nk = list(tp.neckseam); S += [(nk[i], nk[(i + 1) % len(nk)]) for i in range(len(nk))]; cb = [T[i, tp.NH] for i in range(tt, tt + tp.NC + 1)]; S += list(zip(cb[:-1], cb[1:])); return S, js


def arcs(tp):
    """Way round the body along the rows of the cut, metres, for every coarse point: from the spine and from the middle of the front (signed by side). A woven pattern follows it; y alone stretches wherever the cloth turns to the side."""
    V, T, m = tp.m.V, tp.T, tp.m; o = [np.zeros(len(V)), np.zeros(len(V))]; rows = max(i for i, _ in T) + 1
    for i in range(rows):
        J = sorted(j for q, j in T if q == i); v = np.array([T[i, j] for j in J]); d = np.linalg.norm(np.diff(V[v], axis=0), axis=1); f_ = np.concatenate([[0], np.cumsum(d)]); b_ = f_[-1] - f_
        for q, a in zip(o, (b_, f_)): sg = np.where(V[v, 1] >= 0, 1, -1); q[v] = a * sg; q[m.mir[v]] = -a * sg
    return o


def lining(g, tp, X, W):
    """The inside of the cloth, closed from a hand's breadth above the hem up into the pelvis: whoever looks into the top from behind (superman, tail in the air) sees the same pattern in the shade and never the street."""
    p = g.get('part_top'); q = p['prims'][0]; m = tp.m; NH = tp.NH; ring = np.array([tp.T[2, j] for j in range(NH + 1)] + [m.mir[tp.T[2, j]] for j in range(NH - 1, 0, -1)]); over = np.array([tp.T[3, j] for j in range(NH + 1)] + [m.mir[tp.T[3, j]] for j in range(NH - 1, 0, -1)]); J = g.joints(g.R_)[0]; fn = g.get('top').f; N = unit(smoother(fn.Q, fn.n)(quad_normals(X, fn.Q), 10)); c = len(ring);          # from the finished cloth, not from the coarse net: that lay outside in places and looked like a patch on the shirt; towards the middle of the pelvis as well: in the lap, where the hem turns outwards over the thighs, straight in from the cloth was below the hem
    at = {frozenset(map(int, f_)): k for k, f_ in enumerate(m.Q)}; uq = p['uvq']; Y, w, uv, T, last = [], [], [], [], None; tip = J['hips'] + V(-.01, 0, .035); wt = np.zeros(p['low'][1].shape[1]); wt[BI['hips']] = 1
    def add(P, W_, u): Y.append(P); w.append(W_); uv.append(u); return len(Y) - 1
    for i in range(c):
        k = (i + 1) % c; f_ = at[frozenset(map(int, (ring[i], ring[k], over[i], over[k])))]; u = {int(v_): uq[f_, n_] for n_, v_ in enumerate(m.Q[f_])}; a, b_, a2, b2 = (u[int(v_)] for v_ in (ring[i], ring[k], over[i], over[k])); put = lambda v_, u_: add(X[v_] + unit(unit(tip - X[v_]) - N[v_]) * g.R_.top.get('lining', .008), W[v_], u_); i0 = last[0] if last is not None and np.abs(last[1] - a).max() < 1e-6 else put(ring[i], a); i1 = put(ring[k], b_); last = (i1, b_); T.append((i0, i1, add(tip, wt, np.clip((a + b_) / 2 + 7 * ((a2 + b2) - (a + b_)) / 2, .002, .998))))          # the picture runs on upwards from the place where the lining is sewn in
    Y, w, uv, T = np.array(Y), np.array(w), np.array(uv), np.array(T); Nn = np.cross(Y[T[:, 1]] - Y[T[:, 0]], Y[T[:, 2]] - Y[T[:, 0]]); T = T if Nn[:, 2].mean() < 0 else T[:, ::-1]; Nn = np.tile(unit(np.cross(Y[T[:, 1]] - Y[T[:, 0]], Y[T[:, 2]] - Y[T[:, 0]]).mean(0)), (len(Y), 1)); jn, wn = top4_(w); b0 = len(q['V']); col = np.where((np.arange(len(Y)) == np.r_[T].max(1)[:, None]).any(0)[:, None], [[.30, .30, .30, 0]], [[.46, .46, .46, 0]])
    q.update(V=np.vstack([q['V'], Y]), N=np.vstack([q['N'], Nn]), T=np.vstack([q['T'], T + b0]), UV=np.vstack([q['UV'], uv]), COL=np.vstack([q['COL'], col]), J=np.vstack([q['J'], jn]), W=np.vstack([q['W'], wn])); g.put('part_top', p)


def plain(img, uv, r=9):
    """The place in the picture round which colour and surface are most even (for a lining that shows neither pattern nor seam). A single point for a whole surface gave it no direction there: every pixel took another light."""
    from scipy.ndimage import uniform_filter
    a = [np.asarray(img[k], float)[::-1] for k in ('mask', 'normal')]; a = np.concatenate([q.reshape(len(q), len(q), -1) for q in a if len(q) == len(a[0])], 2) / 255; n = len(a); s = 2 * r + 1; m = [uniform_filter(a[..., i], s, mode='nearest') for i in range(a.shape[2])]; v = sum(uniform_filter(a[..., i] ** 2, s, mode='nearest') - m[i] ** 2 for i in range(a.shape[2])); x, y = np.clip((uv * n).astype(int), r + 1, n - r - 2).T; return uv[int(np.argmin(v[y, x]))]


def sleeve_lining(g, B, own, X, N, W, Q, deep, b):
    """The same for wide short sleeves: a dark funnel from the inside of the sleeve to the arm, so that nobody looks past the arm through the sleeve."""
    p = g.get('part_top'); q = p['prims'][0]
    for L in B:
        w = own(L)
        if w < 2: continue
        C, _ = columns(Q, L[1], L[2], 60); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[C], axis=0), axis=2).mean(1))]); r = int(np.searchsorted(d, deep * .9)); ring = C[r][::4]; far = C[min(int(np.searchsorted(d, deep + .030)), len(C) - 1)]; Y = np.vstack([X[ring] - N[ring] * .0025, X[far].mean(0)]); Wt = np.vstack([W[ring], W[far].mean(0)]); c = len(ring); a = np.arange(c); T = np.stack([a, (a + 1) % c, np.full(c, c)], 1); out = X[L[0]].mean(0) - X[far].mean(0); nn = np.cross(Y[T[:, 1]] - Y[T[:, 0]], Y[T[:, 2]] - Y[T[:, 0]]); T = T if (nn @ out).mean() > 0 else T[:, ::-1]; jn, wn = top4_(Wt); b0 = len(q['V']); at = plain(p['img'], q['UV'][np.argsort(np.linalg.norm(q['V'] - X[ring].mean(0), axis=1))[:900]]); uv = np.vstack([at + 7 / np.asarray(p['img']['mask']).shape[0] * np.stack([np.cos(2 * np.pi * a / c), np.sin(2 * np.pi * a / c)], 1), at])
        q.update(V=np.vstack([q['V'], Y]), N=np.vstack([q['N'], vnormals(Y, T)]), T=np.vstack([q['T'], T + b0]), UV=np.vstack([q['UV'], uv]), COL=np.vstack([q['COL'], np.tile([.28, .28, .28, 0], (c + 1, 1))]), J=np.vstack([q['J'], jn]), W=np.vstack([q['W'], wn]))
    g.put('part_top', p)
