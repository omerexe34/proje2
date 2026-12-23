"""The long, straight-lined carbon bike ZIPKIN -> assets/models/bike_t.glb

    PY=python3      # 3.13 with tools/bake/requirements.txt
    $PY tools/blender/bike_t.py                      # everything; --fast, --warm, --parts, --whole and --out as in bike.py
    $PY tools/blender/bike_t.py --kin                # only the table of the rear suspension
    $PY tools/blender/bike_t.py --check              # do parts touch anywhere in the travel?

Fork, wheels, drivetrain, brakes, bar, the atlas and the writer come from bike.py; adopt() hands it the pivots of this frame. New here are the front
triangle, the stays, the rocker, the shock with its mounts, the dropouts, the guards, the chain guide and the livery.

Rear suspension   A Horst link: chain stay L1-L2 (node Link), seat stay with the axle between L2 and U2 (node Swingarm), rocker U1-U2-K on the seat tube (node Rocker).
                  The rocker pushes the shock down into the frame; its lower eye M sits in a slot above the bottom bracket. kin() solves it exactly;
                  src/render/bikeRig.js does the same from extras.rig (kind 'vpp', eye 'upper').
The line          The axis LINE runs from the head tube to the rear axle. Top tube and seat stays both lie on it and share one even taper, so their edges are one edge.
Surfaces          No field, no remesher: every part of the frame is a slab. Its outline in the side view is made of straight lines and true arcs, its section has a top
                  face, a bevel and a side face with rounded creases between them. The side face is a membrane under even pressure (fill()), so light runs along it without a
                  wave. Edges of the outline that are straight stay straight in the mesh. In front of the opening the edges of top tube and down tube go on as creases until they
                  meet in a point (Web), so neither tube shows where the opening ends; the web between them carries the second colour.
Livery            The web is the large point, harpoons run along the tubes. Letters and points are cut into the side faces as outlines (feats of slab()), their edges stay sharp however close the camera comes. The mask is
                  only four plain bands; the uvs keep the true size and run along the tubes, so that weave and flakes of the paint (src/render/shine.js) lie right.
"""
import os, sys, math, hashlib, inspect, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bike as B
import bkit
import frame_kit as FK
from bike import (A, FA, S0, SU, SF, Q, Geo, cat, grid, lathe, sweep, catm, boxg, bolt, plate, circle, round_poly, basis, union, cyl, cylz, boxf, sculpt, face_normals, circ2, cap2, U2, outline, pair, fin, log)

rad, deg = math.radians, math.degrees
V2 = lambda x, y: np.array([x, y], float)

# ======================================================================================================================
# Pivots (side view, suspension extended)
# ======================================================================================================================
L1 = V2(-.0119, .0920)                               # main pivot: chain stay on the frame
L2 = V2(-.3802, -.0239)                              # chain stay on the dropout, in front of the axle
U1 = V2(-.0311, .2208)                               # rocker on the seat tube
U2_ = V2(-.1312, .2269)                              # rocker: seat stay
K = V2(.0181, .2750)                                 # rocker: upper eye of the shock
M = V2(.0304, .0630)                                 # shock on the frame
TRAVEL = .200


def rot2(q, o, a): c, s = math.cos(a), math.sin(a); d = np.asarray(q) - o; return np.array([o[0] + c * d[0] - s * d[1], o[1] + s * d[0] + c * d[1]])


def pose(a):
    """Chain stay turned by a (radians, clockwise negative) -> dict of the moved points and the angles of seat stay, rocker and shock."""
    l = rot2(L2, L1, a); d0, ru = np.hypot(*(U2_ - L2)), np.hypot(*(U2_ - U1)); d = U1 - l; D = np.hypot(*d); q = (D * D + d0 * d0 - ru * ru) / (2 * D); h = math.sqrt(max(d0 * d0 - q * q, 0))
    v, w = U2_ - L2, U1 - L2; s = np.sign(w[0] * v[1] - w[1] * v[0]); u = l + (q * d + s * h * np.array([-d[1], d[0]])) / D; an = lambda p: math.atan2(p[1], p[0]); wr = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
    th, up = wr(an(u - l) - an(v)), wr(an(u - U1) - an(U2_ - U1)); k = rot2(K, U1, up); return dict(a=a, l=l, k=k, u=u, th=th, ax=rot2(A, L2, th) + l - L2, up=up, sh=wr(an(k - M) - an(K - M)), len=float(np.hypot(*(k - M))))


def kin(rear):
    """The pose in which the rear axle has risen by `rear`."""
    lo, hi = -1.2, 0.0
    for a in np.linspace(0, -1.2, 90):                                      # the first crossing, then halving
        if pose(a)['ax'][1] - A[1] >= rear: lo = a; break
        hi = a
    for _ in range(50):
        m = (lo + hi) / 2
        if pose(m)['ax'][1] - A[1] >= rear: lo = m
        else: hi = m
    return pose((lo + hi) / 2)


def kin_table():
    t = np.linspace(0, TRAVEL, 21); r = [kin(x) for x in t]; s = np.array([q['len'] for q in r]); lr = 1 / -np.gradient(s, t); d = math.degrees
    print(' travel  leverage  shock   axle x   seat stay  chain stay  rocker  shock angle')
    for x, q, l in zip(t, r, lr): print(f"{x * 1000:6.0f}  {l:7.2f}  {q['len'] * 1000:6.1f}  {q['ax'][0] * 1000:7.1f}  {d(q['th']):6.1f}  {d(q['a']):8.1f}  {d(q['up']):8.1f}  {d(q['sh']):6.1f}")
    print(f'stroke {1000 * (s[0] - s[-1]):.1f} mm, eye to eye {1000 * s[0]:.1f} mm, chain {B.N_LINKS} links')


# ======================================================================================================================
# Straight lines
# ======================================================================================================================
class Ln:
    """A directed line of the side view; n points to its left."""
    def __init__(s, p, d): s.p = np.asarray(p, float); d = np.asarray(d, float); s.d = d / np.hypot(*d); s.n = V2(-s.d[1], s.d[0])
    def off(s, h): return Ln(s.p + s.n * h, s.d)
    def at(s, t, h=0.0): return s.p + s.d * t + s.n * h
    def of(s, q): v = np.asarray(q, float)[..., :2] - s.p; return v @ s.d, v @ s.n                  # along, left


def thru(a, b): return Ln(a, np.subtract(b, a))


def meet(a, b): t = np.linalg.solve(np.stack([a.d, -b.d], 1), b.p - a.p)[0]; return a.p + a.d * t


def tangent(c0, r0, c1, r1):
    """Line from circle to circle that has both on its left."""
    d = np.subtract(c1, c0); f = math.atan2(d[1], d[0]) - math.asin((r1 - r0) / np.hypot(*d)); e = V2(math.cos(f), math.sin(f)); return Ln(np.asarray(c0) - V2(-e[1], e[0]) * r0, e)


HEAD = V2(.4760, .5840); TAIL = V2(-.4400, .0459)
LINE = thru(TAIL, HEAD)                              # the one line: rear axle to head tube
L_HEAD = LINE.of(HEAD)[0]
half = lambda s: .0112 + (.0262 - .0112) * s / L_HEAD                          # half height of stay and top tube along it, one even taper


# ======================================================================================================================
# Slabs: outline, section, membrane
# ======================================================================================================================
def sec(w, a, b, ct=.0006, cb=.0007, k=7.0):
    """Section at a corner of the outline: half width of the side faces, half width of the top face, depth of the bevel, crown of top face and bevel, pressure under the side face (1/m)."""
    return np.array([w, a, b, ct, cb, k], float)


class Path:
    """Closed outline from corners (point, radius, section), material on the left: straight lines and true arcs. Per vertex P, N (outwards), S (section); per column `edge`: number of the straight edge, -1 - i on the arc of corner i."""
    def __init__(s, corners, step=.070, arc=14.0, bend=None):
        C = [np.asarray(c[0], float) for c in corners]; R = [max(float(c[1]), 6e-4) for c in corners]; S = [np.asarray(c[2], float) for c in corners]; n = len(C); un = lambda v: v / np.hypot(*v); right = lambda e: V2(e[1], -e[0])
        E = [un(C[(i + 1) % n] - C[i]) for i in range(n)]; Ls = [float(np.hypot(*(C[(i + 1) % n] - C[i]))) for i in range(n)]; turn = [math.atan2(E[i - 1][0] * E[i][1] - E[i - 1][1] * E[i][0], E[i - 1] @ E[i]) for i in range(n)]; q = [r * math.tan(abs(t) / 2) for r, t in zip(R, turn)]
        for i in range(n):
            if q[i] + q[(i + 1) % n] > Ls[i] + 1e-6: raise SystemExit(f'outline: corners {i} and {(i + 1) % n} need {1000 * (q[i] + q[(i + 1) % n]):.1f} mm, the edge has {1000 * Ls[i]:.1f}')
        P_, N_, S_, ed = [], [], [], []; s.corner = []
        for i in range(n):
            j = (i + 1) % n; e0, e1 = E[i - 1], E[i]; p0, p1 = C[i] - e0 * q[i], C[i] + e1 * q[i]; sg = 1 if turn[i] > 0 else -1; m = max(1, math.ceil(abs(deg(turn[i])) / min(arc, 2 * deg(math.acos(max(.5, 1 - .00013 / R[i])))))) if abs(turn[i]) > .002 else 0
            s0 = S[i] + (S[i - 1] - S[i]) * q[i] / Ls[i - 1]; s1 = S[i] + (S[j] - S[i]) * q[i] / Ls[i]; c = p0 - right(e0) * R[i] * sg; first = len(P_)
            for k in range(m + 1 if m else 1):
                a = turn[i] * (k / m if m else .5); nn = rot2(right(e0), V2(0, 0), a); P_.append(c + nn * R[i] * sg if m else C[i]); N_.append(nn); S_.append(s0 + (s1 - s0) * (k / m if m else .5)); ed.append(-1 - i)
            ed[-1] = i; s.corner.append((first, len(P_), R[i], sg, e0, e1)); l = Ls[i] - q[i] - q[j]; k_ = max(1, math.ceil(l / step)); T_ = [k / k_ for k in range(1, k_)]
            if bend is not None:                                            # columns only where the stay bends sideways
                x = lambda u: C[i][0] + (C[j][0] - C[i][0]) * (q[i] + l * u) / Ls[i]; T_ = [0.0, 1.0]; stack = [(0.0, 1.0)]
                while stack:
                    a, b = stack.pop(); w = max(abs(bend(x(a + (b - a) * u)) - bend(x(a)) - (bend(x(b)) - bend(x(a))) * u) for u in (.25, .5, .75))
                    if w > .00016 and (b - a) * l > .012: T_.append((a + b) / 2); stack += [(a, (a + b) / 2), ((a + b) / 2, b)]
                T_ = sorted(T_)[1:-1]
            for u in T_: t = (q[i] + l * u) / Ls[i]; P_.append(C[i] + (C[j] - C[i]) * t); N_.append(right(e1)); S_.append(S[i] + (S[j] - S[i]) * t); ed.append(i)
        s.P, s.N, s.S, s.edge = np.array(P_), np.array(N_), np.array(S_), np.array(ed); s.C, s.E = C, E
        d = np.linalg.norm(np.roll(s.P, -1, 0) - s.P, axis=1); s.s = np.r_[0, np.cumsum(d)]                              # arc length, one more than vertices

    def inset(s, d):
        """The outline moved inwards by d (per vertex). Sharp corners keep one point instead of folding over."""
        d = np.broadcast_to(d, (len(s.P),)).astype(float); X = s.P - s.N * d[:, None]; n = len(s.P)
        for i, (a, b, r, sg, e0, e1) in enumerate(s.corner):
            if sg < 0 or r >= max(d[a], d[b - 1]) or b - a < 2: continue
            m = meet(Ln(X[a], e0), Ln(X[b - 1], e1)); X[a:b] = m; j = a - 1
            while s.edge[j] == (i - 1) % len(s.corner) and (X[j] - m) @ e0 > 0: X[j] = m; j -= 1
            j = b
            while s.edge[j % n] == i and (X[j % n] - m) @ e1 < 0: X[j % n] = m; j += 1
        return X


def inside(loops, p):
    """Even-odd test of points against closed loops."""
    from matplotlib.path import Path as Mp
    r = np.zeros(len(p), bool)
    for l in loops: r ^= Mp(np.r_[l, l[:1]]).contains_points(p)
    return r


def cdt(P_, E):
    """Constrained Delaunay triangles of points and edges."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    v, _, f, *_ = delaunay_2d_cdt([Vector(q) for q in np.asarray(P_).tolist()], [tuple(e) for e in np.asarray(E).tolist()], [], 0, 1e-7, False); return np.array([q[:] for q in v]), np.array(f, int)


class Membrane:
    """Side face: a skin over the area between the loops, held at height z along them and pressed outwards. Solved on fine triangles, read with value and slope."""
    def __init__(s, loops, zs, ks, h=.003):
        from scipy.spatial import Delaunay, cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve
        X, Z, Kb = [], [], []
        for l, z, k in zip(loops, zs, ks):
            d = np.linalg.norm(np.roll(l, -1, 0) - l, axis=1); m = np.maximum(1, np.ceil(d / h)).astype(int); i = np.repeat(np.arange(len(l)), m); t = np.concatenate([np.arange(q) / q for q in m]); j = (i + 1) % len(l); f = lambda a: a[i] + (a[j] - a[i]) * (t[:, None] if a.ndim > 1 else t); X.append(f(l)); Z.append(f(np.asarray(z))); Kb.append(f(np.asarray(k)))
        X, Z, Kb = np.concatenate(X), np.concatenate(Z), np.concatenate(Kb); _, u = np.unique(np.round(X / 2e-6).astype(np.int64), axis=0, return_index=True); X, Z, Kb = X[u], Z[u], Kb[u]; nb = len(X); lo, hi = X.min(0), X.max(0)
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h * .866)); gx = gx + (np.arange(gx.shape[0]) % 2)[:, None] * h / 2; g = np.stack([gx.ravel(), gy.ravel()], 1); g = g[inside(loops, g)]; g = g[cKDTree(X).query(g)[0] > h * .62]
        P_ = np.concatenate([X, g]); F = Delaunay(P_).simplices; c = P_[F].mean(1); F = F[inside(loops, c)]; a, b, c = P_[F[:, 0]], P_[F[:, 1]], P_[F[:, 2]]; ar = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2; ok = np.abs(ar) > 1e-10; F, a, b, c, ar = F[ok], a[ok], b[ok], c[ok], np.abs(ar[ok])
        e = np.stack([c - b, a - c, b - a], 1); L = np.einsum('mik,mjk->mij', e, e) / (4 * ar)[:, None, None]; n = len(P_); I, J = np.repeat(F, 3, 1).ravel(), np.tile(F, 3).ravel(); A_ = coo_matrix((L.ravel(), (I, J)), (n, n)).tocsr(); fr = np.arange(nb, n)
        used = np.zeros(n, bool); used[F.ravel()] = True; fr = fr[used[fr]]; A_ff, A_fb = A_[fr][:, fr].tocsc(), A_[fr][:, :nb]; k = np.zeros(n); k[:nb] = Kb; k[fr] = spsolve(A_ff, -A_fb @ Kb); f = np.bincount(F.ravel(), np.repeat(k[F].mean(1) * ar / 3, 3), minlength=n)
        z = np.zeros(n); z[:nb] = Z; z[fr] = spsolve(A_ff, f[fr] - A_fb @ Z); keep = used | (np.arange(n) < nb); s.P, s.z = P_[keep], z[keep]; s.tree = cKDTree(s.P)

    def __call__(s, q, m=18):
        """-> height, slope (dz/dx, dz/dy) at points q, from a parabola through the nearest nodes."""
        q = np.asarray(q, float); d, i = s.tree.query(q, m); w = np.exp(-(d / (d[:, -1:] * .55)) ** 2); v = (s.P[i] - q[:, None]) / 1e-2; M_ = np.stack([np.ones(d.shape), v[..., 0], v[..., 1], v[..., 0] ** 2, v[..., 0] * v[..., 1], v[..., 1] ** 2], -1) * w[..., None]
        G = np.einsum('nki,nkj->nij', M_, M_) + np.eye(6) * 1e-9; r = np.linalg.solve(G, np.einsum('nki,nk->ni', M_, s.z[i] * w)[..., None])[..., 0]; return r[:, 0], r[:, 1:3] / 1e-2


BARS = np.array([(1, 1, 1), (2, 2, .4), (2, .4, 2), (.4, 2, 2)]) / np.array([[3], [4.4], [4.4], [4.4]])
_nrm = lambda g: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(np.c_[-g, np.ones(len(g))])


def off_by(mem, X, F, z, N):
    """How far normals and heights inside every triangle are from the membrane, at four points of each."""
    zz, gg = mem(np.einsum('bk,mkj->mbj', BARS, X[F]).reshape(-1, 2)); n1 = _nrm(gg).reshape(-1, 4, 3); n0 = np.einsum('bk,mkj->mbj', BARS, N[F]); n0 /= np.linalg.norm(n0, axis=2, keepdims=True); return np.linalg.norm(n1 - n0, axis=2), np.abs(zz.reshape(-1, 4) - np.einsum('bk,mk->mb', BARS, z[F]))


def flipped(mem, X, F, z, N, fixed, turns=10):
    """Turns edges between two triangles wherever light then runs truer: triangles stretch along the tubes."""
    area = lambda T: np.abs((X[T[:, 1], 0] - X[T[:, 0], 0]) * (X[T[:, 2], 1] - X[T[:, 0], 1]) - (X[T[:, 1], 1] - X[T[:, 0], 1]) * (X[T[:, 2], 0] - X[T[:, 0], 0])) / 2
    cost = lambda T: (off_by(mem, X, T, z, N)[0] ** 2).mean(1) * area(T); cr = lambda a, b, c: (X[b, 0] - X[a, 0]) * (X[c, 1] - X[a, 1]) - (X[b, 1] - X[a, 1]) * (X[c, 0] - X[a, 0])
    F = F.copy(); w = cr(F[:, 0], F[:, 1], F[:, 2]) < 0; F[w] = F[w][:, ::-1]; C = cost(F); seen = {}
    for _ in range(turns):
        e = {}; Q = []
        for t, f in enumerate(F.tolist()):
            for k in range(3):
                a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
                if (b, a) in e: t2, d = e[b, a]; Q.append((t, t2, a, b, c, d)) if (min(a, b), max(a, b)) not in fixed else None
                e[a, b] = (t, c)
        Q = np.array(Q); t, t2, a, b, c, d = Q.T; ok = (cr(a, d, c) > 1e-9) & (cr(d, b, c) > 1e-9); Q = Q[ok]; t, t2, a, b, c, d = Q.T; T1, T2 = np.stack([a, d, c], 1), np.stack([d, b, c], 1); thin = lambda T: 2 * area(T) / np.linalg.norm(X[T] - np.roll(X[T], 1, 1), axis=2).max(1) < .0006
        key = [tuple(q) for q in Q[:, 2:].tolist()]; new = np.array([k not in seen for k in key], bool)
        if new.any():
            v = np.stack([cost(T1[new]), cost(T2[new])], 1); bad = thin(T1[new]) | thin(T2[new]); v[bad] = 1
            for k, q in zip([k for k, m in zip(key, new) if m], v.tolist()): seen[k] = q
        v = np.array([seen[k] for k in key]); gain = C[t] + C[t2] - v.sum(1); used, n = np.zeros(len(F), bool), 0
        for i in np.argsort(-gain):
            if gain[i] < 1e-12: break
            if used[t[i]] or used[t2[i]]: continue
            used[t[i]] = used[t2[i]] = True; F[t[i]], F[t2[i]] = T1[i], T2[i]; C[t[i]], C[t2[i]] = v[i]; n += 1
        if n < 2: break
    return F


def settle(mem, X, F, N, keep=.04):
    """Corner normals so that the normals BETWEEN the corners fit the membrane best (least squares over the area), instead of only the corners themselves."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    b = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)], float); b = (b + .4) / 5.2; m = len(b); a = X[F]; ar = np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])) / 2 + 1e-9
    _, g = mem(np.einsum('bk,mkj->mbj', b, a).reshape(-1, 2)); n1 = _nrm(g).reshape(-1, m, 3); n = len(X); L = np.einsum('bi,bj->ij', b, b) / m; I, J = np.repeat(F, 3, 1).ravel(), np.tile(F, 3).ravel(); M_ = coo_matrix(((ar[:, None] * L.ravel()).ravel(), (I, J)), (n, n)).tocsr(); R = np.zeros((n, 3))
    q = np.einsum('bi,mbj,m->mij', b, n1, ar / m); [np.add.at(R, F[:, i], q[:, i]) for i in range(3)]; D = diags(keep * np.asarray(M_.sum(1)).ravel() + 1e-12); out = spsolve((M_ + D).tocsc(), R + D @ N); return out / np.linalg.norm(out, axis=1, keepdims=True)


def fill(loops, zs, ks, feats=(), tol=(.010, .00012), rounds=9, h=.003):
    """Triangles of the side face: coarse where the membrane is even, finer where its slope turns. feats: polygons (or open lines) that must be edges of the mesh.
    -> points (n,2), F, height, normals (n,3)"""
    mem = Membrane(loops, zs, ks, h); P_, E = [], []
    for l in loops: n = len(P_); P_ += l.tolist(); E += [(n + i, n + (i + 1) % len(l)) for i in range(len(l))]
    for f in feats:
        f = np.asarray(f, float); d = np.linalg.norm(np.roll(f, -1, 0) - f, axis=1); d[-1] *= len(f) > 2; k = np.maximum(1, np.ceil(d / .055 - .2)).astype(int); f = np.concatenate([f[i] + (f[(i + 1) % len(f)] - f[i]) * (np.arange(k[i]) / k[i])[:, None] for i in range(len(f))]); n = len(P_); P_ += f.tolist(); E += [(n + i, n + i + 1) for i in range(len(f) - 1)] + ([(n + len(f) - 1, n)] if len(f) > 2 else [])
    P_ = np.array(P_); extra = np.zeros((0, 2)); fixed = {(min(a, b), max(a, b)) for a, b in E}
    for r in range(rounds):
        X, F = cdt(np.concatenate([P_, extra]), E); F = F[inside(loops, X[F].mean(1))]; z, g = mem(X); N = _nrm(g)
        if len(X) == len(P_) + len(extra): F = flipped(mem, X, F, z, N, fixed)
        if r == rounds - 1: break
        en, ez = (q.max(1) for q in off_by(mem, X, F, z, N)); a = X[F]; ar = np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])) / 2; le = np.linalg.norm(a - np.roll(a, 1, 1), axis=2).max(1); bad = ((en > tol[0]) | (ez > tol[1])) & (ar > 7e-6) & (2 * ar / le > .0035)
        if not bad.any(): break
        c = a[bad].mean(1); s_ = np.maximum(en[bad] / tol[0], ez[bad] / tol[1]); o = np.argsort(-s_); pick = []
        for i in o:                                                         # never two new points close together
            if all(np.hypot(*(c[i] - q)) > .0065 for q in pick): pick.append(c[i])
        extra = np.concatenate([extra, np.array(pick)])
    return X, F, z, settle(mem, X, F, N)


class Soup:
    """Triangles with everything the livery needs: X (m,3,8) = position, normal, length along the tube and height across it; tag (m,): what they belong to."""
    def __init__(s, X, tag): s.X, s.tag = np.asarray(X, float), np.asarray(tag, int)
    @staticmethod
    def join(L): L = [q for q in L if len(q.X)]; return Soup(np.concatenate([q.X for q in L]), np.concatenate([q.tag for q in L]))
    def shear(s, zm):
        """Moves everything sideways by zm(x) (and turns the normals with it): the slab becomes a bent stay."""
        x = s.X[..., 0]; e = 5e-4; d = (zm(x + e) - zm(x - e)) / (2 * e); s.X[..., 2] += zm(x); n = s.X[..., 3:6]; n[..., 0] -= d * n[..., 2]; n /= np.linalg.norm(n, axis=-1, keepdims=True); return s
    def mirror(s): X = s.X[:, ::-1].copy(); X[..., 2] *= -1; X[..., 5] *= -1; return Soup(X, s.tag.copy())
    def geo(s): return Geo(s.X[..., :3].reshape(-1, 3), np.arange(len(s.X) * 3).reshape(-1, 3), s.X[..., 3:6].copy())


class Web:
    """Where two tubes run together in front of an opening: their inner edges go on dead straight as creases until they meet in a point, the web between them is a face of its own.
    So the light on both tubes does not notice the end of the opening. at: number of the corner of the opening; z, k: height and pressure at the point; hollow: pressure under the web; skip: steps of the arc that the soft crease takes."""
    def __init__(s, path, at, z, k, hollow=-3.0, skip=2, step=.045): s.p, s.i, s.z, s.k, s.hollow, s.skip, s.step = path, at, z, k, hollow, skip, step

    def split(s, l, z, k):
        """Loop of the opening with heights and pressures -> the same for the tubes, for the web, and the ladder of points (tube side, web side) along both creases."""
        a0, b0, *_ = s.p.corner[s.i]; n = len(l); near = lambda i: int(np.argmin(np.linalg.norm(l - (s.p.P[i] - s.p.N[i] * (s.p.S[i, 2] + .0015)), axis=1))); a, b = near(a0), near(b0 - 1); e0, e1 = l[a] - l[a - 1], l[b] - l[(b + 1) % n]
        assert 0 < a < b < n - 1, (a, b, n); tip = meet(Ln(l[a], e0), Ln(l[b], e1)); a1, b1 = a + s.skip, b - s.skip; tip2 = meet(Ln(l[a1], e0), Ln(l[b1], e1)); m = max(2, round(float(np.linalg.norm(tip - l[a])) / s.step)); t = np.linspace(0, 1, m + 1)[:, None]
        rail = lambda p0, p1: p0 + (p1 - p0) * t; r1, r2, w1, w2 = rail(l[a], tip), rail(l[b], tip), rail(l[a1], tip2), rail(l[b1], tip2); t = t[:, 0]; f = lambda v, i, e: v[i] + (e - v[i]) * t
        tubes = (np.r_[l[:a], r1, r2[-2::-1], l[b + 1:]], np.r_[z[:a], f(z, a, s.z), f(z, b, s.z)[-2::-1], z[b + 1:]], np.r_[k[:a], f(k, a, s.k), f(k, b, s.k)[-2::-1], k[b + 1:]])
        web = (np.r_[l[a1:b1], w2, w1[-2:0:-1]], np.r_[z[a1:b1], f(z, b1, s.z), f(z, a1, s.z)[-2:0:-1]]); web = (*web, np.full(len(web[0]), s.hollow)); arcs = [(l[a:a1 + 1], z[a:a1 + 1]), (l[b1:b + 1][::-1], z[b1:b + 1][::-1])]
        o = s.p.P[a0] - s.p.N[a0] * s.p.corner[s.i][2] * s.p.corner[s.i][3]; s.face, s.cone = web[0], np.array([o, o + (l[a1] - o) * 4, o + (tip - o) * 1.5, o + (l[b1] - o) * 4])
        return tubes, web, [(r1, w1, arcs[0]), (r2, w2, arcs[1])]

    def zone(s, P_, tag):
        """Which triangles belong to the web: its face and the rounded edge of the opening between the creases."""
        q = np.asarray(P_)[:, :2]; side = tag % 10 == SIDE; return np.where(side, inside([s.face], q), (tag // 100 % 10 == 1) & inside([s.cone], q) & (np.linalg.norm(q - s.cone[0], axis=1) < .06))

    def fill(s, loops, zs, ks, feats, tol, h):
        """As fill(), for the tubes and the web together."""
        from scipy.spatial import cKDTree
        tu, we, rails = s.split(loops[1], zs[1], ks[1]); A_ = fill([loops[0], tu[0]], [zs[0], tu[1]], [ks[0], tu[2]], feats, tol, h=h); W_ = fill([we[0]], [we[1]], [we[2]], (), tol, h=h); na = len(A_[0]); X, z, N = (np.concatenate([A_[i], W_[i]]) for i in (0, 2, 3)); F = [A_[1], W_[1] + na]; ta, tw = cKDTree(A_[0]), cKDTree(W_[0]); f = []
        for r, w, (arc, za) in rails:
            i, j = ta.query(r)[1], tw.query(w)[1] + na; f += [q for m in range(len(r) - 1) for q in ((i[m], i[m + 1], j[m + 1]), (i[m], j[m + 1], j[m]))]; mid = len(X) + np.arange(len(arc) - 2); o = np.linalg.norm(arc - arc[0], axis=1) ** 2; o = (o / o[-1])[1:-1, None]; n = N[i[0]] * (1 - o) + N[j[0]] * o
            X, z, N = np.r_[X, arc[1:-1]], np.r_[z, za[1:-1]], np.r_[N, n / np.linalg.norm(n, axis=1, keepdims=True)]; fan = [*mid, j[0]]; f += [(i[0], p_, q_) for p_, q_ in zip(fan[:-1], fan[1:])]
        return X, np.concatenate([*F, np.array(f)]), z, N


TOP, BEV, SIDE = 0, 1, 2                              # tag = kind + 10 * (0 right, 1 left) + 100 * outline + 1000 * straight edge (999: arc)


def slab(paths, feats=((), ()), r1=.0030, r2=.0034, sg=.13, sides=(True, True), tol=(.012, .0002), h=.003, frame=None, mid=False, plain=0, web=None):
    """Solid from outlines (first the outer one, then the openings). feats: polygons cut into the right and the left side face. plain: this side (1 right, -1 left) gets soft creases without rows of their own. frame(xy) -> length along, height across for the uvs of the side faces."""
    out = []; loops, zb, kb = [], [], []; flat = lambda a: a.reshape(-1)
    for ip, p in enumerate(paths):
        w, a, b, ct, cb, k = p.S.T; l = np.hypot(b, w - a); be = np.arctan2(b, w - a); ga = np.arctan(4 * cb / l); al = np.arctan(2 * ct / a); d1 = np.minimum(np.minimum(r1 * np.tan(np.maximum(be - ga - al, .02) / 2), .35 * a), .3 * l); d2 = np.minimum(r2 * np.tan(np.maximum(math.pi / 2 - sg - be - ga, .02) / 2), .3 * l); rows = []
        def row(o, z, an): q = p.P + p.N * np.maximum(o, 0)[:, None] if (o >= 0).all() else p.inset(-o); rows.append((np.c_[q, z], np.c_[p.N * np.cos(an)[:, None], np.sin(an)]))
        z1 = a - d1; row(ct, 0 * a, 0 * a); row(np.maximum(ct * (1 - (z1 / a) ** 2), 0), z1, np.arctan(2 * ct * z1 / a ** 2)); nb = np.stack([np.cos(be), np.sin(be)], 1)
        for u in ((d1 / l, np.full(len(l), .5), 1 - d2 / l) if mid else (d1 / l, 1 - d2 / l)): e = 4 * cb * u * (1 - u); row(-b * u + nb[:, 0] * e, a + (w - a) * u + nb[:, 1] * e, be - ga * (1 - 2 * u))
        q = p.inset(b + d2); keep = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1) > 2e-6; loops.append(q[keep]); zb.append(w[keep]); kb.append(k[keep]); p.rows, p.q5 = rows, q; acr = np.array([0 * a, z1, a, *([a + l * .5] if mid else []), a + l, a + l + d2]); nr = len(rows)                                   # how far across, for the uvs
        for i in range(nr - 1):                                             # top face and bevel, both sides
            for s_ in (1, -1):
                i1 = i + 1
                if not sides[0 if s_ > 0 else 1] or s_ == plain and i > 0: continue
                if s_ == plain: i1 = 2
                (P0, N0), (P1, N1) = rows[i], rows[i1]; j = np.arange(len(P0)); j2 = (j + 1) % len(j); f3 = np.array([1, 1, s_]); vtx = lambda R, N_, jj, wrap, r_: np.c_[R[jj] * f3, N_[jj] * f3, (p.s[1:] if wrap else p.s[:-1]), s_ * acr[r_]]; A0, A1, B0, B1 = vtx(P0, N0, j, 0, i), vtx(P0, N0, j2, 1, i), vtx(P1, N1, j, 0, i1), vtx(P1, N1, j2, 1, i1)
                T = np.concatenate([np.stack([A0, A1, B1], 1), np.stack([A0, B1, B0], 1)]); T = T if s_ > 0 else T[:, ::-1]; T = T if True else T; ed = np.where(p.edge >= 0, p.edge, 999); kind = TOP if i == 0 else BEV; tag = kind + (0 if s_ > 0 else 10) + 100 * ip + 1000 * np.r_[ed, ed]; out.append((T, tag))
        p.last = {s_: (rows[2 if s_ == plain else -1], np.array([*acr[:3], acr[-1]]) if s_ == plain else acr) for s_ in (1, -1)}
    mem = None
    for s_ in (1, -1):
        if not sides[0 if s_ > 0 else 1]: continue
        X, F, z, N = (web.fill if web else fill)(loops, zb, kb, feats[0 if s_ > 0 else 1], tol, h=h); uv = np.stack(frame(X), 1) if frame else X; V_ = np.c_[X, s_ * z, N * [1, 1, s_], uv]; T = V_[F]; n = np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3])[:, 2] * s_ < 0; T[n] = T[n][:, ::-1]; out.append((T, np.full(len(T), SIDE + (0 if s_ > 0 else 10))))
        # the rounded crease between bevel and side face takes its inner normals from the membrane
        from scipy.spatial import cKDTree
        tr = cKDTree(X)
        for ip, p in enumerate(paths):
            (P4, N4), acr = p.last[s_]; q = p.q5; nn = N[tr.query(q)[1]]; w = p.S[:, 0]; P5 = np.c_[q, w]; j = np.arange(len(q)); j2 = (j + 1) % len(j); f3 = np.array([1, 1, s_]); A0, A1, B0, B1 = (np.c_[R[jj] * f3, N_[jj] * f3, ss, np.full(len(q), 0.0) + s_ * acr[r_]] for R, N_, jj, ss, r_ in ((P4, N4, j, p.s[:-1], -2), (P4, N4, j2, p.s[1:], -2), (P5, nn, j, p.s[:-1], -1), (P5, nn, j2, p.s[1:], -1)))
            T1 = np.stack([A0, A1, B1], 1); ed = np.where(p.edge >= 0, p.edge, 999); T2, e2 = [], []
            for i in range(len(q)):                                         # points of the side face between two columns
                d = q[j2[i]] - q[i]; l2 = d @ d
                if l2 < 1e-12: continue
                t = (X - q[i]) @ d / l2; o = np.abs((X - q[i]) @ V2(-d[1], d[0])) / math.sqrt(l2); m = np.flatnonzero((t > 1e-5) & (t < 1 - 1e-5) & (o < 2e-7 + 1e-9)); m = m[np.argsort(t[m])]; pts = [B0[i], *[np.r_[X[k_], s_ * z[k_], N[k_] * f3, B0[i, 6] + (B1[i, 6] - B0[i, 6]) * t[k_], B0[i, 7]] for k_ in m], B1[i]]
                for a_, b_ in zip(pts[:-1], pts[1:]): T2.append(np.stack([A0[i], b_, a_])); e2.append(ed[i])
            T = np.concatenate([T1, np.array(T2)]); out.append((T, BEV + (0 if s_ > 0 else 10) + 100 * ip + 1000 * np.r_[ed, np.array(e2)]))
    X = np.concatenate([q[0] for q in out]); tag = np.concatenate([q[1] for q in out]); a = np.linalg.norm(np.cross(X[:, 1, :3] - X[:, 0, :3], X[:, 2, :3] - X[:, 0, :3]), axis=1) > 1e-10; X, tag = X[a], tag[a]
    fn = np.cross(X[:, 1, :3] - X[:, 0, :3], X[:, 2, :3] - X[:, 0, :3]); flip = np.einsum('ij,ij->i', fn, X[..., 3:6].sum(1)) < 0; X[flip] = X[flip][:, ::-1]; return Soup(X, tag)


def slice_soup(s, f):
    """Cuts every triangle along f(points) = 0; f is linear, so the new edge is straight and neighbours meet in the same points."""
    d = f(s.X[..., :3]); d = np.where(np.abs(d) < 2e-6, 0, d); m = (d.min(1) < 0) & (d.max(1) > 0)
    if not m.any(): return s
    X, D, T = s.X[m], d[m], s.tag[m]; out, tag = [s.X[~m]], [s.tag[~m]]; sg = np.sign(D); mix = lambda A_, B_, a, b: A_ + (B_ - A_) * (a / (a - b))[:, None]; roll = lambda k: (np.take_along_axis(X, ((k[:, None] + np.arange(3)) % 3)[..., None], 1), np.take_along_axis(D, (k[:, None] + np.arange(3)) % 3, 1))
    z = (sg == 0).any(1); k = np.where(z, np.argmax(sg == 0, 1), np.argmax(sg * -np.sign(sg.sum(1, keepdims=True)), 1)); Y, E = roll(k); a = z
    if a.any(): p = mix(Y[a, 1], Y[a, 2], E[a, 1], E[a, 2]); out += [np.stack([Y[a, 0], Y[a, 1], p], 1), np.stack([Y[a, 0], p, Y[a, 2]], 1)]; tag += [T[a], T[a]]
    a = ~z
    if a.any(): p, q = mix(Y[a, 0], Y[a, 1], E[a, 0], E[a, 1]), mix(Y[a, 0], Y[a, 2], E[a, 0], E[a, 2]); out += [np.stack([Y[a, 0], p, q], 1), np.stack([p, Y[a, 1], Y[a, 2]], 1), np.stack([p, Y[a, 2], q], 1)]; tag += [T[a]] * 3
    X = np.concatenate(out); X[..., 3:6] /= np.linalg.norm(X[..., 3:6], axis=-1, keepdims=True); return Soup(X, np.concatenate(tag))


def shrink(P_, d):
    """Closed polygon (counter-clockwise) moved inwards by d, corners mitred."""
    e = np.roll(P_, -1, 0) - P_; n = np.stack([-e[:, 1], e[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); m = n + np.roll(n, 1, 0); return P_ + m * (d / np.maximum(.4, (m * n).sum(1)))[:, None]


def rounded(corners, arc=20.0):
    """Closed outline from (point, radius), counter-clockwise."""
    e = sec(1, .5, .1); return Path([(q, r, e) for q, r in corners], step=1.0, arc=arc).P


def mill(out, z0, z1, cham=.0008, holes=(), pockets=(), hc=.0004, back=True, angle=30, rims=False):
    """Plate cut from solid (with rims: body and chamfers apart, for a machined edge): chamfered outline, chamfered holes, pockets (outline, depth, islands, windows) with wall and floor on the side z1."""
    V, F, W = [], [], []; add = lambda v, f, w=0: (F.append(np.asarray(f, int) + sum(map(len, V))), V.append(np.asarray(v, float)), W.append(np.full(len(f), w)))
    def band(P0, h0, P1, h1, flip=False): n = len(P0); i = np.arange(n); j = (i + 1) % n; f = np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]); add(np.r_[np.c_[P0, np.full(n, h0)], np.c_[P1, np.full(n, h1)]], f[:, ::-1] if flip else f, 1 if abs(h1 - h0) < .0024 and np.abs(P1 - P0).max() > 1e-6 else 0)
    def cap(loops, z, up): P_ = np.concatenate(loops); E, o = [], 0; [E.extend((o_ + i, o_ + (i + 1) % len(l)) for i in range(len(l))) for l, o_ in zip(loops, np.cumsum([0] + [len(l) for l in loops[:-1]]))]; X, f = cdt(P_ * 50, E); X = X / 50; f = f[inside(loops, X[f].mean(1))]; a = X[f]; s_ = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]); f = np.where((s_ * up < 0)[:, None], f[:, ::-1], f); add(np.c_[X, np.full(len(X), z)], f)
    i0 = shrink(out, cham); band(out, z0 + cham, out, z1 - cham); band(out, z1 - cham, i0, z1); band(i0, z0, out, z0 + cham) if back else None; top, bot = [i0], [i0]
    def bore(h, zt): H = shrink(h, -hc); band(h, z0 + hc, h, zt - hc, True); band(h, zt - hc, H, zt, True); band(H, z0, h, z0 + hc, True); bot.append(H); return H
    for h in holes: top.append(bore(h, z1))
    for p, d, isl, thru in pockets:
        H = shrink(p, -hc); top.append(H); band(p, z1 - d, p, z1 - hc, True); band(p, z1 - hc, H, z1, True); fl = [p]
        for q in isl: Q_ = shrink(q, hc); band(q, z1 - d, q, z1 - hc); band(q, z1 - hc, Q_, z1); cap([Q_], z1, 1); fl.append(q)
        cap(fl + [bore(h, z1 - d) for h in thru], z1 - d, 1)
    cap(top, z1, 1); cap(bot, z0, -1) if back else None; V, F, W = np.concatenate(V), np.concatenate(F), np.concatenate(W); _, first, inv = np.unique(np.round(V / 1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True); F = inv.ravel()[F]; ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); g = Geo(V[first], F[ok]).normals(angle); W = W[ok] > 0
    return [Geo(g.V.copy(), g.F[m], g.N[m]) for m in (~W, W)] if rims else g


# ======================================================================================================================
# Front triangle
# ======================================================================================================================
CL = V2(-.1396, .4860)                               # saddle clamp
MAST = Ln(CL, V2(-math.cos(rad(67.3)), math.sin(rad(67.3))))                    # seat post, up
MT = MAST.at(-.1010)                                 # top of the mast
MD = MAST.d
SHD = (K - M) / np.linalg.norm(K - M); SHR = V2(SHD[1], -SHD[0]); SHL = float(np.linalg.norm(K - M))      # shock: up, forward, length
R_BB, R_L1 = .0360, .0275
FLOOR, SLOT_H, SLOT_Z = .0190, .0165, .0148          # floor of the shock's well above the eye, half length and half width of the slot in it
SLOT = lambda k: M + SHD * FLOOR + SHR * SLOT_H * k


def lines():
    """The straight edges of the front triangle."""
    g = {}; g['tt_top'] = thru(LINE.at(L_HEAD, half(L_HEAD)), LINE.at(0, half(0))); g['tt_low'] = thru(LINE.at(0, -half(0)), LINE.at(L_HEAD, -half(L_HEAD)))
    g['ht_bot'] = Ln(Q(B.T_HT0)[:2], SF); g['ht_top'] = Ln(Q(B.T_HT1)[:2], -SF); g['ht_front'] = thru(Q(B.T_HT0, .0250)[:2], Q(B.T_HT1, .0236)[:2])
    g['dt_low'] = tangent((0, 0), R_BB, Q(B.T_HT0, -.0290)[:2], 0); dl = g['dt_low']; g['dt_up'] = thru(dl.at(.62, .0800), dl.at(.12, .0660))
    r1, f1 = V2(-.0530, .2208), V2(-.0115, .2208); g['st_back'] = thru(MT + MAST.n * .0146, r1); g['mast_front'] = thru(MT - MAST.n * .0156 - MD * .110, MT - MAST.n * .0146)
    g['st_back2'] = tangent(r1, 0, L1, R_L1); g['bb_back'] = tangent(L1, R_L1, (0, 0), R_BB); g['mast_top'] = Ln(MT, MAST.n)
    g['st_front'] = Ln(f1, MD); g['st_front2'] = thru(V2(-.0052, .0950), f1); g['floor'] = Ln(M + SHD * FLOOR, -SHR); g['wall'] = Ln(M + SHD * FLOOR + SHR * .0350, -V2(math.cos(rad(72)), math.sin(rad(72)))); return g


G_ = lines()
S_DT, S_DTB, S_BB, S_L1 = sec(.0310, .0185, .0104, k=6.5), sec(.0340, .0205, .0108, k=6.0), sec(.0355, .0215, .0125, k=4.0), sec(.0345, .0235, .0095, k=4.0)
S_HB, S_HF0, S_HF1, S_HT = sec(.0268, .0150, .0115, k=3.5), sec(.0252, .0142, .0104, .0036, .0009, 1.5), sec(.0240, .0134, .0100, .0034, .0009, 1.5), sec(.0240, .0112, .0112, .0008, .0007, 8.0)
S_TT, S_MT, S_ST, S_SW = sec(.0215, .0100, .0088, k=13), sec(.0146, .0085, .0062, .0022, .0006, 8.0), sec(.0240, .0120, .0100, k=8.0), sec(.0222, .0108, .0090, k=10)


def front_paths():
    g = G_; a = [(meet(g['bb_back'], g['dt_low']), R_BB, S_BB), (meet(g['dt_low'], g['ht_bot']), .0060, S_HB), (meet(g['ht_bot'], g['ht_front']), .0010, S_HF0), (meet(g['ht_front'], g['ht_top']), .0010, S_HF1), (meet(g['ht_top'], g['tt_top']), .0300, S_HT), (meet(g['tt_top'], g['mast_front']), .0090, S_TT),
        (meet(g['mast_front'], g['mast_top']), .0006, S_MT), (meet(g['mast_top'], g['st_back']), .0006, S_MT), (meet(g['st_back'], g['st_back2']), .0600, S_ST), (meet(g['st_back2'], g['bb_back']), R_L1, S_L1)]
    b = [(meet(g['st_front'], g['tt_low']), .0120, S_SW), (meet(g['tt_low'], g['dt_up']), .0280, sec(.0262, .0118, .0105, k=5.0)), (meet(g['dt_up'], g['wall']), .0200, S_DTB), (meet(g['wall'], g['floor']), .0080, S_BB), (SLOT(1), 0, sec(.0352, .0220, .0115, k=4.0)), (SLOT(-1), 0, sec(.0348, .0228, .0105, k=4.0)), (meet(g['floor'], g['st_front2']), .0060, S_L1), (meet(g['st_front2'], g['st_front']), .0600, S_ST)]
    return Path(a), Path(b)


WEB = lambda p: Web(p[1], 1, .0272, 3.5, 0.0)            # top tube and down tube meet in a point close to the head tube
AXES = lambda: {'dt': Ln(G_['dt_low'].at(0, .036), G_['dt_low'].d), 'tt': LINE, 'st': Ln(V2(-.0330, .2208), MD), 'ht': Ln(Q(.6400)[:2], SU)}


def front_uv(X):
    """Side faces: every tube carries the weave along its own axis."""
    ax = AXES(); X = np.asarray(X); x, y = X[..., 0], X[..., 1]; out = np.zeros(X.shape[:-1] + (2,)); best = np.full(X.shape[:-1], 9.0)
    for n, l in ax.items(): s_, t_ = l.of(X); out_, d = np.stack([s_, t_], -1), np.abs(t_) + (np.maximum(0, -s_) if n in ('dt',) else 0); m = d < best; best = np.where(m, d, best); out = np.where(m[..., None], out_, out)
    return out[..., 0], out[..., 1]


def g_front(feats=((), ())):
    p = front_paths(); _KEEP['paths'] = p; _KEEP['web'] = WEB(p); s = slab(p, feats, frame=front_uv, web=_KEEP['web']); i = int(np.flatnonzero(p[1].edge == 4)[0]); j = i + 1; k = ~((s.tag // 1000 == 4) & (s.tag // 100 % 10 == 1) & (s.tag % 10 == TOP)); s = Soup(s.X[k], s.tag[k])
    (P0, N0), (P1, N1) = p[1].rows[0], p[1].rows[1]; rim = []; u = SLOT_Z / P1[i, 2]; mix = lambda a, b: a + (b - a) * u; row = lambda q, n, sg, a: np.r_[q * [1, 1, sg], n * [1, 1, sg], a, sg * q[2]]                      # what is left of the floor beside the slot
    for sg in (1, -1): a, b, c, d = row(P1[i], N1[i], sg, 0), row(P1[j], N1[j], sg, .033), row(mix(P0[j], P1[j]), mix(N0[j], N1[j]), sg, .033), row(mix(P0[i], P1[i]), mix(N0[i], N1[i]), sg, 0); rim += [np.stack([a, b, c][::sg]), np.stack([a, c, d][::sg])]
    X = np.array(rim); f = np.einsum('ij,ij->i', np.cross(X[:, 1, :3] - X[:, 0, :3], X[:, 2, :3] - X[:, 0, :3]), X[:, 0, 3:6]) < 0; X[f] = X[f][:, ::-1]; return Soup.join([s, Soup(X, np.full(4, 4100 + TOP))])


def g_slot():
    """Inside of the slot: four walls and the bottom."""
    a, b = SLOT(1) + SHD * .0008, SLOT(-1) + SHD * .0008; d = -SHD * .0345; z = SLOT_Z; q = [(a, z), (b, z), (b, -z), (a, -z)]; V = np.array([[*p, z_] for p, z_ in q] + [[*(p + d), z_] for p, z_ in q]); F = [(i, (i + 1) % 4, (i + 1) % 4 + 4) for i in range(4)] + [(i, (i + 1) % 4 + 4, i + 4) for i in range(4)] + [(4, 5, 6), (4, 6, 7)]
    g = Geo(V, F); n, _ = face_normals(g.V, g.F); m = g.V[g.F].mean(1); c = V.mean(0); f = ((c - m) * n).sum(1) < 0; g.F[f] = g.F[f][:, ::-1]; return g.normals(20)


def skin():
    """Height of the side faces of the front triangle over the side view."""
    global _SKIN
    if '_SKIN' not in globals():
        loops, z, k = [], [], []
        for p in front_paths(): q = p.inset(p.S[:, 2] + .0004); m = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1) > 2e-6; loops.append(q[m]); z.append(p.S[m, 0]); k.append(p.S[m, 5])
        t = WEB(front_paths()).split(loops[1], z[1], k[1])[0]; _SKIN = Membrane([loops[0], t[0]], [z[0], t[1]], [k[0], t[2]])
    return _SKIN


def on_skin(x, y, s=1):
    """Point and normal of the front triangle at (x, y) on side s."""
    z, g = skin()(np.array([[x, y]])); n = np.array([-g[0, 0], -g[0, 1], 1.0]); n /= np.linalg.norm(n); return np.array([x, y, s * z[0]]), n * [1, 1, s]


# ======================================================================================================================
# Rear end: chain stays (node Link), seat stays with the dropouts (node Swingarm). Both are slabs in the side view, bent sideways by zm(x)
# ======================================================================================================================
def smooth_line(pts, w=.030):
    """Piecewise line through (x, z) with its corners rounded over the width w."""
    p = np.array(sorted(pts), float); xs = np.linspace(p[0, 0] - .1, p[-1, 0] + .1, 1200); z = np.interp(xs, *p.T); k = max(1, int(w / (xs[1] - xs[0]))); ker = np.hanning(k + 2)[1:-1]; ker /= ker.sum(); zz = np.convolve(np.pad(z, k, mode='edge'), ker, 'same')[k:-k]
    return lambda x: np.interp(x, xs, zz)


ZC_R = smooth_line([(.05, .0424), (-.215, .0440), (-.368, .0728), (-.47, .0728)], .040); ZC_L = smooth_line([(.05, .0424), (-.165, .0440), (-.345, .0728), (-.47, .0728)], .040)      # middle of the chain stays
ZS_R = smooth_line([(.0, .0418), (-.170, .0432), (-.337, .0846), (-.50, .0846)], .036); ZS_L = smooth_line([(.0, .0418), (-.170, .0432), (-.337, .0846), (-.50, .0846)], .036)          # and of the seat stays
R_CS1, R_CS2 = .0185, .0140
CS_AX = thru(L2, L1)                                 # axis of the chain stay, forwards


def chainstay(side):
    """One chain stay: a straight taper between two eyes."""
    L_ = CS_AX.of(L1)[0]; q = lambda s, t: CS_AX.at(s, t); s1 = sec(.0056, .0024, .0030, .0003, .0004, 5.0); e = sec(.0058, .0036, .0020, .0002, .0002, 0.5); e2 = sec(.0036, .0022, .0012, .0002, .0001, .5)
    
    c = [(q(L_ + R_CS1, -.0165), .0158, e), (q(L_ + R_CS1, .0165), .0158, e), (q(L_ - .055, .0148), .1200, s1), (q(.040, .0116), .0500, s1), (q(.018, R_CS2), .0200, e2), (q(-R_CS2, R_CS2), R_CS2 * .97, e2), (q(-R_CS2, -R_CS2), R_CS2 * .97, e2), (q(.018, -R_CS2), .0200, e2), (q(.040, -.0112), .0500, s1), (q(L_ - .055, -.0140), .1200, s1)]
    p = Path(c, arc=22, bend=ZC_R if side > 0 else ZC_L); f = lambda X: (CS_AX.of(X)[0], CS_AX.of(X)[1]); return p, slab((p,), frame=f, r1=.0018, r2=.0020, sg=.03, tol=(.022, .0003), plain=-side).shear(lambda x: side * (ZC_R if side > 0 else ZC_L)(x))


def g_yoke():
    """The bridge between the chain stays in front of the tyre: a web of carbon, thin in the middle, spreading into the stays."""
    a = CS_AX.of(L1)[0]; rows = []; n = 24; o = round_poly([(-.0125, -.0080), (.0125, -.0080), (.0125, .0080), (-.0125, .0080)], .0045, 3); zz = np.linspace(-.0425, .0425, 11)
    for z in zz: u = abs(z) / .0425; g = 1 + .32 * u ** 3; c = CS_AX.at(a - .0485 - .0015 * u ** 2, 0); rows.append([(*(c + CS_AX.d * x * g * .80 + CS_AX.n * y * g * 1.30), z) for x, y in o])
    g = grid(np.array(rows), closed_v=True, angle=50); c = g.V.mean(0); m, _ = face_normals(g.V, g.F); mid = g.V[g.F].mean(1); d = mid - np.c_[np.tile(CS_AX.at(a - .0485), (len(mid), 1)), mid[:, 2]]
    if (m * d).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    return g


def step_down(s, side, f, w, depth):
    """The outside below the line f = 0 (metres, linear, positive above it) lies lower by depth; a slope of the width w leads down."""
    s = slice_soup(slice_soup(s, f), lambda P_: f(P_) + w); X = s.X.copy(); d = f(X[..., :3]); t = np.clip(-d / w, 0, 1); z = X[..., 2] * side; X[..., 2] = np.where(z > 1e-5, z - depth * t, z) * side
    e = 1e-4; g = np.array([f(np.array([[e, 0, 0]]))[0] - f(np.zeros((1, 3)))[0], f(np.array([[0, e, 0]]))[0] - f(np.zeros((1, 3)))[0]]) / e; c = d.mean(1); m = (c < 0) & (c > -w); N = X[m][..., 3:6]; nz = N[..., 2] * side; k = nz > .05; q = N[..., :2] / np.maximum(nz, .05)[..., None] - g * depth / w
    n = np.concatenate([q, np.full(q.shape[:-1] + (1,), float(side))], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); N = np.where(k[..., None], n, N); X[m, :, 3:6] = N; return Soup(X, s.tag)


STEP = .0022                                         # depth of that step


def seatstay(side):
    """Seat stay and dropout in one: the last part of the line, then a sharp plate down to axle and Horst pivot."""
    s2 = LINE.of(U2_)[0]; q = LINE.at; h2 = half(s2); st = lambda h: sec(.0055, .0024, .0034, .0003, .0004, 6.0); e = sec(.0050, .0032, .0018, .0002, .0002, .5); dp = sec(.0058, .0036, .0024, .0003, .0003, 1.0)
    ra, rl = .0195, .0142; nn, f = LINE.n, V2(-.33, .944); f = f / np.hypot(*f); back, front, a2l = Ln(A - LINE.d * ra, -nn), Ln(L2 + V2(f[1], -f[0]) * rl, f), tangent(A, ra, L2, rl); low, top = thru(q(0, -half(0)), q(s2, -h2)), thru(q(s2, h2), q(0, half(0))); m2 = s2 - .045
    c = [(q(s2 + h2, -h2), h2 * .975, e), (q(s2 + h2, h2), h2 * .975, e), (q(m2, half(m2)), .0, st(0)), (meet(top, back), .0130, dp), (meet(back, a2l), ra * .98, dp), (meet(a2l, front), rl * .97, dp), (meet(front, low), .0400, dp), (q(m2, -half(m2)), .0, st(0))]
    p = Path(c, arc=22, bend=ZS_R if side > 0 else ZS_L); f = lambda X: (LINE.of(X)[0], LINE.of(X)[1]); q_ = [z for z in sheet_stay(side).feats(side)]; return p, step_down(slab((p,), (q_, []) if side > 0 else ([], q_), frame=f, r1=.0018, r2=.0020, sg=.03, tol=(.022, .0003), plain=-side), side, lambda P_: low.of(P_)[1] + .0034, .0024, STEP).shear(lambda x: side * (ZS_R if side > 0 else ZS_L)(x))


# ======================================================================================================================
# Rocker, pivots, shock
# ======================================================================================================================
RK_Z = (.0280, .0350)


def corners_round(P_, r):
    """Outline around circles (centre, radius) in counter-clockwise order, joined by their outer tangents: corners for Path without section."""
    n = len(P_); T_ = [tangent(P_[i][0], P_[i][1], P_[(i + 1) % n][0], P_[(i + 1) % n][1]) for i in range(n)]; return [(meet(T_[i - 1], T_[i]), P_[i][1] * .999) for i in range(n)]


def smax(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.maximum(a, b) + h * h * k / 4


def g_rocker():
    """Two milled plates: round bosses at the three bearings and a pocket between them, stepped down twice."""
    eyes = ((U1, .0172), (K, .0142), (U2_, .0142)); T_ = [tangent(eyes[i][0], eyes[i][1], eyes[(i + 1) % 3][0], eyes[(i + 1) % 3][1]) for i in range(3)]
    def inner(d, gap):
        def f(x, y):
            q = np.stack([x, y], -1); r = -9.0 + 0 * x
            for l in T_: r = smax(r, d - l.of(q)[1], .004)
            for p, e in eyes: r = smax(r, e + gap - np.hypot(x - p[0], y - p[1]), .003)
            return r
        return B.outline(f, *box_of([q[0] for q in eyes], .01), tol=.0004)
    out = rounded([(meet(T_[i - 1], T_[i]), eyes[i][1] * .999) for i in range(3)], 20); return [pair(q) for q in mill(out, RK_Z[0], RK_Z[1], .0010, [], [(inner(.0040, .0010), .0021, [], [inner(.0122, .0095)])], rims=True)]


def box_of(P_, m): P_ = np.asarray(P_); return P_.min(0) - m, P_.max(0) + m


def pivot(p, z, r, tint='#c9ccd1', capt='#1c1d20'):
    """Collet pivot, seen from the right: collar, dished cap, hexagon."""
    c = lathe([(r, z - .0012), (r, z + .0008), (r - .0009, z + .0017), (r * .72, z + .0017)], 18, (*p, 0), angle=30).tint(capt); return cat([c, bolt((*p, z + .0006), (0, 0, 1), r * .68, .0016, segs=12, tint=tint)])


def g_rocker_metal(): return pair(cat([pivot(U1, RK_Z[1], .0125), pivot(K, RK_Z[1], .0098)]))


def g_link_metal(): return pair(pivot(L1, .0481, .0142))


def g_arm_metal():
    """Pivots of the seat stays; a turned ring fills the step around the axle."""
    return pair(cat([pivot(U2_, .0466, .0110), pivot(L2, .0905 - STEP, .0098), lathe([(.0172, .0900 - STEP), (.0172, .0903), (.0163, .0912), (.0120, .0912)], 22, (*A, 0), angle=30).tint('#8b8e95')]))


def g_bosses():
    """Bearing seats that stand out of the frame at main pivot and rocker."""
    z1, z2 = on_skin(*L1)[0][2], on_skin(*U1)[0][2]; return pair(cat([lathe([(0, z1 - .004), (.0205, z1 - .004), (.0205, .0352), (.0198, .0358), (.0090, .0358)], 21, (*L1, 0), angle=30), lathe([(0, z2 - .004), (.0178, z2 - .004), (.0178, .0268), (.0171, .0275), (.0080, .0275)], 20, (*U1, 0), angle=30)]))


CAN = (.0415, -.0270, .0360, .0185)                  # reservoir: distance from the shock's axis, from / to along it (from the eye, down), radius


class Shock(FK.Shock):
    """The coil stands in plain view in this frame, so its wire is rounder than in the kit; the print on it has its corners where the wire has them, so neither comes through the other."""
    def coil(s): th, z = s.helix(16); g = sweep(np.stack([s.rad * np.cos(th), s.rad * np.sin(th), z], 1), s.wire, 8, caps=True, up=(0, 0, 1), angle=70); g.V[:, 2] = np.clip(g.V[:, 2], s.s0 - .0002, s.s1 + .0002); return g


    def rate(s):
        th, z = s.helix(16); W, H = B.PATCH['rate'][:2]; out = []; a, h = W / s.rad / 2, H / s.wire / 2; r = s.wire + .00016
        for c in (90, 270):
            t0 = rad(c + 360 * round((s.turns * 180 - c) / 360)); t = np.r_[t0 - a, th[(th > t0 - a + .04) & (th < t0 + a - .04)], t0 + a]; k = np.array([-h, -math.pi / 8, 0, math.pi / 8, h]); T_, K_ = np.meshgrid(t, k, indexing='ij'); R_ = s.rad + r * np.cos(K_)
            U_, V_ = (T_ - t0) / (2 * a) + .5, K_ / (2 * h) + .5; X = np.stack([R_ * np.cos(T_), R_ * np.sin(T_), np.interp(T_, th, z) - r * np.sin(K_)], -1); g = grid(X, uv=B.atlas_uv('rate', U_, V_), angle=60); n, _ = face_normals(g.V, g.F)
            if (n * g.V[g.F].mean(1) * [1, 1, 0]).sum() < 0: g = grid(X, uv=B.atlas_uv('rate', 1 - U_, V_), angle=60); g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy(); g.N = None; g.normals(60)
            out.append(g)
        return cat(out)


SHK = Shock(SHL, top=(.0276, .0128), low=(.0125, .0120), can=(CAN[0], CAN[1], CAN[2]))          # coil, print, lower eye and bumper are those of the other bikes; head and reservoir are short to clear the down tube


def g_shock_head():
    """Upper eye, neck and bridge to the reservoir. Local frame: X forward, Y across, Z down the shock."""
    cx, z0, z1, r = CAN; f = union(cyl((0, -.0276, 0), (0, .0276, 0), .0128, None, .0010), (cyl((0, 0, .0050), (0, 0, .0330), .0205, None, .0030), .006), (boxf((cx * .5, 0, .0150), (cx * .5, .0125, .0115), .004), .006), (cyl((cx, 0, z0 + .006), (cx, 0, z1 - .012), r + .0012, None, .0020), .006))
    return B.shk(sculpt(f, (-.026, -.031, z0 - .004), (.066, .031, .040), .0011, 900))


def g_shock_dark():
    cx, z0, z1, r = CAN; thr = [(.0172, .031)]
    for i in range(2): z = .0326 + i * .0024; thr += [(.0176, z), (.0168, z + .0012)]
    body = lathe(thr + [(.0172, .0470), (.0172, .1165), (.0150, .1175), (0, .1175)], 20); can = lathe([(0, z0 - .0016), (r - .004, z0 - .0016), (r - .0012, z0 - .0006), (r, z0 + .0010), (r, z1 - .0030), (r - .0010, z1 - .0012), (r - .0045, z1), (0, z1)], 24, (cx, 0, 0), angle=32); return B.shk(cat([body, can]))


def d_can():
    """Label on the reservoir, once per side."""
    cx, z0, z1, r = CAN; w, h = B.PATCH['can'][:2]; k = .0410 / w; r += .0016; zc = (z0 + z1) / 2 - .0030; out = []
    for sg in (1, -1): out.append(B.shk(B.decal('can', lambda u, v: np.stack([cx + r * np.sin((v - .5) * h * k / r), sg * r * np.cos((v - .5) * h * k / r), zc + sg * (u - .5) * w * k], -1), 1, 5, lambda p: p * [0, 1.0, 0])))
    return cat(out)


def g_shock_accent():
    cx, z0, z1, r = CAN; n = 9; a = np.linspace(0, 2 * math.pi, 4 * n, endpoint=False); q = .0286 - .0024 * (np.arange(4 * n) % 4 == 0); col = plate(np.stack([q * np.cos(a), q * np.sin(a)], 1), [circle(.0170, 16)], .0380, .0438, .0008)
    k1 = lathe([(.0070, 0), (.0076, .001), (.0076, .0042), (.0064, .0052), (0, .0052)], 14, (cx, 0, z0 - .0012), (0, 0, -1), angle=30); band = lathe([(r + .0003, z1 - .0090), (r + .0003, z1 - .0060)], 24, (cx, 0, 0)); return B.shk(cat([col, k1, band]))


# ======================================================================================================================
# Frame hardware
# ======================================================================================================================
def g_shock_mount():
    """Slot above the bottom bracket: two cheeks hold the lower eye, the bolt goes through the frame."""
    p, n = on_skin(*M); return pair(cat([lathe([(.0118, p[2] - .002), (.0118, p[2] + .0010), (.0108, p[2] + .0018), (.0060, p[2] + .0018)], 20, (*M, 0), angle=30).tint('#1c1d20'), bolt((*M, p[2] + .0012), (0, 0, 1), .0076, .0026, segs=14, tint='#c9ccd1')]))


def g_frame_accent():
    """Seat clamp and headset rings."""
    ax = np.array([*MD, 0]); n = np.array([*MAST.n, 0]); top = np.array([*MT, 0]); col = lathe([(.0168, -.0140), (.0180, -.0136), (.0186, -.0128), (.0186, .0010), (.0178, .0020), (.0142, .0020)], 26, top, ax, angle=30); R3 = np.stack([n, ax, [0, 0, 1]], 1); ears = [boxg((.0112, .0110, .0056), top - ax * .0060 - n * .0208 + [0, 0, s * .0040], R3, .0010) for s in (1, -1)]
    hs = [lathe([(.0200, B.T_HT0 + .0012), (.0293, B.T_HT0 + .0012), (.0302, B.T_HT0), (.0302, B.T_HT0 - .0006), (.0292, B.T_HT0 - .0014), (.0170, B.T_HT0 - .0014)], 26, (*S0, 0), (*SU, 0)), lathe([(.0200, B.T_HT1 - .0012), (.0275, B.T_HT1 - .0012), (.0286, B.T_HT1), (.0286, B.T_HT1 + .0025), (.0264, B.T_HT1 + .0040), (.0170, B.T_HT1 + .0040)], 26, (*S0, 0), (*SU, 0))]
    return cat([col, *ears, *hs])


def g_collar_bolt(): p = MT - MD * .0060 - MAST.n * .0214; return bolt((*p, .0067), (0, 0, 1), .0036, .0026, segs=9)


def g_frame_black():
    """Shell and cups of the bottom bracket, seat post."""
    cups = pair(lathe([(.0278, .030), (.0278, .0404), (.0270, .0412), (.0238, .0414), (.0238, .0440), (.0218, .0456), (.0212, .0480)], 19, angle=30)); L_ = float(np.linalg.norm(CL - MT)); return cat([cups, lathe([(.0139, -.004), (.0139, L_ - .017), (.0134, L_ - .013), (0, L_ - .012)], 22, (*MT, 0), (*MD, 0))])


SAD = np.array([.0120, .0080, 0])                    # the saddle sits this much further forward and up than in bike.py


def g_saddle_clamp():
    """Two-bolt head: cradle on the post, a yoke over either rail."""
    c = CL; y0 = .4875 + SAD[1]; f = union(boxf((c[0], y0 - .0080, 0), (.0170, .0045, .0250), .0020), (cyl((*(c - MD * .0150), 0), (*(c - MD * .0010), 0), .0142, .0158, .002), .006)); a = '#5f6166'
    top = [fin(boxg((.0270, .0052, .0105), (c[0], y0 + .0040, s * .0222), None, .0016), 'Ano', a) for s in (1, -1)] + [fin(boxg((.0110, .0046, .0380), (c[0] + d, y0 + .0050, 0), None, .0014), 'Ano', a) for d in (-.0105, .0105)]
    return cat([fin(sculpt(f, (c[0] - .026, y0 - .032, -.030), (c[0] + .026, y0 + .001, .030), .0011, 280, crease=26), 'Ano', B.ANO), *top, *[fin(bolt((c[0] + d, y0 + .0071, 0), (0, 1, 0), .0036, .0030, segs=9, tint='#b9bcc0'), 'Metal') for d in (-.0105, .0105)]])


PORTS = {'hose0': (.4300, .5080), 'hose1': (.4190, .4960)}      # x, y of the cable ports


def g_ports():
    """Rubber grommets of the inner cables."""
    out = []
    for h, (x, y) in PORTS.items(): p, n = on_skin(x, y); d = B.hose_bend(h, p) - p; d -= n * (d @ n); k = n + d / np.linalg.norm(d) * .75; out.append(lathe([(.0074, -.0030), (.0074, .0006), (.0064, .0022), (.0044, .0026), (.0034, .0012)], 14, p, k / np.linalg.norm(k), angle=40))
    return cat(out)


def g_swing_lines():
    """Shift cable and rear brake hose where they leave the seat stays."""
    M3, o = B.CAL_R; cal = lambda x, y, z: tuple(M3 @ np.array([x, y, z]) + o); H = B.DER_H; z = lambda x, y, s: s * (ZS_R(x) if s > 0 else ZS_L(x))
    sh = catm([(-.3860, .0790, .0850), (-.3990, .0730, .0935), (-.4200, .0580, .0975), (-.4480, .0300, .0990), (-.4640, .0060, .0995), (-.4690, -.0160, .0985), (H[0] - .0140, H[1] - .0110, .0945)], 3); fer = lathe([(.0033, 0), (.0033, .010), (.0024, .0115)], 8, sh[-1], sh[-1] - sh[-2])
    on = lambda s_, up: (lambda p: np.array([p[0], p[1], -float(ZS_L(p[0]))]))(LINE.at(s_, half(s_) + up)); br = catm([on(.272, -.0030), on(.262, .0022), on(.235, .0033), on(.170, .0033), on(.105, .0036), cal(.0520, .0232, -.0080), cal(.0365, .0216, -.0078)], 3)
    g1 = lathe([(.0064, -.0030), (.0064, .0012), (.0053, .0028), (.0026, .0034)], 12, sh[0] + (sh[2] - sh[0]) * .55, sh[3] - sh[1], angle=40); g2 = lathe([(.0058, -.0040), (.0058, .0012), (.0048, .0030), (.0027, .0036)], 12, on(.2705, .0002), on(.262, .0030) - on(.274, -.0020), angle=40)
    R3 = np.stack([[*LINE.d, 0], [*LINE.n, 0], [0, 0, 1]], 1); g2 = cat([g2, *[boxg((.0070, .0066, .0098), on(q, .0024), R3, .0018) for q in (.212, .128)]])
    return cat([sweep(sh, .0024, 6, angle=100), sweep(br, .0027, 6, caps=False, angle=100), g1, g2, B.fitting(cal(*B.CAL_IN), M3 @ np.array([1.0, 0, 0])), fer])


HOSE = np.array([-.0390, .0224, -.0200]), np.array([(-.0565, .0280, -.0260), (-.0750, .0395, -.0360), (-.0880, .0560, -.0420)])      # brake hose: port behind the bottom bracket, points up to the chain stay


def g_bow(): return cat([FK.bow(lambda q: rot2(HOSE[0][:2], L1, -kin(q)['a']), *HOSE), FK.collar((-.0867, .0540, -.0414), (.29, -.95, .14))])


# ---- chain guide: one arm up to a small slider, a skid plate below the ring
def _q(r, d): return r * math.cos(rad(d)), r * math.sin(rad(d))


def g_guide():
    back = U2(circ2((0, 0), .0320), (cap2((0, 0), _q(.0790, -38), .0165, .0098), .014), (cap2((0, 0), _q(.0790, -86), .0165, .0098), .014), (cap2((0, 0), _q(.0770, 60), .0120, .0080), .012)); pl = plate(outline(back, (-.1, -.1), (.1, .1), tol=.0006), [circle(.0245, 18)], .0489, .0506, 0)
    a = [_q(.0766, d) for d in range(-98, -15, 8)] + [_q(.0800, -14), _q(.0850, -16)] + [_q(.0868, d) for d in range(-21, -99, -8)] + [_q(.0850, -101)]; return cat([pl, plate(np.array(a), [], .0475, .0662, .0014, angle=30)])


def g_chain_guides():
    """The upper slider: a slotted cover with a rail above the chain; the ring turns below it."""
    e = rad(60); d = V2(-math.sin(e), math.cos(e)); n = V2(math.cos(e), math.sin(e)); c = n * (B.rad(B.N_RING) + .0010); o = lambda x, y: c + d * x + n * y; L_ = .0125; out = []
    face = [o(*q) for q in round_poly([(-L_, -.0088), (L_, -.0088), (L_ + .003, 0), (L_, .0088), (-L_, .0088), (-L_ - .003, 0)], .0040, 2)]; win = [o(*q) for q in round_poly([(-L_ * .55, -.0030), (L_ * .55, -.0030), (L_ * .55, .0030), (-L_ * .55, .0030)], .0028, 2)]
    out.append(plate(np.array(face), [np.array(win)], B.ZC + .0052, B.ZC + .0076, .0006)); out.append(plate(np.array([o(*q) for q in ((-L_, .0088), (L_, .0088), (L_ * .82, .0060), (-L_ * .82, .0060))]), [], B.ZC - .0080, B.ZC + .0058, 0)); return cat(out)


def g_guide_bolts(): return cat([FK.spacers((0, 120, 240))] + [bolt((*_q(.0818, d), .0660), (0, 0, 1), .0036, .0018, segs=6) for d in (-30, -57, -84)])


# ---- rubber
def cover(path, s0, s1, blocks, th, lip=.0006, rows=None, side=0, tint='#26272a'):
    """Moulded guard over an outline between the arc lengths s0 and s1: over the top face and both bevels (side > 0: also down the right side face by that much), blocks and grooves of the lengths `blocks` in turn, its rims let into the surface."""
    n = len(path.P); S_ = path.s; R = rows or range(len(path.rows)); L_ = S_[-1]; X3, N3 = np.stack([path.rows[r][0] for r in R]), np.stack([path.rows[r][1] for r in R]); X3, N3 = np.concatenate([X3, X3[:, :1]], 1), np.concatenate([N3, N3[:, :1]], 1); at = lambda q: (np.stack([[np.interp(q % L_, S_, X3[r, :, i]) for i in range(3)] for r in range(len(R))]), np.stack([[np.interp(q % L_, S_, N3[r, :, i]) for i in range(3)] for r in range(len(R))]))
    st = [(s0, -.0008), (s0 + .0004, lip), (s0 + .0010, th)]; q, i = s0 + .0010, 0; own = [v for v in S_ if s0 + .003 < v < s1 - .003] if s1 <= L_ else [v + (L_ if v < s0 % L_ else 0) for v in S_[:-1] if s0 + .003 < v + (L_ if v < s0 % L_ else 0) < s1 - .003]
    while q < s1 - .002:                                                    # heights along the guard
        e = min(q + blocks[i % len(blocks)], s1 - .0010)
        if i % 2 == 0: st += [(v, th) for v in own if q + .001 < v < e - .001] + [(e, th)]
        elif e < s1 - .002: st += [(q + .0007, lip)] + [(v, lip) for v in own if q + .0012 < v < e - .0012] + [(e - .0007, lip), (e, th)]
        q = e; i += 1
    st += [(s1 - .0004, lip), (s1, -.0008)]; X = []
    for q, h in st:
        P3, M3 = at(q); a = P3 + M3 * h; edge = P3[-1:] - M3[-1:] * .0010; f = np.array([1, 1, -1.0]); ext = [P3[-1] + np.array([*(-M3[0][:2] * side), .0]) + [0, 0, h], P3[-1] + np.array([*(-M3[0][:2] * (side + .0006)), -.0010])] if side else []
        X.append(np.concatenate([edge * f, a[:0:-1] * f, a[:1], a[1:], np.array(ext).reshape(-1, 3) if side else edge]))
    X = np.array(X); g = grid(X, angle=36); m, ar = face_normals(g.V, g.F); mid = X.shape[1] // 2; o = np.repeat(np.stack([at(q)[1][0] for q, _ in st]), X.shape[1], 0)[g.F].mean(1)
    if (np.einsum('ij,ij->i', m, o) * ar).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
    return g.tint(tint)


def run_of(path, edge):
    """Arc lengths at which a straight edge of the outline starts and ends."""
    j = np.flatnonzero(path.edge == edge); return path.s[j[0]], path.s[j[-1] + 1]


def g_dt_guard():
    """Long guard under the bottom bracket and the lower half of the down tube, in one piece."""
    a = FRONT()[0]; s0, s1 = run_of(a, 0); return cover(a, s0 - .085 + a.s[-1], s0 + (s1 - s0) * .56 + a.s[-1], (.110, .0040, .060, .0040, .060, .0040, .060, .0040, .060, .0040), .0030)


def g_stay_guard():
    """Rubber blocks on the right chain stay, over the top and a little down its side."""
    p = STAY('cs', 1)[0]; s0, s1 = run_of(p, 2); g = cover(p, s0 + .012, s1 - .004, (.0245, .0032), .0024, .0008, rows=(0, 1, 3)); x = g.V[:, 0]; g.V[:, 2] += ZC_R(x); return g.tint('#26272a')


def g_seat_guard():
    """And under the right seat stay, where the chain slaps against it."""
    p = STAY('ss', 1)[0]; s0, s1 = run_of(p, 6); g = cover(p, s0 + .004, s0 + .1112, (.0245, .0032), .0020, .0007, rows=(0, 1, 3)); x = g.V[:, 0]; g.V[:, 2] += ZS_R(x); return g.tint('#26272a')


# ======================================================================================================================
# What bike.py has to know
# ======================================================================================================================
_KEEP = {}
def FRONT():
    if 'f' not in _KEEP: s = g_front((SHEET().feats(1), SHEET().feats(-1))); _KEEP['f'] = (_KEEP['paths'][0], _KEEP['paths'][1], s)
    return _KEEP['f']
def STAY(kind, side):
    if (kind, side) not in _KEEP: _KEEP[kind, side] = (chainstay if kind == 'cs' else seatstay)(side)
    return _KEEP[kind, side]


def chain_circles(da=0.0): return [(np.zeros(2), B.rad(B.N_RING), 1), (B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + da), math.sin(B.CAGE_A + da)]), B.rad(B.N_JOCKEY), 1), (B.DG, B.rad(B.N_JOCKEY), -1), (A, B.rad(B.N_COG), 1)]


S0_, S1_ = .0335, .0440                              # spring: from the perch above the lower eye to the collar below the head


def adopt(whole=False):
    """Hands the pivots of this frame to bike.py. The shock hangs with its head on the rocker: local Z of its parts runs from K down to M. In the atlas everything that only lives in bike_parts.glb shrinks to a few pixels."""
    B.PATCH.update({n: (q[2], q[3], 5200) for n, q in STICK.items()}); B.ART.update({n: (lambda n=n: art_stick(n)) for n in STICK}); B.PATCH['post'], B.ART['post'] = (*POST, 5200), art_post
    if not whole:
        for n in [n for n in B.PATCH if n.startswith(('tyre', 'tread', 'floor', 'hub', 'pedal', 'rotor', 'grip', 'bar', 'crank', 'stem', 'dtg', 'stay'))]: w, h, _ = B.PATCH[n]; B.PATCH[n] = (w, h, 2.4 / min(w, h))
        B.ATLAS_N = 1024
    B.ATLAS_K, B.ATLAS = B.pack_atlas(B.PATCH, B.ATLAS_N); log(f'atlas of {B.ATLAS_N}: {", ".join(B.PATCH)}, scale {B.ATLAS_K:.2f}')
    B.DROP_Z = .0912; B.CAGE_L, B.CAGE_A, B.chain_circles = .0680, math.radians(-97), chain_circles; B.CAGE_DA, B.N_LINKS = B.solve_cage(); B.DT_ = B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + B.CAGE_DA), math.sin(B.CAGE_A + B.CAGE_DA)])
    D = -SHD; N = SHR; B.U, B.M, B.SH_D, B.SH_N, B.SH_L = K, M, D, N, SHL; B.SH_B = np.array([[N[0], 0, D[0]], [N[1], 0, D[1]], [0, 1, 0.0]]); B.SPRING0, B.SPRING1 = S1_, SHL - S0_
    none = lambda *a, **k: Geo(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3, 3)))
    for n in ('g_idler', 'g_idler_hub', 'g_idler_disc', 'g_idler_guard', 'g_pivot_bolt'): setattr(B, n, none)
    B.g_guide, B.g_guide_bolts, B.g_chain_guides, B.g_collar_bolt, B.g_swing_lines = g_guide, g_guide_bolts, g_chain_guides, g_collar_bolt, g_swing_lines
    N_ = B.NODES; N_.pop('Idler', None); o = {'Swingarm': (*L2, 0), 'Rocker': (*U1, 0), 'Link': (*L1, 0), 'ShockBody': (*M, 0), 'ShockShaft': (*K, 0), 'JockeyT': (*B.DT_, 0)}
    for n, p in o.items(): N_[n] = (N_[n][0], p)
    N_['ShockSpring'] = ('ShockBody', (*(M + SHD * S0_), 0), math.atan2(SHD[1], SHD[0]) - math.pi / 2)
    for h, (x, y) in PORTS.items(): a, b, r, p = B.HOSES[h]; q, n = on_skin(x, y); e = q + n * .0010; B.HOSES[h] = (a, b, r, [p[0], p[1], B.hose_bend(h, e), e])
    c = B.RIG['chain']; c.pop('idler', None); f5 = lambda v: [round(float(q), 6) for q in v]
    for k in 'PTSRU': B.RIG.pop(k, None)
    B.RIG.update(kind='vpp', eye='upper', M=f5(M), L1=f5(L1), L2=f5(L2), U1=f5(U1), U2=f5(U2_), K=f5(K), spring=[S0_, round(SHL - S1_, 5)]); c.update(links=B.N_LINKS, cage=[B.CAGE_L, round(B.CAGE_A + B.CAGE_DA, 6)], guide=f5(B.DG))
    B.RIG['hoses'] = [{'a': a, 'b': b, 'r': r, 'p': [[round(float(v), 5) for v in q] for q in p]} for a, b, r, p in B.HOSES.values()]
    B.CLUSTERS[0] = tuple(n for n in B.CLUSTERS[0] if n != 'Idler')


# ---- cache: like bike.cached, but it follows names through both files
def footprint(fn, seen=None):
    seen = {} if seen is None else seen; fn = getattr(fn, '__wrapped__', fn); key = fn.__module__ + '.' + fn.__qualname__
    if key in seen: return ''
    seen[key] = 1; out = [inspect.getsource(fn)]; stack = [m.__code__ for m in vars(fn).values() if inspect.isfunction(m)] if inspect.isclass(fn) else [fn.__code__]; names = set(); space = vars(sys.modules[fn.__module__])
    while stack: c = stack.pop(); names |= set(c.co_names); stack += [q for q in c.co_consts if inspect.iscode(q)]
    for n in sorted(names):
        v = space.get(n, getattr(B, n, None))
        if n in ('log', 'DEADLINE', 'CACHE', 'T0', 'NODES', 'MATS', 'PARTS', 'RIG', 'HOSES', 'B', '_KEEP') or v is None: continue
        if inspect.isfunction(v) or inspect.isclass(v):
            if v.__module__ in (__name__, 'bike'): out.append(footprint(v, seen))
        elif isinstance(v, (np.ndarray, list, tuple, dict, float, int, str)) and n not in seen: seen[n] = 1; out.append(n + repr(v))
    return '\n'.join(out)


def cached(fn):
    def w(*a, **k):
        key = hashlib.sha1((footprint(fn) + repr(a) + repr(sorted(k.items()))).encode()).hexdigest()[:16]; path = os.path.join(B.CACHE, f't_{fn.__name__}_{key}.npz')
        if os.path.exists(path):
            with np.load(path) as z: return Geo(z['V'], z['F'], z['N'], z['UV'] if 'UV' in z else None, z['C'] if 'C' in z else None)
        if B.DEADLINE[0] and B.time.time() - B.T0 > B.DEADLINE[0]: raise B.OutOfTime(fn.__name__)
        t = B.time.time(); g = fn(*a, **k)
        if g.N is None: g.normals()
        os.makedirs(B.CACHE, exist_ok=True); np.savez(path + '.tmp.npz', **{n: v for n, v in dict(V=g.V, F=g.F, N=g.N, UV=g.UV, C=g.C).items() if v is not None}); os.replace(path + '.tmp.npz', path); log(f'  {fn.__name__}: {g.tris} tris in {B.time.time() - t:.1f}s'); return g
    w.__name__ = fn.__name__; w.__wrapped__ = fn; return w


for _n in ('g_shock_head',): globals()[_n] = cached(globals()[_n])


# ======================================================================================================================
# Paint: the mask is four plain bands, a triangle takes its colour from the band its uvs lie in. One uv unit is TILE metres everywhere, a multiple of the twill's
# period, so a jump from band to band does not break the weave
# ======================================================================================================================
WEAVE = .0104; TILE = 72 * WEAVE


def paint(s, colour, frame=None):
    """Soup -> Geo with uvs. colour(centroids (m,3), tag) -> 0..3. frame(centroids) -> number of the tube axis per triangle, for side faces that carry several."""
    X = s.X.copy(); c = np.asarray(colour(X[..., :3].mean(1), s.tag), int)
    if frame is not None:
        side = s.tag % 10 == SIDE; ax = list(AXES().values()); w = frame(X[side][..., :3].mean(1)); uv = np.stack([np.stack(l.of(X[side][..., :2].reshape(-1, 2)), 1).reshape(-1, 3, 2) for l in ax]); X[side, :, 6:8] = uv[w, np.arange(side.sum())]
    u, v = X[..., 6] / TILE, X[..., 7] / TILE + (c[:, None] + .5) / 4; q = WEAVE / TILE; e = .006; u -= np.floor(u.min(1))[:, None]; u -= (np.ceil(np.maximum(u.max(1) - 1, 0) / q - 1e-6) * q)[:, None]                      # neighbours keep the same uvs, so they share their corners
    v += (np.ceil(np.maximum(c / 4 + e - v.min(1), 0) / q) * q)[:, None]; v -= (np.ceil(np.maximum(v.max(1) - (c + 1) / 4 + e, 0) / q) * q)[:, None]
    if (v.min(1) < c / 4).any() or u.min() < -1e-9: raise SystemExit('paint: a triangle is larger than its band')
    u = np.clip(u, 0, 1); g = s.geo(); g.F = np.arange(len(X) * 3).reshape(-1, 3); g.N = X[..., 3:6].copy(); g.V = X[..., :3].reshape(-1, 3).copy(); g.UV = np.stack([u, v], -1); return g


def bands(n=64):
    M_ = np.zeros((n, n, 3), np.float32)
    for k in range(1, 4): M_[k * n // 4:(k + 1) * n // 4, :, k - 1] = 1
    return M_


def tube_of(P_, ):
    """Which tube a point of the side view belongs to (order of AXES)."""
    ax = list(AXES().values()); d = np.stack([np.abs(l.of(P_[:, :2])[1]) for l in ax]); s_ = [l.of(P_[:, :2])[0] for l in ax]; d[0] += np.maximum(0, -s_[0]) * .2; d[1] += np.where(P_[:, 0] < -.10, .05, 0) + np.maximum(0, s_[1] - L_HEAD + .03); d[2] += np.maximum(0, P_[:, 1] * 0 + (P_[:, 0] - .02)) + np.where(P_[:, 1] < .06, .1, 0); d[3] += .015; return np.argmin(d, 0)


# ---- letters: long, thin, cut at one slant. Box 0..1 high; a letter is a list of closed outlines, the second one is a hole
GLYPH = {
    'Z': (1.66, [[(.05, 0), (1.44, 0), (1.66, .165), (.50, .165), (1.66, .835), (1.66, 1), (.22, 1), (0, .835), (1.16, .835), (0, .165), (0, .05)]]),
    'I': (.23, [[(0, 0), (.23, 0), (.23, 1), (0, 1)]]),
    'P': (1.42, [[(0, 0), (.23, 0), (.23, .325), (1.24, .325), (1.42, .46), (1.42, .865), (1.24, 1), (0, 1)], [(.23, .485), (.23, .84), (1.19, .84), (1.19, .485)]]),
    'K': (1.46, [[(0, 0), (.23, 0), (.23, .415), (.50, .415), (1.09, 0), (1.46, 0), (.76, .5), (1.46, 1), (1.09, 1), (.50, .585), (.23, .585), (.23, 1), (0, 1)]]),
    'N': (1.52, [[(0, 0), (.23, 0), (.23, .745), (1.15, 0), (1.52, 0), (1.52, 1), (1.29, 1), (1.29, .255), (.37, 1), (0, 1)]]),
}
SLANT = .36                                          # of the letters and of every cut across a tube


def word(text, gap=.30):
    """-> [(outline, is a hole)], width; box 0..1 high, not yet slanted."""
    out, x = [], 0.0
    for c in text: w, L_ = GLYPH[c]; out += [(np.array(l, float) + [x, 0], i > 0) for i, l in enumerate(L_)]; x += w + gap
    return out, x - gap


STROKE = {  # small print: pieces of line in a box 4 wide, 6 high
    'A': (4, [[(0, 0), (0, 4.4), (1.4, 6), (4, 6), (4, 0)], [(0, 2.4), (4, 2.4)]]), 'B': (4, [[(0, 0), (0, 6), (3.6, 6), (3.6, 3.2), (4, 2.8), (4, 0), (0, 0)], [(0, 3.1), (3.6, 3.1)]]), 'C': (3.6, [[(3.6, 6), (0, 6), (0, 0), (3.6, 0)]]), 'Ç': (3.6, [[(3.6, 6), (0, 6), (0, 0), (3.6, 0)], [(1.9, 0), (1.4, -1.5)]]), 'D': (4, [[(0, 0), (0, 6), (2.8, 6), (4, 4.6), (4, 0), (0, 0)]]), 'E': (3.4, [[(3.4, 6), (0, 6), (0, 0), (3.4, 0)], [(0, 3.1), (2.9, 3.1)]]),
    'G': (4, [[(4, 6), (0, 6), (0, 0), (4, 0), (4, 2.9), (2.2, 2.9)]]), 'I': (.1, [[(0, 0), (0, 6)]]), 'İ': (.1, [[(0, 0), (0, 6)], [(-.05, 7.7), (.05, 8.1)]]), 'K': (3.8, [[(0, 0), (0, 6)], [(3.8, 6), (.8, 3.1), (3.8, 0)], [(0, 3.1), (.8, 3.1)]]), 'L': (3.2, [[(0, 6), (0, 0), (3.2, 0)]]), 'M': (4.8, [[(0, 0), (0, 6), (2.4, 2.6), (4.8, 6), (4.8, 0)]]), 'N': (4, [[(0, 0), (0, 6), (4, 0), (4, 6)]]), 'O': (4, [[(1.2, 0), (0, 0), (0, 6), (4, 6), (4, 0), (1.2, 0)]]), 'Ö': (4, [[(1.2, 0), (0, 0), (0, 6), (4, 6), (4, 0), (1.2, 0)], [(1.1, 7.3), (1.1, 8.1)], [(2.9, 7.3), (2.9, 8.1)]]), 'P': (4, [[(0, 0), (0, 6), (4, 6), (4, 2.7), (0, 2.7)]]), 'R': (4, [[(0, 0), (0, 6), (4, 6), (4, 2.8), (0, 2.8)], [(1.8, 2.8), (4, 0)]]), 'S': (4, [[(4, 6), (0, 6), (0, 3.1), (4, 3.1), (4, 0), (0, 0)]]), 'Ş': (4, [[(4, 6), (0, 6), (0, 3.1), (4, 3.1), (4, 0), (0, 0)], [(2.1, 0), (1.6, -1.5)]]),
    'T': (4, [[(0, 6), (4, 6)], [(2, 6), (2, 0)]]), 'U': (4, [[(0, 6), (0, 0), (4, 0), (4, 6)]]), 'V': (4, [[(0, 6), (2, 0), (4, 6)]]), 'Y': (4, [[(0, 6), (2, 3), (4, 6)], [(2, 3), (2, 0)]]), 'Z': (4, [[(0, 6), (4, 6), (0, 0), (4, 0)]]), '0': (4, [[(1.2, 0), (0, 0), (0, 6), (4, 6), (4, 0), (1.2, 0)]]), '2': (4, [[(0, 6), (4, 6), (4, 3.1), (0, 3.1), (0, 0), (4, 0)]]), '9': (4, [[(4, 0), (4, 6), (0, 6), (0, 2.8), (4, 2.8)]]), ' ': (2.6, []), '/': (2, [[(0, -.5), (2, 6.5)]]),
}


def ribbon(P_, w):
    """Outline of a line of width w through the points, corners mitred."""
    P_ = np.asarray(P_, float); shut = len(P_) > 3 and np.allclose(P_[0], P_[-1]); d = np.diff(P_, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([-d[:, 1], d[:, 0]], 1); a, b = np.r_[n[:1], n], np.r_[n, n[-1:]]
    if shut: a[0], b[-1] = n[-1], n[0]
    m = a + b; m *= (1 / np.maximum(.5, (m * a).sum(1)))[:, None]; L_, R_ = P_ + m * w / 2, P_ - m * w / 2; return [np.r_[R_, L_[::-1]]]


def small(text, h, w=.17, gap=1.7):
    """Small print h high -> outlines, width."""
    out, x, k = [], 0.0, h / 6
    for c in text:
        q, L_ = STROKE[c]
        for l in L_: out += [(r + [x, 0]) * k for r in ribbon(l, w * 6)]
        x += q + gap
    return out, (x - gap) * k


class Sheet:
    """Drawing on the side faces: shapes(side) -> [(colour, outline, hole)], the last one that covers a triangle wins."""
    def __init__(s): s.L = {1: [], -1: []}
    def put(s, side, c, loops): s.L[side].append((c, [np.asarray(l, float) for l in loops]))
    def feats(s, side): return [l for _, L_ in s.L[side] for l in L_]
    def colour(s, P_, side, c0):
        c = np.asarray(c0).copy()
        for k, L_ in s.L[side]: c[inside(L_, P_[:, :2])] = k
        return c


def text_on(sh, side, ax, s0, s1, lo, hi, text, c, outline_=None, gap=.30):
    """Large letters between two lines (heights lo, hi above the axis at both ends) from s0 to s1. They read towards the head on the right side of the bike and towards the bottom bracket on the left."""
    W, w = word(text, gap); f = lambda q: (lambda u: ax.at(1, 0) * 0 + np.stack([ax.at(a, l + (h - l) * v) for a, l, h, v in zip(u, lo(u), hi(u), q[:, 1])]))((s0 + (s1 - s0) * (q[:, 0] + SLANT * q[:, 1] * 1.0) / (w + SLANT)) if side > 0 else (s1 - (s1 - s0) * (q[:, 0] + SLANT * q[:, 1]) / (w + SLANT)))
    ccw = lambda q: q if (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum() > 0 else q[::-1]; L_ = [(ccw(f(q)), h) for q, h in W]
    if outline_: sh.put(side, outline_[0], [shrink(q, outline_[1] if h else -outline_[1]) for q, h in L_])
    sh.put(side, c, [q for q, _ in L_])


# Small stickers: picture in the atlas -> (text, height of the letters, width and height of the sticker)
STICK = {'soz': ('TEK ÇİZGİ TEK VURUŞ', .0044, .0766, .0088), 'karbon': ('KARBON GÖVDE', .0040, .0516, .0082)}


def art_stick(n):
    """White thin letters on black."""
    t, h, w, hh = STICK[n]; p = B.Art(n, '#0f1012', .26); L_, wt = small(t, h, .19); x0, y0 = .0030, (hh - h) / 2; k = SLANT * .8; f = lambda q: np.c_[q[:, 0] + x0 + k * (q[:, 1] + y0), q[:, 1] + y0]; [p.put([f(q)], '#f2f1ec') for q in L_]
    log(f'  sticker {n}: letters end at {1000 * (x0 + wt + k * hh):.1f} of {1000 * w:.1f} mm'); return p


POST = (.0560, .0086)                                # print on the seat post: length, height


def art_post():
    """Name and scale, printed straight on the black tube."""
    p = B.Art('post', B.BLK, .50); [p.put([q + [.0010, .0022]], '#b9b8b2') for q in small('BOYNUZ', .0042, .19)[0]]
    for i in range(11): x, h = .0330 + i * .0021, .0052 if i % 5 == 0 else .0030; p.put([np.array([(x, .0016), (x + .00034, .0016), (x + .00034, .0016 + h), (x, .0016 + h)])], '#b9b8b2')
    return p


def d_post():
    r = .01406; return cat([B.decal('post', lambda u, v, s=s: (lambda q, a: np.stack([q[..., 0] + MAST.n[0] * s * r * np.sin(a), q[..., 1] + MAST.n[1] * s * r * np.sin(a), s * r * np.cos(a)], -1))(MT + MD * (.0150 + u * POST[0])[..., None], (v - .5) * POST[1] / r), 1, 4, lambda c, s=s: c * 0 + [0, 0, s]) for s in (1, -1)])


def sticker(n, tree, ax, s0, t0, side, nu=4):
    """Sticker n on the side of a part, along the line ax from s0, its lower edge t0 above it. Reads forwards on the right, backwards on the left."""
    from mathutils import Vector
    w, hh = STICK[n][2:]; k = SLANT * .8
    def f(u, v):
        x = u * w + k * v * hh; q = ax.p + ax.d * (s0 + (x if side > 0 else w - x))[..., None] + ax.n * (t0 + v * hh)[..., None]; o = np.zeros(q.shape[:-1] + (3,))
        for i in np.ndindex(q.shape[:-1]): h, m, _, _ = tree.ray_cast(Vector((*q[i], .3 * side)), Vector((0, 0, -side))); o[i] = np.array(h) + np.array(m) * .00035 * np.sign(m[2] * side)
        return o
    return B.decal(n, f, nu, 2, lambda c: c * 0 + [0, 0, side])


def g_stickers_front(): t = B.bvh_of([FRONT()[2].geo()]); return cat([sticker('soz', t, LINE, .474, -STICK['soz'][3] / 2, s) for s in (1, -1)])
def g_stickers_stay(): return cat([sticker('karbon', B.bvh_of([STAY('ss', s)[1].geo()]), LINE, .200, -STICK['karbon'][3] / 2, s) for s in (1, -1)])


def point(ax, s0, s1, w, head=.052, barb=.0085):
    """A harpoon: thin shaft from s0, head with barbs, tip at s1."""
    k = 1 if s1 > s0 else -1; return [ax.at(s0, -w), ax.at(s1 - k * (head - .016), -w), ax.at(s1 - k * head, -barb), ax.at(s1, 0), ax.at(s1 - k * head, barb), ax.at(s1 - k * (head - .016), w), ax.at(s0, w)]


NAME_S = (.158, .548)                                # the name on the down tube, from / to along its axis


def sheet_front():
    ax = AXES(); dt, tt = ax['dt'], ax['tt']; sh = Sheet(); up = lambda u: .030 + (np.asarray(u) - .12) * .028; lo = lambda u: -.036 + .0142 + 0 * np.asarray(u); hi = lambda u: up(u) - .0142
    for sd in (1, -1):
        mid = Ln(dt.at(.12, (lo(.12) + hi(.12)) / 2), dt.at(.62, (lo(.62) + hi(.62)) / 2) - dt.at(.12, (lo(.12) + hi(.12)) / 2)); sh.put(sd, 2, [point(mid, NAME_S[1] - .12 + .012, .5320, .0011, .058, .0098)]); text_on(sh, sd, dt, *NAME_S, lo, hi, 'ZIPKIN', 3, (1, .0028))
        sh.put(sd, 2, [point(tt, .557, .990, .0011, .070, .0085)]);
    return sh


def SHEET():
    if 'sheet' not in _KEEP: _KEEP['sheet'] = sheet_front()
    return _KEEP['sheet']


CUT = lambda ax, s0, k=1.0: (lambda P_: (lambda q: (q @ ax.d) - s0 - (q @ ax.n) * SLANT * k)(np.asarray(P_)[..., :2] - ax.p))       # plane across a tube, leaning like the letters
BOOT = (.118, .1050)                                 # the second colour around the bottom bracket ends here: on the down tube, on the seat tube


def boot(P_): return CUT(AXES()['dt'], BOOT[0])(P_)
def boot2(P_): q = np.asarray(P_)[..., :2] - np.array([-.030, .1420]); return q @ np.array([math.sin(rad(-30.4)), math.cos(rad(-30.4))])                        # across the seat tube, parallel to the line


def col_front(P_, tag):
    c = np.zeros(len(P_), int); side = tag % 10 == SIDE; z = boot(P_); y = boot2(P_); near = P_[:, 0] < .035; b_ = np.where(near, y, z); c[b_ < 0] = 1; c[(b_ > .0045) & (b_ < .0078)] = 1; c[_KEEP['web'].zone(P_, tag)] = 1
    for sd, off in ((1, 0), (-1, 1)): m = side & (tag // 10 % 10 == off); c[m] = SHEET().colour(P_[m], sd, c[m])
    return c


def cut_front(s):
    m = s.X[..., 0].mean(1) < .035; out = []
    for k, f in ((m, boot2), (~m, boot)):
        q = Soup(s.X[k], s.tag[k])
        for d in (0, .0045, .0078): q = slice_soup(q, lambda P_: f(P_) - d)
        out.append(q)
    return Soup.join(out)


def sheet_stay(side):
    sh = Sheet(); [sh.put(side, 2, [[LINE.at(a, -.0011), LINE.at(b, -.0011), LINE.at(b, .0011), LINE.at(a, .0011)]]) for a, b in ((.020, .194), (.258, .328))]; return sh


def col_stay(P_, tag):
    c = np.zeros(len(P_), int); right = P_[:, 2].mean() > 0; m = (tag % 10 == SIDE) & (tag // 10 % 10 == (0 if right else 1)); c[m] = sheet_stay(1 if right else -1).colour(P_[m], 1 if right else -1, c[m]); return c


def col_chain(P_, tag): return np.ones(len(P_), int)


# ======================================================================================================================
# Assembly
# ======================================================================================================================
def flat_foot(s, t0=B.T_HT0 - .0008):
    """The round lip under the head tube ends in the plane of the lower ring: below stands the crown."""
    X = s.X.copy(); q = X[..., :2] - np.asarray(S0)[:2]; t = q @ np.asarray(SU)[:2]; k = (t < t0) & (np.hypot(q @ np.asarray(SF)[:2], X[..., 2]) < .0310); X[..., :2] += np.where(k, t0 - t, 0)[..., None] * np.asarray(SU)[:2]; return Soup(X, s.tag)


def p_frame():
    yield 'Frame', 'PAINT_Frame', cat([paint(flat_foot(cut_front(FRONT()[2])), col_front, tube_of), solid(g_bosses(), 0)])
    yield 'Frame', 'Metal', g_shock_mount()
    yield 'Frame', 'PAINT_Accent', g_frame_accent()
    yield 'Frame', 'Black', cat([g_frame_black().tint(B.BLK), g_slot().tint('#101113'), FK.collar(HOSE[0], (-.96, .27, 0)).tint('#18191b'), g_stickers_front()])


def solid(g, c):
    """Turned parts in one colour of the paint: uvs from the side view."""
    X = np.concatenate([g.V[g.F], g.N if g.N.ndim == 3 else g.N[g.F]], -1); r = np.arctan2(X[..., 1] - X[..., 1].mean(), X[..., 0] - X[..., 0].mean()); return paint(Soup(np.concatenate([X, X[..., :2] - X[..., :2].reshape(-1, 2).mean(0)], -1), np.zeros(len(X), int)), lambda p, t: np.full(len(p), c))


def p_swing():
    yield 'Swingarm', 'PAINT_Frame', cat([paint(STAY('ss', s)[1], col_stay) for s in (1, -1)])
    yield 'Swingarm', 'Satin', cat([B.g_brake_bracket()]).tint(B.BLK)
    yield 'Swingarm', 'Metal', cat([B.g_bracket_bolts(), g_arm_metal()])
    yield 'Swingarm', 'Black', g_stickers_stay()


def p_linkage():
    yield 'Link', 'PAINT_Frame', cat([*[paint(STAY('cs', s)[1], col_chain) for s in (1, -1)], solid(g_yoke(), 1)])
    yield 'Link', 'Metal', g_link_metal()
    yield 'Link', 'Black', g_bow().tint('#18191b')
    a, b = g_rocker(); yield 'Rocker', 'AnoMatt', a.tint('#7b7e86')
    yield 'Rocker', 'Metal', b.tint('#aeb2b8')
    yield 'Rocker', 'Metal', g_rocker_metal()


def p_shock():
    yield 'ShockShaft', 'Black', cat([cat([g_shock_head(), g_shock_dark()]).tint(B.BLK), d_can()])
    yield 'ShockShaft', 'PAINT_Accent', g_shock_accent()
    yield 'ShockSpring', 'PAINT_Spring', B.shk(SHK.coil())
    yield 'ShockSpring', 'Black', B.shk(SHK.rate())
    yield 'ShockBody', 'Polish', B.shk(lathe([(.0070, .1000), (.0070, SHL - .016)], 14)).tint('#d9dbde')
    for g, c in SHK.foot(): yield 'ShockBody', 'Ano', B.shk(g).tint(c)
    yield 'ShockBody', 'Rubber', B.shk(SHK.bumper()).tint('#e8b21c')


def p_drive():
    for n, m, g in B.PARTS['drivetrain']():
        if n != 'Idler' and g.tris: yield n, m, g


def p_saddle():
    yield 'Frame', 'Black', B.g_saddle().move(SAD)
    yield 'Frame', 'PAINT_Accent', B.g_saddle_trim().move(SAD)
    yield 'Frame', 'Metal', B.g_saddle_rails().tint('#b5ada2').move(SAD)
    yield 'Frame', 'Black', cat([g_saddle_clamp(), d_post()])
    yield 'Frame', 'Metal', g_collar_bolt()


def p_guards():
    yield 'Frame', 'Rubber', cat([g_dt_guard(), g_ports().tint('#242527')])
    yield 'Link', 'Rubber', g_stay_guard()
    yield 'Swingarm', 'Rubber', g_seat_guard()


PARTS = {**B.PARTS, 'frame': p_frame, 'swingarm': p_swing, 'linkage': p_linkage, 'shock': p_shock, 'drivetrain': p_drive, 'saddle': p_saddle, 'guards': p_guards}


def assemble(names):
    bucket = {}
    for n in names:
        for node, mat_, g in PARTS[n]():
            if mat_ in B.FIN: g, mat_ = B.on_finish(g, mat_), 'Parts'
            bucket.setdefault((node, mat_), []).append(g)
    return {k: cat(v) for k, v in bucket.items()}


def check(bucket, steps=(0, .05, .10, .15, .20)):
    """Do parts cut into each other anywhere in the travel? Overlapping triangles away from the pivots and the air between tyre, frame and saddle, in mm."""
    from mathutils import Vector
    g = lambda *n: cat([Geo(v.V, v.F, np.zeros((len(v.F), 3, 3))) for k, v in bucket.items() if k[0] in n]); G = {'frame': g('Frame'), 'crank': g('Crank'), 'arm': g('Swingarm'), 'wheel': g('RearWheel', 'Cassette'), 'link': g('Link'), 'rocker': g('Rocker'), 'shock': g('ShockBody'), 'shaft': g('ShockShaft')}
    pairs = [('frame', 'arm'), ('frame', 'wheel'), ('frame', 'link'), ('frame', 'rocker'), ('frame', 'shock'), ('frame', 'shaft'), ('arm', 'wheel'), ('arm', 'link'), ('arm', 'rocker'), ('arm', 'shock'), ('arm', 'shaft'), ('link', 'shock'), ('link', 'wheel'), ('link', 'shaft'), ('rocker', 'shock'), ('rocker', 'wheel'), ('crank', 'arm'), ('crank', 'link'), ('shock', 'wheel'), ('shaft', 'wheel'), ('rocker', 'shaft')]
    for t in steps:
        q = kin(t); mv = {'arm': (L2, q['l'], q['th']), 'wheel': (L2, q['l'], q['th']), 'link': (L1, L1, q['a']), 'rocker': (U1, U1, q['up']), 'shock': (M, M, q['sh']), 'shaft': (K, q['k'], q['sh'])}; now, tree = {}, {}
        for n, x in G.items(): o, p, a = mv.get(n, (L1, L1, 0)); now[n] = Geo(x.V.copy(), x.F).rz(a, o).move((*(p - o), 0)); tree[n] = B.bvh_of([now[n]])
        piv = np.array([L1, U1, M, q['l'], q['u'], q['k']]); out = []
        for a, b in pairs:
            i = np.array([x[0] for x in tree[a].overlap(tree[b])], int)
            if not len(i): continue
            c = now[a].V[now[a].F[np.unique(i)]].mean(1); c = c[np.linalg.norm(c[:, None, :2] - piv, axis=2).min(1) > .0215]
            if len(c): out.append(f'{a}/{b} {len(c)}: ' + ' '.join(str(np.round(v * 1000).astype(int).tolist()) for v in c[np.linspace(0, len(c) - 1, min(len(c), 5)).astype(int)]))
        w = now['wheel']; tyre = [Vector(v) for v in w.V[(np.hypot(w.V[:, 0] - q['ax'][0], w.V[:, 1] - q['ax'][1]) > .34)].tolist()]; near = lambda n: (lambda b: 1000 * b[3])(min((tree[n].find_nearest(v) for v in tyre), key=lambda b: b[3])); where = min((tree['frame'].find_nearest(v) for v in tyre), key=lambda b: b[3])[0]
        print(f'{t * 1000:4.0f} mm: tyre to frame and saddle {near("frame"):.1f} at {[round(1000 * v) for v in where]}, to seat stay {near("arm"):.1f}, to chain stay {near("link"):.1f}, to rocker {near("rocker"):.1f} |', '; '.join(out) or 'nothing touches')
    for t in (.10, .15, .18, .20):                                          # fork: tyre, crown and fender against the frame
        tr = B.bvh_of([G['frame']]); f = g('ForkLower', 'FrontWheel'); f.move((*(SU * t), 0)); i = np.array([x[1] for x in tr.overlap(B.bvh_of([f]))], int); near = min(tr.find_nearest(Vector(v))[3] for v in f.V[(f.V[:, 0] < .62) & (np.abs(f.V[:, 2]) < .05)].tolist())
        print(f'{t * 1000:4.0f} mm at the fork: {near * 1000:.1f} mm to the frame,', f'{len(np.unique(i))} overlap at {np.round(f.V[f.F[np.unique(i)]].mean((0, 1)) * 1000).astype(int).tolist()}' if len(i) else 'nothing touches')


def p_axle(): yield 'Swingarm', 'Metal', B.g_axles_r().tint(B.DARK)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default=','.join(PARTS)); ap.add_argument('--out', default='assets/models/bike_t.glb'); ap.add_argument('--warm', type=float, default=0); ap.add_argument('--fast', action='store_true'); ap.add_argument('--kin', action='store_true'); ap.add_argument('--check', action='store_true'); ap.add_argument('--whole', action='store_true'); a = ap.parse_args()
    if a.kin: bkit.reset(); adopt(); return kin_table()
    bkit.reset(); adopt(a.whole or a.check)
    if a.warm: B.DEADLINE[0] = a.warm
    if not (a.whole or a.check): PARTS['wheels'] = p_axle; a.parts = ','.join(n for n in a.parts.split(',') if n not in ('fork', 'cockpit'))          # what lives in bike_parts.glb is not needed here
    try:
        bucket = assemble(a.parts.split(',')); bucket = bucket if a.whole or a.check else B.split(bucket, False)
        if a.check: return check(bucket)
        if not a.fast: bucket = B.finish(bucket, 't')
    except B.OutOfTime as e: log('cache not complete yet, next:', e); return
    if a.warm: log('cache warm'); return
    tmp = os.path.join(B.CACHE, 'tex_t'); os.makedirs(tmp, exist_ok=True); tex = {}; f = lambda n: os.path.join(tmp, n + '.webp'); BC = 'baseColorTexture'; tex['PAINT_Frame'] = {BC: B.save_mask(bands(), f('PAINT_Frame'))}; k = ('ForkLower', 'PAINT_Fork')
    if k in bucket: _, M_ = B.fork_paint([bucket[k]]); tex['PAINT_Fork'] = {BC: B.save_mask(M_, f('PAINT_Fork'))}
    if any(k[1] == 'PAINT_Rim' for k in bucket): tex['PAINT_Rim'] = {BC: B.save_mask(B.rim_mask(), f('PAINT_Rim'))}
    base, orm, nor, alpha = B.parts_images(); tex['Parts'] = tex['Rotor'] = {BC: B.save_color(base, f('Parts'), 92, alpha), 'metallicRoughnessTexture': B.save_mask(orm, f('Parts_orm')), 'normalTexture': B.save_mask(nor, f('Parts_normal'))}
    if any(k[1] == 'Plate' for k in bucket):
        from PIL import Image
        Image.fromarray(np.round(B.plate_image() * 255).astype(np.uint8), 'RGBA').save(f('Plate'), lossless=True, quality=100, method=6, exact=True); tex['Plate'] = {BC: f('Plate')}
    for k in sorted(bucket): print('   ', k, bucket[k].tris)
    B.write_glb(a.out, bucket, tex, B.chain_instances() if 'drivetrain' in a.parts else None); print('    textures KB:', {os.path.basename(v)[:-5]: os.path.getsize(v) // 1024 for t in tex.values() for v in t.values()})


if __name__ == '__main__': main()
