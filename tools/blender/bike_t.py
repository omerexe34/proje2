"""The turquoise carbon bike ZIPKIN -> assets/models/bike_t.glb

    PY=python3      # 3.13 with tools/bake/requirements.txt
    $PY tools/blender/bike_t.py                      # everything; --fast, --warm, --parts, --whole and --out as in bike.py
    $PY tools/blender/bike_t.py --kin                # only the table of the rear suspension
    $PY tools/blender/bike_t.py --check              # do parts touch anywhere in the travel?

Fork, wheels, drivetrain, brakes, bar, the atlas and the writer come from bike.py; adopt() hands it the pivots of this frame. New here are the front
triangle, the stays, the rocker, the shock with its mounts, the dropouts, the guards, the chain guide and the livery.

Rear suspension   A Horst link: chain stay L1-L2 (node Link), seat stay with the axle between L2 and U2 (node Swingarm), rocker U1-U2-K on the down tube (node Rocker).
                  Rocker and seat stay read as one line, broken only by the round joint U2. The rocker pushes the shock up against the mount M on the down tube. kin()
                  solves it exactly; src/render/bikeRig.js does the same from extras.rig (kind 'vpp', eye 'upper': M is the eye on the frame, K the one on the rocker).
Surfaces          Moulded carbon: every part is a pillow. Its outline in the side view is made of straight lines and true arcs; inside, the thickness follows a field u with
                  e² Δu - u = -1 and u = 0 on the outline, half thickness = H sqrt(u (2 - u)). So the edge is always round, tubes melt into each other without a seam and the
                  light runs along them without a wave. Small e = flat sides with round edges, large e = an ellipse. The normals are exact, also on the silhouette.
Mesh              Rows along the outline at steps of equal turn of the normal (they follow the slope of u), inside them triangles only where the light needs them.
Livery            One colour. A small mark at the head tube and the name on the down tube are cut into the side faces, so their edges stay sharp however close the camera
                  comes. The mask is only four plain bands; the uvs keep the true size and run along the tubes, so that weave and flakes of the paint (src/render/shine.js) lie right.
"""
import os, sys, math, hashlib, inspect, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bike as B
import bkit
import frame_kit as FK
from bike import (A, FA, S0, SU, SF, Q, Geo, cat, grid, lathe, sweep, catm, boxg, bolt, plate, circle, round_poly, union, cyl, boxf, sculpt, face_normals, circ2, cap2, U2, outline, pair, fin, log)

rad, deg = math.radians, math.degrees
V2 = lambda x, y: np.array([x, y], float)
cm = lambda *q: np.array(q, float) / 100             # lengths of the side view are written in centimetres from the bottom bracket

# ======================================================================================================================
# Pivots (side view, suspension extended)
# ======================================================================================================================
L1 = V2(-.0230, .0815)                               # main pivot: chain stay on the foot of the seat tube
L2 = V2(-.3580, -.0290)                              # chain stay on the dropout, in front of the axle
U1 = V2(.1600, .1450)                                # rocker on the down tube
U2_ = V2(.0320, .1540)                               # rocker: seat stay
K = V2(.0500, .1060)                                 # rocker: lower eye of the shock
M = V2(.2020, .2980)                                 # upper eye of the shock on the frame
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
# Lines of the side view
# ======================================================================================================================
class Ln:
    """A directed line of the side view; n points to its left."""
    def __init__(s, p, d): s.p = np.asarray(p, float); d = np.asarray(d, float); s.d = d / np.hypot(*d); s.n = V2(-s.d[1], s.d[0])
    def at(s, t, h=0.0): return s.p + s.d * t + s.n * h
    def of(s, q): v = np.asarray(q, float)[..., :2] - s.p; return v @ s.d, v @ s.n                  # along, left


def thru(a, b): l = Ln(a, np.subtract(b, a)); l.len = float(np.hypot(*np.subtract(b, a))); return l


def meet(a, b): t = np.linalg.solve(np.stack([a.d, -b.d], 1), b.p - a.p)[0]; return a.p + a.d * t


def tangent(c0, r0, c1, r1):
    """Line from circle to circle that has both on its left."""
    d = np.subtract(c1, c0); f = math.atan2(d[1], d[0]) - math.asin((r1 - r0) / np.hypot(*d)); e = V2(math.cos(f), math.sin(f)); return Ln(np.asarray(c0) - V2(-e[1], e[0]) * r0, e)


def smooth_line(pts, w=.030):
    """Line through the points (x, z), its corners rounded over the width w."""
    p = np.array(sorted(pts), float); xs = np.linspace(p[0, 0] - .1, p[-1, 0] + .1, 1200); z = np.interp(xs, *p.T); k = max(1, int(w / (xs[1] - xs[0]))); ker = np.hanning(k + 2)[1:-1]; ker /= ker.sum(); zz = np.convolve(np.pad(z, k, mode='edge'), ker, 'same')[k:-k]
    return lambda x: np.interp(x, xs, zz)


# ======================================================================================================================
# Pillows
# ======================================================================================================================
class Shape:
    """Closed outline from corners (point, radius), material on the left: straight lines and true arcs. cut: numbers of the edges (corner i to i + 1) where the part is only cut off, like the ends of a tube.
    Columns for the mesh: P, N (outwards), edge (number of the straight edge, -1 on an arc or at a corner between two kinds of edge)."""
    def __init__(s, corners, cut=(), step=.050, arc=13.0, dense=()):
        C = [np.asarray(c[0], float) for c in corners]; R = [float(c[1]) for c in corners]; n = len(C); un = lambda v: v / np.hypot(*v); right = lambda e: V2(e[1], -e[0]); s.cut = set(cut)
        E = [un(C[(i + 1) % n] - C[i]) for i in range(n)]; Ls = [float(np.hypot(*(C[(i + 1) % n] - C[i]))) for i in range(n)]; turn = [math.atan2(E[i - 1][0] * E[i][1] - E[i - 1][1] * E[i][0], E[i - 1] @ E[i]) for i in range(n)]; q = [r * math.tan(abs(t) / 2) for r, t in zip(R, turn)]
        for i in range(n):
            if q[i] + q[(i + 1) % n] > Ls[i] + 1e-6: raise SystemExit(f'outline: corners {i} and {(i + 1) % n} need {1000 * (q[i] + q[(i + 1) % n]):.1f} mm, the edge has {1000 * Ls[i]:.1f}')
        s.C, s.R, s.E, s.q, s.turn, s.Ls = C, R, E, q, turn, Ls; P_, N_, ed = [], [], []; s.run = []
        for i in range(n):
            j = (i + 1) % n; e0, e1 = E[i - 1], E[i]; c0, c1 = (i - 1) % n in s.cut, i in s.cut
            if c0 or c1: P_.append(C[i]); N_.append(right(e1 if c0 else e0)); ed.append(-1)                       # end of a tube: the column runs along the cut
            else:
                m = max(1, math.ceil(abs(deg(turn[i])) / min(arc, max(2.4, 2 * deg(math.acos(1 - 2.2e-4 / max(R[i], 1e-3))))))) if R[i] > 0 else 0; sg = 1 if turn[i] > 0 else -1; c = C[i] - e0 * q[i] - right(e0) * R[i] * sg
                for k in range(m + 1): nn = rot2(right(e0), V2(0, 0), turn[i] * k / m); P_.append(c + nn * R[i] * sg); N_.append(nn); ed.append(-1)
            if c1: s.run.append(len(P_) - 1); continue                       # nothing between the two ends of a cut
            l = Ls[i] - (0 if c0 else q[i]) - q[j] * (0 if j in s.cut else 1); st = next((d[2] for d in dense if d[0] == i), step); k_ = max(1, math.ceil(l / st - .15)); a = C[i] + e1 * (0 if c0 else q[i])
            for k in range(1, k_): P_.append(a + e1 * l * k / k_); N_.append(right(e1)); ed.append(i)
        s.P, s.N, s.edge = np.array(P_), np.array(N_), np.array(ed)

    def fine(s, h):
        """Close points along the outline and whether each lies on a cut (without its ends)."""
        out, free, n = [], [], len(s.C)
        for i in range(n):
            j = (i + 1) % n; c0, c1 = (i - 1) % n in s.cut, i in s.cut; e0 = s.E[i - 1]; r = V2(e0[1], -e0[0])
            if c0 or c1 or s.R[i] <= 0: out.append(s.C[i][None]); free.append(np.zeros(1, bool))
            else:
                m = max(2, math.ceil(abs(s.turn[i]) * s.R[i] / h)); sg = 1 if s.turn[i] > 0 else -1; c = s.C[i] - e0 * s.q[i] - r * s.R[i] * sg; a = s.turn[i] * np.linspace(0, 1, m + 1); out.append(c + np.stack([r[0] * np.cos(a) - r[1] * np.sin(a), r[0] * np.sin(a) + r[1] * np.cos(a)], 1) * s.R[i] * sg); free.append(np.zeros(m + 1, bool))
            a, b = s.C[i] + s.E[i] * (0 if c0 or c1 else s.q[i]), s.C[j] - s.E[i] * (0 if c1 or j in s.cut else s.q[j]); l = np.hypot(*(b - a)); m = max(1, math.ceil(l / h))
            if m > 1 and l > 1e-7: t = np.linspace(0, 1, m + 1)[1:-1, None]; out.append(a + (b - a) * t); free.append(np.full(m - 1, c1))
        return np.concatenate(out), np.concatenate(free)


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


class Pillow:
    """The field u over the area between the outlines and the half thickness H sqrt(u (2 - u)) from it. thick: [(point, half thickness)] along the middle of the tubes; eps: number or function of the points."""
    def __init__(s, shapes, thick, eps, h=.0020, smooth=0.0):
        from scipy.spatial import Delaunay, cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve
        from scipy.interpolate import RBFInterpolator
        s.shapes = shapes; fine = [q.fine(h) for q in shapes]; loops = [q[0] for q in fine]; s.loops = loops; X = np.concatenate(loops); fr = np.concatenate([q[1] for q in fine]); _, i = np.unique(np.round(X / 2e-6).astype(np.int64), axis=0, return_index=True); X, fr = X[np.sort(i)], fr[np.sort(i)]; nb = len(X); lo, hi = X.min(0), X.max(0)
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h * .866)); gx = gx + (np.arange(gx.shape[0]) % 2)[:, None] * h / 2; g = np.stack([gx.ravel(), gy.ravel()], 1); g = g[inside(loops, g)]; g = g[cKDTree(X).query(g)[0] > h * .60]
        P_ = np.concatenate([X, g]); F = Delaunay(P_).simplices; F = F[inside(loops, P_[F].mean(1))]; a, b, c = P_[F[:, 0]], P_[F[:, 1]], P_[F[:, 2]]; ar = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2; ok = ar > 1e-10; F, a, b, c, ar = F[ok], a[ok], b[ok], c[ok], ar[ok]
        e = np.stack([c - b, a - c, b - a], 1); m = P_[F].mean(1); e2 = (eps(m) if callable(eps) else np.full(len(m), eps)) ** 2; L = np.einsum('mik,mjk->mij', e, e) / (4 * ar)[:, None, None] * e2[:, None, None]; n = len(P_); I, J = np.repeat(F, 3, 1).ravel(), np.tile(F, 3).ravel(); mass = np.bincount(F.ravel(), np.repeat(ar / 3, 3), minlength=n)
        A_ = (coo_matrix((L.ravel(), (I, J)), (n, n)) + coo_matrix((mass, (np.arange(n), np.arange(n))), (n, n))).tocsr(); go = np.r_[fr, np.ones(n - nb, bool)] & (mass > 0); k = np.flatnonzero(go); u = np.zeros(n); u[k] = spsolve(A_[k][:, k].tocsc(), mass[k]); keep = mass > 0; s.P, s.u, s.F_, s.n_all = P_[keep], u[keep], F, n; s.tree = cKDTree(s.P)
        T_ = np.array([q[0] for q in thick], float); t = np.array([q[1] for q in thick], float); ut = s.at(T_)[0]; hh = t / np.sqrt(ut * (2 - ut)); d = T_ - T_.mean(0); flat = np.linalg.svd(d)[1]
        if len(T_) > 3 and flat[1] > .10 * flat[0]: s.H = RBFInterpolator(T_ * 10, hh, kernel='thin_plate_spline', smoothing=smooth)(s.P * 10)
        else: M_ = np.c_[np.ones(len(d)), d @ np.linalg.svd(d)[2][0]]; c = np.linalg.lstsq(M_, hh, rcond=None)[0]; x = (s.P - T_.mean(0)) @ np.linalg.svd(d)[2][0]; s.H = c[0] + c[1] * np.clip(x, M_[:, 1].min() - .01, M_[:, 1].max() + .01)               # points on one line: an even taper

    def at(s, q, val=None, m=16):
        """-> u, slope of u (and the same of the field val) at the points q, from a parabola through the nearest nodes."""
        q = np.asarray(q, float).reshape(-1, 2); d, i = s.tree.query(q, m); w = np.exp(-(d / (d[:, -1:] * .60)) ** 2); v = (s.P[i] - q[:, None]) / 5e-3; M_ = np.stack([np.ones(d.shape), v[..., 0], v[..., 1], v[..., 0] ** 2, v[..., 0] * v[..., 1], v[..., 1] ** 2], -1) * w[..., None]
        G = np.linalg.solve(np.einsum('nki,nkj->nij', M_, M_) + np.eye(6) * 1e-9, np.transpose(M_, (0, 2, 1))); r = lambda f: (lambda c: (c[:, 0], c[:, 1:3] / 5e-3))(np.einsum('nik,nk->ni', G, f[i] * w)); return r(s.u) if val is None else (*r(s.u), *r(val))

    def surf(s, q):
        """-> height z, normal (n,3) at the points q; both also right on the outline, where the surface stands upright."""
        u, gu, H, gH = s.at(q, s.H); u = np.clip(u, 0, 1); w = u * (2 - u); z = H * np.sqrt(w); n = np.c_[-(H * w)[:, None] * gH - (H * H * (1 - u))[:, None] * gu, z]; return z, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def __call__(s, q):
        """-> height, slope (dz/dx, dz/dy): what fill() asks for."""
        z, n = s.surf(q); return z, -n[:, :2] / np.maximum(n[:, 2:], .02)

    def trace(s, shape, tilts, d=.0004):
        """Points on the way up from every column of an outline where the normal has turned by `tilts` degrees out of the side view (rows of the mesh), and the way along the surface to each."""
        q = shape.P - shape.N * 2e-5; v = -shape.N; n = len(q); tr, way, til = [shape.P.copy()], [np.zeros(n)], [np.zeros(n)]; live = np.ones(n, bool); z0 = np.zeros(n); g0 = np.zeros(n); last = np.zeros(n)
        for k in range(int(.07 / d)):
            for half in (.5, 1.0): _, g = s.at(q if half == .5 else q + v * d / 2); l = np.linalg.norm(g, axis=1); w = g / np.maximum(l, 1e-9)[:, None]; ok = (w * v).sum(1) > .3; live &= ok; v = np.where(ok[:, None], w, v)
            q1 = np.where(live[:, None], q + v * d, q); z, nn = s.surf(q1); t = np.degrees(np.arcsin(np.clip(nn[:, 2], 0, 1))); live &= t > last - .02; q = np.where(live[:, None], q1, q); step = np.where(live, np.hypot(d, z - z0), 0); g0 = g0 + step; z0 = np.where(live, z, z0); last = np.where(live, t, last); tr.append(q.copy()); way.append(g0.copy()); til.append(last.copy()); live &= last < tilts[-1] + 1
            if not live.any(): break
        tr, way, til = np.array(tr), np.array(way), np.array(til); out, len_ = [], []
        for a in tilts:
            r = np.empty((n, 2)); l = np.empty(n)
            for i in range(n):
                k = int(np.argmax(til[:, i] >= a)) if (til[:, i] >= a).any() else -1
                if k <= 0: r[i], l[i] = (tr[-1, i], way[-1, i]) if k < 0 else (tr[0, i], 0)
                else: f = (a - til[k - 1, i]) / max(til[k, i] - til[k - 1, i], 1e-9); r[i], l[i] = tr[k - 1, i] + (tr[k, i] - tr[k - 1, i]) * f, way[k - 1, i] + (way[k, i] - way[k - 1, i]) * f
            out.append(r); len_.append(l)
        return out, len_


BARS = np.array([(1, 1, 1), (2, 2, .4), (2, .4, 2), (.4, 2, 2)]) / np.array([[3], [4.4], [4.4], [4.4]])
_nrm = lambda g: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(np.c_[-g, np.ones(len(g))])


def off_by(mem, X, F, z, N):
    """How far normals and heights inside every triangle are from the true surface, at four points of each."""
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
        if not Q: break
        Q = np.array(Q); t, t2, a, b, c, d = Q.T; ok = (cr(a, d, c) > 1e-9) & (cr(d, b, c) > 1e-9); Q = Q[ok]
        if not len(Q): break
        t, t2, a, b, c, d = Q.T; T1, T2 = np.stack([a, d, c], 1), np.stack([d, b, c], 1); thin = lambda T: 2 * area(T) / np.linalg.norm(X[T] - np.roll(X[T], 1, 1), axis=2).max(1) < .0004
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
    """Corner normals so that the normals BETWEEN the corners fit the surface best (least squares over the area), instead of only the corners themselves."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    b = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)], float); b = (b + .4) / 5.2; m = len(b); a = X[F]; ar = np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])) / 2 + 1e-9
    _, g = mem(np.einsum('bk,mkj->mbj', b, a).reshape(-1, 2)); n1 = _nrm(g).reshape(-1, m, 3); n = len(X); L = np.einsum('bi,bj->ij', b, b) / m; I, J = np.repeat(F, 3, 1).ravel(), np.tile(F, 3).ravel(); M_ = coo_matrix(((ar[:, None] * L.ravel()).ravel(), (I, J)), (n, n)).tocsr(); R = np.zeros((n, 3))
    q = np.einsum('bi,mbj,m->mij', b, n1, ar / m); [np.add.at(R, F[:, i], q[:, i]) for i in range(3)]; D = diags(keep * np.asarray(M_.sum(1)).ravel() + 1e-12); out = spsolve((M_ + D).tocsc(), R + D @ N); return out / np.linalg.norm(out, axis=1, keepdims=True)


def fill(loops, mem, feats=(), tol=(.012, .00025), rounds=9, near=.0065, soft=None):
    """Triangles of the side face: coarse where the surface is even, finer where its slope turns. feats: [(points, closed)] lines that must be edges of the mesh. soft(points): how much rougher it may be there.
    -> points (n,2) (first those of the loops), F, height, normals (n,3)"""
    P_, E = [], []
    for l in loops: n = len(P_); P_ += l.tolist(); E += [(n + i, n + (i + 1) % len(l)) for i in range(len(l))]
    for f, shut in feats:
        f = np.asarray(f, float); m = len(f) - (0 if shut else 1); d = np.linalg.norm(np.roll(f, -1, 0) - f, axis=1); k = np.maximum(1, np.ceil(d / .055 - .2)).astype(int); f = np.concatenate([f[i] + (f[(i + 1) % len(f)] - f[i]) * (np.arange(k[i]) / k[i])[:, None] for i in range(m)] + ([] if shut else [f[-1:]])); n = len(P_); P_ += f.tolist(); E += [(n + i, n + i + 1) for i in range(len(f) - 1)] + ([(n + len(f) - 1, n)] if shut else [])
    P_ = np.array(P_); extra = np.zeros((0, 2)); fixed = {(min(a, b), max(a, b)) for a, b in E}; area = lambda a: np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])) / 2
    for r in range(rounds):
        X, F = cdt(np.concatenate([P_, extra]), E); F = F[inside(loops, X[F].mean(1))]; F = F[area(X[F]) > 1e-10]; z, g = mem(X); N = _nrm(g)
        if len(X) == len(P_) + len(extra): F = flipped(mem, X, F, z, N, fixed)
        if r == rounds - 1: break
        en, ez = (q.max(1) for q in off_by(mem, X, F, z, N)); a = X[F]; k = soft(a.mean(1)) if soft else 1; en, ez = en / k, ez / k; ar = area(a); le = np.linalg.norm(a - np.roll(a, 1, 1), axis=2).max(1); bad = ((en > tol[0]) | (ez > tol[1])) & (ar > 7e-6) & (2 * ar / le > .0035)
        if not bad.any(): break
        c = a[bad].mean(1); s_ = np.maximum(en[bad] / tol[0], ez[bad] / tol[1]); o = np.argsort(-s_); pick = []
        for i in o:                                                         # never two new points close together
            if all(np.hypot(*(c[i] - q)) > near for q in pick): pick.append(c[i])
        extra = np.concatenate([extra, np.array(pick)])
    return X, F, z, settle(mem, X, F, N)


class Soup:
    """Triangles with everything the livery needs: X (m,3,8) = position, normal, place on the surface rolled out into the side view; tag (m,): RIM, SIDE or CUT, + 10 on the left side."""
    def __init__(s, X, tag): s.X, s.tag = np.asarray(X, float), np.asarray(tag, int)
    @staticmethod
    def join(L): L = [q for q in L if len(q.X)]; return Soup(np.concatenate([q.X for q in L]), np.concatenate([q.tag for q in L]))
    def mirror(s): X = s.X[:, ::-1].copy(); X[..., 2] *= -1; X[..., 5] *= -1; return Soup(X, s.tag.copy())
    def pick(s, m): return Soup(s.X[m], s.tag[m])
    def geo(s): return Geo(s.X[..., :3].reshape(-1, 3), np.arange(len(s.X) * 3).reshape(-1, 3), s.X[..., 3:6].copy())


RIM, SIDE, CUT = 0, 1, 2


# ---- what is built once is kept, also on disk under a key of everything it is made from
_KEEP = {}
def once(fn):
    def w(*a):
        if (fn.__name__, a) not in _KEEP: _KEEP[fn.__name__, a] = fn(*a)
        return _KEEP[fn.__name__, a]
    w.__name__ = fn.__name__; w.__wrapped__ = fn; return w


def footprint(fn, seen=None):
    """Source of a function and of everything it uses, through both files."""
    seen = {} if seen is None else seen
    while hasattr(fn, '__wrapped__'): fn = fn.__wrapped__
    key = fn.__module__ + '.' + fn.__qualname__
    if key in seen and fn.__name__ != '<lambda>': return ''
    seen[key] = 1; out = [inspect.getsource(fn)]; stack = [m.__code__ for m in vars(fn).values() if inspect.isfunction(m)] if inspect.isclass(fn) else [fn.__code__]; names = set(); space = vars(sys.modules[fn.__module__])
    while stack: c = stack.pop(); names |= set(c.co_names); stack += [q for q in c.co_consts if inspect.iscode(q)]
    for n in sorted(names):
        v = space.get(n, getattr(B, n, None))
        if n in ('log', 'DEADLINE', 'CACHE', 'T0', 'NODES', 'MATS', 'PARTS', 'RIG', 'HOSES', 'B', '_KEEP') or v is None or n in seen: continue
        if inspect.isfunction(v) or inspect.isclass(v):
            if v.__module__ in (__name__, 'bike'): seen[n] = 1; out.append(footprint(v, seen))
        elif isinstance(v, (np.ndarray, list, tuple, dict, float, int, str)): seen[n] = 1; out.append(n + repr(v))
    return '\n'.join(out)


def kept(fn):
    def w(*a):
        key = hashlib.sha1((footprint(fn) + repr(a)).encode()).hexdigest()[:16]; path = os.path.join(B.CACHE, f't_{fn.__name__}_{key}.npz')
        if os.path.exists(path):
            with np.load(path) as z: return Soup(z['X'], z['tag'])
        if B.DEADLINE[0] and B.time.time() - B.T0 > B.DEADLINE[0]: raise B.OutOfTime(fn.__name__)
        t = B.time.time(); s = fn(*a); os.makedirs(B.CACHE, exist_ok=True); np.savez(path + '.tmp.npz', X=s.X, tag=s.tag); os.replace(path + '.tmp.npz', path); log(f'  {fn.__name__}{a}: {len(s.X)} tris in {B.time.time() - t:.1f}s'); return s
    w.__name__ = fn.__name__; w.__wrapped__ = fn; return w


class Bent:
    """One face of a pillow whose middle runs along zm(x), made full(x) times as thick: height above the plane z = 0 on this side, and its slope."""
    def __init__(s, pil, zm, sg, full=1): s.pil, s.zm, s.sg, s.k = pil, zm, sg, full if callable(full) else lambda x: 0 * x + full
    def mid(s, x):
        if s.zm is None: return 0 * x, 0 * x
        e = 5e-4; return s.zm(x), (s.zm(x + e) - s.zm(x - e)) / (2 * e)
    def thick(s, x): e = 1e-3; return s.k(x), (s.k(x + e) - s.k(x - e)) / (2 * e)
    def __call__(s, q): z, g = s.pil(q); x = np.asarray(q)[:, 0]; m, d = s.mid(x); k, dk = s.thick(x); return z * k + s.sg * m, g * k[:, None] + np.c_[s.sg * d + dk * z, 0 * d]
    def points(s, q, n0=None):
        """-> points and normals in space; n0: the normals on the outline itself, where the surface stands upright."""
        z, n = s.pil.surf(q); m, d = s.mid(q[:, 0]); k, dk = s.thick(q[:, 0]); n = np.c_[n[:, 0] * k - dk * z * n[:, 2], n[:, 1] * k, n[:, 2]]; z = z * k
        if n0 is not None: z, n = 0 * z, np.c_[n0, 0 * z]
        n = n * [1, 1, s.sg]; n[:, 0] -= d * n[:, 2]; return np.c_[q, s.sg * z + m], n / np.linalg.norm(n, axis=1, keepdims=True)


def denser(pil, sh, tilts, tol, faces, rounds=4, least=.012):
    """More columns on the straight edges wherever the surface between two of them is not even."""
    for _ in range(rounds):
        n = len(sh.P); j = (np.arange(n) + 1) % n; l = np.linalg.norm(sh.P[j] - sh.P, axis=1); c = np.array([i for i in range(n) if i not in sh.run and l[i] > least and np.dot(sh.N[i], sh.N[j[i]]) > .9999])
        if not len(c): return
        mid = Shape.__new__(Shape); mid.P, mid.N = (sh.P[c] + sh.P[j[c]]) / 2, sh.N[c]; rm, _ = pil.trace(mid, tilts); ra, _ = pil.trace(sh, tilts); bad = np.zeros(len(c), bool)
        for f in faces:
            for k, (a, b) in enumerate(zip([sh.P] + ra, [mid.P] + rm)):
                (A3, na), (B3, nb) = f.points(a, sh.N if k == 0 else None), f.points(b, mid.N if k == 0 else None); p, d = A3[c], A3[j[c]] - A3[c]; t = np.clip(((B3 - p) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1); e = np.linalg.norm(B3 - p - d * t[:, None], axis=1); nn = na[c] + (na[j[c]] - na[c]) * t[:, None]; nn /= np.linalg.norm(nn, axis=1, keepdims=True); bad |= (e > tol[0]) | (np.linalg.norm(nn - nb, axis=1) > tol[1])
        if not bad.any(): return
        at = c[bad] + 1; sh.run = [r + int((at <= r).sum()) for r in sh.run]; sh.P, sh.N, sh.edge = np.insert(sh.P, at, mid.P[bad], 0), np.insert(sh.N, at, mid.N[bad], 0), np.insert(sh.edge, at, sh.edge[c[bad]])


def skin(pil, tilts=(26, 50, 71), feats=((), ()), tol=(.022, .0004), dtol=(.0005, .045), rounds=8, merge=.0009, zm=None, back=None, soft=None, full=(1, 1)):
    """Both faces of a pillow as a Soup. zm(x): bends the middle sideways. full: how much thicker the outer and the inner face are than the pillow, numbers or functions of x. back: (tilts, tol) of the face that looks to the middle of the bike, if it may be simpler."""
    out = []; shapes = pil.shapes
    for sg in (1, -1):
        rims, loops, face = [], [], Bent(pil, zm, sg, full[0 if sg > 0 else 1]); tl, to = back if back and sg < 0 else (tilts, tol)
        for sh in shapes:
            if sg > 0: denser(pil, sh, tilts, dtol, [Bent(pil, zm, 1, full[0]), Bent(pil, zm, -1, full[1])])
            rows, way = pil.trace(sh, tl); rows, way = [sh.P] + rows, [np.zeros(len(sh.P))] + way; last = rows[-1]; n = len(last); rep = np.arange(n)      # columns that end in the same place share one point
            for i in range(1, n):
                if (i - 1) not in sh.run and np.hypot(*(last[i] - last[rep[i - 1]])) < merge: rep[i] = rep[i - 1]
            if (n - 1) not in sh.run and np.hypot(*(last[0] - last[rep[-1]])) < merge: k = rep[-1]; rep[rep == k] = rep[0]
            last = last[rep]; rows[-1] = last; l, own, cuts = [], np.zeros(n, int), {}; base = sum(map(len, loops)); seen = {}
            for i in range(n):
                if rep[i] not in seen: seen[rep[i]] = len(l); l.append(last[i])
                own[i] = base + seen[rep[i]]
                if i in sh.run: a, b = last[i], last[(i + 1) % n]; m = max(2, round(float(np.hypot(*(b - a))) / .008)); cuts[i] = (len(l) + base, m - 1); l += [a + (b - a) * k / m for k in range(1, m)]
            loops.append(np.array(l)); rims.append((sh, rows, way, own, cuts))
        f3 = np.array([1, 1, sg]); X, F, z, N = fill(loops, face, feats[0 if sg > 0 else 1], to, rounds, soft=soft); V = np.c_[X, sg * z, N * f3, X]; T = V[F]; n = np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3])[:, 2] * sg < 0; T[n] = T[n][:, ::-1]; add = 0 if sg > 0 else 10; out.append(Soup(T, np.full(len(T), SIDE + add)))
        for sh, rows, way, own, cuts in rims:
            nr = len(rows); R = np.array([V[own] if k == nr - 1 else np.c_[(*face.points(q, sh.N if k == 0 else None), rows[-1] + sh.N * (way[-1] - w)[:, None])] for k, (q, w) in enumerate(zip(rows, way))]); n = len(sh.P); i = np.array([i for i in range(n) if i not in sh.run]); j = (i + 1) % n
            for k in range(nr - 1):
                a, b, c, d = R[k][i], R[k][j], R[k + 1][j], R[k + 1][i]; s1 = np.linalg.norm(a[:, :3] - c[:, :3], axis=1) <= np.linalg.norm(b[:, :3] - d[:, :3], axis=1); T = np.concatenate([np.stack([a, b, c], 1)[s1], np.stack([a, c, d], 1)[s1], np.stack([a, b, d], 1)[~s1], np.stack([b, c, d], 1)[~s1]]); out.append(Soup(T, np.full(len(T), RIM + add)))
            for i0, (o, m) in cuts.items() if sg > 0 else ():               # flat ends of the tubes
                j0 = (i0 + 1) % n; e = sh.P[j0] - sh.P[i0]; e = e / np.hypot(*e); nn = np.array([e[1], -e[0], 0]); prof = np.concatenate([R[:, i0, :3], V[o:o + m, :3], R[::-1, j0, :3]]); v = lambda p, s_: np.r_[p[0], p[1], p[2] * s_, nn, p[0], p[1]]; T = [q for p, r in zip(prof[:-1], prof[1:]) for q in ((v(p, 1), v(p, -1), v(r, 1)), (v(r, 1), v(p, -1), v(r, -1)))]; out.append(Soup(np.array(T), np.full(len(T), CUT)))
    s = Soup.join(out); X = s.X; ar = np.linalg.norm(np.cross(X[:, 1, :3] - X[:, 0, :3], X[:, 2, :3] - X[:, 0, :3]), axis=1) > 2e-10; s = s.pick(ar); X = s.X; fn = np.cross(X[:, 1, :3] - X[:, 0, :3], X[:, 2, :3] - X[:, 0, :3]); f = np.einsum('ij,ij->i', fn, X[..., 3:6].sum(1)) < 0; X[f] = X[f][:, ::-1]; return s


def slice_soup(s, f, lev=0.0):
    """Cuts every triangle along f = lev; f: function of the corners, column 8 keeps its value. The crossing is looked for on the edge itself, so that also a triangle much larger than the bends of the line is cut in the right place, and neighbours meet in the same points."""
    d = f(s.X) - lev
    d = np.where(np.abs(d) < 2e-5, 0, d); m = (d.min(1) < 0) & (d.max(1) > 0)
    if not m.any(): return s
    X, D, T = s.X[m], d[m], s.tag[m]; out, tag = [s.X[~m]], [s.tag[~m]]; sg = np.sign(D); roll = lambda k: (np.take_along_axis(X, ((k[:, None] + np.arange(3)) % 3)[..., None], 1), np.take_along_axis(D, (k[:, None] + np.arange(3)) % 3, 1))
    def mix(P_, Q_):
        w = P_[:, :3] - Q_[:, :3]; w = np.where(np.abs(w[:, 0]) > 1e-9, w[:, 0], np.where(np.abs(w[:, 1]) > 1e-9, w[:, 1], w[:, 2])) > 0; lo, hi = np.where(w[:, None], Q_, P_), np.where(w[:, None], P_, Q_); s0 = f(lo) > lev; t0, t1 = np.zeros(len(lo)), np.ones(len(lo))
        for _ in range(26): t = (t0 + t1) / 2; m_ = (f(lo + (hi - lo) * t[:, None]) > lev) == s0; t0, t1 = np.where(m_, t, t0), np.where(m_, t1, t)
        r = lo + (hi - lo) * ((t0 + t1) / 2)[:, None]; r[:, 8] = lev; return r
    z = (sg == 0).any(1); k = np.where(z, np.argmax(sg == 0, 1), np.argmax(sg * -np.sign(sg.sum(1, keepdims=True)), 1)); Y, E = roll(k); a = z
    if a.any(): p = mix(Y[a, 1], Y[a, 2]); out += [np.stack([Y[a, 0], Y[a, 1], p], 1), np.stack([Y[a, 0], p, Y[a, 2]], 1)]; tag += [T[a], T[a]]
    a = ~z
    if a.any(): p, q = mix(Y[a, 0], Y[a, 1]), mix(Y[a, 0], Y[a, 2]); out += [np.stack([Y[a, 0], p, q], 1), np.stack([p, Y[a, 1], Y[a, 2]], 1), np.stack([p, Y[a, 2], q], 1)]; tag += [T[a]] * 3
    X = np.concatenate(out); X[..., 3:6] /= np.linalg.norm(X[..., 3:6], axis=-1, keepdims=True); return Soup(X, np.concatenate(tag))


# ======================================================================================================================
# Front triangle
# ======================================================================================================================
CL = cm(-12.4, 48.6)                                 # saddle clamp
MD = V2(-math.cos(rad(55)), math.sin(rad(55)))       # seat post, up
MT = CL - MD * .0925                                 # top of the seat tube
MN = V2(MD[1], -MD[0])                               # across it, forwards
R_MT = .0172
SHD = (K - M) / np.linalg.norm(K - M); SHR = V2(-SHD[1], SHD[0]); SHL = float(np.linalg.norm(K - M))      # shock: from the frame down to the rocker, across it forwards, length


def ahead(p, q, r): return tangent(p, 0, q, r)       # line from a point to a circle that lies on its left (r < 0: on its right)
def off(q, r, p): return tangent(q, r, p, 0)         # and from the circle on to a point


def front_shapes():
    """Outer outline and opening. The opening begins 13 cm behind the head tube, whose ends stand out of the smooth plate by a few millimetres."""
    ring = lambda t, x: Q(t, x)[:2]; c = cm; up = np.asarray(SU)[:2]; low = c(7.4, 1.6); foot = c(-4.95, 8.2); st = thru(MT + MN * R_MT, c(.7, 36.3)); r0, r1 = ring(B.T_HT0, -.0250), ring(B.T_HT1, -.0240); end = r1 - up * .0050; tt = thru(c(28.0, 49.8), c(10.0, 36.95))
    a = [(meet(ahead(foot, (0, 0), .0360), off((0, 0), .0360, low)), .0360), (low, .040), (c(12.55, 3.5), .032), (c(20.6, 15.4), .30), (c(45.1, 48.13), .055), (r0 + up * .0068, .0045), (r0, 0), (ring(B.T_HT0, .0250), 0), (ring(B.T_HT1, .0236), 0), (r1, 0), (end, .0040), (c(28.0, 49.8), 3.0), (meet(tt, st), .074), (MT + MN * R_MT, 0), (MT - MN * R_MT, 0), (c(-.95, 28.8), .075), (foot, .20)]
    f = thru(c(1.3, 17.2), c(2.55, 28.5)); u = thru(c(10.0, 33.5), c(36.0, 49.1)); d = thru(c(27.7, 34.5), c(36.7, 46.3))
    b = [(meet(u, f), .052), (meet(u, d), .0105), (c(27.3, 34.0), .08), (c(22.3, 28.6), .05), (c(14.75, 16.1), .04), (c(14.6, 14.0), .030), (c(14.95, 11.5), .0095), (c(12.9, 9.2), .030), (c(9.2, 8.75), .040), (c(-.3, 5.6), .013), (c(1.3, 17.2), .20)]
    return Shape(a, cut=(6, 8, 13)), Shape(b)


FRONT_T = [(cm(0, 0), 34.5), (cm(1.2, -1.4), 34), (cm(-2.4, 8.1), 21.5), (cm(-1.6, 12), 20.5), (cm(-.4, 18), 20.5), (cm(.6, 25), 21), (cm(1.0, 31.5), 21.5), (cm(-3.0, 36.2), 19.5), (MT - MD * .012, 17.0), (cm(9.5, 34.9), 20.5), (cm(20, 41.2), 21), (cm(30, 47.2), 22.5), (cm(37, 51.5), 24),
    (cm(46.6, 57.0), 25.5), (cm(49.0, 56.1), 25.5), (cm(44.5, 51.5), 26), (cm(40, 45.6), 27), (cm(33, 37.3), 28.5), (cm(24.6, 27), 28.5), (cm(18.9, 18.2), 26.8), (cm(17.5, 14.6), 25), (cm(16.3, 10.6), 24.5), (cm(12.6, 6.4), 27), (cm(6.5, 4.4), 30.5)]       # half thickness, mm
AXES = lambda: [thru(cm(12.0, 5.0), cm(44.0, 48.5)), thru(cm(5.0, 32.5), cm(44.0, 57.5)), thru(cm(-2.6, 8.0), cm(1.0, 30.0)), Ln(MT, MD), thru(cm(0, 1.0), cm(12.0, 6.5))]                                                        # of the tubes, for the uvs


def eps_front(q): x, y = q[:, 0], q[:, 1]; d = (q - S0[:2]) @ np.asarray(SF)[:2]; t = np.clip((d + .055) / .055, 0, 1) * (y > .45); t = t * t * (3 - 2 * t); return .0175 + (.0270 - .0175) * t


def fold(q):
    """The top tube lies a little over the down tube: a soft fold from the corner of the window towards the head tube."""
    s, d = Ln(cm(37.9, 49.5), V2(math.cos(rad(22)), math.sin(rad(22)))).of(q); up = lambda a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((s - a) / (b - a), 0, 1)); return 1 - .062 * up(-.030, .004) * (1 - up(.045, .115)) * np.exp(-np.where(d > 0, d / .0115, d / .026) ** 2)


@once
def FRONT(): p = Pillow(front_shapes(), [(q, t / 1000) for q, t in FRONT_T], eps_front); p.H = p.H * fold(p.P); return p


def on_skin(x, y, s=1):
    """Point and normal of the front triangle at (x, y) on side s."""
    z, n = FRONT().surf(np.array([[x, y]])); return np.array([x, y, s * z[0]]), n[0] * [1, 1, s]


def rolled(pil, q, top=71):
    """Where points of the side view lie on the surface rolled out from its flat part (the last two columns of a Soup)."""
    from scipy.spatial import cKDTree
    q = np.asarray(q, float).reshape(-1, 2); X = np.concatenate([np.concatenate([l[:-1] + (l[1:] - l[:-1]) * t for t in np.arange(0, 1, .1)]) for l in ([np.r_[l, l[:1]] for l in pil.loops])]); d, i = cKDTree(X).query(q); out = q.copy()
    for k in range(len(q)):
        n = (X[i[k]] - q[k]) / max(d[k], 1e-9); t = np.linspace(0, .05, 251); p = X[i[k]] - n * t[:, None]; z, m = pil.surf(p); a = np.degrees(np.arcsin(np.clip(m[:, 2], 0, 1))); D = t[np.argmax(a >= top)] if (a >= top).any() else .05
        if d[k] < D: j = t <= D; g = np.r_[0, np.cumsum(np.hypot(np.diff(t[j]), np.diff(np.r_[0, z[j][1:]])))]; out[k] = X[i[k]] - n * D + n * (g[-1] - np.interp(d[k], t[j], g))
    return out


# ======================================================================================================================
# Rear end: chain stays (node Link), seat stays with the dropouts (node Swingarm), rocker. Flat pillows, bent sideways by zm(x)
# ======================================================================================================================
ZS = smooth_line([(.06, .0332), (-.008, .0332), (-.350, .0846), (-.50, .0846)], .030)          # middle of the seat stays
ZC = smooth_line([(.03, .0288), (-.024, .0288), (-.092, .0430), (-.352, .0725), (-.42, .0725)], .034)           # and of the chain stays
R_U2, R_J, GAP = .0205, .0261, .0016                 # half height of the bar at the joint between seat stay and rocker, radius of the joint round its bolt, air in it
FULL_S = smooth_line([(.06, 1.75), (-.02, 1.75), (-.255, 1.60), (-.330, 1.0), (-.50, 1.0)], .03)        # the outer faces are fuller than the inner ones, which have to leave room for tyre and chain
FULL_C = smooth_line([(.03, 1.0), (-.080, 1.0), (-.125, 1.65), (-.300, 1.60), (-.350, 1.15), (-.42, 1.15)], .04)
R_L1, R_L2 = .0175, .0170                            # eyes of the chain stay
E1 = U1.copy()                                        # middle of the front end of the rocker: a round eye about its bolt


def bar_shape():
    """Seat stay and rocker as one long bar: along the bottom to the front of the rocker, back over the top to axle and Horst pivot."""
    c = cm; u, v, rv = U2_, E1, .0200; back = c(-35.9, 6.6); low = c(-39.7, -1.1); ra, rl = .0178, .0192; fr = c(-33.65, .30); lo, hi, st, sb = tangent(u, R_U2, v, rv), tangent(v, rv, u, R_U2), off(u, R_U2, c(-28.0, 9.8)), thru(c(-8.0, 11.5), c(2.25, 12.85)); d = (v - u) / np.hypot(*(v - u)); e = Ln(v + d * rv, V2(-d[1], d[0]))
    return Shape([(meet(ahead(back, A, ra), off(A, ra, low)), ra), (low, .008), (meet(ahead(low, L2, rl), off(L2, rl, fr)), rl), (fr, .010), (c(-33.4, 2.1), .010), (c(-20.0, 7.95), .60), (c(-8.0, 11.5), .32), (meet(sb, lo), .050), (meet(lo, e), rv * .985), (meet(e, hi), rv * .985), (meet(hi, st), R_U2), (c(-28.0, 9.8), .20), (back, .20)], arc=15, step=.075)


def joint_r(z, keep): return R_J - .24 * (.0416 - z) + (0 if keep > 0 else GAP)          # a cone: whoever looks into the gap from the side sees the end of the stay and not the street behind


def at_joint(X, keep):
    """How far points lie from the round joint, on the side that is kept: 1 = the rocker in front of it, -1 = the seat stay behind it."""
    q = X[..., :2] - U2_; r = np.hypot(q[..., 0], q[..., 1]); front = q @ (E1 - U2_) > 0; return np.where(front, keep, (joint_r(X[..., 2], keep) - r) * keep)


def jointed(s, keep, edge=.0013, drop=.0008):
    """One piece of the bar: cut along the joint, with a soft edge and a wall down to the middle, so that nobody looks into it."""
    f = lambda X: at_joint(X, keep); s = Soup(np.concatenate([s.X, f(s.X)[..., None]], -1), s.tag); s = slice_soup(slice_soup(s, f), f, edge); s = s.pick(f(s.X.mean(1)) > 0); X = s.X; d = np.clip(X[..., 8], 0, edge) / edge; q = np.concatenate([X[..., :2] - U2_, 0 * X[..., :1]], -1); q *= keep / np.linalg.norm(q, axis=-1, keepdims=True); N = X[..., 3:6].copy()
    t = q - N * (q * N).sum(-1, keepdims=True); t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9); a = np.radians(56) * (1 - d); on = np.abs(X[..., 8]) < 3e-5; X[..., :3] -= N * (drop * (1 - d) ** 2)[..., None]; X[..., 3:6] = N * np.cos(a)[..., None] + t * np.sin(a)[..., None]; W, wt = [], []
    for i in range(3):
        j = (i + 1) % 3; m = on[:, i] & on[:, j]
        if not m.any(): continue
        A_, B_ = X[m, i, :8].copy(), X[m, j, :8].copy(); A_[:, 3:6], B_[:, 3:6] = q[m, i], q[m, j]; C_, D_ = B_.copy(), A_.copy()
        for P_ in (C_, D_): h = P_[:, 2] - ZS(P_[:, 0]); P_[:, 2] -= h; P_[:, 6:8] += P_[:, 3:5] * np.abs(h)[:, None]; u = P_[:, :2] - U2_; P_[:, :2] = U2_ + u * (joint_r(P_[:, 2], keep) / np.hypot(*u.T))[:, None]
        W += [np.stack([A_, B_, C_], 1), np.stack([A_, C_, D_], 1)]; wt += [s.tag[m] // 10 * 10 + CUT] * 2
    W = np.concatenate(W); n = np.cross(W[:, 1, :3] - W[:, 0, :3], W[:, 2, :3] - W[:, 0, :3]); k = (n * W[..., 3:6].sum(1)).sum(1) < 0; W[k] = W[k][:, ::-1]; k = np.linalg.norm(n, axis=1) > 2e-10; return Soup(np.concatenate([X[..., :8], W[k]]), np.concatenate([s.tag, np.concatenate(wt)[k]]))


def chainstay_shape():
    """Low and level like the picture; in front of the tyre it turns up to the main pivot beside the foot of the seat tube."""
    c = cm; c1, c2, c3 = c(-6.1, -3.85), c(-9.0, 2.3), c(-32.2, .45); return Shape([(meet(ahead(c3, L2, R_L2), off(L2, R_L2, c(-33.0, -4.45))), R_L2), (c(-33.0, -4.45), .04), (c1, .026), (meet(ahead(c1, L1, R_L1), off(L1, R_L1, c2)), R_L1), (c2, .028), (c3, .030)], arc=15, step=.075)


def capsule(p, rp, q, rq):
    """Outline round two circles: each end is two quarter turns."""
    d = np.subtract(q, p); d = d / np.hypot(*d); lo, hi = tangent(p, rp, q, rq), tangent(q, rq, p, rp); n = V2(-d[1], d[0]); e, w = Ln(np.asarray(q) + d * rq, n), Ln(np.asarray(p) - d * rp, -n); return [(meet(w, lo), rp * .985), (meet(lo, e), rq * .985), (meet(e, hi), rq * .985), (meet(hi, w), rp * .985)]


def lug_shape():
    """The arm under the rocker that carries the shock; its upper edge goes round the tongue of the seat stay."""
    c = cm; r = .0142; q = U2_; g = .0168; p0, p1 = c(6.1, 15.6), c(1.60, 12.70); return Shape([(meet(ahead(p1, K, r), off(K, r, c(6.55, 12.6))), r), (c(6.55, 12.6), .010), (c(9.0, 13.4), .006), (c(9.3, 15.2), .004), (p0, .002), (meet(ahead(p0, q, -g), off(q, -g, p1)), g), (p1, .0025)], arc=26)


FLAT = dict(tilts=(42, 70), tol=(.040, .0004), dtol=(.0005, .05), merge=.0007, back=((60,), (.09, .0008)))


def stay(shape, thick, eps, zm, **k): return skin(Pillow([shape], [(q, t / 1000) for q, t in thick], eps, h=.0016), zm=zm, **{**FLAT, **k})


@once
@kept
def BAR(): return stay(bar_shape(), [(cm(-14, 11.4), 5.6), (cm(-25, 7.4), 6.0), (cm(-36.5, 2.5), 6.0), (A, 5.9), (L2, 5.6), (cm(-3.0, 14.2), 4.9), (U2_, 4.8), (E1, 4.8)], .0236, ZS, full=(FULL_S, 1))


@once
@kept
def SEATSTAY(side): return SEATSTAY(1).mirror() if side < 0 else jointed(BAR(), -1)


@once
@kept
def CHAINSTAY(side): return CHAINSTAY(1).mirror() if side < 0 else stay(chainstay_shape(), [(L1, 4.7), (cm(-7.0, .4), 5.2), (cm(-14, -1.1), 5.8), (cm(-24, -1.7), 5.8), (cm(-32, -2.5), 5.2), (L2, 5.0)], .0220, ZC, full=(FULL_C, 1), feats=(border_feats(cm(*PROT), lambda q: (q[:, 0] > -.334) & (q[:, 0] < -.108)),) * 2)


@once
@kept
def ROCKER(side): return ROCKER(1).mirror() if side < 0 else jointed(BAR(), 1)


@once
@kept
def LUG(side): return LUG(1).mirror() if side < 0 else stay(lug_shape(), [(K, 2.7), (cm(4.6, 12.3), 2.7), (cm(8.0, 14.4), 2.7)], .0050, lambda x: .0253 + 0 * x, tilts=(50,), tol=(.09, .0008), back=((50,), (.12, .0010)))


@once
@kept
def TONGUE(side): return TONGUE(1).mirror() if side < 0 else stay(Shape(capsule(cm(-3.2, 14.05), .0100, U2_, .0150), arc=26, step=.09), [(U2_, 2.6), (cm(-3.2, 14.05), 2.6)], .0050, lambda x: .0254 + 0 * x, tilts=(50,), back=((50,), (.09, .0008)))


@once
@kept
def TAB(side):
    """One cheek of the upper shock mount: it grows out of the shoulder of the down tube."""
    c = cm; r = .0130; top, low = c(25.0, 31.75), c(23.6, 27.6); return TAB(1).mirror() if side < 0 else stay(Shape([(meet(ahead(top, M, r), off(M, r, low)), r), (low, .004), (c(27.0, 29.6), .004), (c(29.4, 33.6), .004), (c(28.3, 35.0), .002), (top, .040)], arc=16), [(M, 3.1), (c(24.5, 30.0), 3.4), (c(27.0, 31.8), 3.4)], .0050, smooth_line([(.19, .0160), (.216, .0160), (.238, .0100), (.31, .0100)], .012), tilts=(50, 72), tol=(.05, .0005), back=((50,), (.12, .0010)))


@once
@kept
def BOOT():
    """Rubber between shock and down tube: keeps the mud off the seals and closes the view under the rocker."""
    c = cm; return stay(Shape([(c(8.3, 8.2), .004), (c(13.0, 8.6), .010), (c(15.6, 11.0), .004), (c(15.4, 13.4), .010), (c(10.9, 13.7), .012), (c(8.1, 9.7), .012)], arc=26, step=.09), [(c(11.2, 11.2), 18.5), (c(14.2, 12.0), 18.5)], .0075, None, tilts=(40, 68), tol=(.09, .0009), back=((40, 68), (.09, .0009)))


def g_yoke():
    """Bridges between the two sides, in front of the tyre: one in the chain stays, one in the seat stays, and the axle of the rocker's rear joint."""
    def bar(p, r, z, flare): t = np.array([-1, -.72, -.30, .30, .72, 1]); return lathe([(r * (1 + flare * abs(u) ** 3), u * z) for u in t], 10, (*p, 0), angle=70)
    return bar(YOKE[0], .0085, ZC(YOKE[0][0]) - .001, .45), bar(YOKE[1], .0085, ZS(YOKE[1][0]) - .001, .45), bar(U2_, .0070, .0240, 0)


YOKE = cm(-6.35, 1.35), cm(-6.6, 12.9)               # chain stays, seat stays


# ======================================================================================================================
# Shock: black body on the rocker, golden tube, head with a small reservoir on the frame. Local frame: X forwards, Y across, Z from the frame down to the rocker
# ======================================================================================================================
def shk(g): return g.xf(np.array([[SHR[0], 0, SHD[0]], [SHR[1], 0, SHD[1]], [0, 1, 0.0]]), (*M, 0))


CAN_Z, RES_X = SHL - .1390, -.0480                   # upper rim of the body, axis of the reservoir
GOLD = '#c98f3c'


def g_shock_head():
    """Eye, head and reservoir."""
    eye = lathe([(0, -.0124), (.0112, -.0124), (.0120, -.0116), (.0120, .0116), (.0112, .0124), (0, .0124)], 14, (0, 0, 0), (0, 1, 0), angle=30); head = lathe([(0, .0036), (.0112, .0036), (.0116, .0128), (.0170, .0146), (.0186, .0170), (.0186, .0300), (.0172, .0330), (.0130, .0335)], 18, angle=32)
    res = lathe([(0, -.0116), (.0078, -.0110), (.0126, -.0084), (.0148, -.0040), (.0150, .0110), (.0140, .0140), (.0124, .0152), (.0124, .0176), (.0142, .0190), (.0147, .0204), (.0147, .0672), (.0138, .0680), (.0138, .0698), (.0147, .0706), (.0147, .0770), (.0132, .0796), (0, .0800)], 14, (RES_X, 0, 0), angle=40); arm = sweep([(0, 0, .0150), (RES_X * .5, 0, .0085), (RES_X, 0, .0040)], np.array([(.0122, .0118), (.0112, .0112), (.0120, .0118)]), 12, caps=False, angle=60, up=(0, 1, 0))
    return cat([fin(cat([head, res, arm]), 'Satin', '#141517'), fin(eye, 'Ano', '#2a2c30'), fin(lathe([(.0058, .0796), (.0058, .0818), (.0050, .0828), (0, .0828)], 10, (RES_X, 0, 0), angle=30), 'Ano', '#8f9298')])


def g_shock_tube(): return fin(lathe([(.0130, .0300), (.0130, CAN_Z + .0600)], 18), 'Polish', GOLD)


def g_shock_body():
    """Air can with its seal head and the lower eye."""
    z0, z1 = CAN_Z, SHL; body = lathe([(.0131, z0 + .0008), (.0146, z0), (.0208, z0), (.0220, z0 + .0010), (.0220, z0 + .0112), (.0212, z0 + .0120), (.0212, z0 + .0134), (.0250, z0 + .0160), (.0258, z0 + .0185), (.0258, z1 - .0740), (.0248, z1 - .0700), (.0216, z1 - .0650), (.0212, z1 - .0350), (.0160, z1 - .0265), (.0118, z1 - .0240), (.0118, z1 - .0040)], 20, angle=32)
    eye = lathe([(0, -.0142), (.0124, -.0142), (.0132, -.0134), (.0132, .0134), (.0124, .0142), (0, .0142)], 16, (0, 0, z1), (0, 1, 0), angle=30); knob = lathe([(.0030, -.0010), (.0030, .0052), (.0022, .0060), (0, .0060)], 8, (-.0215, 0, z0 + .0058), (-1, 0, 0), angle=30); return cat([fin(body, 'Satin', '#141517'), fin(eye, 'Ano', '#2a2c30'), fin(knob, 'Ano', '#8f9298')])


# ======================================================================================================================
# Frame hardware
# ======================================================================================================================
def ring_on(p, z0, z1, r, segs=18, col='#17181a', f='Ano', hole=.62): return fin(lathe([(r, z0), (r, z1 - .0008), (r - .0008, z1), (r * hole, z1)], segs, (*p, 0), angle=30), f, col)


def cap_on(p, z, r, tint='#26282c', hexa='#8f9298'):
    """Flush pivot: dark collar, dished cap with its hexagon."""
    return cat([ring_on(p, z - .0030, z + .0012, r), fin(bolt((*p, z + .0004), (0, 0, 1), r * .64, .0011, segs=12, tint=tint), 'Ano')])


def g_frame_metal():
    """Spacers under main pivot and rocker, the bolt of the shock mount."""
    z1, z2 = on_skin(*L1)[0][2], on_skin(*U1)[0][2]; return pair(cat([ring_on(L1, z1 - .004, .0246, .0150), ring_on(U1, z2 - .004, .0288, .0104, 16, hole=0), cap_on(M, .0190, .0086)]))


def high(s, p):
    """Outermost height of a Soup over the point p of the side view (right side), or over a ring round it."""
    if len(p) == 3: return max(high(s, V2(p[0] + p[2] * math.cos(a), p[1] + p[2] * math.sin(a))) for a in np.arange(0, 6.28, .4))
    a, b, c = (s.X[:, k] for k in range(3)); v0, v1, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], np.asarray(p)[:2] - a[:, :2]; d = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]; d = np.where(np.abs(d) < 1e-14, 1e-14, d); u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / d; w = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / d; k = (u > -1e-6) & (w > -1e-6) & (u + w < 1 + 1e-6); return float((a[k, 2] + (b[k, 2] - a[k, 2]) * u[k] + (c[k, 2] - a[k, 2]) * w[k]).max())


def lug_front():
    """In the colour of the frame: the seat of the rocker on the down tube, a cone that ends just below the eye."""
    z = on_skin(*U1)[0][2]; return pair(lathe([(.0216, z - .0070), (.0186, max(z + .0008, .0236)), (.0170, .0268), (.0160, .0275), (.0104, .0276)], 26, (*U1, 0), angle=40))


def g_eye_caps():
    """The front eye of the rocker from outside: race of the bearing, its cap, and the head of the bolt."""
    h = high(ROCKER(1), (*U1, .0128)); return pair(cat([ring_on(U1, h - .0030, h + .0020, .0152, 24, col='#8f9298', hole=.74), fin(lathe([(.0118, h - .0010), (.0118, h + .0026), (.0106, h + .0038), (.0070, h + .0038), (.0066, h + .0026)], 20, (*U1, 0), angle=30), 'Ano', '#1c1d20'), fin(bolt((*U1, h + .0024), (0, 0, 1), .0064, .0026, segs=12, tint='#c9ccd1'), 'Metal')]))


def g_link_metal(): return pair(cap_on(L1, high(CHAINSTAY(1), (*L1, .0112)), .0118))
def g_arm_metal(): return pair(cat([cap_on(L2, high(SEATSTAY(1), (*L2, .0095)), .0100), fin(lathe([(.0166, .0880), (.0166, .0904), (.0158, .0912), (.0120, .0912)], 20, (*A, 0), angle=30), 'Ano', '#26282c')]))


def g_frame_accent():
    """Seat clamp with its bolt behind, headset rings."""
    ax = np.array([*MD, 0]); n = np.array([*-MN, 0]); top = np.array([*MT, 0]); r = R_MT + .0016; top = top + ax * .0085; col = lathe([(r - .0045, -.0125), (r, -.0125), (r + .0006, -.0112), (r + .0006, .0004), (r - .0004, .0016), (.0142, .0016)], 24, top, ax, angle=30); R3 = np.stack([n, ax, [0, 0, 1]], 1); ears = [boxg((.0104, .0104, .0054), top - ax * .0045 + n * (r + .0026) + [0, 0, s * .0038], R3, .0010) for s in (1, -1)]
    hs = [lathe([(.0200, B.T_HT0 + .0012), (.0283, B.T_HT0 + .0012), (.0292, B.T_HT0), (.0292, B.T_HT0 - .0006), (.0282, B.T_HT0 - .0014), (.0170, B.T_HT0 - .0014)], 24, (*S0, 0), (*SU, 0)), lathe([(.0200, B.T_HT1 - .0012), (.0265, B.T_HT1 - .0012), (.0276, B.T_HT1), (.0276, B.T_HT1 + .0025), (.0254, B.T_HT1 + .0040), (.0170, B.T_HT1 + .0040)], 24, (*S0, 0), (*SU, 0))]
    return cat([col, *ears, *hs])


def g_collar_bolt(): p = MT + MD * .0040 - MN * (R_MT + .0046); return bolt((*p, .0065), (0, 0, 1), .0034, .0024, segs=9)


def g_frame_black():
    """Shell and cups of the bottom bracket, seat post."""
    cups = pair(lathe([(.0278, .030), (.0278, .0404), (.0270, .0412), (.0238, .0414), (.0238, .0440), (.0218, .0456), (.0212, .0480)], 19, angle=30)); L_ = float(np.linalg.norm(CL - MT)); return cat([cups, lathe([(.0139, -.004), (.0139, L_ - .017), (.0134, L_ - .013), (0, L_ - .012)], 22, (*MT, 0), (*MD, 0))])


SAD = np.array([.0120, .0080, 0])                    # the saddle sits this much further forward and up than in bike.py


def g_saddle_clamp():
    """Two-bolt head: cradle on the post, a yoke over either rail."""
    c = CL; y0 = .4875 + SAD[1]; f = union(boxf((c[0], y0 - .0080, 0), (.0170, .0045, .0250), .0020), (cyl((*(c - MD * .0150), 0), (*(c - MD * .0010), 0), .0142, .0158, .002), .006)); a = '#26282c'
    top = [fin(boxg((.0270, .0052, .0105), (c[0], y0 + .0040, s * .0222), None, .0016), 'Ano', a) for s in (1, -1)] + [fin(boxg((.0110, .0046, .0380), (c[0] + d, y0 + .0050, 0), None, .0014), 'Ano', a) for d in (-.0105, .0105)]
    return cat([fin(sculpt(f, (c[0] - .026, y0 - .032, -.030), (c[0] + .026, y0 + .001, .030), .0011, 280, crease=26), 'Ano', B.ANO), *top, *[fin(bolt((c[0] + d, y0 + .0071, 0), (0, 1, 0), .0036, .0030, segs=9, tint='#b9bcc0'), 'Metal') for d in (-.0105, .0105)]])


PORTS = {'hose0': (.4330, .5120), 'hose1': (.4205, .4985)}      # x, y of the cable ports


def g_ports():
    """Rubber grommets of the inner cables."""
    out = []
    for h, (x, y) in PORTS.items(): p, n = on_skin(x, y); d = B.hose_bend(h, p) - p; d -= n * (d @ n); k = n + d / np.linalg.norm(d) * .75; out.append(lathe([(.0070, -.0030), (.0070, .0005), (.0060, .0019), (.0042, .0023), (.0034, .0010)], 12, p, k / np.linalg.norm(k), angle=40))
    return cat(out)


def top_of(shape, x):
    """Height of the upper edge of an outline at x."""
    P_ = shape.fine(.002)[0]; Q_ = np.r_[P_[1:], P_[:1]]; m = (P_[:, 0] - x) * (Q_[:, 0] - x) <= 0; a, b = P_[m], Q_[m]; t = (x - a[:, 0]) / np.where(np.abs(b[:, 0] - a[:, 0]) < 1e-9, 1, b[:, 0] - a[:, 0]); return float((a[:, 1] + (b[:, 1] - a[:, 1]) * t).max())


def g_swing_lines():
    """Rear brake hose from the caliper along the seat stay into it; shift cable from the dropout to the derailleur."""
    sh_ = bar_shape(); top = lambda x: np.array([x, top_of(sh_, x), -float(ZS(x))])
    def crown(x): a, b = top(x - .006), top(x + .006); d = b - a; n = np.array([-d[1], d[0], 0]); return top(x), n / np.linalg.norm(n)
    sh = catm([(-.3985, -.0060, .0846), (-.4035, -.0095, .0872), (-.4130, -.0118, .0925), (-.4270, -.0095, .0968), (-.4470, -.0055, .0988), *B.shift_loop()], 3); g1 = lathe([(0, -.0040), (.0050, -.0040), (.0056, .0014), (.0046, .0028), (.0026, .0034)], 10, sh[1], sh[2] - sh[0], angle=40)
    return cat([sweep(sh, .0024, 6, angle=100).tint('#18191b'), g1.tint('#1f2022'), B.rear_line(-14, crown, -.2640, -.2460, -.2200)])


# ---- chain guide: one arm up to a small slider, a skid plate below the ring
def _q(r, d): return r * math.cos(rad(d)), r * math.sin(rad(d))


UP = 86                                              # angle of the upper arm


def g_guide():
    back = U2(circ2((0, 0), .0320), (cap2((0, 0), _q(.0790, -38), .0165, .0098), .014), (cap2((0, 0), _q(.0790, -86), .0165, .0098), .014), (cap2((0, 0), _q(.0770, UP), .0120, .0080), .012)); pl = plate(outline(back, (-.1, -.1), (.1, .1), tol=.0006), [circle(.0245, 18)], .0489, .0506, 0)
    a = [_q(.0766, d) for d in range(-98, -15, 8)] + [_q(.0800, -14), _q(.0850, -16)] + [_q(.0868, d) for d in range(-21, -99, -8)] + [_q(.0850, -101)]; return cat([pl, plate(np.array(a), [], .0475, .0662, .0014, angle=30)])


def g_chain_guides():
    """The upper slider: a slotted cover with a rail above the chain; the ring turns below it."""
    e = rad(UP); d = V2(-math.sin(e), math.cos(e)); n = V2(math.cos(e), math.sin(e)); c = n * (B.rad(B.N_RING) + .0010); o = lambda x, y: c + d * x + n * y; L_ = .0125; out = []
    face = [o(*q) for q in round_poly([(-L_, -.0088), (L_, -.0088), (L_ + .003, 0), (L_, .0088), (-L_, .0088), (-L_ - .003, 0)], .0040, 2)]; win = [o(*q) for q in round_poly([(-L_ * .55, -.0030), (L_ * .55, -.0030), (L_ * .55, .0030), (-L_ * .55, .0030)], .0028, 2)]
    out.append(plate(np.array(face), [np.array(win)], B.ZC + .0052, B.ZC + .0076, .0006)); out.append(plate(np.array([o(*q) for q in ((-L_, .0088), (L_, .0088), (L_ * .82, .0060), (-L_ * .82, .0060))]), [], B.ZC - .0080, B.ZC + .0058, 0)); return cat(out)


def g_guide_bolts(): return cat([FK.spacers((0, 120, 240))] + [bolt((*_q(.0818, d), .0660), (0, 0, 1), .0036, .0018, segs=6) for d in (-30, -57, -84)])


# ---- rubber: the skin of the part itself, lifted by the thickness of the guard
def line_left(pts):
    """Distance to the left of an open line of points, for the rolled-out places of a Soup."""
    p = np.asarray(pts, float); a, d = p[:-1], np.diff(p, axis=0); l = np.linalg.norm(d, axis=1); d = d / l[:, None]; n = np.stack([-d[:, 1], d[:, 0]], 1); before, after = np.r_[n[:1], n[:-1]] + n, np.r_[n[1:], n[-1:]] + n                      # at a corner the side is told by the middle of both directions
    def f(X):
        q = X[..., 6:8]; v = q[..., None, :] - a; t = (v * d).sum(-1); lo = np.where(np.arange(len(a)) == 0, -9, 0); hi = np.where(np.arange(len(a)) == len(a) - 1, 9, l); t = np.clip(t, lo, hi); w = v - d * t[..., None]; e = np.linalg.norm(w, axis=-1); i = np.argmin(e, -1)[..., None]; m = np.where((t <= 0)[..., None], before, np.where((t >= l)[..., None], after, n)); s_ = np.take_along_axis((w * m).sum(-1), i, -1)[..., 0]; return np.take_along_axis(e, i, -1)[..., 0] * np.sign(s_)
    return f


LIP = .0022                                          # width of the rounded rim of a guard


def cut_off(s, f):
    """Cut along the line f = 0 and once more where the rim of the guard ends. Column 8 of the Soup keeps f."""
    s = Soup(np.concatenate([s.X, f(s.X)[..., None]], -1), s.tag); s = slice_soup(slice_soup(s, f), f, LIP); k = np.flatnonzero(np.abs(s.X[..., 8]).max(1) < 4e-5); c = s.X[k].mean(1); s.X[k, :, 8] = np.where(f(c) > 0, 1e-6, -1e-6)[:, None]; return s            # a triangle between three points of the line lies on the side where its middle is


def under(s): return s.X[..., 8].mean(1) > 0         # what the guard covers


def lift(s, th):
    """The covered part as a shell of its own: th above the skin, with a rounded rim along the line."""
    X = s.X[under(s)].copy(); d = X[..., 8]; P_, N = X[..., :3], X[..., 3:6]; e1, e2 = P_[:, 1] - P_[:, 0], P_[:, 2] - P_[:, 0]; n = np.cross(e1, e2); a = (n * n).sum(1); g = (np.cross(n, e2) * -(d[:, 1] - d[:, 0])[:, None] + np.cross(n, e1) * (d[:, 2] - d[:, 0])[:, None]) / np.maximum(a, 1e-24)[:, None]        # slope of the line's distance on every triangle
    k = np.round(P_ / 2e-6).astype(np.int64).reshape(-1, 3); _, inv = np.unique(k, axis=0, return_inverse=True); inv = inv.ravel(); G = np.zeros((inv.max() + 1, 3)); np.add.at(G, inv, np.repeat(g * np.sqrt(a)[:, None], 3, 0)); G = G[inv].reshape(P_.shape); G -= N * (G * N).sum(-1, keepdims=True); G /= np.maximum(np.linalg.norm(G, axis=-1, keepdims=True), 1e-12)
    rim = d < LIP * .5; X[..., :3] = P_ + N * np.where(rim, 0, th)[..., None]; X[..., 3:6] = np.where(rim[..., None], N * .42 - G * .907, N); return Geo(X[..., :3].reshape(-1, 3), np.arange(len(X) * 3).reshape(-1, 3), X[..., 3:6].copy())


GUARD = [(20.5, 15.4), (19.4, 14.0), (17.7, 11.9), (16.0, 9.9), (14.2, 8.0), (12.4, 6.75), (10.4, 5.85), (8.0, 5.0), (6.2, 4.0), (5.0, 2.6), (4.2, .8), (3.6, -1.4)]       # border of the guard under the down tube, side view, cm
PROT = [(-37.0, -.45), (-32.4, -.25), (-30.4, -.35), (-22.0, .02), (-16.0, .35), (-13.0, .75), (-11.3, 1.35), (-10.1, 2.25), (-9.5, 3.9)]                      # and of the protector on the chain stay


@once
def BORDER_PTS():
    """The border rolled out; it starts and ends on the outline, running out of it at a right angle."""
    q = rolled(FRONT(), cm(*GUARD)); return np.array([q[0] + V2(.828, -.561) * .05, *q, q[-1] + V2(.70, -.71) * .05])


def BORDER(): return line_left(BORDER_PTS())


def border_feats(pts, flat):
    """Those pieces of a border and of the end of its rim that lie on the flat part: edges for the mesh, so that they stay clean there."""
    p = np.asarray(pts); d = np.diff(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); n = np.stack([-d[:, 1], d[:, 0]], 1); m = n[:-1] + n[1:]; m = m / (1 + (n[:-1] * n[1:]).sum(1))[:, None]; q = np.concatenate([p[:1] + n[:1] * LIP, p[1:-1] + m * LIP, p[-1:] + n[-1:] * LIP]); out = []
    for l in (p, q):
        ok = np.flatnonzero(flat(l)); ok = ok[np.r_[True, np.diff(ok) == 1].cumprod().astype(bool)]
        if len(ok) > 1: out.append((l[ok], False))
    return tuple(out)


@once
def CHAIN_SKIN(side): return cut_off(CHAINSTAY(side), line_left(cm(*PROT)))


def g_dt_guard(): return lift(FRONT_SKIN(), .0024).tint('#17181a')
def g_boot(): return BOOT().geo().tint('#141517')
def g_stay_guard(): return cat([lift(CHAIN_SKIN(s), .0022) for s in (1, -1)]).tint('#1a1b1d')


# ======================================================================================================================
# What bike.py has to know
# ======================================================================================================================
def chain_circles(da=0.0): return [(np.zeros(2), B.rad(B.N_RING), 1), (B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + da), math.sin(B.CAGE_A + da)]), B.rad(B.N_JOCKEY), 1), (B.DG, B.rad(B.N_JOCKEY), -1), (A, B.rad(B.N_COG), 1)]


def adopt(whole=False):
    """Hands the pivots of this frame to bike.py. The shock hangs on the frame with its head, its body stands on the rocker. In the atlas everything that only lives in bike_parts.glb shrinks to a few pixels."""
    B.PATCH['post'], B.ART['post'] = (*POST, 5200), art_post
    if not whole:
        for n in [n for n in B.PATCH if n.startswith(('tyre', 'tread', 'floor', 'hub', 'pedal', 'rotor', 'grip', 'bar', 'crank', 'stem', 'dtg', 'stay', 'can', 'rate'))]: w, h, _ = B.PATCH[n]; B.PATCH[n] = (w, h, 2.4 / min(w, h))
        B.ATLAS_N = 1024
    B.ATLAS_K, B.ATLAS = B.pack_atlas(B.PATCH, B.ATLAS_N); log(f'atlas of {B.ATLAS_N}: {", ".join(B.PATCH)}, scale {B.ATLAS_K:.2f}')
    B.DROP_Z = .0912; B.CAGE_L, B.CAGE_A, B.chain_circles = .0680, math.radians(-97), chain_circles; B.CAGE_DA, B.N_LINKS = B.solve_cage(); B.DT_ = B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + B.CAGE_DA), math.sin(B.CAGE_A + B.CAGE_DA)])
    none = lambda *a, **k: Geo(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3, 3)))
    for n in ('g_idler', 'g_idler_hub', 'g_idler_disc', 'g_idler_guard', 'g_pivot_bolt'): setattr(B, n, none)
    B.g_guide, B.g_guide_bolts, B.g_chain_guides, B.g_collar_bolt, B.g_swing_lines = g_guide, g_guide_bolts, g_chain_guides, g_collar_bolt, g_swing_lines
    N_ = B.NODES; N_.pop('Idler', None); o = {'Swingarm': (*L2, 0), 'Rocker': (*U1, 0), 'Link': (*L1, 0), 'ShockBody': (*M, 0), 'ShockShaft': (*K, 0), 'JockeyT': (*B.DT_, 0)}
    for n, p in o.items(): N_[n] = (N_[n][0], p)
    N_['ShockSpring'] = ('ShockBody', (*(M + SHD * .06), 0), math.atan2(SHD[1], SHD[0]) - math.pi / 2)                    # empty: an air shock has no coil
    for h, (x, y) in PORTS.items(): a, b, r, p = B.HOSES[h]; q, n = on_skin(x, y); e = q + n * .0010; B.HOSES[h] = (a, b, r, [p[0], p[1], B.hose_bend(h, e), e])
    c = B.RIG['chain']; c.pop('idler', None); f5 = lambda v: [round(float(q), 6) for q in v]
    for k in 'PTSRU': B.RIG.pop(k, None)
    B.RIG.update(kind='vpp', eye='upper', M=f5(M), L1=f5(L1), L2=f5(L2), U1=f5(U1), U2=f5(U2_), K=f5(K), spring=[.06, round(SHL - .06, 5)]); c.update(links=B.N_LINKS, cage=[B.CAGE_L, round(B.CAGE_A + B.CAGE_DA, 6)], guide=f5(B.DG))
    B.RIG['hoses'] = [{'a': a, 'b': b, 'r': r, 'p': [[round(float(v), 5) for v in q] for q in p]} for a, b, r, p in B.HOSES.values()]
    B.CLUSTERS[0] = tuple(n for n in B.CLUSTERS[0] if n != 'Idler')


# ======================================================================================================================
# Paint: the mask is four plain bands, a triangle takes its colour from the band its uvs lie in. One uv unit is TILE metres everywhere, a multiple of the twill's
# period, so a jump from band to band does not break the weave
# ======================================================================================================================
WEAVE = .0104; TILE = 72 * WEAVE


LEAN = math.tan(math.radians(5.0))                       # as on the other varnished frames: the shading normals of the sides look down a little, so that they mirror the floor and not the windows of a room, and the colour stays deep


def paint(s, colour=0, axes=()):
    """Soup -> Geo with uvs that run along the nearest of the axes. colour: 0..3 or one number per triangle."""
    X = s.X.copy(); c = np.broadcast_to(np.asarray(colour, int), (len(X),)); q = X[..., 6:8]; axes = axes or [Ln(V2(0, 0), V2(1, 0))]; m = q.mean(1); near = lambda l, s_, t_: np.hypot(t_, s_ - np.clip(s_, 0, l.len)) if hasattr(l, 'len') else np.abs(t_); w = np.argmin([near(l, *l.of(m)) for l in axes], 0)
    uv = np.stack([np.stack(l.of(q.reshape(-1, 2)), 1).reshape(-1, 3, 2) for l in axes])[w, np.arange(len(X))]; u, v = uv[..., 0] / TILE, uv[..., 1] / TILE + (c[:, None] + .5) / 4; q = WEAVE / TILE; e = .006; u -= np.floor(u.min(1))[:, None]; u -= (np.ceil(np.maximum(u.max(1) - 1, 0) / q - 1e-6) * q)[:, None]                      # neighbours keep the same uvs, so they share their corners
    v += (np.ceil(np.maximum(c / 4 + e - v.min(1), 0) / q) * q)[:, None]; v -= (np.ceil(np.maximum(v.max(1) - (c + 1) / 4 + e, 0) / q) * q)[:, None]
    if (v.min(1) < c / 4).any() or u.min() < -1e-9: raise SystemExit('paint: a triangle is larger than its band')
    u = np.clip(u, 0, 1); N = X[..., 3:6].copy(); N[..., 1] -= LEAN * np.abs(N[..., 2]); N /= np.linalg.norm(N, axis=-1, keepdims=True); return Geo(X[..., :3].reshape(-1, 3).copy(), np.arange(len(X) * 3).reshape(-1, 3), N, np.stack([u, v], -1))


def solid(g, c=0):
    """Turned parts in one colour of the paint: uvs from the side view."""
    X = np.concatenate([g.V[g.F], g.N if g.N.ndim == 3 else g.N[g.F]], -1); return paint(Soup(np.concatenate([X, X[..., :2] - X[..., :2].reshape(-1, 2).mean(0)], -1), np.zeros(len(X), int)), c)


def bands(n=64):
    M_ = np.zeros((n, n, 3), np.float32)
    for k in range(1, 4): M_[k * n // 4:(k + 1) * n // 4, :, k - 1] = 1
    return M_


# ---- letters: long, thin, cut at one slant. Box 0..1 high; a letter is a list of closed outlines, the second one is a hole
GLYPH = {
    'Z': (1.66, [[(.05, 0), (1.44, 0), (1.66, .165), (.50, .165), (1.66, .835), (1.66, 1), (.22, 1), (0, .835), (1.16, .835), (0, .165), (0, .05)]]),
    'I': (.23, [[(0, 0), (.23, 0), (.23, 1), (0, 1)]]),
    'P': (1.42, [[(0, 0), (.23, 0), (.23, .325), (1.24, .325), (1.42, .46), (1.42, .865), (1.24, 1), (0, 1)], [(.23, .485), (.23, .84), (1.19, .84), (1.19, .485)]]),
    'K': (1.46, [[(0, 0), (.23, 0), (.23, .415), (.50, .415), (1.09, 0), (1.46, 0), (.76, .5), (1.46, 1), (1.09, 1), (.50, .585), (.23, .585), (.23, 1), (0, 1)]]),
    'N': (1.52, [[(0, 0), (.23, 0), (.23, .745), (1.15, 0), (1.52, 0), (1.52, 1), (1.29, 1), (1.29, .255), (.37, 1), (0, 1)]]),
}
SLANT = .36


def word(text, gap=.34):
    """-> [(outline, is a hole)], width; box 0..1 high, not yet slanted."""
    out, x = [], 0.0
    for c in text: w, L_ = GLYPH[c]; out += [(np.array(l, float) + [x, 0], i > 0) for i, l in enumerate(L_)]; x += w + gap
    return out, x - gap


MARK = [(.10, 1), (1.62, 1), (.66, .27), (1.24, .27), (1.10, 0), (-.42, 0), (.54, .73), (-.04, .73)]           # a Z with two harpoon points
MARK_AT, MARK_H = (cm(39.4, 53.5), rad(31)), .0190   # middle and direction, height: behind the hoses
NAME_AT, NAME_H = (25.6, 26.4), .0088                # middle of the name on the down tube (cm), height of its letters


@once
def MARKS(side):
    """Drawing on the side faces: [(colour, outlines)]. Both read correctly from either side, so on the left they run backwards."""
    (p, a), k = MARK_AT, MARK_H; e = V2(math.cos(a), math.sin(a)); n = V2(-e[1], e[0]); m = np.array([p + side * e * (x - .60) * k + n * (y - .5) * k for x, y in MARK])
    ax = AXES()[0]; s0, t0 = ax.of(cm(*NAME_AT)); W, w = word('ZIPKIN'); h = NAME_H; L_ = (w + SLANT) * h; f = lambda q: np.array([ax.at(s0 + side * ((x + SLANT * y) * h - L_ / 2), t0 + (y - .5) * h) for x, y in q]); return [(1, [m]), (3, [f(q) for q, _ in W])]


@once
@kept
def FRONT_SKIN():
    """The front triangle with mark and name cut in, sliced along the border of the guard."""
    pil = FRONT(); near = BORDER(); flat = lambda q: (np.abs(pil.surf(q)[1][:, 2]) > .955) & (np.linalg.norm(rolled(pil, q) - q, axis=1) < 1e-6) & (q[:, 1] < .10); more = border_feats(BORDER_PTS(), flat); soft = lambda q: np.where((q[:, 1] < .055) | (near(np.c_[np.zeros((len(q), 6)), q]) > .003), 3.0, np.where((fold(q) < .997) | (np.hypot(*(q - MARK_AT[0]).T) < .030), 2.2, 1.0))
    return cut_off(skin(pil, feats=tuple(tuple((l, True) for _, L_ in MARKS(s) for l in L_) + more for s in (1, -1)), soft=soft), near)


def front_paint():
    s = FRONT_SKIN(); s = s.pick(~under(s)); c = np.zeros(len(s.X), int); P_ = s.X[..., :2].mean(1)
    for sd, add in ((1, 0), (-1, 10)):
        for k, L_ in MARKS(sd): c[(s.tag == SIDE + add) & inside(L_, P_)] = k
    return paint(s, c, AXES())


# ---- small print on the seat post
STROKE = {'B': (4, [[(0, 0), (0, 6), (3.6, 6), (3.6, 3.2), (4, 2.8), (4, 0), (0, 0)], [(0, 3.1), (3.6, 3.1)]]), 'O': (4, [[(1.2, 0), (0, 0), (0, 6), (4, 6), (4, 0), (1.2, 0)]]), 'Y': (4, [[(0, 6), (2, 3), (4, 6)], [(2, 3), (2, 0)]]), 'N': (4, [[(0, 0), (0, 6), (4, 0), (4, 6)]]), 'U': (4, [[(0, 6), (0, 0), (4, 0), (4, 6)]]), 'Z': (4, [[(0, 6), (4, 6), (0, 0), (4, 0)]])}          # pieces of line in a box 4 wide, 6 high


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


POST = (.0560, .0086)                                # length, height


def art_post():
    """Name and scale, printed straight on the black tube."""
    p = B.Art('post', B.BLK, .50); [p.put([q + [.0010, .0022]], '#b9b8b2') for q in small('BOYNUZ', .0042, .19)[0]]
    for i in range(11): x, h = .0330 + i * .0021, .0052 if i % 5 == 0 else .0030; p.put([np.array([(x, .0016), (x + .00034, .0016), (x + .00034, .0016 + h), (x, .0016 + h)])], '#b9b8b2')
    return p


def d_post():
    r = .01406; return cat([B.decal('post', lambda u, v, s=s: (lambda q, a: np.stack([q[..., 0] - MN[0] * s * r * np.sin(a), q[..., 1] - MN[1] * s * r * np.sin(a), s * r * np.cos(a)], -1))(MT + MD * (.0150 + u * POST[0])[..., None], (v - .5) * POST[1] / r), 1, 4, lambda c, s=s: c * 0 + [0, 0, s]) for s in (1, -1)])


# ======================================================================================================================
# Assembly
# ======================================================================================================================
def p_frame():
    yield 'Frame', 'PAINT_Frame', cat([front_paint(), solid(lug_front()), *[paint(TAB(s)) for s in (1, -1)]])
    yield 'Frame', 'Ano', g_frame_metal()
    yield 'Frame', 'PAINT_Accent', g_frame_accent()
    yield 'Frame', 'Black', g_frame_black().tint(B.BLK)


def p_swing():
    yield 'Swingarm', 'PAINT_Frame', cat([*[paint(SEATSTAY(s), 0, [thru(cm(-44, 2.5), cm(2, 14.8))]) for s in (1, -1)], *[paint(TONGUE(s)) for s in (1, -1)], solid(g_yoke()[1])])
    yield 'Swingarm', 'Satin', cat([B.g_brake_bracket()]).tint(B.BLK)
    yield 'Swingarm', 'Metal', B.g_bracket_bolts()
    yield 'Swingarm', 'Ano', cat([g_arm_metal(), g_yoke()[2].tint('#26282c')])


def p_linkage():
    ax = [thru(cm(-34, -2.2), cm(-8, -1.0))]; yield 'Link', 'PAINT_Frame', cat([*[paint(CHAIN_SKIN(s).pick(~under(CHAIN_SKIN(s))), 0, ax) for s in (1, -1)], solid(g_yoke()[0])])
    yield 'Link', 'Ano', g_link_metal()
    yield 'Rocker', 'PAINT_Frame', cat([paint(f(s), 0, [thru(U2_, E1)]) for f in (ROCKER, LUG) for s in (1, -1)])
    yield 'Rocker', 'Ano', cat([pair(ring_on(K, .0138, .0232, .0112)), g_eye_caps()])


def p_shock():
    yield 'ShockBody', 'Satin', shk(cat([g_shock_head(), g_shock_tube()]))
    yield 'ShockShaft', 'Satin', shk(g_shock_body())


def p_drive():
    for n, m, g in B.PARTS['drivetrain']():
        if n != 'Idler' and g.tris: yield n, m, g


def p_saddle():
    yield 'Frame', 'Black', B.g_saddle().move(SAD)
    yield 'Frame', 'Ano', B.g_saddle_rails().tint('#3a3b3f').move(SAD)
    yield 'Frame', 'Black', cat([g_saddle_clamp(), d_post()])
    yield 'Frame', 'Metal', g_collar_bolt()


def p_guards():
    yield 'Frame', 'Satin', g_dt_guard()
    yield 'Frame', 'Rubber', cat([g_ports().tint('#242527'), g_boot()])
    yield 'Link', 'Black', g_stay_guard()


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
    pairs = [('frame', 'arm'), ('frame', 'wheel'), ('frame', 'link'), ('frame', 'rocker'), ('frame', 'shock'), ('frame', 'shaft'), ('arm', 'wheel'), ('arm', 'link'), ('arm', 'rocker'), ('arm', 'shock'), ('arm', 'shaft'), ('link', 'shock'), ('link', 'wheel'), ('link', 'shaft'), ('link', 'rocker'), ('rocker', 'shock'), ('rocker', 'wheel'), ('crank', 'arm'), ('crank', 'link'), ('crank', 'rocker'), ('shock', 'wheel'), ('shaft', 'wheel'), ('rocker', 'shaft')]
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


def fit_shade(g, tree, n=64, far=.10, per=1.6e-5, soft=.020):
    """Open sky over one painted mesh, (m,3) in .27..1. Its triangles are large and long, so rays from the corners alone would paint their pattern on the bike: the corners get the values that come closest to many points in between, with calm slopes over the edges."""
    from mathutils import Vector
    import scipy.sparse as sp; from scipy.sparse.linalg import spsolve
    T, N = g.V[g.F], g.N; key = np.round(np.c_[T.reshape(-1, 3) / 2e-5, N.reshape(-1, 3) * 12]).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); F = inv.reshape(-1, 3); nv = F.max() + 1; cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); ar = np.linalg.norm(cr, axis=1) / 2; fn = cr / np.maximum(ar * 2, 1e-15)[:, None]
    cnt = np.maximum(1, np.ceil(ar / per)).astype(int); t = np.repeat(np.arange(len(T)), cnt); i = np.arange(len(t)) - np.repeat(np.cumsum(cnt) - cnt, cnt); a, b = (.5 + i * .7548776662466927) % 1, (.5 + i * .5698402909980532) % 1; f = a + b > 1; a, b = np.where(f, 1 - a, a), np.where(f, 1 - b, b); a = np.where(cnt[t] == 1, 1 / 3, a); b = np.where(cnt[t] == 1, 1 / 3, b); w = np.stack([1 - a - b, a, b], 1)
    p = (T[t] * w[..., None]).sum(1); nn = (N[t] * w[..., None]).sum(1); nn /= np.linalg.norm(nn, axis=1, keepdims=True); T_, B_ = B.frames(nn); D = B.fib_dirs(n); dirs = D[None, :, :1] * T_[:, None] + D[None, :, 1:2] * B_[:, None] + D[None, :, 2:] * nn[:, None]; free = (dirs * fn[t][:, None]).sum(-1) > .02; o = p + fn[t] * 6e-4; y = np.empty(len(p)); rc = tree.ray_cast
    for j in range(len(p)):
        q = Vector(o[j]); s = 0.0
        for d in dirs[j][free[j]].tolist():
            h = rc(q, d, far)[3]
            if h is not None: s += 1 - h / far
        y[j] = 1 - s / n
    y = .27 + .73 * np.clip(y, 0, 1) ** 1.15; W = np.sqrt(ar[t] / cnt[t]); r = np.arange(len(p)); M1 = sp.csr_matrix(((w * W[:, None]).ravel(), (np.repeat(r, 3), F[t].ravel())), (len(p), nv))
    e = np.concatenate([F[:, [0, 1, 2]], F[:, [1, 2, 0]], F[:, [2, 0, 1]]]); v = np.concatenate([T[:, [0, 1, 2]], T[:, [1, 2, 0]], T[:, [2, 0, 1]]]); A3 = np.tile(ar, 3); k = np.sort(e[:, :2], 1); o_ = np.lexsort((k[:, 1], k[:, 0])); k = k[o_]; s_ = np.flatnonzero((k[1:] == k[:-1]).all(1)); i, j = o_[s_], o_[s_ + 1]          # edges with a triangle on either side
    def side(i, lo): d = v[i, 1] - v[i, 0]; L = np.maximum(np.linalg.norm(d, axis=1), 1e-9); d = d / L[:, None]; q = v[i, 2] - v[i, 0]; s = (q * d).sum(1); h = np.maximum(np.linalg.norm(q - d * s[:, None], axis=1), 3e-4); s = s / L; s = np.where(e[i, 0] == lo, s, 1 - s); return s, h
    lo, hi = np.minimum(e[i, 0], e[i, 1]), np.maximum(e[i, 0], e[i, 1]); s0, h0 = side(i, lo); s1, h1 = side(j, lo); q = soft * np.sqrt(A3[i] + A3[j]); m = np.arange(len(i)); M2 = sp.csr_matrix((np.concatenate([q / h0, q / h1, -q * ((1 - s0) / h0 + (1 - s1) / h1), -q * (s0 / h0 + s1 / h1)]), (np.tile(m, 4), np.concatenate([e[i, 2], e[j, 2], lo, hi]))), (len(i), nv))
    H = M1.T @ M1 + M2.T @ M2 + sp.identity(nv) * 1e-12; x = spsolve(H.tocsc(), M1.T @ (y * W)); return np.clip(x, .27, 1)[F]


def shade(bucket):
    """Shade of the painted parts, kept on disk like every slow step. Letters are darker than any shade: lamps must not mirror in them."""
    ks = [k for k in sorted(bucket) if k[0] in B.CLUSTERS[0] and bucket[k].tris]; pk = [k for k in ks if k[1] == 'PAINT_Frame']; h = hashlib.sha1(inspect.getsource(fit_shade).encode())
    for k in ks: h.update(repr(k).encode()); h.update(np.round(bucket[k].V, 7).tobytes()); h.update(bucket[k].F.tobytes())
    path = os.path.join(B.CACHE, f't_shade_{h.hexdigest()[:16]}.npz')
    if not os.path.exists(path): tree = B.bvh_of([bucket[k] for k in ks]); r = [fit_shade(bucket[k], tree).astype(np.float32) for k in pk]; np.savez(path + '.tmp.npz', *r); os.replace(path + '.tmp.npz', path); log(f'  shade of {len(pk)} painted parts')
    with np.load(path) as z:
        for i, k in enumerate(pk): g = bucket[k]; c = np.floor(g.UV[..., 1].mean(1) * 4).astype(int); g.C = np.repeat((z[f'arr_{i}'].astype(float) * np.where((c == 1) | (c == 3), .62, 1)[:, None])[..., None], 3, -1)
    return bucket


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
        if not a.fast: bucket = shade(B.finish(bucket, 't'))
    except B.OutOfTime as e: log('cache not complete yet, next:', e); return
    if a.warm: log('cache warm'); return
    tmp = os.path.join(B.CACHE, 'tex_t'); os.makedirs(tmp, exist_ok=True); tex = {}; f = lambda n: os.path.join(tmp, n + '.webp'); BC = 'baseColorTexture'; tex['PAINT_Frame'] = {BC: B.save_mask(bands(), f('PAINT_Frame'))}; k = ('ForkLower', 'PAINT_Fork')
    if k in bucket: _, M_ = B.fork_paint([bucket[k]]); tex['PAINT_Fork'] = {BC: B.save_mask(M_, f('PAINT_Fork'))}
    if any(k[1] == 'PAINT_Rim' for k in bucket): tex['PAINT_Rim'] = {BC: B.save_mask(B.rim_mask(), f('PAINT_Rim'))}
    base, orm, nor, alpha = B.parts_images(); tex['Parts'] = tex['Rotor'] = {BC: B.save_color(base, f('Parts'), 92, alpha), 'metallicRoughnessTexture': B.save_steps(orm, f('Parts_orm'), 3), 'normalTexture': B.save_steps(nor, f('Parts_normal'), 4, 128)}
    if any(k[1] == 'Plate' for k in bucket):
        from PIL import Image
        Image.fromarray(np.round(B.plate_image() * 255).astype(np.uint8), 'RGBA').save(f('Plate'), lossless=True, quality=100, method=6, exact=True); tex['Plate'] = {BC: f('Plate')}
    for k in sorted(bucket): print('   ', k, bucket[k].tris)
    B.write_glb(a.out, bucket, tex, B.chain_instances() if 'drivetrain' in a.parts else None, marks=lambda n, m, uv: (m == 'PAINT_Frame') & (uv[:, 1] > .2501)); FK.slim(os.path.join(B.ROOT, a.out)); print('    textures KB:', {os.path.basename(v)[:-5]: os.path.getsize(v) // 1024 for t in tex.values() for v in t.values()})


if __name__ == '__main__': main()
