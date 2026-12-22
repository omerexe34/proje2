"""Building blocks of the headgear kit: rubber beads, vents, plates, pads, bolts, straps, buckles, horns. Millimetres, game axes.

Materials used by the parts:
  PAINT   the item's own paint (mask atlas), uv given by a function of the surface domain
  BLACK   shared trim sheet: plastic, rubber, vent mesh, webbing, metal, foam, padding (see SHEET), u repeats every 100 mm
  PAD     padding fabric with free uv in units of 50 mm; `soft_uv` folds it into the band of the trim sheet at the end
"""
from gear_head_geo import *

# strips of the shared black trim sheet: (top, bottom) in mm, sheet = 100 x 200 mm, u repeats
SHEET = dict(grain=(0, 20), rubber=(20, 30), mesh=(30, 66), web=(66, 86), metal=(86, 94), dark=(94, 100), foam=(100, 125), eps=(125, 137), pad=(138, 198)); SHEET_H = 200.0


def bk(strip, u, v):
    """uv on the trim sheet: u in mm (any), v in mm from the strip's top edge (clamped inside the strip)."""
    a, b = SHEET[strip]; u = np.asarray(u, float); v = np.broadcast_to(np.asarray(v, float), u.shape)
    return np.stack([u / 100, np.clip(a + v, a + 0.35, b - 0.35) / SHEET_H], -1)


def soft_uv(m):
    """Padding faces move to the trim sheet: their free v runs up and down inside the band."""
    k = np.array([x == 'PAD' for x in m.M]); vi = np.unique(m.F[k])
    if not len(vi): return m
    n = len(m.P); m.P, m.N, m.C = (np.vstack([a, a[vi]]) for a in (m.P, m.N, m.C)); a, b = SHEET['pad']; h = b - a - 1; q = m.UV[vi] * 50 + [0, 30]; t = np.abs((q[:, 1] % (2 * h)) - h); m.UV = np.vstack([m.UV, np.stack([q[:, 0] / 100, (a + .5 + t) / SHEET_H], 1)])
    mp = np.arange(n); mp[vi] = n + np.arange(len(vi)); m.F[k] = mp[m.F[k]]; m.M = ['BLACK' if x == 'PAD' else x for x in m.M]; return m.clean()


def loopuv(ol, strip, v):
    """uv along an outline on the trim sheet, stretched slightly so that a closed outline repeats without a visible seam."""
    L = ol.L[-1]; k = max(1, round(L / 100)) * 100 / L if ol.closed else 1.0
    return bk(strip, ol.L[:len(ol)] * k, np.full(len(ol), v)), bk(strip, np.array([L * k]), np.array([v]))[0]


def ring(ol, s, n, ang, uv):
    """One loop of a sweep along an outline: offset s into the material, n along the normal, normal direction angle (see Outline.dir)."""
    P, N = ol.at(s, n), ol.dir(ang)
    if not ol.closed: P[ol.mid, 2] = 0; N[ol.mid, 2] = 0; N = unit(N)
    if isinstance(uv, tuple): return P, N, uv[0], uv[1]
    return P, N, uv, uv[0]


def bead(mesh, ol, prof, mat='BLACK', strip='rubber', v0=1.0, tag=''):
    """Sweeps a profile [(s, n, normal angle)] along an outline (rubber trims, edge bindings, piping)."""
    v, loops = v0, []
    for i, (s, n, a) in enumerate(prof):
        if i: v += math.hypot(s - prof[i - 1][0], n - prof[i - 1][1])
        loops.append(ring(ol, s, n, a, loopuv(ol, strip, v) if mat == 'BLACK' else (ol.uv(v, 1 / 50, 1 / 50))))
    return strips(mesh, loops, mat, ol.closed, tag)


def cap(mesh, P, N, mat, uv, tag=''):
    """Fills a (nearly flat) closed polygon."""
    P = np.asarray(P, float); n = unit(np.asarray(N, float).reshape(-1, 3).mean(0)); a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.8 else np.array([0, 1.0, 0])
    e1 = unit(np.cross(a, n)); e2 = np.cross(n, e1); q = np.stack([P @ e1, P @ e2], 1); k = len(P)
    sc = 1 / np.ptp(q, axis=0).max(); _, _, f, orig, _, _ = delaunay_2d_cdt([Vector(p) for p in (q - q.min(0)) * sc], [(i, (i + 1) % k) for i in range(k)], [], 0, 1e-9, True)
    F = np.array([[orig[i][0] for i in t] for t in f if all(orig[i] for i in t)], int); F = F[inside(q, q[F].mean(1))]
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); bad = fn @ n < 0; F[bad] = F[bad][:, ::-1]
    mesh.add(P, np.broadcast_to(n, P.shape) if np.ndim(N) == 1 else N, F, mat, uv(P, q) if callable(uv) else uv, None, tag)


def vent(mesh, surf, outline, uvp, closed=True, into=None, bevel=1.3, lip=2.6, depth=13.0, draft=2.6, floor='mesh', hmax=9.0, turn=34.0, nmin=8,
         paint='PAINT', size=26.0, wall='grain', ledge=0.7, fine=False, wallpaint=None):
    """A hole in a painted shell: rounded painted lip, black funnel, floor (trim-sheet strip name, or None = open). Returns the outline that
    the shell mesh must be trimmed with and the innermost loop's outline object."""
    ol = Outline(surf, outline, closed, into=into, hmax=hmax, turn=turn, nmin=nmin); q0 = ol.qoff(bevel)
    A = (surf.P(q0), surf.N(q0), uvp(q0), uvp(q0[:1])[0]); q1, q2 = ol.qoff(0), ol.qoff(-(lip - bevel) * 0.9)
    strips(mesh, [A, ring(ol, 0, -bevel, 86, uvp(q1)), ring(ol, 0, -lip, 90, uvp(q2))] if fine else [A, ring(ol, 0, -lip, 90, uvp(q2))], paint, closed)
    if ledge: strips(mesh, [ring(ol, 0.0, -lip, 0, loopuv(ol, wall, 1)), ring(ol, -ledge, -lip, 30, loopuv(ol, wall, 2))], 'BLACK', closed)
    inner = Offset(surf, -depth); qd = ol.qoff(-draft); Pd = inner.P(qd); m = ol.at(-(ledge + draft) / 2, -(lip + depth) / 2)
    wu = (lambda v: loopuv(ol, wall, v)) if wallpaint is None else (lambda v: wallpaint(ol, v))
    wl = [ring(ol, -ledge, -lip, 82, wu(2)), (Pd, ol.dir(82), *wu(2 + depth - lip))]
    if not closed: wl[1][0][ol.mid, 2] = 0
    strips(mesh, wl, 'BLACK' if wallpaint is None else paint, closed)
    if floor and closed and np.ptp(Pd, axis=0).max() < 46:
        cap(mesh, Pd, inner.N(qd), 'BLACK', floor_uv(qd, Pd, inner.N(qd), floor))
    elif floor:
        poly = qd if closed else half_poly(surf, qd, h=size)[0]
        q, X, N, F, _ = tri_mesh(inner, poly, size=size, relax=4, bend=20)
        mesh.add(X, N, F, 'BLACK', floor_uv(q, X, N, floor, not closed), None)
    return q0, ol


def floor_uv(q, X, N, strip, centre_z=False):
    """Lays a trim-sheet strip flat over a vent floor: u horizontal, v along the slope, in mm around the middle."""
    n = unit(np.atleast_2d(N).mean(0)); up = np.array([0, 1.0, 0]) if abs(n[1]) < 0.75 else np.array([1.0, 0, 0]); e1 = unit(np.cross(up, n)); e2 = np.cross(n, e1)
    a, b = X @ e1, X @ e2; a = a - (0 if centre_z else (a.min() + a.max()) / 2); b = b - (b.min() + b.max()) / 2; t, u = SHEET[strip]
    return bk(strip, a + 50, (u - t) / 2 - b)


def plate(mesh, surf, outline, t, top, bottom, closed=True, into=None, bevel=1.0, size=18.0, holes=(), crossing=(), lines=(), hmax=10.0, turn=24.0, bend=None, rim=None, nmin=6,
          round_edge=False, bot_size=None):
    """Sheet part with thickness t below `surf`. top/bottom/rim: (material, uv function of q). holes: outlines cut through (closed ones),
    crossing: open ones that cross the symmetry plane."""
    ol = Outline(surf, outline, closed, hole=False, into=into, hmax=hmax, turn=turn, nmin=nmin); rim = rim or top
    hs = [Outline(surf, h, True, hmax=hmax, turn=turn, nmin=nmin) for h in holes]; cr = [Outline(surf, h, False, into=i, hmax=hmax, turn=turn, nmin=nmin) for h, i in crossing]
    q0 = ol.qoff(bevel); hq = [h.qoff(bevel) for h in hs]; cq = [h.qoff(bevel) for h in cr]
    lines, ts = mid_ends(surf, lines); poly = q0 if closed else half_poly(surf, q0, cq, h=size, extra=ts)[0]
    ln = clip_lines(lines, [(poly, False)] + [(h, True) for h in hq], surf) if lines else []
    q, X, N, F, _ = tri_mesh(surf, poly, hq, ln, size=size, bend=bend)
    mesh.add(X, N, F, top[0], top[1](q), None, 'sh')
    under = Offset(surf, -t)
    if bot_size: q, X, N, F, _ = tri_mesh(surf, poly, hq, ln, size=bot_size, bend=bend)
    Pu = under.P(q); mesh.add(Pu, -N, F[:, ::-1], bottom[0], bottom[1](q))
    for o, qq in [(ol, q0)] + list(zip(hs, hq)) + list(zip(cr, cq)):
        uv = rim[1](qq) if rim[0] != 'BLACK' else None
        g = lambda v: uv if uv is not None else loopuv(o, 'grain', v)
        A = (surf.P(qq), surf.N(qq), *(g(1) if isinstance(g(1), tuple) else (g(1), g(1)[0])))
        B = (under.P(qq), -surf.N(qq), *(g(4) if isinstance(g(4), tuple) else (g(4), g(4)[0])))
        if round_edge: mid = [ring(o, 0, -t / 2, 90, g(2.5))]
        else: mid = [ring(o, 0, -bevel, 88, g(2)), ring(o, 0, -t + bevel, 92, g(3))]
        strips(mesh, [A, *mid, B], rim[0], o.closed)
    return ol


def pad(mesh, surf, outline, h, w=9.0, closed=True, into=None, mat='PAD', scale=1 / 50, hmax=16.0, turn=34.0, size=24.0, steps=(0, 0.22, 0.6, 1.0), sink=1.5):
    """Puffy cushion on the visible side of `surf` (height h, rounded over the width w)."""
    ol = Outline(surf, outline, closed, hole=False, into=into, hmax=hmax, turn=turn); loops = []
    prof = lambda x: math.sqrt(max(0.0, 1 - (1 - x) ** 2)); d0 = 0.0
    for i, x in enumerate(steps):
        q = ol.qoff(x * w); P = Offset(surf, h * prof(x) - (sink if i == 0 else 0)).P(q); a = math.degrees(math.atan2(h * (1 - x), w * max(prof(x), 0.12)))
        N = unit(surf.N(q) * math.cos(a * RAD) - ol.S * math.sin(a * RAD))
        if not closed: P[ol.mid, 2] = 0; N[ol.mid, 2] = 0; N = unit(N)
        loops.append((P, N, q * 2.2 * scale)); last = q
    strips(mesh, [(a, b, c, c[0]) for a, b, c in loops], mat, closed)
    poly = last if closed else half_poly(surf, last, h=size)[0]
    q, X, N, F, _ = tri_mesh(Offset(surf, h), poly, size=size, relax=6, bend=30)
    mesh.add(X, N, F, mat, q * 2.2 * scale)
    return ol


def frame_of(n, up=(0, 1, 0)):
    n = unit(np.asarray(n, float)); u = np.asarray(up, float); e1 = np.cross(u, n)
    if np.linalg.norm(e1) < 1e-3: e1 = np.cross((1.0, 0, 0), n)
    e1 = unit(e1); return e1, np.cross(n, e1), n


def lathe(mesh, p, axis, prof, segs=10, mat='BLACK', uv=None, up=(0, 1, 0), squash=(1, 1), phase=0.0, tag=''):
    """Turned part: prof = [(radius, height, normal angle: 0 = outwards, 90 = along the axis)], repeated points give hard edges.
    None in the profile starts a new smooth group."""
    e1, e2, n = frame_of(axis, up); p = np.asarray(p, float); a = np.linspace(0, 2 * math.pi, segs, endpoint=False) + phase; c, s = np.cos(a), np.sin(a)
    groups, cur = [], []
    for x in prof:
        if x is None: groups.append(cur); cur = []
        else: cur.append(x)
    groups.append(cur); d = 0.0; prev = None
    for g in groups:
        loops = []
        for r, h, ang in g:
            if prev is not None: d += math.hypot(r - prev[0], h - prev[1])
            prev = (r, h); rad = e1[None] * (c * squash[0])[:, None] + e2[None] * (s * squash[1])[:, None]; nr = unit(e1[None] * (c / squash[0])[:, None] + e2[None] * (s / squash[1])[:, None])
            P = p + rad * r + n * h; N = unit(nr * math.cos(ang * RAD) + n * math.sin(ang * RAD))
            if uv: U = uv(P, a, d)
            else: U = bk('metal', a / (2 * math.pi) * 30, np.full(segs, 1 + d))
            loops.append((P, N, U, U[0] + (np.array([0.3, 0]) if not uv else 0)))
        if len(loops) > 1: strips(mesh, loops, mat, True, tag)
        if g and g[-1][0] < 1e-6: pass
    return mesh


def disc(mesh, p, axis, r, h, mat='BLACK', uv=None, segs=10, up=(0, 1, 0), squash=(1, 1), phase=0.0, tag=''):
    e1, e2, n = frame_of(axis, up); a = np.linspace(0, 2 * math.pi, segs, endpoint=False) + phase
    P = np.asarray(p, float) + e1[None] * (np.cos(a) * squash[0] * r)[:, None] + e2[None] * (np.sin(a) * squash[1] * r)[:, None] + n * h
    F = [(0, i, i + 1) for i in range(1, segs - 1)]
    U = uv(P, a, 0) if uv else bk('metal', np.cos(a) * r, 4 + np.sin(a) * r * 0.5)
    mesh.add(P, np.broadcast_to(n, P.shape), F, mat, U, None, tag)


def bolt(mesh, p, n, r=5.5, h=2.4, segs=12, strip='metal', socket=0.5, col=None, up=(0, 1, 0)):
    """Flat round-head bolt with a hex socket."""
    b = min(0.8, h * 0.4); e = 0.0
    uv = lambda P, a, d: bk(strip, a / (2 * math.pi) * 24, np.full(len(a), 1.0 + d * 0.5))
    m = Mesh()
    lathe(m, p, n, [(r, -1.0, 0), (r, h - b, 0), (r - b, h, 90), (r * socket, h, 90)], segs, uv=uv, up=up)
    # hex socket: straight walls and a dark floor
    e1, e2, nn = frame_of(n, up); a6 = np.linspace(0, 2 * math.pi, 6, endpoint=False)
    rim = np.asarray(p, float) + (e1[None] * np.cos(a6)[:, None] + e2[None] * np.sin(a6)[:, None]) * r * socket * 1.02 + nn * h; low = rim - nn * (h * 0.52)
    for i in range(6):
        j = (i + 1) % 6; w = -unit(np.cross(nn, rim[j] - rim[i]) * -1); q = np.array([rim[i], rim[j], low[j], low[i]]); w = unit(np.asarray(p, float) + nn * h - (rim[i] + rim[j]) / 2)
        m.add(q, np.broadcast_to(w, (4, 3)), [(0, 1, 2), (0, 2, 3)], 'BLACK', bk('dark', np.array([0, 3, 3, 0.]), np.array([1, 1, 4, 4.])))
    m.add(low, np.broadcast_to(nn, (6, 3)), [(0, k, k + 1) for k in range(1, 5)], 'BLACK', bk('dark', np.cos(a6) * 2 + 3, 3 + np.sin(a6) * 2))
    m.orient()
    if col is not None: m.C *= np.asarray(col, float)
    return mesh.merge(m)


def ribbon(mesh, P, N, w, t=1.6, strip='web', mat='BLACK', uv=None, u0=0.0, v=(0.6, 19.4), ends=False, side=None, col=None):
    """Flat strap along points P with surface normals N; w = width (number or per point). side: explicit width directions."""
    P, N = np.asarray(P, float), unit(np.asarray(N, float)); n = len(P); T = unit(np.gradient(P, axis=0)); W = unit(np.cross(T, N)) if side is None else unit(np.asarray(side, float)); N = unit(np.cross(W, T))
    N = np.where((np.sum(N * np.asarray(N), 1) < 0)[:, None], -N, N); w = np.broadcast_to(np.asarray(w, float), (n,))[:, None] / 2
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) + u0; m = Mesh()
    U = (lambda f: bk(strip, L, np.full(n, v[0] + (v[1] - v[0]) * f))) if uv is None else (lambda f: uv(L, f))
    a, b = P - W * w, P + W * w; k = t / 2; mid = np.abs(P[:, 2]) < 1e-9

    def flat(A, unit_=False):                             # ends on the symmetry plane stay exactly in it
        A = np.array(A); A[mid, 2] = 0; return unit(A) if unit_ else A
    for A, B, Nn, ua, ub in ((a + N * k, b + N * k, N, 0, 1), (b - N * k, a - N * k, -N, 1, 0), (b + N * k, b - N * k, W, 1, 0.97), (a - N * k, a + N * k, -W, 0.03, 0)):
        strips(m, [(flat(A), flat(Nn, True), U(ua)), (flat(B), flat(Nn, True), U(ub))], mat, False)
    if ends:
        for i, s in ((0, -1), (-1, 1)):
            q = np.array([a[i] + N[i] * k, b[i] + N[i] * k, b[i] - N[i] * k, a[i] - N[i] * k]); m.add(q, np.broadcast_to(T[i] * s, (4, 3)), [(0, 1, 2), (0, 2, 3)], mat, np.stack([U(0)[i], U(1)[i], U(1)[i], U(0)[i]]))
        m.orient()
    if col is not None: m.C *= np.asarray(col, float)
    return mesh.merge(m)


def wire(mesh, path, r, sides=6, closed=False, mat='BLACK', strip='metal', uv=None, up=(0, 0, 1), cap_ends=True, col=None, rn=None):
    """Round bar along a path (D-rings, cables). r may vary along the path; rn = second radius for flat sections."""
    P = np.asarray(path, float); n = len(P); r = np.broadcast_to(np.asarray(r, float), (n,)); rn = r if rn is None else np.broadcast_to(np.asarray(rn, float), (n,))
    T = unit((np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else np.gradient(P, axis=0)); u = np.asarray(up, float); N = [unit(u - T[0] * (u @ T[0]))]
    for i in range(1, n): N.append(unit(N[-1] - T[i] * (N[-1] @ T[i])))
    N = np.array(N); B = np.cross(T, N); a = np.linspace(0, 2 * math.pi, sides, endpoint=False); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    m = Mesh(); loops = []
    rows = list(range(n)) + ([0] if closed else [])
    for k, i in enumerate(rows):
        c, s = np.cos(a), np.sin(a); Q = P[i] + N[i] * (c * r[i])[:, None] + B[i] * (s * rn[i])[:, None]; nn = unit(N[i] * (c / r[i])[:, None] + B[i] * (s / rn[i])[:, None])
        l = L[i] if not (closed and k == n) else L[-1] + np.linalg.norm(P[0] - P[-1])
        U = uv(l, a) if uv else bk(strip, np.full(sides, l), 1.2 + (1 - np.abs(np.linspace(-1, 1, sides))) * 5); loops.append((Q, nn, U, U[0]))
    strips(m, loops, mat, True)
    if cap_ends and not closed:
        for i, s in ((0, -1), (n - 1, 1)): q = loops[i][0]; m.add(q, np.broadcast_to(T[i] * s, q.shape), [(0, j, j + 1) for j in range(1, sides - 1)], mat, loops[i][2])
        m.orient()
    if col is not None: m.C *= np.asarray(col, float)
    return mesh.merge(m)


def knurled(mesh, p, axis, r, h, n=14, mat='BLACK', strip='grain', up=(0, 1, 0)):
    """Dial with finger grooves."""
    e1, e2, nn = frame_of(axis, up); a = np.linspace(0, 2 * math.pi, 2 * n, endpoint=False); rr = np.where(np.arange(2 * n) % 2 == 0, r, r * 0.9); C, S = np.cos(a), np.sin(a); rad = e1[None] * C[:, None] + e2[None] * S[:, None]; p = np.asarray(p, float); loops = []
    for k, z, ang, v in ((1.0, -1.5, 0, 1), (1.0, h - 1.2, 8, 4), (0.88, h, 70, 6), (0.62, h, 90, 8), (0.55, h - 0.9, 60, 9)):
        N = unit(rad * math.cos(ang * RAD) + nn * math.sin(ang * RAD)); U = bk(strip, a * r, np.full(2 * n, v)); loops.append((p + rad * (rr if k > .8 else np.full(2 * n, r))[:, None] * k + nn * z, N, U, bk(strip, np.array([2 * math.pi * r]), np.array([v]))[0]))
    strips(mesh, loops, mat, True); q = loops[-1][0]; mesh.add(q, np.broadcast_to(nn, q.shape), [(0, i, i + 1) for i in range(1, 2 * n - 1)], mat, bk(strip, 10 + q @ e1, 10 + q @ e2)); return mesh


def hug(F, P, off, it=8):
    """Moves points along the gradient of F onto the level F = off."""
    P = np.array(P, float); e = 0.05
    for _ in range(it):
        g = np.stack([(F(P + d) - F(P - d)) / (2 * e) for d in np.eye(3) * e], -1); P = P - g * ((F(P) - off) / np.maximum(np.sum(g * g, 1), 1e-6))[:, None]
    g = np.stack([(F(P + d) - F(P - d)) / (2 * e) for d in np.eye(3) * e], -1); return P, unit(g)


def hug_strap(mesh, F, ctrl, off, w, t=1.5, n=7, mid_end=False, strip='web', mat='BLACK', uv=None):
    """Webbing that follows the level F = off (a number or a (start, end) pair) through control points (x, y, z guesses). mid_end: ends on the symmetry plane."""
    o = off if np.ndim(off) else (off, off); c, _ = hug(F, ctrl, np.linspace(*o, len(ctrl))); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]); from scipy.interpolate import CubicSpline
    f = CubicSpline(L, c, bc_type=('not-a-knot', (1, [0, 0, -1.0])) if mid_end else 'not-a-knot'); P, N = hug(F, f(np.linspace(0, L[-1], n)), np.linspace(*o, n))
    if mid_end: P[-1, 2] = 0; N[-1, 2] = 0; N = unit(N)
    ribbon(mesh, P, N, w, t, strip=strip, mat=mat, uv=uv, side=None if not mid_end else mid_side(P, N)); return P, N


def mid_side(P, N):
    T = unit(np.gradient(P, axis=0)); T[-1] = [0, 0, -1.0]; return unit(np.cross(T, N))


def dring(mesh, c, ax, ay, w=22.0, h=15.0, r=1.7, sides=5, n=12):
    """D-shaped ring in the plane of ax, ay, centre c."""
    ax, ay = unit(np.asarray(ax, float)), unit(np.asarray(ay, float)); q = round_poly([(-w / 2, -h / 2, 3), (w / 2, -h / 2, 3), (w / 2, h * 0.05, 7), (0, h / 2, 14), (-w / 2, h * 0.05, 7)], closed=True)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1))]); s = np.linspace(0, L[-1], n + 1)[:-1]; qq = np.vstack([q, q[:1]]); q = np.stack([np.interp(s, L, qq[:, i]) for i in (0, 1)], 1)
    return wire(mesh, np.asarray(c, float) + q[:, :1] * ax + q[:, 1:] * ay, r, sides, True, up=np.cross(ax, ay))


def slab(mesh, c, ax, ay, w, h, t, r=2.0, bevel=0.8, mat='BLACK', strip='grain', uv=None, segs=None, col=None, bottom=True):
    """Rounded rectangular block (buckles, clips): centre c, plane ax/ay, thickness t along ax x ay."""
    ax, ay = unit(np.asarray(ax, float)), unit(np.asarray(ay, float)); n = np.cross(ax, ay)
    out = round_poly([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], r) if not callable(w) else w
    return prism(mesh, c, ax, ay, out, t, bevel, mat, strip, uv, col, bottom)


def prism(mesh, c, ax, ay, outline, t, bevel=0.8, mat='BLACK', strip='grain', uv=None, col=None, bottom=True, turn=45, hmax=40, dome=0.0):
    """Extruded 2D outline with rounded edges, centre c, front face along ax x ay."""
    ax, ay = unit(np.asarray(ax, float)), unit(np.asarray(ay, float)); n = np.cross(ax, ay); c = np.asarray(c, float)

    class Flat(Surf):
        def __init__(s): pass
        def P(s, q, off=0.0): q = np.atleast_2d(q); return c + q[:, :1] * ax + q[:, 1:] * ay + n * (t / 2 + np.asarray(off, float).reshape(-1, 1) * np.ones((len(q), 1)))
        def N(s, q): return np.broadcast_to(n, (len(np.atleast_2d(q)), 3)).copy()
    f = Flat(); ol = Outline(f, outline, True, hole=False, hmax=hmax, turn=turn, nmin=4); q1 = ol.qoff(bevel); m = Mesh()
    U = uv or (lambda q, k: bk(strip, q[:, 0], 8 + q[:, 1] * 0.5 + k))
    cap(m, f.P(q1), n, mat, U(q1, 0))
    loops = [(f.P(q1), f.N(q1), U(q1, 0)), (ol.at(0, -bevel), ol.dir(90), U(ol.q, 1)), (ol.at(0, -t + bevel), ol.dir(90), U(ol.q, 2))]
    if bottom: loops.append((ol.at(bevel, -t), -f.N(q1), U(q1, 3)));
    strips(m, [(a, b, u, u[0]) for a, b, u in loops], mat, True)
    if bottom: cap(m, ol.at(bevel, -t), -n, mat, U(q1, 3))
    m.orient()
    if col is not None: m.C *= np.asarray(col, float)
    return mesh.merge(m)
