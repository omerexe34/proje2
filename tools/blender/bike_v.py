"""The race bike with a carbon monocoque and a virtual pivot -> assets/models/bike_v.glb

    PY=/tmp/claude-0/s/937855865124/scratchpad/venv/bin/python
    $PY tools/blender/bike_v.py                      # everything; --fast, --warm, --parts and --out as in bike.py
    $PY tools/blender/bike_v.py --kin                # only the table of the rear suspension

Fork, wheels, drivetrain, brakes, bar, saddle, the atlas and the writer come from bike.py; adopt() hands it the pivots of this frame. New here are
the front triangle, the swingarm, both links, the shock with its mounts, the guards, the chain guide and the livery.

Rear suspension   A four-bar: the swingarm hangs on two short links that turn in opposite directions. The lower link L1-L2 sits right above the bottom
                  bracket, turns clockwise (seen from the right) and pushes the eye K of the shock towards M; the upper link U1-U2 hangs from the foot
                  of the seat mast and turns the other way. kin() solves it exactly; src/render/bikeRig.js does the same from extras.rig (kind 'vpp').
Front triangle    Down tube, top tube and mast are one shell. The mast ends above the wheel; its foot carries the upper link and stands on the brace, which
                  runs forward to the down tube and holds the shock from above. Behind the brace the frame is open: coil and lower link show.
Livery            One line cuts the colours into the mesh itself (livery()), so its edges stay sharp however close the camera comes and the mask needs hardly
                  any picture. The inner faces of the swingarm are bare carbon.
"""
import os, sys, math, hashlib, inspect, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bike as B
import bkit
from bike import (A, FA, S0, SU, SF, Q, Geo, cat, grid, lathe, sweep, catm, boxg, bolt, plate, circle, round_poly, basis, union, cut, both, mir, cyl, cylz, ell, boxf, prism, ext2, smax,
                  rbox2, tube, sculpt, raysurf, shell, grad, chunked, face_normals, circ2, cap2, U2, outline, pair, over, raster, bolt_mark, log, poly2)

# ======================================================================================================================
# Pivots (side view, suspension extended)
# ======================================================================================================================
L1 = np.array([-.0194, .0758])                       # lower link: on the frame
L2 = np.array([-.0423, .0159])                       # lower link: on the swingarm
K = np.array([-.0744, .1120])                        # lower link: eye of the shock
U1 = np.array([-.0759, .2987])                       # upper link: on the foot of the mast
U2_ = np.array([-.0342, .2336])                      # upper link: on the swingarm
M = np.array([0.1146, .2431])                         # shock: on the brace
TRAVEL = .200


def rot2(q, o, a): c, s = math.cos(a), math.sin(a); d = np.asarray(q) - o; return np.array([o[0] + c * d[0] - s * d[1], o[1] + s * d[0] + c * d[1]])


def pose(a):
    """Lower link turned by a (radians, clockwise negative) -> dict of the moved points and the angles of arm, upper link and shock."""
    l, k = rot2(L2, L1, a), rot2(K, L1, a); d0, ru = np.hypot(*(U2_ - L2)), np.hypot(*(U2_ - U1)); d = U1 - l; D = np.hypot(*d); q = (D * D + d0 * d0 - ru * ru) / (2 * D); h = math.sqrt(max(d0 * d0 - q * q, 0))
    v, w = U2_ - L2, U1 - L2; s = np.sign(w[0] * v[1] - w[1] * v[0]); u = l + (q * d + s * h * np.array([-d[1], d[0]])) / D; an = lambda p: math.atan2(p[1], p[0]); wr = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
    th = wr(an(u - l) - an(v)); return dict(a=a, l=l, k=k, u=u, th=th, ax=rot2(A, L2, th) + l - L2, up=wr(an(u - U1) - an(U2_ - U1)), sh=wr(an(k - M) - an(K - M)), len=float(np.hypot(*(k - M))))


def kin(rear):
    """The pose in which the rear axle has risen by `rear`."""
    lo, hi = -2.2, 0.0
    for a in np.linspace(0, -2.2, 90):                                      # the first crossing, then halving
        if pose(a)['ax'][1] - A[1] >= rear: lo = a; break
        hi = a
    for _ in range(50):
        m = (lo + hi) / 2
        if pose(m)['ax'][1] - A[1] >= rear: lo = m
        else: hi = m
    return pose((lo + hi) / 2)


def kin_table():
    t = np.linspace(0, TRAVEL, 21); r = [kin(x) for x in t]; s = np.array([q['len'] for q in r]); lr = 1 / -np.gradient(s, t)
    print(' travel  leverage  shock   axle x    arm    lower   upper  shock angle'); d = math.degrees
    for x, q, l in zip(t, r, lr): print(f"{x * 1000:6.0f}  {l:7.2f}  {q['len'] * 1000:6.1f}  {q['ax'][0] * 1000:7.1f}  {d(q['th']):6.1f}  {d(q['a']):6.1f}  {d(q['up']):6.1f}  {d(q['sh']):6.1f}")
    print(f'stroke {1000 * (s[0] - s[-1]):.1f} mm, eye to eye {1000 * s[0]:.1f} mm, chain {B.N_LINKS} links')


# ======================================================================================================================
# What bike.py has to know about this frame
# ======================================================================================================================
MT = np.array([-.1165, .3920])                        # top of the mast
CL = np.array([-.1731, .4780])                        # saddle clamp (bike.py)
MD = (CL - MT) / np.linalg.norm(CL - MT)              # seat post, up
# tube control rows: x, y, z, half height, half width, corner radius, chamfer
DT_ROWS = [(.5035, .5455, 0, .0430, .0255, .0120, .010), (.4314, .4757, 0, .0362, .0285, .0120, .013), (.3000, .3190, 0, .0370, .0330, .0120, .016), (.1700, .1690, 0, .0395, .0365, .0130, .017), (.0800, .0660, 0, .0440, .0385, .0140, .016), (.0050, -.0020, 0, .0330, .0390, .0140, .010)]
TT_ROWS = [(.4820, .5850, 0, .0270, .0240, .0100, .008), (.4050, .5555, 0, .0205, .0215, .0085, .009), (.2500, .4965, 0, .0165, .0200, .0075, .008), (.0800, .4320, 0, .0155, .0190, .0070, .008), (-.0500, .3830, 0, .0165, .0185, .0075, .008), (-.0960, .3655, 0, .0170, .0180, .0080, .007)]
MA_ROWS = [(*MT, 0, .0186, .0186, .0180, 0), (-.0985, .3600, 0, .0178, .0190, .0120, .005), (-.0830, .3240, 0, .0175, .0200, .0100, .007), (-.0660, .2880, 0, .0190, .0205, .0095, .008)]
BR_ROWS = [(-.0720, .3010, 0, .0190, .0205, .0095, .008), (-.0150, .3060, 0, .0150, .0190, .0070, .007), (.0600, .3135, 0, .0140, .0185, .0065, .007), (.1400, .3080, 0, .0155, .0195, .0070, .008), (.2350, .2820, 0, .0230, .0240, .0095, .009)]
HT_ROWS = [(B.T_HT0, .0292), (.603, .0284), (.630, .0264), (.662, .0258), (.680, .0268), (B.T_HT1, .0272)]
# stays: x, y, z, half height, half width, corner radius
CS_R = [(*L2, .0410, .0150, .0055, .005), (-.0800, .0130, .0428, .0185, .0075, .0062), (-.1400, .0105, .0462, .0190, .0090, .007), (-.2100, .0070, .0512, .0185, .0095, .0072), (-.3000, .0040, .0640, .0170, .0095, .0072), (-.3800, .0065, .0790, .0155, .0085, .0070), (-.4380, .0105, .0850, .0165, .0070, .0060)]
CS_L = [(*L2, .0410, .0150, .0055, .005), (-.0800, .0180, .0428, .0215, .0075, .0062), (-.1400, .0180, .0462, .0215, .0090, .007), (-.2100, .0140, .0512, .0205, .0095, .0072), (-.3000, .0085, .0660, .0185, .0090, .0072), (-.3700, .0080, .0800, .0165, .0082, .0066), (-.4380, .0105, .0850, .0165, .0070, .0060)]
SS_ROWS = [(*U2_, .0430, .0135, .0055, .005), (-.0750, .2170, .0436, .0150, .0066, .006), (-.1300, .1920, .0450, .0140, .0074, .0062), (-.2000, .1590, .0486, .0128, .0080, .0064), (-.2750, .1205, .0585, .0122, .0080, .0064), (-.3350, .0840, .0722, .0120, .0080, .0064), (-.3850, .0480, .0815, .0125, .0075, .0060), (-.4380, .0105, .0850, .0150, .0070, .0060)]
UP_R = [(*L2, .0410, .0150, .0050, .0045), (-.0560, .0560, .0430, .0165, .0062, .005), (-.0690, .1050, .0432, .0165, .0064, .005), (-.0690, .1600, .0434, .0170, .0066, .0055), (-.0560, .2050, .0432, .0160, .0062, .005), (*U2_, .0430, .0135, .0055, .005)]
UP_L = [(*L2, .0410, .0150, .0050, .0045), (-.0600, .0560, .0430, .0195, .0066, .0055), (-.0750, .1050, .0434, .0200, .0072, .006), (-.0740, .1600, .0436, .0195, .0072, .006), (-.0580, .2050, .0432, .0170, .0064, .005), (*U2_, .0430, .0135, .0055, .005)]
BRG = (23.5, .3960)                                   # bridge in front of the tyre: angle from the axle, radius
ARM_Z = (.0372, .0486)                                # pivot eyes of the swingarm, from / to
EYE_R = .0150
CAN = (.0035, .0220)                                  # the can of the shock sits this much further out and down than in bike.py


def chain_circles(da=0.0): return [(np.zeros(2), B.rad(B.N_RING), 1), (B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + da), math.sin(B.CAGE_A + da)]), B.rad(B.N_JOCKEY), 1), (B.DG, B.rad(B.N_JOCKEY), -1), (A, B.rad(B.N_COG), 1)]


def adopt():
    B.PATCH['carbon'] = PATCH_C; k = B.ATLAS_K; B.ATLAS_K, B.ATLAS = B.pack_atlas(B.PATCH, B.ATLAS_N); log(f'atlas scale {k:.3f} -> {B.ATLAS_K:.3f}')
    B.CS_R, B.CS_L, B.SS_ROWS = CS_R, CS_L, SS_ROWS; B.CAGE_L, B.CAGE_A, B.chain_circles = .0680, math.radians(-97), chain_circles
    B.CAGE_DA, B.N_LINKS = B.solve_cage(); B.DT_ = B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + B.CAGE_DA), math.sin(B.CAGE_A + B.CAGE_DA)])
    D = (K - M) / np.linalg.norm(K - M); N = np.array([D[1], -D[0]]); N = N if N[1] > 0 else -N                      # can on the upper side
    B.U, B.M, B.SH_D, B.SH_N, B.SH_L = M, K, D, N, float(np.linalg.norm(K - M)); B.SH_B = np.array([[N[0], 0, D[0]], [N[1], 0, D[1]], [0, 1, 0.0]]); B.SPRING1 = B.SH_L - .0335
    none = lambda *a, **k: Geo(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3, 3)))
    for n in ('g_idler', 'g_idler_hub', 'g_idler_disc', 'g_idler_guard', 'g_pivot_bolt'): setattr(B, n, none)
    B.g_guide, B.g_guide_bolts, B.g_chain_guides, B.g_collar_bolt, B.g_swing_lines = g_guide, g_guide_bolts, g_chain_guides, g_collar_bolt, g_swing_lines
    N_ = B.NODES; N_.pop('Idler', None); o = {'Swingarm': (*L2, 0), 'Rocker': (*U1, 0), 'Link': (*L1, 0), 'ShockBody': (*M, 0), 'ShockShaft': (*K, 0), 'JockeyT': (*B.DT_, 0)}
    for n, p in o.items(): N_[n] = (N_[n][0], p)
    N_['ShockSpring'] = ('ShockBody', (*(M + D * B.SPRING0), 0), math.atan2(-D[1], -D[0]) - math.pi / 2)
    for h, q in (('hose0', PORTS[0]), ('hose1', PORTS[1])):
        a, b, r, p = B.HOSES[h]; e = np.array(q[:3]); B.HOSES[h] = (a, b, r, [p[0], p[1], np.array(q[3]), e])
    c = B.RIG['chain']; c.pop('idler', None); f5 = lambda v: [round(float(q), 6) for q in v]
    for k in 'PTSRU': B.RIG.pop(k, None)
    B.RIG.update(kind='vpp', M=f5(M), L1=f5(L1), L2=f5(L2), U1=f5(U1), U2=f5(U2_), K=f5(K), spring=[B.SPRING0, round(B.SPRING1, 5)]); c.update(links=B.N_LINKS, cage=[B.CAGE_L, round(B.CAGE_A + B.CAGE_DA, 6)], guide=f5(B.DG))
    B.RIG['hoses'] = [{'a': a, 'b': b, 'r': r, 'p': [[round(float(v), 5) for v in q] for q in p]} for a, b, r, p in B.HOSES.values()]
    B.CLUSTERS[0] = tuple(n for n in B.CLUSTERS[0] if n != 'Idler')


# ---- cache: like bike.cached, but it follows names through both files
def footprint(fn, seen=None):
    seen = {} if seen is None else seen; fn = getattr(fn, '__wrapped__', fn); key = fn.__module__ + '.' + fn.__qualname__
    if key in seen: return ''
    seen[key] = 1; out = [inspect.getsource(fn)]; stack = [fn.__code__]; names = set()
    while stack: c = stack.pop(); names |= set(c.co_names); stack += [q for q in c.co_consts if inspect.iscode(q)]
    for n in sorted(names):
        v = fn.__globals__.get(n, getattr(B, n, None))
        if n in ('log', 'DEADLINE', 'CACHE', 'T0', 'NODES', 'MATS', 'PARTS', 'RIG', 'HOSES', 'B') or v is None: continue
        if inspect.isfunction(v):
            if v.__module__ in (__name__, 'bike'): out.append(footprint(v, seen))
        elif isinstance(v, (np.ndarray, list, tuple, dict, float, int, str)) and n not in seen: seen[n] = 1; out.append(n + repr(v))
    return '\n'.join(out)


def cached(fn):
    def w(*a, **k):
        key = hashlib.sha1((footprint(fn) + repr(a) + repr(sorted(k.items()))).encode()).hexdigest()[:16]; path = os.path.join(B.CACHE, f'v_{fn.__name__}_{key}.npz')
        if os.path.exists(path):
            with np.load(path) as z: return Geo(z['V'], z['F'], z['N'], z['UV'] if 'UV' in z else None, z['C'] if 'C' in z else None)
        if B.DEADLINE[0] and B.time.time() - B.T0 > B.DEADLINE[0]: raise B.OutOfTime(fn.__name__)
        t = B.time.time(); g = fn(*a, **k)
        if g.N is None: g.normals()
        os.makedirs(B.CACHE, exist_ok=True); np.savez(path + '.tmp.npz', **{n: v for n, v in dict(V=g.V, F=g.F, N=g.N, UV=g.UV, C=g.C).items() if v is not None}); os.replace(path + '.tmp.npz', path); log(f'  {fn.__name__}: {g.tris} tris in {B.time.time() - t:.1f}s'); return g
    w.__name__ = fn.__name__; w.__wrapped__ = fn; return w


# ======================================================================================================================
# Front triangle
# ======================================================================================================================
def ftube(ctrl, lat=(0, 0, 1), n=6, soft=.0062):
    """Tube with broken edges: like tube(), but every row has a seventh number, the chamfer cut off its corners (metres along each side). `soft` rounds where facets meet."""
    C = catm(ctrl, n); X = C[:, :3]; at = C[:, 3:]; lat = np.asarray(lat, float); a, d = X[:-1], np.diff(X, axis=0); L = (d * d).sum(1); m = len(a)
    Tn = np.gradient(X, axis=0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True); te, ends = [Tn[0], Tn[-1]], [X[0], X[-1]]; reach = at[:, :2].max() * 1.3 + .004
    ka = X[:-1:n]; kd = np.vstack([ka[1:], X[-1:]]) - ka; kl = (kd * kd).sum(1)
    def f(p):
        q = p[:, None] - ka; t = np.clip((q * kd).sum(-1) / kl, 0, 1); q -= t[..., None] * kd; out = np.sqrt((q * q).sum(-1).min(1)) - reach; near = out < .034
        if near.any(): out[near] = exact(p[near])
        return out
    def exact(p):
        q = p[:, None] - a; t = np.clip((q * d).sum(-1) / L, 0, 1); r = q - t[..., None] * d; i = (r * r).sum(-1).argmin(1); k = np.arange(len(p)); tt = t[k, i][:, None]
        c = a[i] + d[i] * tt; s = at[i] * (1 - tt) + at[i + 1] * tt; tn = Tn[i] * (1 - tt) + Tn[i + 1] * tt; tn /= np.linalg.norm(tn, axis=1, keepdims=True)
        b = lat - tn * (tn @ lat)[:, None]; b /= np.linalg.norm(b, axis=1, keepdims=True); nn = np.cross(b, tn); q = p - c; qn, qb = (q * nn).sum(1), (q * b).sum(1); hh, hw, cr, ch = s.T
        e = rbox2(qn, qb, hh, hw, np.minimum(cr, np.minimum(hh, hw) * .999)); e2 = (np.abs(qn) + np.abs(qb) - (hh + hw - ch)) * .7071; e = np.where(ch > 1e-4, smax(e, e2, soft), e); g = (i + tt[:, 0]) / m
        for j, sg in ((0, -1), (1, 1)): near = g < .25 if j == 0 else g > .75; ax = sg * ((p - ends[j]) @ te[j]); e = np.where(near, np.hypot(np.maximum(e, 0), np.maximum(ax, 0)) + np.minimum(np.maximum(e, ax), 0), e)
        return e
    return f


def shape(f, lo, hi, h, tris, sym=False, quad=3.2, blur=.0032):
    """sculpt() for the painted shells. The remesher now and then loses a thin corner, so its result is measured against the field and other targets are tried; and
    the normals are taken over a small patch instead of a point, so a broken edge finer than the triangles gives one clean light line and no teeth."""
    from mathutils import Vector
    l2 = np.array(lo, float); l2[2] = 0 if sym else l2[2]; R, _ = B.mesh_field(f, l2, np.array(hi, float), h * 1.6); R = R[::max(1, len(R) // 9000)]; best = None
    for q in (quad, 0, 2.0):
        g = sculpt(f, lo, hi, h, tris, sym=sym, quad=q); t = B.bvh_of([g]); e = np.array([t.find_nearest(Vector(v))[3] for v in R.tolist()]); e, w = np.percentile(e, 99.9), R[int(e.argmax())]; log(f'    quads {q}: off by {e * 1000:.2f} mm, worst at {np.round(w * 1000).astype(int).tolist()}')
        if best is None or e < best[0]: best = e, g
        if e < .0012: break
    g = best[1]; nv = grad(f, g.V); a = np.where(np.abs(nv[:, :1]) < .7, [[1.0, 0, 0]], [[0, 1.0, 0]]); a = np.cross(nv, a); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(nv, a); nb = nv * 1.0
    for k in range(8): w = k * math.pi / 4; nb += grad(f, g.V + (a * math.cos(w) + b * math.sin(w)) * blur * (1 if k % 2 else .6))
    nb /= np.linalg.norm(nb, axis=1, keepdims=True); nb = nb[g.F]; ok = (nb * g.N).sum(-1) > math.cos(math.radians(32)); g.N = np.where(ok[..., None], nb, g.N); return g


def sweep_sector(lobe, r, a0, a1, extra):
    """2D field of everything the lobe of the lower link at `lobe` covers while it turns, grown by extra."""
    qs = [rot2(lobe, L1, a) for a in np.linspace(a0, a1, 9)]
    def f(x, y):
        d = np.full(len(x), 9.0)
        for q in qs: d = np.minimum(d, cap2(L1, q, r + extra, r + extra)(x, y))
        return d
    return f


LK_Z = (.0200, .0345)                                 # cheeks of the lower link, from / to


def f_front():
    dt, tt, ma, br = ftube(DT_ROWS), ftube(TT_ROWS), ftube(MA_ROWS), ftube(BR_ROWS); ht = tube([(*Q(t)[:2], 0, r, r, r) for t, r in HT_ROWS])
    web = prism(round_poly([(.4760, .5880), (.4000, .5560), (.3800, .5420), (.3640, .5080), (.3560, .4600), (.3640, .4000), (.4760, .5000)], .010, 3), -.0205, .0205, .011)         # flare behind the head tube
    bb = cylz((0, 0), .0278, -.0415, .0415, .0025); lb = cylz(L1, .0190, -.0178, .0178, .0016); neck = tube([(.0300, .0180, 0, .0300, .0178, .006), (.0050, .0480, 0, .0240, .0178, .006), (*L1, 0, .0170, .0178, .006)]); ub = cylz(U1, .0175, -.0262, .0262, .0016)
    lug = ext2(U2(cap2(M, M + (.0150, .0430), .0138, .0195), (cap2(M + (-.0020, .0500), M + (.0400, .0470), .0100, .0140), .014)), -.0218, .0218, .0050)                              # hanger for the upper eye of the shock
    body = union(dt, (br, .024), (ma, .020), (tt, .024), (web, .030), (ht, .015), (neck, .018), (ub, .012), (lug, .012))
    a1 = kin(TRAVEL)['a']; sec = U2(sweep_sector(K, .0140, 0, a1, .0030), (sweep_sector(L2, .0150, 0, a1, .0030), 0)); flat = mir(cylz(U1, .0330, .0264, .060, .0008)); room = lambda p: smax(sec(p[:, 0], p[:, 1]), .0178 - np.abs(p[:, 2]), 0)
    D = B.SH_D; slot = union(cylz(M, .0172, -.0131, .0131, .0014), (cyl((*(M + D * .010), 0), (*(M + D * .030), 0), .0245, None, .004), .003), (cyl((*(M + D * .030), 0), (*(M + D * .160), 0), .0300, None, .004), .004))                                        # eye and head of the shock
    ey = mir(cylz(L2, .0206, .0345, .060, .0008)); crown = cyl(Q(.5300), Q(B.T_HT0 - .0046), .0350, None, .003)
    return cut(union(cut(body, (room, .006), (flat, .0012), (slot, .0025), (crown, .006)), (lb, .008), (bb, .010)), (ey, .0010))      # ey: air for the lower eyes of link and arm


@cached
def g_front(tris=5340, h=.0019): return shape(f_front(), (-.150, -.050, -.050), (.548, .640, .050), h, tris, sym=True)


# ======================================================================================================================
# Swingarm: one piece; stays, uprights in front of the tyre, a bridge between them, the brake mount on the left
# ======================================================================================================================
def arc(th, r): a = math.radians(th); return np.array([A[0] + r * math.cos(a), A[1] + r * math.sin(a)])


def rail(rows):
    """2D field of a bar with varying height along a curve; rows: x, y, z, half height, ..."""
    C = catm([(q[0], q[1], q[3]) for q in rows], 5); a, d, w = C[:-1, :2], np.diff(C[:, :2], axis=0), C[:, 2]; L = (d * d).sum(1)
    def f(x, y):
        p = np.stack([x, y], 1); q = p[:, None] - a; t = np.clip((q * d).sum(-1) / L, 0, 1); e = q - t[..., None] * d; return (np.sqrt((e * e).sum(-1)) - (w[:-1] + (w[1:] - w[:-1]) * t)).min(1)
    return f


ZM = np.array([(-.500, .0850), (-.438, .0850), (-.380, .0810), (-.300, .0672), (-.215, .0518), (-.140, .0464), (-.080, .0436), (.050, .0430)]); ZH = np.array([(-.500, .0072), (-.438, .0072), (-.380, .0084), (-.300, .0092), (-.215, .0092), (-.140, .0082), (-.080, .0068), (.050, .0060)])
ZX = np.linspace(-.5, .05, 111); _sm = lambda T: np.convolve(np.pad(np.interp(ZX, *T.T), 4, mode='edge'), np.ones(9) / 9, 'valid'); ZM, ZH = np.stack([ZX, _sm(ZM)], 1), np.stack([ZX, _sm(ZH)], 1)      # middle plane and half thickness of the arm, side to side one smooth sheet


def f_swing_side(right):
    """Both stays and the upright lie in one gently curved sheet: flat faces, broken edges, wide fillets where they meet."""
    s = 1.0 if right else -1.0; zz = lambda a, b: sorted((s * a, s * b)); f2 = U2(rail(CS_R if right else CS_L), (rail(SS_ROWS), .012), (rail(UP_R if right else UP_L), .022)); R_ = .0046
    def sheet(p):
        a = f2(p[:, 0], p[:, 1]) + R_; b = np.abs(p[:, 2] * s - np.interp(p[:, 0], *ZM.T)) - np.interp(p[:, 0], *ZH.T) + R_; b = np.where(p[:, 2] * s < 0, np.abs(p[:, 2]) + .03, b); return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - R_
    f = [(cylz(L2, EYE_R, *zz(*ARM_Z), .0016), .006), (cylz(U2_, .0140, *zz(*ARM_Z), .0016), .006), (cylz(A, .0190, *zz(.0790, .0900), .0020), .014)]
    if not right:                                                           # brake mount: a rail from the seat stay down to the axle, open below it, with two posts the caliper stands on
        t = lambda x, y, z=0.0: B.CAL_R[0] @ np.array([x, y, z]) + B.CAL_R[1]; q = lambda x, y: t(x, y)[:2]
        o = U2(cap2(arc(34, .128), q(.0365, -.0145), .0105, .0082), (cap2(q(.0365, -.0145), q(-.0365, -.0150), .0078, .0078), .008), (cap2(q(-.0365, -.0150), arc(78, .0240), .0084, .0125), .012)); f.append((ext2(o, -.0866, -.0760, .0018), .007))
        f += [(cyl(t(x, -.0036, -.0108), t(x, -.0190, -.0108), .0080, None, .0008), .004) for x in (.0365, -.0365)]
    return union(sheet, *f)


def f_swing():
    th, r = BRG; n = arc(th, 1) - A; yoke = tube([(*arc(th, r + dr), z, hn, hw, .0065) for z, hn, hw, dr in ((-.045, .0250, .0080, -.002), (-.024, .0170, .0080, 0), (0, .0140, .0080, .0008), (.024, .0170, .0080, 0), (.045, .0250, .0080, -.002))], lat=(-n[0], -n[1], 0))
    arm = union(f_swing_side(True), (f_swing_side(False), 0.0), (yoke, .016)); seat = lambda c, r, z: mir(cylz(c, r, z, z + .03, .0008)); inn = lambda c, r: mir(cylz(c, r, -.0370, .0370, .0008))
    return cut(arm, (seat(L2, .0180, ARM_Z[1]), .0010), (seat(U2_, .0165, ARM_Z[1]), .0010), (inn(L2, .0460), .0012), (ext2(cap2(U2_, U2_ + np.array([-.0790, -.0320]), .0260, .0220), -.0373, .0373, .0008), .0012))


@cached
def g_swing(tris=3280, h=.0017): return shape(f_swing(), (-.470, -.030, -.096), (-.010, .262, .096), h, tris, quad=0)


# ======================================================================================================================
# Links, pivots, shock
# ======================================================================================================================
def f_link():
    """Lower link: two forged cheeks, a web between them behind the frame, thick eyes."""
    Cm = (L1 + L2 + K) / 3; o = U2(poly2([L1, L2 + (L1 - L2) * .02, K][::1]), (circ2(L1, .0185), .010), (circ2(L2, .0150), .014), (circ2(K, .0142), .014)); ch = mir(ext2(o, *LK_Z, .0030))
    e = (K + L2) / 2 + (L1 - (K + L2) / 2) * .02; d = (K - L2) / np.linalg.norm(K - L2); web = lambda p: ext2(cap2(e - d * .020, e + d * .004, .0055, .0055), -.030, .030, .002)(p)
    pk = Cm + (e - Cm) * .12; hole = mir(ext2(lambda x, y: poly2([pk + (q - pk) * .40 for q in (L1, L2, K)])(x, y) - .0040, .0290, .0400, .0004))                                              # forged pocket on the outside
    return cut(union(ch, (web, .010)), (hole, .0030), (mir(cylz(L1, .0120, .0332, .05, .0006)), .0006))


@cached
def g_link(tris=800): lo, hi = np.minimum(np.minimum(L1, L2), K) - .022, np.maximum(np.maximum(L1, L2), K) + .022; return sculpt(f_link(), (*lo, -.040), (*hi, .040), .0012, tris, sym=True, crease=24)


UK_Z = (.0274, .0362)


@cached
def g_rocker(tris=400):
    """Upper link: two forged dog-bones, waisted."""
    o = U2(cap2(U1, U2_, .0085, .0085), (circ2(U1, .0158), .012), (circ2(U2_, .0140), .012)); d = (U2_ - U1) / np.linalg.norm(U2_ - U1); Lk = np.linalg.norm(U2_ - U1); pk = cap2(U1 + d * Lk * .40, U1 + d * Lk * .62, .0040, .0036)
    f = cut(ext2(o, *UK_Z, .0020), (ext2(pk, UK_Z[1] - .0022, .05, .0004), .0016)); lo, hi = np.minimum(U1, U2_) - .022, np.maximum(U1, U2_) + .022; return pair(sculpt(f, (*lo, .024), (*hi, .040), .0010, tris, crease=24))


def pivot(p, z, r, tint='#c9ccd1', capt=None):
    """Collet pivot, seen from the right: collar, dished cap, hexagon."""
    c = lathe([(r, z - .0012), (r, z + .0008), (r - .0009, z + .0017), (r * .74, z + .0017), (r * .70, z + .0010)], 16, (*p, 0), angle=30).tint(capt or '#1c1d20'); return cat([c, bolt((*p, z + .0006), (0, 0, 1), r * .68, .0016, segs=10, tint=tint)])


def g_link_metal(): return pair(cat([pivot(L1, .0334, .0118), pivot(K, LK_Z[1] - .0002, .0098)]))


def g_rocker_metal(): return pair(pivot(U1, UK_Z[1] - .0002, .0118))


def g_arm_metal(): return pair(cat([pivot(L2, ARM_Z[1] - .0004, .0128), pivot(U2_, ARM_Z[1] - .0004, .0118)]))


def g_chips():
    """Inserts for the geometry: an oval chip in the ears of the shock and one behind the axle on either side."""
    a = math.radians(38); X = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]); o = outline(cap2((-.0036, 0), (.0036, 0), .0088, .0088), (-.02, -.02), (.02, .02), tol=.0002)
    return pair(plate(o, [], .0196, .0226, .0007, back=False).xf(X).move((*M, 0)))


def shift_can(g):
    """Moves the can (and what sits on it) of a shock made by bike.py by CAN."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    l = (g.V - [M[0], M[1], 0]) @ B.SH_B; _, w = np.unique(np.round(l / 1e-5).astype(np.int64), axis=0, return_inverse=True); w = w.ravel(); n = w.max() + 1; F = w[g.F]; i, j = np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]]
    _, c = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (n, n)), directed=False); lab = c[w]; mn = np.full(lab.max() + 1, 9.0); np.minimum.at(mn, lab, l[:, 0]); l[mn[lab] > .0200] += [CAN[0], 0, CAN[1]]; g.V = l @ B.SH_B.T + [M[0], M[1], 0]; f = ~((mn[lab] > .0140) & (mn[lab] <= .0200))[g.F[:, 0]]      # the small dial would sit inside the hanger
    return Geo(g.V, g.F[f], None if g.N is None else g.N[f], None if g.UV is None else g.UV[f], g.C)


@cached
def g_shock_head():
    """Upper eye, head and the bridge to the can. Local frame: X = towards the can, Y = across, Z = down the shock."""
    cx, cz = .0462 + CAN[0], CAN[1]
    f = union(cyl((0, -.0126, 0), (0, .0126, 0), .0134, None, .0010), (cyl((0, 0, .0080), (0, 0, .0310), .0200, None, .0030), .006), (boxf((cx * .5, 0, .0205), (cx * .5, .0120, .0085), .004), .008), (cyl((cx, 0, cz - .0170), (cx, 0, cz + .0200), .0208, None, .0030), .007))
    return B.shk(sculpt(f, (-.024, -.026, -.018), (.076, .026, cz + .026), .0011, 740))


# ======================================================================================================================
# Frame hardware
# ======================================================================================================================
def g_frame_metal():
    """Bolt of the upper shock eye."""
    return pair(bolt((*M, .0220), (0, 0, 1), .0072, .0026, segs=14, tint='#c9ccd1'))


def _collar():
    n = np.array([MD[1], -MD[0]]); n = n if n[0] < 0 else -n; return n                                  # backwards, square to the post


def g_collar_bolt(): p = MT + MD * .0050 - _collar() * .0240; return bolt((*p, .0072), (0, 0, 1), .0036, .0026, segs=9)


def g_frame_accent():
    """Seat clamp and headset rings."""
    n = _collar(); col = lathe([(.0184, -.0030), (.0200, -.0026), (.0206, -.0016), (.0206, .0092), (.0198, .0102), (.0158, .0102)], 28, (*MT, 0), (*MD, 0), angle=30); R3 = np.stack([[*n, 0], [*MD, 0], [0, 0, 1]], 1); ears = [boxg((.0105, .0098, .0058), (*(MT + MD * .0050 - n * .0232), s * .0043), R3, .0010) for s in (1, -1)]
    hs = [lathe([(.0293, B.T_HT0 + .001), (.0300, B.T_HT0), (.0300, B.T_HT0 - .0030), (.0285, B.T_HT0 - .0042), (0, B.T_HT0 - .0042)], 32, (*S0, 0), (*SU, 0)), lathe([(.0273, B.T_HT1 - .001), (.0283, B.T_HT1), (.0283, B.T_HT1 + .0025), (.0262, B.T_HT1 + .0040), (0, B.T_HT1 + .0040)], 32, (*S0, 0), (*SU, 0))]
    return cat([col, *ears, *hs])


def g_frame_black():
    """Cups of the bottom bracket, seat post."""
    cups = pair(lathe([(.0230, .0410), (.0238, .0418), (.0238, .0440), (.0224, .0452), (.0212, .0478), (.0150, .0480)], 24)); L = float(np.linalg.norm(CL - MT)); return cat([cups, lathe([(.0155, -.004), (.0155, L - .017), (.0150, L - .013), (0, L - .012)], 24, (*MT, 0), (*MD, 0))])


PORTS = [(.4420, .5030, .0, (.4740, .5650, .0640)), (.4330, .4900, .0, (.4600, .5420, .0520))]           # x, y of the cable ports, control point before them


def port_z(f, x, y, s): return s * float(raysurf(f, [(x, y, 0)], [(0, 0, 1)], .06)[0])


def g_ports():
    """Rubber grommets of the inner cables, on the side of brake lever and shifter they come from."""
    f = f_front(); out = []
    for s, (x, y) in ((1, PORTS[0][:2]), (1, PORTS[1][:2])):
        z = port_z(f, x, y, s); n = grad(f, np.array([[x, y, z]]))[0]; k = n + np.array([.55, .45, 0]); out.append(lathe([(.0074, -.0030), (.0074, .0006), (.0064, .0022), (.0044, .0026), (.0034, .0012)], 14, (x, y, z), k / np.linalg.norm(k), angle=40))
    return cat(out)


def g_swing_lines():
    """Shift cable and rear brake hose where they leave the swingarm."""
    M3, o = B.CAL_R; cal = lambda x, y, z: tuple(M3 @ np.array([x, y, z]) + o); H = B.DER_H
    sh = catm([(-.3585, .0060, .0740), (-.3680, .0050, .0860), (-.3840, .0030, .0945), (-.4150, -.0040, .0960), (-.4520, -.0060, .0990), (-.4720, -.0180, .0990), (-.4700, -.0380, .0960), (H[0] - .0060, H[1] - .0140, .0930)], 2)
    br = catm([(-.2950, .1080, -.0610), (-.3030, .1130, -.0730), (-.3180, .1180, -.0800), (-.3400, .1090, -.0775), cal(.0520, .0225, -.0080), cal(.0365, .0215, -.0078)], 3); fer = lathe([(.0033, 0), (.0033, .010), (.0024, .0115)], 8, sh[-1], sh[-1] - sh[-2])
    def port(path, f):
        d = f(path); i = int(np.argmax((d[:-1] < .0008) & (d[1:] >= .0008))); k = (.0008 - d[i]) / (d[i + 1] - d[i]); t = path[i + 1] - path[i]; n = grad(f, (path[i] + t * k)[None])[0]; return lathe([(.0064, -.0040), (.0064, .0008), (.0053, .0024), (.0026, .0030)], 12, path[i] + t * k, n / np.linalg.norm(n) + .45 * t / np.linalg.norm(t), angle=40)
    return cat([sweep(sh, .0024, 6), port(sh, f_swing_side(True)), sweep(br, .0027, 6, caps=False), port(br, f_swing_side(False)), B.fitting(cal(*B.CAL_IN), M3 @ np.array([1.0, 0, 0])), fer])


# ---- chain guide: one arm up to a small slider, a skid plate below the ring
def _q(r, d): return r * math.cos(math.radians(d)), r * math.sin(math.radians(d))


@cached
def g_guide():
    back = U2(circ2((0, 0), .0320), (cap2((0, 0), _q(.0790, -38), .0165, .0098), .014), (cap2((0, 0), _q(.0790, -86), .0165, .0098), .014), (cap2((0, 0), _q(.0770, 96), .0120, .0080), .012)); cb = lambda x, y: smax(back(x, y), -circ2(L2, .0194)(x, y), 0); pl = plate(outline(cb, (-.1, -.1), (.1, .1), tol=.0006), [circle(.0245, 18)], .0489, .0506, 0)
    a = [_q(.0766, d) for d in range(-98, -15, 8)] + [_q(.0800, -14), _q(.0850, -16)] + [_q(.0868, d) for d in range(-21, -99, -8)] + [_q(.0850, -101)]; return cat([pl, plate(np.array(a), [], .0475, .0662, .0014, angle=30)])


def g_chain_guides():
    """The upper slider: a slotted cover with a rail above the chain; the ring turns below it."""
    a, b = B.chain_path(chain_circles(B.CAGE_DA))[-1][1]; d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0]]); c = b - d * .0040; o = lambda x, y: c + d * x + n * y; L = .0125; out = []
    face = [o(*q) for q in round_poly([(-L, -.0088), (L, -.0088), (L + .003, 0), (L, .0088), (-L, .0088), (-L - .003, 0)], .0040, 2)]; win = [o(*q) for q in round_poly([(-L * .55, -.0030), (L * .55, -.0030), (L * .55, .0030), (-L * .55, .0030)], .0028, 2)]
    out.append(plate(np.array(face), [np.array(win)], B.ZC + .0052, B.ZC + .0076, .0006))
    for sg in (1,): out.append(plate(np.array([o(*q) for q in ((-L, sg * .0088), (L, sg * .0088), (L * .82, sg * .0060), (-L * .82, sg * .0060))][::sg]), [], B.ZC - .0080, B.ZC + .0058, 0))
    return cat(out)


def g_guide_bolts(): return cat([bolt((*_q(.0285, d), .0505), (0, 0, 1), .0036, .0012, segs=9) for d in (30, 150, 270)] + [bolt((*_q(.0818, d), .0660), (0, 0, 1), .0036, .0018, segs=9) for d in (-30, -57, -84)])


# ---- rubber
def dt_axis(n=40): c = catm(DT_ROWS, n)[::-1, :3]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; return c, s


@cached
def g_dt_guard():
    """Moulded guard under the bottom bracket and the lower half of the down tube."""
    c, s = dt_axis(); at = lambda q: np.array([np.interp(q, s, c[:, i]) for i in range(3)]); C, D, off = [], [], []; th = .0030
    def row(p, a, lim, t): C.append(p); D.append(np.array([math.cos(a), math.sin(a), 0])); off.append((math.radians(lim), t))
    def on(q, lim, t): p = at(q); d = at(q + .004) - at(q - .004); row(p, math.atan2(-d[0], d[1]), lim, t)
    a0 = math.atan2(-(at(.03) - at(.02))[0], (at(.03) - at(.02))[1]); z = np.array([0, 0, 1.0]); o = np.zeros(3); row(o, a0 - 1.10, 40, -.0012); row(o, a0 - 1.04, 44, th); row(o, a0 - .66, 48, th); row(o, a0 - .28, 52, th)
    for q, lim in ((.034, 52), (.070, 54), (.110, 55), (.160, 55), (.205, 54), (.245, 50), (.272, 42), (.284, 32), (.2895, 22)): on(q, lim, th)
    on(.2905, 21, -.0012); return shell(f_front(), C, D, [z] * len(C), off, cols=(0, 20, 38, 54), angle=35, patch='dtg')


@cached
def g_shuttle():
    """Pad on the down tube below the head tube, where the bike hangs over a tailgate."""
    c, s = dt_axis(); at = lambda q: np.array([np.interp(q, s, c[:, i]) for i in range(3)]); C, D, off = [], [], []; e = s[-1]; th = .0028; q0 = e - .235
    for q, lim, t in ((q0, 20, -.0012), (q0 + .0012, 24, th), (q0 + .008, 36, th), (q0 + .022, 46, th), (q0 + .060, 48, th), (q0 + .098, 45, th), (q0 + .112, 35, th), (q0 + .1188, 24, th), (q0 + .120, 20, -.0012)):
        d = at(q + .004) - at(q - .004); a = math.atan2(-d[0], d[1]); C.append(at(q)); D.append(np.array([math.cos(a), math.sin(a), 0])); off.append((math.radians(lim), t))
    return shell(f_front(), C, D, [np.array([0, 0, 1.0])] * len(C), off, cols=(0, 20, 38, 50), angle=35, patch='dtg')


@cached
def g_stay_guard():
    """Rubber noise guard on top of the right chain stay; ribs come from the patch 'stay'."""
    f = f_swing_side(True); c = catm([r[:3] for r in CS_R[1:6]], 24)[::-1]; s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; T_ = np.gradient(c, axis=0); T_ /= np.linalg.norm(T_, axis=1)[:, None]; lat = np.array([0, 0, 1.0]) - T_ * T_[:, 2:3]; lat /= np.linalg.norm(lat, axis=1)[:, None]; up = np.cross(lat, T_); up *= np.sign(up[:, 1:2])
    s_ -= .020; at = lambda q: [np.array([np.interp(q, s_, X[:, i]) for i in range(3)]) for X in (c, lat, up)]; Ls = .262; th = .0034
    st = [(0, 50, -.0012), (.0012, 56, th), (.006, 76, th), (.014, 96, th), *[(q, 108, th) for q in np.linspace(.040, Ls - .040, 8)], (Ls - .014, 96, th), (Ls - .006, 76, th), (Ls - .0012, 56, th), (Ls, 50, -.0012)]; rows = [at(q[0]) for q in st]
    return shell(f, [r[0] for r in rows], [r[2] for r in rows], [r[1] for r in rows], [(math.radians(q[1]), q[2]) for q in st], cols=(0, 24, 44, 64, 84), angle=40, patch='stay')


def g_flap():
    """Small mud flap on the bridge, bent forward over the shock."""
    th, r = BRG; b = arc(th, r); n = arc(th, 1) - A; t = np.array([-n[1], n[0]]); P_ = [b + n * .0040 + t * .0085, b + n * .0085 + t * .0150, b + n * .0165 + t * .0250, b + n * .0270 + t * .0330]; w = [.0262, .0262, .0250, .0200]; zz = np.array([-1, -.8, -.4, 0, .4, .8, 1.0])
    top = np.array([[(*p, k * z) for z in zz] for p, k in zip(P_, w)]); d = np.gradient(np.array(P_), axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; low = top - np.c_[-d[:, 1], d[:, 0], 0 * d[:, 0]][:, None] * .0016
    ring = lambda X: np.concatenate([X[0], X[1:, -1], X[-1, -2::-1], X[-2:0:-1, 0]]); return cat([grid(top, angle=50), grid(low, angle=50, flip=True), grid(np.stack([ring(top), ring(low)]), closed_v=True, angle=50)])


def g_flap_bolts(): th, r = BRG; b = arc(th, r); n = arc(th, 1) - A; t = np.array([-n[1], n[0]]); return cat([bolt((*(b + n * .0050 + t * .0110), z), (*(n * .55 + t * .84), 0), .0032, .0016, segs=8) for z in (-.018, .018)])


# ======================================================================================================================
# Livery
# ======================================================================================================================
LINE = np.array([(.5300, .4740), (.0200, .1080)])    # the one line of the front triangle: flat across the down tube, out over the bottom bracket
LINE_ARM = np.array([(.0400, .0300), (-.3000, .1728)])      # and of the swingarm, the other way: together they make a wide V
EDGE = .0040                                          # width of the thin line in the accent colour along it


def above(line, P):
    """Distance of points (..., 2 or 3) from a line, positive above it."""
    d = line[1] - line[0]; d = d / np.linalg.norm(d); d = -d if d[0] < 0 else d; return (P[..., 1] - line[0, 1]) * d[0] - (P[..., 0] - line[0, 0]) * d[1]


def slice_soup(X, g):
    """Cuts triangles (m,3,k; x y z first) along g = 0, g (m,3) -> (those above, those below). New points sit on the cut, so edges are as sharp as the picture allows."""
    g = np.where(np.abs(g) < 2e-5, 0, g); up, dn = (g >= 0).all(1), (g <= 0).all(1); hi, lo = [X[up]], [X[dn & ~up]]; m = ~(up | dn); X, g = X[m], g[m]
    if not len(X): return hi[0], lo[0]
    one = np.where((g > 0).sum(1) == 1, 1, -1); lone = np.argmax((np.sign(g) == one[:, None]) & (g != 0), 1); k = np.arange(len(X)); idx = [(lone + i) % 3 for i in range(3)]; a, b, c = (X[k, i] for i in idx); ga, gb, gc = (g[k, i][:, None] for i in idx)
    ab, ac = a + (b - a) * ga / (ga - gb), a + (c - a) * ga / (ga - gc); t1 = np.stack([a, ab, ac], 1); t2 = np.concatenate([np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)]); o = one > 0; oo = np.r_[o, o]
    hi += [t1[o], t2[~oo]]; lo += [t1[~o], t2[oo]]; return np.concatenate(hi), np.concatenate(lo)


def soup(g):
    C = np.ones((len(g.F), 3, 3)) if g.C is None else (g.C[g.F] if g.C.ndim == 2 else g.C); return np.concatenate([g.V[g.F], g.N, C], -1)


def unsoup(X, uv):
    n = X[..., 3:6]; n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12); V = X[..., :3].reshape(-1, 3); F = np.arange(len(V)).reshape(-1, 3); ar = face_normals(V, F)[1] > 1e-10
    return Geo(V, F[ar], n[ar], uv[ar], X[ar][..., 6:9])


MASK_N, SW = 512, 48                                  # frame mask: four plain swatches along the bottom, the mark of the head tube above them
BADGE = (.6200, .027)                                 # height of the mark along the steering axis, size


def livery(front, swing):
    """The frame wears one colour; below LINE it changes to the second one, with a thin line in the accent colour between them. Colours are cut into the mesh, only the
    mark on the head tube comes from the picture. The faces of the swingarm towards the wheel stay bare carbon. -> front, swing, carbon, mask"""
    sw = lambda k, m: np.broadcast_to(np.array([(k + .5) * SW / MASK_N, 1 - .5 * SW / MASK_N]), (m, 3, 2)).copy(); out = []
    X = soup(swing); s = np.where(X[..., 2].mean(1, keepdims=True) > 0, 1.0, -1.0); mid, hz = np.interp(X[..., 0], *ZM.T), np.interp(X[..., 0], *ZH.T); inner = (mid - hz * .42) - X[..., 2] * s; r_ = np.hypot(X[..., 0] - A[0], X[..., 1] - A[1])
    carb, body = slice_soup(X, inner)
    for Y, line in ((soup(front), LINE), (body, LINE_ARM)):
        def q(Z): v = above(line, Z); return np.where((Z[..., 0] < .060) & (Z[..., 1] < .160), -1.0, v) if line is LINE else v
        up, dn = slice_soup(Y, q(Y)); top, edge = slice_soup(up, q(up) - EDGE); out.append([(top, 0), (edge, 2), (dn, 1)])
    size = 330; h = .036; t0 = BADGE[0]; px = h / size * 1.5; M_ = np.zeros((MASK_N, MASK_N, 3), np.float32)
    for k in range(1, 4): M_[MASK_N - SW:, k * SW:(k + 1) * SW] = np.eye(3)[k - 1]
    gx, gy = np.meshgrid(((np.arange(size) + .5) / size - .5) * h, (.5 - (np.arange(size) + .5) / size) * h); m = np.zeros((size, size, 3)); over(m, 3, raster(bolt_mark(BADGE[1]), (), 2 / px)(gx, gy)); M_[8:8 + size, 8:8 + size] = m
    res = []
    for i, parts in enumerate(out):
        Xs, Us = [], []
        for Y, k in parts:
            uv = sw(k, len(Y))
            if i == 0 and k == 0:                                           # front of the head tube: seen from the front, up the steering axis
                pl = lambda Z: (.5 - Z[..., 2] / h, .5 - ((Z[..., :2] - S0) @ SU - t0) / h); front_ = ((Y[..., :2] - S0) @ SF).min(1) > .004; rest, X = [Y[~front_]], Y[front_]
                for c, sg in ((0, 1), (0, -1), (1, 1), (1, -1)): X, o = slice_soup(X, sg * (pl(X)[c] - .5) + .48); rest.append(o)
                Y = np.concatenate([X, *rest]); uv = sw(k, len(Y)); uv[:len(X)] = (np.stack(pl(X), -1) * size + 8) / MASK_N
            Xs.append(Y); Us.append(uv)
        res.append(unsoup(np.concatenate(Xs), np.concatenate(Us)))
    Z = [carb]; W = PATCH_C[:2]; x0, y0 = -.4600, -.0300                       # bare carbon: laid flat from the side, one repeat of the weave per tile
    for ax, o, hi_ in ((0, x0, 0.0), (1, y0, .27)):
        for c in np.arange(o + W[ax], hi_, W[ax]): nxt = []; [nxt.extend(slice_soup(Y, Y[..., ax] - c)) for Y in Z]; Z = [Y for Y in nxt if len(Y)]
    Xs, Us = [], []
    for Y in Z: c = Y[..., :2].mean((0, 1)); i, j = math.floor((c[0] - x0) / W[0]), math.floor((c[1] - y0) / W[1]); Xs.append(Y); Us.append(B.atlas_uv('carbon', np.clip((Y[..., 0] - x0) / W[0] - i, 0, 1), np.clip((Y[..., 1] - y0) / W[1] - j, 0, 1)))
    log(f"  livery: front {res[0].tris}, swingarm {res[1].tris}, bare carbon {sum(len(Y) for Y in Xs)} tris (before the tiles {len(carb)})"); return res[0], res[1], unsoup(np.concatenate(Xs), np.concatenate(Us)), M_


PATCH_C = (.2300, .2700, 1250)                        # one tile of twill, 23 by 27 repeats: half the length of the arm


def art_carbon():
    """Twill under a clear satin coat: 2.5 mm tows, two over, two under."""
    p = B.Art('carbon', '#1b1c1f', .36); T = .0025; n = p.X.shape[0]; i, j = np.floor(p.X / T), np.floor(p.Y / T); wp = np.mod(i + j, 4) < 2; a = np.where(wp, p.X, p.Y) / T % 1; along = np.where(wp, np.mod(p.Y / T + i, 4), np.mod(p.X / T + j + 2, 4)) / 2; e = np.clip(np.minimum(along % 1, 1 - along % 1) * 6, 0, 1)
    k = np.where(wp, 1.0, .46) * (.62 + .38 * np.sin(np.pi * a)) * (.8 + .2 * e); p.c = np.array(bkit.lin('#3a3d42'))[None, None] * k[..., None]; p.r = np.where(wp, .33, .40); p.z = .00004 * np.sin(np.pi * a) * e; return p


def parts_images():
    """The atlas of bike.py plus the tile of carbon."""
    box = B.ATLAS.pop('carbon')
    try: base, orm, nor, alpha = B.parts_images()
    finally: B.ATLAS['carbon'] = box
    p = art_carbon(); x, y, w, h = box; e = 4; q = lambda a: np.pad(a, ((e, e), (e, e)) + ((0, 0),) * (a.ndim - 2), mode='wrap'); s = slice(y - e, y + h + e), slice(x - e, x + w + e); gy, gx = np.gradient(p.z, p.px)
    base[s] = q(np.clip(p.c, 0, 1)); orm[s] = q(np.stack([np.ones_like(p.r), p.r, p.m], -1)); nor[s] = q(np.stack([.5 - .5 * gx, .5 + .5 * gy, np.ones_like(gx)], -1)); return base, orm, nor, alpha


# ======================================================================================================================
# Assembly
# ======================================================================================================================
def p_frame():
    yield 'Frame', 'PAINT_Frame', g_front()
    yield 'Frame', 'Metal', g_frame_metal()
    yield 'Frame', 'PAINT_Accent', g_frame_accent()
    yield 'Frame', 'Black', g_frame_black().tint(B.BLK)
    yield 'Frame', 'Satin', g_chips().tint('#2b2c2f')


def p_swing():
    yield 'Swingarm', 'PAINT_Frame', g_swing()
    yield 'Swingarm', 'Satin', B.g_dropouts().tint(B.BLK)
    yield 'Swingarm', 'Metal', cat([B.g_dropout_bolts(), g_arm_metal(), g_flap_bolts()])


def p_linkage():
    yield 'Link', 'Satin', g_link().tint('#25262a')
    yield 'Link', 'Metal', g_link_metal()
    yield 'Rocker', 'Satin', g_rocker().tint('#25262a')
    yield 'Rocker', 'Metal', g_rocker_metal()


def p_shock():
    head, dark, can, acc = B.g_shock_head, B.g_shock_dark, B.d_can, B.g_shock_accent; B.g_shock_head = g_shock_head; B.g_shock_dark = lambda: shift_can(dark()); B.d_can = lambda: shift_can(can()); B.g_shock_accent = lambda: shift_can(acc())
    try: yield from list(B.PARTS['shock']())
    finally: B.g_shock_head, B.g_shock_dark, B.d_can, B.g_shock_accent = head, dark, can, acc


def p_drive():
    for n, m, g in B.PARTS['drivetrain']():
        if n != 'Idler' and g.tris: yield n, m, g


def p_guards():
    yield 'Frame', 'Rubber', cat([g_dt_guard(), g_shuttle(), g_ports().tint('#242527')])
    yield 'Swingarm', 'Rubber', cat([g_stay_guard(), g_flap().tint('#26272a')])


PARTS = {**B.PARTS, 'frame': p_frame, 'swingarm': p_swing, 'linkage': p_linkage, 'shock': p_shock, 'drivetrain': p_drive, 'guards': p_guards}


def assemble(names):
    bucket = {}
    for n in names:
        for node, mat_, g in PARTS[n]():
            if mat_ in B.FIN: g, mat_ = B.on_finish(g, mat_), 'Parts'
            bucket.setdefault((node, mat_), []).append(g)
    return {k: cat(v) for k, v in bucket.items()}


def check(bucket):
    """Do parts cut into each other anywhere in the travel? Overlapping triangles away from the pivots and the air between tyre, frame and saddle, in mm."""
    from mathutils import Vector
    g = lambda *n: cat([Geo(v.V, v.F, np.zeros((len(v.F), 3, 3))) for k, v in bucket.items() if k[0] in n]); G = {'frame': g('Frame'), 'crank': g('Crank'), 'arm': g('Swingarm'), 'wheel': g('RearWheel'), 'link': g('Link'), 'rocker': g('Rocker'), 'shock': g('ShockBody'), 'shaft': g('ShockShaft')}
    pairs = [('frame', 'arm'), ('frame', 'wheel'), ('frame', 'link'), ('frame', 'rocker'), ('frame', 'shock'), ('frame', 'shaft'), ('arm', 'wheel'), ('arm', 'link'), ('arm', 'rocker'), ('arm', 'shock'), ('arm', 'shaft'), ('link', 'shock'), ('link', 'wheel'), ('link', 'shaft'), ('rocker', 'shock'), ('rocker', 'wheel'), ('crank', 'arm'), ('crank', 'link'), ('shock', 'wheel')]
    for t in (0, .05, .10, .15, .20):
        q = kin(t); mv = {'arm': (L2, q['l'], q['th']), 'wheel': (L2, q['l'], q['th']), 'link': (L1, L1, q['a']), 'rocker': (U1, U1, q['up']), 'shock': (M, M, q['sh']), 'shaft': (K, q['k'], q['sh'])}; now, tree = {}, {}
        for n, x in G.items(): o, p, a = mv.get(n, (L1, L1, 0)); now[n] = Geo(x.V.copy(), x.F).rz(a, o).move((*(p - o), 0)); tree[n] = B.bvh_of([now[n]])
        piv = np.array([L1, U1, M, q['l'], q['u'], q['k']]); out = []
        for a, b in pairs:
            i = np.array([x[0] for x in tree[a].overlap(tree[b])], int)
            if not len(i): continue
            c = now[a].V[now[a].F[np.unique(i)]].mean(1); c = c[np.linalg.norm(c[:, None, :2] - piv, axis=2).min(1) > .0215]
            if len(c): out.append(f'{a}/{b} {len(c)} at {np.round(c.mean(0) * 1000).astype(int).tolist()}')
        w = now['wheel']; near = lambda n: 1000 * min(tree[n].find_nearest(Vector(v))[3] for v in w.V[(np.hypot(w.V[:, 0] - q['ax'][0], w.V[:, 1] - q['ax'][1]) > .34)][::2].tolist())
        print(f'{t * 1000:4.0f} mm: tyre to frame and saddle {near("frame"):.1f}, to swingarm {near("arm"):.1f}, to lower link {near("link"):.1f} |', '; '.join(out) or 'nothing touches')
    for t in (.10, .15, .18, .20):                                          # fork: tyre, crown and fender against the frame
        tr = B.bvh_of([G['frame']]); f = g('ForkLower', 'FrontWheel'); f.move((*(SU * t), 0)); i = np.array([x[1] for x in tr.overlap(B.bvh_of([f]))], int); near = min(tr.find_nearest(Vector(v))[3] for v in f.V[(f.V[:, 0] < .62) & (np.abs(f.V[:, 2]) < .05)].tolist())
        print(f'{t * 1000:4.0f} mm at the fork: {near * 1000:.1f} mm to the frame,', f'{len(np.unique(i))} overlap at {np.round(f.V[f.F[np.unique(i)]].mean((0, 1)) * 1000).astype(int).tolist()}' if len(i) else 'nothing touches')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default=','.join(PARTS)); ap.add_argument('--out', default='assets/models/bike_v.glb'); ap.add_argument('--warm', type=float, default=0); ap.add_argument('--fast', action='store_true'); ap.add_argument('--kin', action='store_true'); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    bkit.reset(); adopt()
    if a.kin: return kin_table()
    if a.warm: B.DEADLINE[0] = a.warm
    f = f_front()                                                           # the hoses end on the surface of this frame
    for h, (x, y, _, c), s in (('hose0', PORTS[0], 1), ('hose1', PORTS[1], 1)): r = B.HOSES[h]; r[3][3] = np.array([x, y, port_z(f, x, y, s) + s * .0010]); r[3][2] = np.array([c[0], c[1], s * c[2]])
    B.RIG['hoses'] = [{'a': q, 'b': w, 'r': r, 'p': [[round(float(v), 5) for v in e] for e in p]} for q, w, r, p in B.HOSES.values()]
    try:
        bucket = assemble(a.parts.split(','))
        if a.check: return check(bucket)
        if not a.fast: bucket = B.finish(bucket)
    except B.OutOfTime as e: log('cache not complete yet, next:', e); return
    if a.warm: log('cache warm'); return
    tmp = os.path.join(B.CACHE, 'tex_v'); os.makedirs(tmp, exist_ok=True); tex = {}; f = lambda n: os.path.join(tmp, n + '.webp'); BC = 'baseColorTexture'; kf = [('Frame', 'PAINT_Frame'), ('Swingarm', 'PAINT_Frame')]
    if all(k in bucket for k in kf): bucket[kf[0]], bucket[kf[1]], c, M_ = livery(*(bucket[k] for k in kf)); k = ('Swingarm', 'Parts'); b = bucket[k]; bucket[k] = cat([unsoup(soup(b), b.UV), c]); tex['PAINT_Frame'] = {BC: B.save_mask(M_, f('PAINT_Frame'))}
    k = ('ForkLower', 'PAINT_Fork')
    if k in bucket: _, M_ = B.fork_paint([bucket[k]]); tex['PAINT_Fork'] = {BC: B.save_mask(M_, f('PAINT_Fork'))}
    if any(k[1] == 'PAINT_Rim' for k in bucket): tex['PAINT_Rim'] = {BC: B.save_mask(B.rim_mask(), f('PAINT_Rim'))}
    base, orm, nor, alpha = parts_images(); tex['Parts'] = tex['Rotor'] = {BC: B.save_color(base, f('Parts'), 92, alpha), 'metallicRoughnessTexture': B.save_mask(orm, f('Parts_orm')), 'normalTexture': B.save_mask(nor, f('Parts_normal'))}
    if any(k[1] == 'Plate' for k in bucket):
        from PIL import Image
        Image.fromarray(np.round(B.plate_image() * 255).astype(np.uint8), 'RGBA').save(f('Plate'), lossless=True, quality=100, method=6, exact=True); tex['Plate'] = {BC: f('Plate')}
    for k in sorted(bucket): print('   ', k, bucket[k].tris)
    B.write_glb(a.out, bucket, tex, B.chain_instances() if 'drivetrain' in a.parts else None); print('    textures KB:', {os.path.basename(v)[:-5]: os.path.getsize(v) // 1024 for t in tex.values() for v in t.values()})


if __name__ == '__main__': main()
