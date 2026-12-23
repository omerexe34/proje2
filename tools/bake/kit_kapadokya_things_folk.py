"""Kit "kapadokya_things", part 6: people who ride in the balloons, look at them and fill them. Bodies, falling clothes, heads and hands come from the
spectators (kit_crowd_*.py), every person is an invented one; here stands who they are, and how they get into the picture of a balloon:

    folk(b, 'wave', x, y, z, rot, coat='#b8322a', tris=240, cut=.75)      # adds a person to the model b, without what is lower than `cut` metres
    guests(…)                                                             # the group beside the trail, baked like the spectators"""
import hashlib
import math
import os
import re
import numpy as np
import kit_crowd_bake as KB
import kit_crowd_people as KP
import kit_street_parts as P
from kit_crowd_body import F32, V, box, capsule, nrm, smax, smin, step
from kit_crowd_body import Build
from kit_crowd_cast import BLACK, BROWN, WOMAN, cardigan, film, hang, hip, hoodie, jacket, jeans, pose, pullover, rail, slacks, snk, under, up, wave_
from kit_crowd_head import Face
from look import lin
from noise import fbm
from surf import Mat
from trace import Scene


# ==================================================================================================== things they carry
class Guest(KP.Person):
    def _onskin(s, P_, ease=.040):
        P_ = np.array(P_, float)
        for _ in range(8): e = .004; d = s.fl.upper(np.asarray(P_, F32)); g = np.stack([s.fl.upper(np.asarray(P_ + V(*(e * (np.arange(3) == i))), F32)) - d for i in range(3)], 1); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9; P_ = P_ + g * (ease - d)[:, None] * .8
        return P_

    def prop_pack(s, color='#2f5a63', trim='#d9a02f', ease=.045):
        """Rucksack with a pocket, a lid and two straps."""
        k = s.k; J, R = s.J['chest'], s.M['chest'][:3, :3]; loc = lambda Q: (np.asarray(Q, F32) - J.astype(F32)) @ R.astype(F32) / k; c0, c1 = lin(color), lin(trim); x0 = -.150 - ease * .5
        def f(Q): q = loc(Q); w = .010 * np.sin(q[:, 2] * 38 + 3 * q[:, 1]) * (q[:, 2] < .12); a = box(q, V(x0 - .075, 0, -.020), V(.072, .142, .212), .055); d = smin(a, box(q, V(x0 - .150, 0, -.105), V(.030, .112, .105), .028), .010); d = smin(d, box(q, V(x0 - .085, 0, .205), V(.075, .128, .030), .028), .012); return (d + w * .25) * k
        def col(Q, X, N): q = np.asarray(Q, F32); g = fbm(q, 16, 3, .55, 3); fi = fbm(q, 90, 2, .5, 5); c = np.tile(c0, (len(q), 1)); lid = q[:, 2] > .168; c = np.where(lid[:, None], c0 * .62, c); z = np.abs(q[:, 2] - .165) < .005; zp = (np.abs(q[:, 2] + .030) < .004) & (q[:, 0] < x0 - .150); c = np.where((z | zp)[:, None], c1, c); st = (np.abs(np.abs(q[:, 1]) - .085) < .010) & (q[:, 0] < x0 - .10); c = np.where(st[:, None], c0 * .45, c); return np.clip(c * (.74 + .40 * g + .12 * fi)[:, None], .004, .85), .003 * (g - .5), np.full(len(q), .8, F32)
        o = J + R @ V(x0 - .08, 0, 0) * k; from kit_crowd_body import mesh; A, T = mesh(f, o - .42, o + .42, .008); s.add('pack', A, T, loc(A), col, 120, dens=1.0)
        for m in (1, -1):
            L = np.array([(-.150, .078 * m, .165), (-.080, .086 * m, .225), (.015, .098 * m, .215), (.085, .108 * m, .120), (.110, .124 * m, .010), (.060, .160 * m, -.085), (-.060, .165 * m, -.150), (-.165, .115 * m, -.190)]); p = J + (L * k) @ R.T; p[1:-1] = s._onskin(p[1:-1], ease); p = np.stack([np.interp(np.linspace(0, len(p) - 1, 29), np.arange(len(p)), p[:, i]) for i in range(3)], 1); p[2:-2] = (p[:-4] + p[1:-3] + p[2:-2] + p[3:-1] + p[4:]) / 5; ps = p.astype(F32)
            fs = lambda Q: smax(near(Q, ps)[0] - .024 * k, np.abs(s.fl.upper(np.asarray(Q, F32)) - ease * k) - .0070, .003); cs = lambda Q, X, N: (np.where((near(Q, ps)[0] > .017)[:, None], c1 * .7, c0 * .55).astype(F32), np.zeros(len(Q), F32), np.full(len(Q), .85, F32)); s.solid('strap', fs, ps.min(0) - .05, ps.max(0) + .05, cs, 34, h=.0060, dens=.8)

    def prop_camera(s, color='#17181b'):
        """Camera held with both hands in front of the face."""
        a, b = s._hand_place('R', .070, -.040)[0], s._hand_place('L', .070, -.040)[0]; c = (a + b) / 2 + V(0, 0, .012); fw = nrm(V(*s.d.get('aim', (1, 0, 0)))); sd = nrm(np.cross(V(0, 0, 1), fw)); u = np.cross(fw, sd); R = np.stack([fw, sd, u], 1); loc = lambda Q: (np.asarray(Q, F32) - c.astype(F32)) @ R.astype(F32); c0 = lin(color)
        def f(Q): q = loc(Q); d = smin(box(q, V(0, 0, 0), V(.030, .068, .043), .010), box(q, V(0, 0, .048), V(.022, .024, .014), .006), .006); return smin(d, capsule(q, (.03, 0, -.004), (.092, 0, -.004), .034), .004)
        def col(Q, X, N): q = np.asarray(Q, F32); r = np.hypot(q[:, 1], q[:, 2] + .004); c_ = np.tile(c0, (len(q), 1)); front = q[:, 0] > .118; c_ = np.where((front & (r < .026))[:, None], np.array([.02, .03, .07], F32), c_); c_ = np.where((front & (r < .010))[:, None], np.array([.18, .24, .34], F32), c_); ring = (np.abs(q[:, 0] - .070) < .004) & (r > .028); c_ = np.where(ring[:, None], lin('#8f2a22'), c_); return c_, 0 * r, np.full(len(q), .35, F32)
        from kit_crowd_body import mesh; A, T = mesh(f, c - .16, c + .16, .0045); s.add('camera', A, T, loc(A), col, 90, arm=(np.full(len(A), -1), np.ones(len(A))), dens=1.3)


def near(Q, pts): from rider_a_sdf import nearest_on_polyline; return nearest_on_polyline(np.asarray(Q, F32), pts, False)


# ==================================================================================================== who they are
def point(x=.46, y=.06, z=.26): return dict(to=(x, y, z), pole=(-.3, .8, -.8), x=(1, .02, .50), z=(-.5, .15, 1), wave=.05, rest=60)
def lever(x=.16, y=-.04, z=.48): return dict(to=(x, y, z), pole=(-.1, 1, -.3), x=(.1, -.35, 1), z=(-.9, .4, .1), wave=.1, rest=70)
def pull(x=.34, y=-.02, z=.36): return dict(to=(x, y, z), pole=(-.4, .9, -.6), x=(.62, -.10, .80), z=(-.75, .25, .6), wave=.06, rest=64)
def sky(x=.31, z=.26, s=1): return dict(to=(x, -.10 if s else -.075, z if s else z - .05), pole=(-.05, .8, -1), x=(.12, -.25, 1), z=(.80, .75, .30), wave=.05, rest=52)
def high(t, *neck): return dict(t, cut=dict(t['cut'], neck=neck))                 # the same garment with another neckline: people who look up show their throat
AT_RAIL = dict(hips=(-.10, 0, .004, 0, 12, 0), footL=(.02, .11, 8), footR=(-.06, .12, 14))


def who(key, coat, hat='', hat2='#efe6cf', legs='#33415a', skin='#c79772', hair='#2a1c14'):
    """Description of a person; colours can be chosen, so the same body can stand in several baskets."""
    return dict(
        wave=lambda: dict(tris=dict(hand=230), build=Build(height=1.69, **WOMAN), face=Face(woman=1, skin=skin, hair=hair, style='long', hat='beanie' if hat else '', hatc=(hat or coat, hat2), smile=1, open=.7, seed=71), fingers=dict(L='relax', R='flat'), pose=pose('close', rail(.36, -.03, -.24), wave_(.12, .24, .43), (-2, -4, 3), (-5, -8, -3)), wear=[jacket(coat, '', 'puffer', slim=1, raised=True, hem=-.02)]),
        film=lambda: dict(build=Build(height=1.79, muscle=.85), face=Face(skin=skin, hair=hair if hair != '#2a1c14' else '#4a3222', style='side', beard=.6, smile=.7, open=.1, seed=73), fingers=dict(L='phone', R='phone'), pose=pose('l', film(.36, .07, 0), film(.36, .07, 1), (-1, -3, 0), (3, 0, 2)), wear=[hoodie(coat, slim=0, raised=False)], props=[('phone', 'R')]),
        pilot=lambda: dict(tris=dict(hand=230), build=Build(height=1.80, muscle=1.0, fat=.1), face=Face(skin=skin, hair=hair, style='short', moust=1, beard=.35, hat='cap', hatc=(hat or '#22324f', hat2), smile=.7, open=.1, age=.35, seed=75), fingers=dict(L='relax', R='fist'), pose=pose('r', rail(.32, -.02, -.25), lever(), (-2, 3, 2), (-13, -4, 2)), wear=[jacket(coat, hat2, 'shell', raised=True, hem=-.03)]),
        lean=lambda: dict(build=Build(height=1.66, **WOMAN), face=Face(woman=1, skin=skin, hair=hair, style='long', smile=1, open=.3, seed=77), fingers=dict(L='relax', R='relax'), pose=dict(AT_RAIL, spine=(10, 0, 0), head=(-20, 10, 4), armL=rail(.38, -.07, -.20), armR=rail(.40, -.05, -.19)), wear=[pullover(coat, 'cable', slim=1)]),
        point=lambda: dict(build=Build(height=1.75, fat=.35, muscle=.7), face=Face(age=.8, skin=skin, hair='#b9b3a8', style='short', hat='flatcap', hatc=(hat or '#5c5348', '#8d7f6a'), moust=1, open=.4, smile=.8, seed=79), fingers=dict(L='relax', R='point'), pose=pose('r', rail(.34, -.03, -.23), point(.47, .04, .20), (-1, 5, 0), (-6, 8, 0)), wear=[jacket(coat, '', 'shell', hem=-.05)]),
        cheer=lambda: dict(tris=dict(hand=170), build=Build(height=1.77, muscle=.8), face=Face(skin=skin, hair=hair, style='side', open=.95, smile=.9, seed=81), fingers=dict(L='flat', R='fist'), pose=pose('l', up(.14, .16, .47), up(.10, .20, .45), (-5, -4, 4), (-8, 5, 3), 76), wear=[pullover(coat, 'jacquard', hat2, raised=True)]),
        look_a=lambda: dict(build=Build(height=1.68, **WOMAN), face=Face(woman=1, skin=skin, hair=hair, style='pony', hat='beanie', hatc=(hat or '#d9a02f', hat2), smile=1, open=.35, seed=83), hop=.10, sway=.05, fingers=dict(L='phone', R='phone'), aim=(1, 0, .55), pose=pose('l', sky(.31, .27, 0), sky(.31, .27, 1), (-5, 0, 2), (-17, 0, 2), 58), wear=[jeans(legs, .5, slim=1), jacket(coat, '', 'puffer', slim=1, raised=True, hem=-.05)], shoes=snk('#d2ccc0', '#8a4a2b'), props=[('phone', 'R'), ('pack', '#2f5a63', '#d9a02f', .058)]),
        look_b=lambda: dict(build=Build(height=1.82, muscle=.9, fat=.15), face=Face(skin=skin, hair=hair, style='short', beard=.9, smile=.6, open=0, age=.3, seed=85), hop=.06, sway=.04, fingers=dict(L='bell', R='bell') if False else dict(L='relax', R='relax'), aim=(1, 0, .42), pose=pose('step', dict(film(.255, .165, 1), y=0, to=(.255, -.085, .165)), dict(film(.255, .165, 1), to=(.255, -.085, .165)), (-4, 0, 0), (-15, 0, 0), 50), wear=[slacks(legs), jacket(coat, hat2, 'shell', raised=True, hem=-.10)], shoes=BROWN, props=[('camera',)]),
        look_c=lambda: dict(build=Build(height=1.65, **{**WOMAN, 'waist': .94}), face=Face(woman=1, skin=skin, hair=hair, style='long', smile=1, open=.8, seed=87), hop=.12, sway=.06, fingers=dict(L='relax', R='point'), pose=pose('r', hip(), point(.40, .10, .36), (-3, 6, 2), (-15, 8, 3)), wear=[jeans(legs, .4, slim=.8), high(under("#3d5a73"), .552, .20, .074, .070), cardigan(coat, "jacquard", hat2, slim=1, hem=-.20)], shoes=dict(kind='leather', a='#6b3f28')),
        hold_a=lambda: dict(build=Build(height=1.80, muscle=1.0), face=Face(skin=skin, hair=hair, style='short', beard=.7, hat='beanie', hatc=(hat or '#d9a02f', hat2), smile=.5, open=.2, seed=89), hop=.0, sway=.04, fingers=dict(L='fist', R='fist'), pose=pose('step', pull(.36, .04, .34), pull(.36, .04, .38), (-7, 0, 0), (-10, 0, 0), 62), wear=[jeans(legs, .35), hoodie(coat, raised=True)], shoes=BLACK),
        hold_b=lambda: dict(build=Build(height=1.74, muscle=.95, fat=.2), face=Face(skin=skin, hair=hair, style='short', moust=1, hat='cap', hatc=(hat or '#2c5f8a', hat2), smile=.6, open=.3, age=.4, seed=91), hop=.0, sway=.04, fingers=dict(L='fist', R='fist'), pose=pose('wide', pull(.38, .10, .22), pull(.36, .02, .40), (-9, 6, 0), (-6, 4, 0), 60), wear=[slacks(legs), jacket(coat, hat2, 'shell', raised=True, hem=-.06)], shoes=BROWN),
        fan=lambda: dict(build=Build(height=1.77, muscle=.9, fat=.1), face=Face(skin=skin, hair=hair, style='side', beard=.4, smile=.6, open=.1, seed=93), hop=.0, sway=.02, fingers=dict(L='fist', R='fist'), pose=pose('step', rail(.40, -.02, -.36), rail(.40, -.02, -.36), (12, 0, 0), (-8, 0, 0)), wear=[jeans(legs, .3), pullover(coat, 'rib')], shoes=BLACK),
    )[key]()


SEED = dict(wave=3, film=4, pilot=5, lean=6, point=7, cheer=8, look_a=9, look_b=10, look_c=11, hold_a=12, hold_b=13, fan=14)


# ==================================================================================================== into a model that is baked with its own picture
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tmp', 'harita', 'k2', 'cache', 'folk')
STATE = 1                                                                       # raise it when somebody has changed: the finished people are kept on disk


def above(parts, z):
    """The parts of a person without everything that lies lower than z."""
    o = []
    for p in parts:
        t = p.T[(p.V[p.T][:, :, 2] > z).any(1)]
        if len(t) < 4: continue
        u, i = np.unique(t, return_inverse=True); o.append(KB.Part(p.name, p.V[u], i.reshape(-1, 3), {a: b[u] for a, b in p.Q.items()} if isinstance(p.Q, dict) else p.Q[u], p.colour, max(12, int(p.tris * min(1, .25 + len(t) / len(p.T)))), None if p.keep is None else np.broadcast_to(np.asarray(p.keep, float), len(p.V))[u], None if p.move is None else p.move[u], p.avg, p.dens, p.flat, p.soft))
    return o


def figure(key, tris, cut=None, **colours):
    """A finished person: the light mesh (v, t, part of every face) and the fine surface with colour, relief, gloss and own light at its points."""
    f = os.path.join(CACHE, key + '_' + hashlib.sha1(re.sub(' at 0x[0-9a-f]+', '', repr((STATE, who(key, **colours), tris, cut))).encode()).hexdigest()[:14] + '.npz')
    if not os.path.exists(f):
        p = Guest(who(key, **colours), seed=SEED[key]); parts = p.parts if cut is None else above(p.parts, cut); m = KB.person_mesh(key, parts, tris); V_, T, N, C_, X, own, o = [], [], [], [], [], [], 0
        for i, q in enumerate(parts): n = KB.vn(q.V, q.T); r = q.colour(q.Q, q.V, n); k = len(q.V); V_.append(q.V); T.append(q.T + o); N.append(n); C_.append(np.broadcast_to(r[0], (k, 3))); X.append(np.column_stack([np.broadcast_to(r[1], k), np.broadcast_to(r[2], k), np.maximum(np.broadcast_to(r[3], k), 0) if len(r) > 3 else np.zeros(k)])); own.append(np.full(len(q.T), i)); o += k
        os.makedirs(CACHE, exist_ok=True); np.savez(f + '.part.npz', v=m.V.astype(np.float32), t=m.tri.astype(np.int32), r=m.rnd.astype(np.int16), V=np.concatenate(V_).astype(np.float32), T=np.concatenate(T).astype(np.int32), N=np.concatenate(N).astype(np.float16), C=np.concatenate(C_).astype(np.float16), X=np.concatenate(X).astype(np.float32), own=np.concatenate(own).astype(np.int16)); os.replace(f + '.part.npz', f)
    return dict(np.load(f))


def lookup(name, F, M, avg, dens=1.7):
    """Material of a light mesh: colour and relief of the fine surface that it stands for. M: where the person stands in the model."""
    f_ = object.__new__(KB.Fine); f_.V, f_.T, f_.own, f_.N = F['V'], F['T'], F['own'].astype(int), F['N'].astype(np.float32); f_.look_up = f_.scene = Scene(f_.V, f_.T, np.zeros((len(f_.T), 3))); C_, X_ = F['C'].astype(np.float32), F['X']; I = np.linalg.inv(M).astype(np.float32); top = int(f_.own.max())
    def f(q):
        X0 = q.P @ I[:3, :3].T + I[:3, 3]; N = q.N @ I[:3, :3].T; G = q.NG @ I[:3, :3].T; tri, b = f_.find(X0, N, G, np.clip(np.round(q.rnd * 64).astype(int), 0, top)); t = f_.T[tri]; at = lambda a: np.einsum('ij,ij...->i...', b, a[t]); X = at(f_.V); e = at(X_); d = np.clip(((X - X0) * N).sum(1), -.03, .03); c = at(C_); return dict(c=c, h=(e[:, 0] + d).astype(np.float32), rough=e[:, 1], emit=c * e[:, 2:3])
    x = Mat(name, f, avg=avg, rough=.8, spec=.25); x.dens = dens; return x


def folk(b, key, x=0, y=0, z=0, rot=0, tris=240, cut=None, dens=1.7, scale=1.0, **colours):
    """Adds a person to the model b (looks along −y before it is turned)."""
    F = figure(key, tris, cut, **colours); b._folk = getattr(b, '_folk', 0) + 1
    with b.at(x=x, y=y, z=z, rot=rot, scale=scale):
        w = lookup(f'folk{b._folk}_{key}', F, b.M.copy(), np.asarray(lin(colours['coat'])) * .8, dens); sid = b._sid(); v = F['v'].astype(float)
        for t, r in zip(F['t'], F['r']): b.face(v[t], w, None, r / 64, False, sid)


# ==================================================================================================== the group beside the trail
GROUP = (('look_a', (-.78, .10), -16, dict(coat='#b5472c', hat='#efe6cf', hat2='#2c5f8a', legs='#3a4d6b', skin='#d4a585', hair='#5a2f1b')),
         ('look_b', (.06, .34), 6, dict(coat='#2f5f6b', hat2='#d9a02f', legs='#6a5a48', skin='#c08e69', hair='#2b1b12')),
         ('look_c', (.84, -.02), 24, dict(coat='#e0d3b4', hat2='#8d3b45', legs='#2c3a52', skin='#cc9a78', hair='#1f1410')))


def closed_mesh(name, parts, budget, extras=None, near=.11, tuck=.012, passes=5):
    """Like kit_crowd_bake.person_mesh, for people who stand close to the trail: what lies below a hem or a cuff reaches further in (`near`), and every
    triangle that touches a visible one stays. So no gap opens between jacket and trousers or between sleeve and hand."""
    KB.cull(parts, near, tuck); give = budget
    for _ in range(passes):
        L = KB.lighten(parts, give); m = KB._join(name, L); vis = KB.visibility(m, KB._cams(m), step=.012); sv = np.zeros(len(m.V), bool); sv[m.tri[vis > 0]] = True; vis = np.where((vis <= 0) & sv[m.tri].any(1), .02, vis); n = int((vis > 0).sum())
        if budget * .97 <= n <= budget: break
        give = give * budget / max(n, 1) * (.995 if n > budget else 1.0)
    from scipy.spatial import cKDTree
    m.keep(vis > 0); m.vis = vis[vis > 0]; m.extras = dict(extras or {}); mv = np.zeros((len(m.V), 3), np.float32); o = 0
    for v, t, i in L:
        if parts[i].move is not None: _, j = cKDTree(parts[i].V).query(v); mv[o:o + len(v)] = parts[i].move[j]
        o += len(v)
    m.anim = mv if mv.any() else None; m.parts = parts; return m


def guests(draft=False):
    """Three visitors in the cold of the morning who look up at the balloons."""
    P_ = []
    for key, at, yaw, kw in GROUP: P_ += Guest(who(key, **kw), seed=SEED[key], at=at, yaw=yaw).parts
    return closed_mesh('sightseer_group', P_, 3600, dict(kind='crowd', people=3))


def bake_guests(names, look, w, h, sun, sky): m = guests(); print('people', len(m.tri), flush=True); out, _ = KB.bake_people([m], look, w, h, n_sun=max(4, sun), n_sky=max(10, int(sky * 1.5))); return out


SETS = {'people': bake_guests}


if __name__ == '__main__':                                                     # prepares everybody who rides in a balloon (tmp/harita/k2/cache/folk)
    import sys, time
    import kit_kapadokya_things_balloon as BA
    for q in sorted({(w, (BA.CREW_TRIS + (30 if w in ('wave', 'cheer') else 0)), tuple(sorted(kw.items()))) for l in BA.RIDE.values() for w, _, kw in l}): t = time.time(); F = figure(q[0], q[1], .72, **dict(q[2])); print(q[0], len(F['t']), 'of', len(F['T']), f'{time.time() - t:.0f} s', flush=True)
