"""Rider generator A, part 17: the cast. Who the four riders are, and what only some of them have: bare or covered forearms,
socks, faces, beard and hair, Defne's braid and knee guards, and the helmets and goggles taken over from assets/models/gear_head.glb.

Everything that is not recolourable goes into one mesh with one texture ("M_Body"), so a rider stays at nine draw calls or fewer.
"""
import io, json, math, os, struct
import numpy as np
from rider_a_spec import *
from rider_a_sdf import *

CAST = dict(
    kaan=Rider(),
    defne=Rider(name='defne', seed=21, height=1.70, shoulder=.90, hip=1.06, chest=.90, waist=.84, muscle=.90, bust=.85, glute=1.07, limb=.89, hand=.92, foot=.93, relief=1.5, number='34',
                top=dict(kind='mountain_jersey', sleeve=.46, ease=.062, hem=.070, collar=.018, cuff=0, srows=16, spinepad=0), bottom=dict(kind='shorts', leg=.455, ease=.095, cuff=0, rows=(8, 21)),
                helmet='hafif', goggles='hafif', pads=True, braid=.45, arms='base', hair=(62, 38, 26)),
    baran=Rider(name='baran', seed=33, height=1.90, shoulder=1.10, hip=1.06, chest=1.09, waist=1.10, muscle=1.35, fat=.70, glute=1.04, limb=1.10, hand=1.10, foot=1.06, relief=1.55, number='53',
                top=dict(kind='flannel', sleeve=.60, ease=.070, hem=.115, collar=.022, cuff=0, srows=20, spinepad=0, roll=(.0012, .0085, .0095, .0060), flap=(.0100, .0085, .0095, .0115), flap_up=(0, 0, .002, .004)),
                bottom=dict(kind='canvas', leg=1.0, ease=.066, cuff=0, gap=.060, kneepad=.7, roll=(.0012, .0075, .0085, .0060)),
                helmet='enduro', goggles='retro', arms='skin', face='beard', skin=(205, 154, 124), hair=(60, 36, 22)),
    deniz=Rider(name='deniz', seed=45, height=1.66, shoulder=.91, hip=.92, chest=.88, waist=.88, muscle=.62, glute=.94, limb=.83, hand=.94, foot=1.0, relief=1.5, number='16',
                top=dict(kind='tee', sleeve=.44, ease=.105, hem=.135, collar=.016, cuff=0, srows=16, spinepad=0), bottom=dict(kind='jeans', leg=1.0, ease=.034, cuff=.022, gap=.050),
                helmet='pist', goggles='kalkan', arms='skin', face='gaiter', skin=(188, 134, 100), hair=(40, 28, 22)),
)
srgb = lambda *c: np.array(c, float) / 255


# ---- bones of the braid -------------------------------------------------------------------------------------------------------
TAIL_AT = (.045, .150, .250, .340)
def braid_path(r, J, b=None):
    """Centre line of the braid in the rest pose: out from under the helmet, then down the back. (points, arc length)"""
    from rider_a_body import Body; from rider_a_garment import ray_hit
    b = b or Body(r, J, joints(r)[2]); s = b.s; o = empties(r, J, joints(r)[2])['headCenter'][1]; z0 = o[2] - .062; P = []
    for q in np.linspace(0, 1, 40):
        z = z0 - q * (r.braid + .03); c = V(-.01, 0, z); hit = ray_hit(lambda P_: b.trunk(np.array(P_, F32)), c[None], V(-1, 0, 0)[None], .22)[0, 0]; P.append((hit, 0, z))
    P = np.array(P); top = P[:, 2] - J['neck'][2]; clear = .026 + .020 * step(.02, -.10, top); x = P[:, 0] - clear; x0 = o[0] - .098; k = step(0, .30, np.linspace(0, 1, 40)); x = np.minimum(x0 * (1 - k) + x * k, x)
    x = np.convolve(np.pad(x, 4, mode='edge'), np.ones(9) / 9, 'valid'); P[:, 0] = x; d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); return P, d


def extra_bones(r, J):
    """The braid hangs on the chest, not on the head: with the head up and the back down it would otherwise be driven through the jersey."""
    if not r.braid: return [], {}, {}
    P, d = braid_path(r, J); n = [f'tail{i + 1}' for i in range(4)]; return n, {n[0]: 'chest', **{n[i]: n[i - 1] for i in range(1, 4)}}, {n[i]: np.array([np.interp(t, d, P[:, k]) for k in range(3)]) for i, t in enumerate(TAIL_AT)}


# ---- helmet and goggles from the shared kit ----------------------------------------------------------------------------------------
class Kit:
    def __init__(self, path):
        f = open(path, 'rb'); f.read(12); n, _ = struct.unpack('<II', f.read(8)); self.j = json.loads(f.read(n)); f.read(8); self.b = f.read(); self.nodes = {q['name']: q for q in self.j['nodes'] if 'mesh' in q}
    def acc(self, i):
        a = self.j['accessors'][i]; v = self.j['bufferViews'][a['bufferView']]; t = {5126: 'f4', 5125: 'u4', 5123: 'u2', 5121: 'u1'}[a['componentType']]; k = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); w = np.dtype(t).itemsize * k; st = v.get('byteStride') or w
        x = np.frombuffer(self.b, 'u1', st * (a['count'] - 1) + w, o); x = np.lib.stride_tricks.as_strided(x, (a['count'], w), (st, 1)).copy().view(t).reshape(-1, k).astype(float); return x / {'u1': 255., 'u2': 65535.}[t] if a.get('normalized') else x
    def image(self, ref):
        from PIL import Image
        if ref is None: return None
        t = self.j['textures'][ref['index']]; s = t.get('source', t.get('extensions', {}).get('EXT_texture_webp', {}).get('source')); v = self.j['bufferViews'][self.j['images'][s]['bufferView']]; return Image.open(io.BytesIO(self.b[v.get('byteOffset', 0):][:v['byteLength']])).convert('RGB')
    def prims(self, *names):
        for n in names:
            for p in self.j['meshes'][self.nodes[n]['mesh']]['primitives']:
                a = p['attributes']; m = self.j['materials'][p['material']]; g = lambda x: np.column_stack([x[:, 0], -x[:, 2], x[:, 1]]); c = self.acc(a['COLOR_0']) if 'COLOR_0' in a else np.ones((self.j['accessors'][a['POSITION']]['count'], 4)); c = c if c.shape[1] == 4 else np.column_stack([c, np.zeros(len(c))])
                yield n, m, dict(V=g(self.acc(a['POSITION'])), N=g(self.acc(a['NORMAL'])), T=self.acc(p['indices']).astype(int).reshape(-1, 3), UV=self.acc(a['TEXCOORD_0']), COL=c)


def headgear(G):
    """Helmet and goggles as one mesh each: the unpainted parts (liner, buckles, foam) use a small swatch beside the kit's own texture."""
    from PIL import Image
    r = G.R_; K = Kit(os.path.join(G.ROOT, 'assets', 'models', 'gear_head.glb')); J, E, F, b = G.base(); place = G.head_place(J, F); BAR = 32
    def merge(names, paint, node, part):
        out = {k: [] for k in ('V', 'N', 'T', 'UV', 'COL')}; off = 0; img = None; lens = None
        for n, m, q in sorted(K.prims(*names), key=lambda a: not a[1]['name'].startswith('PAINT')):
            q = place(q)
            if m['name'] == 'M_Lens': lens = (m, q); continue
            if m['name'].startswith('PAINT') and img is None:
                pb = m['pbrMetallicRoughness']; mk = K.image(pb['baseColorTexture']); S = mk.size[0]; W = S + BAR; put = lambda im, fill: (lambda c: (c.paste(im.resize((S, S)) if im.size != (S, S) else im, (0, 0)), c)[1])(Image.new('RGB', (W, S), fill)); orm = K.image(pb.get('metallicRoughnessTexture')); nm = K.image(m.get('normalTexture'))
                img = dict(mask=put(mk, (255, 0, 0)), orm=put(orm, (255, 205, 0)) if orm else None, normal=put(nm, (128, 128, 255)) if nm else None)
            u = q['UV'].copy()
            if m['name'].startswith('PAINT'): u[:, 0] *= S / W
            else: u[:] = ((S + BAR / 2) / W, .5); q['COL'] = q['COL'] * [.55 if m['name'] == 'M_Black' else .40]; q['COL'][:, 3] = 0
            u[:, 1] = 1 - u[:, 1]; q['UV'] = u; [out[k].append(q[k] + off if k == 'T' else q[k]) for k in out]; off += len(q['V'])
        q = G.rigid({**{k: np.concatenate(v) for k, v in out.items()}, 'mat': paint}, {'head': 1}); G.put(part, dict(name=paint, node=node, prims=[q], img=img, nq=90)); G.log(node, names, len(q['T']), 'triangles'); return lens
    merge(['helmet_' + r.helmet], 'PAINT_Helmet', 'Helmet', 'part_helmet')
    names = [n for n in ('goggles_' + r.goggles, 'glasses_' + r.goggles) if n in K.nodes]; lens = merge(names + (['strap_' + r.helmet] if names[0].startswith('goggles') else []), 'PAINT_Goggles', 'Goggles', 'part_goggles'); m, q = lens
    q['UV'][:, 1] = 1 - q['UV'][:, 1]; q = G.rigid({**q, 'mat': 'M_Lens'}, {'head': 1}); pb = m['pbrMetallicRoughness']; im = K.image(pb.get('baseColorTexture')); q['img'] = dict(mask=im, normal=None, orm=None); q['opt'] = dict(rough=pb.get('roughnessFactor', .06), metal=pb.get('metallicFactor', 1.0)); G.put('part_lens', dict(name='M_Lens', node='Lens', prims=[q]))


# ---- the body mesh ------------------------------------------------------------------------------------------------------------------
def noise(P, f, seed=0):
    """Cheap smooth noise -1..1 from a few turned sine waves."""
    g = np.random.default_rng(seed); o = 0
    for i in range(5): d = g.normal(size=3); d /= np.linalg.norm(d); o = o + np.sin((P @ d) * f * (1 + .35 * i) + 6.28 * g.random() + 1.7 * np.sin(P @ g.normal(size=3) * f * .4))
    return o / 3.2


def tone(base, k): return np.clip(np.asarray(base)[None] * (1 + np.asarray(k))[:, None], 0, 1)


def limb_tube(sweep_axis, field, ss, n, grow=0.0, far=.16):
    """Rings round a limb at the arc positions ss, laid on field + grow. (V, T, seam column pairs)"""
    from rider_a_garment import ray_hit
    t = np.arange(n) / n * 2 * np.pi; V_ = []
    for s in ss: c, U, W = sweep_axis(s); D = np.cos(t)[:, None] * U + np.sin(t)[:, None] * W; V_.append(ray_hit(lambda P: field(P) - grow, np.repeat(c[None], n, 0), D, far))
    X = np.concatenate(V_); I = np.arange(len(ss) * n).reshape(-1, n); N_ = np.roll(I, -1, 1); T = np.concatenate([np.stack([I[:-1], N_[:-1], N_[1:]], -1).reshape(-1, 3), np.stack([I[:-1], N_[1:], I[1:]], -1).reshape(-1, 3)])
    f = X[T]; c = np.concatenate([np.repeat(sweep_axis(s)[0][None], n, 0) for s in ss])[T].mean(1); T = T if np.sum(np.einsum('ij,ij->i', np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]), f.mean(1) - c)) > 0 else T[:, ::-1]; return X, T, [(int(I[i, 0]), int(I[i + 1, 0])) for i in range(len(ss) - 1)]


def mirror_w(W, BONES_):
    o = [BONES_.index(b[:-1] + ('L' if b[-1] == 'R' else 'R')) if b[-1] in 'RL' and b[:-1] + 'L' in BONES_ else i for i, b in enumerate(BONES_)]; return W[:, o]


def skin_colour(r, P, k=0):
    """Skin with a little life in it: broad patches, fine speckle, k = extra redness 0..1."""
    c = srgb(*r.skin); q = noise(P, 60, 3) * .035 + noise(P, 400, 5) * .02; o = tone(c, q); return np.clip(o * (1 + np.outer(np.broadcast_to(k, len(P)), [.05, -.13, -.13])), 0, 1)


def hair_colour(r, q, k=0.0):
    """q: strand coordinate, -1..1 from strand to strand."""
    c = srgb(*r.hair); return np.clip(c[None] * (1 + .42 * q + k)[:, None] + np.outer(np.maximum(q, 0) ** 2, [.050, .030, .016]), 0, 1)


def body(G, size=1024):
    from rider_a_skin import BI, BONES as B0, arm_w, leg_w; from rider_a_gear import Gear, Piece; from rider_a_shoe import Shoe; import rider_a_kit as KT, rider_a_mesh as M; from rider_a_mesh import top4
    r = G.R_; J, E, F, b = G.base(); s = b.s; XB, XP, XJ = extra_bones(r, J); ALL = B0 + XB; nb = len(ALL); tr, tp, Wt, Wj = G.get('cut'); pieces, meta = [], []
    def add(p, colour, weights, mirrored=False): pieces.append(p); meta.append((colour, weights, mirrored))
    one = lambda bone: (lambda P: np.eye(nb)[np.full(len(P), ALL.index(bone))])
    fine = lambda W: np.hstack([W, np.zeros((len(W), nb - len(B0)))])
    # -- neck: gaiter, or bare skin ----------------------------------------------------------------------------------------------------
    bare = r.face == 'beard'; X, T, Wn = G.gaiter_mesh(J, F, b, folds=0 if bare else 1.35, grow=-.001 if bare else .0015); A = 24; rows = len(X) // A; seams = [(i * A, (i + 1) * A) for i in range(rows - 1)]
    cloth = dict(defne=srgb(44, 50, 54), deniz=srgb(178, 58, 44)).get(r.name, srgb(40, 42, 46))
    def neck_c(P, N, g): return (skin_colour(r, P, .25), .0002 * noise(P, 700, 2), .62) if bare else (tone(cloth, .06 * noise(P, 90, 4)), .00016 * np.sin(P[:, 2] * 6283 / 2.6) + .0009 * noise(P, 95, 9), .92)
    add(Piece('neck', V=X, T=T, N=vnormals(X, T), seams=seams, cull=False), neck_c, lambda P, W=Wn: fine(W))
    # -- forearms ------------------------------------------------------------------------------------------------------------------------
    L1 = np.linalg.norm(J['foreArmL'] - J['upperArmL']); L2 = np.linalg.norm(J['handL'] - J['foreArmL']); s0 = tp.cuff_s - (.045 if r.arms == 'base' else .050) * s; s1 = float((J['upperArmL'] - b.arm.C[0]) @ b.arm.T[0]) + L1 + L2 - .013 * s; sE = .10 * L1 + L1
    ss = np.unique(np.concatenate([np.linspace(s0, sE - .05, 5), np.linspace(sE - .035, sE + .035, 5), np.linspace(sE + .055, s1, 7)])) if s0 < sE - .06 else np.linspace(s0, s1, 13); base_ = r.arms == 'base'; arm = lambda P: b.arms(np.array(P, F32))
    def arm_f(P):
        d = arm(P); _, a, q, w = b.arm.local(np.array(P, F32)); t = a - sE; an = np.arctan2(w, q)
        d = d + .0075 * step(tp.cuff_s + .016, tp.cuff_s - .012, a)                                          # stays clear of the hem of the sleeve
        if base_: g = np.exp(-(t / .045) ** 2); return d - .0032 - (.0030 * g + .0010) * (1 - np.abs(np.sin(t * 175 + 1.1 * np.sin(an * 2 + 1) + noise(P, 40, 8)))) ** 2 - .0014 * noise(P, 70, 6)
        return d - .0016 * np.exp(-(t / .02) ** 2) * (np.cos(an) < 0) - .0010 * np.sin(an * 2 + .6) * step(.02, .08, t) * step(.20, .12, t)
    X, T, sm = limb_tube(tp._axis, arm_f, ss, 14)
    def arm_c(P, N, g):
        _, a, q, w = b.arm.local(np.array(P, F32)); t = (a - sE) / s; an = np.arctan2(w, q)
        if not base_:
            c = skin_colour(r, P, .8 * np.exp(-(t / .03) ** 2) * step(-.2, -.8, np.cos(an))); h = .00018 * noise(P, 800, 2); ro = np.full(len(P), .58); e = (s1 - a) / s
            if r.name == 'deniz': k = band(e, .020, .052); c = c * (1 - k[:, None]) + srgb(26, 28, 32) * k[:, None]; h = h + .0016 * k + .0003 * k * np.sin(a * 6283 / 3); ro = np.where(k > .5, .95, ro); q_ = band(e, .031, .041); c = c * (1 - q_[:, None]) + srgb(214, 62, 44) * q_[:, None]
            else:                                                                               # a plain two-band tattoo round the forearm
                k = np.maximum(band(e, .118, .134), np.maximum(band(e, .108, .1105), band(e, .1415, .144))) * .72; c = c * (1 - k[:, None]) + srgb(38, 48, 58) * k[:, None]
            return c, h, ro
        c = tone(srgb(38, 43, 48), .05 * noise(P, 120, 4)); k = np.maximum(band(t, .066, .092), band(t, .101, .105)); c = c * (1 - k[:, None]) + srgb(232, 104, 88) * k[:, None]; return c, .00012 * np.sin(a * 6283 / 2.2), np.full(len(P), .84)
    def arm_wt(P): W = np.zeros((len(P), len(B0))); W[:, BI['chest']] = 1; _, a, _, _ = b.arm.local(np.array(P, F32)); return fine(arm_w(P, J, W, a - .10 * L1, np.ones(len(P))))
    add(Piece('arm', arm_f, V=X, T=T, N=vnormals(X, T), seams=sm, reach=.004, box=(X.min(0) - .02, X.max(0) + .02), h=.004, cull=False), arm_c, arm_wt, True)
    # -- socks, and the calf above Defne's -------------------------------------------------------------------------------------------------
    tall = r.pads; Y, T2, Ny, sh, row = G.sock_mesh(J, F, b, *( (14, (.088, .100, .114, .130, .146, .165, .195, .235, .275, .315, .355, .385)) if tall else () )); n2 = 14; zt = .290
    def sock_c(P, N, g):
        z = P[:, 2]; ink, wh = srgb(30, 34, 38), srgb(226, 226, 220); k = np.maximum(band(z, .245, .256), band(z, .264, .275)) if tall else np.maximum(band(z, .128, .137), band(z, .146, .155)); a, c0 = (wh, srgb(28, 82, 78)) if tall else (ink, wh); c = c0 * (1 - k[:, None]) + a * k[:, None]
        if tall: sk = step(zt - .0008, zt + .0008, z)[:, None]; c = c * (1 - sk) + skin_colour(r, P, .1) * sk; h = np.where(z < zt, .0004 * np.sin(np.arctan2(P[:, 1] - J['footL'][1], P[:, 0]) * 60) + .0012 * step(zt + .001, zt - .001, z), 0); return c, h, np.where(z < zt, .93, .58)
        return c, .0004 * np.sin(np.arctan2(P[:, 1] - J['footL'][1], P[:, 0] - J['footL'][0]) * 34), .93
    def sock_w(P, a=sh): W = np.zeros((len(P), nb)); W[:, ALL.index('footL')] = 1 - a; W[:, ALL.index('shinL')] = a; return W
    add(Piece('sock', V=Y, T=T2, N=Ny, seams=[(i * n2, (i + 1) * n2) for i in range(len(Y) // n2 - 1)], cull=False), sock_c, sock_w, True)
    # -- soles -----------------------------------------------------------------------------------------------------------------------------------
    S = Shoe(); from rider_a_shoe import BALL; k = s * r.foot; f = G.shoe_place(J, 'L', k); o = f(np.zeros((1, 3)))[0]; so = S.meshes()[2]; inv = lambda P: ((P - o) / k).astype(F32); X = f(so['V']); gum = dict(defne=srgb(232, 228, 216), baran=srgb(58, 44, 34), deniz=srgb(196, 132, 74)).get(r.name)
    def sole_c(P, N, g): return tone(gum, .05 * noise(P, 60, 2) - .10 * (P[:, 2] < .006)), 0 * P[:, 0], .85
    def sole_w(P): W = np.zeros((len(P), nb)); t = step(BALL - .004, BALL + .040, inv(P)[:, 0]); W[:, ALL.index('footL')] = 1 - t; W[:, ALL.index('toeL')] = t; return W
    add(Piece('sole', lambda P: S.sole(inv(P)) * k, (X.min(0) - .004, X.max(0) + .004), .0035, V=X, T=so['T'], N=so['N'], uvc=so['uvc'] * k, reach=.005, dens=.8, cull=False), sole_c, sole_w, True)
    # -- head -------------------------------------------------------------------------------------------------------------------------------------
    hc = empties(r, J, F)['headCenter'][1]; occ = []
    if r.face: head_parts(G, r, b, J, hc, add, Piece, one, ALL, nb)
    if r.braid: braid_part(r, J, b, add, Piece, ALL, nb)
    for part in ('part_helmet',): q = G.get(part)['prims'][0]; occ.append((q['V'], q['T']))
    for w in ('top', 'trousers'): D, _, X, _ = G.fine_rest(w); occ.append((X, G.tri(D.f.Q)))
    A_ = Gear(pieces, size, occ, log=G.log, name='body', aod=.035, margin=5); n = len(A_.P); C, h, ro = np.zeros((n, 3)), np.zeros(n), np.full(n, .8)
    for i, (p, (col, _, _)) in enumerate(zip(pieces, meta)):
        m = A_.pt == i
        if m.any(): c, h_, r_ = col(A_.P[m], A_.Nh[m], None); C[m], h[m], ro[m] = c, h_, r_
    img = A_.images(None, h, ro); img['mask'] = A_.at.texture(C); q, vi = A_.prim('M_Body'); vp, src = A_.vp[vi], A_.src[vi]; out = {k_: [] for k_ in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W')}; off = 0; tp_ = vp[q['T'][:, 0]]
    for i, (p, (_, wf, mir)) in enumerate(zip(pieces, meta)):
        m = np.where(vp == i)[0]; re = np.full(len(vp), -1); re[m] = np.arange(len(m)); T = re[q['T'][tp_ == i]]; V_, N_ = q['V'][m], q['N'][m]; W = wf(p.V)[src[m]]
        for sg in (1, -1) if mir else (1,):
            jn, wn = top4(W if sg > 0 else mirror_w(W, ALL)); [out[a].append(v) for a, v in (('V', V_ * [1, sg, 1]), ('N', N_ * [1, sg, 1]), ('T', (T if sg > 0 else T[:, ::-1]) + off), ('UV', q['UV'][m]), ('COL', q['COL'][m]), ('J', jn), ('W', wn))]; off += len(m)
    q = {k_: np.concatenate(v) for k_, v in out.items()}; q['mat'] = 'M_Body'; G.put('part_body', dict(name='M_Body', node='Body', prims=[q], img=img)); G.log('body done', len(q['T']), 'triangles')


def band(x, a, b, aa=.0008): return np.clip((x - a) / aa + .5, 0, 1) * np.clip((b - x) / aa + .5, 0, 1)


# ---- faces ---------------------------------------------------------------------------------------------------------------------------------------
def head_parts(G, r, b, J, hc, add, Piece, one, ALL, nb):
    """Skull, ears and the visible part of the face in head space (origin = centre of the helmet); beard and nape hair as volumes of their own."""
    beard = r.face == 'beard'; hd = lambda P: (np.asarray(P) - hc).astype(F32); fo = lambda P: np.column_stack([P[:, 0], np.abs(P[:, 1]), P[:, 2]]).astype(F32); box_ = lambda lo, hi: (hc + V(*lo), hc + V(*hi)); w = 1.0 if beard else .95
    def skull(P):
        d = ellipsoid(P, (-.010, 0, -.012), (.0965, .0745 * w, .1125)); d = smin(d, ellipsoid(P, (.026, 0, -.074), (.060, .052 * w, .048)), .03); d = smin(d, sphere(P, (.070, 0, -.104), .019), .03); d = smin(d, ellipsoid(P, (.056, .036 * w, -.046), (.026, .026, .028)), .025); return d
    def nose(P): return smin(capsule(P, (.088, 0, .004), (.1085, 0, -.040), .0085, .0110), sphere(P, (.0975, .0095, -.0455), .0072), .008)
    def ear(P): R = rot_axis((0, 0, 1), -.35) @ rot_axis((0, 1, 0), .22); c = (-.012, .0775 * w, -.030); d = ellipsoid(P, c, (.0185, .0060, .0300), R); return cut(d, ellipsoid(P, (-.010, .0855 * w, -.029), (.0105, .0045, .0185), R), .004)
    def face(P): Q = fo(hd(P)); d = smin(smin(skull(Q), nose(Q), .012), ear(Q), .006); return smin(d, ellipsoid(Q, (.0835, 0, -.0835), (.0085, .0190, .0052)), .004) if beard else d
    def face_c(P, N, g):
        Q = hd(P); red = .9 * np.exp(-(np.linalg.norm(fo(Q) - [.104, 0, -.044], axis=1) / .020) ** 2) + .55 * np.exp(-(np.linalg.norm(fo(Q) - [.070, .045, -.045], axis=1) / .026) ** 2) + .8 * (np.abs(Q[:, 1]) > .072) + 1.6 * np.exp(-(np.linalg.norm(fo(Q) * [1, .45, 1.6] - [.092, 0, -.0835 * 1.6], axis=1) / .012) ** 2) * beard
        c = skin_colour(r, P, np.minimum(red, 1.6)); nape = step(-.012, -.026, Q[:, 0]) * step(-.105, -.090, Q[:, 2]); c = c * (1 - nape[:, None] * .75) + srgb(*r.hair) * nape[:, None] * .75; return c, .00016 * noise(P, 800, 2), .56
    add(Piece('face', face, box_((-.12, -.10, -.14), (.13, .10, .12)), .0034, 1500, reach=.004, tone=1.0, cull=True, smart=70), face_c, one('head'))
    # hair below the edge of the helmet, combed down the nape
    def hair_v(P, fine=True):
        Q = hd(P); d = ellipsoid(Q, (-.0145, 0, -.030), (.0960, .0795 * w, .0830)); d = smax(d, -(Q[:, 0] * -1 - .010 + .10 * np.maximum(-Q[:, 2] - .05, 0)), .008); zb = -.100 + .010 * np.cos(Q[:, 1] * 90); d = smax(d, zb - Q[:, 2], .010); a = np.arctan2(Q[:, 1], -Q[:, 0] - .0) * .09
        d = d - .0016 * np.sin(a * 520 + 1.5 * np.sin(Q[:, 2] * 60)); return d - (.0007 * np.sin(a * 2600 + 5 * np.sin(Q[:, 2] * 70 + a * 60)) if fine else 0)
    def hair_c(P, N, g): Q = hd(P); a = np.arctan2(Q[:, 1], -Q[:, 0]) * .09; q = np.sin(a * 2600 + 5 * np.sin(Q[:, 2] * 70 + a * 60)); return hair_colour(r, .55 * q + .3 * noise(P, 160, 6)), 0 * q, .62
    add(Piece('hair', hair_v, box_((-.13, -.10, -.13), (.02, .10, .06)), .0032, 620, low=lambda P: hair_v(P, False), reach=.0035, cull=True, smart=70), hair_c, one('head'))
    if beard:
        flow = lambda Q: (np.arctan2(Q[:, 1], Q[:, 0] + .02) * .10, Q[:, 2])
        def beard_v(P, fine=True):
            Q = hd(P); A = fo(Q); d = ellipsoid(A, (.040, 0, -.110), (.070, .066, .054)); d = smin(d, ellipsoid(A, (.052, 0, -.150), (.050, .050, .052)), .03); d = smin(d, capsule(A, (.004, .071, -.030), (.020, .064, -.085), .0080, .020), .02); mo = ellipsoid(A, (.0905, 0, -.0835), (.030, .0195, .0055)); d = cut(d, mo, .006)
            up = A[:, 2] - (-.066 + .42 * np.maximum(.078 - A[:, 0], 0)); d = smax(d, up, .010)
            d = smin(d, capsule(A, (.1035, .003, -.0635), (.0870, .0360, -.0850), .0088, .0052), .004); a, z = flow(Q); L = np.sin(a * 330 + 2.2 * np.sin(z * 55) + 1.3 * np.sin(z * 24 + a * 40)); d = d - .0022 * L * step(-.060, -.085, z); return d - (.0008 * np.sin(a * 2300 + 7 * np.sin(z * 62 + a * 50)) if fine else 0)
        def beard_c(P, N, g): Q = hd(P); a, z = flow(Q); q = np.sin(a * 2300 + 7 * np.sin(z * 62 + a * 50)); L = np.sin(a * 330 + 2.2 * np.sin(z * 55) + 1.3 * np.sin(z * 24 + a * 40)); return hair_colour(r, .5 * q + .35 * L, .18), 0 * q, .66
        def beard_w(P): W = np.zeros((len(P), nb)); W[:, ALL.index('head')] = 1; return W
        add(Piece('beard', beard_v, box_((-.03, -.10, -.23), (.14, .10, -.01)), .0032, 1500, low=lambda P: beard_v(P, False), reach=.004, cull=True, smart=70), beard_c, beard_w)
    else:
        cl = srgb(178, 58, 44)
        def mask_v(P, fine=True):                                                                 # neck gaiter pulled up over nose and mouth
            Q = hd(P); A = fo(Q); d = smin(skull(A), nose(A), .024) - .0042; d = smax(d, A[:, 2] - (-.024 - .16 * np.maximum(.085 - A[:, 0], 0)), .004); d = smax(d, -.135 - A[:, 2], .003); d = smin(d, smax(ellipsoid(A, (.000, 0, -.128), (.072, .062, .040)), A[:, 2] + .100, .01), .02)
            f_ = (1 - np.abs(np.sin(A[:, 2] * 120 + 2.6 * np.maximum(.09 - A[:, 0], 0) * 14 + .7 * np.sin(Q[:, 1] * 60)))) ** 2; return d - .0026 * f_ * step(-.045, -.070, A[:, 2]) - (.0006 * noise(P, 220, 4) if fine else 0)
        def mask_c(P, N, g):
            Q = hd(P); c = tone(cl, .05 * noise(P, 90, 4)); u, v = Q[:, 1] / .013, (Q[:, 2] + .3 * Q[:, 0]) / .013; d_ = np.hypot((u + .5 * (np.floor(v) % 2)) % 1 - .5, v % 1 - .5); k = step(.24, .17, d_)[:, None]; return c * (1 - k) + srgb(236, 226, 206) * k, .00012 * np.sin(Q[:, 1] * 6283 / 2.4), .92
        add(Piece('mask', mask_v, box_((-.12, -.10, -.18), (.14, .10, .01)), .0034, 1000, low=lambda P: mask_v(P, False), reach=.004, cull=True, smart=70), mask_c, one('head'))


# ---- the braid ------------------------------------------------------------------------------------------------------------------------------------
def braid_part(r, J, b, add, Piece, ALL, nb):
    P0, d0 = braid_path(r, J, b); L = r.braid; m = 150; t = np.linspace(0, L, m); C = np.stack([np.interp(t, d0, P0[:, k]) for k in range(3)], 1); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); Y = np.tile(V(0, 1, 0), (m, 1)); X = np.cross(Y, T)
    tap = np.interp(t / L, [0, .08, .3, .8, .90, 1], [.80, 1.0, 1.0, .72, .60, .45]); turn = 2 * np.pi * t / .118; end = L - .062; S = []
    for k in range(3): ph = turn + k * 2 * np.pi / 3; S.append(C + Y * (.0185 * tap * np.sin(ph))[:, None] + X * (.0105 * tap * np.sin(2 * ph))[:, None])
    n_ = int(end / L * m); S = [q[:n_] for q in S]; R = [.0155 * tap[:n_] for _ in S]; tuft = [C[n_ - 2] + X[n_] * 0, C[(n_ + m) // 2], C[-1]]
    def near(P):
        ds = [nearest_on_polyline(np.asarray(P, F32), q.astype(F32)) for q in S]; D = np.stack([d - np.interp(u, np.arange(n_), R[0]) for d, u in ds]); return D, [u for _, u in ds]
    def f(P, fine=True):
        P = np.asarray(P, F32); D, U = near(P); o = np.sort(D, 0); d = smin(o[0], o[1], .0022)
        if fine: k = np.argmin(D, 0); d = d - .00055 * np.sin(fibre(P, k, U) / .00115)
        e = C[n_ - 1]; band_ = np.maximum(np.linalg.norm((P - e) - ((P - e) @ T[n_ - 1])[:, None] * T[n_ - 1], axis=1) - .0145, np.abs((P - e) @ T[n_ - 1]) - .0060); d = smin(d, band_ - .0008, .001); q, u = nearest_on_polyline(P, np.array(tuft, F32)); w = np.interp(u, [0, .5, 1.2, 2], [.0110, .0175, .0135, .0015]); y = np.abs(P[:, 1]); return np.minimum(d, q - w * (1 + .06 * np.sin(P[:, 1] * 1500 + 40 * P[:, 2]) * fine))
    def fibre(P, k, U):
        o = np.zeros(len(P))
        for i in range(3):
            m_ = k == i
            if m_.any(): u = U[i][m_]; c = np.stack([np.interp(u, np.arange(n_), S[i][:, j]) for j in range(3)], 1); tg = np.gradient(S[i], axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); tt = np.stack([np.interp(u, np.arange(n_), tg[:, j]) for j in range(3)], 1); q = P[m_] - c; o[m_] = np.einsum('ij,ij->i', np.cross(tt, X[np.clip(u.astype(int), 0, n_ - 1)]), q) + .0009 * np.sin(u * .22 + i * 2) + i * .01
        return o
    zb = C[n_ - 1][2]
    def col(P, N, g):
        D, U = near(P); k = np.argmin(D, 0); q = np.sin(fibre(P, k, U) / .00115); edge = np.sort(D, 0); gap = step(.0045, .0, edge[1] - edge[0]); tf = P[:, 2] < zb - .006; q = np.where(tf, np.sin(P[:, 1] * 1500 + 40 * P[:, 2]), q); c = hair_colour(r, .6 * q + .22 * noise(P, 140, 5), -.45 * np.where(tf, 0, gap)); e = np.abs((P - C[n_ - 1]) @ T[n_ - 1]) < .0066; c[e] = srgb(238, 104, 88); return c, 0 * q, np.where(e, .8, .52)
    def wts(P):
        W = np.zeros((len(P), nb)); u = np.argmin(np.linalg.norm(P[:, None] - C[None], axis=2), 1); a = t[u]; hd_ = 1 - step(.0, .125, a); W[:, ALL.index('head')] = hd_; at = np.array(TAIL_AT); q = np.clip(np.interp(a, at, np.arange(4.)), 0, 3); i = np.minimum(q.astype(int), 2); f_ = step(0, 1, q - i)
        for j in range(4): W[:, ALL.index(f'tail{j + 1}')] += (1 - hd_) * np.where(i == j, 1 - f_, np.where(i + 1 == j, f_, 0))
        return W
    add(Piece('braid', f, (C.min(0) - .035, C.max(0) + .035), .0026, 2300, low=lambda P: f(P, False), reach=.003, cull=True, smart=75, dens=1.1), col, wts)


# ---- knee guards -----------------------------------------------------------------------------------------------------------------------------------
def pads(G, size=1024):
    """Elastic sleeve with a hard cup and a shin plate, as a mesh and material of its own (PAINT_Pads)."""
    from rider_a_skin import BI, BONES as B0, leg_w; from rider_a_gear import Gear, Piece; from rider_a_art import Layers, cov, goat, band as bd; from rider_a_native import poly; from rider_a_mesh import top4
    J, E, F, b = G.base(); s = b.s; tr = G.get('cut')[0]; kn, hp, an = J['shinL'], J['thighL'], J['footL']; f_ = b.leg_front; t_ = nrm(kn - hp); up = nrm(nrm(hp - kn) - nrm(an - kn)); up = nrm(up - f_ * (up @ f_)); si = np.cross(f_, up); sk = np.linalg.norm(kn - hp) - .02 * np.linalg.norm(kn - hp); leg = lambda P: b.leg(np.array(P, F32)); ys = lambda P: ((P - kn) @ si / s, (P - kn) @ up / s, (P - kn) @ f_)
    soft = lambda P: b.kneepad(np.array(P, F32), .9)
    def sleeve(P): d = smin(leg(P) - .0028, soft(P), .02); a = b.leg.local(np.array(P, F32))[1] - sk; back = step(.03, -.02, ys(P)[2]); return d - .0012 * back * np.exp(-(a / .05) ** 2) * np.sin(a * 420)
    ss = np.concatenate([np.linspace(sk - .118 * s, sk - .05 * s, 4), np.linspace(sk - .028 * s, sk + .028 * s, 4), np.linspace(sk + .05 * s, sk + .150 * s, 5)]); X, T, sm = limb_tube(tr._axis, sleeve, ss, 18, far=.17); KNEE = chaikin(np.array([(-.030, -.040), (.030, -.040), (.050, -.012), (.050, .030), (.030, .062), (-.030, .062), (-.050, .030), (-.050, -.012)]), 2); SHIN = chaikin(np.array([(-.024, -.150), (.024, -.150), (.038, -.110), (.040, -.052), (-.040, -.052), (-.038, -.110)]), 2)
    def plate_(P, O, lift, fine):
        u, v, q = ys(P); p = poly(u.astype(F32), v.astype(F32), O.astype(F32)) * s; d0 = smin(leg(P) - .0028, soft(P), .02) - lift; r_ = 0
        if fine: r_ = .0016 * step(.0, -.004, np.abs(np.abs(u) - .021) * s - .0035) - .0011 * step(-.0045, -.0060, p) * step(-.0085, -.0070, p)
        return np.maximum(smax(d0 - r_, p, .004), -(q + .004))
    cup = lambda P, fine=True: np.minimum(plate_(P, KNEE, .0085, fine), plate_(P, SHIN, .0068, fine)); bx = (kn - .10, kn + .10); bx = (kn + V(-.11, -.08, -.19), kn + V(.11, .08, .11))
    A = Gear([Piece('sleeve', sleeve, bx, .004, V=X, T=T, N=vnormals(X, T), seams=sm, reach=.004, cull=False), Piece('cup', cup, bx, .0030, 700, low=lambda P: cup(P, False), reach=.003, keep=2, cull=True, dens=1.2, smart=66)], size, log=G.log, name='pads', aod=.03)
    P = A.P; n = len(P); L = Layers(n); aa = A.at.px * 2; u, v, q = ys(P); on, sl = A.on('cup'), A.on('sleeve'); a = b.leg.local(P.astype(F32))[1] - sk; L.put(1, sl * 1.0); pk = poly(u.astype(F32), v.astype(F32), KNEE.astype(F32)); g = goat(); H = .034; L.put(1, on * cov(.0085 - np.abs(pk), aa / s) * (pk > -.012) * 0); L.put(2, on * cov(g.sdf(-u / H, (v - .004) / H) * H, aa)); L.put(2, on * bd(np.abs(u), .0195, .0225, aa) * (np.abs(v + .10) < .06) * (v < -.052)); L.put(3, sl * np.maximum(bd(a / s, -.114, -.108, aa), bd(a / s, .141, .147, aa)))
    h = sl * (.0005 * np.sin(np.arctan2(u, q + .05) * 150) * np.maximum(step(-.092, -.096, a / s), step(.122, .126, a / s)) + .00012 * np.sin((P[:, 2] + P[:, 1]) * 6283 / 2.8) * np.sin((P[:, 2] - P[:, 1]) * 6283 / 2.8)); q_, vi = A.prim('PAINT_Pads'); vp = A.vp[vi]; W = np.zeros((len(q_['V']), len(B0))); W[:, BI['hips']] = 1; W = leg_w(q_['V'], J, W, b, b.leg.local(q_['V'].astype(F32))[1] + .02 * np.linalg.norm(kn - hp)); W[vp == 1] = np.eye(len(B0))[BI['shinL']]; o = {k: [] for k in ('V', 'N', 'T', 'UV', 'COL', 'J', 'W')}; off = 0
    for sg in (1, -1): jn, wn = top4(W if sg > 0 else mirror_w(W, B0)); [o[k].append(x) for k, x in (('V', q_['V'] * [1, sg, 1]), ('N', q_['N'] * [1, sg, 1]), ('T', (q_['T'] if sg > 0 else q_['T'][:, ::-1]) + off), ('UV', q_['UV']), ('COL', q_['COL']), ('J', jn), ('W', wn))]; off += len(W)
    q = {k: np.concatenate(x) for k, x in o.items()}; q['mat'] = 'PAINT_Pads'; G.put('part_pads', dict(name='PAINT_Pads', node='Pads', prims=[q], img=A.images(L, h, np.where(on, .42, .9)))); G.log('pads done', len(q['T']), 'triangles')
