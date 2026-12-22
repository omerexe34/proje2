"""Rider "Kaan", version B: World-Cup downhill racer in full kit → assets/models/try_b.glb

    PY=/tmp/claude-0/s/937855865124/scratchpad/venv/bin/python
    $PY tools/blender/rider_b.py                 # everything, about 4 minutes; finished stages are cached
    $PY tools/blender/rider_b.py top bottom      # only these stages (and what they need)
    $PY tools/blender/rider_b.py --force bake    # recompute a stage

Stages: body → top, bottom (cloth simulation) → gloves, shoes, helmet → ao → bake → export. Everything is procedural and deterministic; the
cache (RIDER_B_CACHE, default in the scratchpad) is keyed by parameters and source code and can be deleted at any time.

How it works
  rider_b_rig     skeleton from a few body measures, the contract's empties, and the game's own poses (runs src/render/riderRig.js in node)
  rider_b_body    anatomical body from lofted muscles (collider and skin weights), dual-quaternion / linear skinning and its inverse
  rider_b_cloth   garment cages (quads, proper armholes and crotch), draped on the body by our XPBD solver while it bends into riding position
  rider_b_hands / _shoes / _helmet    sculpted hard parts: distance fields and swept profiles with exact normals
  rider_b_design  graphics, seams, fabrics of jersey and trousers
  rider_b_bake    UV atlases, normal maps in the engine's own tangent frame, masks, roughness, AO
  rider_b_native  C kernel (BVH, cloth, rasteriser), compiled on first use
"""
import hashlib, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from dataclasses import dataclass, field
from rider_b_rig import Build, Skeleton, engine_poses, blend_pose, ALL_POSES, BONES
from rider_b_native import CACHE

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))


@dataclass
class Rider:
    """One character: body measures and what he wears."""
    name: str = 'try_b'
    build: Build = field(default_factory=Build)
    top: object = None
    bottom: object = None
    helmet: str = 'fullface'
    helmet_scale: float = 0.95                   # 1 = 26 cm wide
    number: str = '07'
    looks: dict = field(default_factory=dict)    # prints: {'top': dict(word=…, name=…, number=…), 'bottom': dict(word=…)}
    ride: float = 0.8                            # the cloth is draped in this blend between rest and attack position


def kaan():
    from rider_b_cloth import TopStyle, BottomStyle
    return Rider(top=TopStyle(), bottom=BottomStyle(), looks=dict(top=dict(word='KEÇİ', sub='DİK İNİŞ', name='KAAN', number='07'), bottom=dict(word='DİK İNİŞ')))


class Pipeline:
    SRC = dict(glove=['rig', 'hands', 'mesh', 'bake'], body=['rig', 'body'], top=['rig', 'body', 'cloth', 'mesh', 'native'], bottom=['rig', 'body', 'cloth', 'mesh', 'native'], fit=['rig', 'body', 'cloth', 'fit', 'mesh', 'native'])

    def __init__(self, r: Rider, force=()):
        self.r, self.force, self.mem = r, set(force), {}; self.sk = Skeleton(r.build)
        self.poses = engine_poses(self.sk, ALL_POSES, CACHE); self.sim = blend_pose(self.sk, None, self.poses['attack'], r.ride)

    def key(self, stage, *par):
        h = hashlib.md5(repr((stage, self.r.build, par)).encode())
        for m in self.SRC.get(stage, []): h.update(open(os.path.join(HERE, f'rider_b_{m}.py'), 'rb').read())
        return h.hexdigest()[:10]

    def cached(self, stage, fn, *par):
        if stage in self.mem: return self.mem[stage]
        f = os.path.join(CACHE, f'{self.r.name}_{stage}_{self.key(stage, *par)}.pkl')
        if os.path.exists(f) and stage not in self.force: v = pickle.load(open(f, 'rb'))
        else:
            t = time.time(); print(f'[{stage}]', flush=True); v = fn(); pickle.dump(v, open(f + '.tmp', 'wb')); os.replace(f + '.tmp', f); print(f'[{stage}] {time.time() - t:.1f} s', flush=True)
        self.mem[stage] = v; return v

    # ---- stages ----
    @property
    def body(self):
        if 'Body' not in self.mem:
            from rider_b_body import Body
            self.mem['Body'] = Body(self.sk)
        return self.mem['Body']

    def collider(self):
        if 'Collider' not in self.mem:
            from rider_b_cloth import Collider
            v, f = self.cached('body', lambda: self.body.mesh(0.009)); self.mem['Collider'] = Collider(self.body, v, f)
        return self.mem['Collider']

    def garment(self, kind):
        from rider_b_cloth import simulate
        st = getattr(self.r, kind); pose = [np.round(self.sim[b], 5).tolist() for b in BONES]
        run = lambda: simulate(kind, st, self.body, self.collider(), self.sim, via=self.poses['crouch'] if st.via else None, under=self.garment('bottom') if kind == 'top' else None)
        return self.cached(kind, run, st, self.r.bottom, pose)


    # ---- hard parts, occlusion, textures, export ----
    def hard(self):
        """Gloves, shoes, helmet, goggles and what is under them."""
        if 'hard' in self.mem: return self.mem['hard']
        from rider_b_hands import gloves
        from rider_b_shoes import shoes
        from rider_b_helmet import Helmet, HelmetDesign, Goggles, balaclava
        r = self.r; H = Helmet(self.sk.anchors['headCenter'][1], scale=r.helmet_scale, design=HelmetDesign(number=r.number)); ps = gloves(self.sk, cache=lambda f: self.cached('glove', f)) + shoes(self.sk) + [H.shell()] + H.peak() + H.trims() + H.screws() + Goggles(H).parts() + [balaclava(self.sk, H)]
        for p in ps:
            if p.W is None: p.W = np.zeros((len(p.V), len(BONES))); p.W[:, BONES.index(p.bone)] = 1
        self.mem['hard'] = ps; return ps

    def clothes(self):
        if 'clothes' not in self.mem:
            from rider_b_cloth import tuck
            from rider_b_fit import fit
            top, bottom = self.garment('top'), self.garment('bottom'); tuck(bottom, top); top.finish(self.sim); bottom.finish(self.sim)
            self.mem['clothes'] = [self.cached('fit', lambda: fit(top, bottom, self.sk, self.poses.values(), self.sim), self.r.top, self.r.bottom), bottom]
        return self.mem['clothes']

    def occlusion(self):
        """Ambient occlusion: the clothes in riding and in rest position on the high-poly, everything else on demand in the rest position."""
        def run():
            from rider_b_native import BVH, tris_of
            from rider_b_body import lbs
            from rider_b_mesh import refine, vertex_normals
            G, H = self.clothes(), self.hard(); join = lambda L: (np.vstack([v for v, _ in L]), np.concatenate([tris_of(f) + o for (_, f), o in zip(L, np.cumsum([0] + [len(v) for v, _ in L[:-1]]))]))
            ride = BVH(*join([(g.X3, g.F3) for g in G] + [(lbs(p.V, p.W, self.sim), p.F) for p in H])); rest = BVH(*join([(g.rest, g.F1) for g in G] + [(p.V, p.F) for p in H])); out = {}
            for g in G:
                a3 = ride.ao(g.X3, vertex_normals(g.X3, g.F3), 72, .28, .0015, 1.0); a1 = rest.ao(g.rest, g.N, 72, .28, .003, 1.0); up = refine(g.pat, g.F1, 2, attrs=[a1])[4][0]; out[g.kind] = (.62 * a3 + .38 * up, .5 * a3[:len(a1)] + .5 * a1)
            for p in H: out[p.name] = rest.ao(p.V, p.N, 48, .20, .0015, 1.0)
            return out
        return self.cached('ao', run, self.stamp())

    def stamp(self, mods=('rig', 'body', 'mesh', 'native', 'cloth', 'fit', 'hands', 'shoes', 'helmet')):
        """Changes whenever a parameter or one of these source files changes."""
        h = hashlib.md5(repr(self.r).encode())
        for m in mods: h.update(open(os.path.join(HERE, f'rider_b_{m}.py'), 'rb').read())
        return h.hexdigest()

    USES = dict(PAINT_Jersey=('rig', 'body', 'cloth', 'fit', 'design', 'bake'), PAINT_Pants=('rig', 'body', 'cloth', 'design', 'bake'), PAINT_Gloves=('rig', 'hands', 'bake'), PAINT_Shoes=('rig', 'shoes', 'bake'), PAINT_Helmet=('rig', 'helmet', 'bake'), PAINT_Goggles=('rig', 'helmet', 'bake'))

    def rest_bvh(self):
        if 'bvh' not in self.mem:
            from rider_b_native import BVH, tris_of
            L = [(g.rest, g.F1) for g in self.clothes()] + [(p.V, p.F) for p in self.hard()]; off = np.cumsum([0] + [len(v) for v, _ in L[:-1]]); self.mem['bvh'] = BVH(np.vstack([v for v, _ in L]), np.concatenate([tris_of(f) + o for (_, f), o in zip(L, off)]))
        return self.mem['bvh']

    RES = dict(PAINT_Jersey=2048, PAINT_Pants=2048, PAINT_Helmet=1024, PAINT_Goggles=512, PAINT_Gloves=1024, PAINT_Shoes=1024)

    def parts(self):
        if 'parts' not in self.mem:
            from rider_b_design import garment_part
            ao = self.occlusion(); self.mem['parts'] = [garment_part(g, self.body, getattr(self.r, g.kind), ao[g.kind][0], self.r.looks.get(g.kind)) for g in self.clothes()] + self.hard()
        return self.mem['parts']

    def slots(self):
        out = {}
        for p in self.parts(): out.setdefault(p.slot, []).append(p)
        return out

    def atlas(self, slot):
        from rider_b_bake import Atlas
        ps = self.slots()[slot]; twin = {}
        if slot in ('PAINT_Gloves', 'PAINT_Shoes'):                                          # the left one mirrors the right one: one texture for both
            twin = {p.name: next(q for q in ps if q.name == p.name[:-1] + 'L') for p in ps if p.name.endswith('R')}; ps = [p for p in ps if p.name.endswith('R')]
        A = Atlas(slot, ps, self.RES[slot])
        for p in ps:
            if p.name in twin: twin[p.name].UV = p.UV[:, ::-1]
        return A

    def bake(self, slot):
        """Textures of one paint slot → paths of the WebP files."""
        from rider_b_bake import save_tex, half
        f = {k: os.path.join(CACHE, f'{self.r.name}_{slot}_{k}.webp') for k in ('mask', 'normal', 'orm')}; key = self.stamp(self.USES[slot]) + str(self.RES[slot]); mark = os.path.join(CACHE, f'{self.r.name}_{slot}.key'); A = self.atlas(slot)
        if slot in self.force or 'bake' in self.force or not os.path.exists(mark) or open(mark).read() != key:
            t = time.time(); b = self.rest_bvh(); m, n, o = A.bake(ao=lambda P, N: b.ao(P, N, 56, .16, .0012, 1.0)); o = half(o) if o.shape[0] > 1024 else o
            sz = {k: save_tex(i, f[k], k) // 1024 for k, i in (('mask', m), ('normal', n), ('orm', o))}; open(mark, 'w').write(key); print(f'[bake {slot}] {time.time() - t:.1f} s, KB: {sz}', flush=True)
        return f

    MESH = dict(PAINT_Jersey='Jersey', PAINT_Pants='Trousers', PAINT_Gloves='Gloves', PAINT_Shoes='Shoes', PAINT_Helmet='Helmet', PAINT_Goggles='Goggles', M_Lens='Lens', M_Rubber='HelmetTrim', M_Black='Under')

    def export(self, path):
        from rider_b_export import reset, mat, build_armature, skinned, tex_material, export_glb
        from rider_b_native import tris_of
        from rider_b_body import top4
        from rider_b_cloth import Garment
        ao = self.occlusion(); files = {s: self.bake(s) for s in self.slots() if s.startswith('PAINT_')}; reset(); arm = build_armature(self.sk); total = 0
        plain = {'M_Lens': dict(color='#ffffff', rough=.07, metal=1.0), 'M_Rubber': dict(color='#2b2c2f', rough=.72), 'M_Black': dict(color='#2a2b2e', rough=.93)}
        for slot, ps in self.slots().items():
            V, N, W, C, F, U, M, off, nf = [], [], [], [], [], [], {}, 0, 0
            for p in ps:
                a = ao[p.name] if p.name in ao else ao['top' if p.name == 'jersey' else 'bottom'][1]; k = .32 if slot.startswith('PAINT_') else (.15 if slot == 'M_Lens' else .85); c = np.ones((len(p.V), 4)); c[:, :3] = (1 - k * (1 - np.clip(a, 0, 1)))[:, None]; c[:, 3] = self.loose(p)
                if p.col is not None: c[:, :3] *= p.col[:, :3]
                V.append(p.V); N.append(p.N); W.append(top4(p.W)); C.append(c); F += [tuple(int(i) + off for i in f) for f in p.F]; U.append((p.UV if p.uv is not None else np.zeros(p.F.shape + (2,))).reshape(-1, 2)); [M.setdefault(m, []).append((off, P)) for m, P in p.morphs.items()]; off += len(p.V); nf += len(tris_of(p.F))
            V = np.vstack(V); mo = {}
            for m, L in M.items():
                Q = V.copy()
                for o, P in L: Q[o:o + len(P)] = P
                mo[m] = Q
            t = files.get(slot); mt = tex_material(slot, t['mask'], t['normal'], t['orm']) if t else mat(slot, **{**plain[slot]}); mt.use_backface_culling = slot not in ('PAINT_Jersey', 'PAINT_Pants', 'M_Black', 'M_Rubber')
            skinned(self.MESH[slot], V, F, np.vstack(W), arm, mt, UV=np.concatenate(U), N=np.vstack(N), col=np.vstack(C), morphs=mo or None); total += nf; print(f'  {slot:14s} {nf:6d} triangles')
        export_glb(path, [arm], skins=True, morphs=True, image='AUTO'); print(f'  total {total} triangles, {os.path.getsize(path) / 1e6:.2f} MB')

    def loose(self, p):
        """How freely the cloth can flutter: 0 tight … 1 loose."""
        from rider_b_native import BVH
        from rider_b_body import sstep
        if p.name not in ('jersey', 'trousers'): return np.zeros(len(p.V))
        g = self.clothes()[0 if p.name == 'jersey' else 1]; col = self.collider(); sd = BVH(col.at(self.sim), col.F).closest(g.P1, .2)[4]; H = self.sk.J['hips'][2]; q = np.clip((sd - .006) / .030, 0, 1); z = g.pat[:, 2] - H; y = np.abs(g.pat[:, 1])
        if p.name == 'jersey': q = np.maximum(q, .9 * (1 - sstep(-.02, .16, z)) * (y < .25)) * (1 - sstep(.42, .50, z) * (y < .16))
        return np.clip(q * (1.0 if p.name == 'jersey' else .6), 0, 1)


if __name__ == '__main__':
    a = sys.argv[1:]; force = a if '--force' in a else (); P = Pipeline(kaan(), force); todo = [x for x in a if not x.startswith('-')] or ['bottom', 'top', 'ao', 'export']; out = os.path.join(ROOT, 'assets/models', P.r.name + '.glb')
    for s in todo:
        if s in ('top', 'bottom'): P.garment(s)
        elif s == 'body': P.collider()
        elif s == 'ao': P.occlusion()
        elif s == 'bake': [P.bake(k) for k in P.slots() if k.startswith('PAINT_')]
        elif s.startswith('PAINT_'): P.bake(s)
        elif s == 'export': P.export(out)
