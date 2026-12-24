"""Generates the items of assets/models/gear_body.glb: chest protectors, neck brace, knee guards, hip pack, fitted to all four riders.

  PY=<python with bpy, numpy, scipy, pillow, numba>
  $PY tools/blender/gear_body.py chest_yaris knee_hafif      builds single groups and puts them into the GLB; everything else in the file stays as it is (elbow guards: gear_elbow*.py)
  $PY tools/blender/gear_body.py all                          every group (about 4 minutes)
  options: --quick (no occlusion between the parts, only the rider Kaan), --atlas=<folder> (also writes a colour preview of every sheet), --drop=item,item (removes items)
Run it again whenever a rider model changes: the items are fitted to the riders' clothes. GEAR_BODY_IN, GEAR_BODY_OUT: other files than assets/models/gear_body.glb.

Modules: gear_body_base (riders, shells, modelling in shell space), _relief (layers -> crisp triangles and maps), _vest (four chest protectors), _limb (knee guards), _neck (neck brace, hip pack),
_glb (writer). Look at the result without the game: gear_body_pose.mjs, gear_body_look.py.
Nodes: <item>[_R|_L]__<rider>, geometry in place on that rider's rest pose, skinned to scene.extras.bones (names; knee*/elbow* are half-way joints that
src/render/bodygear.js provides). neck_karbon_over = the brace for wearing on top of a chest protector.
Paint: mask as usual (colour 1, 2, 3 in r, g, b); alpha 0 = dark fabric or black plastic, metal channel = steel (both keep their colour, see bodygear.js).
"""
import os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gear_body_base import *
from gear_body_glb import graft_glb, write_glb
from gear_body_tex import Tex, TexA
import gear_body_vest as vest
import gear_body_limb as limb
import gear_body_neck as neck

GROUPS = dict(**vest.ALL, **limb.ALL, **neck.ALL); FILE = os.path.join(ROOT, 'assets/models/gear_body.glb'); IN, OUT = os.environ.get('GEAR_BODY_IN', FILE), os.environ.get('GEAR_BODY_OUT', FILE)


def four(W):
    """The four strongest bones of every vertex, weights as bytes."""
    J = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, J, 1); w /= w.sum(1, keepdims=True); w8 = np.round(w * 255).astype(int); w8[:, 0] += 255 - w8.sum(1); return np.where(w8 > 0, J, 0), w8


def still(W):
    """A plate is stiff: its sides stay on the ribs and do not go out with the arm (they stood off like wings and drew the shirt out with them); what belongs to the collar bone too, the straps over the
    shoulder and the cups on it, keeps following the arm."""
    arm, clav = (np.array([n.startswith(k) for n in BONES]) for k in (('upperArm', 'foreArm', 'elbow'), 'clav')); W = W / np.maximum(W.sum(1, keepdims=True), 1e-9); a = W[:, arm].sum(1); k = np.minimum(1, W[:, clav].sum(1) / .19); k = np.where(a > .999, 1, k)
    return np.where(arm[None], W * k[:, None], W * ((1 - a * k) / np.maximum(1 - a, 1e-9))[:, None])


def solve(item, slot, quick, riders):
    """Item -> groups per material with positions for all riders, skin weights and baked occlusion."""
    out = []
    for mat in ('PAINT', 'BLACK'):
        ps = [p for p in item.parts if p.mat == mat and len(p.F)]
        if not ps: continue
        o, F = 0, []
        for p in ps: F.append(p.F + o); o += len(p.Q)
        calm = still if slot.startswith('Chest') else (lambda W: W); J, w8 = four(calm(np.vstack([p.skin() for p in ps]))); S = {r: [p.solve(r) for p in ps] for r in riders}
        for r in riders:                                   # sleeves are closed behind: same normals on both sides of the seam
            for p, (P, N) in zip(ps, S[r]):
                if getattr(p, 'wrap', False) or p.side == 'ang': i, j = np.where(p.Q[:, 0] < -179.9)[0], np.where(p.Q[:, 0] > 179.9)[0]; (N.__setitem__(i, unit(N[i] + N[j])), N.__setitem__(j, N[i])) if len(i) == len(j) and len(i) else None
        pair = {}
        for r in sorted(riders, key=lambda r: r != 'kaan'):  # front and back of a shoulder strap meet in one row of points: same place, same normal (who belongs to whom: measured on Kaan)
            h = [(P, N, np.nonzero(p.meet)[0]) for p, (P, N) in zip(ps, S[r]) if getattr(p, 'meet', None) is not None]
            for n, ((P, N, i), (P2, N2, j)) in enumerate(zip(h[::2], h[1::2])):
                if n not in pair: c = np.linalg.norm(P[i][:, None] - P2[j][None], axis=2) + 2 * (1 - N[i] @ N2[j].T); a, b = c.argmin(1), c.argmin(0); x, y = (np.linalg.norm(P[i] - P2[j][a], axis=1) < 4.6), (np.linalg.norm(P2[j] - P[i][b], axis=1) < 4.6); pair[n] = i[x], j[a[x]], j[y], i[b[y]]; print('   shoulder: points of both halves', len(i), len(j), 'without a partner', int((~x).sum()), int((~y).sum()))
                i, i2, j, j2 = pair[n]; p0, n0, p1, n1 = (P[i] + P2[i2]) / 2, unit(N[i] + N2[i2]), (P2[j] + P[j2]) / 2, unit(N2[j] + N[j2]); P[i], N[i], P2[j], N2[j] = p0, n0, p1, n1
        face = []                                          # does a point belong to a surface that looks away from the body? walls of vents and edges must not push the clothes (bodygear.js, press)
        for p, (P, N) in zip(ps, S['kaan']): f = p.F; _, M = shell(p.sh, 'kaan').at(p.Q, p.H, p.side); fn = unit(np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])); ok = (fn * unit(M[f].sum(1))).sum(1) > .55; v = np.zeros(len(p.Q), bool); v[f[ok]] = True; face.append(v & ~getattr(p, 'soft', np.zeros(len(v), bool)))
        own = {}
        if slot.startswith(('Chest', 'Pack')):             # straps, belt and panels lie on the shirt: every rider's own cloth weights
            for r in riders: WEAR[0] = r; own[r] = four(calm(np.vstack([p.skin() for p in ps])))
            WEAR[0] = 'kaan'
        out.append(dict(A=np.concatenate(face), own=own, mat=mat if mat == 'BLACK' else slot, F=np.vstack(F), U=np.vstack([p.U for p in ps]), K=np.concatenate([p.K for p in ps]), B=np.concatenate([np.full(len(p.Q), getattr(p, 'baked', False)) for p in ps]), J=J, W=w8, P={r: np.vstack([x[0] for x in S[r]]) / 1000 for r in riders}, N={r: np.vstack([x[1] for x in S[r]]) for r in riders}))
    ms = []
    for g in out: m = Mesh(); m.P, m.N, m.F = g['P']['kaan'] * 1000, g['N']['kaan'], g['F']; ms.append(m)
    body = Mesh(); R = rider('kaan'); [body.add(R.parts[n]['P'], np.zeros_like(R.parts[n]['P']), R.parts[n]['F'], 'x') for n in ('Jersey', 'Pants')] if not quick else None
    for g, m in zip(out, ms): a = 1 if quick or g['B'].all() else np.where(g['B'], 1, vertex_ao(m, [x for x in ms if x is not m] + [body], 40, 60.0, mask=~g['B'])); g['C'] = np.where(g['B'], g['K'], g['K'] * (0.42 + 0.58 * np.clip(np.asarray(a) * 1.12, 0, 1))) * np.ones(len(g['K']))
    return out


def textures(A, name):
    """Paint mask without loss, normals at full size, occlusion / roughness / steel at half size."""
    m, n, o = A.maps(); h, w = (x // 2 * 2 for x in o.shape[:2]); o = o[:h, :w].reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3)); return dict(map=TexA(m, name=name + '_mask'), normal=Tex(n, lossless=False, quality=66 if name.startswith('pack') else 85, name=name + '_normal'), orm=Tex(o, lossless=False, quality=74 if name.startswith('pack') else 84, name=name + '_orm'))


def save(items, mats, riders, drop=()):
    if any(x['mat'] == 'BLACK' for gs in items.values() for x in gs): from gear_head_tex import black_sheet; s = black_sheet(); mats['BLACK'] = dict(name='M_Black', map=Tex(s[0], lossless=False, quality=86, repeat=True, name='black_color'), normal=Tex(s[1], lossless=False, quality=88, repeat=True, name='black_normal'), orm=Tex(s[2], lossless=False, quality=84, repeat=True, name='black_orm'))
    f = tempfile.mktemp(suffix='.glb', dir=os.path.dirname(OUT)); write_glb(f, items, mats, riders); G = graft_glb(IN, f, OUT + '.part', drop); os.replace(OUT + '.part', OUT); os.remove(f); return G


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; quick = '--quick' in sys.argv; opt = {x[2:].split('=')[0]: x.split('=')[1] for x in sys.argv if x.startswith('--') and '=' in x}; items, mats = {}, {}; riders = ['kaan'] if quick else RIDERS
    if not a: raise SystemExit(__doc__)
    for g in GROUPS if a == ['all'] else a:
        t = time.time()
        try: A, its = GROUPS[g]()
        except Exception:                                                 # one broken item must not cost the others
            import traceback; traceback.print_exc(); print('NOT BUILT:', g, flush=True); continue
        if 'atlas' in opt: A.preview().save(os.path.join(opt['atlas'], g + '.png'))
        T = textures(A, g); [T[k].bytes() for k in T]; new = {n: solve(I, f'{slot}:{g}', quick, riders) for n, (I, slot) in its.items()}; items.update(new); mats.update({f'{s}:{g}': dict(name='PAINT_' + s, **T) for s in {s for _, s in its.values()}})
        print(g, f'{time.time() - t:.0f} s', f'sheet {A.W} x {A.H}', {k: round(len(v.bytes()) / 1e3) for k, v in T.items()}, 'kB', {n: sum(len(x['F']) for x in gs) for n, gs in new.items()}, flush=True)
        save(items, mats, riders)                                            # one can look at it before the last group is done
    G = save(items, mats, riders, opt.get('drop', '').split(','))
    for n, gs in items.items(): P = np.vstack([g['P']['kaan'] for g in gs]); print(f'{n:18s} {sum(len(g["F"]) for g in gs):5d} tris {sum(len(g["J"]) for g in gs):5d} verts  size {np.round(np.ptp(P, 0) * 1000).astype(int)}  bones', ' '.join(sorted({BONES[j] for g in gs for j in np.unique(g['J'][g['W'] > 25])})))
    print(OUT, round(os.path.getsize(OUT) / 1e6, 2), 'MB', len(G['images']), 'pictures', len(G['nodes']), 'nodes')


if __name__ == '__main__': main()
