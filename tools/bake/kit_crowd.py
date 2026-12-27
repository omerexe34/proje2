"""Kit "crowd": people who watch at jumps and at the finish. Eight who stand alone (person_a … person_h), three groups (crowd_a … crowd_c), three pairs with a
banner (banner_a … banner_c). All invented, all made by the code in kit_crowd_*.py: body and hands (body), cut and sewn clothes that fall by simulation (cloth),
heads, hands, bare arms and legs of real anatomy (human, from tools/human), hair and beards (hair), hats (head), patterns (wear), how they are put together (people), who they are (cast), light meshes and light (reduce, bake).

Every model exists twice in a file: `name` looks towards +z (stands on the far side of the trail) and `name_r` looks towards −z (near side). Both are the same
mesh; only the light in the picture differs, so neither needs to be turned in the game. Vertex colour g = hop (one value for a whole body), b = swing of arms.

  python tools/bake/kit_crowd.py balat mardin liman galata uludag      (first run about 10 minutes for the clothes, then 5 minutes for each map)
  python tools/bake/kit_crowd.py balat jobs=4                          (four programs sew at the same time)
  python tools/bake/kit_crowd.py uludag only=person_a size=512 …                (a trial: every place of the crowd is taken by the models named, at the sharpness they have in the whole kit)
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glb as G
import kit_crowd_bake as KB
from bake import ROOT
from kit_crowd_cast import BANNERS, CAST, GROUPS
from kit_crowd_people import Spectator, banner
from look import Look

LOOKS = dict(balat='balat', mardin='mardin', liman='liman', galata='istanbul', uludag='uludag')
POSE = dict(a='cheer', b='clap', c='bell', d='wave', e='wave', f='film', g='cheer', h='lean')
ONE, SOME, PAIR = 3600, 1900, 1950                                                     # triangles: who stands alone, each person of a group, each of a pair with a banner
SHARE = dict(uludag=.5, balat=1, galata=1, liman=1)                                                              # part of the picture for people that look towards +z (elsewhere .625). 1: in this map nobody stands on the near side of the trail, there are no `_r` models


def inner_hands(L, R):
    """Where the two people hold their banner (builder axes)."""
    o = []
    for p, S in ((L, 'L'), (R, 'R')): X, Y, Z = p.fig.grip[S]; o.append(p.world((p.J['hand' + S] + (X * .078 - Z * .012) * p.k)[None])[0])
    return o


def helpers(only, jobs):
    """Sews and lightens the models in several programs at once → folder with the light meshes (the fine ones and the clothes come out of the store of cloth.py)."""
    import subprocess, tempfile; d = tempfile.mkdtemp(prefix='light', dir=os.path.join(ROOT, 'tmp')); L = [('person_' + c, 1) for c in 'abcdefgh'] + [(g, len(w)) for g, w in GROUPS.items()] + [(g, 2) for g in BANNERS]; box = [[0, []] for _ in range(jobs)]
    for n, k in sorted(L, key=lambda q: -q[1]):
        if not only or n in only: b = min(box, key=lambda q: q[0]); b[0] += k; b[1].append(n)
    for q in [subprocess.Popen([sys.executable, '-W', 'ignore', os.path.abspath(__file__), 'only=' + ','.join(b[1]), 'light=' + d]) for b in box if b[1]]:
        if q.wait(): raise SystemExit('a helper has failed')
    return d


def build(only=None, store=None):
    ms = []; t = time.time(); at = lambda n: dict(store=os.path.join(store, n + '.pkl')) if store else {}
    def say(m): print(f'{m.name}: {len(m.tri)} tris, {time.time() - t:.0f} s', flush=True); ms.append(m)
    for n in 'abcdefgh':
        if only and 'person_' + n not in only: continue
        p = Spectator(CAST[n], seed=3); x = dict(kind='crowd', pose=POSE[n], people=1)
        if CAST[n].get('lean'): w = p.world(np.stack([p.J['handL'], p.J['handR']])); x['rail'] = [round(float(w[:, 2].mean()) - .05, 2), round(float(-w[:, 1].mean()), 2)]
        say(KB.person_mesh('person_' + n, p.parts, ONE, x, **at('person_' + n)))
    for g, who in GROUPS.items():
        if only and g not in only: continue
        P = [q for n, x, y, a, *z in who for q in Spectator(CAST[n], seed=5, at=(x, y, *z), yaw=a).parts]; say(KB.person_mesh(g, P, SOME * len(who), dict(kind='crowd', pose='group', people=len(who)), **at(g)))
    for g, b in BANNERS.items():
        if only and g not in only: continue
        b = dict(b); L, R = (Spectator(CAST[n], seed=7, at=(x, y), yaw=a) for n, x, y, a in b.pop('people')); h = inner_hands(L, R); mv = (CAST[BANNERS[g]['people'][0][0]]['hop'], .35); say(KB.person_mesh(g, L.parts + R.parts + banner(*h, move=mv, **b), 2 * PAIR + 200, dict(kind='crowd', pose='banner', people=2, text=b['text']), **at(g)))
    return ms


def save(path, ms, turned, pic, share, quality, fill=False):
    """One picture, one set of points for both ways of standing."""
    g = G.Glb(); mat = g.material('BK_crowd', g.picture('crowd', pic, quality), double=True); n = 0
    for m, r in zip(ms, turned or [None] * len(ms)):
        V = m.V[m.tri]; an = np.column_stack([m.anim[m.tri].reshape(-1, 3), np.ones(len(m.tri) * 3)]); f, tri = G.weld(V, m.uvt, m.tri, an); uv = m.uvt.reshape(-1, 2)[f]; ex = lambda q, **k: dict(w=round(float(q.box[1][0] - q.box[0][0]), 2), h=round(float(q.box[1][2]), 2), d=round(float(q.box[1][1] - q.box[0][1]), 2), x0=round(float(q.box[0][0]), 2), px=round(float(q.dens), 1), **q.extras, **k)
        g.mesh(m.name, V.reshape(-1, 3)[f], uv * [1, share], tri, mat, ex(m), an[f])
        if r is None: n += len(tri); continue
        a = g.j['meshes'][-1]['primitives'][0]; t = g._acc(np.round(np.clip(uv * [1, 1 - share] + [0, share], 0, 1) * 65535).astype(np.uint16), 5123, 'VEC2', 34962, True); g.j['meshes'].append(dict(name=m.name + '_r', primitives=[dict(a, attributes=dict(a['attributes'], TEXCOORD_0=t))])); q = g.j['nodes'][-1]; c = q['translation']
        g.j['nodes'].append(dict(name=m.name + '_r', mesh=len(g.j['meshes']) - 1, translation=[-c[0], c[1], -c[2]], rotation=[0, 1, 0, 0], scale=q['scale'], extras=ex(r, turned=True))); g.j['scenes'][0]['nodes'].append(len(g.j['nodes']) - 1); n += len(tri)
    if fill:                                                                         # (trial) the missing ones are the present ones once more
        import copy; have = [q for q in g.j['nodes']]; k = 0
        for q in ['person_' + c for c in 'abcdefgh'] + list(GROUPS) + list(BANNERS):
            if any(o['name'] == q for o in have): continue
            for e in ('', '_r'):
                L = [o for o in have if o['name'].endswith('_r') == bool(e)]
                if L: g.j['nodes'].append(dict(copy.deepcopy(L[k % len(L)]), name=q + e)); g.j['scenes'][0]['nodes'].append(len(g.j['nodes']) - 1)
            k += 1
    b = g.save(path); print(f'{os.path.relpath(path, ROOT)}: {len(ms)} models{" twice" if turned else ""}, {n} tris, {b / 1024:.0f} KB', flush=True)
    import subprocess; subprocess.run(['node', os.path.join(ROOT, 'tools', 'bake', 'layers.mjs'), path], check=True)          # what nobody sees of the layers of the clothes goes away (it stuck out of the lighter versions as black and white shreds)


def bake(name, ms, size=2048, quality=80, out=None, fast=False, fill=False):
    from PIL import Image
    look = Look(LOOKS[name]); sh = SHARE.get(name, .625); H = int(size * sh); k = dict(n_sun=4, n_sky=12) if fast else {}
    A, lay = KB.bake_people(ms, look, size, H, **k)
    if sh == 1: save(out or os.path.join(ROOT, 'assets', 'models', f'kit_crowd_{name}.glb'), A, None, A[0].rgba, 1, quality, fill); return A, None
    B, _ = KB.bake_people(ms, look, size, H, turned=True, layout=lay, **k); h2 = size - H; a, b = A[0].rgba, B[0].rgba
    if h2 != H: b = np.stack([np.asarray(Image.fromarray(b[..., i].astype(np.float32)).resize((size, h2), Image.BOX if H % h2 == 0 else Image.LANCZOS)) for i in range(b.shape[2])], 2).clip(0, 1)
    save(out or os.path.join(ROOT, 'assets', 'models', f'kit_crowd_{name}.glb'), A, B, np.concatenate([a, b]), sh, quality, fill); return A, B


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if '=' not in x]; o = dict(x.split('=') for x in sys.argv[1:] if '=' in x); only = o.get('only', '').split(',') if o.get('only') else None
    if 'light' in o: build(only, o['light']); sys.exit()
    j = int(o.get('jobs', 1)); d = helpers(only, j) if j > 1 else None; ms = build(only, d)
    if d: import shutil; shutil.rmtree(d)
    for n in a or LOOKS: bake(n, ms, size=int(o.get('size', 2048)), quality=int(o.get('quality', 80)), fill=bool(only))
