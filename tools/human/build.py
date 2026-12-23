#!/usr/bin/env python
"""Makes tools/human/human.npz from the raw data of MakeHuman (CC0 1.0, public domain): base mesh hm08, its shape targets, joints and bone weights.

    python tools/human/build.py <folder mpfb2>          # 3dobjs/base.obj, targets/, rigs/standard/weights.default.json, textures/mpfb_*.jpg

Only needed when the choice of data changes: the finished file lies beside it. Kept is what dressed people show: head with the inside of the mouth, neck, top of the
shoulders, arms, hands, knees, lower legs, feet, eyes, teeth, tongue, lashes. Nothing of the trunk is kept, and none of the targets for it.

What the file holds (points in decimetres, x = left hand side of the person, y = up, z = forward, exactly as in the source):
  P (n, 3)  points; the last `len(joints)` of them are the middles of the joint helpers     F, FT (m, 4)  quads, points and UV points     T (k, 2)  UV     part (m)  kind of the quad
  macro_*   sex, age, build, height, proportions, origin: a common base of B shapes (n * 3) and the share of every one of the 288 macro targets in it
  t_*       all named targets, sparse: names, start, point numbers, offsets        w_*  four strongest bones per point        mask  soft masks from the source (lips, lids, ears, nails …)
"""
import glob, gzip, json, os, sys
import numpy as np

SRC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else ''
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'human.npz')
PARTS = ['skin', 'mouth', 'eye_l', 'eye_r', 'teeth_up', 'teeth_low', 'tongue', 'lash_low_l', 'lash_up_l', 'lash_low_r', 'lash_up_r', 'socket_l', 'socket_r']
HELP = {'helper-l-eye': 'eye_l', 'helper-r-eye': 'eye_r', 'helper-upper-teeth': 'teeth_up', 'helper-lower-teeth': 'teeth_low', 'helper-tongue': 'tongue',
        'helper-l-eyelashes-1': 'lash_low_l', 'helper-l-eyelashes-2': 'lash_up_l', 'helper-r-eyelashes-1': 'lash_low_r', 'helper-r-eyelashes-2': 'lash_up_r'}
FOLDERS = ['head', 'neck', 'forehead', 'eyebrows', 'eyes', 'nose', 'mouth', 'cheek', 'chin', 'ears', 'arms', 'hands', 'legs', 'feet', 'asym']
RANK = 72                                                        # shapes of the common base of the macro targets
SKIP = ('upperleg', 'thigh', 'breast', 'trunk', 'shoulder-muscle')


def obj(path):
    V, T, F, FT, G, g = [], [], [], [], [], ''
    for l in open(path):
        p = l.split()
        if not p or p[0] == '#': continue
        if p[0] == 'v': V.append([float(x) for x in p[1:4]])
        elif p[0] == 'vt': T.append([float(x) for x in p[1:3]])
        elif p[0] == 'g': g = p[1]
        elif p[0] == 'f': a = [q.split('/') for q in p[1:]]; F.append([int(q[0]) - 1 for q in a]); FT.append([int(q[1]) - 1 for q in a]); G.append(g)
    return np.array(V), np.array(T), np.array(F), np.array(FT), np.array(G)


def above_ring(P, F, use, y):
    """Quads above the closed ring of edges that starts in the middle of the throat at height y (a clean cut round the neck)."""
    fs = {}; F0 = np.nonzero(use)[0]
    for i in F0:
        for v in F[i]: fs.setdefault(int(v), []).append(int(i))
    mid = [v for v in fs if abs(P[v, 0]) < 1e-3 and P[v, 2] > .6]; a = min(mid, key=lambda v: abs(P[v, 1] - y)); nb = {int(q[(list(q).index(a) + k) % 4]) for i in fs[a] for q in [F[i]] for k in (1, 3)}; b = max((v for v in nb if abs(P[v, 1] - P[a, 1]) < .05), key=lambda v: P[v, 0]); ring = [a, b]
    while ring[-1] != a: v, u = ring[-2:]; o = [i for i in fs[u] if v not in F[i]]; assert len(fs[u]) == 4 and len(o) == 2; ring.append(int((set(F[o[0]]) & set(F[o[1]]) - {u}).pop()))
    wall = {frozenset(e) for e in zip(ring, ring[1:])}; top = max(fs, key=lambda v: P[v, 1]); todo, seen = list(fs[top]), set(fs[top])
    while todo:
        q = F[todo.pop()]
        for k in range(4):
            a, b = int(q[k]), int(q[(k + 1) % 4])
            if frozenset((a, b)) in wall: continue
            for i in fs[a]:
                if b in F[i] and i not in seen: seen.add(i); todo.append(i)
    m = np.zeros(len(F), bool); m[list(seen)] = True; return m


def main():
    from PIL import Image
    V, T, F, FT, G = obj(SRC + '/3dobjs/base.obj'); n = len(V)
    wj = json.load(open(SRC + '/rigs/standard/weights.default.json'))['weights']; bones = sorted(wj); W = np.zeros((n, len(bones)), np.float32)
    for i, b in enumerate(bones):
        for v, w in (wj[b].items() if isinstance(wj[b], dict) else wj[b]): W[int(v), i] = float(w)
    share = lambda *k: W[:, [i for i, b in enumerate(bones) if b.startswith(k)]].sum(1)
    arm = share('upperarm', 'lowerarm', 'wrist', 'metacarpal', 'finger'); leg = share('upperleg02', 'lowerleg', 'foot', 'toe'); head = share('head', 'jaw', 'neck', 'levator', 'oculi', 'orbicularis', 'oris', 'risorius', 'special', 'temporalis', 'tongue', 'eye')
    good = (arm > .5) | (leg > .5) | (head > .5) | (V[:, 1] > 5.02)
    body = G == 'body'; keep = body & good[F].all(1); part = np.zeros(len(F), np.uint8)
    # inside of the mouth and the pockets behind the lids are pieces of their own in the UV map of the source
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([FT[body][:, [i, (i + 1) % 4]] for i in range(4)]); lab = connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(len(T),) * 2), False)[1]
    for l in np.unique(lab[FT[body]]):
        f = body & (lab[FT[:, 0]] == l); c = V[F[f]].reshape(-1, 3); lo, hi = c.min(0), c.max(0)
        if lo[1] < 6: continue
        if hi[0] < 0 and hi[1] < 7.7 and lo[1] > 6.9: part[f] = PARTS.index('socket_r'); print('socket_r', f.sum(), lo, hi)
        elif lo[0] > 0 and hi[1] < 7.7 and lo[1] > 6.9: part[f] = PARTS.index('socket_l'); print('socket_l', f.sum(), lo, hi)
        elif hi[1] < 7.2: part[f] = PARTS.index('mouth'); print('mouth', f.sum(), lo, hi)
        else: print('skin', f.sum(), lo, hi)
    for k, p in HELP.items(): f = G == k; keep |= f; part[f] = PARTS.index(p)
    joints = sorted({g for g in G if g.startswith('joint')}); cube = [np.unique(F[G == j]) for j in joints]
    F, FT, part = F[keep], FT[keep], part[keep]; vi, f = np.unique(F, return_inverse=True); ti, ft = np.unique(FT, return_inverse=True); F, FT = f.reshape(-1, 4), ft.reshape(-1, 4); T = T[ti]; new = np.full(n, -1); new[vi] = np.arange(len(vi))
    take = lambda A: np.concatenate([A[vi], np.array([A[c].mean(0) for c in cube])]); P = take(V); N = len(P); print('points', len(vi), '+ joints', len(joints), 'quads', len(F))

    def load(path):
        D = np.zeros((n, 3), np.float32)
        with gzip.open(path, 'rt') as h:
            for l in h:
                q = l.split()
                if len(q) == 4 and q[0] != '#': D[int(q[0])] = [float(x) for x in q[1:]]
        return take(D)
    # ---- macro targets → common base
    M, mn = [], []
    for p in sorted(glob.glob(SRC + '/targets/macrodetails/**/*.target.gz', recursive=True)):
        k = os.path.basename(p)[:-10].replace('universal-', '')
        if 'baby' in k: continue
        M.append(load(p).ravel()); mn.append(k)
    M = np.array(M, np.float32); far = (P[:, 1] < 5.2) & (np.concatenate([(share('wrist', 'metacarpal', 'finger'))[vi], np.zeros(len(joints))]) < .5); q = np.repeat(np.where(far, .3, 1.), 3).astype(np.float32)          # the face and the hands count most
    w, U = np.linalg.eigh(((M * q) @ (M * q).T).astype(np.float64)); U = U[:, ::-1][:, :RANK]; B = U.T @ M
    s = np.abs(B).max(1, keepdims=True); B = (B / s).astype(np.float16); co = (U * s.T).astype(np.float32); e = np.abs(M - co @ B.astype(np.float32)).reshape(len(M), -1, 3).max(2) * 100; print('macro', M.shape, 'base', RANK, 'error in mm: near', e[:, ~far].max(), np.percentile(e[:, ~far], 99.9), 'far', e[:, far].max(), np.percentile(e[:, far], 99.9))
    # ---- named targets
    names, start, idx, val = [], [0], [], []
    files = [p for d in FOLDERS for p in sorted(glob.glob(f'{SRC}/targets/{d}/*.target.gz'))] + sorted(glob.glob(SRC + '/targets/expression/units/*/*.target.gz'))
    for p in files:
        k = os.path.basename(p)[:-10]
        if any(q in k for q in SKIP): continue
        if '/units/' in p: k = os.path.basename(os.path.dirname(p)) + ':' + k
        D = load(p); i = np.nonzero(np.abs(D).max(1) > 2e-4)[0]
        if not len(i): print('empty', k); continue
        names.append(k); idx.append(i.astype(np.uint16)); val.append(D[i].astype(np.float16)); start.append(start[-1] + len(i))
    pairs = {}
    for cat in json.load(open(SRC + '/targets/target.json')).values():
        for q in cat['categories']:
            o = q.get('opposites') or {}
            for sd in ('left', 'right', 'unsided'):
                a, b = o.get('negative-' + sd, ''), o.get('positive-' + sd, '')
                if a in names or b in names: pairs[a or b] = [a, b]
    print('named targets', len(names), 'pairs', len(pairs), 'numbers', start[-1])
    # ---- bones: four strongest per point
    Wk = np.concatenate([W[vi], np.zeros((len(joints), len(bones)), np.float32)]); o = np.argsort(-Wk, 1)[:, :4]; ww = np.take_along_axis(Wk, o, 1); ww /= np.maximum(ww.sum(1, keepdims=True), 1e-9); print('bones, share lost', (1 - np.sort(W[vi], 1)[:, -4:].sum(1) / np.maximum(W[vi].sum(1), 1e-9)).max())
    # ---- masks
    uvp = np.zeros((N, 2)); uvp[F.ravel()] = T[FT.ravel()]; mk, mask = [], []
    for k in ('lips', 'eyelids', 'ears', 'fingernails', 'toenails', 'inside-mouth'):
        im = np.asarray(Image.open(f'{SRC}/textures/mpfb_{k}.jpg').convert('L'), np.float32) / 255; s = im.shape[0]; x = np.clip((uvp[:, 0] * s).astype(int), 0, s - 1); y = np.clip(((1 - uvp[:, 1]) * s).astype(int), 0, s - 1); mk.append(k); mask.append((im[y, x] * 255).astype(np.uint8)); print('mask', k, s, int((im[y, x] > .5).sum()))
    # ---- own UV map of head and neck: one piece, more room for what one looks at
    import uvs; hd = above_ring(P, F, part == 0, 5.477); print('head and neck', hd.sum()); near = lambda p, q, r: np.exp(-((p - q) ** 2).sum(1) / r ** 2)
    def room(p):
        d = 1 + .75 * (1 / (1 + np.exp(-(p[:, 2] - .85) / .12))) * (1 / (1 + np.exp(-(p[:, 1] - 6.35) / .06))) * (1 / (1 + np.exp((p[:, 1] - 7.75) / .15)))
        for s in (1, -1): d += 1.1 * near(p, (s * .31, 7.29, 1.42), .24) + .5 * near(p, (s * .82, 7.1, .25), .30)
        d += .75 * near(p, (0, 6.62, 1.55), .30) + .35 * near(p, (0, 6.95, 1.6), .22); return d * (1 - .35 / (1 + np.exp((p[:, 2] - .3) / .1)) * (p[:, 1] > 7.3)) * (1 - .3 / (1 + np.exp((p[:, 1] - 6.1) / .1)))
    hu, hq = uvs.head(P, F[hd], room); FT[hd] = hq + len(T); T = np.concatenate([T, hu]); print('own UV of the head', len(hu))
    for i, k in enumerate(PARTS):                                                # lashes: u along the lid from the nose outwards, v from the root (0) to the tips (1)
        if k.startswith('lash'): f = part == i; u, q = uvs.grid(P, F[f], 4); FT[f] = q + len(T); T = np.concatenate([T, u])
    np.savez_compressed(OUT, head=hd, P=P.astype(np.float32), F=F.astype(np.uint16), FT=FT.astype(np.uint16), T=T.astype(np.float32), part=part, joints=np.array(joints), macro_base=B, macro_share=co, macro_names=np.array(mn),
                        t_names=np.array(names), t_start=np.array(start, np.int32), t_idx=np.concatenate(idx), t_val=np.concatenate(val), pairs=np.array(json.dumps(pairs)), bones=np.array(bones), w_idx=o.astype(np.uint8), w_val=(ww * 255 + .5).astype(np.uint8), mask_names=np.array(mk), mask=np.array(mask), parts=np.array(PARTS))
    print(OUT, os.path.getsize(OUT) / 1e6, 'MB')


if __name__ == '__main__': main()
