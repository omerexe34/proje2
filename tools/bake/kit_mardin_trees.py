"""Lighter versions of the olive tree in its round trough for kit_mardin (fartree.py with two differences: more of the triangles for trunk, earth and trough, and the plain core of the trough, dark
because it was baked behind the stones, takes the colour of the stones in front of it). From the main folder: python tools/bake/kit_mardin_trees.py .56 .62 kit_mardin olive_tree far=820 mini=330"""
import sys, numpy as np
c = np.cross; np.cross = lambda a, b, **k: np.asarray(a)[..., 0] * np.asarray(b)[..., 1] - np.asarray(a)[..., 1] * np.asarray(b)[..., 0] if np.shape(a)[-1] == 2 else c(a, b, **k)
sys.path.insert(0, 'tools/bake'); a, m = sys.argv[1:3]; sys.argv = ['fartree.py'] + sys.argv[3:]; s = open('tools/bake/fartree.py').read()
def plain(V, I, R, uv, pic, P, S, J):
    al = pic[0]; H, W = al.shape[:2]; low = V[V[:, 2] < .25]; mid = (low.min(0) + low.max(0))[:2] / 2
    def side(p, t):
        q = p[t]; n = c(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); ar = np.linalg.norm(n, axis=1) + 1e-12; m = q.mean(1); d = m[:, :2] - mid; r = np.linalg.norm(d, axis=1) + 1e-9; return (n[:, :2] * d).sum(1) / ar / r, r, m, ar
    o, r, m, ar = side(V, I); R0 = np.percentile(np.linalg.norm(low[:, :2] - mid, axis=1), 99); g = uv[I].mean(1); col = al[np.clip((g[:, 1] * H).astype(int), 0, H - 1), np.clip((g[:, 0] * W).astype(int), 0, W - 1), :3].mean(1)
    st = np.nonzero((o > .8) & (r > .93 * R0) & (m[:, 2] < .6) & (ar > np.percentile(ar[(o > .8) & (r > .93 * R0) & (m[:, 2] < .6)], 60)))[0]; st = st[col[st] > np.median(col[st]) * .9]
    o2, r2, m2, _ = side(P, J); g2 = uv[S][J].mean(1); col2 = al[np.clip((g2[:, 1] * H).astype(int), 0, H - 1), np.clip((g2[:, 0] * W).astype(int), 0, W - 1), :3].mean(1); top = m[st][:, 2].max(); core = np.nonzero((o2 > .5) & (r2 > .75 * R0) & (r2 < 1.1 * R0) & (m2[:, 2] < top + .05) & (col2 < .8 * np.median(col[st])))[0]
    print(f'    trough: radius {R0:.2f}, {len(st)} stones to ask (brightness {np.median(col[st]):.2f}), {len(core)} dark triangles of the core (brightness {np.median(col2[core]) if len(core) else 0:.2f}) take their colour'); UV = R[S].copy(); J = J.copy()
    for t in core:
        k = st[np.argmin(((m[st] - m2[t]) ** 2).sum(1))]; P = np.concatenate([P, P[J[t]]]); S = np.concatenate([S, [I[k, 0]] * 3]); UV = np.concatenate([UV, np.repeat(np.round(R[I[k]].astype(float).mean(0))[None], 3, 0).astype(R.dtype)]); J[t] = [len(P) - 3, len(P) - 2, len(P) - 1]
    u, q = np.unique(J, return_inverse=True); return P[u], S[u], q.reshape(-1, 3), UV[u]
def sub(o, n):
    global s; assert s.count(o) == 1, o; s = s.replace(o, n)
sub('(.26 if few else .30)', f'({m} if few else {a})'); sub('def put_in(p, i, as_, P, S, J, X, k):', 'def put_in(p, i, as_, P, S, J, X, k, UV=None):'); sub("pos if a == 'POSITION' else F.raw(j)[0][S]", "pos if a == 'POSITION' else UV if a == 'TEXCOORD_0' and UV is not None else F.raw(j)[0][S]")
sub('P, S, J = lighter(V, uv, I, pic, goal, grow, err, thin, few); put_in(p, i, as_, P, S, J, X, k)', 'P, S, J = lighter(V, uv, I, pic, goal, grow, err, thin, few); P, S, J, UV = plain(V, I, R, uv, pic, P, S, J); put_in(p, i, as_, P, S, J, X, k, UV)')
exec(compile(s, 'tools/bake/fartree.py', 'exec'), {'__name__': '__main__', '__file__': 'tools/bake/fartree.py', 'plain': plain})
