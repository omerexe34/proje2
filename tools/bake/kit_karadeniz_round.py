"""Reflections for things that stand turned in every direction (stones in the stream, sacks, baskets of the cable that run both ways): `bake` and `bake_many` with an
eye on the own side of each face. bake.bake() knows one eye only, behind the rider: faces that look away from it would get the full mirror of the sky, pale and
blotchy as soon as the map turns the model round. What the one eye sees well keeps its reflections, so the front looks the same as before."""
import inspect
import numpy as np
import bake as K


def own_side(eye, wo, P, N):
    """The point from which the light mirrored at P (normals N, rounded) is seen, as an offset to the mean of `eye`."""
    e = np.asarray(eye, np.float32).mean(0); v = e + wo - P; v /= np.linalg.norm(v, axis=1, keepdims=True); w = K.step01((v * N).sum(1), 0., .25)[:, None]
    h = np.column_stack([N[:, :2] / np.maximum(np.linalg.norm(N[:, :2], axis=1, keepdims=True), 1e-3) * 14., np.full(len(N), 4.)]); h /= np.linalg.norm(h, axis=1, keepdims=True)
    v = w * v + (1 - w) * h; return (v / np.linalg.norm(v, axis=1, keepdims=True) * 15. + P - e).astype(np.float32)


def _variant():
    a = '        v = np.asarray(eye, np.float32).mean(0) + wo - q.P[k]; v /='; s = inspect.getsource(K.bake); assert s.count(a) == 1, 'bake.bake has changed: look for the place where the eye of the reflections is set'
    ns = dict(K.__dict__, own_side=own_side); exec(compile(s.replace(a, '        wo = own_side(eye, wo, q.P[k], lNG[k])\n' + a), K.__file__, 'exec'), ns); return ns['bake']


def _with(f, *a, **k):
    old = K.bake; K.bake = _variant()
    try: return f(*a, **k)
    finally: K.bake = old


def bake(*a, **k): return _with(lambda *x, **y: K.bake(*x, **y), *a, **k)
def bake_many(*a, **k): return _with(K.bake_many, *a, **k)
