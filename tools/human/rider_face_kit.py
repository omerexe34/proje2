"""Takes the old faces and ears (face_<rider>, ears_<rider>) out of the headgear kit: the riders' heads are files of their own now (assets/models/face_<rider>.glb). Everything else keeps its bytes, a second run finds nothing.
    $BAKE_PY tools/human/rider_face_kit.py [assets/models/gear_head.glb]"""
import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'blender')]
from rider_a_round import File


def textures(m):
    """All places in a material that name a picture."""
    if isinstance(m, dict):
        for k, v in m.items():
            if k.endswith('Texture') and isinstance(v, dict) and 'index' in v: yield v
            else: yield from textures(v)
    elif isinstance(m, list):
        for v in m: yield from textures(v)


def strip(path):
    f = File(path); j = f.j; old = os.path.getsize(path); keep = [i for i, n in enumerate(j['nodes']) if not n.get('name', '').startswith(('face_', 'ears_'))]
    if len(keep) == len(j['nodes']): print(path, 'nothing left to take out'); return
    assert not j.get('skins') and not j.get('animations') and not any(n.get('children') for n in j['nodes']), 'a kit of single things was expected'

    def shrink(kind, used):
        used = sorted(used); j[kind] = [j[kind][i] for i in used]; return {o: n for n, o in enumerate(used)}
    N = shrink('nodes', keep)
    for s in j['scenes']: s['nodes'] = [N[i] for i in s['nodes'] if i in N]
    M = shrink('meshes', {n['mesh'] for n in j['nodes'] if 'mesh' in n})
    for n in j['nodes']:
        if 'mesh' in n: n['mesh'] = M[n['mesh']]
    P = [p for m in j['meshes'] for p in m['primitives']]; Q = shrink('materials', {p['material'] for p in P if 'material' in p})
    for p in P:
        if 'material' in p: p['material'] = Q[p['material']]
    T = shrink('textures', {t['index'] for t in textures(j['materials'])})
    for t in textures(j['materials']): t['index'] = T[t['index']]
    src = [d for t in j['textures'] for d in [t, *t.get('extensions', {}).values()] if 'source' in d]; I = shrink('images', {d['source'] for d in src})
    for d in src: d['source'] = I[d['source']]
    lists = [d for p in P for d in [p['attributes'], *p.get('targets', [])]]; A = shrink('accessors', {a for d in lists for a in d.values()} | {p['indices'] for p in P if 'indices' in p})
    for d in lists:
        for k in d: d[k] = A[d[k]]
    for p in P:
        if 'indices' in p: p['indices'] = A[p['indices']]
    holders = [a for a in j['accessors'] if 'bufferView' in a] + [i for i in j['images'] if 'bufferView' in i]; used = sorted({h['bufferView'] for h in holders}); f.bin = [f.bin[i] for i in used]; V = shrink('bufferViews', used)
    for h in holders: h['bufferView'] = V[h['bufferView']]
    f.save(path); print(path, old // 1024, '→', os.path.getsize(path) // 1024, 'KB,', len(N), 'things left')


if __name__ == '__main__': strip(sys.argv[1] if len(sys.argv) > 1 else 'assets/models/gear_head.glb')
