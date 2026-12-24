#!/usr/bin/env python
"""Takes finished parts of a rider from one file into another, byte for byte (geometry, weights, pictures): when somebody else has changed the shared file meanwhile, nothing has to be baked again.

    python tools/blender/rider_a_graft.py <from.glb> <into.glb> Pants,Shoes [out.glb]        # default: writes into <into.glb>

A part that brings its own soles and socks (Shoes) takes the old ones out of `Soles` and `Body`; the arms (Arms) take theirs out of `Body`.
"""
import copy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_a_glb import bare, load, tidy


def once(g):
    """One picture that serves two purposes (shade and roughness) stays one picture: loaded once, kept once."""
    j = g.j; first = {}; data = lambda t: (lambda v: bytes(g.bin[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]))(j['bufferViews'][j['images'][j['textures'][t]['extensions']['EXT_texture_webp']['source']]['bufferView']])
    for m in j['materials']:
        for o in (m, m['pbrMetallicRoughness']):
            for v in o.values():
                if isinstance(v, dict) and 'index' in v: v['index'] = first.setdefault(data(v['index']), v['index'])
    return g


def graft(a, g, names):
    j, k = a.j, g.j; seen = {}
    def view(i):
        if i not in seen: v = j['bufferViews'][i]; o = v.get('byteOffset', 0); seen[i] = g.view(bytes(a.bin[o:o + v['byteLength']]), v.get('target'))
        return seen[i]
    def acc(i): q = copy.deepcopy(j['accessors'][i]); q['bufferView'] = view(q['bufferView']); k['accessors'].append(q); return len(k['accessors']) - 1
    def tex(i): t = j['textures'][i]; im = copy.deepcopy(j['images'][t['extensions']['EXT_texture_webp']['source']]); im['bufferView'] = view(im['bufferView']); k['images'].append(im); k['textures'].append(dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=len(k['images']) - 1)))); return len(k['textures']) - 1
    def material(i):
        m = copy.deepcopy(j['materials'][i])
        for o in (m, m['pbrMetallicRoughness']):
            for v in o.values():
                if isinstance(v, dict) and 'index' in v: v['index'] = tex(v['index'])
        k['materials'].append(m); return len(k['materials']) - 1
    bones = lambda x: [x['nodes'][i]['name'] for i in x['skins'][0]['joints']]; assert bones(j) == bones(k), 'other bones'
    for n in names:
        m = copy.deepcopy(next(m for m in j['meshes'] if m['name'] == n)); at = next((i for i, q in enumerate(k['meshes']) if q['name'] == n), None)
        for p in m['primitives']: p['attributes'] = {t: acc(v) for t, v in p['attributes'].items()}; p['indices'] = acc(p['indices']); p['material'] = material(p['material']); p['targets'] = [{t: acc(v) for t, v in q.items()} for q in p.get('targets', [])]; p['targets'] or p.pop('targets')
        if at is None: k['meshes'].append(m); k['nodes'].append(dict(name=n, mesh=len(k['meshes']) - 1, skin=0)); k['nodes'][g.root]['children'].append(len(k['nodes']) - 1)
        else: k['meshes'][at] = m
    if 'Shoes' in names: import rider_a_sneaker as SN; SN.clean(g)
    if {'Shoes', 'Pants'} & set(names): import rider_a_sneaker as SN; print('socks were outside the trousers by mm', SN.tuck(g)); SN.pack(g)
    if 'Arms' in names: bare(g)
    used = sorted({p['material'] for m in k['meshes'] for p in m['primitives']}); k['materials'] = [k['materials'][i] for i in used]
    for m in k['meshes']:
        for p in m['primitives']: p['material'] = used.index(p['material'])
    return tidy(once(g))


if __name__ == '__main__': src, dst, names = sys.argv[1:4]; out = sys.argv[4] if len(sys.argv) > 4 else dst; print(out, graft(load(src), load(dst), names.split(',')).save(out))
