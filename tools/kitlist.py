"""What is in a kit: python3 tools/kitlist.py assets/models/kit_balat.glb"""
import json, struct, sys
for p in sys.argv[1:]:
    b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; g = json.loads(b[20:20 + n]); print(p, len(b) // 1024, 'KB', [i.get('name', '') for i in g.get('images', [])][:4])
    def tris(i): N = g['nodes'][i]; t = sum(g['accessors'][q['indices']]['count'] // 3 for q in g['meshes'][N['mesh']]['primitives']) if 'mesh' in N else 0; return t + sum(tris(c) for c in N.get('children', []))
    for i in g['scenes'][0]['nodes']: N = g['nodes'][i]; e = N.get('extras', {}); print(f"  {N['name']:22}{tris(i):6}  " + ' '.join(f'{k}={v}' for k, v in e.items() if k in ('w', 'h', 'd', 'door', 'top', 'wall'))[:120])
