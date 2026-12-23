#!/bin/bash
# After kit_liman.py or kit_port.py has baked the harbour kits anew: makes the finished files light and paints the container roofs. Always from FRESHLY baked kits, not from finished ones (flatbed_low would be there twice).
#   BAKE_PY=… bash tools/bake/harbour_light.sh        assets/models/kit_liman.glb and kit_port.glb are replaced; afterwards: node tools/kits.mjs; make.sh through liman port; peaks tersane,liman medium race
# 1 ribs.py: corrugated sides are one rectangle each (the ribs are in the picture)   2 lighter.py: small things, 3 cm   3 unseen.py: what no camera reaches; flatbed_low = the lorry on the lower yard as one sees it from above
# 4 box_roof.py: roofs of the containers   5 one_picture.py: containers and small things in one picture each   then unseen.py twice=1: posts, dock floor and wall strips that lay twice in one plane (they flickered)   6 far_seen.py: which triangles of the far port can be seen from Liman and Tersane (three minutes)
set -e; cd "$(dirname "$0")/../.."; P=${BAKE_PY:-python3}; T=$(mktemp -d); K=assets/models/kit_liman.glb; F=assets/models/kit_port.glb; ALL=-14,-8,-4,-1.5
$P tools/bake/ribs.py $K out=$T/1.glb; $P -W ignore tools/bake/lighter.py $T/1.glb out=$T/2.glb models=container_40,container_20,container_20b,container_open,container_ramp,barrels,forklift,tyre_stack; $P -W ignore tools/bake/lighter.py $T/2.glb out=$T/3.glb models=flatbed_truck most=0.05
$P tools/bake/unseen.py $T/3.glb out=$T/4.glb models=container_40,container_20,container_20b around=-6,-3,-1 px=8 pins=0.03,0.04,0.13; $P tools/bake/unseen.py $T/4.glb out=$T/5.glb models=container_open,container_ramp,barrels,forklift,tyre_stack,flatbed_truck,crane_portal around=$ALL
$P tools/bake/unseen.py $T/5.glb out=$T/6.glb models=flatbed_truck from=low as=flatbed_low px=1.5; $P tools/bake/box_roof.py $T/6.glb out=$T/7.glb quality=98; $P tools/bake/one_picture.py $T/7.glb out=$T/8.glb quality=80
$P tools/bake/unseen.py $T/8.glb out=$T/9.glb twice=1 models=container_40,container_20,container_20b,container_open,container_ramp,flatbed_truck,forklift,warehouse_a,warehouse_b,harbour_office,crane_tower; $P -W ignore tools/bake/lighter.py $T/9.glb out=$T/10.glb models=container_20 most=0.045
$P tools/bake/ribs.py $F out=$T/p1.glb; $P tools/bake/unseen.py $T/p1.glb out=$T/p2.glb models=gantry around=-3,-1 px=1; $P -W ignore tools/bake/lighter.py $T/p2.glb out=$T/p3.glb models=gantry; $P tools/bake/unseen.py $T/p3.glb out=$T/p5.glb twice=1 models=gantry; $P tools/bake/far_seen.py $T/p5.glb out=$T/p4.glb
# light: drawn as one list whatever the distance, one call less each. The lorry of the yard is not ridden on
$P - $T/10.glb $K $T/p4.glb $F <<'P'
import json, struct, sys
for a, b in (sys.argv[1:3], sys.argv[3:5]):
    d = open(a, 'rb').read(); n = struct.unpack('<I', d[12:16])[0]; J = json.loads(d[20:20 + n])
    for q in J['nodes']:
        if q['name'] in ('flatbed_low', 'lamp_mast', 'gantry'): q.setdefault('extras', {})['light'] = True
        if q['name'] == 'flatbed_low': q['extras'].pop('top', None); q['extras'].pop('surf', None); q['extras']['kind'] = 'prop'
    j = json.dumps(J, separators=(',', ':'), ensure_ascii=False).encode(); j += b' ' * (-len(j) % 4); r = d[20 + n:]; open(b, 'wb').write(struct.pack('<III', 0x46546C67, 2, 20 + len(j) + len(r)) + struct.pack('<II', len(j), 0x4E4F534A) + j + r); print(b, len(d), 'bytes')
P
rm -r "$T"
