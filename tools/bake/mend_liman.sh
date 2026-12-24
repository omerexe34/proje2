#!/bin/bash
# What was repaired in the finished kit_liman.glb after its last bake (job "mend liman", every step in place): run it again when a set was baked anew without these repairs.
set -e; cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"; P="${BAKE_PY:-python3} -W ignore tools/bake"; O=$(stat -c %s assets/models/kit_liman.glb); mkdir -p tmp/made
$P/graft.py assets/models/kit_liman.glb drop=quarter_l,quarter_r,spine_24,jersey_barrier,pallet_stack_ramp,wall_ride_12,quay_wall_a,quay_wall_b,lighthouse,seagull,seagull_b      # no trail uses them: 11 models, 3 pictures
$P/replate.py assets/models/kit_liman.glb look=tmp/made                                          # tread plates of kicker_steel and container_ramp: sharp lenses, bolts, rust only at the edges
$P/nudge.py kit_liman warehouse_b "x=10.96:11.73 y=-.90:-.14 z=-.02:1.10 > x+=.37"               # the red drum stands wholly on the loading platform (terraces.js)
$P/unfight.py kit_liman models=warehouse_a                                                       # doubled faces that flickered
$P/close.py kit_liman models=flatbed_truck,flatbed_low,pallet_stack,forklift,container_ramp,sign_ramp min=60 each=6      # backs where one looked through (through.py). Not for buildings and containers: their coarse version for afar is made of the whole list, with backs in it roofs and sides fell away (check: job lods)
$P/through.py kit_liman min=60 | tail -8; $P/flicker.py kit_liman models=warehouse_a,warehouse_b,flatbed_truck,container_ramp,kicker_steel min=20 | tail -8
echo "kit_liman.glb: $O → $(stat -c %s assets/models/kit_liman.glb) bytes"
