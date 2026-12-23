#!/bin/bash
# Builds bike files, all at the same time:   bash tools/blender/bikes.sh parts,v,dh,t,c     → assets/models/bike_<name>.glb, tmp/made/build_<name>.txt
# parts = what all bikes share (bike.py --shared). Needs Blender as a module (bpy 5.3.1, python 3.13); BIKE_CACHE = folder for finished steps, so that a second run only builds what has changed.
cd "$(dirname "$0")/../.." || exit 1; PY=${BAKE_PY:-python3}; export BIKE_CACHE=${BIKE_CACHE:-$PWD/tmp/bike_cache}; mkdir -p tmp/made "$BIKE_CACHE"; bad=
$PY -c 'import bpy' 2> /dev/null || { $PY -m pip install -q bpy==5.3.1 matplotlib && sudo apt-get install -y -qq libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libegl1 libsm6 libxkbcommon0 > /dev/null 2>&1; $PY -c 'import bpy' || exit 1; }
p=(); for f in ${1//,/ }; do case $f in parts) a=(tools/blender/bike.py --shared --parts wheels,drivetrain,brakes,fork,cockpit);; *) a=("tools/blender/bike_$f.py");; esac; $PY "${a[@]}" > "tmp/made/build_$f.txt" 2>&1 & p+=($!); done
for q in "${p[@]}"; do wait "$q" || bad=1; done; tail -n 4 tmp/made/build_*.txt; [ -z "$bad" ]
