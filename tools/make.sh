#!/bin/bash
# One piece of heavy computing for the game: at home, or on a machine of GitHub (.github/workflows/assets.yml), several at the same time.
#   sky <look>            sky and far world                          → assets/sky/<look>.webp
#   tiles <look> a b …    surfaces of a map                      → assets/tiles/<look>/   (karadeniz, kapadokya)
#   light <trail>         sun, shadows, light of the whole trail     → assets/levels/<trail>/strip.webp, light.json
#   mirror <trail>        what puddles and wet asphalt show (needs sky and light)
#   relight <trail> x1,x2 light and mirror (after a change of the trail), pictures of a ride
#   trail <trail> x1,x2   sky, light, mirror, pictures of the menu, pictures of a ride
#   gate <look>, play <look>      tunnel, obstacles                  → assets/models/kit_gate_<look>.glb, kit_play_<look>.glb
#   street <look>         furniture of the street, race dressing     → assets/models/kit_street_<look>.glb   (uludag: also kit_uludag.glb)
#   menu <trail>          pictures of the menu                       → assets/ui/hero/
#   shots all             pictures of the articles for the shop       → assets/ui/items.webp, src/ui/shots.js
#   trim all              leaf cards pulled in to what is painted    → assets/models/trim.bin   (or: trim kit_uludag kit_play_balat …)
#   ride <trail> x1,x2,… [quality] [dpr]        pictures of a ride   → tmp/made/       (also things, way, rear, clicks, calls, garage, frames, pools, memory, story, flaws: see tools/try/)
# Needs node, playwright and Python with tools/bake/requirements.txt (BAKE_PY: which Python).
set -e; cd "$(dirname "$0")/.."; export BAKE_PY="${BAKE_PY:-python3}"; mkdir -p tmp/made; what=$1; id=$2; shift 2
case $what in
  sky) case $id in uludag|sarialan) $BAKE_PY -W ignore tools/bake/kit_uludag_sky.py $id;; karadeniz|kapadokya) $BAKE_PY -W ignore tools/bake/${id}_sky.py "$@";; *) $BAKE_PY -W ignore tools/bake/far.py $id --sky;; esac;;
  tiles) $BAKE_PY -W ignore tools/bake/${id}_tiles.py "$@";;
  light) node tools/level.mjs $id "$@";;
  mirror) node tools/probes.mjs $id "$@";;
  relight) bash tools/make.sh light $id; bash tools/make.sh mirror $id; [ -n "$1" ] && bash tools/make.sh ride $id "$@";;
  trail) bash tools/make.sh sky $id; bash tools/make.sh light $id; bash tools/make.sh mirror $id; bash tools/make.sh menu $id; bash tools/make.sh ride $id "$@";;
  gate) $BAKE_PY -W ignore tools/bake/kit_gate.py --look $id --sheet tmp/made;;
  play) $BAKE_PY -W ignore tools/bake/kit_play.py --look $id --sheet tmp/made;;
  street) sets() { local p=() g; for g in "${@:2}"; do $BAKE_PY -W ignore $1 --cache tmp/kit --sets $g & p+=($!); done; for g in "${p[@]}"; do wait $g; done; }          # three sets at the same time
    sets "tools/bake/kit_street.py --look $id --bake" kickers,garage,gates,hut,race lights,plants,market,corner,cycles,cross hang,cars,vans,trucks,minibus,tram,walls; $BAKE_PY -W ignore tools/bake/kit_street.py --look $id --cache tmp/kit --export --sheet tmp/made
    if [ $id = uludag ]; then sets tools/bake/kit_uludag.py firs,slab,kickers,hut_b leaves,rocks,log,bridge,gates,hut_a under,cliff,barn,hut_c,cable,props; $BAKE_PY -W ignore tools/bake/kit_uludag.py --cache tmp/kit --export; fi;;
  menu) node tools/heroes.mjs only=$id "$@";;
  spots) node tools/heroes.mjs try=$id "$@"; cp tmp/hero/* tmp/made/;;
  ride) node tools/try/ride.mjs $id "$@";;
  things) node tools/try/things.mjs tmp/made/things_$id $id "$@";;
  way) node tools/try/way.mjs tmp/made/way_${id}_$1 $id "$@";;
  rear) node tools/try/mirror.mjs tmp/made/rear_${id}_$1 $id "$@";;
  clicks) node tools/try/clicks.mjs tmp/made/clicks_$id ${id%x*} ${id#*x} "$@";;
  calls) node tools/try/calls.mjs $id "$@";;
  garage) node tools/try/garage.mjs tmp/made/garage_$id $id "$@";;
  frames) node tools/try/frames.mjs $id "$@";;
  shots) node tools/shots.mjs;;
  seen) node tools/seen.mjs $id;;                            # from where the models of a trail are seen → tmp/made/seen_<trail>.json, then at home: node tools/seen.mjs join …
  trim) node tools/trim.mjs $([ $id = all ] || echo $id "$@");;
  pools) node tools/try/pools.mjs $id "$@";;
  memory) node tools/try/memory.mjs $id "$@";;
  story) node tools/try/story.mjs $id "$@";;
  flaws) node tools/try/flaws.mjs $id "$@";;
<<<<<<< Updated upstream
  sound) node tools/try/sound.mjs $id "$@";;                 # sound balat [way=chase] [secs=60]: the whole sound of a ride, measured
||||||| Stash base
=======
  look) node tools/try/look.mjs $id "$@";;                    # pictures from anywhere, see there
>>>>>>> Stashed changes
  raw) node tools/mobile/raw.mjs only=$id "$@";;              # raw 01 [shapes=phone] [small=1]: pictures for the stores → store/raw/
  *) echo "unknown: $what"; exit 2;;
esac
