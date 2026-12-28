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
#   kit <kit> a b …       only these sets of a kit (liman, port, balat, galata, mardin, uludag, kapadokya, kapadokya_things, karadeniz, karadeniz_green, street_<look>)   → tmp/made/part_<kit>_<a>.glb, to be put in with tools/bake/graft.py
#   probe <kit> [a b …]   nothing is baked: which models are open as they are built, seen from the real places of the camera (lines OPEN)
#   through <kit> …       the same for the finished files
#   menu <trail>          pictures of the menu                       → assets/ui/hero/
#   shots all             pictures of the articles for the shop       → assets/ui/items.webp, src/ui/shots.js
#   trim all              leaf cards pulled in to what is painted    → assets/models/trim.bin   (or: trim kit_uludag kit_play_balat …)
#   skin all              what every face is made of, for the fine structure near the camera → assets/models/skin.bin   (tools/bake/skin.py; after every change of a kit)
#   logic all             the whole game without a page: every way on every trail, saves, interruptions, rewards; ends with 1 when something is wrong (tools/try/logic.mjs)
#   fair all              robot hands of several skills: points, hunts, rides without an end, large goals; ends with 1 when something is unfair (tools/try/fair.mjs: fair hunts,last balat,uludag 3)
#   career average 100 3 short      a career of 100 minutes, three players (tools/economy.mjs: clever, average, child)
#   ride <trail> x1,x2,… [quality] [dpr]        pictures of a ride   → tmp/made/       (also things, way, rear, clicks, calls, garage, frames, pools, memory, story, flaws: see tools/try/)
# Needs node, playwright and Python with tools/bake/requirements.txt (BAKE_PY: which Python).
set -e; cd "$(dirname "$0")/.."; export BAKE_PY="${BAKE_PY:-python3}"; mkdir -p tmp/made; what=$1; id=$2; shift 2
case $what in
  sky) case $id in uludag|sarialan) $BAKE_PY -W ignore tools/bake/kit_uludag_sky.py $id;; karadeniz|kapadokya) $BAKE_PY -W ignore tools/bake/${id}_sky.py "$@";; *) $BAKE_PY -W ignore tools/bake/far.py $id --sky "$@";; esac;;
  tiles) $BAKE_PY -W ignore tools/bake/${id}_tiles.py "$@";;
  light) node tools/level.mjs $id "$@";;
  mirror) node tools/probes.mjs $id "$@";;
  relight) bash tools/make.sh light $id; bash tools/make.sh mirror $id; [ -n "$1" ] && bash tools/make.sh ride $id "$@";;
  trail) bash tools/make.sh sky $id; bash tools/make.sh light $id; bash tools/make.sh mirror $id; bash tools/make.sh menu $id; bash tools/make.sh ride $id "$@";;
  gate) $BAKE_PY -W ignore tools/bake/kit_gate.py --look $id --sheet tmp/made;;
  play) $BAKE_PY -W ignore tools/bake/kit_play.py --look $id --sheet tmp/made;;
  each) for j in ${id//+/ }; do bash tools/make.sh ${j//:/ }; done;;      # each flaws:galata:at=356+twins:balat: several jobs one after the other on one machine
  kits) for k in ${id//,/ }; do bash tools/make.sh kit $k "$@"; done;;      # kits street_balat,street_mardin kickers
  plays) for l in ${id//,/ }; do bash tools/make.sh play $l; done;;      # plays balat,liman
  street) sets() { local p=() g; for g in "${@:2}"; do $BAKE_PY -W ignore $1 --cache tmp/kit --sets $g & p+=($!); done; for g in "${p[@]}"; do wait $g; done; }          # three sets at the same time
    sets "tools/bake/kit_street.py --look $id --bake" kickers,garage,gates,race,straw lights,plants,market,corner,cycles,cross goods,cars,vans,trucks,minibus,tram,walls; $BAKE_PY -W ignore tools/bake/kit_street.py --look $id --cache tmp/kit --export --sheet tmp/made
    if [ $id = uludag ]; then sets tools/bake/kit_uludag.py firs,slab,kickers,hut_b leaves,rocks,log,bridge,gates,hut_a under,cliff,barn,hut_c,cable,props; $BAKE_PY -W ignore tools/bake/kit_uludag.py --cache tmp/kit --export; fi;;
  # (always with --out: without the name of a set these programs would write over the finished kit in assets/models)
  kit) f=tmp/made/part_${id}_$1.glb; d=tmp/kit/$id; a=$(IFS=,; echo "$*"); case $id in
      liman) $BAKE_PY -W ignore tools/bake/kit_liman.py "$@" --out $f;;
      port) $BAKE_PY -W ignore tools/bake/kit_port.py "$@" --parts $d --out $f;;
      balat) $BAKE_PY -W ignore tools/bake/kit_balat.py "$@" --out $f;;
      galata) $BAKE_PY -W ignore tools/bake/kit_galata.py "$@" --cache $d --out $f;;
      mardin) $BAKE_PY -W ignore tools/bake/kit_mardin.py "$@" --cache $d; $BAKE_PY -W ignore tools/bake/kit_mardin.py --pack --cache $d --out $f;;
      uludag) $BAKE_PY -W ignore tools/bake/kit_uludag.py ${a:+--sets $a} --cache $d --out $f; $BAKE_PY -W ignore tools/bake/kit_uludag.py --export --cache $d --out $f;;
      kapadokya) $BAKE_PY -W ignore tools/bake/kit_kapadokya.py "$@" --cache $d --out $f;;
      kapadokya_things|karadeniz|karadeniz_green) $BAKE_PY -W ignore tools/bake/kit_$id.py ${a:+--sets $a} --cache $d --out $f; $BAKE_PY -W ignore tools/bake/kit_$id.py --export --cache $d --out $f;;
      street_*) $BAKE_PY -W ignore tools/bake/kit_street.py --look ${id#street_} ${a:+--sets $a} --cache $d --bake; $BAKE_PY -W ignore tools/bake/kit_street.py --look ${id#street_} --cache $d --export --out $f --sheet tmp/made;;
    esac;;
  # crowd uludag,balat [only=person_a,person_c size=512] [see=all|person_a,person_a_r] [ride=90,end+0.8]: spectators → assets/models/kit_crowd_<look>.glb, then pictures of them in the game
  crowd) a=(); s=; x=; for k in "$@"; do case $k in see=*) s=${k#see=};; ride=*) x=${k#ride=};; *) a+=("$k");; esac; done; $BAKE_PY -W ignore tools/bake/kit_crowd.py ${id//,/ } jobs=4 "${a[@]}"; mkdir -p tmp/made/crowd; cp -r tmp/crowd/drape tmp/made/crowd/ 2>/dev/null || true
    [ "$s" = all ] && s=$(for k in person_a person_b person_c person_d person_e person_f person_g person_h crowd_a crowd_b crowd_c banner_a banner_b banner_c; do printf "$k,${k}_r,"; done); for k in ${id//,/ }; do [ -z "$s" ] || node tools/try/models.mjs $k only=${s%,}; [ -z "$x" ] || node tools/try/ride.mjs $k $x; done;;
  # layers crowd_uludag,crowd_mardin [rides:karadeniz,kapadokya:end+1.0:medium:2]: hidden layers of the people's clothes out of these kits (the last step of "crowd"), then other jobs on the same machine
  layers) for k in ${id//,/ }; do node tools/bake/layers.mjs assets/models/kit_$k.glb; done; for j in "$@"; do bash tools/make.sh ${j//:/ }; done;;
  people) $BAKE_PY -W ignore tools/bake/kit_crowd_photo.py tmp/made/people $id;;      # people a,b,crowd_c: photographs of spectators as they are modelled, before they are made light and baked
  probe) k=$id; BAKE_SEEN=probe bash tools/make.sh kit $k "$@"; rm -rf tmp/kit/$k tmp/made/part_${k}_*.glb;;
  through) $BAKE_PY -W ignore tools/bake/through.py $(for k in $id "$@"; do case $k in *=*) echo $k;; *) echo kit_$k;; esac; done);;
  fight) $BAKE_PY -W ignore tools/bake/fight.py $(for k in $id "$@"; do case $k in *=*) echo $k;; *) echo kit_$k;; esac; done);;      # fight galata balat min=60: faces in one plane, which flicker
  mend) bash tools/bake/mend_$id.sh 2>&1 | tee tmp/made/mend_$id.txt; [ -z "$1" ] || { node tools/kits.mjs > /dev/null; for t in ${1//,/ }; do bash tools/make.sh ride $t "${@:2}"; done; bash tools/make.sh lods $1 show=12; };;      # mend liman [liman,tersane 217,454 medium 2]: repairs of the finished kit without a new bake, then rides with it
  replate) $BAKE_PY -W ignore tools/bake/replate.py assets/models/kit_$id.glb look=tmp/made "$@";;      # replate liman: the tread plates of the steel ramps (tools/bake/tread.py) painted anew in the finished kit
  unfight) $BAKE_PY -W ignore tools/bake/unfight.py $(for k in $id "$@"; do case $k in *=*) echo $k;; *) echo kit_$k;; esac; done);;      # unfight galata [models=a,b]: … and lifts the smaller of two such faces by a millimetre (then simple anew)
  blackover) $BAKE_PY -W ignore tools/bake/blackover.py $(for k in $id "$@"; do case $k in *=*) echo $k;; *) echo kit_$k;; esac; done);;      # blackover balat galata: dark faces lying above lit ones (black patches on a roof)
  flicker) $BAKE_PY -W ignore tools/bake/flicker.py $(for k in $id "$@"; do case $k in *=*) echo $k;; *) echo kit_$k;; esac; done);;      # flicker balat galata min=100: which of them show two different pictures there
  menu) node tools/heroes.mjs only=$id "$@";;
  spots) node tools/heroes.mjs try=$id "$@"; cp tmp/hero/* tmp/made/;;
  truth) node tools/try/truth.mjs $id "$@";;           # truth fener 60,190,284,454 [n=4] | truth fener 20,700 run=6: does the chip really hold the pictures and numbers the short way believes it holds?
  culprit) node tools/try/culprit.mjs $id "$@";;       # culprit fener 60,190,284,454 0.02,0.60,0.18,0.20 [only=side_wall_9]: which thing draws a wrong colour in this part of the picture, and what changed about it
  stand) node tools/try/stand.mjs $id;;      # stand balat,mardin: which spectators stand in the stone (steps, terraces, crates)
  ride) node tools/try/ride.mjs $id "$@";;
  rides) for t in ${id//,/ }; do node tools/try/ride.mjs $t "$@"; done;;      # rides balat,fener 60,200,end+1 medium 1.6: the same places of several trails
  kitride) s=$1; t=$2; bash tools/make.sh kit $id ${s//+/ }; $BAKE_PY tools/bake/graft.py assets/models/kit_$id.glb tmp/made/part_${id}_${s%%+*}.glb; node tools/kits.mjs; bash tools/make.sh rides $t "${@:3}";;      # kitride street_balat plants+cross balat,fener 60,200 medium 1.6: how newly baked sets look in the ride, before anything is pushed
  # wave galata a+b+c [trail 60,200 medium 2 hud=0]: bakes sets of a kit, makes them light, moves doubled faces apart, counts holes → tmp/made/done_<kit>_<a>.glb (graft.py puts it into the kit), then pictures of a ride with them
  wave) g=assets/models/kit_$id.glb; f=tmp/made/part_${id}_${1%%+*}.glb; bash tools/make.sh kit $id ${1//+/ }; n=$($BAKE_PY tools/bake/graft.py $f names=1); $BAKE_PY tools/bake/graft.py $g $f; $BAKE_PY -W ignore tools/bake/lighter.py $g models=$n; $BAKE_PY -W ignore tools/bake/unfight.py kit_$id models=$n; $BAKE_PY -W ignore tools/bake/unfight.py kit_$id models=$n near=3 lift=5; $BAKE_PY -W ignore tools/bake/through.py kit_$id models=$n min=60 || true
    $BAKE_PY tools/bake/graft.py $g out=tmp/made/done_${id}_${1%%+*}.glb only=$n > /dev/null; rm -f $f; node tools/kits.mjs; [ -z "$2" ] || bash tools/make.sh rides "${@:2}"; git checkout -q -- $g;;
  repaint) g=; [ -z "$2" ] || { d=tmp/oldgen/$2; mkdir -p $d; git fetch -q --depth 1 origin $2; git archive $2 tools/bake | tar -x -C $d; cp tools/bake/{surf,trace,bake}.py $d/tools/bake/; ln -sfn $PWD/src $d/src; ln -sfn $PWD/assets $d/assets; g=gen=$d/tools/bake; }; $BAKE_PY -W ignore tools/bake/repaint.py ${1//+/,} kit=$id $g;;      # repaint galata galata_c+galata_g [commit of the generator they were baked from]: new pictures under the same shapes → tmp/made/paint/*.webp; in with repaint.py put
  keep) $BAKE_PY tools/bake/keep.py assets/models/kit_street_$id.glb; bash tools/make.sh rides "$@";;      # keep istanbul karakoy 439 medium 2: the lamps of parked cars stay in their simpler shapes, how that looks
  plants) s=$1; t=$2; n=${s//+/,}; n=${n//garden_walls/garden_wall_a,stair_wall}; g=assets/models/kit_$id.glb; for m in ${s//+/ }; do c=; [ $m = garden_walls ] && c=59d84c27fbfb956b5886a6d016245d90c9cd996c; [ $id = galata ] && case $m in *_night) ;; galata_d) c=f06ef69cd66e29be4ee3751d19737c0422b1dc39;; *) c=ba3f4120d759633d500f3f05aefe94c50ad0113f;; esac; [ -n "$c" ] && [ ! -d tmp/oldgen/$c ] && { mkdir -p tmp/oldgen/$c; git fetch -q --depth 1 origin $c; git archive $c tools/bake | tar -x -C tmp/oldgen/$c; }; f=tmp/made/plants_$m.glb; $BAKE_PY -W ignore tools/bake/house_plants.py $m kit=$id ${c:+gen=tmp/oldgen/$c/tools/bake} out=$f && $BAKE_PY tools/bake/graft.py $g $f; done; [ $id = balat ] || $BAKE_PY -W ignore tools/bake/lighter.py $g models=$n; $BAKE_PY -W ignore tools/bake/unfight.py kit_$id models=$n; $BAKE_PY -W ignore tools/bake/through.py kit_$id models=$n; cp $g tmp/made/; node tools/kits.mjs; for q in ${t//+/ }; do bash tools/make.sh ride ${q%%:*} ${q#*:} "${@:3}"; done;;      # plants balat house_a+cafe balat:140,150+fener:90 medium 2 hud=0: houses with new plants (tools/bake/house_plants.py), finished and seen in the ride; those of kit_galata out of the generators they were baked from
  feel) node tools/try/feel.mjs tmp/made/feel_${id}_$1 $id "$@";;      # feel balat race t0.5,x404:3:4,land*-0.2:8:4 medium 1 crash=62: how a ride feels, in numbers and series of pictures
  things) node tools/try/things.mjs tmp/made/things_$id $id "$@";;
  horizon) node tools/try/horizon.mjs $id "$@";;          # horizon balat,fener n=8 plates=1: sky and far world as the rider and the mirror see them
  models) node tools/try/models.mjs $id "$@";;             # every model near the way, close up as the player sees it → sheets
  way) node tools/try/way.mjs tmp/made/way_${id}_$1 $id "$@";;
  one) node tools/try/one.mjs $id out=tmp/made/one "$@";;      # one v,t,dh,c [quality=low] [ride=balat] [garage=bike@-60]: is the bike in one piece (src/render/bikeOne.js) the same as its parts drawn one by one
  rear) node tools/try/mirror.mjs tmp/made/rear_${id}_$1 $id "$@";;
  rears) node tools/try/rears.mjs tmp/made/rears_$id.png $id "$@";;      # rears balat [way=chase] [every=0.35] [log=1]: everything the mirror shows in one ride, on one sheet
  clicks) node tools/try/clicks.mjs tmp/made/clicks_$id ${id%x*} ${id#*x} "$@";;
  calls) node tools/try/calls.mjs $id "$@";;
  joined) $BAKE_PY tools/bake/one_picture.py assets/models/kit_$id.glb; node tools/kits.mjs; bash tools/make.sh "$@";;      # joined street_balat peaks balat medium race: a kit with its pictures put together (tools/bake/one_picture.py) in any other job, before anything is pushed
  bump) node tools/try/bump.mjs $id;;      # bump balat,fener: what pokes into the parked cars, and what keeps more of them away
  slow) node tools/try/slow.mjs $id "$@";;      # slow karakoy medium chase: which things still go three.js's own long way
  prof) node tools/try/prof.mjs $id "$@";;      # prof balat medium 1800 [chase]: which functions take the time of the page while riding
  cost) node tools/try/cost.mjs $id "$@";;      # cost balat 60,300 medium [group=regex]: what the page saves when a group of things is not drawn
  lists) node tools/try/lists.mjs $id "$@";;      # lists karakoy 60 medium chase: how often the list of what is drawn is made anew while riding, and by whom
  names) node tools/try/names.mjs $id "$@";;      # names balat 60 medium chase: how many commands go to the chip per picture, and which numbers
  same) node tools/try/same.mjs $id "$@";;
  plain) node tools/try/plain.mjs $id "$1" "$2" "${3:--}" "${4:--}" tmp/made/plain;;      # plain balat medium 60,300 chase defne: shaders whose common numbers lie in one block against the shaders as they are written (way, rider: - = none)
  simple) if [ "$1" = check ]; then      # simple balat | simple balat medium,low riders|helmets|bikes: simplified versions worked out beforehand; then at home: node tools/simple.mjs join <folder>. simple balat check: how much faster a trail is loaded with them
      node tools/simple.mjs part $id medium; (cd /opt/node-tools && npm i --silent meshoptimizer > /dev/null); node tools/simple.mjs join tmp/made; for k in 1 2 3; do node tools/simple.mjs check $id; mv assets/models/simple.bin tmp/simple.bin; node tools/simple.mjs check $id; mv tmp/simple.bin assets/models/simple.bin; done
    else node tools/simple.mjs part $id "$@"; fi;;
  still) node tools/try/still.mjs $id "$@";;      # still balat defne chase 1500: is every part of rider and folk where it belongs in every picture
  garage) node tools/try/garage.mjs tmp/made/garage_$id $id "$@";;
  frames) node tools/try/frames.mjs $id "$@";;
  shots) node tools/shots.mjs;;
  seen) node tools/seen.mjs $id;;                            # from where the models of a trail are seen → tmp/made/seen_<trail>.json, then at home: node tools/seen.mjs join …
  trim) node tools/trim.mjs $([ $id = all ] || echo $id "$@");;
  skin) $BAKE_PY -W ignore tools/bake/skin.py $id "$@";;      # skin all: build + join; skin build balat …: only the faces; skin join: only the file
  pools) node tools/try/pools.mjs $id "$@";;
  peaks) for t in ${id//,/ }; do node tools/try/peaks.mjs $t "$@"; done;;      # peaks uludag,liman medium race: how many pictures of a ride are over the limits, where, and by what
  harbour) bash tools/bake/harbour_light.sh; node tools/kits.mjs;;      # harbour x: after a new bake of kit_liman or kit_port: makes them light, paints the container roofs, works out the far port (six minutes)
  lighter) $BAKE_PY -W ignore tools/bake/lighter.py assets/models/kit_$id.glb "$@";;      # lighter galata out=tmp/made/x.glb: finished houses and roofs with fewer triangles where nobody comes near, pictures unchanged
  worth) node tools/try/worth.mjs $id "$@";;                 # worth karakoy 242,181: for every draw call of the main picture its triangles, and how many points of the picture change without it
  memory) node tools/try/memory.mjs $id "$@";;
  story) node tools/try/story.mjs $id "$@";;
  logic) node tools/try/logic.mjs $id "$@";;
  fair) node tools/try/fair.mjs $id "$@";;
  career) node tools/economy.mjs $id "$@";;
  stops) node tools/try/stops.mjs $id "$@";;
  first) node tools/try/first.mjs tmp/made/first_$id "$@";;   # first new rides=3 [w=360 h=640 …]: the first rides of a newcomer, every message with its time and picture
  firsts) node tools/try/firsts.mjs $id "$@";;
  app) (cd mobile && npm ci --no-audit --no-fund > /dev/null && node build.mjs) && node tools/try/app.mjs mobile/www "$id";;         # app balat,liman: the packed app as in the stores, played like on a phone
  monkey) node tools/try/monkey.mjs "$id" "$@";;                      # monkey balat seeds=1,2 steps=160: a random walk through all pages and rides, every step checked
  leak) node tools/try/leak.mjs "$id" "$@";;                          # leak balat,mardin,uludag rounds=3 [garage=1]: trails in turn, does anything stay behind?
  retain) NODE_OPTIONS=--max-old-space-size=12000 node tools/try/retain.mjs "$id" "$@";;   # retain balat,fener [garage=1] [classes=City,Hero,Showroom]: who holds on to what is gone
  ends) node tools/try/ends.mjs "$id" shots=tmp/made/ends "$@";;        # ends balat [riders=kaan,baran] [bikes=dh,v,t,c]: how he sits at the start and after the finish, on his own bike, out of the workshop, on a lent one
  hour) node tools/try/hour.mjs tmp/made/hour_$id $id "$@";;           # hour 412x915 [parts=start,ways,tour,test,pages,caught] [notch=59,34]: all screens of the first hour, what is cut off, too small, on top of each other
  lost) node tools/try/lost.mjs $id "$@" out=tmp/made;;
  paint) node tools/try/paint.mjs $id "$@";;
  trash) node tools/try/trash.mjs $id "$@";;                 # trash balat chase: who leaves garbage behind while riding, by function
  loading) node tools/try/loading.mjs $id "$@";;             # loading balat medium 4: where the page stands still while it loads, on a phone 4 times slower
  limits) node tools/try/limits.mjs $id "$@";;               # limits balat medium chase: do all shaders fit on the smallest chip of OpenGL ES 3.0
  lods) node tools/try/lods.mjs $id "$@" | tee tmp/made/lods.txt;;          # lods liman only=warehouse_b show=4: are the lighter versions for afar still the same thing?
  flaws) node tools/try/flaws.mjs $id "$@";;
  weights) node tools/try/weights.mjs riders=$id "$@";;             # weights kaan,defne [bikes=dh]: do the shares of the bones make 1 at every point, whatever the rider wears?
  lods|farbox|twins|twice|who|rays|share|backs) node tools/try/$what.mjs $id "$@";;
  foe) node tools/try/foe.mjs $id "$@";;                      # foe balat [medium] [2]: the rival right before the lens, in the line of sight, level
  folks) $BAKE_PY -c 'import bpy' 2> /dev/null || { $BAKE_PY -m pip install -q bpy==5.3.1 && sudo apt-get install -y -qq libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libegl1 libsm6 libxkbcommon0 > /dev/null 2>&1; }      # folks dayi [look], folks teyze [look]: bakes assets/models/folk_<who>.glb, then pictures of it in the game (list as for `folk a look`), then any other job with the new file in place: folks dayi <list> rear balat chase 7/5 medium 2
    CLAY=tmp/made/clay_$id.png $BAKE_PY -W ignore tools/bake/folk.py $id; [ -z "$1" ] || node tools/try/folk.mjs tmp/made/folk_$id look "$1" quality=high size=560x640; shift || true; [ $# -eq 0 ] || bash tools/make.sh "$@";;
  folk) node tools/try/folk.mjs tmp/made/folk_$id "$@";;                      # folk a measure [trail=balat]; folk a look dayi:run:1.2:60:8:2.1_teyze:idle:1:20:5:0.6:head: dayı, teyze and the dog in numbers and close up
  rider) # rider kaan parts=shoes shoes [look=footR:180:18:0.32_footR:-90:8:0.4] [pose=attack]: stages of tools/blender/rider_a.py, the new parts go into the finished file, then pictures of it in the game (Blender as a module is fetched when it is missing)
    $BAKE_PY -c 'import bpy' 2> /dev/null || { sudo apt-get install -y -q libxxf86vm1 libxi6 libxfixes3 libxrender1 libgl1 libegl1 libsm6 libxkbcommon0 > /dev/null 2>&1 || true; $BAKE_PY -m pip install -q bpy==5.3.1; }
    st=(); look=; pose=idle; parts=; wear=; paint=; for a in "$@"; do case $a in look=*) look=${a#look=};; pose=*) pose=${a#pose=};; wear=*) wear=${a#wear=};; parts=*) parts=${a#parts=};; *) st+=("$a");; esac; done
    export RIDER_A_CACHE="${RIDER_A_CACHE:-$PWD/tmp/rcache}" OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4; [ -z "$parts" ] || st+=(swap); [ ${#st[@]} = 0 ] || PARTS=$parts $BAKE_PY -W ignore tools/blender/rider_a.py $id "${st[@]}"; $BAKE_PY tools/blender/rider_a_round.py $id
    [ -z "$look" ] || node tools/try/close.mjs tmp/made/close $id "${look//_/ }" quality=high dpr=2 pose=$pose ${paint:+paint=$paint} ${wear:+wear=$wear};;
  contact) node tools/try/contact.mjs riders=$id "$@";;         # contact kaan [bikes=dh,v] [what=tricks,ride,crash,finish,caught]: hands, feet, saddle, ground, joints that jump
  limbs) node tools/try/limbs.mjs riders=$id "$@";;         # limbs kaan,defne [trails=balat,uludag] [what=ride,free,tricks,crash]: the same without a page, in seconds, and every trick
  tricks) node tools/try/tricks.mjs tmp/made/trick "$id" "$@";;      # tricks balat kaan [tricks=bar,whip,…] [cam=game]: every trick as a strip of pictures
  # bike parts,v bike=v look=RearWheel+-.36,0,0:180:12:0.4_Cassette:-150:14:0.26 bikes=v,dh garage=bike@-60 ride=balat: builds bike files (tools/blender/bikes.sh), then pictures of them (close.mjs, bikes.mjs)
  bike) [ $id = - ] || bash tools/blender/bikes.sh $id; r=(); l=; for a in "$@"; do case $a in look=*) l=${a#look=};; bikes=*) b=${a#bikes=};; bike=*) m=${a#bike=};; *) r+=("$a");; esac; done
    [ -z "$l" ] || for k in ${m//,/ }; do node tools/try/close.mjs tmp/made/look_$k kaan "$(echo "$l" | tr '_' ' ')" size=640x640 bike=$k "${r[@]}"; done; [ -z "$b" ] || node tools/try/bikes.mjs tmp/made/bikes "$b" "${r[@]}";;
  bikes) node tools/try/bikes.mjs tmp/made/bikes "$id" "$@";;                # bikes v:fabrika,dh [garage=bike@-60,rear@-138@3] [ride=balat] [views=back,near]: the bikes from behind and in the workshop
  side) node tools/try/side.mjs tmp/made/side "$id" "$@";;      # side v,t,dh,c 0 -60 0:0.06,0.44,0.62,1.00:1100: bikes alone on white, like a photo in a catalogue
  # frames dh,c: builds bike files, then all pictures by which they are judged: from the side, the joints close up, workshop, ride
  frame) bash tools/blender/bikes.sh $id; for k in ${id//,/ }; do [ $k = parts ] || node tools/try/side.mjs tmp/made/side $k 0 0:0.06,0.44,0.62,1.00:1100 0:-0.47,0.01,0.26,0.74:1100 180:-0.30,0.18,0.26,0.74:1100 "$@"; done; node tools/try/bikes.mjs tmp/made/bikes ${id#parts,} garage=bike@-60,rear@-138@3,fork@-58@2 ride=balat views=back,near;;
  face) $BAKE_PY -W ignore tools/human/rider_face.py $id "$@";;      # face make kaan,defne [size=2048]: head, hair and pictures of a rider → assets/models/face_<rider>.glb; face look all: a sheet without the game (tools/human/rider_face.py)
  people) $BAKE_PY -W ignore tools/human/people.py $id "$@";;      # people m24,f23,m32,m62,f58,hands [S=1024]: the sheet by which the makers of heads and hands are judged (tools/human)
  heads) $BAKE_PY tools/human/rider_face_body.py && node tools/try/heads.mjs tmp/made/heads "$id" "$@";;      # heads high kaan,defne: menu, garage, helmet on and off, ride
  headshot) $BAKE_PY -W ignore tools/human/rider_face.py make $id && $BAKE_PY tools/human/rider_face_body.py && node tools/try/close.mjs tmp/made/close "$id" "$(echo "$1" | tr '_' ' ')" "${@:2}";;      # headshot kaan head:-28:4:0.36 bare=1 quality=high: makes the head anew and photographs it in the game
  close) node tools/try/close.mjs tmp/made/close "$id" "$(echo "$1" | tr '_' ' ')" "${@:2}";;      # close kaan,defne head:-30:8:0.5_neck:0:10:0.3 [pose=…]: rider and bike from very near
  # gear helmet_yaris,helmet_pist kaan head:…  [pose=…] [each=…]: bakes these pieces of headgear (tools/blender/gear_head.py), puts them into gear_head.glb and looks at them (rest: like `close`)
  gear) $BAKE_PY -W ignore tools/blender/gear_head.py $(echo "$id" | tr ',' ' '); for n in $(echo "$id" | tr ',' ' '); do cp tmp/gear_head/cache/$n.pkl tmp/made/; case $n in helmet_*) cp tmp/gear_head/cache/strap_${n#helmet_}.pkl tmp/made/;; esac; done; R=; A=(); for a in "$@"; do case $a in ride=*) R="$R ${a#ride=}";; *) A+=("$a");; esac; done; [ -z "$A" ] || bash tools/make.sh close "${A[@]}"; for r in $R; do IFS=: read -r m x w b <<< "$r"; bash tools/make.sh ride $m $x medium 2 hud=0 ${w:+rider=$w} ${b:+bike=$b}; done;;      # … ride=balat:60,150[:deniz:dh]: with pictures of a ride
  helmets) node tools/try/helmets.mjs $id "$@";;              # helmets balat 60 [goggles=yaris] [helmets=…] [colors=…]: every helmet in every colour of the shop as seen in the ride, on one sheet
  sound) node tools/try/sound.mjs $id "$@";;                 # sound balat [way=chase] [secs=60]: the whole sound of a ride, measured
  pair) node tools/try/pair.mjs $id "$@";;                    # pair mardin 60+110: the same pictures without and with the fine structure close by
  look) node tools/try/look.mjs $id "$@";;                    # pictures from anywhere, see there
  raw) node tools/mobile/raw.mjs only=$id "$@";;              # raw 01 [shapes=phone] [small=1]: pictures for the stores → store/raw/
  *) echo "unknown: $what"; exit 2;;
esac
