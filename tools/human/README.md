# tools/human: real people

Heads, faces, ears, necks, arms, hands, knees, feet, eyes, teeth, tongue and lashes of any sex, age and build, with clean quads and UV maps, faces that can smile and shout, and hands that can grip. The anatomy comes from the public-domain (CC0 1.0) base mesh of MakeHuman and its shape targets (`human.npz`, licence in `LICENSE.md`); shapes, painting and everything else is our own code. Plain numpy and scipy, numba for painting and reducing; nothing to install.

```python
import sys; sys.path.insert(0, 'tools/human')
import human as H, marks, preview          # paint.py (skin, eyes, lashes, teeth) follows within the hour

h = H.Human('m', 24, muscle=.6, weight=.45, height=1.80, look=dict(nose_hump=.2, chin_width=.3))      # 'm' / 'f', age in years, height in metres
m = h.mesh('head', 1)                 # head with neck and ears, subdivided once (Catmull-Clark): m.v points in metres, m.f quads, m.uv + m.fuv, m.normals()
v, n, uv, tri, src = m.split()        # what a .glb wants: one point per corner of the UV map
```

**Axes.** x = to the person's left, y = up, z = forward, metres, soles on y = 0. `H.zup(v)` turns points or directions into the axes of Blender, tools/bake and tools/blender (x forward, y left, z up); `H.game(v)` into the axes of the game (x forward, y up, z right). Both are pure turns, the order of the corners stays right.

**Person.** `Human(sex, age, muscle=.5, weight=.5, height=None, origin=dict(caucasian=.8, asian=.2), look={}, mood={}, nice=1)`: muscle and weight 0 … 1 (.5 = average), sex also as a number (0 woman … 1 man). `look` = named shapes from -1 to 1, `H.names()` lists all 200, for example `nose_scale_horiz`, `nose_point_up`, `chin_width`, `chin_prominent`, `cheek_bones`, `cheek_volume`, `eye_scale`, `eye_corner2_up` (outer corner), `eye_eyefold_up`, `mouth_scale_horiz`, `mouth_angles_up`, `mouth_upperlip_volume`, `ear_wing`, `head_fat`, `head_oval`, `head_square`, `neck_scale_horiz`, `hand_scale`, `hand_fingers_length`, `hand_fingers_diameter`, `foot_scale`; with `l_` or `r_` in front one side only (`l_eye_scale=.1`), and the small irregularities `asym_…` that make a face real. `nice` mixes in the pleasant everyday face we tuned by eye (0 = the raw source).

**Parts** for `h.mesh(part, sub)`: `head` (with neck and ears, own UV map in one piece), `bust` (with the top of the shoulders), `face`, `neck`, `ears`, `ear_l`, `mouth` (inside), `sockets` (behind the lids), `eyes`, `eye_l`, `teeth`, `teeth_up`, `teeth_low`, `tongue`, `lashes`, `lash_up_l`, `arm_l`, `forearm_l`, `hand_l`, `leg_l`, `foot_l` (`_r` = right). sub 0, 1, 2: head 6700, 27 000, 108 000 triangles. A whole head = head + sockets + eyes + mouth + teeth + tongue + lashes.

**Moods.** `h.shapes(smile=1)` → all points with that face (for morph targets: `m.at(h.shapes(smile=1)) - m.at(h.shapes())`); `h.mesh('head', 1, mood=dict(smile=.6, brows_up=.3))`. Names: smile, grin, laugh, open, shout, brows_up, brows_down, closed, squint, wide, effort, surprise, angry, worry, kiss, and every single unit of the source (`mouth-open`, `eyebrows-up`, `eye-closure`, `l-eyebrows-up`, `nose-compression`, …).

**Poses.** `h.mesh('hand_l', 2, pose=dict(hand_l='grip'))`: open, wave, relaxed, point, fist, thumb_up, pinch, grip (round a bar of 32 mm), hold (a stick of 24 mm), or by hand: `dict(fingers=[(knuckle, middle, end)] * 4, spread=(-6, -1, 4, 9), thumb=…, wrist=(10, 0))` in degrees, see pose.py. `pose.grip(h, 'l', bar=.032)` → angles, middle and direction of the bar. `head=dict(turn=20, nod=5, tilt=3)`, `eyes=(10, -5)`.

**Any other shape at once.** Every mesh remembers which mix of the source points its points are (`m.M`): `m.at(h2.points)` = the same points on another person, `m.at(h.shapes(smile=1))` = in another mood, `m.at(h.posed(hand_l='fist'))`, `m.weights()` = bone weights (names in `H.data()['bones']`). This also holds after `reduce`.

**Fewer triangles.** `m.reduce(3000, keep, also=[h.shapes(smile=1)])` merges points into their neighbours, so UV map, pictures, moods and weights still fit; keep = more detail there (0 … 1 per point): `marks.keep(m)` is right for heads; `also` = other shapes that must look right too. A head is good at 3000 to 6000 triangles, at 1400 for people in the crowd, a hand at 1500 to 3000.

**Landmarks.** `k = h.marks()`: `nose_tip`, `eye_in_l`, `eye_out_l`, `lid_up_l`, `pupil_l`, `eye_l` (middle of the ball) with `eye_radius`, `mouth_l`, `lip_line`, `chin`, `chin_low`, `throat`, `ear_hole_l`, `ear_top_l`, `ear_lobe_l`, `brow_l` (9 points), `hair_line` (33 points), `crown`, `nape`, `jaw_l`, `cheekbone_l`, `temple_l`, `wing_l`, `nostril_l`, `wrist_l`, `elbow_l`, `fingers_l` (5 fingers x 4 joints), … `marks.nails(h, 'l')` → place, direction and size of the nails. `marks.stick(points)` glues points given on the average person (`m.canon`) to the skin of everybody: beards, hair, glasses, straps.

**Masks.** `w = marks.masks(m)`: 0 … 1 per point: lips, lid_up, lid_low, lash_line, brows, beard, moustache, scalp, cheeks, nose, nostrils, ears, forehead, temples, neck, folds, under_eye, nails, palm, …

**Pictures.** `preview.sheet([[dict(things=[dict(mesh=m, color='#c99a7e')], yaw=35, at=k['nose_tip'], span=.3)]], 'tmp/x.jpg')`: own ray tracer, some seconds per head.

Longer work always through the queue: `bash tmp/ekip/slot.sh $BAKE_PY my_script.py`. `build.py` makes `human.npz` anew from the raw data (only needed when the choice of data changes).
