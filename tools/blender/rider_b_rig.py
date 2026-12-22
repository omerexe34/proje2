"""rider_b: body build parameters, skeleton, contract empties, and the engine's riding poses.

The poses are not re-implemented: `engine_poses` runs the game's own src/render/riderRig.js + riderPoses.js under node on a
bare skeleton and returns, for every preset, the rest→posed matrix of each bone (Blender axes). They drive the cloth
simulation (folds form in a riding pose, not in a T-pose), the fitted skin weights and the automatic pose checks.
"""
import os, json, math, subprocess, hashlib
from dataclasses import dataclass, field, asdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))


@dataclass
class Build:
    """Everything that makes one body different from another. Lengths in metres; the *_k values scale girths."""
    height: float = 1.82
    shoulder: float = 0.190          # half distance between the shoulder joints
    hip: float = 0.096               # half distance between the hip joints
    leg: float = 0.437               # thigh = shin
    upper_arm: float = 0.303
    fore_arm: float = 0.263
    ankle_h: float = 0.102           # ankle joint above the outsole
    torso: float = 0.525             # hips joint → neck base
    muscle: float = 1.0              # limb and shoulder mass
    fat: float = 0.0                 # 0 lean … 1 heavy (belly, waist, face)
    chest_k: float = 1.0
    waist_k: float = 1.0
    hip_k: float = 1.0
    bust: float = 0.0                # 0 … 1
    head_k: float = 1.0
    hand_k: float = 1.0
    foot_len: float = 0.300          # outsole length


V = lambda *a: np.array(a, float)
unit = lambda v: np.asarray(v, float) / (np.linalg.norm(v) + 1e-12)
SIDES = (('R', -1), ('L', 1))        # the rider's right is -Y in Blender

PARENT = {'spine1': 'hips', 'spine2': 'spine1', 'chest': 'spine2', 'neck': 'chest', 'head': 'neck'}
CHILD = {'hips': 'spine1', 'spine1': 'spine2', 'spine2': 'chest', 'chest': 'neck', 'neck': 'head'}
for _s in 'RL':
    PARENT.update({f'clav{_s}': 'chest', f'upperArm{_s}': f'clav{_s}', f'foreArm{_s}': f'upperArm{_s}', f'hand{_s}': f'foreArm{_s}',
                   f'thigh{_s}': 'hips', f'shin{_s}': f'thigh{_s}', f'foot{_s}': f'shin{_s}', f'toe{_s}': f'foot{_s}'})
    CHILD.update({f'clav{_s}': f'upperArm{_s}', f'upperArm{_s}': f'foreArm{_s}', f'foreArm{_s}': f'hand{_s}',
                  f'thigh{_s}': f'shin{_s}', f'shin{_s}': f'foot{_s}', f'foot{_s}': f'toe{_s}'})
BONES = ['hips', 'spine1', 'spine2', 'chest', 'neck', 'head'] + [b + s for s in 'RL' for b in ('clav', 'upperArm', 'foreArm', 'hand', 'thigh', 'shin', 'foot', 'toe')]


HAND_ROLL, HAND_DEV = math.radians(42), math.radians(16)
GRIP_AT = (0.080, -0.018)                                 # centre of the bar in the fist: ahead of and below the wrist joint


def turn(v, axis, a):
    """Rotates v about a unit axis."""
    return v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * (axis @ v) * (1 - math.cos(a))


class Skeleton:
    """Rest pose of the contract: relaxed ready stance, facing +X, feet on z = 0."""

    def __init__(self, b: Build):
        self.build = b
        J, E = {}, {}
        k = b.torso / 0.525
        half = math.radians(15.0)                                     # knee bend 30 degrees
        ankle_x = -0.030
        for s, y in SIDES:
            an = V(ankle_x, (b.hip + 0.022) * y, b.ankle_h)
            dy = 0.022
            reach = 2 * b.leg * math.cos(half)
            hz = b.ankle_h + math.sqrt(reach ** 2 - dy ** 2 - 0.030 ** 2)
            hp = V(0.0, b.hip * y, hz)
            m = (hp + an) / 2; d = unit(an - hp)
            fwd = V(1, 0.06 * y, 0); fwd = unit(fwd - d * fwd.dot(d))
            kn = m + fwd * b.leg * math.sin(half)
            J['thigh' + s], J['shin' + s], J['foot' + s] = hp, kn, an
            J['toe' + s] = V(ankle_x + 0.148, an[1] + 0.004 * y, 0.030)
            E['toe' + s] = V(ankle_x + 0.215, an[1] + 0.004 * y, 0.028)
        H = J['thighR'][2]
        J['hips'] = V(-0.004, 0, H)
        J['spine1'] = V(0.004, 0, H + 0.098 * k)
        J['spine2'] = V(0.006, 0, H + 0.213 * k)
        J['chest'] = V(0.000, 0, H + 0.343 * k)
        J['neck'] = V(-0.004, 0, H + 0.525 * k)
        J['head'] = V(0.026, 0, H + 0.525 * k + 0.108)
        E['head'] = J['head'] + V(0.02, 0, 0.23)
        for s, y in SIDES:
            J['clav' + s] = J['neck'] + V(0.022, 0.026 * y, -0.043)
            sh = J['neck'] + V(-0.004, b.shoulder * y, -0.047 * k)
            d = unit(V(math.sin(math.radians(20)), math.sin(math.radians(45)) * y, -math.cos(math.radians(45))))
            el = sh + d * b.upper_arm
            d2 = unit(d + V(0.75, -0.15 * y, 0.10))
            wr = el + d2 * b.fore_arm
            J['upperArm' + s], J['foreArm' + s], J['hand' + s] = sh, el, wr
            E['hand' + s] = wr + d2 * 0.10
        self.J, self.E = J, E
        # contract empties: position + axes (columns: game X, game Y(up), game Z(right), all given in Blender axes)
        self.b = b; self.anchors = {}; self.hand_axes = {}
        for s, y in SIDES:
            f = unit(J['hand' + s] - J['foreArm' + s]); out = V(0, -1, 0)
            z = unit(out - f * out.dot(f)); up = np.cross(z, f)
            up *= 1 if up[2] > 0 else -1
            # the wrist rests half way to its riding posture (rolled in and bent outwards), so that skin and sleeve hardly twist on the bike
            up = turn(up, f, HAND_ROLL * -y); x = turn(f, up, HAND_DEV * y); z = np.cross(up, x) * -1
            if z @ out < 0: z = -z
            self.hand_axes[s] = np.stack([x, up, z], 1); E['hand' + s] = J['hand' + s] + x * 0.10
            self.anchors['grip' + s] = ('hand' + s, J['hand' + s] + (x * GRIP_AT[0] + up * GRIP_AT[1]) * b.hand_k, self.hand_axes[s])
            t = J['toe' + s]
            self.anchors['sole' + s] = ('foot' + s, V(J['foot' + s][0] + 0.140, t[1], 0), np.stack([V(1, 0, 0), V(0, 0, 1), V(0, -1, 0)], 1))
        self.anchors['seat'] = ('hips', V(-0.035, 0, H - 0.112), np.stack([V(1, 0, 0), V(0, 0, 1), V(0, -1, 0)], 1))
        self.anchors['headCenter'] = ('head', J['head'] + V(0.030, 0, 0.105), np.stack([V(1, 0, 0), V(0, 0, 1), V(0, -1, 0)], 1))

    def tail(self, n):
        return self.J[CHILD[n]] if n in CHILD else self.E[n]


# ---- engine poses -------------------------------------------------------------------------------------------------

_JS = r'''
import { register } from 'node:module';
import { readFileSync } from 'node:fs';
const [ROOT, IN] = process.argv.slice(2);
register('data:text/javascript,' + encodeURIComponent(`export async function resolve(s, c, n){ if (s === 'three') return { url: 'file://${ROOT}/vendor/three/three.module.min.js', shortCircuit: true }; return n(s, c); }`));
const THREE = await import('three');
const { RiderRig } = await import('file://' + ROOT + '/src/render/riderRig.js');
const { PoseMixer, POSE_PRESETS } = await import('file://' + ROOT + '/src/render/riderPoses.js');
const D = JSON.parse(readFileSync(IN, 'utf8'));
const scene = new THREE.Group(), arm = new THREE.Group(); scene.add(arm);
const B = {}, g = (p) => new THREE.Vector3(p[0], p[2], -p[1]);          // Blender → game axes
for (const n of D.order) { const b = new THREE.Bone(); b.name = n; const p = g(D.J[n]), par = D.parent[n]; if (par) { b.position.copy(p).sub(g(D.J[par])); B[par].add(b); } else { b.position.copy(p); arm.add(b); } B[n] = b; }
for (const [n, a] of Object.entries(D.anchors)) {
  const o = new THREE.Object3D(); o.name = n; o.position.copy(g(a.p)).sub(g(D.J[a.bone]));
  o.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(g(a.x), g(a.y), g(a.z))); B[a.bone].add(o);
}
const rig = new RiderRig(scene); rig.root.updateMatrixWorld(true);
const inv = {}; for (const n of D.order) inv[n] = B[n].matrixWorld.clone().invert();
const mix = new PoseMixer(rig), out = {};
for (const name of D.poses) {
  mix.S = Object.assign(mix.S, { crouch: 0, lean: 0, air: 0, pedal: 0, crank: 0, brake: 0, steer: 0, speed: 0, look: 0, roll: 0, hipX: 0, hipY: 0, trick: null, e: 0, u: 0, flip: 0, idle: 0, cheer: 0, time: 0 });
  mix.preview({ ...POSE_PRESETS[name] }, null); rig.root.updateMatrixWorld(true);
  out[name] = {}; for (const n of D.order) out[name][n] = B[n].matrixWorld.clone().multiply(inv[n]).elements;
}
console.log(JSON.stringify(out));
'''


def engine_poses(sk: Skeleton, names, cache_dir):
    """{pose: {bone: 4×4 rest→posed matrix in Blender axes}} from the game's own rig code."""
    os.makedirs(cache_dir, exist_ok=True)
    d = {'order': BONES, 'parent': PARENT, 'J': {n: list(map(float, p)) for n, p in sk.J.items()}, 'poses': list(names),
         'anchors': {n: {'bone': b, 'p': list(map(float, p)), 'x': list(A[:, 0]), 'y': list(A[:, 1]), 'z': list(A[:, 2])} for n, (b, p, A) in sk.anchors.items()}}
    src = open(os.path.join(ROOT, 'src/render/riderRig.js')).read() + open(os.path.join(ROOT, 'src/render/riderPoses.js')).read()
    key = hashlib.md5((json.dumps(d, sort_keys=True) + src + _JS).encode()).hexdigest()[:12]
    fin, fjs, fout = (os.path.join(cache_dir, f'poses_{key}.{e}') for e in ('in.json', 'mjs', 'json'))
    if not os.path.exists(fout):
        open(fin, 'w').write(json.dumps(d)); open(fjs, 'w').write(_JS)
        r = subprocess.run(['node', fjs, ROOT, fin], capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr)
        open(fout, 'w').write(r.stdout)
    raw = json.load(open(fout))
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)          # game → Blender
    return {p: {n: C @ np.array(m, float).reshape(4, 4).T @ C.T for n, m in v.items()} for p, v in raw.items()}


ALL_POSES = 'attack crouch extend leanback leanfwd landing pedal1 pedal2 pedal3 nohander tuck nofooter superman seatgrab barspin tailwhip1 tailwhip2 tailwhip3 tabletop cancan spin backflip frontflip idle cheer'.split()


def mat_to_quat(R):
    w = math.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.sqrt(max(0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2; x = math.copysign(x, R[2, 1] - R[1, 2])
    y = math.sqrt(max(0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2; y = math.copysign(y, R[0, 2] - R[2, 0])
    z = math.sqrt(max(0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2; z = math.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z]); return q / np.linalg.norm(q)


def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a, b, t):
    d = float(np.dot(a, b))
    if d < 0: b, d = -b, -d
    if d > 0.9995: q = a + (b - a) * t; return q / np.linalg.norm(q)
    th = math.acos(d); return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def blend_pose(sk, A, B, t):
    """Interpolates two poses joint by joint (local rotations slerped, hierarchy re-applied). A / B may be None = rest."""
    I = np.eye(4); out, gl = {}, {}
    for n in BONES:
        p = PARENT.get(n)
        def loc(M):
            if M is None: return np.array([1.0, 0, 0, 0])
            R = M[n][:3, :3]; Rp = M[p][:3, :3] if p else np.eye(3)
            return mat_to_quat(Rp.T @ R)
        R = quat_to_mat(slerp(loc(A), loc(B), t))
        Rp = out[p][:3, :3] if p else np.eye(3)
        G = Rp @ R
        if p: head = (out[p] @ np.append(sk.J[n], 1))[:3]
        else:
            ha = sk.J[n] if A is None else (A[n] @ np.append(sk.J[n], 1))[:3]
            hb = sk.J[n] if B is None else (B[n] @ np.append(sk.J[n], 1))[:3]
            head = ha + (hb - ha) * t
        M = np.eye(4); M[:3, :3] = G; M[:3, 3] = head - G @ sk.J[n]
        out[n] = M
    return out


def joint_report(sk, poses):
    """Joint angles (degrees) of every pose: knee, elbow, hip and shoulder flexion, forearm→hand twist."""
    rows = []
    ang = lambda a, b: math.degrees(math.acos(np.clip(np.dot(unit(a), unit(b)), -1, 1)))
    for p, M in poses.items():
        P = {n: (M[n] @ np.append(sk.J[n], 1))[:3] for n in BONES}
        r = [p]
        for s in 'RL':
            th, sh, ft = P['thigh' + s], P['shin' + s], P['foot' + s]
            ua, fa, ha = P['upperArm' + s], P['foreArm' + s], P['hand' + s]
            down = -(M['hips'][:3, 2])
            r += [ang(sh - th, down), ang(sh - th, ft - sh), ang(fa - ua, ha - fa)]
            # twist of the hand relative to the forearm, about the forearm axis, relative to rest
            q = mat_to_quat(M['foreArm' + s][:3, :3].T @ M['hand' + s][:3, :3]); ax = unit(sk.J['hand' + s] - sk.J['foreArm' + s])
            tw = math.degrees(2 * math.atan2(np.dot(q[1:], ax), q[0])); tw = (tw + 180) % 360 - 180
            sw = ang(M['foreArm' + s][:3, :3] @ ax, M['hand' + s][:3, :3] @ ax)
            q2 = mat_to_quat(M['clav' + s][:3, :3].T @ M['upperArm' + s][:3, :3]); ax2 = unit(sk.J['foreArm' + s] - sk.J['upperArm' + s])
            tw2 = math.degrees(2 * math.atan2(np.dot(q2[1:], ax2), q2[0])); tw2 = (tw2 + 180) % 360 - 180
            sw2 = ang(M['clav' + s][:3, :3] @ ax2, M['upperArm' + s][:3, :3] @ ax2)
            q3 = mat_to_quat(M['hips'][:3, :3].T @ M['thigh' + s][:3, :3]); ax3 = unit(sk.J['shin' + s] - sk.J['thigh' + s])
            tw3 = math.degrees(2 * math.atan2(np.dot(q3[1:], ax3), q3[0])); tw3 = (tw3 + 180) % 360 - 180
            r += [tw, sw, tw2, sw2, tw3]
        rows.append(r)
    head = ['pose'] + [f'{a}{s}' for s in 'RL' for a in ('hipFlex', 'knee', 'elbow', 'handTw', 'handSw', 'armTw', 'armSw', 'thighTw')]
    print(' '.join(f'{h:>8}' for h in head))
    for r in rows: print(' '.join(f'{x:>8}' if isinstance(x, str) else f'{x:8.0f}' for x in r))


if __name__ == '__main__':
    sk = Skeleton(Build())
    for n in BONES: print(n, np.round(sk.J[n], 3))
    P = engine_poses(sk, ALL_POSES, '/tmp/claude-0/s/937855865124/scratchpad/rider_b/cache')
    joint_report(sk, P)
