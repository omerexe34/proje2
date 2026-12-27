"""The wooden kickers of FINISHED street kits, seen from above by the rider who jumps over them: the red boards along both sides get a top (one looked into the hollow board: a thin open line along the edge), the steel
plate under the lip gets a back (open line above the last stripes), the dark sheet under the boards lies a centimetre lower (from 30 m on the lighter shapes let it come through the boards: they flickered).
Nothing is baked, no picture changes, every other model stays byte for byte as it is. The generator (kit_street_race.py, kit_street_event.py) does the same since then, so a new bake needs no rims.py.
  python tools/bake/rims.py kit_street_balat [kit_street_…] [dry=1]          a second run changes nothing"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graft import graft  # noqa: E402
from leafbacks import BAKERY, parts, put  # noqa: E402
from through import ROOT  # noqa: E402
from unfight import File  # noqa: E402

RIM, IN, SHEET, DOWN = 1.240, 1.206, 1.210, .012                                # places across the ramp: outer side of the red board, its inner edge, end of the dark sheet; how far that goes down


def one(F, i):
    n = F.J['nodes'][i]; done = [0, 0, 0]
    for p, M in parts(F, i):
        A, k = F.raw(p['attributes']['POSITION']); P = ((A.astype(float) * k) @ M[:3, :3].T + M[:3, 3]) @ BAKERY.T; I = F.raw(p['indices'])[0].ravel().reshape(-1, 3).astype(np.int64); T = P[I]; N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; back = lambda v: np.linalg.solve(M[:3, :3], (v @ BAKERY - M[:3, 3]).T).T / k
        is_ = lambda y: np.abs(np.abs(T[:, :, 1]) - y).max(1) < .0015
        # the sheet (and what the bakery has put behind it as its back) is what lies 16 mm under the tops of the boards; after a run it is 28 mm. The boards that close the ramp from below lie at 36 mm
        c = T[(N[:, 2] > .3) & (np.ptp(T[:, :, 1], axis=1) > 2.35) & ~is_(SHEET)].reshape(-1, 3); sheet = []
        for t in np.nonzero(is_(SHEET) & (np.abs(N[:, 2]) > .3))[0]:
            m = T[t].mean(0); u = N[t] * np.sign(N[t, 2]); near = c[np.abs(c[:, 0] - m[0]) < .09]
            if len(near) and .008 < ((near - m) @ u).max() < .024: sheet.append((t, u))
        if sheet:
            u = np.zeros((len(P), 3))
            for t, w in sheet: u[I[t]] += w
            q = np.nonzero(np.abs(u).sum(1))[0]; A[q] = np.round(back(P[q] - u[q] / np.linalg.norm(u[q], axis=1, keepdims=True) * DOWN)).astype(A.dtype); done[0] += len(sheet)
        new = []                                                                 # new points: (which point it is a copy of, where, the point below it)
        # the plate under the lip: its back in the same place
        wide = (N[:, 0] > .75) & (np.ptp(T[:, :, 1], axis=1) > 2.35) & (np.ptp(T[:, :, 2], axis=1) > .030) & (np.ptp(T[:, :, 0], axis=1) < .06) & (np.abs(np.abs(T[:, :, 1]) - 1.2).max(1) < .002); xl = T[wide][:, :, 0].max() if wide.any() else 0
        lip = [t for t in np.nonzero(wide & (T[:, :, 0].max(1) > xl - .03))[0] if not ((N @ -N[t] > .99) & (np.abs(T.mean(1) - T[t].mean(0)).max(1) < .02)).any()]; I2 = [I[t][::-1] for t in lip]; done[1] += len(lip)
        # the tops of the red boards
        U = F.raw(p['attributes']['TEXCOORD_0'])[0] if 'TEXCOORD_0' in p['attributes'] else None
        for s in (-1, 1):
            side = np.nonzero(is_(RIM) & (N[:, 1] * s > .95))[0]; e = np.unique(I[side])
            if not len(e) or ((N[:, 2] > .3) & (np.abs(np.abs(T[:, :, 1]).max(1) - RIM) < .0015) & (np.abs(np.abs(T[:, :, 1]).min(1) - IN) < .0015) & (T[:, 0, 1] * s > 0)).sum() > 5: continue          # (has them already)
            col = {}                                                             # place along the ramp → its highest and its lowest point
            for v in e: key = round(P[v, 0] / .004); key = next((o for o in (key, key - 1, key + 1) if o in col), key); h, l = col.get(key, (v, v)); col[key] = (v if P[v, 2] > P[h, 2] else h, v if P[v, 2] < P[l, 2] else l)
            K = [col[o] for o in sorted(col)]
            for (a, a0), (b, b0) in zip(K, K[1:]):
                if P[b, 0] - P[a, 0] < .02: continue
                j = len(P) + len(new); new += [(a, P[a], a0), (b, P[b], b0), (b, (P[b, 0], s * IN, P[b, 2]), b0), (a, (P[a, 0], s * IN, P[a, 2]), a0)]; o = [(j, j + 1, j + 2), (j, j + 2, j + 3)]; I2 += [t if s < 0 else t[::-1] for t in o]; done[2] += 2
        if not I2: continue
        if new:
            f = np.array([v[0] for v in new]); low = np.array([v[2] for v in new])
            for a, idx in list(p['attributes'].items()):
                R, _ = F.raw(idx); y = R[f].copy()
                if a == 'POSITION': y[:, :3] = np.round(back(np.array([v[1] for v in new], float))).astype(R.dtype)
                if a == 'TEXCOORD_0': y = np.round(R[f] + (R[low].astype(float) - R[f]) * .12).astype(R.dtype)          # (a little inside the board: at its edge the picture already fades into the next piece)
                p['attributes'][a] = put(F, np.concatenate([R, y]), F.J['accessors'][idx])
        J = np.concatenate([I, np.array(I2, np.int64).reshape(-1, 3)]).ravel(); p['indices'] = put(F, J.astype('<u2' if J.max() < 65535 else '<u4'), F.J['accessors'][p['indices']], index=True); n.setdefault('extras', {})['bars'] = n.get('extras', {}).get('bars', 0) + len(I2)
    return done


if __name__ == '__main__':
    for kit in [a for a in sys.argv[1:] if '=' not in a]:
        path = kit if kit.endswith('.glb') else os.path.join(ROOT, 'assets/models', kit + '.glb'); F = File(path); any_ = 0
        for i in F.J['scenes'][0]['nodes']:
            if F.J['nodes'][i]['name'].startswith('kicker_wood_'): d = one(F, i); any_ += sum(d); print(f"  {kit} {F.J['nodes'][i]['name']}: {d[0]} triangles of the sheet lowered, {d[1]} backs of the lip, {d[2]} triangles on the side boards", flush=True)
        if any_ and 'dry=1' not in sys.argv: t = path + '.rim'; b = os.path.getsize(path); F.save(t); graft(t, [], path); os.remove(t); print(f'{kit}: {b} → {os.path.getsize(path)} bytes')
