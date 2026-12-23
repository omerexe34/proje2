"""Sun, sky, exposure and tone curve of a level, read from src/render/looks.json (shared with the game)."""
import json, math, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
LOOKS = os.path.join(ROOT, 'src', 'render', 'looks.json')


def lin(c):
    """'#rrggbb' (or an sRGB triple 0..1, or an array) → linear float array."""
    if isinstance(c, str): h = c.lstrip('#'); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = np.asarray(c, np.float32); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def tone(c, exposure=1.0):
    """Scene-linear → display colour 0..1. The same curve as toDisplay() in src/render/globals.js: keep both in step."""
    c = np.maximum(np.asarray(c, np.float32) * exposure, 0)
    m = c.max(-1, keepdims=True); k = 0.55 * m * m / (m * m + 9.0); c = c + (m - c) * k          # very bright colours fade to white
    c = c * (c * 2.43 + 0.16) / (c * (c * 2.36 + 0.66) + 0.13)
    return np.clip(c, 0, 1) ** (1 / 2.2)


_x = np.concatenate([np.linspace(0, 2, 4000), np.linspace(2.001, 60, 3000)]).astype(np.float32); _y = tone(np.repeat(_x[:, None], 3, 1))[:, 0]
def untone(d, exposure=1.0):
    """Display colour → scene-linear (per channel, table lookup)."""
    return np.interp(np.asarray(d, np.float32), _y, _x).astype(np.float32) / exposure


def looks():
    """looks.json, with the looks that are another look at another time of day (`of`) filled up from it (the same in src/render/look.js)."""
    with open(LOOKS) as f: L = json.load(f)
    for k, d in L.items():
        if 'of' in d: b = L[d['of']]; L[k] = {**b, **d, **{q: {**b.get(q, {}), **d.get(q, {})} for q in ('sun', 'sky', 'fog')}}
    return L


class Look:
    """az: 0 = straight ahead into the picture, 90 = from the right, 180 = from the camera. Builder axes: x right, y into the picture, z up."""
    def __init__(s, name, d=None):
        s.d = d or looks()[name]; s.base = s.d.get('of', name)
        s.name = name; s.exposure = s.d.get('exposure', 1.0); su, sk = s.d['sun'], s.d['sky']; a, e = math.radians(su['az']), math.radians(su['el'])
        s.dir = np.array((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))); s.sun = lin(su['color']) * su['power']; s.size = math.radians(su.get('size', 1.0)) / 2
        s.zen, s.mid, s.hor = (lin(sk[k]) for k in ('zenith', 'mid', 'horizon')); s.power = sk.get('power', 1.0); s.glow = sk.get('glow', 0.4); s.street = lin(s.d.get('street', '#8b8478')); s.wall = lin(s.d.get('opposite', '#b9a88f'))
        s.fill = None
        if 'fill' in s.d: f = s.d['fill']; a, e = math.radians(f['az']), math.radians(f['el']); s.fill = (np.array((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))), lin(f['color']) * f['power'])
        # street lamps (night): a row of warm point lights in front of the houses, every `every` metres
        L = s.d.get('lamps'); s.lamps = None if not L else (np.array([(x, -L.get('y', 3.4), L.get('z', 4.2)) for x in np.arange(-4, 5) * L.get('every', 11) + L.get('x', 2.5)], np.float32), lin(L['color']) * L['power']); s.lit = float(s.d.get('lit', 0.0))

    def scene(s):
        """The light a street is computed with. Models and tiles come baked in the light of the map they belong to; a variant only moves the sun
        (`set`: more numbers of the sun) and the game tints the finished picture (`mood`)."""
        if 'of' not in s.d: return s
        b = looks()[s.base]; return Look(s.base, {**b, 'sun': {**b['sun'], 'az': s.d['sun']['az'], 'el': s.d['sun']['el'], **s.d.get('set', {})}})

    def sky(s, d):
        """Radiance of the open sky for directions (n, 3) with z ≥ 0."""
        z = np.clip(d[:, 2], 0, 1)[:, None]; c = np.where(z < 0.3, s.hor + (s.mid - s.hor) * (z / 0.3) ** 0.7, s.mid + (s.zen - s.mid) * np.clip((z - 0.3) / 0.7, 0, 1) ** 0.8); g = np.clip(d @ s.dir, 0, 1)[:, None]
        c = c * s.power * (1 + 0.35 * s.glow * g ** 3) + s.sun * (0.055 * s.glow) * (g ** 24)
        if s.fill is not None: c = c + s.fill[1] * (np.clip(d @ s.fill[0], 0, 1)[:, None] ** 6) * 0.9
        return c.astype(np.float32)

    def env(s, d, lit=True):
        """What a ray sees that leaves the model: sky, the sunny street below and the houses on the camera's side."""
        up = s.sky(np.column_stack([d[:, :2], np.maximum(d[:, 2], 0.02)])); e_sun = s.sun * max(0.0, s.dir[2]) / math.pi + (s.lamps[1] * 0.035 if s.lamps else 0); amb = (s.mid * 0.5 + s.hor * 0.3 + s.zen * 0.2) * s.power
        ground = s.street * (e_sun * (0.62 if lit else 0.2) + amb * 0.75); op = s.wall * (amb * 0.55 + e_sun * 0.10); el = d[:, 2] / np.maximum(np.linalg.norm(d[:, :2], axis=1), 1e-3); toward = np.clip(-d[:, 1] * 2, 0, 1)
        k = np.clip((0.42 - el) / 0.10, 0, 1) * toward; c = up * (1 - k[:, None]) + op * k[:, None]; g = np.clip(-d[:, 2] * 12 + 0.5, 0, 1)[:, None]; return (c * (1 - g) + ground * g).astype(np.float32)
