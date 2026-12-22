"""Playing styles: turn note text and drum grids into performed parts on a mixer channel.

Note flags (third field of a note token):  > accent   < soft   v vibrato   s slide in from below
  m / n  upper mordent, whole / half tone      g / h  grace note from below, whole / half tone
  u / w  grace note from above, whole / half   r / R  turn, wide / narrow        t / T  trill, whole / half tone
  k  tremolo picking (saz)   d  strum the open strings too (saz)   _  slurred from the previous note   f  fall-off   x  no vibrato   .  staccato
"""
from dsp import *
from instruments import *
from mix import mel, grid, ch

LINE_ORN = {'m': 'umord', 'n': 'mord', 'g': 'gracel', 'h': 'lmord', 'u': 'grace2', 'w': 'grace', 'r': 'turn', 'R': 'turn1', 't': 'trill2', 'T': 'trill1', 'f': 'fall'}


def line_notes(notes, vel=.78, shape=.10, bpb=4, legato=.97):
    """Notes with phrase dynamics: strong beats a little louder, higher notes a little louder, flags mapped to ornaments."""
    if not notes: return []
    c = np.mean([n[2] for n in notes]); out = []
    for t, d, m, f in notes:
        v = vel + shape * (.5 if (t % bpb) < .01 else .2 if abs(t % 1) < .01 else -.25) + .008 * (m - c) + (.12 if '>' in f else 0) - (.15 if '<' in f else 0)
        o = {}; orn = next((LINE_ORN[k] for k in f if k in LINE_ORN), None)
        if orn: o['orn'] = orn
        if '_' in f: o['slur'] = True
        if 'x' in f: o['vib'] = 0.0
        if 'v' in f: o['vib'] = 1.6
        if 's' in f: o['scoop'] = -2.2
        out.append((t, d * (legato if '.' not in f else .5), m, float(np.clip(v, .15, 1.05)), o))
    return out


def saz_part(song, c, notes, vel=.78, drone=None, repick=.5, octave=True, ghost=.42, spb=None, trem=.25):
    """Bağlama: every note picked, long notes re-picked softly on the grid like a mızrap player does, optional open-string strums."""
    spb = song.spb; prev = None
    for t, d, m, f in notes:
        r = c.r; acc = (.10 if (t % song.bpb) < .01 else .04 if abs(t % 1) < .01 else -.04) + (.12 if '>' in f else 0) - (.16 if '<' in f else 0)
        v = c.vel(np.clip(vel + acc, .1, 1.05)); sec = d * spb * (.5 if '.' in f else 1); st = (); a = min(.062, sec * .28)
        if 'm' in f: st = [(0, 0), (a, 2), (2 * a, 0)]
        elif 'n' in f: st = [(0, 0), (a, 1), (2 * a, 0)]
        elif 'g' in f: st = [(0, -2), (a, 0)]
        elif 'h' in f: st = [(0, -1), (a, 0)]
        elif 'u' in f: st = [(0, 2), (a, 0)]
        elif 'w' in f: st = [(0, 1), (a, 0)]
        elif 'r' in f: st = [(0, 0), (a, 2), (2 * a, 0), (3 * a, -1), (4 * a, 0)]
        elif 'R' in f: st = [(0, 0), (a, 1), (2 * a, 0), (3 * a, -2), (4 * a, 0)]
        elif 't' in f or 'T' in f:
            iv = 2 if 't' in f else 1; q = max(2, int((sec - .08) / .068)) // 2 * 2; st = [(j * .068, iv if j % 2 else 0) for j in range(q)] + [(q * .068, 0)]
        elif 's' in f and prev is not None and prev != m: k = np.sign(prev - m) * min(3, abs(prev - m)); st = [(i * .028, float(k - i * np.sign(k))) for i in range(int(abs(k)))] + [(abs(k) * .028, 0.0)]
        vib = (.18, 5.4, 15) if 'v' in f or (sec > .8 and not st) else None
        if 'k' in f:                                           # tremolo
            q = int(round(d / trem))
            for i in range(q): c.put(t + i * trem, saz(m, trem * spb * .95, v * (.62 + .38 * (i % 2 == 0)) * (.75 + .25 * i / max(1, q - 1)), r, octave=octave, up=i % 2 == 1, ring=.10))
        else:
            c.put(t, saz(m, sec * .98, v, r, steps=st, vib=vib, octave=octave))
            if repick and d >= 1.5 and 'v' not in f:
                for i, q in enumerate(np.arange(t + 1, t + d - repick * .5, repick)): c.put(q, saz(m, repick * spb * .9, v * ghost * (1 if i % 2 else .8), r, octave=octave, up=i % 2 == 0, ring=.12))
        if drone is not None and 'd' in f: c.put(t, saz_strum([x for x in (drone(t) if callable(drone) else drone)], min(sec, 1.2), v * .55, r), .55)
        c.note(t, d, m, v, 'lead' if d >= .5 or not st else 'lead'); prev = m


def hits(song, c, bars, pats, fn, bank=4, step=.25, vel=1.0, p=None, layers=(.3, .55, .8, 1.0), kick=False, key=None):
    """Drum part. bars: bar numbers; pats: list of patterns cycled per bar (or dict bar -> pattern). fn(vel, r) renders a hit;
    a few variations per velocity layer are cached so that no two neighbours are identical."""
    cache = {}
    for i, b in enumerate(bars):
        pt = pats.get(b) if isinstance(pats, dict) else pats[i % len(pats)]
        if not pt: continue
        for t, v in grid(pt, step):
            v = c.vel(v * vel); l = int(np.argmin([abs(v - x) for x in layers])); k = int(c.r.integers(bank))
            if (l, k) not in cache: cache[l, k] = fn(layers[l], rng(song.name, c.name, key or '', l, k))
            pp = p(t) if callable(p) else p
            beat = song.bar(b, t); sec = c.when(beat); c.put(beat, cache[l, k], v / layers[l], p=pp, sec=sec)
            if kick and v > .4: song.kicks.append(sec % song.sec)


def chords(song, c, prog, fn, role='chord', gain=1.0, over=0.0):
    """Sustained chords. prog: [(bar, beats, [midi...])]; fn(ms, seconds, vel, r)."""
    for b, d, ms, *o in prog:
        t = song.bar(b) + (o[0] if o else 0); c.put(t, fn(ms, (d + over) * song.spb, .75, c.r), gain, jit=False)
        for m in ms: c.note(t, d, m, .6, role)


def comp(song, c, prog, pats, fn, roll=.012, role='chord', vel=1.0, up=False):
    """Rhythmic chords: pats = list (cycled per chord) of [(beat, dur, vel)...]; notes are rolled slightly."""
    for i, (b, d, ms, *o) in enumerate(prog):
        t0 = song.bar(b) + (o[0] if o else 0)
        for t, q, v in pats[i % len(pats)]:
            if t >= d: continue
            q = min(q, d - t); sec = c.when(t0 + t); vv = c.vel(v * vel)
            for j, m in enumerate(ms if not up or t % 1 < .01 else ms[::-1]):
                c.put(0, fn(m, q * song.spb, vv * c.r.uniform(.85, 1.05), c.r), sec=sec + j * roll * c.r.uniform(.6, 1.3), p=np.clip(-.35 + .7 * j / max(1, len(ms) - 1), -1, 1)); c.note(t0 + t, q, m, vv, role)


def bass_part(song, c, notes, fn, vel=.82, legato=.95):
    """fn(m, seconds, vel, r, glide_from)"""
    prev = None
    for t, d, m, f in notes:
        v = c.vel(vel + (.10 if t % song.bpb < .01 else 0) + (.1 if '>' in f else 0) - (.2 if '<' in f else 0))
        c.put(t, fn(m, d * song.spb * legato * (.5 if '.' in f else 1), v, c.r, prev if 's' in f else None)); c.note(t, d, m, v, 'bass'); prev = m


def arp(song, c, prog, pattern, fn, step=.5, gate=1.0, vel=.6, acc=None, spread=.5, octaves=0, role='chord'):
    """Arpeggio over chords. pattern: list of chord-tone indices (None = rest), indices past the chord wrap an octave up."""
    for b, d, ms, *o in prog:
        t0 = song.bar(b) + (o[0] if o else 0); n = int(round(d / step))
        for i in range(n):
            k = pattern[(int(round((t0 % (len(pattern) * step)) / step)) + i) % len(pattern)]
            if k is None: continue
            m = ms[k % len(ms)] + 12 * (k // len(ms)) + 12 * octaves; v = c.vel(vel * (acc[i % len(acc)] if acc else 1.0))
            c.put(t0 + i * step, fn(m, step * gate * song.spb, v, c.r), p=spread * math.sin(i * 1.7 + k)); c.note(t0 + i * step, step * gate, m, v, role)
