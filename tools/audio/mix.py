"""Sequencer, mixer and mastering for looped songs with two stems.

A Song owns channels; every channel has a buffer of exactly one loop, and notes that ring past the end wrap around, so
the result is truly periodic. Channel levels are set by loudness (LUFS of the active part), not by peak, which keeps
the balance predictable without listening. Stem 'a' = harmony, bass, light percussion; stem 'b' = drums and lead.
"""
import math, re, time
import numpy as np
from dsp import *
from instruments import body


# ------------------------------------------------------------------ note text
def mel(text, bpb, start=0.0, tr=0):
    """'A4:1.5 C5:.5 | +:1 D5:1:m -:2' -> [(beat, dur, midi, flags)]. '-' is a rest, '+' ties: it holds the note before.
    Every bar must add up to bpb beats."""
    out, t = [], start
    for b, bar in enumerate(x for x in text.replace('\n', ' ').split('|') if x.strip()):
        t0 = t
        for tok in bar.split():
            p = tok.split(':'); d = float(p[1]) if len(p) > 1 and p[1] else 1.0; f = p[2] if len(p) > 2 else ''
            if p[0] == '+': q = out[-1]; assert abs(q[0] + q[1] - t) < 1e-6, f'bar {b + 1}: nothing to tie'; out[-1] = (q[0], q[1] + d) + q[2:]
            elif p[0] != '-': out.append((t, d, note(p[0]) + tr, f))
            t += d
        assert abs(t - t0 - bpb) < 1e-6, f'bar {b + 1} "{bar.strip()}" has {t - t0:g} beats, not {bpb}'
    return out


def ch(text): return [note(x) for x in text.split()]


def diatonic(notes, scale):
    """Ornaments take their neighbour from the scale (pitch classes): m/n, u/w, t/T, r/R go up a whole or half tone, g/h down.
    Where the scale has a gap of three semitones the ornament is left out."""
    up, down = {'m': 'mn', 'n': 'mn', 'u': 'uw', 'w': 'uw', 't': 'tT', 'T': 'tT', 'r': 'rR', 'R': 'rR'}, {'g': 'gh', 'h': 'gh'}; out = []
    for t, d, m, f in notes:
        g = ''
        for c in f:
            if c in up or c in down:
                q = up.get(c) or down[c]; k = 1 if c in up else -1; c = q[0] if (m + 2 * k) % 12 in scale and (m + k) % 12 not in scale else q[1] if (m + k) % 12 in scale else ''
            g += c
        out.append((t, d, m, g))
    return out


def grid(pat, step=.25):
    """'x..X..g.' -> [(beat, velocity)]; X accent, x normal, o medium, g ghost, digits 1-9 = tenths."""
    v = {'X': 1.0, 'x': .82, 'o': .62, 'g': .32, '.': 0}
    return [(i * step, v[c] if c in v else int(c) / 10) for i, c in enumerate(pat.replace(' ', '').replace('|', '')) if c != '.']


# ------------------------------------------------------------------ channels
class Channel:
    def __init__(self, song, name, stem, loud, pan=0.0, eq=(), rev=None, room=None, dly=None, duck=0.0, fx=None, comp=None, human=(4, .06), lay=0.0, width=1.0, role=None, swing=None, autom=None, clip=0):
        self.__dict__.update(song=song, name=name, stem=stem, loud=loud, pan=pan, eq=list(eq), rev=rev, room=room, dly=dly, duck=duck, fx=fx, comp=comp, human=human, lay=lay, width=width, role=role, autom=autom, clip=clip)
        self.swing = song.swing if swing is None else swing
        self.buf = np.zeros((2, song.L), np.float32); self.r = rng(song.name, name); self.used = False

    def when(self, beat, jit=True):
        """Beat -> seconds with swing, laid-back offset and human jitter."""
        s = self.song
        if self.swing:                                    # delay the off-beat sixteenths (or eighths)
            u = s.swing_unit; k = beat / u; f = round(k)
            if abs(k - f) < 1e-3 and f % 2: beat += u * self.swing
        t = beat * s.spb + self.lay / 1000
        return t + (np.clip(self.r.normal(0, self.human[0]), -2.2 * self.human[0], 2.2 * self.human[0]) / 1000 if jit and self.human[0] else 0)

    def vel(self, v): return float(np.clip(v * (1 + self.r.normal(0, self.human[1])), .02, 1.1)) if self.human[1] else v

    def put(self, beat, x, g=1.0, p=None, jit=True, sec=None):
        i = int(round((self.when(beat, jit) if sec is None else sec) * SR)) % self.song.L
        y = pan(x, p) if p is not None else (x if x.ndim == 2 else np.stack([x, x]) * .7071)
        n, L, o = y.shape[1], self.song.L, 0
        while o < n:
            k = min(n - o, L - i); self.buf[:, i:i + k] += (g * y[:, o:o + k]).astype(np.float32); o += k; i = 0
        self.used = True

    def note(self, beat, dur, m, v=.8, role=None): self.song.log.append((self.name, role or self.role, beat % self.song.beats, dur, m, v))


class Song:
    def __init__(self, name, bpm, bpb, bars, swing=0.0, swing_unit=.25, key='', title='', seed=0, scale=''):
        self.name, self.bpb, self.bars, self.swing, self.swing_unit, self.key, self.title = name, bpb, bars, swing, swing_unit, key, title
        self.beats = bars * bpb; self.sec = round(self.beats * 60 / bpm, 2)          # multiples of 10 ms are whole samples at 32, 44.1 and 48 kHz
        self.spb = self.sec / self.beats; self.bpm = 60 / self.spb; self.L = int(round(self.sec * SR))
        self.ch, self.log, self.kicks, self.sections, self.arr = {}, [], [], [], None; self.scale = {note(x + '4') % 12 for x in scale.split()}
        self.r = rng(name, seed); self.t0 = time.time()

    def channel(self, name, stem, loud, **kw): self.ch[name] = c = Channel(self, name, stem, loud, **kw); return c
    def mel(self, text, **kw): n = mel(text, self.bpb, **kw); return diatonic(n, self.scale) if self.scale else n                       # melody with ornaments that fit the key
    def bar(self, b, beat=0.0): return (b - 1) * self.bpb + beat                      # bars count from 1
    def line(self): return np.zeros((2, self.L))

    def lay_line(self, chan, fn, notes, warm=2.0, role='lead', **kw):
        """Render a monophonic Line over the loop. notes: [(beat, dur, midi, vel, opts)]; the loop start gets the end's notes as lead-in."""
        from instruments import Line
        w = smp(warm); ln = Line(self.L + 2 * w, seed=self.name + chan.name)
        for t, d, m, v, o in notes:
            s = chan.when(t) if not o.get('tight') else t * self.spb + chan.lay / 1000; o = {k: x for k, x in o.items() if k != 'tight'}
            s = max(0, s); e = chan.when(t + d, jit=False)
            for off in (-self.sec, 0, self.sec):
                a = s + off + warm
                if a > .01 and a < self.sec + 2 * warm - .05: ln.add(a, max(.03, e - s), m, chan.vel(v), **o)
            chan.note(t, d, m, v, role)
        ln.notes.sort(key=lambda q: q[0])
        for i in range(len(ln.notes) - 1):                                           # close jitter gaps between slurred notes, never overlap
            q, x = ln.notes[i], ln.notes[i + 1]
            if q[0] + q[1] > x[0] - .012: ln.notes[i] = (q[0], max(.02, x[0] - q[0])) + q[2:]
        y = fn(ln, r=rng(self.name, chan.name, 'tone'), **kw); y = stereo(y) if y.ndim == 1 else y
        out = y[:, w:w + self.L].copy(); q = smp(.03); u = np.sin(np.pi / 2 * np.arange(q) / q)          # a note held over the loop point: cross-fade its phases
        out[:, :q] = out[:, :q] * u + y[:, w + self.L:w + self.L + q] * u[::-1]
        chan.buf += (out * .7071).astype(np.float32); chan.used = True

    def auto(self, *pts):
        """Level automation: (bar, dB) points, bars from 1 and fractional; held to the next point unless a ramp is written as two points. Periodic."""
        t = np.arange(self.L) / SR / (self.spb * self.bpb) + 1; x = [p[0] for p in pts]; y = [p[1] for p in pts]
        return undb(np.interp(t, x, y)).astype(np.float32)

    def duck_curve(self, depth, rel=.20, hold=.012, times=None):
        """Side-chain style gain dip at every kick; depth 0..1."""
        g = np.ones(self.L); n = smp(hold + rel); t = np.arange(n) / SR; u = np.clip((t - hold) / rel, 0, 1); s = 1 - depth * (.5 + .5 * np.cos(np.pi * u ** .75))
        a = smp(.004); s[:a] = 1 - depth * np.linspace(0, 1, a) ** .5
        for k in (times if times is not None else self.kicks):
            i = int(round(k * SR)) % self.L; q = (i + np.arange(n)) % self.L; g[q] = np.minimum(g[q], s)
        return g

    # -------------------------------------------------------------- mix-down
    def mix(self, hall=None, room=None, glue=(-19, 1.8, .025, .22), target=-16.0, ceil=-2.2, tilt=(), sat=1.0, wide=0.0, mono=110, verbose=True, solo=None, keep=None):
        L = self.L; st = {'a': np.zeros((2, L)), 'b': np.zeros((2, L))}; sends = {(s, k): np.zeros((2, L)) for s in 'ab' for k in ('hall', 'room')}; rep = []
        hall = hall if hall is not None else make_ir((2.2, 1.9, .9), seed=self.name + 'h', early=14)
        room = room if room is not None else make_ir((.45, .42, .3), pre=.004, seed=self.name + 'r', onset=.004, early=18, er_gain=.6, lo=200, hi=8000)
        for c in self.ch.values():
            if not c.used or (solo and c.name not in solo): continue
            x = c.buf.astype(float)
            if c.fx: x = c.fx(x)
            x = circ_filt(x, *c.eq) if c.eq else x
            if c.clip:                                                                # shave transients by about clip dB
                pk = np.abs(x).max() + 1e-9; u = np.linspace(.05, 6, 400); q = u[np.argmin(np.abs(todb(np.tanh(u) / u) + c.clip))]; x = drive(x, q / pk, k=2)
            if c.width != 1: m = x.mean(0); x = m + (x - m) * c.width
            if c.comp: x = x * circ_gain(lambda q: comp_gain(q, **c.comp), x * undb(-14 - lufs(x)))
            lv = lufs(x); x = x * undb(c.loud - lv)
            if c.pan: x = pan(x, c.pan)
            if c.autom is not None: x = x * c.autom
            if keep is not None: keep[c.name] = x.astype(np.float32)
            if c.dly: d, fb, g = c.dly[:3]; e = pingpong(x, d * self.spb, fb) * undb(g); wet = x + e
            else: wet = x
            if c.rev is not None: sends[c.stem, 'hall'] += wet * undb(c.rev)
            if c.room is not None: sends[c.stem, 'room'] += x * undb(c.room)
            if c.duck: wet = wet * self.duck_curve(c.duck)
            st[c.stem] += wet; pk = todb(np.abs(x).max()); rep.append((c.name, c.stem, c.loud, float(pk), float(pk - c.loud)))
        for s in 'ab':
            for k, ir in (('hall', hall), ('room', room)):
                if np.abs(sends[s, k]).max() > 0:
                    w = circ_conv(sends[s, k], ir)
                    if k == 'hall' and self.kicks: w = w * self.duck_curve(.25, .25)
                    st[s] += w
        a, b = (circ_filt(st[s], ('hp', 24, .7), *tilt) for s in 'ab')
        a, b = (np.stack([x.mean(0) + q, x.mean(0) - q]) for x in (a, b) for q in [circ_filt((x[0] - x[1]) / 2, ('hp', mono, .7), ('hs', 500, .6, wide))])     # bass in the middle, the rest a little wider (dB)
        if sat:                                                                       # console-like saturation per stem, at a defined level
            k = undb(-14 - lufs(a + b)); a, b = soft(a * k, .55 * sat), soft(b * k, .55 * sat)
        if self.arr is not None: a, b = a * self.arr, b * self.arr                     # overall dynamics of the arrangement
        m = a + b; k = undb(-17 - lufs(m)); a, b = a * k, b * k; m = a + b
        th, ra, at, re = glue; side = circ_filt(m, ('hp', 90, .7)); g = circ_gain(lambda q: comp_gain(q, thresh=th, ratio=ra, att=at, rel=re), side); a, b = a * g, b * g
        for _ in range(2):
            k = undb(target - lufs(a + b)); a, b = a * k, b * k
            hot = [a + b] + [x for x in (a, b) if np.abs(x).max() > undb(ceil - .7)]          # each stem alone keeps the ceiling too
            lg = np.minimum.reduce([circ_gain(lambda q: limiter_gain(q, ceil), x) for x in hot]); al, bl = a * lg, b * lg
            if abs(lufs(al + bl) - target) < .1: break
            a, b = al, bl
        a, b = al, bl
        a, b = (x - x.mean(-1, keepdims=True) for x in (a, b))
        if verbose:
            print(f'{self.name}: {self.bpm:.3f} bpm, {self.bars} bars, {self.sec:.2f} s; rendered in {time.time() - self.t0:.0f} s')
            print('  channel       stem  LUFS   peak  crest'); [print(f'  {n:13s} {s}   {l:6.1f} {p:6.1f} {q:5.1f}') for n, s, l, p, q in rep]
            print(f'  glue max {todb(g.min()):.1f} dB, limiter max {todb(lg.min()):.1f} dB (active {np.mean(lg < .98) * 100:.1f} %); a {lufs(a):.1f} b {lufs(b):.1f} a+b {lufs(a + b):.1f} LUFS, true peak {true_peak_db(a + b):.1f} dB')
        return a, b


def body_fx(name, wet=1.0):
    h = body(name)
    return lambda x: circ_conv(x, h) * wet + x * (1 - wet)
