"""Synthesised instruments for the soundtrack. Every function returns a mono (n,) or stereo (2, n) array at 44.1 kHz with
a nominal peak around 1 at full velocity; the mixer sets the level of every channel by loudness, so only the balance
inside an instrument matters here. No samples are used anywhere."""
import math
import numpy as np
from dsp import *

# ================================================================== plucked strings
_IR = {}
def body(name):
    if name in _IR: return _IR[name]
    if name == 'saz':        # long-necked bowl lute: little bass, woody low mids, bright top
        h = body_ir([(108, .15, .15), (188, .55, .13), (262, .42, .10), (347, .42, .09), (520, .25, .07), (640, .35, .06)],
                    dens=(760, 8000, 85), t60=(.060, .016), direct=.76, seed=11, tilt=-1.6)
        h = conv(h, curve_fir([40, 90, 180, 300, 480, 900, 1700, 2700, 4200, 6500, 9000, 13000, 18000], [-28, -14, -5, -4, -5, -2, 2.5, 6.5, 6, 2, -4, -14, -26], 512))
    elif name == 'nylon':
        h = body_ir([(98, .9, .22), (196, 1, .16), (242, .5, .12), (390, .6, .1), (560, .4, .08)], dens=(650, 5000, 90), t60=(.07, .02), direct=.6, seed=5, tilt=-4)
        h = conv(h, curve_fir([40, 80, 200, 1000, 3000, 6000, 12000], [-16, -4, 1, 0, -2, -9, -26], 512))
    elif name == 'fiddle':   # small, shallow Black Sea kemençe: nasal, no low end
        h = body_ir([(420, .3, .04), (560, .45, .035), (730, .4, .03), (980, .6, .03)], dens=(1100, 8000, 130), t60=(.026, .009), direct=.68, seed=21, tilt=-1.2)
        h = conv(h, curve_fir([100, 250, 420, 600, 850, 1250, 1900, 2800, 4000, 6500, 10000, 16000], [-40, -22, -10, -6, -4, 2, 1, 6, 3, -6, -18, -40], 512))
    elif name == 'cab':      # closed-back 4x12: tight lows, mid presence, steep top
        h = curve_fir([30, 70, 100, 130, 220, 420, 800, 1500, 2300, 3100, 4200, 5000, 6000, 8000, 12000, 20000],
                      [-34, -8, 2, 3, 0, -3, -1, 1, 4, 5, 1, -7, -17, -30, -46, -60], 1024)
        c = np.zeros(400); c[0] = 1; c[smp(.00042)] = -.22; c[smp(.0011)] = .12; c[smp(.0023)] = -.07
        h = conv(h, c)
    elif name == 'bass':
        h = curve_fir([20, 35, 60, 100, 200, 400, 800, 1800, 3000, 5000, 9000], [-18, -3, 1.5, 1, 0, -2.5, 0, 1, -4, -16, -40], 1024)
    _IR[name] = h
    return h


def _fret_steps(semi, t):
    """Pitch offsets of a slide over frets: semi -> 0 in t seconds, stepping through the semitones."""
    k = max(1, int(round(abs(semi)))); s = np.sign(semi)
    return [(i * t / k, s * (k - i)) for i in range(k)] + [(t, 0.0)]


def bend_curve(n, steps=(), glide=0.006, vib=None, scoop=0.0, r=None):
    """Playback ratio from stepwise pitch offsets [(t, semitones)...], optional vibrato (delay, rate, cents) and attack sharpness (cents)."""
    st = np.zeros(n)
    if steps:
        prev = steps[0][1]; st[:] = prev
        for t, v in steps[1:]:
            i = smp(t); g = max(2, smp(glide))
            if i >= n: break
            e = min(n, i + g); st[i:e] = prev + (v - prev) * (0.5 - 0.5 * np.cos(np.pi * np.arange(e - i) / g)); st[e:] = v; prev = v
    t = np.arange(n) / SR
    if vib:
        d, rate, cents = vib; st += cents / 100 * np.clip((t - d) / 0.25, 0, 1) * np.sin(TAU * rate * np.maximum(0, t - d))
    if scoop: st += scoop / 100 * np.exp(-t / 0.05)
    return 2.0 ** (st / 12)


def saz(m, dur, vel=.8, r=None, steps=(), vib=None, octave=True, up=False, damp=None, ring=.25):
    """Bağlama course: two steel strings a few cents apart plus the wound string an octave below, pick noise, no body yet."""
    r = r or rng('saz', m); f = mtof(m); n = smp(dur + ring)
    parts = []; cut = 2600 + 5200 * vel ** 1.5; pos = .105 + .03 * r.random()
    if up: cut *= .8; pos *= .8
    voices = [(0, -1.9, 1.0), (.0028, 2.3, .85)] + ([(.0055, .8, .42)] if octave else [])
    if up: voices = [(a, c, g) for (a, _, _), (_, c, g) in zip(voices, voices[::-1])]
    for i, (dt, cents, g) in enumerate(voices):
        low = octave and abs(cents - .8) < 1e-6; ff = f * (0.5 if low else 1) * 2 ** ((cents + r.normal(0, .5)) / 1200)
        y = ks(ff, dur + ring + .1, t60=(2.4 if not low else 3.0) * (330 / max(f, 200)) ** .5, damp=(.95 if not low else 2.0) if damp is None else damp,
               pos=pos * (.5 if low else 1), slope=.86, cut=cut * (.6 if low else 1), noise=.22 + .1 * r.random(), r=r, mute=(dur, .14))
        parts.append((smp(dt * (.8 + .5 * r.random())), y * g))
    y = pad_sum(parts); k = min(n + 200, len(y)); y = y[:k]
    if steps or vib: y = warp(y, bend_curve(k, steps, vib=vib, scoop=7 * vel))
    else: y = warp(y, bend_curve(k, scoop=7 * vel))
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    pk = filt(r.standard_normal(smp(.012)), ('bp', 3300 if not up else 4200, .8)) * expdec(smp(.012), .009)
    tok = modal([240, 390, 610], [1, .7, .4], [.03, .022, .015], .05) * .35
    y = fade(y / 2.4, .0007, .04); mixin(y, pk, 0, .55 * vel); mixin(y, tok, 0, .30 * vel ** 2)
    if steps:                                         # fretting fingers click a little
        for t, v in steps[1:]: mixin(y, filt(r.standard_normal(200), ('bp', 2100, 1)) * expdec(200, .004), smp(t), .10 * vel)
    return y * (.25 + .75 * vel)


def saz_strum(ms, dur, vel=.7, r=None, up=False, spread=.011, ring=.4):
    """A mızrap stroke across open courses."""
    r = r or rng('strum', *ms); o = ms[::-1] if up else ms
    return pad_sum([(smp(i * spread * (.8 + .4 * r.random())), saz(m, dur, vel * (1 - .12 * i) * r.uniform(.9, 1.05), r, octave=False, up=up, ring=ring)) for i, m in enumerate(o)])


def nylon(m, dur, vel=.7, r=None, ring=.5):
    r = r or rng('nyl', m); f = mtof(m)
    y = ks(f * 2 ** (r.normal(0, 1.2) / 1200), dur + ring, t60=2.6 * (200 / f) ** .4, damp=5.5, pos=.17 + .05 * r.random(), slope=1.15, cut=1500 + 2600 * vel, noise=.10, r=r, mute=(dur, .25))
    y = warp(y, bend_curve(len(y), scoop=4 * vel))
    n = filt(r.standard_normal(700), ('bp', 1700, .8)) * expdec(700, .012); y = fade(y / 2.4, .0012, .06); mixin(y, n, 0, .10 * vel)
    return y * (.2 + .8 * vel)


def kanun(m, dur, vel=.7, r=None, ring=.45):
    """Turkish zither: three strings per note, plucked close to the bridge with a plectrum on the finger."""
    r = r or rng('kanun', m); f = mtof(m); n = smp(dur + ring)
    y = pad_sum([(smp(i * .0013 * r.random()), ks(f * 2 ** ((c + r.normal(0, .5)) / 1200), dur + ring, t60=1.5 * (440 / f) ** .5, damp=1.4, pos=.075 + .025 * r.random(), slope=.88, cut=2600 + 4600 * vel, noise=.16, r=r, mute=(dur + ring * .55, .3))) for i, c in enumerate((-1.8, .2, 2.1))])[:n]
    pk = filt(r.standard_normal(smp(.008)), ('bp', 4300, .8)) * expdec(smp(.008), .006); y = fade(y / 4.2, .0006, .05); mixin(y, pk, 0, .4 * vel)
    return y * (.25 + .75 * vel)


# ================================================================== free reeds
def accordion(ms, dur, vel=.7, r=None, rel=.045, cents=10, swell=0.0):
    """Accordion chord: three reeds per key (true, sharp, flat), pressure of the bellows, the click of the buttons. Stereo."""
    r = r or rng('acc', *ms); n = smp(dur + rel); t = np.arange(n) / SR; y = np.zeros((2, n))
    for i, m in enumerate(ms):
        for c, g, p in ((0, 1, 0), (cents, .75, .5), (-.8 * cents, .6, -.5)):
            f = mtof(m) * 2 ** ((c + r.normal(0, .7)) / 1200); p0 = r.random(); y += pan(osc('pulse.23', f, n, p0, 9000) * .55 + osc('saw', f, n, p0, 9000) * .45, np.clip(p + (i - 1) * .12, -1, 1)) * g
    g = np.minimum(1, t / .013) ** 1.3 * np.clip((dur + rel - t) / rel, 0, 1) * (1 + swell * np.clip(t / max(dur, .1), 0, 1)) * (1 + .03 * smooth_noise(n, 6, r))
    y = filt(y * g, ('hp', 175), ('peak', 480, .9, 1.5), ('peak', 1350, 1.0, 3), ('peak', 2900, .9, 3.5), ('lp', 6800, .7))
    k = filt(r.standard_normal((2, 420)), ('bp', 1700, .7)) * expdec(420, .007); mixin(y, k, 0, .22)
    return y * (.2 + .8 * vel) / math.sqrt(len(ms)) * .42


# ================================================================== electric guitar and bass
def guitar_string(m, dur, vel, r, palm=False, ring=.08, cents=0.0):
    f = mtof(m) * 2 ** (cents / 1200)
    y = ks(f, dur + ring, t60=(.34 if palm else 5.0) * (110 / f) ** .3, damp=14 if palm else 1.6, pos=.085 if palm else .14, slope=1.0, cut=2600 if palm else 3600 + 2500 * vel,
           noise=.12 + (.12 if palm else 0), r=r, mute=(dur, .05))
    y = warp(y, bend_curve(len(y), scoop=(16 if palm else 9) * vel))
    return fade(y / 2.4, .0006, .02) * (.35 + .65 * vel)


def power_chord(m, dur, vel=.9, r=None, palm=False, up=False, notes=(0, 7, 12), cents=0.0):
    r = r or rng('pc', m); sp = .0035 if palm else .008
    ns = list(notes)[::-1] if up else list(notes)
    return pad_sum([(smp(i * sp * r.uniform(.7, 1.4)), guitar_string(m + k, dur, vel * r.uniform(.88, 1), r, palm, cents=cents + r.normal(0, 1.5))) for i, k in enumerate(ns)])


def amp_sim(x, gain=14.0, mid=5.0, tight=110, bright=0.0, cab='cab'):
    """High-gain amp on a whole (periodic, mono) performance, so notes intermodulate: tighten, boost mids, two tube-like
    stages, cabinet."""
    y = circ_filt(x, ('hp', tight), ('peak', 850, .7, mid), ('hs', 2500, .7, bright)); s4 = SR * 4; sos = sos_of([('hp1', 60), ('lp', 7200, .6)], s4)
    def tubes(u):
        v = np.tanh(gain * u + .25) - math.tanh(.25); w = min(s4 // 10, v.shape[-1])
        v = signal.sosfilt(sos, np.concatenate([v[:, -w:], v], -1))[:, w:]
        return np.tanh(1.9 * v - .12) + math.tanh(.12)
    return circ_filt(circ_conv(oversampled(tubes, y, 4), body(cab)), ('hp', 70))


def pick_bass(m, dur, vel=.8, r=None, ring=.05, tone=1.0, finger=False):
    r = r or rng('bass', m); f = mtof(m)
    y = ks(f * 2 ** (r.normal(0, .8) / 1200), dur + ring, t60=3.6 if not finger else 2.6, damp=5 if not finger else 14, pos=.12 if not finger else .22, slope=.95 if not finger else 1.15,
           cut=(1500 + 2200 * vel) * tone * (1 if not finger else .42), noise=.12 if not finger else .05, r=r, mute=(dur, .07))
    y = warp(y, bend_curve(len(y), scoop=12 * vel)); n = len(y); t = np.arange(n) / SR
    y = y / 2.6 + .45 * np.sin(TAU * f * t) * np.exp(-t / 1.2) * np.clip((dur + ring - t) / ring, 0, 1)
    k = filt(r.standard_normal(500), ('bp', 1900 if not finger else 700, .7)) * expdec(500, .008)
    y = fade(y, .0012, .03); mixin(y, k, 0, (.22 if not finger else .10) * vel)
    return y * (.3 + .7 * vel)


def sub(m, dur, vel=.9, a=.006, rel=.06, harm=.25, glide_from=None, glide=.06, drop=0.0):
    """Sine sub with a little second and third harmonic so that it survives small speakers."""
    n = smp(dur + rel); f = np.full(n, float(mtof(m)))
    if glide_from is not None: t = np.arange(n) / SR; f = f * 2 ** ((glide_from - m) / 12 * np.exp(-t / glide * 3))
    if drop: t = np.arange(n) / SR; f = f * (1 + drop * np.exp(-t / .018))
    p = phase(f, n) * TAU; y = np.sin(p) + harm * .55 * np.sin(2 * p + .4) + harm * .35 * np.sin(3 * p)
    e = np.minimum(1, np.arange(n) / smp(a)); g = smp(rel); e[-g:] *= .5 + .5 * np.cos(np.pi * np.arange(g) / g)
    return y * e * vel * .8


# ================================================================== keys and bells
def epiano(m, dur, vel=.7, r=None, rel=.18):
    """Tine piano: slow sine bar, bell-like tine partials, asymmetric pickup that adds even harmonics with velocity."""
    r = r or rng('ep', m); f = mtof(m) * 2 ** (r.normal(0, 1.0) / 1200); d = dur + rel; k = (261 / f) ** .45
    b = modal([f, f * 2.001, f * 3.003], [1, .10, .035], [5.5 * k, 3.2 * k, 1.8 * k], d)
    tine = modal([f * 7.11, f * 6.27 + 40, min(f * 17.9, 12000)], [.13 * vel, .05 * vel, .025 * vel], [.42 * k, .2 * k, .07], d)
    hammer = filt(r.standard_normal(500), ('lp', 1400)) * expdec(500, .009) * .10
    x = fade(b, .0016, .001); mixin(x, hammer, 0, vel); g = .7 + 1.9 * vel
    y = (np.tanh(g * x + .38) - math.tanh(.38)) / math.tanh(g * .75) + tine
    y -= signal.sosfilt(sos_of([('lp1', 12)]), y)
    q = smp(rel); y[-q:] *= np.exp(-4 * np.arange(q) / q) * np.linspace(1, 0, q)
    return y * (.18 + .82 * vel) * .8


def bell(m, dur, vel=.7, kind='ice', r=None):
    r = r or rng('bell', m, kind); f = mtof(m)
    if kind == 'ice':        # glassy: near-harmonic pair with slow beating plus free-bar overtones
        fr = [1, 1.0016, 2.0, 2.756, 3.0, 4.08, 5.404, 6.77, 8.93]; am = [1, .55, .42, .30, .12, .14, .16 * vel, .07 * vel, .07 * vel]; T = [2.8, 2.6, 1.7, 1.1, .9, .7, .42, .3, .2]
    elif kind == 'glock': fr = [1, 2.756, 5.404, 8.933]; am = [1, .35, .25 * vel, .12 * vel]; T = [1.8, .7, .32, .15]
    elif kind == 'celesta': fr = [1, 2.0, 3.0, 4.02, 6.1, 9.3]; am = [1, .22, .08, .22, .08 * vel, .05 * vel]; T = [1.5, 1.0, .7, .45, .2, .1]
    elif kind == 'cow': fr = [1, 1.48, 2.06, 2.66, 3.52, 4.44, 5.6]; am = [1, .9, .6, .5, .5, .3, .2]; T = [.7, .6, .45, .35, .25, .2, .15]
    fr = np.array(fr) * f * 2 ** (r.normal(0, .8, len(fr)) / 1200); k = (880 / f) ** .5
    y = modal(fr, np.array(am) * r.uniform(.9, 1.1, len(am)), np.array(T) * k, dur, phases=r.uniform(-.4, .4, len(fr)))
    c = filt(r.standard_normal(300), ('hp', 3500)) * expdec(300, .004); y = fade(y, .0008, .03); mixin(y, c, 0, .12 * vel)
    return y * (.2 + .8 * vel) * .5


# ================================================================== synths
def supersaw(m, n, voices=7, cents=14, r=None, kind='saw', top=15000, width=1.0, drift=2.0):
    """Stereo stack of detuned band-limited oscillators."""
    r = r or rng('ss', m, n); f = mtof(m); y = np.zeros((2, n)); d = np.linspace(-1, 1, voices) if voices > 1 else np.zeros(1)
    for i, x in enumerate(d):
        c = cents * np.sign(x) * abs(x) ** 1.3 + r.normal(0, .6)
        ff = f * 2 ** (c / 1200)
        if drift and n > SR // 4: ff = ff * 2 ** (drift * smooth_noise(n, .7, r) / 1200)
        s = osc(kind, ff, n, r.random(), top); p = (x if i % 2 else -x) * width * .85
        a = (p + 1) * np.pi / 4; y[0] += s * math.cos(a); y[1] += s * math.sin(a)
    return y / math.sqrt(voices)


def pad(ms, dur, a=.6, rel=1.2, cut=1400, open_=0.0, voices=5, cents=13, vel=.7, r=None, kind='saw', air=.02, sub_=0.0, lfo=.12, hp=130):
    """Warm polyphonic pad: detuned saws, slow filter movement, a breath of noise."""
    r = r or rng('pad', *ms); n = smp(dur + rel); y = np.zeros((2, n))
    for i, m in enumerate(ms): y += supersaw(m, n, voices, cents, r, kind, top=min(15000, cut * 6)) * (1 - .05 * i)
    t = np.arange(n) / SR; u = np.clip(t / max(dur, .1), 0, 1)
    fc = cut * 2 ** (open_ * u) * (1 + lfo * np.sin(TAU * (.13 + .05 * r.random()) * t + r.random() * 6))
    y = np.stack([tv_filter(c, fc * w, .75, 'lp', 2, 256) for c, w in zip(y, (1.0, 1.04))])
    if air: y += np.stack([band_noise(n, 1500, 7000, r) for _ in 'lr']) * air * 2
    if sub_: y += sub_ * np.sin(TAU * mtof(ms[0]) * t)
    g = np.minimum(1, t / a); g = g * g * (3 - 2 * g); q = smp(rel); g[-q:] *= (.5 + .5 * np.cos(np.pi * np.arange(q) / q)) ** 1.5
    return filt(y * g, ('hp', hp)) * vel / math.sqrt(len(ms)) * .8


def glass_pad(ms, dur, a=.9, rel=2.0, vel=.7, r=None, bright=.6):
    """Icy pad: sine partials that shimmer independently."""
    r = r or rng('glass', *ms); n = smp(dur + rel); y = np.zeros((2, n)); t = np.arange(n) / SR
    for m in ms:
        for k, amp in zip((1, 2, 3, 4, 6, 8, 11), (1, .5, .28, .22, .12, .09, .04)):
            f = mtof(m) * k * 2 ** (r.normal(0, 2.5) / 1200)
            if f > 11000: continue
            am = amp * bright ** (k > 2) * np.clip(.55 + .45 * smooth_noise(n, .9 + .25 * k, r), 0, 1.6); s = np.sin(TAU * f * t + r.random() * 6) * am; p = r.uniform(-.8, .8); q = (p + 1) * np.pi / 4
            y[0] += s * math.cos(q); y[1] += s * math.sin(q)
    g = np.minimum(1, t / a); g = g * g * (3 - 2 * g); q = smp(rel); g[-q:] *= (.5 + .5 * np.cos(np.pi * np.arange(q) / q)) ** 1.5
    return y * g * vel / math.sqrt(len(ms)) * .45


def pluck_synth(m, dur, vel=.8, cut=(4200, 500), dec=.12, res=1.6, r=None, kind='saw', cents=8, voices=3, rel=.12):
    """Classic subtractive pluck / arpeggio voice with a filter envelope. Stereo."""
    r = r or rng('pl', m); n = smp(dur + rel); y = supersaw(m, n, voices, cents, r, kind, drift=0, width=.7); t = np.arange(n) / SR
    fc = cut[1] + (cut[0] * (.45 + .55 * vel) - cut[1]) * np.exp(-t / dec) + mtof(m) * .5
    y = np.stack([tv_filter(c, fc, res, 'lp', 2, 64) for c in y])
    e = np.exp(-t / (dec * 3.2)) * .8 + .2; q = smp(rel); e[-q:] *= np.linspace(1, 0, q) ** 1.5; e[:44] *= np.linspace(0, 1, 44)
    return y * e * vel * .8


def synth_bass(m, dur, vel=.85, cut=(1500, 190), dec=.14, res=1.3, r=None, rel=.03, sub_=.55, kind='saw', glide_from=None):
    """Mono synth bass: saw + square an octave down through a filter envelope, sine foundation."""
    r = r or rng('sb', m); n = smp(dur + rel); t = np.arange(n) / SR; f = np.full(n, float(mtof(m)))
    if glide_from is not None: f *= 2 ** ((glide_from - m) / 12 * np.exp(-t / .02))
    y = .6 * osc(kind, f, n, r.random()) + .35 * osc('square', f * 1.003, n, r.random())
    fc = cut[1] + cut[0] * (.35 + .65 * vel) * np.exp(-t / dec) + mtof(m) * 1.2
    y = tv_filter(y, fc, res, 'lp', 4, 64) + sub_ * np.sin(TAU * phase(f, n))
    e = np.minimum(1, t / .002) * (.72 + .28 * np.exp(-t / .1)); q = smp(rel); e[-q:] *= np.linspace(1, 0, q)
    return y * e * vel * .7


def reese(m, dur, vel=.8, r=None, cut=520, rel=.05, move=.35, glide_from=None):
    """Detuned saws that phase against each other, for liquid drum & bass; low end left to the sub."""
    r = r or rng('reese', m); n = smp(dur + rel); t = np.arange(n) / SR; f = np.full(n, float(mtof(m)))
    if glide_from is not None: f *= 2 ** ((glide_from - m) / 12 * np.exp(-t / .03))
    y = np.stack([osc('saw', f * 2 ** (c / 1200), n, r.random(), 6000) + osc('saw', f * 2 ** (-c * .8 / 1200), n, r.random(), 6000) for c in (11, 14)])
    fc = cut * 2 ** (move * np.sin(TAU * .4 * t + r.random() * 6))
    y = np.stack([tv_filter(c, fc, .9, 'lp', 4, 128) for c in y]); y = filt(y, ('hp', 85))
    e = np.minimum(1, t / .008); q = smp(rel); e[-q:] *= np.linspace(1, 0, q)
    return y * e * vel * .5


# ================================================================== monophonic expressive lines (winds, bowed strings)
class Line:
    """Collects the notes of a monophonic part and renders pitch, loudness and brightness curves for the whole phrase,
    so that legato, slides, ornaments and vibrato are continuous like on a real instrument.
    Loudness has three layers: an arch over every phrase (notes between two breaths), a swell inside long notes and the
    attack of each note (soft for winds, a bite for bows). Brightness follows loudness, so the tone opens and closes."""
    def __init__(self, n, seed=1):
        self.n, self.r, self.notes = n, rng('line', seed), []

    def add(self, t, dur, m, vel=.8, orn=None, slur=False, vib=1.0, scoop=None): self.notes.append((t, dur, m, vel, orn, slur, vib, scoop))

    def phrases(self, gap=.10):
        """Position of every note inside its phrase: [(start, end)] per note."""
        ns = sorted(self.notes); out, first = [None] * len(ns), 0
        for i, q in enumerate(ns):
            if i + 1 == len(ns) or ns[i + 1][0] - (q[0] + q[1]) > gap:
                for k in range(first, i + 1): out[k] = (ns[first][0], q[0] + q[1])
                first = i + 1
        return out

    def curves(self, port=.05, attack=.03, release=.07, vib_rate=5.3, vib_cents=22, vib_delay=.22, scoop=-.6, dip=.75, tilt=.12, jitter=3.0, orn_t=.052, arch=.22, swell=.30, bite=0.0, vib_am=.10, wobble=.045, soft=.014):
        n, r = self.n, self.r; st = np.full(n, np.nan); amp = np.zeros(n); vd = np.zeros(n); on = []
        notes = sorted(self.notes); ph = self.phrases(); prev_end, prev_m = -9.0, None
        for k, (t, dur, m, vel, orn, slur, vib, sc) in enumerate(notes):
            nxt = notes[k + 1] if k + 1 < len(notes) else None
            i0, i1 = max(0, smp(t)), min(n, smp(t + dur)); L = i1 - i0
            if L <= 10: continue
            leg = prev_m is not None and t - prev_end < .035
            u = np.arange(L) / SR; seg = np.full(L, float(m)); s0 = sc if sc is not None else scoop
            if leg:                                                     # glide from the previous note
                g = port * (1.0 if not slur else 1.25) * (.8 + .4 * r.random()); x = np.clip(u / g, 0, 1); seg += (prev_m - m) * (1 - x * x * (3 - 2 * x))
            elif s0: seg += s0 * r.uniform(.7, 1.3) * np.exp(-u / (.028 if sc is None else .055))
            if orn:
                o = orn_t * (.9 + .2 * r.random())
                pat = {'mord': [(0, 0), (o, 1), (2 * o, 0)], 'umord': [(0, 0), (o, 2), (2 * o, 0)], 'lmord': [(0, 0), (o, -1), (2 * o, 0)], 'lmord2': [(0, 0), (o, -2), (2 * o, 0)], 'grace': [(0, 1), (o * .8, 0)], 'grace2': [(0, 2), (o * .8, 0)], 'gracel': [(0, -2), (o * .8, 0)],
                       'turn': [(0, 0), (o, 2), (2 * o, 0), (3 * o, -1), (4 * o, 0)], 'turn1': [(0, 0), (o, 1), (2 * o, 0), (3 * o, -2), (4 * o, 0)],
                       'fall': [(0, 0), (max(.05, dur - .12), 0), (dur - .02, -2)]}.get(orn)
                if orn.startswith('trill'): iv = int(orn[5:] or 1); q = max(2, int((dur - .06) / (o * 1.12))); pat = [(j * o * 1.12, iv if j % 2 else 0) for j in range(q - q % 2)] + [((q - q % 2) * o * 1.12, 0)]
                c = np.interp(u, [p[0] for p in pat for _ in (0, 1)], [0] * (2 * len(pat))) * 0
                for (ta, va), (tb, vb) in zip(pat, pat[1:]): x = np.clip((u - tb) / .012 + .5, 0, 1); c += (vb - va) * x * x * (3 - 2 * x)
                seg += pat[0][1] + c
            st[i0:i1] = seg; x = np.clip(u / max(dur, .05), 0, 1); long_ = np.clip((dur - .30) / .55, 0, 1)
            if dur > vib_delay * 1.4: q = np.clip((u - vib_delay * r.uniform(.75, 1.35)) / (.20 + .35 * dur), 0, 1); vd[i0:i1] = q * vib * r.uniform(.8, 1.2)     # vibrato grows through the note
            e = np.ones(L); na = max(2, smp(attack * r.uniform(.85, 1.2) * (.6 if slur else 1 + .8 * long_ * (not leg)))); f0 = (dip if slur else dip * .55) if leg else 0.0
            na = min(na, L); e[:na] = f0 + (1 - f0) * (.5 - .5 * np.cos(np.pi * np.arange(na) / na))
            e *= 1 + tilt * np.sin(np.pi * x) - tilt * .8 * x
            top = r.uniform(.38, .62); e *= 1 + swell * long_ * (np.where(x < top, np.sin(np.pi / 2 * x / top), np.cos(np.pi / 2 * (x - top) / (1 - top) * .86)) - .82) * 1.25        # a long note opens up and falls away again
            if bite: e *= 1 + bite * (.4 if slur else 1) * np.exp(-u / .035)
            nl = nxt is not None and nxt[0] - (t + dur) < .035
            if not nl: q = min(L, smp(release)); e[-q:] *= .5 + .5 * np.cos(np.pi * np.arange(1, q + 1) / q)
            pa, pb = ph[k]; z = np.clip((t + u - pa) / max(pb - pa, .8), 0, 1); e *= 1 - arch + arch * np.sin(np.pi * np.clip(.16 + .74 * z, 0, 1)) ** 1.2 * 1.25      # the breath of the phrase
            amp[i0:i1] = vel * e; on.append((i0, vel, leg, slur)); prev_end, prev_m = t + dur, m
        idx = np.nonzero(~np.isnan(st))[0]
        if not len(idx): return np.full(n, 440.0), amp, amp, on
        st = np.interp(np.arange(n), idx, st[idx])
        w = TAU * phase(vib_rate * (1 + .07 * smooth_noise(n, .8, r)) * (.94 + .10 * np.clip(vd, 0, 1)), n)
        v = np.sin(w) * vd; st += v * vib_cents / 100 + jitter / 100 * smooth_noise(n, 9, r) + jitter * .8 / 100 * smooth_noise(n, 1.1, r)
        q = smp(soft) | 1; h = np.hanning(q + 2)[1:-1]; amp = signal.fftconvolve(amp, h / h.sum(), 'same')                  # no steps in loudness where notes meet
        amp = amp * (1 + vib_am * np.sin(w - .6) * vd) * (1 + wobble * smooth_noise(n, 7, r))
        return mtof(st), np.maximum(amp, 0), v, on


def _harm_db(points, K):
    """Expand a short list of harmonic levels in dB to K harmonics by continuing its final slope."""
    p = np.array(points, float); x = np.arange(1, K + 1)
    sl = (p[-1] - p[-3]) / math.log2(len(p) / (len(p) - 2))
    return np.where(x <= len(p), p[np.minimum(x, len(p)) - 1], p[-1] + sl * np.log2(x / len(p)))


def _render_harm(f0, amp, bright, K, table_fn, hop=256, live=0.0, r=None):
    """Additive tone whose spectrum is a function of pitch and brightness. live: dB of slow, independent movement per
    harmonic, which is what separates a blown or bowed tone from an organ."""
    n = len(f0); ci = np.arange(0, n + hop, hop); ci = np.minimum(ci, n - 1); A = np.empty((K, len(ci)))
    d = table_fn(f0[ci], bright[ci], K)
    if live: d = d + live * np.clip(.35 + .12 * np.arange(K), 0, 1)[:, None] * np.stack([smooth_noise(len(ci), 5.0, r, SR / hop) for _ in range(K)])
    A[:] = undb(d); A *= amp[ci]
    return additive(f0, A, n)


def _lag(x, tau):
    """Brightness trails loudness a little."""
    return onepole(x, tau)


def clarinet(line, r=None, growl=.0, **kw):
    """Turkish G-clarinet style lead: odd-harmonic low register, singing upper register, audible breath, wide late vibrato, slides."""
    r = r or rng('clar'); p = dict(port=.075, attack=.042, release=.10, vib_rate=5.0, vib_cents=34, vib_delay=.26, scoop=-1.1, dip=.72, arch=.34, swell=.48, vib_am=.15, jitter=4.0); p.update(kw)
    f0, amp, v, on = line.curves(**p); n = len(f0); b = np.clip(_lag(amp, .018) * 1.06 - .04, 0, 1.15); K = 32
    lo = _harm_db([0, -27, -3, -23, -8, -20, -12, -18, -17, -21, -21, -25], K); hi = _harm_db([0, -12, -8, -15, -17, -21, -24, -28, -31, -35], K); k = np.arange(1, K + 1)[:, None]
    def tab(f, br, K):
        u = np.clip((ftom(f) - 62) / 13, 0, 1); base = lo[:, None] * (1 - u) + hi[:, None] * u; fk = k * f
        return base - (1 - br) * 9.0 * np.log2(k) - 10 * np.log10(1 + (fk / 4300) ** 4) + 3.5 * np.exp(-((np.log2(fk / 1450)) / .45) ** 2) + 2.5 * np.exp(-((np.log2(fk / 3000)) / .35) ** 2)
    y = _render_harm(f0, amp, b, K, tab, live=2.2, r=r)
    if growl: y = y * (1 + growl * np.sin(TAU * 27 * np.arange(n) / SR + 2 * smooth_noise(n, 3, r)) * np.clip(amp - .75, 0, 1) * 3)
    w = r.standard_normal(n); ny = (filt(w, ('bp', 1900, .5), ('hp', 500)) + .5 * filt(w, ('bp', 5200, .6))) * (amp ** .6) * (1 + .5 * np.sin(TAU * phase(f0, n)))
    puff = np.zeros(n); key = np.zeros(n)
    for i, vel, leg, slur in on:
        if not leg: mixin(puff, filt(r.standard_normal(2600), ('bp', 1500, .5)) * expdec(2600, .05) * np.minimum(1, np.arange(2600) / 260), i, vel * r.uniform(.5, 1))
        else: mixin(key, modal([1150, 2300, 3700], [1, .6, .4], [.012, .008, .005], .02), i, .5 * r.uniform(.5, 1))
    return filt(y + .036 * ny + .075 * puff + .010 * filt(key, ('hp', 900)), ('peak', 1500, 1.2, 1.5), ('hp', 120)) * .5


def kemence(line, r=None, double=None, bow=.055, **kw):
    """Black Sea fiddle: stick-slip saw through a small nasal body, a bite of the bow on every stroke, scratch that follows
    bow speed, slightly uneven pressure."""
    r = r or rng('kem'); p = dict(port=.018, attack=.012, release=.045, vib_rate=6.1, vib_cents=18, vib_delay=.16, scoop=-.35, dip=.34, tilt=.10, jitter=6.0, orn_t=.040, arch=.18, swell=.30, bite=.38, vib_am=.12, wobble=.08, soft=.007); p.update(kw)
    f0, amp, v, on = line.curves(**p); n = len(f0); K = 36; k = np.arange(1, K + 1)[:, None]; press = np.clip(_lag(amp, .010) * (1 + .10 * smooth_noise(n, 5, r)), 0, 1.25)
    def tab(f, br, K): return -20 * np.log10(k) * (.76 + .52 * (1 - br)) - 10 * np.log10(1 + (k * f / 7200) ** 3) + 0 * f
    y = _render_harm(f0, amp, press, K, tab, live=3.0, r=r)
    y = y * (1 + .07 * smooth_noise(n, 38, r))
    sl = (phase(f0, n) % 1.0) ** 3                                       # noise bursts once per stick-slip cycle
    ny = filt(r.standard_normal(n), ('bp', 2600, .45)) * amp * (.35 + 1.3 * sl)
    scr = np.zeros(n)
    for i, vel, leg, slur in on:
        if not slur: q = smp(r.uniform(.03, .055)); mixin(scr, filt(r.standard_normal(q), ('bp', r.uniform(1900, 3100), .7)) * expdec(q, q / SR * .8) * np.minimum(1, np.arange(q) / 90), i, vel * r.uniform(.6, 1.2))
    return conv(y + bow * ny * 2.2 + bow * 2.6 * scr, body('fiddle'))[:n] * .35


def tulum(line, r=None, detune=5.0, **kw):
    """Black Sea bagpipe chanter pair: constant pressure, two reeds a few cents apart, strong formants."""
    r = r or rng('tulum'); p = dict(port=.012, attack=.012, release=.04, vib_rate=5.5, vib_cents=6, vib_delay=.2, scoop=0, dip=.80, tilt=.0, jitter=3.5, orn_t=.034, arch=.05, swell=.06, bite=.10, vib_am=.03, wobble=.05, soft=.007); p.update(kw)
    f0, amp, v, on = line.curves(**p); n = len(f0); y = np.zeros(n); K = 28; k = np.arange(1, K + 1)[:, None]
    for d in (-detune / 2, detune / 2):
        f = f0 * 2 ** ((d + 1.8 * smooth_noise(n, 1.5, r)) / 1200)
        def tab(f, br, K):
            fk = k * f
            return -3.0 * np.log2(k) - 10 * np.log10(1 + (fk / 3600) ** 5) + 6 * np.exp(-((np.log2(fk / 1150)) / .38) ** 2) + 7 * np.exp(-((np.log2(fk / 2600)) / .28) ** 2) + np.where(k % 2 == 0, -2.0, 0)
        y += _render_harm(f, amp, amp, K, tab, live=1.6, r=r)
    ny = filt(r.standard_normal(n), ('bp', 3000, .6)) * amp
    return filt(y * .5 + .03 * ny, ('hp', 170), ('peak', 420, 1, -3)) * .28


def ney(line, r=None, **kw):
    """End-blown reed flute: strong breath that arrives before the tone, soft second and third harmonics, slow swells."""
    r = r or rng('ney'); p = dict(port=.09, attack=.11, release=.20, vib_rate=4.7, vib_cents=24, vib_delay=.38, scoop=-1.4, dip=.72, tilt=.16, jitter=6.0, arch=.30, swell=.55, vib_am=.22, wobble=.07); p.update(kw)
    f0, amp, v, on = line.curves(**p); n = len(f0); K = 14; k = np.arange(1, K + 1)[:, None]; h = _harm_db([0, -6, -11, -18, -22, -28, -33], K)[:, None]
    y = _render_harm(f0, amp, np.clip(_lag(amp, .03), 0, 1.1), K, lambda f, br, K: h - (1 - br) * 9 * np.log2(k) + 0 * f, live=2.4, r=r)
    ny = r.standard_normal(n); air = np.maximum(amp, _lag(amp[::-1], .045)[::-1]) ** .65; b1 = tv_filter(ny, f0, 7.0, 'bp', 2, 128) * 2.2 + tv_filter(ny, f0 * 2, 6.0, 'bp', 2, 128) * 1.3 + filt(ny, ('bp', 3600, .5)) * .45 + filt(ny, ('bp', 7500, .7)) * .15
    return filt(y + .17 * b1 * air, ('hp', 160)) * .5


def violins(line, r=None, players=7, octave=0, **kw):
    """The unison string section of Turkish radio orchestras: every player renders the phrase with his own timing,
    vibrato and intonation. octave: that many extra players an octave below. Stereo."""
    r = r or rng('violins'); n = line.n; out = np.zeros((2, n)); K = 30; k = np.arange(1, K + 1)[:, None]
    p = dict(port=.085, attack=.060, release=.13, vib_rate=5.6, vib_cents=26, vib_delay=.16, scoop=-.5, dip=.62, tilt=.06, jitter=5.0, arch=.24, swell=.42, vib_am=.12, wobble=.06); p.update(kw)
    for i in range(players + octave):
        low = i >= players; l2 = Line(n, seed=('v', i, str(r.integers(1 << 30)))); late = r.normal(.004, .009); q = dict(p, vib_rate=p['vib_rate'] * r.uniform(.90, 1.10), vib_cents=p['vib_cents'] * r.uniform(.7, 1.3), attack=p['attack'] * r.uniform(.7, 1.4), port=p['port'] * r.uniform(.6, 1.4))
        l2.notes = [(max(0, t + late + r.normal(0, .005)), d, m - (12 if low else 0), v, o, s, vb, sc) for t, d, m, v, o, s, vb, sc in line.notes]
        f0, amp, v, on = l2.curves(**q); f0 = f0 * 2 ** (r.normal(0, 5.5) / 1200); br = np.clip(_lag(amp, .02), 0, 1.1); fm = r.uniform(.93, 1.07, 4)
        def tab(f, b, K):
            fk = k * f; return -20 * np.log10(k) * (.86 + .40 * (1 - b)) - 10 * np.log10(1 + (fk / 7500) ** 3) + 3 * np.exp(-((np.log2(fk / (480 * fm[0]))) / .3) ** 2) + 3.5 * np.exp(-((np.log2(fk / (1150 * fm[1]))) / .35) ** 2) - 3 * np.exp(-((np.log2(fk / (1700 * fm[2]))) / .25) ** 2) + 4.5 * np.exp(-((np.log2(fk / (2900 * fm[3]))) / .4) ** 2)
        y = _render_harm(f0, amp, br, K, tab, live=2.0, r=r); y = y + .020 * filt(r.standard_normal(n), ('bp', 3200, .4)) * amp ** .7
        x = np.clip(np.linspace(-.85, .85, players)[i] + r.normal(0, .08), -1, 1) if not low else r.uniform(-.3, .3); a = (x + 1) * np.pi / 4; dl = smp(.0004 * abs(x) + .0011 * r.random()); y = np.concatenate([np.zeros(dl), y])[:n]; out[0] += y * math.cos(a); out[1] += y * math.sin(a)
    return filt(out / math.sqrt(players + octave), ('hp', 185), ('peak', 300, .8, -1.5)) * .5


def lead_synth(line, r=None, kind='saw', cut=2600, res=1.1, cents=9, voices=3, noise=0, **kw):
    """Mono synth lead with portamento."""
    r = r or rng('lead'); p = dict(port=.045, attack=.008, release=.06, vib_rate=5.6, vib_cents=18, vib_delay=.22, scoop=0, dip=.85, tilt=.05, jitter=1.2); p.update(kw)
    f0, amp, v, on = line.curves(**p); n = len(f0); y = np.zeros((2, n)); top = 14000; k = int(top / f0.max()) if f0.max() > 0 else 20; tab = table(kind, max(3, k))
    for i, c in enumerate(np.linspace(-cents, cents, voices)):
        s = read(tab, phase(f0 * 2 ** (c / 1200), n, r.random())); q = (np.linspace(-.6, .6, voices)[i] + 1) * np.pi / 4; y += np.stack([s * math.cos(q), s * math.sin(q)])
    fc = cut * (.5 + .8 * amp) + f0
    return np.stack([tv_filter(c, fc, res, 'lp', 2, 64) for c in y]) * amp / math.sqrt(voices) * .7


# ================================================================== drums
def _bands(n, spec, r, st=True):
    """Cymbal-like wash: list of (lo, hi, gain, attack, t60)."""
    y = np.zeros((2, n)); t = np.arange(n) / SR
    for lo, hi, g, a, T in spec:
        e = (1 - np.exp(-t / max(a, 1e-4))) * np.exp(-6.9078 * t / T)
        c = band_noise(n, lo, hi, r); w = np.stack([c, .55 * c + .83 * band_noise(n, lo, hi, r)]) if st else np.stack([c, c]); y += w / c.std() * g * e
    return y


def kick(kind='punk', vel=1.0, r=None):
    r = r or rng('kick', kind)
    P = {'punk':  dict(f=(155, 57), tau=.014, T=.26, click=.55, cf=3600, box=.16, drv=2.2, dur=.36),
         'house': dict(f=(210, 47), tau=.022, T=.36, click=.35, cf=4200, box=.05, drv=2.0, dur=.45),
         'dnb':   dict(f=(230, 54), tau=.013, T=.20, click=.60, cf=3900, box=.10, drv=2.6, dur=.28),
         'soft':  dict(f=(120, 52), tau=.018, T=.24, click=.13, cf=1800, box=.07, drv=1.5, dur=.34),
         'stomp': dict(f=(130, 50), tau=.020, T=.34, click=.30, cf=2300, box=.22, drv=2.4, dur=.5)}[kind]
    n = smp(P['dur']); t = np.arange(n) / SR; f = P['f'][1] + (P['f'][0] - P['f'][1]) * np.exp(-t / P['tau']) * (.7 + .3 * vel) + 9 * np.exp(-t / .07)
    b = np.sin(TAU * phase(f, n) + .3) * np.exp(-6.9078 * t / P['T'] * (1 - .35 * np.exp(-t / .05)))
    c = filt(r.standard_normal(n), ('bp', P['cf'], .7)) * np.exp(-t / .0032) + .8 * np.sin(TAU * 1500 * t) * np.exp(-t / .0018)
    box = modal([210, 335, 470], [1, .6, .35], [.08, .05, .035], P['dur'], phases=[.4, 1, 2])[:n]
    y = b + P['click'] * vel * c + P['box'] * box
    y = np.tanh(P['drv'] * y) / math.tanh(P['drv'])
    return fade(filt(y, ('hp', 28), ('lp', 11000)), .0002, .04) * (.25 + .75 * vel) * .95


def snare(kind='punk', vel=1.0, r=None):
    r = r or rng('snare', kind)
    P = {'punk': dict(m=[186, 332, 455, 610], a=[1, .7, .3, .2], T=[.16, .11, .07, .05], w=[(900, 2200, .7, .24), (2200, 5000, .95, .26), (5000, 12000, .75, .20)], b=.85, dur=.45, crack=.6),
         'dnb':  dict(m=[222, 394, 540, 720], a=[1, .65, .3, .2], T=[.11, .075, .05, .04], w=[(1200, 2800, .55, .11), (2800, 6500, .85, .13), (6500, 14000, .7, .12)], b=.8, dur=.3, crack=.9),
         'soft': dict(m=[176, 300, 420, 560], a=[1, .5, .3, .15], T=[.14, .09, .06, .04], w=[(700, 2000, .5, .12), (2000, 5000, .55, .14), (5000, 10000, .32, .10)], b=.6, dur=.34, crack=.25),
         'disco': dict(m=[196, 350, 480, 640], a=[1, .6, .3, .2], T=[.13, .09, .06, .04], w=[(1000, 2400, .7, .17), (2400, 5500, .8, .20), (5500, 12000, .6, .18)], b=.7, dur=.45, crack=.5)}[kind]
    n = smp(P['dur']); t = np.arange(n) / SR; f = np.array(P['m']) * r.uniform(.985, 1.015); y = np.zeros(n)
    for fi, ai, Ti in zip(f, P['a'], P['T']): y += ai * np.sin(TAU * phase(fi * (1 + .32 * np.exp(-t / .006) * vel), n) + r.random()) * np.exp(-6.9078 * t / Ti)
    w = np.zeros(n)
    for lo, hi, g, T in P['w']: c = band_noise(n, lo, hi, r); w += c / c.std() * g * (np.exp(-6.9078 * t / (T * (.75 + .35 * vel))) * .8 + .5 * np.exp(-t / .006))
    w *= 1 - np.exp(-t / .0009)
    cr = filt(r.standard_normal(n), ('bp', 3400, .6)) * np.exp(-t / .0022)
    y = P['b'] * y * (.75 + .25 * vel) + .42 * w * (.35 + .65 * vel) + P['crack'] * cr * vel
    y = np.tanh(1.7 * y) / math.tanh(1.7)
    return fade(filt(y, ('hp', 95), ('peak', 4200, .8, 1.5)), .0002, .04) * (.2 + .8 * vel) * .85


def rim(vel=1.0, r=None):
    r = r or rng('rim'); y = modal(np.array([430, 780, 1240, 1710, 2480, 3350]) * r.uniform(.98, 1.02), [.55, .8, 1, .8, .5, .3], [.045, .04, .032, .026, .018, .012], .12, phases=r.uniform(0, 6, 6))
    mixin(y, filt(r.standard_normal(200), ('hp', 2500)) * expdec(200, .003), 0, .5); return fade(y, .0002, .01) * vel * .45


def hat(kind='closed', vel=1.0, r=None, tone=1.0):
    r = r or rng('hat', kind); T, dur = {'closed': (.075, .12), 'tight': (.045, .08), 'half': (.22, .32), 'open': (.52, .7), 'pedal': (.06, .1)}[kind]
    n = smp(dur); q = rng('hatmodes', tone); f = np.sort(q.uniform(2900, 14500, 70)) * tone
    m = modal(f, q.uniform(.3, 1, 70) * (f / 7000) ** .4 * (.3 + .7 * (f < 11000)), T * (1.25 - .5 * f / 14500), dur, phases=r.uniform(0, 6, 70)) / 5.5
    w = _bands(n, [(3500, 7000, .22, .0006, T * .9), (7000, 15000, .42, .0005, T)], r)
    y = .75 * np.stack([m, m]) + w; c = filt(r.standard_normal(n), ('bp', 5200, .8)) * np.exp(-np.arange(n) / SR / .0012); y += .35 * c * vel * (kind != 'pedal')
    if kind == 'pedal': y *= 1 - np.exp(-np.arange(n) / SR / .004)
    return fade(filt(y, ('hp', 3800 if kind != 'pedal' else 3000), ('lp', 8000 + 7000 * vel)), .0002, .02) * (.15 + .85 * vel) * .42


def crash(vel=1.0, r=None, dur=2.6, size=1.0):
    r = r or rng('crash'); n = smp(dur); q = rng('crashmodes', size); f = np.sort(np.concatenate([q.uniform(260, 2500, 60), q.uniform(2500, 9000, 90)])) / size
    m = modal(f, q.uniform(.2, 1, 150) * np.where(f < 2500, .30 + .45 * np.clip(f / 2500, 0, 1), .6), 2.3 * size * (1.2 - .6 * np.clip(f / 9000, 0, 1)) * q.uniform(.6, 1.2, 150), dur, phases=r.uniform(0, 6, 150)) / 9
    w = _bands(n, [(400, 1500, .10, .004, 1.5 * size), (1500, 4000, .26, .010, 1.7 * size), (4000, 8000, .42, .014, 1.5 * size), (8000, 15000, .36, .006, .95 * size)], r)
    c = filt(r.standard_normal(n), ('bp', 4200, .6)) * np.exp(-np.arange(n) / SR / .003)
    return fade(filt(w + .55 * np.stack([m, np.roll(m, 13)]) + .5 * c, ('hp', 420)), .0004, .5) * (.2 + .8 * vel) * .5


def ride(vel=1.0, r=None, bell_=False, dur=1.3):
    r = r or rng('ride'); n = smp(dur); q = rng('ridemodes'); f = np.sort(q.uniform(430, 9500, 90))
    m = modal(f, q.uniform(.2, 1, 90) * np.exp(-((np.log2(f / 3600)) / 1.5) ** 2), 1.5 * (1.2 - .7 * f / 9500), dur, phases=r.uniform(0, 6, 90)) / 6
    ping = modal([2870, 3910, 5230, 6640], [1, .7, .5, .3], [.35, .3, .2, .14], dur, phases=r.uniform(0, 6, 4)) * (.30 if not bell_ else .12)
    if bell_: ping = ping + modal([690, 1035, 1590, 2240], [.6, 1, .7, .4], [.9, .8, .6, .4], dur) * .4
    w = _bands(n, [(3000, 7000, .07, .004, .8), (7000, 14000, .10, .002, .6)], r); c = filt(r.standard_normal(n), ('bp', 4800, .9)) * np.exp(-np.arange(n) / SR / .0015)
    return fade(w + .5 * np.stack([m, np.roll(m, 9)]) + ping + .3 * c * vel, .0003, .3) * (.2 + .8 * vel) * .5


def tom(f=110, vel=1.0, r=None, dur=.55):
    r = r or rng('tom', f); n = smp(dur); t = np.arange(n) / SR; k = np.exp(-t / .045)
    y = sum(a * np.sin(TAU * phase(f * q * (1 + .20 * k * vel), n) + r.random()) * np.exp(-6.9078 * t / (T * (110 / f) ** .3)) for q, a, T in ((1, 1, .42), (1.52, .45, .22), (2.02, .28, .16), (2.9, .12, .09)))
    y += filt(r.standard_normal(n), ('bp', 1500, .6)) * np.exp(-t / .006) * .5 * vel
    return fade(np.tanh(1.5 * y) / 1.2, .0003, .05) * (.2 + .8 * vel) * .8


def clap(vel=1.0, r=None, dur=.32):
    r = r or rng('clap'); n = smp(dur); y = np.zeros((2, n)); t0 = 0
    for i, g in enumerate((.55, .7, .8, 1)):
        k = n - smp(t0); e = np.exp(-np.arange(k) / SR / (.0045 if i < 3 else .028)) + (.10 * np.exp(-np.arange(k) / SR / .09) if i == 3 else 0)
        c = r.standard_normal(k); s = np.stack([c * .8 + r.standard_normal(k) * .5, c * .8 + r.standard_normal(k) * .5]) * e * g; mixin(y, s, smp(t0)); t0 += r.uniform(.0075, .0115)
    y = filt(y, ('bp', 1450, .65), ('peak', 2600, 1, 4), ('hp', 550)); return fade(y / np.abs(y).max(), .0003, .05) * vel * .8


def shaker(vel=1.0, r=None, back=False, dur=.11):
    r = r or rng('shaker'); n = smp(dur); t = np.arange(n) / SR; pk = .024 if not back else .036
    e = np.where(t < pk, (t / pk) ** 2.2, np.exp(-(t - pk) / .016)); g = np.clip(1 + .5 * smooth_noise(n, 420, r), .1, 3)
    y = band_noise(n, 4200, 13000, r) * e * g; y += .35 * band_noise(n, 2400, 5200, r) * e
    return fade(y / 2.6, .001, .01) * vel * .5


def tamb(vel=1.0, r=None, dur=.28, shake=False):
    """Frame-drum jingles (def / tambourine)."""
    r = r or rng('tamb'); n = smp(dur); y = np.zeros(n); q = rng('jingles'); fs = q.uniform(4200, 12500, (6, 9))
    for i in range(6):
        for h in range(3 if not shake else 5):
            d = r.exponential(.010) + h * (.011 if not shake else .016) * r.uniform(.5, 1.5); k = smp(d)
            if k < n - 100: mixin(y, modal(fs[i], q.uniform(.3, 1, 9), .13 * q.uniform(.6, 1.3, 9), dur - d - .001, phases=r.uniform(0, 6, 9)) * .8 ** h * r.uniform(.5, 1), k)
    return fade(filt(y / 7, ('hp', 3000)), .0004, .04) * vel * .5


# ------------------------------------------------------------------ hand drums
def darbuka(stroke='dum', vel=1.0, r=None, tune=1.0):
    r = r or rng('darb', stroke); v = .35 + .65 * vel
    if stroke == 'dum':
        dur = .5; n = smp(dur); t = np.arange(n) / SR; f = 92 * tune * (1 + .24 * vel * np.exp(-t / .013) + .05 * np.exp(-t / .06))
        y = np.sin(TAU * phase(f, n) + .2) * np.exp(-6.9078 * t / .40) + .42 * np.sin(TAU * phase(f * 2.05, n)) * np.exp(-6.9078 * t / .17)
        y += modal(np.array([268, 351, 455, 640]) * tune, [.20, .13, .08, .05], [.12, .09, .07, .05], dur, phases=r.uniform(0, 6, 4)) * (.6 + .6 * vel)
        y += filt(r.standard_normal(n), ('lp', 1100), ('hp', 150)) * np.exp(-t / .006) * .55 * vel
        return fade(np.tanh(1.5 * y) / 1.1, .0004, .06) * v * .95
    if stroke in ('tek', 'ka'):
        dur = .26; k = 1.0 if stroke == 'tek' else .93; f = np.array([362, 548, 702, 905, 1105, 1330, 1610, 1905, 2290, 2740, 3360, 4100, 5050, 6200]) * tune * k * r.uniform(.992, 1.008)
        a = np.array([.55, .8, .55, .8, .6, .6, .5, .5, .45, .45, .4, .33, .24, .16]) * ((1 if stroke == 'tek' else .8) ** np.arange(14)); T = np.array([.17, .18, .13, .13, .11, .10, .09, .08, .07, .06, .05, .042, .034, .026]) * (1 if stroke == 'tek' else .8)
        a = a * vel ** (np.arange(14) * .07); y = modal(f, a, T, dur, phases=r.uniform(0, 6, 14)) / 2.6; n = len(y); t = np.arange(n) / SR
        y += filt(r.standard_normal(n), ('bp', 3800 if stroke == 'tek' else 2600, .55)) * np.exp(-t / .0016) * (.9 if stroke == 'tek' else .55) * vel
        return fade(np.tanh(1.3 * y), .0002, .03) * v * .75
    dur = .16; n = smp(dur); t = np.arange(n) / SR                                            # slap: closed hand, dry and loud
    y = filt(r.standard_normal(n), ('bp', 1500, .7)) * (np.exp(-t / .007) + .25 * np.exp(-t / .03)) * 1.3 + modal(np.array([210, 540, 830, 1190, 1660]) * tune, [.4, .5, .5, .4, .3], [.05, .045, .04, .03, .025], dur, phases=r.uniform(0, 6, 5))[:n] * .5
    return fade(np.tanh(1.6 * y), .0002, .02) * v * .75


def davul(stroke='dum', vel=1.0, r=None):
    """Big two-headed drum: mallet on the low head, thin switch on the other."""
    r = r or rng('davul', stroke)
    if stroke == 'dum':
        dur = .7; n = smp(dur); t = np.arange(n) / SR; f = 61 * (1 + .45 * vel * np.exp(-t / .016) + .06 * np.exp(-t / .09))
        y = np.sin(TAU * phase(f, n) + .3) * np.exp(-6.9078 * t / .52) + .55 * np.sin(TAU * phase(f * 1.72, n)) * np.exp(-6.9078 * t / .26) + .28 * np.sin(TAU * phase(f * 2.55, n)) * np.exp(-6.9078 * t / .15)
        y += filt(r.standard_normal(n), ('lp', 1500), ('hp', 120)) * np.exp(-t / .009) * .55 * vel + modal([240, 372, 520], [.18, .12, .08], [.10, .08, .06], dur, phases=r.uniform(0, 6, 3))[:n]
        return fade(np.tanh(1.8 * y) / 1.1, .0004, .08) * (.3 + .7 * vel) * .95
    dur = .16; y = modal(np.array([470, 880, 1460, 2120, 3050, 4300]) * r.uniform(.98, 1.02), [.4, .6, .7, .6, .5, .4], [.07, .055, .045, .035, .025, .02], dur, phases=r.uniform(0, 6, 6)) / 1.8; n = len(y)
    y += filt(r.standard_normal(n), ('bp', 3600, .5)) * np.exp(-np.arange(n) / SR / .0045) * .9
    return fade(np.tanh(1.3 * y), .0002, .02) * (.3 + .7 * vel) * .6


def stomp(vel=1.0, r=None, people=5):
    """Dancers' feet on a wooden floor."""
    r = r or rng('stomp'); dur = .45; y = np.zeros((2, smp(dur)))
    for i in range(people):
        f = r.uniform(66, 92); s = modal([f, f * 1.9, r.uniform(180, 260), r.uniform(330, 470), r.uniform(700, 1100)], [1, .5, .5, .3, .15], [.16, .1, .09, .06, .03], .3, phases=r.uniform(-.5, .5, 5))
        s += filt(r.standard_normal(len(s)), ('bp', 900, .5)) * expdec(len(s), .03) * .5; mixin(y, pan(fade(s, .0006, .05), r.uniform(-.8, .8)), smp(abs(r.normal(0, .009))), r.uniform(.6, 1))
    return np.tanh(y / people * 2.4) * (.3 + .7 * vel) * .8


# ================================================================== transitions
def riser(dur, r=None, f=(300, 7000), tone=None):
    """Noise sweep that swells into a downbeat; optional rising tone (midi)."""
    r = r or rng('riser', dur); n = smp(dur); t = np.arange(n) / n; fc = f[0] * (f[1] / f[0]) ** t
    y = np.stack([tv_filter(r.standard_normal(n), fc, 1.3, 'bp', 2, 128) for _ in 'lr']) * t ** 2.2
    if tone: y += .12 * supersaw(tone, n, 5, 18, r) * t ** 2.5
    return fade(y, .01, .012) * .8


def reverse(x): return x[..., ::-1]


def impact(vel=1.0, r=None, dur=1.8):
    r = r or rng('impact'); n = smp(dur); t = np.arange(n) / SR; b = np.sin(TAU * phase(34 + 60 * np.exp(-t / .06), n)) * np.exp(-t / .38)
    w = _bands(n, [(80, 400, .30, .001, .7), (400, 2500, .16, .002, .6), (2500, 9000, .10, .002, .9)], r)
    return fade(np.tanh(1.4 * (b + w)), .0005, .4) * vel * .8
