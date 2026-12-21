"""Offline synthesis toolkit for the music generator (numpy / scipy only, no samples, fully deterministic).

Conventions: mono signals are (n,) arrays, stereo (2, n); 44.1 kHz; levels linear unless a name says db.
Loops are rendered on a circle: channel buffers have exactly the loop's length and everything that rings past the end
wraps to the beginning, so helpers named circ_* treat the signal as periodic.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')                       # the build machine is shared
import math, zlib
import numpy as np
from scipy import signal, ndimage
from scipy import fft as sfft

SR = 44100
TAU = 2 * np.pi


# ------------------------------------------------------------------ basics
def rng(*key):
    """Deterministic generator from any mix of strings and numbers."""
    return np.random.Generator(np.random.PCG64(zlib.crc32(repr(key).encode())))


def undb(d): return 10.0 ** (np.asarray(d, float) / 20)
def todb(x): return 20 * np.log10(np.maximum(np.abs(x), 1e-12))
def mtof(m): return 440.0 * 2.0 ** ((np.asarray(m, float) - 69) / 12)
def ftom(f): return 69 + 12 * np.log2(np.asarray(f, float) / 440)
def secs(n): return n / SR
def smp(t): return int(round(t * SR))


NAMES = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
def note(s):
    """'F#4' -> 66"""
    if not isinstance(s, str): return s
    v = NAMES[s[0].upper()]; i = 1
    while s[i] in '#b': v += 1 if s[i] == '#' else -1; i += 1
    return v + 12 * (int(s[i:]) + 1)


def stereo(x): return x if x.ndim == 2 else np.stack([x, x])
def mono(x): return x if x.ndim == 1 else x.mean(0)


def pan(x, p):
    """Constant-power pan of a mono signal, p -1..1. Stereo input: balance."""
    a = (np.clip(p, -1, 1) + 1) * np.pi / 4
    l, r = math.cos(a) * math.sqrt(2), math.sin(a) * math.sqrt(2)
    if x.ndim == 1: return np.stack([x * l, x * r]) * 0.7071
    return np.stack([x[0] * min(l, 1), x[1] * min(r, 1)])


def fade(x, a=0.001, r=0.005):
    x = np.array(x, copy=True); n = x.shape[-1]
    na, nr = min(smp(a), n), min(smp(r), n)
    if na > 1: x[..., :na] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(na) / na)
    if nr > 1: x[..., n - nr:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, nr + 1) / nr)
    return x


def mixin(buf, x, i, g=1.0):
    """buf[..., i:] += g * x, clipped to buf's end."""
    n = min(x.shape[-1], buf.shape[-1] - i)
    if n > 0 and i >= 0: buf[..., i:i + n] += g * x[..., :n]


def pad_sum(parts):
    """Sum of (offset_samples, signal) pairs."""
    n = max(i + p.shape[-1] for i, p in parts)
    st = any(p.ndim == 2 for _, p in parts)
    y = np.zeros((2, n) if st else n)
    for i, p in parts: y[..., i:i + p.shape[-1]] += p
    return y


# ------------------------------------------------------------------ envelopes
def expdec(n, t60): return np.exp(-6.9078 / (t60 * SR) * np.arange(n))


def adsr(n, a, d, s, r, curve=3.0):
    """n = gate length in samples; the release is appended. Exponential-ish segments."""
    na, nd, nr = max(2, smp(a)), max(2, smp(d)), max(2, smp(r))
    c = 1 - math.exp(-curve)
    att = (1 - np.exp(-curve * np.arange(na) / na)) / c
    dec = s + (1 - s) * np.exp(-curve * 1.5 * np.arange(max(1, n)) / nd)
    e = np.concatenate([att, dec])[:max(1, n)]
    last = e[-1]
    rel = last * (np.exp(-curve * 1.6 * np.arange(nr) / nr) - math.exp(-curve * 1.6)) / (1 - math.exp(-curve * 1.6))
    return np.concatenate([e, rel])


def bp(points, n, kind='lin'):
    """Break-point curve: points = [(t_sec, value)...] -> n samples. kind 'cos' eases, 'log' interpolates in log."""
    t = np.arange(n) / SR
    ts, vs = np.array([p[0] for p in points], float), np.array([p[1] for p in points], float)
    if kind == 'log': return np.exp(np.interp(t, ts, np.log(vs)))
    if kind == 'cos':
        i = np.clip(np.searchsorted(ts, t, side='right') - 1, 0, len(ts) - 2)
        u = np.clip((t - ts[i]) / np.maximum(ts[i + 1] - ts[i], 1e-9), 0, 1)
        return vs[i] + (vs[i + 1] - vs[i]) * (0.5 - 0.5 * np.cos(np.pi * u))
    return np.interp(t, ts, vs)


def onepole(x, tau):
    """Exponential smoothing with time constant tau (seconds), started at the first value."""
    c = math.exp(-1 / (tau * SR))
    y, _ = signal.lfilter([1 - c], [1, -c], x, zi=[c * x[..., 0]] if x.ndim == 1 else None)
    return y


def smooth_noise(n, hz, r, sr=SR):
    """Band-limited random walk-ish control signal, unit variance, bandwidth about hz."""
    m = max(4, int(n / sr * hz * 2) + 4)
    k = r.standard_normal(m)
    t = np.linspace(1, m - 2.001, n)
    i = t.astype(int); f = t - i
    a, b, c, d = k[i - 1], k[i], k[i + 1], k[np.minimum(i + 2, m - 1)]
    return 0.5 * ((2 * b) + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3) * 1.15


# ------------------------------------------------------------------ filters
def biquad(kind, f, q=0.7071, g=0.0, sr=SR):
    w = TAU * min(max(f, 5.0), sr * 0.49) / sr
    cw, sw = math.cos(w), math.sin(w); al = sw / (2 * q); A = 10 ** (g / 40)
    if kind == 'lp': b, a = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2], [1 + al, -2 * cw, 1 - al]
    elif kind == 'hp': b, a = [(1 + cw) / 2, -1 - cw, (1 + cw) / 2], [1 + al, -2 * cw, 1 - al]
    elif kind == 'bp': b, a = [al, 0, -al], [1 + al, -2 * cw, 1 - al]
    elif kind == 'notch': b, a = [1, -2 * cw, 1], [1 + al, -2 * cw, 1 - al]
    elif kind == 'ap': b, a = [1 - al, -2 * cw, 1 + al], [1 + al, -2 * cw, 1 - al]
    elif kind == 'peak': b, a = [1 + al * A, -2 * cw, 1 - al * A], [1 + al / A, -2 * cw, 1 - al / A]
    elif kind in ('ls', 'hs'):
        s = 1 if kind == 'ls' else -1; r = 2 * math.sqrt(A) * al
        b = [A * ((A + 1) - s * (A - 1) * cw + r), s * 2 * A * ((A - 1) - s * (A + 1) * cw), A * ((A + 1) - s * (A - 1) * cw - r)]
        a = [(A + 1) + s * (A - 1) * cw + r, -s * 2 * ((A - 1) + s * (A + 1) * cw), (A + 1) + s * (A - 1) * cw - r]
    else: raise ValueError(kind)
    return np.array(b) / a[0], np.array(a) / a[0]


def sos_of(specs, sr=SR):
    """[('hp',80), ('hp4',80), ('peak',300,1,-3), ...] -> second-order sections."""
    out = []
    for s in specs:
        k, f = s[0], s[1]
        q = s[2] if len(s) > 2 else 0.7071; g = s[3] if len(s) > 3 else 0.0
        if k in ('hp4', 'lp4'):
            for qq in (0.5412, 1.3066): b, a = biquad(k[:2], f, qq, 0, sr); out.append(np.concatenate([b, a]))
        elif k in ('hp1', 'lp1'):
            c = math.exp(-TAU * f / sr)
            out.append(np.array([(1 - c), 0, 0, 1, -c, 0]) if k == 'lp1' else np.array([(1 + c) / 2, -(1 + c) / 2, 0, 1, -c, 0]))
        else: b, a = biquad(k, f, q, g, sr); out.append(np.concatenate([b, a]))
    return np.array(out)


def filt(x, *specs, sr=SR): return signal.sosfilt(sos_of(specs, sr), x) if specs else x


def circ_filt(x, *specs, warm=0.6):
    """Same on a periodic signal."""
    if not specs: return x
    w = min(smp(warm), x.shape[-1])
    return signal.sosfilt(sos_of(specs), np.concatenate([x[..., -w:], x], -1))[..., w:]


try: _lf = signal._sigtools._linear_filter
except Exception: _lf = None


def tv_filter(x, fc, q=0.7071, kind='lp', order=2, block=64, sr=SR):
    """Time-varying biquad (order 2 or 4). fc and q: scalars or per-sample arrays. Mono."""
    n = len(x); nb = (n + block - 1) // block
    at = np.minimum(np.arange(nb) * block + block // 2, n - 1)
    f = np.clip(np.broadcast_to(np.asarray(fc, float), (n,))[at], 15, sr * 0.47)
    qa = np.broadcast_to(np.asarray(q, float), (n,))[at]
    w = TAU * f / sr; cw, sw = np.cos(w), np.sin(w)
    y = np.asarray(x, float)
    for st in range(order // 2):
        qs = qa if order == 2 else (np.full(nb, 0.5412) if st == 0 else np.maximum(1.3066, qa))
        al = sw / (2 * qs)
        if kind == 'lp': b = np.stack([(1 - cw) / 2, 1 - cw, (1 - cw) / 2])
        elif kind == 'hp': b = np.stack([(1 + cw) / 2, -1 - cw, (1 + cw) / 2])
        else: b = np.stack([al, 0 * al, -al])
        a = np.stack([1 + al, -2 * cw, 1 - al])
        b = (b / a[0]).T.copy(); a = (a / a[0]).T.copy()
        out = np.empty(n); z = np.zeros(2)
        for i in range(nb):
            s = y[i * block:(i + 1) * block]
            if _lf is not None: o, z = _lf(b[i], a[i], s, -1, z)
            else: o, z = signal.lfilter(b[i], a[i], s, zi=z)
            out[i * block:(i + 1) * block] = o
        y = out
    return y


def curve_fir(freqs, dbs, n=1024, phase='min', sr=SR):
    """FIR from a magnitude curve given at freqs (Hz, interpolated on a log axis)."""
    m = 8 * n; f = np.fft.rfftfreq(m, 1 / sr); f[0] = f[1] * 0.5
    mag = undb(np.interp(np.log(f), np.log(np.asarray(freqs, float)), np.asarray(dbs, float)))
    if phase == 'min':
        c = np.fft.irfft(np.log(np.maximum(mag, 1e-6)), m)
        c[1:m // 2] *= 2; c[m // 2 + 1:] = 0
        h = np.fft.irfft(np.exp(np.fft.rfft(c)), m)[:n]
        h[-n // 4:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(n // 4) / (n // 4))
        return h
    return (np.roll(np.fft.irfft(mag, m), n // 2)[:n]) * np.hanning(n)


def conv(x, h):
    """Linear convolution, full tail, mono/stereo in either argument."""
    if x.ndim == 1 and h.ndim == 1: return signal.fftconvolve(x, h)
    return np.stack([signal.fftconvolve(x if x.ndim == 1 else x[c], h if h.ndim == 1 else h[c]) for c in (0, 1)])


def wrap(x, L):
    """Fold everything beyond L samples back onto the start."""
    n = x.shape[-1]
    if n <= L: return np.concatenate([x, np.zeros(x.shape[:-1] + (L - n,))], -1)
    y = np.array(x[..., :L])
    for k in range(1, (n + L - 1) // L):
        s = x[..., k * L:(k + 1) * L]; y[..., :s.shape[-1]] += s
    return y


def circ_conv(x, h): return wrap(conv(x, h), x.shape[-1])


def circ(fn, x, warm=0.2, tail=0.05):
    """Run any time-invariant process over a periodic signal with a warm-up."""
    w, q = min(smp(warm), x.shape[-1]), min(smp(tail), x.shape[-1])
    return fn(np.concatenate([x[..., -w:], x, x[..., :q]], -1))[..., w:w + x.shape[-1]]


# ------------------------------------------------------------------ oscillators
_tab = {}
def table(kind, k, size=4096):
    """Band-limited single-cycle table with k harmonics."""
    key = (kind, k, size)
    if key in _tab: return _tab[key]
    h = np.arange(1, k + 1)
    if kind == 'saw': a = 1 / h * np.exp(-0.5j * np.pi) * 2 / np.pi
    elif kind == 'square': a = np.where(h % 2 == 1, 1 / h, 0) * np.exp(-0.5j * np.pi) * 4 / np.pi
    elif kind == 'tri': a = np.where(h % 2 == 1, 1 / h ** 2.0, 0) * np.where(h % 4 == 1, 1, -1) * np.exp(-0.5j * np.pi) * 8 / np.pi ** 2
    elif kind.startswith('pulse'):
        d = float(kind[5:]); a = 2 / (h * np.pi) * np.sin(np.pi * h * d) + 0j
    else: raise ValueError(kind)
    lanczos = np.sinc(h / (k + 1)) ** 0.5                 # soften Gibbs a little
    _tab[key] = harm_table(a * lanczos, size)
    return _tab[key]


def harm_table(a, size=4096):
    """Table from complex harmonic amplitudes (harmonic 1 first): sum Re(a_k e^{i k phi})."""
    s = np.zeros(size // 2 + 1, complex); k = min(len(a), size // 2 - 1)
    s[1:k + 1] = np.asarray(a)[:k] * size / 2
    t = np.fft.irfft(s, size)
    return np.append(t, t[0])


def read(tab, ph):
    """Linear table look-up at phase ph (cycles)."""
    size = len(tab) - 1
    x = (ph % 1.0) * size; i = x.astype(np.int32); f = x - i
    return tab[i] * (1 - f) + tab[i + 1] * f


def phase(freq, n, p0=0.0):
    if np.ndim(freq) == 0: return p0 + freq / SR * np.arange(n)
    return p0 + np.concatenate([[0], np.cumsum(freq[:n - 1])]) / SR


def osc(kind, freq, n, p0=0.0, top=16000):
    fm = float(np.max(freq))
    return read(table(kind, max(1, int(min(top, SR * 0.45) / fm))), phase(freq, n, p0))


def additive(f0, amps, n, p0=None, top=17000):
    """Sum of harmonics with time-varying amplitudes. f0: (n,) Hz; amps: (K, n) or (K, m) coarse (linearly interpolated)."""
    ph = phase(f0, n) * TAU; y = np.zeros(n); K, m = amps.shape
    if m != n: xi = np.linspace(0, m - 1, n)
    fmax = float(np.max(f0))
    for k in range(K):
        a = amps[k] if m == n else np.interp(xi, np.arange(m), amps[k])
        fk = (k + 1) * f0
        if (k + 1) * fmax > top: a = a * np.clip((top * 1.15 - fk) / (top * 0.15), 0, 1)
        if a.max() < 1e-5: continue
        y += a * np.sin((k + 1) * ph + (0 if p0 is None else p0[k]))
    return y


def warp(x, ratio):
    """Read x at a time-varying speed (ratio per output sample): vibrato, bends, pitch glides. Cubic interpolation."""
    t = np.concatenate([[0], np.cumsum(ratio[:-1])])
    n = x.shape[-1]
    t = t[t < n - 3]; i = t.astype(np.int64); f = t - i; i = np.maximum(i, 1)
    a, b, c, d = x[..., i - 1], x[..., i], x[..., i + 1], x[..., i + 2]
    return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))


# ------------------------------------------------------------------ noise
def white(n, r): return r.standard_normal(n)


def pink(n, r):
    s = np.fft.rfft(r.standard_normal(n)); f = np.arange(len(s)); f[0] = 1
    y = np.fft.irfft(s / np.sqrt(f), n)
    return y / y.std()


def band_noise(n, lo, hi, r, order=2):
    return signal.sosfilt(signal.butter(order, [max(10, lo), min(hi, SR * 0.48)], 'band', fs=SR, output='sos'), r.standard_normal(n + 512))[512:]


# ------------------------------------------------------------------ modal bank (exact exponentially decaying partials)
def modal(freqs, amps, t60, dur, phases=None, block=512):
    """Sum of decaying sinusoids, evaluated with one matrix product, so hundreds of partials are cheap."""
    f, a, t = np.broadcast_arrays(np.asarray(freqs, float), np.asarray(amps, float), np.asarray(t60, float))
    ok = (f < SR * 0.47) & (f > 5); f, a, t = f[ok], a[ok], t[ok]
    n = smp(dur); nb = (n + block - 1) // block
    ph = np.zeros(len(f)) if phases is None else np.broadcast_to(phases, ok.shape)[ok]
    s = -6.9078 / np.maximum(t, 1e-4) / SR + 1j * TAU * f / SR
    E = np.exp(np.outer(s, np.arange(block)))
    A = (a * np.exp(1j * (ph - np.pi / 2))) * np.exp(np.outer(np.arange(nb) * block, s))
    return (A.real @ E.real - A.imag @ E.imag).ravel()[:n]


# ------------------------------------------------------------------ Karplus-Strong string
def ks(f0, dur, t60=3.0, damp=1.0, pos=0.13, slope=1.0, cut=6000, noise=0.25, r=None, taps=17, mute=None):
    """Plucked string as a delay loop whose FIR does both the fractional tuning and the frequency-dependent losses.

    t60: decay of the fundamental (s). damp: extra loss, dB/s per kHz^2 * 10 (1 = steel, 4 = nylon, 20 = muted).
    pos: pluck position as a fraction of the string. slope: harmonic roll-off k^-slope. cut: pick low-pass (Hz).
    noise: share of filtered noise in the excitation. mute: optional (time, t60) to damp the string at note-off.
    """
    r = r or rng('ks', f0)
    N = SR / f0; c = (taps - 1) / 2
    M = int(round(N - c)); d = N - M
    assert M >= taps, 'note too high for this loop'

    def loop(t, dm):
        nf = 1024; f = np.fft.rfftfreq(nf, 1 / SR)
        loss = 60 / t + dm * 10 * (f / 1000) ** 1.6                       # dB per second
        G = undb(-loss / f0) / (1 + (f / 15000) ** 8)
        h = np.fft.irfft(G * np.exp(-1j * TAU * f / SR * d), nf)[:taps]
        x = (np.arange(taps) - d) / (c + 1)
        h = h * np.where(np.abs(x) < 1, np.cos(np.pi / 2 * np.clip(x, -1, 1)) ** 0.6, 0)
        H = np.fft.rfft(h, nf); k = np.interp(f0, f, np.abs(H))
        h *= undb(-loss[int(round(f0 / SR * nf))] / f0) / k
        return h / max(1.0, np.abs(np.fft.rfft(h, nf)).max() / 0.99999)

    n = smp(dur); m = M + taps
    K = max(1, int(min(17000, SR * 0.45) / f0)); k = np.arange(1, K + 1)
    A = np.sin(np.pi * k * pos) / k ** slope / np.sqrt(1 + (k * f0 / cut) ** 4)
    t = np.arange(-m, 0) / SR
    hist = np.sin(TAU * f0 * np.outer(t, k)) @ A
    hist /= np.sqrt(np.mean(hist ** 2)) + 1e-9
    if noise:
        nz = filt(r.standard_normal(m + 400), ('lp', cut * 1.2), ('hp1', 250))[400:]
        hist = hist * (1 - noise) + nz / (nz.std() + 1e-9) * noise
    y = np.empty(n + m); y[:m] = hist
    h = loop(t60, damp); i = m; sw = None if mute is None else m + smp(mute[0])
    while i < n + m:
        if sw is not None and i >= sw: h = loop(mute[1], damp * 4); sw = None
        e = min(i + M, n + m)
        y[i:e] = np.convolve(y[i - M - taps + 1:e - M], h, 'valid')
        i = e
    return y[m:]


# ------------------------------------------------------------------ rooms
def make_ir(t60=(2.0, 1.8, 1.0), pre=0.02, dur=None, seed=1, onset=0.012, early=0, er_gain=0.5, lo=150, hi=9000, width=1.0, size=1.0):
    """Synthetic stereo impulse response: noise with frequency-dependent decay (t60 at <250 Hz, 1 kHz, >6 kHz) plus early
    reflections. Unit energy per channel, so a send level reads directly in dB."""
    dur = dur or max(t60) * 1.05; n = smp(dur); r = rng('ir', seed)
    t = np.arange(n) / SR
    edges = [0, 125, 250, 500, 1000, 2000, 4000, 8000, SR / 2]
    cen = np.array([90, 180, 350, 700, 1400, 2800, 5600, 11000.0])
    T = np.exp(np.interp(np.log(cen), np.log([250, 1000, 6000]), np.log(t60)))
    f = np.fft.rfftfreq(n, 1 / SR); lf = np.log2(np.maximum(f, 1))
    out = np.zeros((2, n)); base = r.standard_normal((2, n))
    if width < 1: m = base.mean(0); base = m + (base - m) * width
    B = np.fft.rfft(base)
    for b in range(8):
        c = np.log2(cen); w = np.zeros(len(f))
        lo_, hi_ = (c[b - 1] if b else -10), (c[b + 1] if b < 7 else 30)
        up = np.clip((lf - lo_) / (c[b] - lo_), 0, 1); dn = np.clip((hi_ - lf) / (hi_ - c[b]), 0, 1)
        w = np.sin(np.pi / 2 * np.minimum(up, dn)) if 0 < b < 7 else np.sin(np.pi / 2 * (dn if b == 0 else up))
        out += np.fft.irfft(B * w, n) * np.exp(-6.9078 * t / T[b])
    if onset: out *= 1 - np.exp(-t / onset * 2.2)
    out = filt(out, ('hp', lo), ('lp1', hi))
    out /= np.sqrt((out ** 2).sum(-1, keepdims=True))
    if early:
        e = np.zeros((2, n))
        for c in (0, 1):
            tt = np.sort(r.uniform(0.004, 0.055 * size, early)) * size
            for q in tt: e[c, min(n - 1, smp(q))] += r.choice([-1, 1]) * math.exp(-q / (0.03 * size))
        e = filt(e, ('lp', 7000), ('hp', 180)); e /= np.sqrt((e ** 2).sum(-1, keepdims=True))
        out = out * math.sqrt(1 - er_gain ** 2) + e * er_gain
    p = smp(pre)
    return np.concatenate([np.zeros((2, p)), out], -1)


def body_ir(modes, dens=(300, 6000, 70), t60=(0.10, 0.02), direct=0.6, dur=0.18, seed=3, tilt=-3.0):
    """Resonant body: a few named low modes [(f, amp, t60)...] plus a statistical cloud of modes above."""
    r = rng('body', seed); lo, hi, step = dens
    f = [lo]
    while f[-1] < hi: f.append(f[-1] + step * (0.4 + 1.2 * r.random()) * (1 + f[-1] / 4000))
    f = np.array(f[1:]); u = np.log(f / lo) / np.log(hi / lo)
    a = r.standard_normal(len(f)) * undb(tilt * np.log2(f / lo)); T = t60[0] * (t60[1] / t60[0]) ** u
    mf, ma, mt = [np.array(v, float) for v in zip(*modes)]
    y = modal(np.concatenate([mf, f]), np.concatenate([ma, a * 0.35]), np.concatenate([mt, T]), dur,
              phases=np.concatenate([np.full(len(mf), np.pi / 2), r.uniform(0, TAU, len(f))]))
    y = fade(y, 0, 0.02); y /= np.sqrt((y ** 2).sum()); y *= math.sqrt(1 - direct ** 2); y[0] += direct
    return y


# ------------------------------------------------------------------ modulation effects
def chorus(x, rate=0.6, depth=0.0025, base=0.012, mix=0.5, voices=2, ph=0.0, L=None):
    """Stereo chorus. When L (loop length in samples) is given the LFOs complete whole cycles, so the loop stays periodic."""
    x = stereo(x); n = x.shape[-1]; t = np.arange(n) / SR; y = x * (1 - mix * 0.5)
    for v in range(voices):
        rt = rate * (1 + 0.31 * v)
        if L: rt = max(1, round(rt * L / SR)) / (L / SR)
        for c in (0, 1):
            d = (base * (1 + 0.27 * v) + depth * np.sin(TAU * (rt * t + ph + 0.25 * c + 0.37 * v))) * SR
            pos = np.arange(n) - d; i = np.floor(pos).astype(np.int64); f = pos - i
            s = x[c]
            if L: a, b = s[i % n], s[(i + 1) % n]
            else: a, b = np.where(i >= 0, s[np.clip(i, 0, n - 1)], 0), np.where(i + 1 >= 0, s[np.clip(i + 1, 0, n - 1)], 0)
            y[c] += (a * (1 - f) + b * f) * mix / math.sqrt(voices)
    return y


def pingpong(x, dt, fb=0.45, n=7, lo=250, hi=4500, spread=0.85):
    """Periodic ping-pong echo of a loop buffer (2, L): only the repeats, each one darker."""
    m = circ_filt(x.mean(0), ('hp', lo), ('lp', hi)); y = np.zeros_like(x)
    for k in range(1, n + 1):
        s = np.roll(m, int(round(k * dt * SR))) * fb ** (k - 1)
        p = spread if k % 2 else -spread
        y[0] += s * math.sqrt((1 - p) / 2); y[1] += s * math.sqrt((1 + p) / 2)
        m = circ_filt(m, ('lp1', hi * 1.3))
    return y


def upsample(x, k):
    """Band-limited interpolation by an integer factor through the FFT (float32); edges are wrapped."""
    x = np.atleast_2d(np.asarray(x, np.float32)); n = x.shape[-1]; w = min(1024, n); m = sfft.next_fast_len(n + 2 * w, real=True); idx = np.arange(-w, m - w) % n
    X = sfft.rfft(x[:, idx], axis=-1); X[:, -1] *= .5
    return sfft.irfft(X, k * m, axis=-1) * k, (n, m, w)


def oversampled(fn, x, k=4):
    """fn applied at k times the sample rate. The signal is treated as periodic (one-shots are padded by the caller)."""
    one = np.ndim(x) == 1; u, (n, m, w) = upsample(x, k); y = fn(u)
    Y = sfft.rfft(y.astype(np.float32), axis=-1)[:, :m // 2 + 1]
    y = sfft.irfft(Y, m, axis=-1)[:, w:w + n] / k
    return (y[0] if one else y).astype(float)


def drive(x, g=2.0, bias=0.0, k=4):
    """Oversampled tanh saturation of a periodic signal, unity gain for small levels, DC-free."""
    c, s = math.tanh(bias), 1 / g
    y = oversampled(lambda u: (np.tanh(g * u + bias) - c) * s, x, k)
    return y - y.mean(-1, keepdims=True)


def soft(x, g=1.0):
    """Gentle third-order-ish console saturation."""
    return np.tanh(x * g) / g


# ------------------------------------------------------------------ dynamics
def _ballistics(target, att, rel):
    """target: gain reduction in dB (<= 0) per control step; one-pole attack/release."""
    out = np.empty_like(target); g = 0.0
    for i, t in enumerate(target.tolist()):
        g = t + (g - t) * (att if t < g else rel); out[i] = g
    return out


def comp_gain(sc, thresh=-20.0, ratio=3.0, att=0.010, rel=0.15, knee=6.0, block=32, rms=True):
    """Gain curve (linear, per sample) of a feed-forward compressor listening to sc (mono or stereo)."""
    s = np.atleast_2d(sc); n = s.shape[-1]; nb = (n + block - 1) // block
    p = np.zeros((s.shape[0], nb * block)); p[:, :n] = s
    p = p.reshape(s.shape[0], nb, block)
    lv = 10 * np.log10(np.maximum((p ** 2).mean(-1).max(0), 1e-12)) + (3 if rms else 0) if rms else todb(np.abs(p).max(-1).max(0))
    o = lv - thresh
    red = np.where(o <= -knee / 2, 0, np.where(o >= knee / 2, o, (o + knee / 2) ** 2 / (2 * knee))) * (1 / ratio - 1)
    dt = block / SR
    g = _ballistics(red, math.exp(-dt / att), math.exp(-dt / rel))
    return undb(np.interp(np.arange(n), np.arange(nb) * block + block / 2, g))


def circ_gain(fn, x, warm=3.0):
    """Runs a gain computer over a periodic signal with a warm-up, so that the gain is periodic too."""
    w = min(smp(warm), x.shape[-1])
    return fn(np.concatenate([x[..., -w:], x, x[..., :smp(0.1)]], -1))[..., w:w + x.shape[-1]]


def limiter_gain(x, ceil_db=-2.0, look=0.004, rel=0.12):
    """Look-ahead peak limiter gain with 4x oversampled detection."""
    s = np.atleast_2d(x); n = s.shape[-1]
    u, (_, _, w0) = upsample(s, 4); pk = np.abs(u[:, 4 * w0:4 * (w0 + n)]).max(0).reshape(n, 4).max(1).astype(float)
    need = np.minimum(0.0, ceil_db - todb(pk))
    w = max(3, smp(look) | 1)
    lo = ndimage.minimum_filter1d(need, w * 2 + 1)
    block = 16; nb = (n + block - 1) // block
    lb = np.pad(lo, (0, nb * block - n), mode='edge').reshape(nb, block).min(1)
    g = _ballistics(lb, 0.0, math.exp(-block / SR / rel))
    g = np.minimum(np.repeat(g, block)[:n], lo)
    k = np.hanning(w + 2)[1:-1]
    return undb(np.convolve(np.pad(g, (w // 2, w // 2), mode='edge'), k / k.sum(), 'valid'))


# ------------------------------------------------------------------ loudness (ITU-R BS.1770-4)
def k_weight(x):
    def shelf():
        f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
        K = math.tan(math.pi * f0 / SR); Vh = 10 ** (G / 20); Vb = Vh ** 0.4996667741545416; a0 = 1 + K / Q + K * K
        return [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0, 1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    def high():
        f0, Q = 38.13547087602444, 0.5003270373238773
        K = math.tan(math.pi * f0 / SR); a0 = 1 + K / Q + K * K
        return [1, -2, 1, 1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    return signal.sosfilt(np.array([shelf(), high()]), x)


def lufs(x, gated=True):
    """Integrated loudness of a mono (counted as dual mono) or stereo signal."""
    y = k_weight(stereo(np.asarray(x, float))); n = y.shape[-1]
    h = smp(0.1); c = np.concatenate([np.zeros((2, 1)), np.cumsum(y ** 2, -1)], -1)
    st = np.arange(0, max(1, n - 4 * h + 1), h)
    p = (c[:, np.minimum(st + 4 * h, n)] - c[:, st]).sum(0) / (4 * h)
    l = -0.691 + 10 * np.log10(np.maximum(p, 1e-12))
    if not gated: return float(-0.691 + 10 * np.log10(p.mean() + 1e-12))
    g = p[l > -70]
    if not len(g): return -120.0
    th = -0.691 + 10 * np.log10(g.mean()) - 10
    g = p[(l > -70) & (l > th)]
    return float(-0.691 + 10 * np.log10(g.mean()))


def true_peak_db(x): return float(todb(np.abs(upsample(x, 4)[0]).max()))
