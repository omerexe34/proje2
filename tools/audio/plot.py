"""Analysis pictures for the audio generators: waveform, log-frequency spectrogram, average spectrum (PIL only)."""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dsp import SR, mono, smp

_FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(s):
    try: return ImageFont.truetype(_FONT, s)
    except Exception: return ImageFont.load_default()


def _cmap(v):
    """0..1 -> dark blue, purple, orange, pale yellow."""
    p = np.array([[4, 4, 18], [40, 14, 84], [122, 28, 109], [203, 65, 73], [247, 142, 36], [252, 222, 120], [255, 255, 230]], float)
    x = np.clip(v, 0, 1) * (len(p) - 1); i = np.minimum(x.astype(int), len(p) - 2); f = (x - i)[..., None]
    return (p[i] * (1 - f) + p[i + 1] * f).astype(np.uint8)


def spectrogram(x, w, h, fmin=30, fmax=16000, win=4096, rng_db=80, ref=None, sr=SR):
    x = mono(np.asarray(x, float)); n = len(x)
    if n < win: x = np.pad(x, (0, win - n)); n = win
    c = np.linspace(0, n - 1, w).astype(int)
    xp = np.pad(x, (win // 2, win // 2)); W = np.hanning(win)
    S = np.empty((win // 2 + 1, w), np.float32)
    for i in range(0, w, 256):
        fr = np.stack([xp[a:a + win] for a in c[i:i + 256]]) * W
        S[:, i:i + 256] = np.abs(np.fft.rfft(fr)).T
    S = S / (W.sum() / 2)
    f = np.geomspace(fmin, fmax, h + 1); b = f * win / sr
    out = np.empty((h, w), np.float32)
    for j in range(h):
        a, e = b[j], b[j + 1]
        if e - a < 1: k = int(a); u = a - k; out[j] = S[k] * (1 - u) + S[min(k + 1, len(S) - 1)] * u
        else: out[j] = S[int(a):int(math.ceil(e)) + 1].max(0)
    d = 20 * np.log10(out + 1e-9); ref = d.max() if ref is None else ref
    return _cmap((d - ref + rng_db) / rng_db)[::-1], ref


def third_octave(x, sr=SR, fmin=31.5, fmax=16000, per=3):
    """Mean power per band in dB (pink noise is flat)."""
    x = mono(np.asarray(x, float)); n = len(x); P = np.abs(np.fft.rfft(x)) ** 2 / n ** 2 * 2; f = np.fft.rfftfreq(n, 1 / sr)
    c = fmin * 2 ** (np.arange(int(np.log2(fmax / fmin) * per + 1.5)) / per); cs = np.concatenate([[0], np.cumsum(P)])
    lo, hi = np.searchsorted(f, c * 2 ** (-0.5 / per)), np.searchsorted(f, c * 2 ** (0.5 / per))
    return c, 10 * np.log10(cs[hi] - cs[lo] + 1e-15)


class Sheet:
    """Vertical stack of labelled panels."""
    def __init__(self, w=1400, bg=(24, 26, 30)): self.w, self.rows, self.bg = w, [], bg

    def text(self, s, size=18):
        im = Image.new('RGB', (self.w, size + 10), self.bg); ImageDraw.Draw(im).text((8, 3), s, (235, 235, 235), font=font(size)); self.rows.append(im)

    def wave(self, x, h=90, label='', t0=0.0, marks=None):
        x = np.atleast_2d(x); im = Image.new('RGB', (self.w, h), (14, 15, 18)); d = ImageDraw.Draw(im); w = self.w - 50; n = x.shape[-1]
        e = np.linspace(0, n, w + 1).astype(int); pk = np.abs(x).max() + 1e-9
        for c, col in zip(range(x.shape[0]), [(110, 190, 255), (255, 170, 90)]):
            hh = h / x.shape[0]; mid = hh * (c + 0.5)
            for i in range(w):
                s = x[c, e[i]:max(e[i] + 1, e[i + 1])]
                d.line([(50 + i, mid - s.max() * hh * 0.48), (50 + i, mid - s.min() * hh * 0.48)], col)
        if marks is not None:
            for m in marks: q = 50 + int(m * SR / n * w); d.line([(q, 0), (q, h)], (90, 90, 90))
        d.text((4, 3), f'{label}\npk {pk:.2f}', (220, 220, 220), font=font(11)); self.rows.append(im)

    def spec(self, x, h=300, fmin=30, fmax=16000, win=4096, rng_db=80, label='', bars=None, notes=None, ref=None):
        w = self.w - 50; a, ref = spectrogram(x, w, h, fmin, fmax, win, rng_db, ref); im = Image.new('RGB', (self.w, h), (14, 15, 18))
        im.paste(Image.fromarray(a), (50, 0)); d = ImageDraw.Draw(im); n = np.shape(x)[-1]
        for f in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
            if fmin < f < fmax:
                y = h - math.log(f / fmin) / math.log(fmax / fmin) * h
                d.line([(50, y), (56, y)], (200, 200, 200)); d.text((8, y - 7), f'{f // 1000}k' if f >= 1000 else str(f), (200, 200, 200), font=font(12))
        dur = n / SR; st = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) if dur / s < 16)
        if bars:
            for i, t in enumerate(np.arange(0, dur, bars)):
                q = 50 + t / dur * w; d.line([(q, 0), (q, 7 if i % 4 else 16)], (255, 255, 255))
                if i % 4 == 0: d.text((q + 2, 4), str(i + 1), (255, 255, 255), font=font(11))
        else:
            for t in np.arange(0, dur, st): q = 50 + t / dur * w; d.line([(q, h - 5), (q, h)], (255, 255, 255)); d.text((q + 2, h - 14), f'{t:g}', (230, 230, 230), font=font(10))
        if notes is not None:                                 # [(t, dur, midi, colour)]
            for t, u, m, col in notes:
                f = 440 * 2 ** ((m - 69) / 12)
                if fmin < f < fmax: y = h - math.log(f / fmin) / math.log(fmax / fmin) * h; d.line([(50 + t / dur * w, y), (50 + (t + u) / dur * w, y)], col, 1)
        d.text((60, h - 30), label, (255, 255, 255), font=font(13)); self.rows.append(im); return ref

    def spectrum(self, curves, h=220, lo=-70, hi=0, fmin=31.5, fmax=16000, per=3, slopes=(), norm=True):
        """curves: [(label, signal, colour)], third-octave levels relative to the loudest band. slopes: dB/oct guide lines from 100 Hz."""
        im = Image.new('RGB', (self.w, h), (14, 15, 18)); d = ImageDraw.Draw(im); w = self.w - 60
        X = lambda f: 50 + math.log(f / fmin) / math.log(fmax / fmin) * w; Y = lambda v: (hi - v) / (hi - lo) * h
        for v in range(int(lo), int(hi) + 1, 10): d.line([(50, Y(v)), (self.w, Y(v))], (45, 48, 54)); d.text((6, Y(v) - 7), str(v), (170, 170, 170), font=font(11))
        for f in (50, 100, 200, 500, 1000, 2000, 5000, 10000): d.line([(X(f), 0), (X(f), h)], (45, 48, 54)); d.text((X(f) + 3, h - 15), str(f), (170, 170, 170), font=font(11))
        for s in slopes: d.line([(X(100), Y(-3)), (X(fmax), Y(-3 + s * math.log2(fmax / 100)))], (90, 120, 90))
        for i, (lab, x, col) in enumerate(curves):
            c, p = third_octave(x, per=per, fmin=fmin, fmax=fmax); p = p - (p.max() if norm else 0)
            d.line([(X(f), Y(max(lo - 5, v))) for f, v in zip(c, p)], col, 2); d.text((self.w - 330, 4 + 14 * i), lab, col, font=font(12))
        self.rows.append(im)

    def curve(self, series, h=120, lo=None, hi=None, label='', x0=0, x1=None, hlines=()):
        im = Image.new('RGB', (self.w, h), (14, 15, 18)); d = ImageDraw.Draw(im); w = self.w - 60
        lo = min(np.nanmin(s) for s, _ in series) if lo is None else lo; hi = max(np.nanmax(s) for s, _ in series) if hi is None else hi
        for v in hlines: y = (hi - v) / (hi - lo) * h; d.line([(50, y), (self.w, y)], (60, 64, 70)); d.text((4, y - 7), f'{v:g}', (170, 170, 170), font=font(11))
        for s, col in series:
            s = np.asarray(s, float); i = np.linspace(0, len(s) - 1, min(w, len(s))).astype(int)
            d.line([(50 + j / max(1, len(i) - 1) * w, float(np.clip((hi - s[k]) / (hi - lo) * h, 0, h - 1))) for j, k in enumerate(i) if np.isfinite(s[k])], col, 1)
        d.text((56, 3), f'{label}  [{lo:.3g} .. {hi:.3g}]', (220, 220, 220), font=font(12)); self.rows.append(im)

    def save(self, path):
        H = sum(r.height + 3 for r in self.rows); im = Image.new('RGB', (self.w, H), (60, 62, 68)); y = 0
        for r in self.rows: im.paste(r, (0, y)); y += r.height + 3
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); im.save(path); return path


def features(x, sr=SR):
    """Numbers that describe a one-shot: peak, attack time, T60 estimate, spectral centroid, crest."""
    m = mono(np.asarray(x, float)); a = np.abs(m); pk = a.max() + 1e-12
    k = max(1, smp(0.004)); e = np.sqrt(np.convolve(m ** 2, np.ones(k) / k, 'same')); ip = int(e.argmax()); ep = e[ip]
    i0 = int(np.argmax(e > ep * 0.1)); att = (ip - i0) / sr
    tail = 20 * np.log10(e[ip:] / ep + 1e-9)
    def tt(d):
        w = np.nonzero(tail < d)[0]; return w[0] / sr if len(w) else float('nan')
    S = np.abs(np.fft.rfft(m * np.ones(len(m)), max(len(m), 8192))) ** 2; f = np.fft.rfftfreq(max(len(m), 8192), 1 / sr)
    return dict(peak=pk, rms=float(np.sqrt((m ** 2).mean())), dur=len(m) / sr, attack_ms=att * 1e3, t20=tt(-20), t40=tt(-40), centroid=float((S * f).sum() / (S.sum() + 1e-15)), crest=float(20 * np.log10(pk / (np.sqrt((m ** 2).mean()) + 1e-12))))


def fstr(x):
    q = features(x); return f"pk {q['peak']:.2f} rms {20*np.log10(q['rms']+1e-9):.1f}dB dur {q['dur']:.2f}s att {q['attack_ms']:.1f}ms t20 {q['t20']:.3f} t40 {q['t40']:.3f} centroid {q['centroid']:.0f}Hz"
