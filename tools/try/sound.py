"""What tools/try/sound.mjs has recorded, in numbers and as one picture: loudness, peaks, clicks, holes, how far every sound stands out of the rest.
   python tools/try/sound.py <file without ending> [wav]"""
import json, sys, wave
import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import lfilter, resample_poly

SR = 48000
f = sys.argv[1]; J = json.load(open(f + '.json')); x = np.fromfile(f + '.i16', '<i2').reshape(-1, 7).T.astype(np.float32) / 16384
BUS = ['music', 'ride', 'sounds', 'ambience', 'echo']; G = np.array([1, J['sfxV'], J['sfxV'], J['sfxV'], J['sfxV']])
db = lambda v: 10 * np.log10(np.maximum(v, 1e-12))


def weigh(y):
    """The way ears weigh pitches (ITU-R BS.1770)"""
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], y)
    return lfilter([1, -2, 1], [1, -1.99004745483398, 0.99007225036621], y)


def loud(pow_, win=0.4, hop=0.1):
    """Loudness every `hop` seconds; pow_: weighted power of every sample"""
    c = np.concatenate([[0], np.cumsum(pow_, dtype=np.float64)]); w, h = int(win * SR), int(hop * SR); i = np.arange(0, len(pow_) - w, h)
    return -0.691 + db((c[i + w] - c[i]) / w)


def whole(pow_):
    m = loud(pow_); m = m[m > -70]
    if not len(m): return -99.0
    e = 10 ** (m / 10); return float(db(e[m > db(e.mean()) - 10].mean()))


m = x[:2]; P = weigh(m[0]) ** 2 + weigh(m[1]) ** 2; Q = [2 * weigh(x[2 + i] * G[i]) ** 2 for i in range(5)]
ride = [t for t, k, _ in J['log'] if k == '## ride']; end = [t for t, k, _ in J['log'] if k in ('## finish', '## results')]; t0 = ride[0] if ride else 3; t1 = end[0] if end else x.shape[1] / SR
I = slice(int(t0 * SR), int(t1 * SR)); up = np.abs(resample_poly(m[:, I], 4, 1, axis=1)).max(); st = loud(P[I], 3, 0.5); mo = loud(P[I])
print(f'ride {t0:.1f} … {t1:.1f} s: loudness {whole(P[I]):.1f} LUFS, true peak {20 * np.log10(up):.1f} dB, short-term {np.percentile(st, 5):.1f} … {np.percentile(st, 95):.1f}, loudest moment {mo.max():.1f}, crest {20 * np.log10(np.abs(m[:, I]).max()) - whole(P[I]):.1f}')
print('  every bus alone: ' + ', '.join(f'{n} {whole(q[I]):.1f}' for n, q in zip(BUS, Q)))
hard = int((np.abs(m) >= 0.86).sum()); print(f'  samples at the ceiling (0.86): {hard}; offset {m.mean():.5f}')
# holes: 30 ms of nothing while riding
s = np.abs(m[:, I]).max(0); k = len(s) // 1440; z = (s[:k * 1440].reshape(k, 1440).max(1) < 2e-4); print('  silent for 30 ms while riding: ' + (', '.join(f'{t0 + i * 0.03:.2f}' for i in np.flatnonzero(z)[:12]) or 'never'))
# clicks: a jump between two samples that is far above everything around it, in one bus
for i, n in enumerate(BUS):
    y = x[2 + i]; d = np.abs(np.diff(y, 2)); k = len(d) // 480; e = d[:k * 480].reshape(k, 480); top = e.max(1); med = np.median(e, 1) + 1e-4; near = np.array([np.median(top[max(0, j - 6):j + 7]) for j in range(k)])
    c = np.flatnonzero((top > 0.05) & (top > 14 * med) & (top > 6 * near)); print(f'  clicks in {n}: {len(c)}' + (' at ' + ', '.join(f'{j / 100:.2f}' for j in c[:10]) if len(c) else ''))
# spectrum of the ride: shares of the energy per octave, compared with pink noise (0 = as pink noise)
Y = m[:, I].mean(0); w = 8192; k = len(Y) // w; F = (np.abs(np.fft.rfft(Y[:k * w].reshape(k, w) * np.hanning(w), axis=1)) ** 2).mean(0); fr = np.fft.rfftfreq(w, 1 / SR); C = [31, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]; E = [db(F[(fr >= c / 1.414) & (fr < c * 1.414)].sum()) for c in C]
print('  octaves against pink noise: ' + ' '.join(f'{c}:{e - np.mean(E[2:8]):+.0f}' for c, e in zip(C, E)))
# how far every sound stands out: its bus against all the rest while it plays
rest = Q[0] + Q[1] + Q[3]; have = Q[2] + Q[4]; R = {}
for t, k, g in J['log']:
    if k.startswith('##') or t < t0 - 4 or t > t1 + 4: continue
    a, b = int(t * SR), int((t + 0.25) * SR)
    if b >= len(rest): continue
    before = have[max(0, a - 4800):a].mean() if a > 4800 else 0; R.setdefault(k, []).append((float(db(max(have[a:b].mean() - before, 1e-12)) - db(rest[a:b].mean())), g))
print('  sound (how often): how many dB above music, tyres and surroundings in its first quarter of a second')
for k, v in sorted(R.items(), key=lambda q: np.median([a for a, _ in q[1]])): print(f'    {k:<14}{len(v):>4}×  {np.median([a for a, _ in v]):+6.1f}   ({min(a for a, _ in v):+.0f} … {max(a for a, _ in v):+.0f}), gain {np.median([g for _, g in v]):.2f}')
# hub, tyres: the ride bus over speed, on the ground and in the air
L = np.array([[t, v, g] for t, v, g, _ in J['line']]); lr = loud(Q[1]); lm = loud(P)
for n, sel in [('in the air', L[:, 2] == 0), ('on the ground, slow (< 6 m/s)', (L[:, 2] == 1) & (L[:, 1] < 6)), ('on the ground, 6 … 11 m/s', (L[:, 2] == 1) & (L[:, 1] >= 6) & (L[:, 1] < 11)), ('on the ground, fast (> 11 m/s)', (L[:, 2] == 1) & (L[:, 1] >= 11))]:
    i = np.array([int(t * 10) - 2 for t in L[sel, 0] if t0 < t < t1 and 0 <= int(t * 10) - 2 < len(lr)]);
    if len(i): print(f'  ride bus {n}: {np.median(lr[i]):.1f} LUFS, {np.median(lr[i] - lm[i]):+.1f} against the whole')

# ---- the picture: spectrogram of the whole, levels of the buses, events
W, H = 2000, 560; dur = x.shape[1] / SR; n = 4096; hop = int(dur * SR / W); Y = m.mean(0); T = np.arange(W) * hop; T = T[T < len(Y) - n]; S = np.stack([np.abs(np.fft.rfft(Y[t:t + n] * np.hanning(n))) for t in T], 1); S = 20 * np.log10(S / (n / 4) + 1e-9); q = np.geomspace(30, 20000, 400); i = np.clip((q / (SR / n)).astype(int), 1, n // 2); V = np.clip((S[i][::-1] + 95) / 80, 0, 1)
im = Image.new('RGB', (W, H + 440), '#101417'); rgb = np.stack([np.interp(V, [0, 0.4, 0.75, 1], c) for c in ([16, 70, 240, 255], [20, 84, 66, 240], [23, 96, 14, 210])], -1).astype(np.uint8); im.paste(Image.fromarray(rgb).resize((len(T), 400)), (0, 0)); D = ImageDraw.Draw(im); X = lambda t: t / dur * W
for h in (100, 1000, 5000): yy = 400 - 400 * np.log(h / 30) / np.log(20000 / 30); D.line([(0, yy), (W, yy)], fill='#3d474d'); D.text((4, yy - 12), f'{h} Hz', fill='#f2f1ec')
top = 420; lv = lambda v: top + 260 * (1 - (np.clip(v, -60, -5) + 60) / 55)
for v in (-10, -20, -30, -40, -50): D.line([(0, lv(v)), (W, lv(v))], fill='#262d31'); D.text((4, lv(v) - 12), str(v), fill='#8b959b')
for q_, c, n_ in [(Q[3], '#5f8f6a', 'ambience'), (Q[1], '#6fa8dc', 'ride'), (Q[0], '#b58fd6', 'music'), (Q[2] + Q[4], '#ff5a2a', 'sounds'), (P, '#ffffff', 'all')]: y = loud(q_, 0.2, 0.05); D.line([(X(j * 0.05 + 0.1), lv(v)) for j, v in enumerate(y)], fill=c, width=2)
for j, (n_, c) in enumerate([('all', '#ffffff'), ('sounds', '#ff5a2a'), ('music', '#b58fd6'), ('ride', '#6fa8dc'), ('ambience', '#5f8f6a')]): D.text((60 + j * 80, top + 4), n_, fill=c)
D.line([(X(t), 700 + 40 - v * 2) for t, v, g, _ in J['line']], fill='#6fa8dc')
for t, v, g, _ in J['line']:
    if not g: D.line([(X(t), 744), (X(t + 0.1), 744)], fill='#ff5a2a', width=3)
row = [-99.0] * 15
for t, k, g in J['log']:
    for r_ in range(15):
        if X(t) > row[r_]: row[r_] = X(t) + 8 * len(k) + 6; D.text((X(t), 756 + r_ * 16), k, fill='#ffffff' if k.startswith('##') else '#c9d0d3'); D.line([(X(t), 750), (X(t), 756)], fill='#8b959b'); break
im.save(f + '.png')
if len(sys.argv) > 2 and sys.argv[2] == 'wav':
    with wave.open(f + '.wav', 'wb') as w_: w_.setnchannels(2); w_.setsampwidth(2); w_.setframerate(SR); w_.writeframes((np.clip(m.T, -1, 1) * 32767).astype('<i2').tobytes())
