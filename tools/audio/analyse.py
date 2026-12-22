"""Objective checks for the rendered music (nobody can listen on the build machine, so everything is measured).

  python tools/audio/analyse.py menu --wav DIR            stems and note log written by render_music.py --wav DIR --stems
  python tools/audio/analyse.py menu --mp3                the shipped files, decoded by ffmpeg
Prints a report and writes <DIR>/<track>.png (overview) and <track>_loop.png (loop-point close-up).
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from dsp import *
import plot
from scipy import ndimage
from render_music import decode, OUT, PRE

PC = 'C C# D Eb E F F# G Ab A Bb B'.split()
nn = lambda m: f'{PC[m % 12]}{m // 12 - 1}'


def harmony(meta, strong=None, verbose=True):
    """Semitone clashes between bass, chords and melody on strong beats. Returns the list of flagged spots."""
    log = meta['log']; bpb = meta['bpb']; n = int(meta['bars'] * bpb); strong = strong or ([0, 2, 4] if bpb == 7 else [0, 2, 4, 6] if bpb == 9 else range(int(bpb))); out = []
    ev = [(t, t + d, m, r, c) for c, r, t, d, m, v in log if r in ('bass', 'chord', 'lead', 'counter') and v > .2]
    for bar in range(int(meta['bars'])):
        for s in strong:
            t = bar * bpb + s + .02; act = [e for e in ev if e[0] <= t < e[1] - .02 or e[0] <= t - n < e[1] - .02]
            bass = {e[2] % 12 for e in act if e[3] == 'bass'}; cho = {e[2] % 12 for e in act if e[3] == 'chord'}; lead = [e for e in act if e[3] in ('lead', 'counter')]
            for b in bass:
                for c in cho:
                    k = (c - b) % 12
                    if k == 1: out.append((bar + 1, s + 1, f'chord {PC[c]} is a b9 over bass {PC[b]}'))
                    if k == 11 and not {(b + 4) % 12, (b + 7) % 12} & cho: out.append((bar + 1, s + 1, f'chord {PC[c]} = maj7 over bass {PC[b]} without a third or fifth'))
            for e in lead:
                L = e[2] % 12
                for c in cho | bass:
                    k = (L - c) % 12
                    if k == 1: out.append((bar + 1, s + 1, f'{e[4]} {nn(e[2])} ({e[1] - e[0]:.2g} beats) a semitone above {"bass" if c in bass else "chord"} {PC[c]}'))
                    elif k == 11 and c not in bass and e[1] - e[0] >= .9 and any(x[3] == 'chord' and x[2] == e[2] + 1 for x in act): out.append((bar + 1, s + 1, f'{e[4]} {nn(e[2])} ({e[1] - e[0]:.2g} beats) a semitone below chord {PC[c]}'))
            for i, e in enumerate(lead):
                for g in lead[i + 1:]:
                    if e[4] != g[4] and (abs(e[2] - g[2]) == 1 or abs(e[2] - g[2]) % 12 == 1): out.append((bar + 1, s + 1, f'{e[4]} {nn(e[2])} against {g[4]} {nn(g[2])}'))
    if verbose:
        print(f'  harmony: {len(out)} semitone contacts on strong beats'); [print(f'    bar {b:2d} beat {s}: {x}') for b, s, x in out]
    return out


def pitch_check(meta, chans, name, scale=None):
    """Measured pitch of every longer note of a channel against the score."""
    x = chans[name].astype(float).mean(0); dev = []; bad = []; spb = meta['spb']; pcs = np.zeros(12)
    for c, r, t, d, m, v in meta['log']:
        if c != name or d * spb < .16: continue
        a, e = smp(t * spb + min(.09, d * spb * .4)), smp((t + d) * spb - .02); s = x[a:e]
        if len(s) < 2500: continue
        s = s[:16384] * np.hanning(len(s[:16384])); S = np.abs(np.fft.rfft(s, 1 << 18)); f = np.fft.rfftfreq(1 << 18, 1 / SR); f0 = mtof(m); num = den = 0
        for h in (1, 2, 3, 4):
            k = (f > f0 * h * 2 ** (-.9 / 12)) & (f < f0 * h * 2 ** (.9 / 12)); i = np.nonzero(k)[0][S[k].argmax()]; num += S[i] * 1200 * np.log2(f[i] / (f0 * h)); den += S[i]
        q = num / den; dev.append(q); pcs[m % 12] += d
        if abs(q) > 30: bad.append((round(t / meta['bpb'], 2) + 1, nn(m), round(q)))
    dev = np.array(dev)
    if len(dev): print(f'  pitch {name}: {len(dev)} notes, mean {dev.mean():+.1f} cents, sd {dev.std():.1f}, off by >30 cents: {bad[:12]}')
    print('    scale use (beats): ' + ' '.join(f'{PC[i]}:{pcs[i]:.0f}' for i in range(12) if pcs[i] > 0))


def onsets(x, thr=.12):
    """Onset times (s) from high-frequency-weighted energy flux."""
    y = filt(plot.mono(x), ('hp', 120)); h = 128; n = len(y) // h; e = np.log1p(200 * np.sqrt((y[:n * h].reshape(n, h) ** 2).mean(1))); d = np.maximum(0, np.convolve(np.diff(e, prepend=e[0]), [1, 1, 1], 'same')); d /= np.percentile(d, 99.5) + 1e-9
    k = [i for i in range(3, n - 3) if d[i] > thr and d[i] == d[i - 3:i + 4].max()]; out = []
    for i in k:
        if out and (i * h / SR - out[-1]) < .035: continue
        out.append(i * h / SR)
    return np.array(out)


def grid_check(x, spb, label, step=.25, thr=.25):
    o = onsets(x, thr); g = o / (spb * step); dv = (g - np.round(g)) * spb * step * 1000
    print(f'  onsets {label}: {len(o)}, offset from the 1/16 grid: median {np.median(dv):+.1f} ms, spread (IQR) {np.percentile(dv, 75) - np.percentile(dv, 25):.1f} ms, >30 ms off: {np.mean(np.abs(dv) > 30) * 100:.0f} %')


def loop_check(x, label):
    """Is the step across the loop point larger than the usual sample-to-sample steps next to it?"""
    y = np.concatenate([x[:, -smp(.05):], x[:, :smp(.05)]], -1); d = np.abs(np.diff(y, 2)); c = smp(.05); j = d[:, c - 3:c + 2].max(); r = np.sqrt((d ** 2).mean()); p = np.percentile(d, 99.5)
    print(f'  loop {label}: second difference at the seam {j:.5f}, around it rms {r:.5f}, 99.5 % {p:.5f} -> {"ok" if j <= max(p * 1.5, 1e-4) else "CLICK?"}')


def balance(x):
    """Third-octave balance against a typical commercial master (flat 60-150 Hz, then about -2 dB/oct relative to pink, steeper above 5 kHz)."""
    c, p = plot.third_octave(x); ref = np.interp(np.log2(c), np.log2([31, 45, 63, 100, 150, 250, 500, 1000, 2000, 4000, 8000, 12500, 16000]), [-14, -5, -0.5, 0, -1, -2.5, -4, -6, -8.5, -11, -15.5, -20, -27])
    k = (c > 90) & (c < 9000); return c, p - np.median((p - ref)[k]), ref


def report(name, a, b, meta, chans, outdir, tag=''):
    m = a + b; print(f'== {name}{tag}  {m.shape[1] / SR:.3f} s')
    for l, x in (('a', a), ('b', b), ('a+b', m)):
        mid, sid = x.mean(0), (x[0] - x[1]) / 2
        print(f'  {l:4s} {lufs(x):6.1f} LUFS  true peak {true_peak_db(x):5.1f} dB  crest {todb(np.abs(x).max()) - 10 * np.log10((x ** 2).mean()):4.1f}  dc {np.abs(x.mean(1)).max():.1e}  corr {np.corrcoef(x[0], x[1])[0, 1]:.2f}  mono loss {lufs(stereo(mid)) - lufs(x):+.1f} LU  side/mid {10 * np.log10((sid ** 2).mean() / (mid ** 2).mean()):.1f} dB')
    for l, x in (('a', a), ('b', b), ('a+b', m)): loop_check(x, l)
    c, p, ref = balance(m); print('  balance vs reference (dB): ' + ' '.join(f'{int(f)}:{q - r:+.0f}' for f, q, r in zip(c, p, ref)))
    if meta:
        grid_check(b, meta['spb'], 'b', .5 if meta['bpb'] in (7, 9) else .25)
        harmony(meta)
        if chans is not None:
            for k in sorted({c for c, r, *_ in meta['log'] if r in ('lead', 'counter')}):
                if k in chans: pitch_check(meta, chans, k)
    s = plot.Sheet(1600); s.text(f'{name}{tag}: a (blue/orange = L/R), b, a+b', 16); bl = meta['spb'] * meta['bpb'] if meta else None
    s.wave(a, 70, 'a'); s.wave(b, 70, 'b'); s.spec(a, 260, bars=bl, label='stem a'); s.spec(b, 260, bars=bl, label='stem b'); s.spec(m, 260, bars=bl, label='a+b')
    k = k_weight(m); h = smp(.4); st = lambda z: -0.691 + 10 * np.log10(ndimage.uniform_filter1d((k_weight(z) ** 2).sum(0), h, mode='wrap')[::2205] + 1e-9)
    s.curve([(st(a), (110, 190, 255)), (st(b), (255, 170, 90)), (st(m), (240, 240, 240))], 110, -45, -8, 'momentary loudness (LUFS)', hlines=(-40, -30, -20, -16, -10))
    s.spectrum([('a', a, (110, 190, 255)), ('b', b, (255, 170, 90)), ('a+b', m, (240, 240, 240))], 240, lo=-50, norm=False if False else True, slopes=(-2, -3.5)); s.save(f'{outdir}/{name}{tag}.png')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('tracks', nargs='+'); ap.add_argument('--wav', default='/tmp/claude-0/s/937855865124/scratchpad/audio/wav'); ap.add_argument('--mp3', action='store_true')
    o = ap.parse_args()
    from scipy.io import wavfile
    for n in o.tracks:
        jp = f'{o.wav}/{n}.json'; meta = json.load(open(jp)) if os.path.exists(jp) else None
        if o.mp3:
            mj = json.load(open(f'{OUT}/music.json'))['tracks'][n]; st = smp(mj['start']); L = smp(mj['length'])
            raw = [decode(f'{OUT}/{mj[k]}') for k in 'ab']; print('  decoded', [r.shape[1] / SR for r in raw], 's'); a, b = (r[:, st:st + L] for r in raw)
            report(n, a, b, meta, None, o.wav, '_mp3')
            for l, r in zip('ab', raw):                                  # periodicity of the decoded file around the loop points
                w = smp(.2); q = r[:, st - w:st + w] - r[:, st + L - w:st + L + w]; print(f'  {l}: lead-in vs lead-out residual {10 * np.log10((q ** 2).mean() / (r[:, st - w:st + w] ** 2).mean()):.1f} dB')
        else:
            a, b = (wavfile.read(f'{o.wav}/{n}_{k}.wav')[1].T.astype(float) for k in 'ab'); cp = f'{o.wav}/{n}_ch.npz'
            report(n, a, b, meta, np.load(cp) if os.path.exists(cp) else None, o.wav)


if __name__ == '__main__': main()
