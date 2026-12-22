"""balat: "Merdivenli Sokak". Morning in the old quarter: a Roman havası in 9/8 (2+2+2+3), eighths at 250, G major, 32 bars.
The parts are written in C and sound a fourth lower (TR), like the G clarinet of the Roman bands.
Clarinet, violins, accordion, kanun, finger bass, darbuka, hand claps, and a drum kit that turns it into a street party.
The hook circles the notes of each chord with a chromatic step from below, always short-short-short-short-long-longer; the
chorus sings in long notes over a 3+3+3 brass rhythm; the break is a clarinet taksim in Hicaz on E over a kanun tremolo;
the last eight bars are hook and chorus with everybody and end on a unison stop."""
from parts import *
from mix import Song, body_fx

CH = """C | C | F:4 C:5 | G7 | C | G7 | F | G7:4 C:5 | C:6 E7:3 | Am:4 F:5 | D7 | G7 |
  F | C | G7 | C | F:6 G7:3 | C:6 A7:3 | D7:4 G7:5 | C | Am | F | E7 | Am:3 E7:3 G7:3 |
  C | G7 | F | G7:4 C:5 | F:6 G7:3 | C:6 A7:3 | D7:4 G7:5 | C"""
V = {'C': 'E4 G4 C5', 'G7': 'F4 B4 D5', 'F': 'F4 A4 C5', 'E7': 'E4 G#4 D5', 'Am': 'E4 A4 C5', 'D7': 'F#4 A4 C5', 'A7': 'E4 G4 C#5'}
KAN = {'C': 'E5 G5 C6 E6', 'G7': 'D5 F5 G5 B5', 'F': 'F5 A5 C6 F6', 'E7': 'E5 G#5 B5 D6', 'Am': 'E5 A5 C6 E6', 'D7': 'F#5 A5 C6 D6', 'A7': 'E5 G5 A5 C#6'}
GTR = {'C': 'G3 C4 E4', 'G7': 'G3 B3 F4', 'F': 'A3 C4 F4', 'E7': 'G#3 B3 E4', 'Am': 'A3 C4 E4', 'D7': 'A3 C4 F#4', 'A7': 'G3 C#4 E4'}
LOW = {'C': 'C3 G3 E4', 'G7': 'B2 G3 D4', 'F': 'C3 F3 A3', 'E7': 'B2 E3 G#3', 'Am': 'C3 E3 A3', 'D7': 'C3 F#3 A3', 'A7': 'C#3 G3 A3'}
ROOT = {'C': 31, 'G7': 38, 'F': 36, 'E7': 35, 'Am': 40, 'D7': 33, 'A7': 40}                                   # as they sound
TR, KEY = -5, {7, 9, 11, 0, 2, 4, 6}
SEG = []                                                                      # (bar, beats, chord, offset in the bar)
for b_, bar_ in enumerate(CH.replace('\n', ' ').split('|')):
    o_ = 0
    for tok in bar_.split(): n_, _, d_ = tok.partition(':'); d_ = int(d_ or 9); SEG.append((b_ + 1, d_, n_, o_)); o_ += d_
    assert o_ == 9, bar_

LEAD = """-:9 | -:3 G5:6:sv | +:2 A5:1:_ G5:1:_ E5:2:_ C5:3:v | -:5 C5:1 C#5:1:_ D5:1:_ D#5:1:_ |
  E5:1 D#5:1:_ E5:1:_ G5:1:. E5:2:m C5:3:v | D5:1 C#5:1:_ D5:1:_ F5:1:. D5:2:m B4:2:v -:1 | C5:1 B4:1:_ C5:1:_ E5:1:. G5:2:s A5:3:_v | G5:1 F5:1:_ E5:1:_ D5:1:. E5:2:m C5:2:v -:1 |
  E5:1 D#5:1:_ E5:1:_ G5:1:. C6:2:s B5:3:_v | A5:1 G#5:1:_ A5:1:_ C6:1:. A5:2:m F5:2:v -:1 | F#5:1 E5:1:_ F#5:1:_ A5:1:. D6:2:s C6:3:_v | B5:1:> A5:.5:_ G5:.5:_ F5:.5:_ E5:.5:_ D5:.5:_ F5:.5:_ G5:2:v -:1 G5:1 G#5:1:_ |
  A5:2:_ C6:2:_ D6:2:_ C6:3:v | G5:2 A5:1:_ G5:1:_ E5:2:m C5:2:v -:1 | D5:2 F5:2:_ A5:2:_ G5:3:v | E5:.5 F5:.5:_ G5:.5:_ A5:.5:_ G5:.5:_ F5:.5:_ E5:.5:_ D5:.5:_ C5:2:v -:1 G5:1 G#5:1:_ |
  A5:2:_ C6:2:_ E6:2:_ D6:3:_v | C6:2:m B5:1:_ A5:1:_ G5:2:_ E5:2:v -:1 | F#5:1 G5:1:_ A5:1:_ C6:1:. B5:2:m D6:3:v | C6:2:s G5:1:. E5:1:. C5:2:v -:3 |
  -:1 E5:4:sv D5:1:_ C5:3:_v | -:1 A4:1 C5:1:_ E5:1:_ F5:2:w_ E5:3:_v | E5:1 F5:1:_ G#5:2:_ B5:2:_ A5:1:_ G#5:2:_v | A5:1 G#5:1:_ F5:1:_ E5:3:_v -:3 |
  E5:1 D#5:1:_ E5:1:_ G5:1:. E5:2:r C5:3:v | D5:1 C#5:1:_ D5:1:_ F5:1:. D5:2:r B4:2:v -:1 | C5:1 B4:1:_ C5:1:_ E5:1:. G5:2:s A5:3:_v | G5:.5 A5:.5:_ G5:.5:_ F5:.5:_ E5:.5:_ F5:.5:_ E5:.5:_ D5:.5:_ E5:2:m C5:1 G5:1 G#5:1:_ |
  A5:2:_ C6:2:_ E6:2:_ D6:3:_v | C6:2:t B5:1:_ A5:1:_ G5:2:_ E5:2:v -:1 | F#5:.5 G5:.5:_ A5:.5:_ B5:.5:_ C6:.5:_ B5:.5:_ A5:.5:_ C6:.5:_ B5:2:r D6:3:v | C6:1:. G5:1:. A5:1:. B5:1:. C6:2:> -:3"""

STR = """-:9 | -:9 | -:9 | -:9 | -:9 | -:9 | -:9 | -:9 |
  G5:6:s G#5:3:_ | A5:6:_ C6:3:_ | C6:4:_ A5:2:_ F#5:3:_v | G5:4:s B5:2:_ D6:3:_v |
  A5:2:s C6:2:_ D6:2:_ C6:3:v | G5:2 A5:1:_ G5:1:_ E5:2 C5:3:v | D5:2 F5:2:_ A5:2:_ G5:3:v | E5:1 F5:1:_ G5:1:_ E5:1:. C5:2 -:1 G5:1 G#5:1:_ |
  A5:2:_ C6:2:_ E6:2:_ D6:3:_v | C6:2 B5:1:_ A5:1:_ G5:2:_ E5:3:v | F#5:1 G5:1:_ A5:1:_ C6:1:. B5:2 D6:3:v | C6:2:s G5:1:. E5:1:. C5:2:v -:3 |
  -:9 | -:9 | -:4 B4:2 D5:3:_ | E5:3:_ D5:3:_ F5:3:_v |
  G5:1 F#5:1:_ G5:1:_ C6:1:. G5:2 E5:3:v | F5:1 E5:1:_ F5:1:_ B5:1:. F5:2 D5:3:v | E5:1 D#5:1:_ E5:1:_ G5:1:. C6:5:sv | B5:1 A5:1:_ G5:1:_ F5:1:. G5:2 E5:1 G5:1 G#5:1:_ |
  A5:2:_ C6:2:_ E6:2:_ D6:3:_v | C6:2 B5:1:_ A5:1:_ G5:2:_ E5:3:v | F#5:1 G5:1:_ A5:1:_ C6:1:. B5:2 D6:3:v | C6:1:. G5:1:. A5:1:. B5:1:. C6:2:> -:3"""


def cv(x): return [m + TR for m in ch(x)]
def chord_at(b, t): return next(n for q, d, n, o in SEG if q == b and o <= t < o + d)


def build():
    s = Song('balat', 250, 9, 32, swing=.10, swing_unit=.5, key='G major', scale='G A B C D E F#', title='Merdivenli Sokak'); s.sections = [(1, 'intro'), (5, 'A'), (13, 'B'), (21, 'break'), (25, "A'B'")]; R = range(1, 33); big = [*range(13, 21), *range(25, 32)]; brk = range(21, 25)
    s.arr = s.auto((1, -3), (4.9, -2.2), (5, -1.3), (8.9, -1.1), (9, -.7), (12.9, -.3), (13, .8), (20.9, .9), (21, -5.2), (23, -4), (24.6, -1), (25, 1.4), (32.3, 1.7), (33, -3))
    # ---- stem a: bass, helicon, accordion, guitar, low strings, kanun, darbuka, claps
    def horn(ms, d_, v, r):
        n_ = smp(d_ + .09); t = np.arange(n_) / SR; e = np.minimum(1, t / .028) * np.where(t < d_, .62 + .38 * np.exp(-t / .10), 0); q = smp(.05); i = smp(d_); e[i:i + q] = e[i - 1] * np.linspace(1, 0, q)[:max(0, n_ - i)] ** 1.5
        y = sum(supersaw(m, n_, 3, 9, r, drift=0) for m in ms); return np.stack([tv_filter(z, 380 + (1500 + 2700 * v) * e, .9, 'lp', 2) for z in y]) * e * v * .34
    b = s.channel('bass', 'a', -18.4, eq=[('hp', 34), ('peak', 110, .8, 1.5), ('peak', 240, .8, 1.5), ('peak', 900, .8, 2)], human=(3, .06), duck=.25, comp=dict(thresh=-20, ratio=2.6, att=.010, rel=.12), fx=lambda x: circ_conv(stereo(drive(x.mean(0) * 1.4142, 1.4, .05, k=2)) * .7, body('bass'))); seq = []
    for q in R:
        t0 = s.bar(q); nx = ROOT[chord_at(q % 32 + 1, 0)]
        if q in brk: seq += [(t0 + o, d - .2, ROOT[n], '<') for p, d, n, o in SEG if p == q]; continue
        if q == 32: seq += [(t0 + i, .8, m, '.>') for i, m in enumerate((31, 38, 40, 42))] + [(t0 + 4, 1.8, 43, '>')]; continue
        last, k = None, 0
        for t in (0, 2, 4, 6):
            n = chord_at(q, t); k = 0 if n != last else k + 1; last = n; r_ = ROOT[n]; m = r_ if k % 2 == 0 else (r_ + 7 if r_ + 7 <= 43 else r_ - 5); seq.append((t0 + t, 1.6 if t != 6 else 1.8, m, '>' if t == 0 else ''))
            if q in big and t in (2, 4): seq.append((t0 + t + 1, .5, ROOT[n] + 12, '.<'))
        seq.append((t0 + 8, .9, nx + 2 if (nx + 2) % 12 in KEY and q % 2 == 0 else nx - 1, ''))
    bass_part(s, b, sorted(seq), lambda m, d, v, r, g: pick_bass(m, d, v, r, finger=True, tone=1.5, ring=.04), vel=.8)
    tu = s.channel('helicon', 'a', -22.8, rev=-18, room=-13, pan=.1, eq=[('hp', 70), ('peak', 250, .8, 1.5)], human=(5, .06))                          # a soft brass bass an octave higher: small speakers live from it
    for t, d, m, f in sorted(seq):
        if 4 < t // 9 + 1 and t // 9 + 1 not in brk and '<' not in f: d = min(d, 1.1); tu.put(t, horn([m + 12], d * s.spb, tu.vel(.62 if t % 9 not in (0, 4) else .78), tu.r), 1.6); tu.note(t, d, m + 12, .5, 'bass')
    ac = s.channel('accordion', 'a', -25.2, rev=-16, room=-12, eq=[('hp', 170), ('peak', 270, .8, 2)], human=(4, .08), width=1.6)
    for q in R:
        if q in brk:
            for p, d, n, o in SEG:
                if p == q: ms = cv(V[n]); ac.put(s.bar(q, o), accordion(ms, (d - .15) * s.spb, .42, ac.r, rel=.12, swell=.5), .55); [ac.note(s.bar(q, o), d, m, .4, 'chord') for m in ms]
            continue
        for t, d, v in ([(1, .5, .62), (3, .5, .52), (5, .5, .68), (7, .45, .52), (8, .5, .76)] if q != 32 else [(0, .45, .8), (1, .45, .7), (2, .45, .75), (3, .45, .8), (4, 1.4, .95)]):
            n = chord_at(q, t); ms = cv(V[n]); ac.put(s.bar(q, t), accordion(ms, d * s.spb, ac.vel(v), ac.r)); [ac.note(s.bar(q, t), d, m, v, 'chord') for m in ms]
    gt = s.channel('guitar', 'a', -24.6, pan=-.28, rev=-20, room=-12, eq=[('hp', 120), ('peak', 300, .8, 1)], human=(4, .08), fx=body_fx('nylon', .8), width=1.3)
    for q in [x for x in R if x not in brk]:
        for t, d, v in ([(0, .6, .4), (1, .45, .72), (3, .45, .62), (4, .6, .4), (5, .45, .75), (7, .4, .62), (8, .5, .8)] if q != 32 else [(0, .4, .8), (1, .4, .7), (2, .4, .75), (3, .4, .8), (4, 1.6, .9)]):
            ms = cv(GTR[chord_at(q, t)]); sec = gt.when(s.bar(q, t)); vv = gt.vel(v); [gt.put(0, nylon(m, d * s.spb, vv * gt.r.uniform(.85, 1.05), gt.r, ring=.12), sec=sec + j * .007, p=-.4 + .4 * j) for j, m in enumerate(ms)]; [gt.note(s.bar(q, t), d, m, v, 'chord') for m in ms]
    lo = s.channel('low strings', 'a', -25, rev=-11, eq=[('hp', 125), ('peak', 320, .8, 1.5)], duck=.2, width=1.5)
    chords(s, lo, [(q, d, cv(LOW[n]), o) for q, d, n, o in SEG if q in big or q in brk], lambda ms, d, v, r: pad(ms, d, a=.10, rel=.22, cut=1100, open_=.5, voices=5, cents=11, r=r, air=.03, hp=110))
    kn = s.channel('kanun', 'a', -26.8, pan=-.38, rev=-11, room=-15, dly=(3, .3, -17), eq=[('hp', 260), ('peak', 3200, .8, 1.5)], human=(4, .09), fx=body_fx('nylon', .7), width=1.5)
    prog = [(q, d, cv(KAN[n]), o) for q, d, n, o in SEG if q in (1, 2, 3, 4) or 13 <= q <= 19 or 29 <= q <= 31]
    arp(s, kn, prog, [0, 2, 1, 3, 2, 1, 2, 3, 1], lambda m, d, v, r: kanun(m, d * 1.3, v, r), step=1, vel=.62, acc=[1.2, .8, 1, .8, 1.1, .8, 1, .85, .9], spread=.5)
    for q, run in {6: 'D6 C6 B5 A5 G5 F5', 8: 'E5 F5 G5 A5 B5 C6', 10: 'C6 D6 C6 A5 G5 F5', 12: 'G5 A5 B5 C6 D6 F6', 26: 'D6 F6 D6 B5 G5 F5', 28: 'G5 A5 B5 C6 D6 E6'}.items():                # answers to the clarinet
        for i, m in enumerate(cv(run)): kn.put(s.bar(q, 6 + i * .5), kanun(m, .4 * s.spb, kn.vel(.72 + .05 * i), kn.r), 1.15, p=.5 * (i / 2.5 - 1)); kn.note(s.bar(q, 6 + i * .5), .5, m, .7, 'counter')
    for q, notes in {21: [(0, 6, 81), (6, 3, 79)], 22: [(0, 4, 77), (4, 5, 81)], 23: [(0, 4, 83), (4, 5, 80)], 24: [(0, 3, 81), (3, 3, 80), (6, 3, 79)]}.items():               # tremolo that swells and fades on every note
        for o, d, m in notes:
            n = int(d / .25)
            for i in range(n): u = i / n; kn.put(s.bar(q, o + i * .25), kanun(m + TR, .10, .28 + .34 * math.sin(math.pi * u) ** 1.2, kn.r, ring=.25), .8 if i % 2 else 1)
            kn.note(s.bar(q, o), d, m + TR, .5, 'counter')
    d = s.channel('darbuka', 'a', -24, pan=.22, rev=-16, room=-10, eq=[('hp', 75), ('peak', 3500, .8, 1)], human=(3, .10)); half = [*brk]; run = [q for q in R if q not in half and q != 32]
    hits(s, d, run, ['X.......X.........', 'X.....x.X.........'], lambda v, r: darbuka('dum', v, r, 1.12), step=.5, key='d'); hits(s, d, half, ['X.................', 'X.......o.........'], lambda v, r: darbuka('dum', v, r, 1.12), step=.5, key='d')
    T = {q: ('....X.......X...x.', '....X.......X.x.x.')[q % 2] for q in run}; T.update({21: '............x.....', 22: '....o.......x...o.', 23: '....x.......x.o.x.', 24: '....x...x.x.xXxXxX', 4: '....X.......X.X.X.', 12: '....X...x...XxXxXX', 20: '....X.......XxXxXX', 32: 'X.X.X.X.X...XxXxXX'})
    G = {q: ('..54..5...54..5..4', '..5...54..54.5.4.5')[q % 2] for q in run}; G.update({21: '..3.......3...3.3.', 22: '..3...3...3...3...', 23: '..4.3...4.4.34.4.4', 24: '..4.4.4.4.4.......', 12: '..54..5...54......', 20: '..54..5...54......', 32: ''})
    hits(s, d, R, T, lambda v, r: darbuka('tek', v, r, 1.12), step=.5, key='t'); hits(s, d, R, G, lambda v, r: darbuka('ka', v, r, 1.12), step=.5, key='k')
    cp = s.channel('claps', 'a', -29.5, rev=-14, room=-9, human=(9, .10), width=1.3); C = {q: 'X.x.X.x..' for q in (1, 2, 3, 4)}; C.update({q: '..x...x..' for q in range(5, 13)}); C.update({q: 'x.X.x.X.o' for q in big}); C.update({23: '......x..', 24: 'x.x.x.xxx', 32: ''})
    hits(s, cp, R, C, lambda v, r: pad_sum([(smp(max(0, r.normal(.012, .008))), pan(clap(v * r.uniform(.6, 1), r).mean(0), r.uniform(-.8, .8))) for _ in range(4)]), step=1)
    sh = s.channel('shaker', 'a', -33.5, pan=-.5, room=-18, human=(3, .12)); hits(s, sh, [q for q in R if q not in half], ['x5o5x5o55'], lambda v, r: shaker(v, r), step=1)
    # ---- stem b: kit, brass, clarinet, violins
    K = {q: ('X.......X.....x...', 'X.....o.X.........')[q % 2] for q in range(5, 13)}; K.update({q: ('X...o...X.....x...', 'X...o...X...o.....')[q % 2] for q in big}); K.update({3: 'X.......X.........', 4: 'X.......X...X.....', 12: 'X.......X.........', 20: 'X.......X.........', 21: 'X.................', 24: 'X.....X.....X.X.X.', 32: 'X.X.X.X.X.........'})
    k = s.channel('kick', 'b', -21.4, eq=[('hp', 32), ('peak', 58, 1, 1.5), ('hs', 3000, .7, 1.5)], room=-24, human=(1.5, .04), clip=3); hits(s, k, R, K, lambda v, r: kick('punk', v, r), step=.5, kick=True)
    S = {q: ('....X.......X...4.', '....X..3....X..3.4')[q % 2] for q in range(5, 13)}; S.update({q: ('....X..4....X...o.', '....X.......X..4o.')[q % 2] for q in big}); S.update({4: '............o.o.x.', 12: '....X.......XoXxXX', 16: '....X.......X.oxxX', 20: '....X...x.x.XoXxXX', 24: '........4.5.oxoxXX', 28: '....X.......X.oxxX', 32: 'X.X.X.X.X...XoXxXX'})
    n = s.channel('snare', 'b', -23.4, rev=-19, room=-9, eq=[('hp', 140), ('peak', 4000, .8, 1)], human=(2.5, .06), clip=3); hits(s, n, R, S, lambda v, r: snare('punk', v, r), step=.5, layers=(.4, .62, .85, 1.0))
    ht = s.channel('hats', 'b', -29, pan=.34, room=-16, human=(2.5, .10)); hits(s, ht, range(5, 13), ['x5x5x5x54'], lambda v, r: hat('closed', v, r), step=1); hits(s, ht, big, ['.x.x.x.x.'], lambda v, r: hat('open', v, r), step=1, key='o'); hits(s, ht, big, ['x...x...x...x...x.', 'x...x...x...x.4.x.'], lambda v, r: hat('closed', v, r), step=.5, key='c')
    tb = s.channel('tamb', 'b', -31, pan=-.45, room=-15, human=(3, .10)); hits(s, tb, big, ['x5x5x5x5x'], lambda v, r: tamb(v, r), step=1)
    tm = s.channel('toms', 'b', -26, rev=-15, room=-9, eq=[('hp', 60)], human=(2, .05), clip=3)
    for q, pat in {12: [(6.5, 170), (7.5, 130), (8.5, 98)], 20: [(5, 170), (6, 170), (7, 130), (8, 98)], 24: [(6, 170), (7, 130), (8, 98)], 32: [(6, 170), (7, 130), (8, 98)]}.items():
        for t, f in pat: tm.put(s.bar(q, t), tom(f, .95, tm.r, .5), p=(130 - f) / 80)
    c = s.channel('crash', 'b', -29, rev=-15, human=(1, .05), clip=2)
    for q, v in ((5, .8), (13, 1), (17, .7), (21, .6), (25, 1), (29, .85)): c.put(s.bar(q), crash(v, c.r, 2.3, 1.05), p=.35 if q % 8 == 5 else -.35)
    c.put(s.bar(32, 4), crash(.8, c.r, 1.6, .9), p=.2)
    f = s.channel('fx', 'b', -32, rev=-12)
    for q in (13, 25): x = riser(9 * s.spb, f.r); f.put(0, x, 1, sec=s.bar(q) * s.spb - x.shape[1] / SR)
    br = s.channel('brass', 'b', -25, rev=-13, room=-14, eq=[('hp', 260), ('peak', 1300, .8, 2)], human=(4, .06), width=1.35, duck=.12)
    for q in big + [32]:
        pat = [(0, .55, .9), (3, .55, .8), (6, .8, .95)] if q % 2 else [(5, .45, .7), (7, .45, .75), (8, .6, .9)]
        if q == 32: pat = [(0, .4, .9), (1, .4, .8), (2, .4, .85), (3, .4, .9), (4, 1.5, 1)]
        if q == 20: pat = [(0, .9, .95), (2, .4, .8), (3, .4, .8), (4, 1.2, .95)]
        for t, d_, v in pat: ms = [m + (12 if m < 61 else 0) for m in cv(V[chord_at(q, t)])]; br.put(s.bar(q, t), horn(ms, d_ * s.spb, br.vel(v), br.r)); [br.note(s.bar(q, t), d_, m, v, 'chord') for m in ms]
    cl = s.channel('clarinet', 'b', -18.0, rev=-13, room=-16, dly=(3, .28, -17), pan=.05, eq=[('hp', 190), ('peak', 640, .8, -1)], human=(5, .05), lay=3, comp=dict(thresh=-20, ratio=1.7, att=.015, rel=.16)); s.lay_line(cl, clarinet, line_notes(s.mel(LEAD, tr=TR), .78, .12, 9), orn_t=.046, attack=.022, port=.045, release=.065, vib_delay=.18, vib_rate=5.5, arch=.28, growl=.10)
    vl = s.channel('violins', 'b', -20.6, rev=-11, room=-16, eq=[('hp', 240), ('peak', 3000, .8, -1)], human=(5, .04), duck=.08); s.lay_line(vl, violins, line_notes(s.mel(STR, tr=TR), .78, .10, 9), octave=2, attack=.036, port=.05, release=.09, orn_t=.046)
    return s


META = dict(drops=[[13, 20], [25, 32]])
MIX = dict(wide=1.5, tilt=[('peak', 150, .6, 2), ('hs', 7500, .7, 2)], hall=lambda s: make_ir((1.7, 1.5, .9), pre=.018, seed='street', early=16), room=lambda s: make_ir((.42, .38, .28), pre=.004, seed='courtyard', onset=.004, early=22, er_gain=.6, lo=160, hi=8500), glue=(-18.5, 1.9, .015, .14), sat=1.1)
