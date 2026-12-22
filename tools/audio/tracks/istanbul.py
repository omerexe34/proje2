"""istanbul: "Gece Vapuru". Night drive, 108 BPM, G Nihavend, 32 bars. Analogue arpeggio and octave bass, clarinet, darbuka.
The tune: a long note, a breath, three rising pickups, a syncopated reply. B is a descending circle of fifths in question and
answer between clarinet and a unison string section; in the last A both sing together."""
from parts import *
from mix import Song

V = {'Gm9': 'F3 A3 Bb3 D4', 'Gm': 'G3 Bb3 D4 G4', 'Ebmaj7': 'G3 Bb3 D4 Eb4', 'Cm9': 'G3 Bb3 D4 Eb4', 'Cm7': 'G3 Bb3 C4 Eb4', 'D7sus': 'G3 A3 C4 D4', 'D7': 'F#3 A3 C4 D4', 'F9': 'G3 A3 C4 Eb4', 'Bbmaj7': 'F3 A3 Bb3 D4', 'Bb': 'F3 Bb3 D4 F4', 'Am7b5': 'G3 A3 C4 Eb4', 'F': 'F3 A3 C4 F4', 'Eb': 'G3 Bb3 Eb4 G4', 'Dm7': 'F3 A3 C4 D4'}
LO = {'Gm9': 'G', 'Gm': 'G', 'Ebmaj7': 'Eb', 'Eb': 'Eb', 'Cm9': 'C', 'Cm7': 'C', 'D7sus': 'D', 'D7': 'D', 'F9': 'F', 'Bbmaj7': 'Bb', 'Bb': 'Bb', 'Am7b5': 'A', 'F': 'F', 'Dm7': 'D'}
CH = """Gm9 Gm9 Ebmaj7 D7sus|Gm Gm Eb Eb Cm9 Cm7 D7sus D7|Cm9 F9 Bbmaj7 Ebmaj7 Am7b5 D7 Gm Gm|Eb F Gm Dm7|Gm Eb Bb F Gm Cm7 D7sus D7""".replace('|', ' ').split()
PROG = [(i + 1, 4, ch(V[n])) for i, n in enumerate(CH)]

LEAD = """-:4 | -:4 | -:4 | -:2 A4:.5 Bb4:.5:_ C5:.5:_ C#5:.5:_ |
  D5:2:sv -:.5 Bb4:.5 D5:.5:_ G5:.5:_ | F5:1.5:m D5:.5:_ C5:.5 D5:.5:_ Bb4:1:v | Bb4:2:sv -:.5 G4:.5 Bb4:.5:_ Eb5:.5:_ | D5:1.5:m C5:.5:_ Bb4:.5 C5:.5:_ G4:1:v |
  Eb5:2:sv -:.5 C5:.5 Eb5:.5:_ G5:.5:_ | F5:1.5:m Eb5:.5:_ D5:.5 C5:.5:_ Eb5:1:v | D5:1.5:sv C5:.5:_ A4:.5 Bb4:.5:_ C5:.5:_ D5:.5:_ | A4:.5:s Bb4:.5:_ A4:.5:_ F#4:.5:_ D4:1:v -:1 |
  G5:1.5:sv Eb5:.5:_ D5:.5:_ Eb5:.5:_ -:1 | -:4 | F5:1.5:sv D5:.5:_ C5:.5:_ D5:.5:_ -:1 | -:4 |
  Eb5:1.5:sv C5:.5:_ Bb4:.5:_ C5:.5:_ -:1 | -:.5 A4:.5 C5:.5:_ Eb5:.5:_ D5:1:m C5:.5:_ A4:.5:_ | Bb4:.5:w A4:.5:_ G4:2:v -:1 | -:1 D5:.5 F#5:.5:_ G5:.5:_ A5:.5:_ Bb5:1:_v |
  G5:2:v F5:.5:_ Eb5:.5:_ D5:1:_ | C5:1:m D5:.5:_ C5:.5:_ A4:1.5:v -:.5 | Bb4:.5 C5:.5:_ D5:2:_v -:1 | -:2 A4:.5 Bb4:.5:_ C5:.5:_ C#5:.5:_ |
  D5:1:s G5:1:_ Bb5:1.5:m A5:.5:_ | G5:2:v -:.5 Eb5:.5 F5:.5:_ G5:.5:_ | F5:1.5:m D5:.5:_ Bb4:.5 D5:.5:_ F5:1:_v | Eb5:.5:w D5:.5:_ C5:2:v -:1 |
  D5:2:sv -:.5 Bb4:.5 D5:.5:_ G5:.5:_ | Eb5:1.5:m D5:.5:_ C5:.5 D5:.5:_ Eb5:1:_v | D5:1:n C5:.5:_ Bb4:.5:_ A4:1.5:v -:.5 | -:.5 D4:.5 F#4:.5:_ A4:.5:_ C5:.5 Bb4:.5:_ A4:.5:_ F#4:.5:_"""

STR = "-:4 | " * 7 + "-:3 G4:.5 Bb4:.5:_ | " + """C5:3:_v -:1 | -:4 | -:4 | -:2 D5:.5 Eb5:.5:_ F5:.5:_ F#5:.5:_ |
  -:4 | -:.5 C5:.5 Eb5:.5:_ G5:.5:_ F5:1.5:v Eb5:.5:_ | -:4 | -:.5 Bb4:.5 D5:.5:_ F5:.5:_ Eb5:1.5:v D5:.5:_ | -:4 | -:4 | -:.5 D5:.5 G5:.5:_ Bb5:.5:_ A5:1:v G5:1:_ | D5:3:_v -:1 |
  -:4 | -:4 | -:4 | -:4 |
  G5:3:sv F5:1:_ | Eb5:2:_ G5:2:_v | D5:2:s F5:2:_v | A5:2:s F5:1:_ C5:1:_ | Bb5:2:sv A5:1:_ G5:1:_ | G5:2:_ Eb5:2:_v | A5:1.5:s G5:.5:_ A5:2:_v | F#5:2:_v -:2"""


def build():
    s = Song('istanbul', 108, 4, 32, swing=.06, key='G Nihavend', scale='G A Bb C D Eb F', title='Gece Vapuru'); s.sections = [(1, 'intro'), (5, 'A'), (13, 'B'), (21, 'break'), (25, "A'")]; R = range(1, 33); s.arr = s.auto((1, -3.5), (4.9, -1.5), (5, -1), (12.9, -.8), (13, .4), (20.9, .6), (21, -5), (23, -4.2), (24.9, -.8), (25, 1.7), (32.4, 1.4), (33, -3.5)); beat = [b for b in R if not 21 <= b <= 24]
    # ---- stem a
    p = s.channel('pad', 'a', -26, rev=-9, eq=[('hp', 170), ('peak', 600, .7, -3), ('hs', 3000, .7, 3)], duck=.42, width=1.3, fx=lambda x: chorus(x, .5, .003, mix=.5, L=s.L)); chords(s, p, PROG, lambda ms, d, v, r: pad(ms, d, a=.25, rel=.7, cut=1500, open_=.4, voices=7, cents=16, r=r, air=.015), over=.05)
    a = s.channel('arp', 'a', -23.8, rev=-14, dly=(.75, .42, -11), eq=[('hp', 220), ('peak', 650, .8, -2.5), ('peak', 2200, .8, 1.5), ('hs', 5000, .7, 3)], human=(1.5, .06), duck=.28, width=1.5, autom=s.auto((1, -2), (4.9, 0), (21, 0), (21.1, 1), (24.9, 2.5), (25, 0), (33, -2)))
    A = {}
    def pl(m, d, v, r):
        k = (m, int(v * 8)); A.setdefault(k, []); q = A[k]
        if len(q) < 3: q.append(pluck_synth(m, .11, .3 + .7 * k[1] / 8, cut=(5200, 420), dec=.10, res=1.7, r=r)); return q[-1]
        return q[int(r.integers(3))]
    arp(s, a, [(b, d, ms + [ms[0] + 12]) for b, d, ms in PROG], [0, 2, 4, 1, 3, 2, 4, 3, 0, 2, 4, 1, 3, 4, 2, 3], pl, step=.25, vel=.62, acc=[1.25, .7, .9, .75, 1.1, .7, .95, .8], spread=.85)
    b = s.channel('bass', 'a', -20.3, eq=[('hp', 32), ('peak', 130, .8, 2), ('peak', 260, .8, 2)], human=(1.5, .04), duck=.45, comp=dict(thresh=-22, ratio=3, att=.008, rel=.10), fx=lambda x: stereo(drive(x.mean(0) * 1.4142, 1.8, .1, k=2)) * .7)
    seq = []
    for i, n in enumerate(CH):
        r_ = note(LO[n] + '1'); r_ += 12 if r_ < 31 else 0; r_ -= 12 if r_ > 41 else 0; nx = note(LO[CH[(i + 1) % 32]] + '1'); nx += 12 if nx < 31 else 0; nx -= 12 if nx > 41 else 0; t0 = i * 4
        if 20 <= i < 24: seq += [(t0, 3.5, r_, ''), (t0 + 3.5, .5, r_ + 7, 's')]; continue
        pt = [(0, .5, 0), (.5, .5, 12), (1, .5, 0), (1.5, .5, 12), (2, .5, 0), (2.5, .5, 12), (3, .5, 7 if n != 'Am7b5' else 6), (3.5, .5, None)] if i % 2 == 0 else [(0, .75, 0), (.75, .25, 0), (1.5, .5, 12), (2, .5, 0), (2.5, .25, 0), (2.75, .25, 12), (3, .5, 10 if n not in ('Eb', 'Ebmaj7', 'Bbmaj7', 'F', 'Bb') else 7), (3.5, .5, None)]
        seq += [(t0 + t, d, r_ + k if k is not None else nx - (2 if nx - 2 != r_ and (nx - 2) % 12 in (7, 9, 10, 0, 2, 3, 5) else 1 if (nx - 1) % 12 in (7, 9, 10, 0, 2, 3, 5, 6) else -2), '.' if k == 12 else '') for t, d, k in pt]
    bass_part(s, b, seq, lambda m, d, v, r, g: synth_bass(m, d, v, r=r, cut=(1700, 170), dec=.13), legato=.9)
    ep = s.channel('epiano', 'a', -26.5, rev=-14, pan=-.42, eq=[('hp', 220)], human=(5, .10), duck=.15, fx=lambda x: chorus(x, .9, .0018, mix=.5, L=s.L)); comp(s, ep, PROG, [[(.5, .4, .55), (1.5, .4, .5), (2.75, .6, .6)], [(.5, .4, .5), (1.75, .5, .6), (3.5, .4, .45)]], lambda m, d, v, r: epiano(m + 12, d, v, r), roll=.004)
    h = s.channel('hats a', 'a', -33.5, pan=.5, room=-16, human=(2, .10)); hits(s, h, R, ['x.4.x.4.x.4.x.43', 'x.4.x.43x.4.x.4.'], lambda v, r: hat('tight', v, r))
    d = s.channel('darbuka', 'a', -28.5, pan=-.5, rev=-13, room=-10, eq=[('hp', 90)], human=(4, .10)); hits(s, d, R, ['x.......x.......'], lambda v, r: darbuka('dum', v, r, 1.1), key='d'); hits(s, d, R, ['..x..gx.g.g.x.4g', '..x.g.x...g.x.44'], lambda v, r: darbuka('tek' if v > .5 else 'ka', v, r, 1.1), key='t')
    # ---- stem b
    K = {b_: 'X...X...X...X...' for b_ in beat}; K.update({b_: 'X...X...X...X.o.' for b_ in beat if b_ % 4 == 0}); K.update({1: 'X...............', 2: 'X...............', 3: 'X...X...X...X...', 4: 'X...X...X.X.....', 20: 'X...X...X.......', 21: 'X...............', 23: 'X.........x.....', 24: 'X...X...X.X.XXXX', 32: 'X...X...X...X...'})
    k = s.channel('kick', 'b', -21.8, eq=[('hp', 32), ('peak', 52, 1, 1.5), ('hs', 3000, .7, 1.5)], room=-26, human=(.8, .03), clip=3); hits(s, k, R, K, lambda v, r: kick('house', v, r), kick=True)
    S = {b_: '....X.......X...' for b_ in beat}; S.update({b_: '....X.......X..4' for b_ in beat if b_ % 4 == 3}); S.update({12: '....X.......X.xX', 20: '....X.....x.XxXX', 24: '....o...o.o.xxXX', 32: '....X..o....X.xX', 1: '', 2: '', 3: '............X...'})
    gate = lambda x: x + circ_conv(circ_filt(x, ('hp', 250)), _gate_ir(s)) * .9
    n = s.channel('snare', 'b', -22.8, eq=[('hp', 130)], human=(1.5, .04), clip=4, fx=gate); hits(s, n, R, S, lambda v, r: pad_sum([(0, stereo(snare('disco', v, r)) * .75), (90, clap(v, r) * .8)]), layers=(.4, .65, .85, 1.0))
    ho = s.channel('hats b', 'b', -29, pan=.3, room=-16, human=(1.5, .06)); hits(s, ho, beat, ['..X...X...X...X.'], lambda v, r: hat('open', v, r) * np.exp(-np.arange(smp(.7)) / SR / .16)[:hat('open', v, r).shape[1]])
    tm = s.channel('toms', 'b', -25.5, rev=-14, room=-8, eq=[('hp', 60)], human=(1.5, .05), clip=3)
    for q, pat in {12: [(2.5, 180), (3, 140), (3.5, 105)], 20: [(2, 180), (2.5, 180), (2.75, 140), (3.25, 140), (3.5, 105), (3.75, 85)], 24: [(3, 180), (3.25, 140), (3.5, 105), (3.75, 85)], 32: [(3, 140), (3.5, 105)]}.items():
        for t, f in pat: tm.put(s.bar(q, t), tom(f, .95, tm.r, .7), p=(130 - f) / 80)
    c = s.channel('crash', 'b', -30.5, rev=-14, human=(1, .05), clip=2)
    for q, v in ((1, .7), (5, .9), (13, .95), (21, .6), (25, 1), (29, .7)): c.put(s.bar(q), crash(v, c.r, 2.6, 1.05), p=.3 if q % 8 == 5 else -.3)
    for q in (5, 25): x = reverse(crash(.8, c.r, 2.2)); c.put(0, x, .8, sec=s.bar(q) * s.spb - x.shape[1] / SR)
    f = s.channel('fx', 'b', -31, rev=-12); x = riser(4 * s.spb * 2, f.r, tone=67); f.put(0, x, 1, sec=s.bar(25) * s.spb - x.shape[1] / SR); f.put(s.bar(21), impact(.8, f.r), .9)
    st = s.channel('stabs', 'b', -25.5, rev=-12, dly=(.75, .35, -14), eq=[('hp', 280), ('peak', 1500, .8, 1.5)], human=(2, .05), duck=.2, width=1.4)
    for q, _, ms in PROG:
        if q < 13 or 21 <= q <= 24: continue
        for t, d_, v in ([(0, .35, .9), (1.5, .3, .7)] if q % 2 else [(2.5, .3, .75), (3.5, .3, .85)]):
            n_ = smp(d_ * s.spb + .12); y = sum(supersaw(m + 12, n_, 5, 18, st.r, drift=0) for m in ms); e = np.exp(-np.arange(n_) / SR / .16); y = np.stack([tv_filter(z, 900 + 4200 * e, 1.2, 'lp', 2) for z in y]) * e; st.put(s.bar(q, t), fade(y, .002, .06) * v * .3); [st.note(s.bar(q, t), d_, m + 12, v, 'chord') for m in ms]
    cl = s.channel('clarinet', 'b', -17.6, rev=-10, dly=(.75, .36, -13), pan=.04, eq=[('hp', 180), ('peak', 640, .8, -3), ('peak', 2600, .9, 1)], human=(7, .05), lay=6, comp=dict(thresh=-20, ratio=1.7, att=.02, rel=.2)); s.lay_line(cl, clarinet, line_notes(s.mel(LEAD), .76, .10), orn_t=.058, growl=.12)
    vl = s.channel('violins', 'b', -20.5, rev=-8, dly=(1.5, .3, -19), eq=[('hp', 240), ('peak', 3000, .8, -1)], human=(6, .04), duck=.10); s.lay_line(vl, violins, line_notes(s.mel(STR), .78, .10))
    return s


def _gate_ir(s):
    """Eighties gated reverb: dense noise that holds for 180 ms and stops."""
    n = smp(.24); r = rng('gate'); t = np.arange(n) / SR; y = filt(r.standard_normal((2, n)), ('hp', 400), ('lp', 7500)) * np.where(t < .17, .8 + .2 * np.exp(-t / .03), np.exp(-(t - .17) / .012)); y *= 1 - np.exp(-t / .006)
    return y / np.sqrt((y ** 2).sum(-1, keepdims=True)) * .55


META = dict(drops=[[13, 20], [25, 32]])
MIX = dict(tilt=[('peak', 560, .8, -4), ('peak', 250, .9, 1), ('peak', 2000, .8, -1.5), ('hs', 9000, .7, -.5)], hall=lambda s: make_ir((2.6, 2.3, 1.2), pre=.025, seed='bosphorus', early=12), glue=(-19, 1.9, .02, .16), sat=1.1)
