"""uludag: "Çam Kokusu". 140 BPM, E minor / G major, 40 bars. Trail punk over a chopped breakbeat; the hook is played on an overdriven saz."""
from parts import *
from mix import Song, body_fx

RIFF = """E2:.5:p E2:.5:p G2:1 E2:.5:p E2:.5:p A2:.5 G2:.5 | E2:.5:p E2:.5:p B2:1 A2:.5 G2:.5 E2:1 | C3:.5:p C3:.5:p C3:1 C3:.5:p C3:.5:p B2:.5 C3:.5 | D3:.5:p D3:.5:p D3:1 D3:.5:p D3:.5:p D3:.5 D#3:.5 |"""
VERSE = """E2:1.5 E2:.5:p E2:.5:p E2:.5:p G2:.5 A2:.5 | E2:.5:p E2:.5:p E2:.5:p E2:.5 -:1 D3:1 | C3:1.5 C3:.5:p C3:.5:p C3:.5:p C3:.5 B2:.5 | D3:1.5 D3:.5:p D3:.5:p D3:.5:p D3:.5 F#2:.5 |
  E2:1.5 E2:.5:p E2:.5:p E2:.5:p G2:.5 A2:.5 | E2:.5:p E2:.5:p E2:.5:p E2:.5 -:1 D3:1 | C3:1.5 C3:.5:p C3:.5:p C3:.5:p C3:.5 C3:.5 | D3:1 D3:1 D3:.5:p D3:.5:p D3:.5:p D3:.5:p |"""
CHOR = """G2:1.5 G2:1 G2:.5 G2:1 | D3:1.5 D3:1 D3:.5 D3:1 | E2:1.5 E2:1 E2:.5 E2:1 | C3:1.5 C3:1 C3:.5 C3:1 | G2:1.5 G2:1 G2:.5 G2:1 | D3:1.5 D3:1 D3:.5 D3:1 | C3:1.5 C3:1 C3:.5 C3:1 | D3:1.5 D3:1 D3:.5 D3:1 |"""
CHOR2 = CHOR.replace('1.5 ', '1 ').replace(':1 G2:.5 G2:1', ':.5 G2:1 G2:.5 G2:1').replace(':1 D3:.5 D3:1', ':.5 D3:1 D3:.5 D3:1').replace(':1 E2:.5 E2:1', ':.5 E2:1 E2:.5 E2:1').replace(':1 C3:.5 C3:1', ':.5 C3:1 C3:.5 C3:1')
BREAK = """-:4 | -:4 | -:4 | -:4 | E2:4:q | G2:4:q | A2:.5:p A2:.5:p A2:.5:p A2:.5:p A2:.5:p A2:.5:p A2:.5:p A2:.5:p | B2:.5:p B2:.5:p B2:.5:p B2:.5:p B2:1 -:1 |"""
OUTRO = """E2:.5:p E2:.5:p G2:1 E2:.5:p E2:.5:p A2:.5 G2:.5 | D3:1.5 D3:.5:p D3:1 D3:1 | C3:.5:p C3:.5:p C3:1 C3:.5:p C3:.5:p C3:.5 C3:.5 | D3:1.5 D3:.5 D3:.5 D3:.5 D3:.5 D#3:.5"""
GTR = RIFF + VERSE + CHOR + BREAK + CHOR2 + OUTRO

BASS = """E2:.5 E2:.5 G2:.5 E2:.5 E2:.5 E2:.5 A2:.5 G2:.5 | E2:.5 E2:.5 B1:.5 E2:.5 A2:.5 G2:.5 E2:.5 D2:.5 | C2:.5 C2:.5 C2:.5 G2:.5 C2:.5 C2:.5 B1:.5 C2:.5 | D2:.5 D2:.5 D2:.5 A2:.5 D2:.5 D2:.5 D2:.5 D#2:.5 |
  E2:.5 E2:.5 E2:.5 E2:.5 E2:.5 E2:.5 G2:.5 A2:.5 | E2:.5 E2:.5 E2:.5 E2:.5 B2:.5 A2:.5 G2:.5 D2:.5 | C2:.5 C2:.5 C2:.5 C2:.5 C2:.5 G2:.5 C2:.5 B1:.5 | D2:.5 D2:.5 D2:.5 D2:.5 D2:.5 A2:.5 D2:.5 F#2:.5 |
  E2:.5 E2:.5 E2:.5 E2:.5 E2:.5 E2:.5 G2:.5 A2:.5 | E2:.5 E2:.5 E2:.5 E2:.5 B2:.5 A2:.5 G2:.5 D2:.5 | C2:.5 C2:.5 C2:.5 C2:.5 E2:.5 G2:.5 E2:.5 C2:.5 | D2:.5 D2:.5 D2:.5 D2:.5 D2:.5 D2:.5 A2:.5 F#2:.5 |
  G2:.5 G2:.5 G2:.5 G2:.5 D2:.5 G2:.5 G2:.5 F#2:.5 | D2:.5 D2:.5 D2:.5 D2:.5 A2:.5 D2:.5 D2:.5 D2:.5 | E2:.5 E2:.5 E2:.5 E2:.5 B2:.5 E2:.5 E2:.5 D2:.5 | C2:.5 C2:.5 C2:.5 C2:.5 G2:.5 C2:.5 E2:.5 F#2:.5 |
  G2:.5 G2:.5 G2:.5 G2:.5 D2:.5 G2:.5 B2:.5 G2:.5 | D2:.5 D2:.5 D2:.5 D2:.5 A2:.5 D2:.5 D2:.5 B1:.5 | C2:.5 C2:.5 C2:.5 C2:.5 G2:.5 C2:.5 C2:.5 C#2:.5 | D2:.5 D2:.5 D2:.5 D2:.5 A2:.5 D2:.5 F#2:.5 D2:.5 |
  E2:.75 E2:.25:. G2:.5 E2:.5 B2:.5 A2:.5 G2:.5 E2:.5 | G2:.75 G2:.25:. B2:.5 G2:.5 D2:.5 E2:.5 G2:.5 G#2:.5 | A2:.75 A2:.25:. C3:.5 A2:.5 E2:.5 G2:.5 A2:.5 B2:.5 | C3:.75 C3:.25:. G2:.5 E2:.5 A2:.5 G2:.5 G2:.5 F#2:.5 |
  E2:.75 E2:.25:. G2:.5 E2:.5 B2:.5 A2:.5 G2:.5 E2:.5 | G2:.75 G2:.25:. B2:.5 G2:.5 D2:.5 E2:.5 G2:.5 G#2:.5 | A2:.5 A2:.5 A2:.5 A2:.5 A2:.5 A2:.5 A2:.5 A2:.5 | B2:.5 B2:.5 B2:.5 B2:.5 B2:1 -:1 |
  G2:.5 G2:.5 G2:.5 G2:.5 D2:.5 G2:.5 G2:.5 F#2:.5 | D2:.5 D2:.5 D2:.5 D2:.5 A2:.5 D2:.5 D2:.5 D2:.5 | E2:.5 E2:.5 E2:.5 E2:.5 B2:.5 E2:.5 E2:.5 D2:.5 | C2:.5 C2:.5 C2:.5 C2:.5 G2:.5 C2:.5 E2:.5 F#2:.5 |
  G2:.5 G2:.5 G2:.5 G2:.5 D2:.5 G2:.5 B2:.5 G2:.5 | D2:.5 D2:.5 D2:.5 D2:.5 A2:.5 D2:.5 D2:.5 B1:.5 | C2:.5 C2:.5 C2:.5 C2:.5 G2:.5 C2:.5 C2:.5 C#2:.5 | D2:.5 D2:.5 D2:.5 D2:.5 A2:.5 D2:.5 F#2:.5 D2:.5 |
  E2:.5 E2:.5 G2:.5 E2:.5 E2:.5 E2:.5 A2:.5 G2:.5 | D2:.5 D2:.5 D2:.5 A2:.5 D2:.5 D2:.5 F#2:.5 D2:.5 | C2:.5 C2:.5 C2:.5 G2:.5 C2:.5 C2:.5 E2:.5 C2:.5 | D2:.5 D2:.5 D2:.5 D2:.5 D2:.5 D2:.5 D2:.5 D#2:.5"""

HOOK = """B4:.5:> D5:.5 E5:1:s D5:.5 B4:.5 A4:1:m | A4:.5:> B4:.5 D5:1:s B4:.5 A4:.5 F#4:1:v | G4:.5:> A4:.5 B4:1:s D5:1 B4:.5 A4:.5 | G4:1.5:v E4:.5 G4:1:g A4:1:g |
  B4:.5:> D5:.5 E5:1:s G5:.5 E5:.5 D5:1:m | F#5:1:s E5:.5 D5:.5 B4:.5 A4:.5 B4:1:v | C5:.5:> B4:.5 G4:1 E5:1:s D5:.5 B4:.5 | A4:2:v A4:.5 B4:.5 D5:.5 F#5:.5 |"""
LEAD = """-:4 | -:4 | -:4 | -:2 B3:.5 D4:.5 E4:.5 F#4:.5 |
  E4:.5:> G4:.5 A4:.5 B4:1:m A4:.5 G4:.5 A4:.5 | B4:1.5:v D5:.5 B4:.5 A4:.5 G4:1 | E4:.5 G4:.5 A4:.5 G4:1:n E4:.5 D4:1:v | F#4:1:g A4:.5 F#4:.5 D4:1:v -:1 |
  E4:.5:> G4:.5 A4:.5 B4:1:m D5:.5 B4:.5 A4:.5 | B4:1:s E5:1.5:v D5:.5 B4:1 | C5:.5 B4:.5 G4:1 A4:.5 B4:.5 G4:1:v | A4:1:s D5:1:s F#5:1:v -:1 |
  """ + HOOK + """
  -:4 | -:4 | -:4 | -:2 B4:.5 C5:.5 D5:.5 D#5:.5 | G5:1.5:sv F#5:.5 E5:1:m D5:1 | B4:1:s D5:1:s G5:1:s F#5:.5 E5:.5 | E5:1.5:v D5:.5 C5:1:s B4:1 | F#5:1:s D#5:1 B4:1:v -:1 |
  """ + HOOK + """
  E5:2:sv D5:.5 B4:.5 A4:1:m | G4:.5 A4:.5 B4:.5 A4:1.5:v D4:1 | E4:.5 G4:.5 A4:1:n G4:.5 E4:.5 G4:1 | A4:1.5:sv -:2.5"""
HARM = "-:4 | " * 32 + """D5:.5:> G5:.5 G5:1 B5:.5 G5:.5 G5:1:m | A5:1:s G5:.5 F#5:.5 D5:.5 D5:.5 D5:1:v | E5:.5:> D5:.5 B4:1 G5:1:s F#5:.5 D5:.5 | D5:2:v C5:.5 D5:.5 F#5:.5 A5:.5 | """ + "-:4 | -:4 | -:4 | -:4"


def build():
    s = Song('uludag', 140, 4, 40, key='E minor', title='Çam Kokusu'); s.sections = [(1, 'riff'), (5, 'verse'), (13, 'chorus'), (21, 'break'), (29, 'chorus 2'), (37, 'outro')]; s.arr = s.auto((1, -1), (4.9, -1), (5, -1), (12.9, -.5), (13, 1), (20.9, 1), (21, -3), (26, -2), (28.4, 0), (29, 1.5), (36.9, 1.5), (37, 0), (40.9, 0), (41, -1))
    lin = lambda x: x.mean(0) * 1.4142
    # ---- stem a: two guitars, bass, tambourine, clean picking
    G = mel(GTR, 4)
    for side, name in ((-1, 'gtr L'), (1, 'gtr R')):
        c = s.channel(name, 'a', -21.0, pan=side * .82, room=-15, rev=-27, eq=[('hp', 90), ('peak', 270, .7, 3), ('peak', 2900, .8, -1)], human=(4, .05), fx=lambda x, sd=side: stereo(amp_sim(lin(x), 11 if sd < 0 else 9, 5 if sd < 0 else 3.5, 105, bright=0 if sd < 0 else 2)) * .7)
        for t, d, m, f in G:
            chorus_ = 13 <= t // 4 + 1 <= 20 or 29 <= t // 4 + 1 <= 36; nt = (0, 7, 12) if side < 0 or not chorus_ else (0, 7, 14)
            v = c.vel(.92 if t % 1 < .01 else .82); q = 'q' in f
            c.put(t, power_chord(m, d * s.spb * (.82 if 'p' in f else 1.0), v * (.5 if q else 1), c.r, palm='p' in f, up=(t * 2) % 2 > .5 and 'p' not in f, notes=nt, cents=side * 2.2)); s.log.append((name, 'chord', t, d, m, v)); s.log.append((name, 'chord', t, d, m + 7, v))
    b = s.channel('bass', 'a', -20.5, eq=[('hp', 36), ('peak', 160, .8, 2), ('peak', 850, .8, 3)], comp=dict(thresh=-22, ratio=4, att=.006, rel=.10), human=(3, .05), duck=.12,
                  fx=lambda x: stereo(circ_conv(drive(lin(x), 2.6, .15, k=2), body('bass'))) * .7)
    bass_part(s, b, mel(BASS, 4), lambda m, d, v, r, g: pick_bass(m, d, v, r, tone=1.35))
    tb = s.channel('tamb', 'a', -35.5, pan=.4, room=-10, human=(4, .10))
    hits(s, tb, [q for q in range(1, 41) if q not in (21, 22, 23, 24)], ['5.3.7.3.5.3.7.3.'], lambda v, r: tamb(v, r, .2))
    cg = s.channel('clean', 'a', -24.5, rev=-13, dly=(.75, .4, -12), pan=-.15, eq=[('hp', 180), ('peak', 3000, .8, 3)], human=(4, .08), fx=lambda x: chorus(circ_conv(x, body('nylon')), .9, .0022, mix=.6, L=s.L))
    CV = [(21, 4, 'E3 B3 D4 G4 B4'), (22, 4, 'G3 B3 D4 G4 A4'), (23, 4, 'A3 E4 G4 C5 E5'), (24, 4, 'C4 E4 G4 B4 D5'), (25, 4, 'E3 B3 D4 G4 B4'), (26, 4, 'G3 B3 D4 G4 A4'), (27, 4, 'A3 E4 G4 C5 E5'), (28, 2, 'B3 F#4 A4 D#5 F#5')]
    arp(s, cg, [(q, d, ch(v)) for q, d, v in CV], [0, 2, 1, 3, 2, 4, 3, 1], lambda m, d, v, r: guitar_string(m, d * 1.7, v, r), step=.5, vel=.62, acc=[1.2, .85, 1, .85, 1.1, .85, 1, .9], spread=.5)
    pd = s.channel('pad', 'a', -29, rev=-10, eq=[('hp', 220)], duck=.15)
    chords(s, pd, [(21, 4, ch('E3 G3 B3 D4')), (22, 4, ch('D3 G3 B3 D4')), (23, 4, ch('E3 G3 A3 C4')), (24, 4, ch('E3 G3 C4 D4')), (25, 4, ch('E3 G3 B3 D4')), (26, 4, ch('D3 G3 B3 D4')), (27, 4, ch('E3 G3 A3 C4')), (28, 4, ch('D#3 F#3 A3 B3'))],
           lambda ms, d, v, r: pad(ms, d, a=.25, rel=.5, cut=1500, open_=.8, voices=5, r=r), over=.05)
    # ---- stem b: drums
    A1, A2, A3 = 'X.x.......xx....', 'X.x.......x...x.', 'X..x..x...x.....'; C1, C2 = 'X.....x.X.x.....', 'X.....x.X.x...x.'; D1 = 'X...X...X...X...'
    K = {1: 'X.......x.x.....', 2: 'X.......x.x.....', 3: 'X.......x.x.....', 4: 'X.......x.......', **{q: (A1 if q % 2 else A2) for q in range(5, 13)}, 12: 'X.x.......x.....', **{q: (C1 if q % 2 else C2) for q in range(13, 21)}, 20: 'X.....x.X.......',
         **{q: (A1 if q % 2 else A3) for q in range(21, 28)}, 27: D1, 28: 'X...X...X.......', **{q: (C1 if q % 2 else C2) for q in range(29, 33)}, **{q: D1 for q in range(33, 37)}, 37: 'X.x.......x.....', 38: A2, 39: A1, 40: 'X.......X...X...'}
    S1, S2, S3 = '....X..g.g..X..g', '....X..g.g....X.', '....X..g..g.X.g.'; SC = '....X.......X...'; SD = '..X...X...X...X.'
    S = {1: '....X.......X...', 2: '....X.......X..g', 3: '....X.......X...', 4: '....X...g.oxxxXX', **{q: (S1 if q % 2 else (S2 if q % 4 == 2 else S3)) for q in range(5, 13)}, 12: '....X..g.gxxxxXX', **{q: SC for q in range(13, 21)}, 20: '....X...x.xx....',
         **{q: (S1 if q % 2 else S2) for q in range(21, 27)}, 26: S3, 27: 'o.o.o.o.x.x.x.x.', 28: 'xxxxxxxxX.......', **{q: SC for q in range(29, 33)}, 32: '....X.......XxXx', **{q: SD for q in range(33, 37)}, 36: '..X...X.X.xxXXXX', 37: S1, 38: S2, 39: S1, 40: '....X...X.xxXx..'}
    H8, HO = 'X.o.x.o.X.o.x.o.', 'X...X...X...X...'
    k = s.channel('kick', 'b', -22.0, eq=[('hp', 38), ('peak', 62, 1, 2), ('peak', 330, 1, -4), ('hs', 3000, .7, 2)], room=-22, human=(2, .04), clip=3); hits(s, k, range(1, 41), K, lambda v, r: kick('punk', v, r), kick=True)
    n = s.channel('snare', 'b', -21.0, eq=[('hp', 120), ('peak', 200, 1.2, 1.5)], room=-6, rev=-20, human=(2.5, .06), clip=5); hits(s, n, range(1, 41), S, lambda v, r: snare('punk', v, r), layers=(.3, .6, .85, 1.0))
    h = s.channel('hats', 'b', -30, pan=.32, room=-14, human=(3, .10)); hits(s, h, [q for q in range(1, 41) if not (13 <= q <= 20 or 29 <= q <= 36)], [H8], lambda v, r: hat('closed', v, r))
    hits(s, h, [2, 6, 8, 10, 22, 24, 26, 38], ['..............x.'], lambda v, r: hat('open', v, r), key='o')
    o = s.channel('ride', 'b', -28, pan=.3, room=-15, eq=[('hp', 700)], human=(3, .08)); hits(s, o, range(13, 21), [HO], lambda v, r: hat('open', v, r, .93), key='wash'); hits(s, o, range(29, 33), [HO], lambda v, r: hat('open', v, r, .93), key='wash'); hits(s, o, range(33, 37), ['X.x.X.x.X.x.X.x.'], lambda v, r: ride(v, r, bell_=v > .9), key='ride')
    cr = s.channel('crash', 'b', -27, rev=-16, human=(1, .05), clip=2)
    for q, v, sz in ((1, .9, 1), (5, .8, 1.1), (13, 1, 1), (17, .8, 1.15), (21, .75, 1.1), (29, 1, 1), (33, .95, 1.15), (35, .8, 1), (37, .9, 1.1)): cr.put(s.bar(q), crash(v, cr.r, 2.4, sz), p=-.35 if sz > 1.05 else .35)
    x = reverse(crash(.7, cr.r, 1.5)); cr.put(0, x, .7, sec=s.bar(29) * s.spb - x.shape[1] / SR)
    tm = s.channel('toms', 'b', -25, room=-9, eq=[('hp', 55)], human=(3, .06), clip=3)
    for q, pat in {4: [(3.0, 165), (3.25, 165), (3.5, 125), (3.75, 95)], 12: [(3.0, 165), (3.5, 125)], 20: [(2.5, 165), (2.75, 165), (3, 125), (3.25, 125), (3.5, 95), (3.75, 95)], 36: [(3, 165), (3.25, 125), (3.5, 125), (3.75, 95)], 40: [(2.5, 165), (3, 125), (3.25, 125), (3.5, 95), (3.75, 95)]}.items():
        for t, f in pat: tm.put(s.bar(q, t), tom(f, .9, tm.r), p=(130 - f) / 90)
    # ---- stem b: overdriven saz
    sax = lambda gain: (lambda x: stereo(amp_sim(circ_conv(lin(x), body('saz')), gain, 3, 200, bright=1)) * .7)
    ld = s.channel('lead', 'b', -18.0, rev=-13, dly=(.75, .34, -13), eq=[('hp', 190), ('peak', 480, .8, 2.5), ('peak', 3000, .8, -1)], human=(4, .05), fx=sax(3.4)); saz_part(s, ld, mel(LEAD, 4), vel=.8, repick=.5, octave=False)
    l8 = s.channel('lead 8va', 'b', -24.5, rev=-13, pan=-.3, eq=[('hp', 200)], human=(6, .06), fx=sax(3.0)); saz_part(s, l8, [(t, d, m - 12, f.replace('m', '').replace('v', '')) for t, d, m, f in mel(LEAD, 4) if 29 <= t // 4 + 1 <= 36 or 13 <= t // 4 + 1 <= 20], vel=.8, octave=False)
    hm = s.channel('harmony', 'b', -22.5, rev=-13, pan=.35, eq=[('hp', 260)], human=(6, .06), fx=sax(3.0)); saz_part(s, hm, mel(HARM, 4), vel=.76, octave=False)
    rs = s.channel('riser', 'b', -30, rev=-14)
    for q, d in ((13, 1), (29, 2)): x = riser(d * 4 * s.spb, rs.r, tone=64); rs.put(0, x, 1, sec=s.bar(q) * s.spb - x.shape[1] / SR)
    return s


MIX = dict(hall=lambda s: make_ir((1.7, 1.6, .9), pre=.015, seed='uludag', early=16), room=lambda s: make_ir((.5, .5, .36), pre=.003, seed='garage', onset=.003, early=24, er_gain=.65, lo=140, hi=9000), glue=(-18, 2.2, .02, .16), sat=1.3)
