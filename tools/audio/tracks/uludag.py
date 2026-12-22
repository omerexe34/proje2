"""uludag: "Çam Kokusu". 140 BPM, E minor / G major, 40 bars. Trail punk over a chopped breakbeat; the hook is played on an overdriven saz.
The hook is one rhythm (long, short-short, long, push into the next bar) that comes back four times with a new ending; guitars, bass and
kick push the chord changes together with it. Verse: the saz asks after a rest, answers low. Bridge: half time, acoustic saz."""
from parts import *
from mix import Song, body_fx

RIFF = """E2:.5:p E2:.5:p E2:.5:p G2:1 E2:.5:p A2:.5 G2:.5 | E2:.5:p E2:.5:p E2:.5:p B2:1 A2:.5 G2:1 | C3:.5:p C3:.5:p C3:.5:p C3:1 B2:.5 C3:.5 D3:.5 |"""
VERSE = """E2:1.5 E2:.5:p E2:.5:p E2:.5:p G2:.5 A2:.5 | E2:.5:p E2:.5:p E2:.5:p E2:.5 -:1 D3:1 | C3:1.5 C3:.5:p C3:.5:p C3:.5:p C3:.5 B2:.5 | D3:1.5 D3:.5:p D3:.5:p D3:.5:p D3:.5 F#2:.5 |
  E2:1.5 E2:.5:p E2:.5:p E2:.5:p G2:.5 A2:.5 | E2:.5:p E2:.5:p E2:.5:p E2:.5 -:1 D3:1 | C3:1.5 C3:.5:p C3:.5:p C3:.5:p C3:.5 C3:.5 | D3:1 D3:1 D3:.5:p D3:.5:p D3:.5 G2:.5 |"""
CHOR = """{0} G2:1 G2:1 D3:.5 | +:1 D3:1 D3:.5 D3:.5 D3:1 | E2:1.5 E2:1 E2:1 C3:.5 | +:1 C3:1 C3:.5 C3:.5 C3:1 | G2:1.5 G2:1 G2:1 D3:.5 | +:1 D3:1 D3:.5 D3:.5 D3:1 | C3:1.5 C3:1 C3:1 D3:.5 | +:1 D3:1 D3:.5 {1} |"""
BREAK = """-:4 | -:4 | -:4 | -:4 | E2:4:q | G2:4:q | A2:.5:p A2:.5:p A2:.5:p A2:.5:p A2:.5:p A2:.5:p A2:.5:p A2:.5:p | B2:.5:p B2:.5:p B2:.5:p B2:.5:p B2:1 -:.5 G2:.5 |"""
GTR = RIFF + "D3:.5:p D3:.5:p D3:.5:p D3:1 D3:.5:p D#3:1 |" + VERSE + CHOR.format('+:1.5', 'D3:.5 D3:1') + BREAK + CHOR.format('+:1.5', 'D3:.5 D3:.5 D#3:.5') + RIFF + "D3:1.5 D3:.5 D3:.5 D3:.5 D#3:1"

# four strings, an octave below the guitars: E1 G1 A1 B1, but C2 D2
BASS = """E1:.5 E1:.5 E1:.5 G1:1 E1:.5 A1:.5 G1:.5 | E1:.5 E1:.5 E1:.5 B1:1 A1:.5 G1:.5 D2:.5 | C2:.5 C2:.5 C2:.5 C2:1 B1:.5 C2:.5 D2:.5 | D2:.5 D2:.5 D2:.5 D2:1 A1:.5 D#2:1 |
  E1:.5 E1:.5 E1:.5 E1:.5 E1:.5 E1:.5 G1:.5 A1:.5 | E1:.5 E1:.5 E1:.5 E1:.5 B1:.5 A1:.5 G1:.5 B1:.5 | C2:.5 C2:.5 C2:.5 C2:.5 C2:.5 G1:.5 C2:.5 B1:.5 | D2:.5 D2:.5 D2:.5 D2:.5 D2:.5 A1:.5 D2:.5 F#1:.5 |
  E1:.5 E1:.5 E1:.5 E1:.5 E1:.5 E1:.5 G1:.5 A1:.5 | E1:.5 E1:.5 B1:.5 D2:.5 E2:.5 D2:.5 B1:.5 A1:.5 | C2:.5 C2:.5 C2:.5 C2:.5 E2:.5 D2:.5 C2:.5 G1:.5 | D2:.5 D2:.5 D2:.5 D2:.5 D2:.5 A1:.5 F#1:.5 G1:.5 |
  +:.5 G1:.5 G1:.5 G1:.5 B1:.5 D2:.5 G1:.5 D2:.5 | +:.5 D2:.5 D2:.5 D2:.5 A1:.5 D2:.5 F#1:.5 D2:.5 | E1:.5 E1:.5 E1:.5 E1:.5 G1:.5 B1:.5 E1:.5 C2:.5 | +:.5 C2:.5 C2:.5 C2:.5 G1:.5 C2:.5 E1:.5 F#1:.5 |
  G1:.5 G1:.5 G1:.5 G1:.5 B1:.5 D2:.5 G1:.5 D2:.5 | +:.5 D2:.5 D2:.5 D2:.5 A1:.5 D2:.5 C2:.5 B1:.5 | C2:.5 C2:.5 C2:.5 C2:.5 G1:.5 E1:.5 C2:.5 D2:.5 | +:.5 D2:.5 D2:.5 D2:.5 A1:.5 D2:.5 F#1:.5 D2:.5 |
  E1:2.5 E2:.5 D2:.5 B1:.5 | G1:2.5 D2:.5 B1:.5 G1:.5 | A1:2.5 E2:.5 D2:.5 A1:.5 | C2:2.5 G1:.5 A1:.5 B1:.5 |
  E1:.75 E1:.25:. G1:.5 E1:.5 B1:.5 A1:.5 G1:.5 E1:.5 | G1:.75 G1:.25:. B1:.5 G1:.5 D2:.5 B1:.5 G1:.5 G#1:.5 | A1:.5 A1:.5 A1:.5 A1:.5 A1:.5 A1:.5 A1:.5 A1:.5 | B1:.5 B1:.5 B1:.5 B1:.5 B1:1 -:.5 G1:.5 |
  +:.5 G1:.5 G1:.5 G1:.5 B1:.5 D2:.5 G1:.5 D2:.5 | +:.5 D2:.5 D2:.5 D2:.5 A1:.5 D2:.5 F#1:.5 D2:.5 | E1:.5 E1:.5 E1:.5 E1:.5 G1:.5 B1:.5 E1:.5 C2:.5 | +:.5 C2:.5 C2:.5 C2:.5 G1:.5 C2:.5 E1:.5 F#1:.5 |
  G1:.5 G1:.5 G1:.5 G1:.5 B1:.5 D2:.5 G1:.5 D2:.5 | +:.5 D2:.5 D2:.5 D2:.5 A1:.5 D2:.5 C2:.5 B1:.5 | C2:.5 C2:.5 C2:.5 C2:.5 E2:.5 G1:.5 C2:.5 D2:.5 | +:.5 D2:.5 D2:.5 A1:.5 D2:.5 F#2:.5 D2:.5 D#2:.5 |
  E1:.5 E1:.5 E1:.5 G1:1 E1:.5 A1:.5 G1:.5 | E1:.5 E1:.5 E1:.5 B1:1 A1:.5 G1:.5 D2:.5 | C2:.5 C2:.5 C2:.5 C2:1 B1:.5 C2:.5 D2:.5 | D2:.5 D2:.5 A1:.5 D2:.5 F#2:.5 D2:.5 D#2:1"""

HOOK = """D5:1.5:m B4:.5 D5:.5 G5:1:s F#5:.5:> | +:1 E5:.5 D5:1:m -:1 A4:.5 | B4:1.5:m G4:.5 B4:.5 D5:1:s E5:.5:> | +:1 D5:.5 B4:.5 A4:.5 G4:1:v -:.5 |
  D5:1.5:m B4:.5 D5:.5 G5:1:s A5:.5:> | +:1 G5:.5 F#5:1:m D5:1:v -:.5 | E5:1.5:m D5:.5 E5:.5 G5:1:s F#5:.5:> | +:.5 E5:.5 D5:2:v -:1 |"""
HOOK2 = """D5:1.5:m B4:.5 D5:.5 G5:1:s F#5:.5:> | +:1 E5:.5 D5:.5:m B4:.5 A4:.5 -:.5 A4:.5 | B4:1.5:m G4:.5 B4:.5 E5:1:s G5:.5:> | +:1 E5:.5 D5:.5 B4:.5 G4:1:v -:.5 |
  D5:1.5:m B4:.5 D5:.5 G5:1:s B5:.5:> | +:1 A5:.5 F#5:1:m D5:.5 E5:.5 F#5:.5 | G5:1.5:m E5:.5 G5:.5 A5:1:s B5:.5:> | +:.5 A5:.5 F#5:.5 A5:1.5:v -:1 |"""
LEAD = """-:1.5 G4:1:m E4:.5 A4:.5 G4:.5 | -:1.5 B4:1:m A4:.5 G4:1 | -:1.5 C5:1:n B4:.5 C5:.5 D5:.5 | -:1.5 D5:1.5:v -:1 |
  -:.5 B4:.5 B4:.5 D5:.5 B4:1:m A4:.5 G4:.5 | A4:1.5:g G4:.5 E4:1:v -:1 | -:.5 G4:.5 G4:.5 A4:.5 B4:1:m A4:.5 G4:.5 | F#4:1.5:g A4:.5 D4:1:v -:1 |
  -:.5 B4:.5 B4:.5 D5:.5 E5:1:s D5:.5 B4:.5 | D5:1.5:g B4:.5 A4:.5 G4:.5 E4:.5 -:.5 | -:.5 G4:.5 A4:.5 B4:.5 C5:1:n B4:.5 A4:.5 | A4:1.5:v -:.5 A4:.5 B4:.5 C#5:1:s |
  """ + HOOK + "-:4 | " * 4 + """B4:1:s D5:.5 E5:.5 G5:1.5:v -:.5 | F#5:.5:w E5:.5 D5:1:m B4:1.5:v -:.5 | C5:.5 D5:.5 E5:1:m G5:.5 E5:.5 D5:.5 C5:.5 | D#5:1:s F#5:1:s A5:1:v -:1 |
  """ + HOOK2 + """-:1.5 G4:1:m E4:.5 A4:.5 G4:.5 | -:1.5 B4:1:m A4:.5 G4:1 | E5:.5:> D5:.5 B4:.5 C5:1:n B4:.5 G4:.5 A4:.5 | F#4:1:s A4:1.5:v -:1.5"""
# second voice of the last chorus, mostly a third or fourth below
HARM = "-:4 | " * 28 + """B4:1.5:m G4:.5 B4:.5 D5:1:s D5:.5:> | +:1 B4:.5 A4:.5:m F#4:.5 F#4:.5 -:.5 F#4:.5 | G4:1.5:m E4:.5 G4:.5 B4:1:s E5:.5:> | +:1 C5:.5 B4:.5 G4:.5 E4:1:v -:.5 |
  B4:1.5:m G4:.5 B4:.5 D5:1:s F#5:.5:> | +:1 E5:.5 D5:1:m A4:.5 B4:.5 D5:.5 | E5:1.5:m C5:.5 E5:.5 E5:1:s F#5:.5:> | +:.5 F#5:.5 D5:.5 F#5:1.5:v -:1 | """ + "-:4 | -:4 | -:4 | -:4"
SOLO = "-:4 | " * 20 + """E4:1:s G4:.5 A4:.5 B4:1.5:v -:.5 | A4:.5:w G4:.5 A4:1:m D4:1.5:v -:.5 | E4:1:s A4:.5 B4:.5 C5:1.5:n B4:.5 | A4:.5:w G4:.5 E4:2:kv -:1 | """ + " | ".join(["-:4"] * 16)


def build():
    s = Song('uludag', 140, 4, 40, key='E minor', scale='E F# G A B C D', title='Çam Kokusu'); s.sections = [(1, 'riff'), (5, 'verse'), (13, 'chorus'), (21, 'bridge'), (29, 'chorus 2'), (37, 'outro')]
    s.arr = s.auto((1, -.5), (4.8, -.5), (5, -2.2), (8.9, -2.2), (9, -1.4), (12.9, -.8), (13, 1.2), (20.9, 1.2), (21, -5), (24.9, -4.5), (25, -3), (28.5, -.5), (29, 1.7), (36.9, 1.7), (37, 0), (40.9, -.3), (41, -.5))
    lin = lambda x: x.mean(0) * 1.4142; barof = lambda t: int(t // 4) + 1; ch_bars = {*range(13, 21), *range(29, 37)}
    # ---- stem a: two guitars, bass, tambourine, clean picking
    G = mel(GTR, 4)
    for side, name in ((-1, 'gtr L'), (1, 'gtr R')):
        c = s.channel(name, 'a', -20.4, pan=side * .92, room=-15, rev=-25, eq=[('hp', 84), ('peak', 290, .6, 3.5), ('peak', 2700, .8, 1)], human=(4, .05), fx=lambda x, sd=side: stereo(amp_sim(lin(x), 11 if sd < 0 else 8.5, 5 if sd < 0 else 3.5, 105, bright=1 if sd < 0 else 3)) * .7)
        for t, d, m, f in G:
            if side > 0 and 5 <= barof(t) <= 8: continue                                                                    # the second guitar waits for the second half of the verse
            chorus_ = barof(t + .6) in ch_bars; nt = (0, 7, 12) if side < 0 or not chorus_ else (0, 7, 14) if m != 40 else (0, 7, 15)
            v = c.vel(.94 if t % 1 < .01 else .82); q = 'q' in f
            c.put(t, power_chord(m, d * s.spb * (.82 if 'p' in f else 1.0), v * (.5 if q else 1), c.r, palm='p' in f, up=(t * 2) % 2 > .5 and 'p' not in f and d < 1, notes=nt, cents=side * 2.6)); s.log.append((name, 'chord', t, d, m, v)); s.log.append((name, 'chord', t, d, m + 7, v))
    b = s.channel('bass', 'a', -20.0, eq=[('hp', 34), ('peak', 90, .7, 2), ('peak', 850, .8, 3.5)], comp=dict(thresh=-22, ratio=4, att=.006, rel=.10), human=(3, .05), duck=.12,
                  fx=lambda x: stereo(circ_conv(drive(lin(x), 2.8, .15, k=2), body('bass'))) * .7)
    bass_part(s, b, mel(BASS, 4), lambda m, d, v, r, g: pick_bass(m, d, v, r, tone=1.45))
    tb = s.channel('tamb', 'a', -34.5, pan=.45, room=-10, human=(4, .10))
    hits(s, tb, [q for q in range(1, 41) if q not in ch_bars and q not in (21, 22, 23, 24)], ['5.3.7.3.5.3.7.3.'], lambda v, r: tamb(v, r, .2)); hits(s, tb, sorted(ch_bars), ['5.4.9.4.5.4.9.44'], lambda v, r: tamb(v, r, .24), key='c')
    cg = s.channel('clean', 'a', -24.0, rev=-12, dly=(.75, .4, -11), eq=[('hp', 180), ('peak', 3000, .8, 3.5)], human=(4, .08), fx=lambda x: chorus(circ_conv(x, body('nylon')), .9, .0024, mix=.6, L=s.L), autom=s.auto((1, -3), (8.9, -3), (9, 0), (41, 0)))
    CV = [(5, 4, 'E4 G4 B4 D5 F#5'), (6, 4, 'E4 G4 B4 D5 F#5'), (7, 4, 'E4 G4 B4 C5 E5'), (8, 4, 'D4 F#4 A4 D5 E5'), (21, 4, 'E3 B3 D4 G4 B4'), (22, 4, 'G3 B3 D4 G4 A4'), (23, 4, 'A3 E4 G4 C5 E5'), (24, 4, 'C4 E4 G4 B4 D5'), (25, 4, 'E3 B3 D4 G4 B4'), (26, 4, 'G3 B3 D4 G4 A4'), (27, 4, 'A3 E4 G4 C5 E5'), (28, 2, 'B3 F#4 A4 D#5 F#5')]
    arp(s, cg, [(q, d, ch(v)) for q, d, v in CV], [0, 2, 1, 3, 2, 4, 3, 1], lambda m, d, v, r: guitar_string(m, d * 1.7, v, r), step=.5, vel=.62, acc=[1.2, .85, 1, .85, 1.1, .85, 1, .9], spread=.7)
    pd = s.channel('pad', 'a', -28, rev=-10, eq=[('hp', 220)], duck=.15, width=1.3)
    chords(s, pd, [(21, 4, ch('E3 G3 B3 D4')), (22, 4, ch('D3 G3 B3 D4')), (23, 4, ch('E3 G3 A3 C4')), (24, 4, ch('E3 G3 C4 D4')), (25, 4, ch('E3 G3 B3 D4')), (26, 4, ch('D3 G3 B3 D4')), (27, 4, ch('E3 G3 A3 C4')), (28, 4, ch('D#3 F#3 A3 B3'))],
           lambda ms, d, v, r: pad(ms, d, a=.25, rel=.5, cut=1500, open_=.8, voices=5, r=r), over=.05)
    # the whole band pushes: a high string line under both choruses, wide and far back
    TOP = 'B4 A4 G4 G4 B4 D5 E5 F#5'.split(); st = s.channel('strings', 'a', -28.5, rev=-9, eq=[('hp', 330)], duck=.12)
    chords(s, st, [(q0 + i, 4, [note(n), note(n) - 12]) for q0 in (13, 29) for i, n in enumerate(TOP)], lambda ms, d, v, r: pad(ms, d, a=.18, rel=.35, cut=2600, open_=.2, voices=7, cents=17, r=r, air=0, lfo=.04), over=.04)
    # ---- stem b: drums
    A1, A2, A3 = 'X.x.......xx....', 'X.x.......x...x.', 'X..x..x...x.....'; C1, C2 = 'X.....x.X.x...X.', 'o.....x.X.x.....'; D1 = 'X...X...X...X...'; HT = 'X.........x.....'
    K = {1: 'X.....x.....x...', 2: 'X.....x.....x...', 3: 'X.....x.....x...', 4: 'X.....x.........', **{q: (A1 if q % 2 else A2) for q in range(5, 13)}, 12: 'X.x.......x...X.', **{q: (C1 if q % 2 else C2) for q in range(13, 21)}, 20: 'o.....x.X.......',
         21: HT, 22: 'X.......x.x.....', 23: HT, 24: 'X.........x..x..', 25: A1, 26: A3, 27: D1, 28: 'X...X...X.....X.', **{q: (C1 if q % 2 else C2) for q in range(29, 33)}, **{q: D1 for q in range(33, 37)}, 37: 'X.....x.....x...', 38: 'X.....x.....x...', 39: A1, 40: 'X.......X...X...'}
    S1, S2, S3 = '....X..g.g..X..g', '....X..g.g....X.', '....X..g..g.X.g.'; SC = '....X.......X...'; SD = '..X...X...X...X.'
    S = {1: '....X.......X...', 2: '....X.......X..g', 3: '....X.......X.x.', 4: '....X...g.oxxxXX', **{q: (S1 if q % 2 else (S2 if q % 4 == 2 else S3)) for q in range(5, 13)}, 12: '....X..g.gxxxX..', **{q: SC for q in range(13, 21)}, 16: '....X.......X.xx', 20: '....X...x.xx....',
         21: '........X.......', 22: '........X..g.g..', 23: '........X.......', 24: '........X..g.xxX', 25: S1, 26: S3, 27: 'o.o.o.o.x.x.x.x.', 28: 'xxxxxxxxX.......', **{q: SC for q in range(29, 33)}, 32: '....X.......XxXx', **{q: SD for q in range(33, 37)}, 36: '..X...X.X.xxXXXX', 37: '....X.......X...', 38: '....X.......X..g', 39: S1, 40: '....X...X.xxXx..'}
    H8, HO = 'X.o.x.o.X.o.x.o.', 'X...X...X...X...'
    k = s.channel('kick', 'b', -21.6, eq=[('hp', 36), ('peak', 60, 1, 2.5), ('peak', 330, 1, -4), ('hs', 3000, .7, 3)], room=-22, human=(2, .04), clip=3); hits(s, k, range(1, 41), K, lambda v, r: kick('punk', v, r), kick=True)
    n = s.channel('snare', 'b', -20.6, eq=[('hp', 120), ('peak', 200, 1, 3), ('hs', 8000, .7, .5)], room=-5, rev=-19, human=(2.5, .06), clip=5); hits(s, n, range(1, 41), S, lambda v, r: snare('punk', v, r), layers=(.3, .6, .85, 1.0))
    h = s.channel('hats', 'b', -30, pan=.42, room=-13, human=(3, .10)); hits(s, h, [q for q in range(1, 41) if q not in ch_bars], [H8], lambda v, r: hat('closed', v, r))
    hits(s, h, [2, 6, 8, 10, 22, 24, 26, 38], ['..............x.'], lambda v, r: hat('open', v, r), key='o')
    o = s.channel('ride', 'b', -26.5, pan=.38, room=-14, eq=[('hp', 700)], human=(3, .08)); hits(s, o, [*range(13, 21), *range(29, 33)], [HO], lambda v, r: hat('open', v, r, .93), key='wash'); hits(s, o, range(33, 37), ['X.x.X.x.X.x.X.x.'], lambda v, r: ride(v, r, bell_=v > .9), key='ride')
    cr = s.channel('crash', 'b', -26.5, rev=-16, human=(1, .05), clip=2)
    for q, v, sz in ((1, .9, 1), (5, .6, 1.1), (13, 1, 1), (17, .85, 1.15), (25, .6, 1.1), (29, 1, 1), (33, .95, 1.15), (35, .8, 1), (37, .9, 1.1)): cr.put(s.bar(q), crash(v, cr.r, 2.4, sz), p=-.55 if sz > 1.05 else .55)
    for q in (13, 15, 17, 19, 29, 31): cr.put(s.bar(q, 3.5), crash(.55, cr.r, 1.6, 1.2 if q % 4 == 1 else .9), p=-.6 if q % 4 == 1 else .6)                   # the push
    x = reverse(crash(.7, cr.r, 1.5))
    for q in (13, 29): cr.put(0, x, .7, sec=s.bar(q) * s.spb - x.shape[1] / SR)
    tm = s.channel('toms', 'b', -24.5, room=-9, eq=[('hp', 55)], human=(3, .06), clip=3)
    for q, pat in {4: [(3.0, 165), (3.25, 165), (3.5, 125), (3.75, 95)], 12: [(3.0, 165), (3.25, 125), (3.5, 95)], 20: [(2.5, 165), (2.75, 165), (3, 125), (3.25, 125), (3.5, 95), (3.75, 95)], 36: [(3, 165), (3.25, 125), (3.5, 125), (3.75, 95)], 40: [(2.5, 165), (3, 125), (3.25, 125), (3.5, 95), (3.75, 95)]}.items():
        for t, f in pat: tm.put(s.bar(q, t), tom(f, .9, tm.r), p=(130 - f) / 65)
    # ---- stem b: overdriven saz, its lower octave, the second voice, and the same instrument without an amplifier in the bridge
    sax = lambda gain: (lambda x: stereo(amp_sim(circ_conv(lin(x), body('saz')), gain, 3, 200, bright=2.5)) * .7); L_ = s.mel(LEAD)
    ld = s.channel('lead', 'b', -17.4, rev=-13, dly=(.75, .34, -12), eq=[('hp', 190), ('peak', 430, .7, 2.5), ('peak', 3000, .8, .5)], human=(4, .05), fx=sax(3.4)); saz_part(s, ld, L_, vel=.8, repick=.5, octave=False)
    l8 = s.channel('lead 8va', 'b', -24, rev=-13, pan=-.45, eq=[('hp', 200)], human=(7, .06), fx=sax(3.0)); saz_part(s, l8, [(t, d, m - 12, f.replace('m', '').replace('v', '')) for t, d, m, f in L_ if barof(t) in ch_bars or barof(t) <= 4 or barof(t) >= 37], vel=.8, octave=False)
    hm = s.channel('harmony', 'b', -21.0, rev=-13, pan=.42, eq=[('hp', 260)], human=(6, .06), fx=sax(3.0)); saz_part(s, hm, s.mel(HARM), vel=.78, octave=False)
    sz = s.channel('saz', 'b', -19.0, rev=-9, dly=(.75, .4, -12), pan=-.06, eq=[('hp', 130), ('peak', 420, 1, -1.5), ('peak', 3200, .8, 2)], human=(6, .07), fx=body_fx('saz')); saz_part(s, sz, s.mel(SOLO), vel=.78, drone=lambda t: ch('E3 B3 E4'))
    rs = s.channel('riser', 'b', -30, rev=-14, width=1.3)
    for q, d in ((13, 1), (29, 2)): x = riser(d * 4 * s.spb, rs.r, tone=64); rs.put(0, x, 1, sec=s.bar(q) * s.spb - x.shape[1] / SR)
    return s


META = dict(drops=[[13, 20], [29, 36]])
MIX = dict(tilt=[('peak', 125, .7, 3.5), ('peak', 420, .6, 2), ('peak', 900, 1.0, -2), ('peak', 2800, .7, -.5), ('hs', 8000, .7, 1.5)], hall=lambda s: make_ir((1.7, 1.6, .9), pre=.015, seed='uludag', early=16), room=lambda s: make_ir((.5, .5, .36), pre=.003, seed='garage', onset=.003, early=24, er_gain=.65, lo=140, hi=9000), glue=(-18, 2.0, .02, .16), sat=1.3)
