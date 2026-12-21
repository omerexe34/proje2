"""erciyes: "Buz Sarkıtı". Liquid drum & bass, 172 BPM, B minor ninths, 48 bars. Ice bells, glass pads, reese over a clean sub, a breathy flute in the second drop."""
from parts import *
from mix import Song

V = {'Bm9': 'D4 F#4 A4 C#5', 'Gmaj9': 'D4 F#4 A4 B4', 'Em9': 'G3 B3 D4 A4', 'F#m7': 'C#4 E4 A4 C#5', 'A6': 'C#4 E4 F#4 A4', 'D/F#': 'D4 F#4 A4 E5', 'Gmaj7': 'B3 D4 F#4 A4', 'F#7': 'C#4 E4 F#4 A#4'}
LO = {'Bm9': 'B1', 'Gmaj9': 'G1', 'Em9': 'E1', 'F#m7': 'F#1', 'A6': 'A1', 'D/F#': 'F#1', 'Gmaj7': 'G1', 'F#7': 'F#1'}
INTRO = ['Bm9', 'Gmaj9', 'Em9', 'F#m7']; DA = ['Bm9', 'Gmaj9', 'Em9', 'F#m7'] * 2; BR = ['Gmaj7', 'A6', 'Em9', 'F#7']; DB = ['Gmaj9', 'A6', 'Bm9', 'D/F#', 'Gmaj9', 'A6', 'Em9', 'F#m7']
ORDER = INTRO + DA + BR + DB; PROG = [(1 + 2 * i, 8, ch(V[n])) for i, n in enumerate(ORDER)]

BELL_A = """F#5:3 A5:1 | B5:2 A5:1 F#5:1 | D5:3 E5:1 | F#5:3 -:1 | G5:3 F#5:1 | E5:1.5 D5:.5 B4:2 | C#5:3 E5:1 | F#5:3 -:1 |"""
BELL_B = """F#5:1.5 A5:1.5 B5:1 | C#6:2 B5:1 A5:1 | B5:2 A5:1 F#5:1 | D5:2 E5:1 F#5:1 | G5:1.5 B5:1.5 D6:1 | B5:2 A5:1 G5:1 | A5:3 E5:1 | C#5:2 -:2 |"""
BELLS = BELL_A + BELL_A + BELL_B + "-:4 | " * 8 + """-:2 F#5:.5 A5:.5 B5:1 | -:4 | -:2 E5:.5 F#5:.5 A5:1 | -:4 | -:2 F#5:.5 B5:.5 C#6:1 | -:4 | -:2 A5:.5 F#5:.5 D5:1 | -:4 |
  -:2 F#5:.5 A5:.5 B5:1 | -:4 | -:2 E5:.5 F#5:.5 A5:1 | -:4 | -:2 G5:.5 F#5:.5 E5:1 | -:4 | C#6:1.5 B5:1.5 A5:1 | F#5:2 -:2"""
FLUTE = "-:4 | " * 24 + """-:4 | -:2 A4:1:s B4:1:_ | C#5:3:v E5:1:_ | C#5:2:_ B4:1:_ A4:1:_ | B4:3:sv D5:1:_ | E5:2:_ D5:1:_ B4:1:_ | A#4:3:v B4:1:_ | C#5:3:v -:1 |
  B4:1.5:s D5:1.5:_ F#5:1:_ | A5:3:v F#5:1:_ | E5:2:_m C#5:1:_ E5:1:_ | A5:2:_ F#5:2:_v | F#5:1.5:s D5:1.5:_ B4:1:_ | C#5:1:_ D5:3:_v | A4:1.5:s D5:1.5:_ E5:1:_ | F#5:4:_v |
  B4:1.5:s D5:1.5:_ F#5:1:_ | B5:3:v A5:1:_ | A5:2:_m F#5:1:_ E5:1:_ | C#5:2:_ E5:2:_v | G5:1.5:s F#5:1.5:_ E5:1:_ | D5:1:_ E5:1:_ B4:2:_v | C#5:2:s E5:1:_ C#5:1:_ | A4:3:_v -:1"""


def build():
    s = Song('erciyes', 172, 4, 48, swing=.10, key='B minor', title='Buz Sarkıtı'); s.sections = [(1, 'intro'), (9, 'drop A'), (25, 'break'), (33, 'drop B')]; R = range(1, 49); s.arr = s.auto((1, -2.5), (5, -2.5), (8.9, -1), (9, .5), (17, 1), (24.9, .5), (25, -3.5), (28, -3), (32.9, -1), (33, 1), (48.5, 1), (49, -2.5)); drop = [*range(9, 25), *range(33, 49)]
    # ---- stem a
    g = s.channel('glass', 'a', -24.5, rev=-6, eq=[('hp', 220)], duck=.20); chords(s, g, PROG, lambda ms, d, v, r: glass_pad([ms[0] - 12] + ms, d, a=.8, rel=1.6, r=r, bright=.7), over=.2)
    p = s.channel('pad', 'a', -25, rev=-10, eq=[('hp', 120), ('peak', 420, .9, -1.5)], duck=.30, autom=s.auto((1, 0), (9, 0), (25, 0), (32.9, 2), (33, 0), (49, 0)))
    chords(s, p, PROG, lambda ms, d, v, r: pad([ms[0] - 12] + ms, d, a=.5, rel=1.0, cut=1100, open_=.7, voices=5, cents=13, r=r, air=.03), over=.1)
    ep = s.channel('epiano', 'a', -25.5, rev=-13, dly=(.75, .4, -13), eq=[('hp', 200), ('hs', 4000, .7, 2)], human=(5, .10), duck=.15, fx=lambda x: chorus(x, .8, .0018, mix=.4, L=s.L))
    comp(s, ep, PROG, [[(0, 1.2, .62), (1.5, .4, .42), (3.5, 1.0, .5), (5.5, 1.6, .48)], [(0, .9, .6), (2.5, 1.0, .5), (4, .5, .42), (5.5, .5, .5), (6.5, 1.2, .44)]], lambda m, d, v, r: epiano(m, d, v, r), roll=.008)
    ic = s.channel('ice arp', 'a', -30, rev=-7, dly=(.75, .5, -7), human=(3, .12), eq=[('hp', 600)]); arp(s, ic, [q for q in PROG if q[0] < 9 or q[0] >= 17], [0, None, 2, None, 1, 3, None, 2, None, 0, 3, None, 1, None, 2, None], lambda m, d, v, r: bell(m, .9, v, 'glock', r), step=.5, octaves=2, vel=.45, spread=.8)
    sb = s.channel('sub', 'a', -22.5, eq=[('hp', 26), ('lp', 300)], human=(1.5, .03), duck=.35, fx=lambda x: stereo(drive(x.mean(0) * 1.4142, 1.5, .08, k=2)) * .7)
    seq = []
    for i, n in enumerate(ORDER):
        b, r_ = 1 + 2 * i, note(LO[n]); f = r_ + 7 if r_ + 7 < 45 else r_ - 5; t0 = s.bar(b)
        if b in drop: pt = [(0, 1.5, r_, ''), (1.5, .5, r_, '.'), (2.5, 1.0, r_, ''), (3.5, .5, f, 's'), (4, 1.5, r_, 's'), (6, .5, r_, '.'), (6.5, .75, f, ''), (7.5, .5, r_ + 12 if r_ < 33 else r_, 's')]
        else: pt = [(0, 7.5, r_, '')]
        seq += [(t0 + a, d, m, x) for a, d, m, x in pt]
    bass_part(s, sb, seq, lambda m, d, v, r, gl: sub(m, d, v, a=.006, rel=.04, harm=.35, glide_from=gl, glide=.05), legato=.94)
    rs = s.channel('reese', 'a', -23.0, rev=-20, eq=[('hp', 80), ('peak', 150, .8, 2.5)], human=(1.5, .04), duck=.35)
    bass_part(s, rs, [(t, d, m + 12, f) for t, d, m, f in seq if t // 4 + 1 in drop], lambda m, d, v, r, gl: reese(m, d, v, r, cut=620, glide_from=gl), legato=.97)
    sh = s.channel('shaker', 'a', -38, pan=-.4, room=-14, human=(2.5, .14)); hits(s, sh, R, ['5.3.7.3.5.3.7.3g', '5.3.7g3.5.3.7.3.'], lambda v, r: shaker(v, r, back=r.random() < .5))
    # ---- stem b
    K = {q: ('X.........x.....' if q % 4 else 'X.........x...o.') for q in drop}; K.update({q: 'X.........x..x..' for q in range(41, 49) if q % 2 == 0}); K.update({1: 'X...............', 5: 'X...............', 24: 'X.........x.x...', 25: 'X...............', 32: 'X...X...X.X.XXXX', 48: 'X.........x.....'})
    k = s.channel('kick', 'b', -22.5, eq=[('hp', 36), ('peak', 60, 1, 1.5)], room=-24, human=(1, .03), clip=3); hits(s, k, R, K, lambda v, r: kick('dnb', v, r), kick=True)
    S = {q: ('....X..g.g..X..g', '....X..g..g.X.g.', '....X..g.g..X..g', '....X.g..g.gX..4')[q % 4] for q in drop}; S.update({24: '....X..g.4x.X.xX', 31: '....o.......o...', 32: 'o.o.o.o.xxxxXXXX', 40: '....X..g.gx.X.xx', 48: '....X..g.g..X.xX', 8: '........o.x.xxXX'})
    n = s.channel('snare', 'b', -22.5, eq=[('hp', 140), ('hs', 8000, .7, -1)], room=-10, rev=-19, human=(1.5, .06), clip=4); hits(s, n, R, S, lambda v, r: snare('dnb', v, r), layers=(.3, .55, .8, 1.0))
    h = s.channel('hats', 'b', -32.5, pan=.25, room=-16, human=(2, .12)); hits(s, h, [*drop, *range(5, 9), *range(29, 33)], ['x.6.x.63x.6.x.6.', 'x.6.x.6.x.63x.64'], lambda v, r: hat('tight' if v < .7 else 'closed', v, r)); hits(s, h, drop, ['......x.........', '..............x.'], lambda v, r: hat('half', v, r), key='o')
    rd = s.channel('ride', 'b', -32.5, pan=-.3, room=-16, rev=-18, eq=[('hp', 900)], human=(2.5, .08)); hits(s, rd, [*range(17, 25), *range(33, 49)], ['x...x...x...x...', 'x...x...x...x.o.'], lambda v, r: ride(v, r))
    c = s.channel('crash', 'b', -30, rev=-13, human=(1, .05), clip=2)
    for q, v in ((1, .5), (9, 1), (17, .8), (25, .6), (33, 1), (41, .9)): c.put(s.bar(q), crash(v, c.r, 2.5, .95 if q % 16 == 9 else 1.1), p=.3 if q % 16 == 1 else -.25)
    for q in (9, 33): x = reverse(crash(.8, c.r, 2.4)); c.put(0, x, .8, sec=s.bar(q) * s.spb - x.shape[1] / SR)
    f = s.channel('fx', 'b', -30, rev=-10)
    for q, d in ((9, 2), (33, 4)): x = riser(d * 4 * s.spb, f.r, tone=66); f.put(0, x, 1, sec=s.bar(q) * s.spb - x.shape[1] / SR)
    for q in (9, 25, 33): f.put(s.bar(q), impact(.9, f.r), .8)
    bl = s.channel('bells', 'b', -21.3, rev=-7, dly=(.75, .45, -10), eq=[('hp', 400), ('peak', 1000, .8, -1)], human=(4, .07)); BN = mel(BELLS, 4)
    for t, d, m, _ in BN:
        v = bl.vel(.72 + (.1 if t % 4 < .01 else 0)); bl.put(t, bell(m, max(2.2, d * s.spb + 1.2), v, 'ice', bl.r), p=.25 * math.sin(m)); bl.put(t, bell(m + 12, 1.4, v * .5, 'glock', bl.r), .35, p=-.4 * math.sin(m)); bl.note(t, d, m, v, 'lead')
    fl = s.channel('flute', 'b', -19.8, rev=-7, dly=(.75, .4, -13), pan=-.05, eq=[('hp', 280)], human=(6, .05)); s.lay_line(fl, ney, line_notes(mel(FLUTE, 4), .74))
    return s


MIX = dict(hall=lambda s: make_ir((3.2, 2.9, 1.6), pre=.03, seed='glacier', early=10, hi=11000), glue=(-19, 1.9, .015, .14), sat=1.0)
