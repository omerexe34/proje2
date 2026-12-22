"""kackar: "Horon Vakti". Fast 7/8 (2+2+3), one bar per second, A minor with Dorian colour, 64 bars.
Kemençe in parallel fourths, tulum, davul and stomping feet over a driven bass. Fast bars answer long notes; B jumps in quarters (2+2+3);
the break is a call between tulum and dancers that stops dead for one bar before the last round, which ends an octave higher."""
from parts import *
from mix import Song, body_fx

V = {'Am': 'A3 C4 E4 A4', 'G': 'G3 B3 D4 G4', 'F': 'F3 A3 C4 F4', 'C': 'G3 C4 E4 G4', 'Em': 'G3 B3 E4 G4', 'Dm': 'F3 A3 D4 F4', 'A5': 'A3 E4 A4'}
FA = 'Am Am G Am  Am C G Am'.split(); FB = 'F G Am Am  F G Em Am'.split(); FI = 'A5 A5 A5 A5 A5 A5 G A5'.split(); FK = 'A5 A5 G A5  A5 C G A5'.split(); FE = 'Am G F G  Am G F G'.split()
ORDER = FI + FA + FA + FB + FB + FK + FA + FE

A = """E5:1:> E5:1 G5:1:> E5:1 A5:1:> G5:1 E5:1 | G5:2:m E5:2 D5:3:v | D5:1:> D5:1 E5:1:> D5:1 G5:1:> E5:1 D5:1 | C5:2:m D5:1 B4:1 A4:3:g |
  E5:1:> E5:1 G5:1:> E5:1 A5:1:> B5:1 A5:1 | C6:2:m B5:1 A5:1 G5:3:t | E5:1:> G5:1 E5:1:> D5:1 B4:1:> D5:1 B4:1 | C5:1 B4:1 G4:2:m A4:3:g |"""
A2 = """E5:1:> E5:1 G5:2:m A5:1:> G5:1 E5:1 | G5:1:> A5:1 G5:1:> E5:1 D5:3:t | D5:1:> D5:1 E5:2:m G5:1:> E5:1 D5:1 | C5:1:> D5:1 B4:2:m A4:3:g |
  A5:2:> A5:1 C6:1 B5:1:> A5:1 G5:1 | A5:1:> G5:1 E5:2:m G5:3:t | E5:1:> G5:1 E5:1:> D5:1 C5:1:> D5:1 B4:1 | C5:1 B4:1 G4:2:m A4:2:g -:1 |"""
B = """A5:2:> C6:2:m A5:3:v | B5:1:> A5:1 G5:2:m D5:3:g | E5:1:> G5:1 A5:1:> G5:1 E5:1:> D5:1 C5:1 | D5:1:> E5:1 D5:1:> C5:1 A4:3:g |
  A5:2:> C6:2:m A5:1:> B5:1 C6:1 | D6:2:m B5:2 G5:3:t | E5:1:> G5:1 E5:1:> D5:1 B4:1:> D5:1 B4:1 | C5:1 B4:1 G4:2:m A4:3:g |"""
B2 = """C6:1:> C6:1 A5:2:m C6:3:v | D6:1:> B5:1 G5:2:m B5:3:v | C6:1:> B5:1 A5:1:> G5:1 E5:1:> G5:1 A5:1 | C5:1:> D5:1 B4:1:> C5:1 A4:3:g |
  A5:1:> A5:1 C6:1:> A5:1 D6:1:> C6:1 A5:1 | B5:1:> B5:1 D6:2:m G5:3:t | E5:1:> G5:1 B5:1:> G5:1 E5:1:> D5:1 B4:1 | C5:1 B4:1 G4:2:m A4:3:g |"""
CALL = """-:7 | -:7 | E5:1:> E5:1 G5:1:> E5:1 D5:3:m | C5:1:> D5:1 B4:1:> C5:1 A4:3:g | -:7 | -:7 | D5:1:> E5:1 D5:1:> B4:1 C5:1:> D5:1 B4:1 | A4:1:> -:1 A4:1 B4:1 C5:1 D5:1 D#5:1 |"""
END = """A5:1:> A5:1 C6:1:> A5:1 E6:1:> D6:1 C6:1 | D6:1:> B5:1 G5:2:m B5:3:t | C6:1:> A5:1 F5:2:m A5:1:> B5:1 C6:1 | B5:1:> D6:1 B5:1:> A5:1 G5:3:t |
  A5:1:> A5:1 C6:1:> A5:1 E6:1:> D6:1 C6:1 | D6:1:> B5:1 G5:2:m B5:3:t | A5:1:> C6:1 A5:1:> G5:1 F5:1:> E5:1 D5:1 | E5:1:> D5:1 B4:1:> D5:1 E5:3:v"""
LEAD = "-:7 | " * 4 + """E5:3.5:sv -:.5 D5:1 C5:1 B4:1 | A4:4:v B4:1:_ C5:1:_ D5:1:_ | E5:4:sv G5:1:_ E5:2:_ | D5:2:_ E5:3.5:_v -:1.5 | """ + A + A2 + B + B2 + CALL + A2 + END

# tulum: silent in the first A, doubles the second, long notes under B, leads the call in the break
TUL = "-:7 | " * 8 + "-:7 | " * 8 + A2 + "-:7 | " * 8 + """F5:2 E5:2 C5:3 | D5:2 E5:2 G5:3:m | E5:4 C5:3 | A4:2 C5:2 E5:3 | F5:2 E5:2 C5:3 | D5:2 E5:2 G5:3:m | E5:2 D5:2 B4:3 | C5:2 B4:2 A4:3:g |""" + """
  A4:1:> A4:1 C5:1:> A4:1 D5:1:> C5:1 A4:1 | C5:1:> D5:1 E5:2:m E5:3 | -:7 | -:7 | A4:1:> A4:1 C5:1:> E5:1 D5:1:> C5:1 A4:1 | G5:1:> E5:1 D5:2:m E5:3 | -:7 | A4:1 -:6 |""" + A2 + END

BL = {'Am': ['A1:2 A1:1 E2:1 A1:2 G1:1', 'A1:2 E2:2 A1:1 C2:1 B1:1'], 'A5': ['A1:4 A1:3', 'A1:4 E2:3'], 'G': ['G1:2 G1:1 D2:1 G1:2 A1:1', 'G1:2 D2:2 G1:1 A1:1 B1:1'], 'F': ['F1:2 F1:1 C2:1 F1:2 G1:1', 'F1:2 C2:2 F1:2 G1:1'], 'C': ['C2:2 C2:1 G1:1 C2:2 B1:1'], 'Em': ['E1:2 E1:1 B1:1 E1:2 G1:1']}


def build():
    s = Song('kackar', 420, 7, 64, key='A minor', scale='A B C D E F G', title='Horon Vakti'); s.sections = [(1, 'intro'), (9, 'A'), (17, "A'"), (25, 'B'), (33, "B'"), (41, 'break'), (49, "A''"), (57, 'finale')]; R = range(1, 65); s.arr = s.auto((1, -4.5), (8.9, -2.5), (9, -1.6), (16.9, -1.6), (17, -.8), (24.9, -.4), (25, .6), (40.9, .9), (41, -4), (47, -2.5), (49, 1.1), (56.9, 1.1), (57, 1.9), (64.5, 1.7), (65, -4.5)); U = s.spb
    prog = [(i + 1, 7, ch(V[n])) for i, n in enumerate(ORDER)]; lin = lambda x: x.mean(0) * 1.4142
    # ---- stem a
    dr = s.channel('drone', 'a', -26.5, rev=-14, pan=-.12, eq=[('hp', 150), ('peak', 1100, .8, -2), ('hs', 4000, .7, -3)], autom=s.auto((1, 0), (9, 0), (9.2, -3), (41, -3), (41.2, 1), (49, 1), (49.2, -3), (64.6, -3), (65, 0)))
    s.lay_line(dr, tulum, [(i * 14, 13.94, note('A3'), .8, {'vib': 0}) for i in range(32)], detune=6, role='drone'); s.lay_line(dr, tulum, [(i * 14, 13.94, note('E4'), .55, {'vib': 0}) for i in range(32) if not 12 <= i < 20], detune=4, role='drone')
    b = s.channel('bass', 'a', -20.5, eq=[('hp', 34), ('peak', 54, .9, -2), ('peak', 180, .6, 2), ('peak', 900, .8, 4)], comp=dict(thresh=-22, ratio=4, att=.006, rel=.09), human=(2.5, .06), duck=.18, fx=lambda x: stereo(circ_conv(drive(lin(x), 2.4, .15, k=2), body('bass'))) * .7)
    seq = []
    for i, n in enumerate(ORDER): seq += mel(BL[n][i % len(BL[n])], 7, i * 7)
    seq = [q for q in seq if not 47 * 7 + .5 < q[0] < 48 * 7]; bass_part(s, b, seq, lambda m, d, v, r, g: pick_bass(m, d, v, r, tone=1.2))
    gtr = [s.channel('strum ' + n, 'a', -24.0, rev=-17, pan=p, eq=[('hp', 120), ('peak', 280, .7, 4), ('peak', 2800, .8, .5)], human=(4, .08), fx=body_fx('saz')) for n, p in (('L', -.9), ('R', .9))]
    for gt in gtr:
      for bn, _, ms in prog:
        if bn <= 4 or 41 <= bn <= 44 or (gt.name.endswith('R') and 9 <= bn <= 12): continue
        pat = [(0, .85, 0), (1, .45, 1), (2, .8, 0), (3, .45, 1), (4, .9, 0), (5, .5, 1), (6, .62, 0)] if bn % 4 else [(0, .85, 0), (2, .8, 0), (3, .5, 1), (4, .9, 0), (4.5, .45, 1), (5, .6, 0), (6, .7, 0), (6.5, .5, 1)]
        for t, v, up in (pat if bn != 48 else pat[:1]): gt.put(s.bar(bn, t), saz_strum(ms, .8 * U, gt.vel(v), gt.r, up=bool(up), spread=.006, ring=.10)); [s.log.append((gt.name, 'chord', s.bar(bn, t), .9, m, v)) for m in ms]
    tb = s.channel('def', 'a', -33, pan=-.55, room=-11, human=(3, .10)); hits(s, tb, [q for q in R if q != 48], ['X4x4X45', 'X4x4X4x'], lambda v, r: tamb(v, r, .16), step=1, vel=.8)
    bd = s.channel('bendir', 'a', -28, room=-10, rev=-16, eq=[('hp', 55)], human=(3, .08)); hits(s, bd, [q for q in R if q != 48], ['x...x..', 'x..gx..'], lambda v, r: darbuka('dum', v, r, .9), step=1, key='d'); hits(s, bd, [q for q in R if q != 48], ['.g6.g36', '.36.g3x'], lambda v, r: darbuka('ka', v, r, .95), step=1, key='k')
    pd = s.channel('pad', 'a', -25.5, rev=-10, eq=[('hp', 130), ('hs', 2500, .7, 3)], duck=.15, width=1.35)
    chords(s, pd, [q for q in prog if q[0] > 24 and q[0] != 48], lambda ms, d, v, r: pad(ms, d, a=.12, rel=.4, cut=1300, open_=.3, voices=5, cents=13, r=r), over=.1)
    # ---- stem b
    kp = {**{q: 'X...X..' for q in range(5, 9)}, **{q: ('X...X..' if q % 4 else 'X..oX.o') for q in range(9, 25)}, **{q: ('X.o.X..' if q % 4 else 'X.o.X.x') for q in range(25, 41)}, **{q: 'X...X..' for q in range(41, 49)}, **{q: 'X.X.X..' for q in range(49, 65)}, 1: 'X......', 3: 'X......', 64: 'X.X.X.X', 47: 'X...X.X', 48: 'X......', 24: 'X.X.X.X', 32: 'X...XXX', 40: 'X.X.XXX', 56: 'X...X.X', 60: 'X..XX.x'}
    k = s.channel('kick', 'b', -22, eq=[('hp', 38), ('peak', 58, 1, -1), ('hs', 3000, .7, 2)], room=-20, human=(1.5, .04), clip=3); hits(s, k, R, kp, lambda v, r: kick('stomp', v, r), step=1, kick=True)
    dv = s.channel('davul', 'b', -23.0, room=-8, rev=-16, eq=[('hp', 48), ('peak', 62, .9, -2), ('peak', 190, .8, 2.5)], human=(3, .07), clip=3)
    nostop = lambda *q: [b_ for r_ in q for b_ in r_ if b_ != 48]
    hits(s, dv, nostop(range(5, 65)), ['x...x..', 'x...x.o', 'x.o.x..', 'x..ox.o'], lambda v, r: davul('dum', v, r), step=1, key='d'); hits(s, dv, nostop(range(9, 65)), ['.gx.g4x', '.gx.g5x', '4gx.g4x', '.gxg45X', '.gx.g4x', '.4x4g5x', '4gx.g4x', '.5x5678'], lambda v, r: davul('tek', v, r), step=1, key='t'); dv.put(s.bar(48), davul('dum', 1.0, dv.r), 1.3)
    st = s.channel('stomp', 'b', -25, room=-8, human=(3, .06), clip=2); hits(s, st, nostop(range(1, 9), range(41, 49), range(49, 65)), ['X.x.X..', 'X.x.X..', 'X.x.X..', 'X.x.X.x'], lambda v, r: stomp(v, r), step=1); st.put(s.bar(48), stomp(1.0, st.r), 1.2)
    cl = s.channel('clap', 'b', -28, room=-9, rev=-16, human=(4, .07)); hits(s, cl, nostop(range(17, 25), range(25, 41), range(41, 49), range(49, 65)), ['..x...X', '..x...X', '..x...X', '..x.o.X'], lambda v, r: clap(v, r), step=1)
    sn = s.channel('snare', 'b', -25.5, room=-8, human=(2.5, .06), clip=4); hits(s, sn, [*range(25, 41), *range(49, 65)], ['..X...x', '..X..gx'], lambda v, r: snare('punk', v, r), step=1)
    for q in (8, 16, 24, 32, 40, 56, 64):
        for i in range(6 if q % 16 else 10): j = i / (5 if q % 16 else 9); sn.put(s.bar(q, (4 if q % 16 else 2) + i * .5), snare('punk', .32 + .6 * j, sn.r))
    ht = s.channel('hats', 'b', -32.5, pan=.35, room=-15, human=(2.5, .12)); hits(s, ht, nostop(range(17, 41), range(45, 65)), ['x4x4x45', 'x4x4x5x'], lambda v, r: hat('closed', v, r), step=1); hits(s, ht, range(25, 65), {q: '......x' for q in range(25, 65) if q % 2 == 0 and not 41 <= q <= 48 or q > 56}, lambda v, r: hat('open', v, r), step=1, key='o')
    cr = s.channel('crash', 'b', -28.5, rev=-15, human=(1, .05), clip=2)
    for q, v in ((9, .8), (17, .7), (25, 1), (33, .9), (41, .6), (48, .8), (49, 1), (53, .7), (57, 1), (61, .85)): cr.put(s.bar(q), crash(v, cr.r, 2.2, 1.05 if q % 16 == 9 else .92), p=.55 if q % 16 == 9 else -.55)
    notes = s.mel(LEAD); shape = lambda ns, v: [(t, d, m, x + (.04 if t % 7 in (0, 4) else 0), dict(o, vib=o.get('vib', 1.0))) for t, d, m, x, o in line_notes(ns, v, .16, 7, .93)]
    kd = dict(rev=-15, room=-14, eq=[('hp', 220), ('peak', 520, .8, 1.5), ('peak', 1050, 1, -3), ('peak', 2500, .8, -2), ('hs', 7000, .7, 0)])
    kl = s.channel('kemence', 'b', -18.2, pan=-.04, dly=(3.5, .25, -21), human=(3, .05), **kd); s.lay_line(kl, kemence, shape(notes, .78))
    k2 = s.channel('kemence 4th', 'b', -23.5, pan=.34, human=(3, .06), **kd)                      # the second string: a parallel fourth below where the harmony allows it, else a fifth or an octave
    scale = {9, 11, 0, 2, 4, 5, 7}; low = []
    for t, d, m, f in notes:
        harm = {x % 12 for x in ch(V[ORDER[int(t // 7) % 64]])}; rub = lambda q: q % 12 not in scale or any((q - h) % 12 in (1, 11) for h in harm)
        q = next((q for q in (m - 5, m - 7, m - 12) if not rub(q)), m - 12); low.append((t, d, q, f.replace('m', '').replace('t', '').replace('g', '')))
    s.lay_line(k2, kemence, shape(low, .7))
    tl = s.channel('tulum', 'b', -22.5, pan=-.5, rev=-15, room=-15, eq=[('hp', 220), ('peak', 2500, .8, -4.5), ('hs', 6000, .7, -4)], human=(5, .03)); s.lay_line(tl, tulum, line_notes(s.mel(TUL), .8, .03, 7, .96))
    return s


META = dict(drops=[[25, 40], [49, 64]])
MIX = dict(wide=2.0, tilt=[('peak', 55, .8, -4), ('peak', 125, .7, 3), ('peak', 260, .5, 1), ('peak', 1000, .9, -2.5), ('peak', 2600, .8, -2), ('hs', 6000, .7, 2)], hall=lambda s: make_ir((2.0, 1.8, .9), pre=.02, seed='meadow', early=14), room=lambda s: make_ir((.5, .46, .32), pre=.004, seed='barn', onset=.004, early=22, er_gain=.6, lo=150, hi=8500), glue=(-18, 2.0, .015, .12), sat=1.15)
