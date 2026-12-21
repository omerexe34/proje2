"""kapadokya: "Balon Şafağı". 102 BPM, D Hicaz (with the Andalusian turn Gm-F-Eb-D), 32 bars. Bağlama and ney over a düyek groove, sub bass and sunrise pads."""
from parts import *
from mix import Song, body_fx

V = {'D5': 'D3 A3 D4 A4', 'D': 'D3 A3 D4 F#4 A4', 'Eb': 'Eb3 Bb3 Eb4 G4 Bb4', 'Gm': 'D3 G3 Bb3 D4 G4', 'Cm': 'Eb3 G3 C4 Eb4 G4', 'F': 'F3 A3 C4 F4 A4'}
ORDER = 'D5 D Eb D  D D Eb D  Gm Cm Eb D  Gm F Eb D  Gm Cm Eb D  D D Eb D  Gm Cm Eb D  D Eb Cm D'.split()
PROG = [(i + 1, 4, ch(V[n])) for i, n in enumerate(ORDER) if i != 19] + [(20, 2, ch(V['Cm'])), (20, 2, ch(V['D']), 2)]      # bar 20: the cadence tone Eb sits on Cm

LEAD = """-:4 | -:4 | -:2 A3:.5:< D4:.5 Eb4:.5 F#4:.5 | F#4:.5:w Eb4:.5 D4:2:kd -:1 |
  A4:1.5:dv C5:.5 D5:1:s C5:.5 A4:.5 | Bb4:.5:> A4:.5 G4:.5 F#4:.5 G4:.5 A4:1.5:m | G4:1:d Bb4:.5 A4:.5 G4:.5 F#4:.5 Eb4:1:n | F#4:.5:w Eb4:.5 D4:3:kd |
  D4:.5 G4:.5 G4:.5 A4:.5 Bb4:1:g A4:.5 G4:.5 | C5:1:s Bb4:.5 A4:.5 G4:1:m Eb4:1 | G4:.5 F#4:.5 G4:.5 Bb4:.5 A4:.5 G4:.5 F#4:.5 Eb4:.5 | F#4:.5:T Eb4:.5 D4:2:kd -:1 |
  D5:1.5:ds Eb5:.5 D5:.5 C5:.5 Bb4:.5 D5:.5 | C5:1.5:m D5:.5 C5:.5 Bb4:.5 A4:1:v | Bb4:1:d C5:.5 Bb4:.5 A4:.5 G4:.5 Bb4:1:g | A4:1:v G4:.5 F#4:.5 A4:2:kd |
  G5:1.5:ds F5:.5 Eb5:.5 D5:.5 F5:.5 D5:.5 | Eb5:1:m D5:.5 C5:.5 D5:.5 C5:.5 Bb4:.5 C5:.5 | G4:.5:> A4:.5 Bb4:.5 C5:.5 Bb4:.5 A4:.5 G4:.5 F#4:.5 | G4:.5 F#4:.5 Eb4:1:T D4:2:kd |
  A4:1:d A4:.5 C5:.5 D5:.5:> Eb5:.5 D5:.5 C5:.5 | Bb4:.5 A4:.5 G4:.5 F#4:.5 G4:.5 A4:1.5:m | G4:.5:d A4:.5 Bb4:.5 A4:.5 G4:.5 F#4:.5 G4:.5 Eb4:.5 | F#4:.5:w Eb4:.5 D4:2:kd D4:.5 F#4:.5 |
  G4:1:d Bb4:.5 D5:.5 G5:1:s F5:.5 D5:.5 | Eb5:1:m C5:.5 D5:.5 Eb5:.5 D5:.5 C5:.5 Bb4:.5 | Bb4:.5:> A4:.5 G4:.5 Bb4:.5 A4:.5 G4:.5 F#4:.5 Eb4:.5 | F#4:.5:T Eb4:.5 D4:3:kd |
  D4:.5:d> Eb4:.5 F#4:.5 G4:.5 A4:1:m G4:.5 F#4:.5 | G4:.5:> F#4:.5 Eb4:.5 F#4:.5 G4:1:m Bb4:1:g | C5:.5:> Bb4:.5 A4:.5 G4:.5 F#4:.5 G4:.5 Eb4:1:n | F#4:.5:w Eb4:.5 D4:1:kd -:2"""

NEY = """A4:3:s Bb4:1:_ | A4:3:v -:1 | -:4 | -:4 | """ + "-:4 | " * 16 + """-:4 | -:2 D5:1:s Eb5:1:_ | D5:3:v C5:1:_ | A4:3:v -:1 | -:1 Bb4:1:s D5:2:v | C5:2:g G4:2:v | G4:1 A4:1:_ Bb4:2:_v | A4:3:mv -:1 |
  -:4 | -:4 | -:4 | -:2 D5:1:s C5:1:_"""

SUB = {'D5': 'D2:2.75 A1:.25:. D2:1', 'D': 'D2:1.5 D2:.5:. D2:1 A1:1', 'D2': 'D2:1.5 D2:.5:. D2:1 C2:.5 D2:.5', 'Eb': 'Eb2:1.5 Eb2:.5:. Eb2:1 Bb1:1', 'Gm': 'G1:1.5 G1:.5:. G1:1 Bb1:.5 G1:.5', 'Cm': 'C2:1.5 C2:.5:. C2:1 G1:1', 'F': 'F1:1.5 F1:.5:. F1:1 A1:.5 F1:.5'}

DUM, TEK = 'X.......X.......', '..x...x.....x...'                    # düyek: düm te-ek tek düm tek
FULLK = ['....4.g..g4...4g', '....4g...g.4..44', '.g..4...3g4...g4', '...g4g...g4.44gg']


def build():
    s = Song('kapadokya', 102, 4, 32, key='D Hicaz', title='Balon Şafağı'); s.sections = [(1, 'intro'), (5, 'A'), (13, 'meyan'), (21, "A'"), (29, 'outro')]; R = range(1, 33); s.arr = s.auto((1, -3), (4.8, -2), (5, -.5), (12.9, -.5), (13, .7), (21, 1), (28.9, 1), (29, -.5), (32.5, -1.5), (33, -3))
    # ---- stem a
    p = s.channel('pad', 'a', -24.5, rev=-8, eq=[('hp', 115), ('peak', 420, .9, -2)], duck=.12)
    chords(s, p, PROG, lambda ms, d, v, r: pad(ms, d, a=.7, rel=1.5, cut=1000, open_=1.1, voices=5, cents=12, r=r, air=.03), over=.12)
    st = s.channel('strings', 'a', -27, rev=-7, eq=[('hp', 300), ('peak', 1200, .8, 1.5)], pan=-.1, duck=.08)       # long upper voice, an ensemble of bowed saws
    TOP = {5: 'A4', 6: 'A4', 7: 'Bb4', 8: 'A4', 9: 'Bb4', 10: 'G4', 11: 'G4', 12: 'F#4', 13: 'D5', 14: 'C5', 15: 'Bb4', 16: 'A4', 17: 'D5', 18: 'C5', 19: 'Bb4', 20: 'A4', 21: 'D5', 22: 'D5', 23: 'Bb4', 24: 'A4', 25: 'D5', 26: 'C5', 27: 'Bb4', 28: 'A4', 29: 'A4', 30: 'G4', 31: 'G4', 32: 'F#4', 1: 'D4', 2: 'F#4', 3: 'G4', 4: 'F#4'}
    chords(s, st, [(b, 4, [note(n), note(n) - 12]) for b, n in TOP.items()], lambda ms, d, v, r: pad(ms, d, a=.35, rel=.8, cut=2300, open_=.35, voices=7, cents=17, r=r, air=0, lfo=.05), over=.05)
    sb = s.channel('sub', 'a', -23.5, eq=[('hp', 26), ('lp', 520)], human=(2, .04), duck=.22, fx=lambda x: stereo(drive(x.mean(0) * 1.4142, 1.6, .1, k=2)) * .7)
    seq = []
    for i, n in enumerate(ORDER): seq += mel('C2:1.5 C2:.5:. D2:1 A1:1' if i == 19 else SUB['D2' if n == 'D' and i % 4 == 1 else n], 4, i * 4)
    bass_part(s, sb, seq, lambda m, d, v, r, g: sub(m, d, v, a=.004, rel=.05, harm=.6, drop=.35), legato=.92)
    ud = s.channel('ud', 'a', -26.5, rev=-13, dly=(.75, .3, -17), pan=.3, eq=[('hp', 110), ('peak', 1800, .8, 2)], human=(5, .10), fx=body_fx('nylon'))
    arp(s, ud, PROG, [0, None, 1, 2, 0, 3, 2, None], lambda m, d, v, r: nylon(m, d * 1.5, v, r), step=.5, vel=.6, acc=[1.2, .8, .95, .8, 1.1, .85, .9, .8], spread=.25)
    da = s.channel('darbuka a', 'a', -28.5, rev=-14, room=-8, pan=-.12, eq=[('hp', 70), ('peak', 2500, .8, 1)], human=(4, .08))
    hits(s, da, R, [DUM.replace('X', 'x')], lambda v, r: darbuka('dum', v, r), key='d'); hits(s, da, R, [TEK], lambda v, r: darbuka('tek', v, r), key='t', vel=.75); hits(s, da, R, ['....2.g..g2...2.', '.....g...g..g..2'], lambda v, r: darbuka('ka', v, r), key='k')
    rq = s.channel('riq', 'a', -36, rev=-16, room=-12, pan=.45, human=(4, .12)); hits(s, rq, R, ['5.3.6.3.5.3.6.35', '5.336.3.5.3.6.3.'], lambda v, r: tamb(v, r, .18))
    # ---- stem b
    k = s.channel('kick', 'b', -23.5, eq=[('hp', 32), ('peak', 55, 1, 1.5)], room=-24, human=(1.5, .04), clip=2)
    KP = {**{b: 'X.......X.......' for b in range(5, 13)}, **{b: 'X.....o.X.......' if b % 2 else 'X.....o.X..o....' for b in range(13, 21)}, **{b: 'X...X...X...X...' for b in range(21, 29)}, 28: 'X...X...X.......', 29: 'X.....o.X.......', 30: 'X.....o.X..o....', 31: 'X.....o.X.......', 32: 'X...............', 1: 'X...............', 3: 'X...............'}
    hits(s, k, R, KP, lambda v, r: kick('house', v, r), kick=True)
    db = s.channel('darbuka b', 'b', -22.5, rev=-15, room=-7, pan=.1, eq=[('hp', 75), ('peak', 3200, .8, 2)], human=(3.5, .08), clip=2); full = [b for b in R if b > 4]
    hits(s, db, full, [DUM], lambda v, r: darbuka('dum', v, r, 1.06), key='d', vel=.8); hits(s, db, full, [TEK, TEK, TEK, '..x...x...x.x...'], lambda v, r: darbuka('tek', v, r, 1.06), key='t'); hits(s, db, full, FULLK, lambda v, r: darbuka('ka', v, r, 1.06), key='k')
    hits(s, db, [8, 12, 16, 20, 24, 28], ['.............7.8'], lambda v, r: darbuka('pa', v, r), key='p')
    for b, pat in {4: [(3, .5), (3.25, .6), (3.5, .7), (3.625, .6), (3.75, .9)], 12: [(3 + i / 8, .45 + .06 * i) for i in range(8)], 20: [(2 + i / 6, .4 + .05 * i) for i in range(12)], 28: [(3 + i / 8, .45 + .06 * i) for i in range(8)], 32: [(2, .8), (2.25, .6), (2.5, .8), (2.75, .6)] + [(3 + i / 8, .5 + .06 * i) for i in range(8)]}.items():
        for i, (t, v) in enumerate(pat): db.put(s.bar(b, t), darbuka('tek' if i % 2 == 0 else 'ka', v, db.r, 1.06), p=.35 * math.sin(i))
    cl = s.channel('clap', 'b', -30, rev=-14, room=-8, human=(4, .08)); hits(s, cl, [*range(13, 21), *range(21, 29)], ['....x.......x...', '....x.......x..4'], lambda v, r: clap(v, r))
    sh = s.channel('shaker', 'b', -35, pan=-.4, room=-14, human=(3, .12)); hits(s, sh, range(13, 29), ['6.3.7.3.6.3.7.33'], lambda v, r: shaker(v, r, back=r.random() < .4))
    dv = s.channel('boom', 'b', -28, rev=-10, eq=[('hp', 30)], human=(1, .05), clip=2)
    for b in (1, 3, 5, 9, 13, 17, 21, 25, 29): dv.put(s.bar(b), davul('dum', .9 if b % 8 == 5 else .7, dv.r))
    cy = s.channel('cymbal', 'b', -33, rev=-9)
    for b in (5, 13, 21, 29): x = reverse(crash(.55, cy.r, 1.9, 1.15)); cy.put(0, x, .8, sec=s.bar(b) * s.spb - x.shape[1] / SR); cy.put(s.bar(b), crash(.6, cy.r, 2.4, 1.15), p=.25)
    lead = s.channel('saz', 'b', -18.3, rev=-11, dly=(.75, .36, -14), eq=[('hp', 130), ('peak', 420, 1, -1.5), ('peak', 3200, .8, 1.5)], human=(5, .06), fx=body_fx('saz'))
    saz_part(s, lead, mel(LEAD, 4), drone=lambda t: ch('D3 A3 D4'), vel=.76)
    ny = s.channel('ney', 'b', -23.5, rev=-5, dly=(1, .4, -15), pan=-.25, eq=[('hp', 280)]); s.lay_line(ny, ney, line_notes(mel(NEY, 4), .7))
    return s


MIX = dict(hall=lambda s: make_ir((2.8, 2.5, 1.2), pre=.028, seed='valley', early=14), glue=(-20, 1.8, .025, .2))
