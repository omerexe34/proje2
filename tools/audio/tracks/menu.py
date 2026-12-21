"""menu: "Yayla Kahvesi". 84 BPM, D minor / F major, 24 bars. Bağlama over tine piano, pads and a laid-back kit."""
from parts import *
from mix import Song, body_fx

V = {'Dm9': 'F3 A3 C4 E4', 'Dm7': 'F3 A3 C4 D4', 'Bbmaj9': 'D3 F3 A3 C4 D4', 'F/A': 'F3 A3 C4 E4 G4', 'Csus': 'G3 A3 C4 D4 F4', 'Fmaj9': 'F3 A3 C4 E4 G4', 'F69': 'F3 A3 C4 D4 G4', 'C/E': 'E3 G3 C4 D4 G4',
     'Gm9': 'F3 Bb3 D4 G4', 'C9sus': 'F3 Bb3 C4 D4 G4', 'C9': 'E3 Bb3 C4 D4 G4', 'Am7': 'G3 A3 C4 E4 G4', 'A7': 'G3 C#4 E4 G4 A4'}
PROG = [(1, 4, 'Dm9'), (2, 4, 'Bbmaj9'), (3, 4, 'F/A'), (4, 4, 'Csus'),
        (5, 4, 'Dm9'), (6, 4, 'Bbmaj9'), (7, 4, 'F69'), (8, 4, 'C/E'), (9, 4, 'Dm9'), (10, 4, 'Bbmaj9'), (11, 4, 'Gm9'), (12, 2, 'C9sus'), (12, 2, 'C9', 2),
        (13, 4, 'F69'), (14, 4, 'C/E'), (15, 4, 'Dm7'), (16, 4, 'Bbmaj9'), (17, 4, 'Gm9'), (18, 4, 'Am7'), (19, 4, 'Bbmaj9'), (20, 2, 'C9sus'), (20, 2, 'A7', 2),
        (21, 4, 'Dm9'), (22, 4, 'Bbmaj9'), (23, 4, 'Gm9'), (24, 4, 'C9sus')]
PROG = [(b, d, ch(V[n]), *o) for b, d, n, *o in PROG]

LEAD = """A4:1.5:d C5:.5 D5:1:s C5:.5 A4:.5 | G4:.5 A4:.5:h F4:2:v -:.5 D4:.5:< | F4:.5 G4:.5 A4:1:n C5:1:s A4:.5 G4:.5 | G4:2.5:mv -:.5 C4:.5:< D4:.5 |
  A4:1:d A4:.5 C5:.5 D5:1:s E5:.5 F5:.5 | D5:1.5:m C5:.5 A4:1 Bb4:.5 A4:.5 | G4:1:d A4:.5 Bb4:.5 A4:.5:w G4:.5 F4:1 | G4:1.5:v F4:.5 E4:1:n -:.5 C5:.5 |
  F5:1.5:ds E5:.5 C5:1 A4:.5 C5:.5 | D5:1:g E5:.5 D5:.5 C5:.5 G4:1.5:v | F5:1.5:s E5:.5 D5:1:m C5:.5 D5:.5 | C5:.5:w A4:2.5:v -:.5 A4:.5:< |
  Bb4:1:d D5:1:s F5:1:s E5:.5 D5:.5 | E5:1.5:n D5:.5 C5:1 A4:1 | D5:1:d C5:.5 D5:.5 F5:1:s G5:.5 F5:.5 | G5:.5 F5:.5:w D5:1 E5:1:n C#5:.5 A4:.5 |
  D5:1.5:dk C5:.5 A4:1:v G4:.5 A4:.5 | F4:3:v -:1 | -:1 D4:.5:< F4:.5 G4:.5 A4:.5 Bb4:.5 A4:.5:w | G4:2.5:mv -:1.5"""

BASS = """D2:1.5 D2:.5 A1:1 C2:1 | Bb1:1.5 Bb1:.5 F2:1 Bb1:1 | A1:2 F2:1 A1:1 | C2:2 G1:1 C2:1 |
  D2:1.5 D2:.5 A1:1 C2:1 | Bb1:1.5 Bb1:.5 F2:1 G2:.5 Bb1:.5 | F2:1.5 F2:.5 C2:1 A1:1 | E2:1.5 E2:.5 C2:1 E2:1 |
  D2:1.5 D2:.5 F2:1 A1:1 | Bb1:1.5 Bb1:.5 D2:1 F2:1 | G2:1.5 G2:.5 D2:1 Bb1:1 | C2:1.5 C2:.5 C2:1 G1:.5 C2:.5 |
  F2:1.5 F2:.5 A1:1 C2:1 | E2:1.5 E2:.5 G1:1 C2:1 | D2:1.5 D2:.5 A1:1 D2:.5 C2:.5 | Bb1:1.5 Bb1:.5 F2:1 Bb1:1 |
  G1:1.5 G1:.5 D2:1 G2:1 | A1:1.5 A1:.5 E2:1 A1:1 | Bb1:1.5 Bb1:.5 F2:1 D2:1 | C2:1.5 C2:.5 A1:1 C#2:1 |
  D2:1.5 D2:.5 A1:1 C2:1 | Bb1:2 F2:1 Bb1:1 | G1:2 D2:1 G2:1 | C2:2 G1:1 C2:1"""

NEY = """-:4 | -:4 | -:2 C5:.5 D5:.5:_ E5:1:_ | D5:3:v -:1 | """ + "-:4 | " * 17 + "-:1 A4:1:s C5:1:_ D5:1:_ | D5:2.5:mv C5:.5:_ Bb4:1:_ | C5:3:v -:1"


def build():
    s = Song('menu', 84, 4, 24, swing=.14, key='D minor', title='Yayla Kahvesi'); all_ = range(1, 25); s.arr = s.auto((1, -2.5), (4.5, -1.5), (5, 0), (13, .8), (20.5, .8), (21, 0), (23, -1), (25, -2.5))
    s.sections = [(1, 'intro'), (5, 'A'), (13, 'B'), (21, 'coda')]
    # ---- stem a
    pads = s.channel('pad', 'a', -25.5, rev=-9, eq=[('hp', 170), ('peak', 320, .9, -2.5)], duck=.10)
    chords(s, pads, PROG, lambda ms, d, v, r: pad(ms, d, a=.9, rel=1.8, cut=1150, open_=.5, voices=5, cents=11, r=r, air=.012), over=.15)
    ep = s.channel('epiano', 'a', -23.5, rev=-14, dly=(.75, .3, -20), eq=[('hp', 130), ('peak', 350, 1, -2), ('hs', 4500, .7, 2)], human=(7, .10), fx=lambda x: chorus(x, .7, .0016, mix=.35, L=s.L))
    P = [[(0, 1.4, .62), (1.5, .9, .40), (2.75, 1.2, .50)], [(0, 2.4, .60), (2.5, .5, .36), (3.25, .7, .44)], [(0, 1.4, .62), (1.5, 1.2, .42), (3, .45, .36), (3.5, .5, .42)], [(0, 1.9, .58), (2, 1.9, .46)]]
    comp(s, ep, PROG, P, lambda m, d, v, r: epiano(m, d, v, r), roll=.014)
    ny = s.channel('nylon', 'a', -26.0, rev=-12, dly=(.75, .35, -16), pan=.25, eq=[('hp', 150), ('peak', 2600, .8, 2)], human=(6, .12), fx=body_fx('nylon'))
    top = [(b, d, [m + 12 for m in ms[1:]], *o) for b, d, ms, *o in PROG]
    arp(s, ny, [q for q in top if q[0] < 5 or q[0] >= 13], [0, 2, 1, 3, 2, 1, 3, 2], lambda m, d, v, r: nylon(m, d * 1.8, v, r), step=.5, vel=.55, acc=[1.15, .8, .95, .8, 1.05, .8, .95, .85], spread=.35)
    arp(s, ny, [q for q in top if 5 <= q[0] < 13], [None, None, 0, 2, None, 3, 2, 1], lambda m, d, v, r: nylon(m, d * 1.8, v, r), step=.5, vel=.46, spread=.35)
    bs = s.channel('bass', 'a', -21.5, eq=[('hp', 32), ('peak', 240, .8, -2), ('lp', 2600)], fx=lambda x: circ_conv(np.tile(x.mean(0), (2, 1)), body('bass')), comp=dict(thresh=-22, ratio=3, att=.012, rel=.14), human=(5, .06), lay=6, duck=.12)
    bass_part(s, bs, mel(BASS, 4), lambda m, d, v, r, g: pick_bass(m, d, v, r, finger=True))
    sh = s.channel('shaker', 'a', -36, rev=-20, room=-12, pan=-.35, human=(4, .14))
    hits(s, sh, all_, ['5.3.7.3.5.3.7.35', '5.3.7.3.5.357.3.'], lambda v, r: shaker(v, r, back=r.random() < .5))
    fr = s.channel('bendir', 'a', -29, rev=-15, room=-10, pan=.12, eq=[('hp', 60), ('lp', 5200)], human=(5, .10))
    hits(s, fr, all_, ['x.......o.......', 'x.....o.........', 'x.......o.....4.'], lambda v, r: darbuka('dum', v, r, .84), key='d')
    hits(s, fr, all_, ['....4..2....5.2.', '....4....2..5...'], lambda v, r: darbuka('ka', v, r, .9), key='k')
    bl = s.channel('celesta', 'a', -35, rev=-5, dly=(1.5, .5, -8), human=(5, .1), eq=[('hp', 700)])
    for b, n in ((1, 'A5 E6'), (3, 'G5 C6'), (5, 'A5 F6'), (9, 'C6 E6'), (13, 'C6 G6'), (15, 'A5 F6'), (17, 'D6 F6'), (19, 'C6 D6'), (21, 'E6 A6'), (23, 'D6 A6')):
        for i, m in enumerate(ch(n)): bl.put(s.bar(b, i * .75), bell(m, 2.5, .6 - .15 * i, 'celesta', bl.r), p=.5 - i); bl.note(s.bar(b, i * .75), 1, m, .5, 'chord')
    # ---- stem b
    kk = s.channel('kick', 'b', -25.5, eq=[('hp', 34)], room=-20, human=(2, .05))
    KP = {b: 'X......x..x.....' if b % 2 else 'X......x.x....4.' for b in range(5, 25)}; KP.update({1: 'X...............', 2: 'X.........x.....', 3: 'X.........x.....', 4: 'X.........x...x.', 24: 'X.........x.....'})
    hits(s, kk, all_, KP, lambda v, r: kick('soft', v, r), kick=True)
    sn = s.channel('snare', 'b', -26, room=-7, rev=-15, human=(3, .07), lay=9)
    SP = {b: '....X..2.2..X...' if b % 4 else '....X..2.2..X.2o' for b in range(5, 25)}; SP.update({12: '....X..2..o.x.oX', 20: '....X..2.2o.X.xX', 24: '....X.......o...', 4: '............o.gx'})
    hits(s, sn, all_, SP, lambda v, r: pad_sum([(0, snare('soft', v, r)), (60, rim(v * .8, r))]), layers=(.25, .55, .85, 1.0))
    ht = s.channel('hats', 'b', -34, pan=.28, room=-14, human=(3, .12))
    hits(s, ht, range(3, 25), ['6.4.7.4.6.4.7.42', '6.4.7.426.4.7.4.'], lambda v, r: hat('tight' if v < .5 else 'closed', v, r))
    hits(s, ht, [8, 12, 16, 20, 24], ['..............6.'], lambda v, r: hat('half', v, r), key='o')
    lead = s.channel('saz', 'b', -18.8, rev=-12, dly=(.75, .36, -14), eq=[('hp', 130), ('peak', 420, 1, -1.5), ('peak', 3000, .8, 1.5)], human=(6, .06), fx=body_fx('saz'), lay=4)
    saz_part(s, lead, mel(LEAD, 4, s.bar(5)), drone=lambda t: ch('D3 A3 D4'), vel=.72)
    ny2 = s.channel('ney', 'b', -25.5, rev=-6, dly=(1, .35, -16), pan=-.22, eq=[('hp', 260)])
    s.lay_line(ny2, ney, line_notes(mel(NEY, 4), .66))
    cr = s.channel('cymbal', 'b', -34, rev=-10, eq=[('hp', 500)])
    for b in (5, 13, 21): cr.put(s.bar(b), crash(.45, cr.r, 2.4, 1.1), p=.3)
    for b in (13,): x = reverse(crash(.5, cr.r, 1.6)); cr.put(0, x, .6, sec=s.bar(b) * s.spb - x.shape[1] / SR)
    return s


META = dict(bFloor=.9)                    # the menu always plays the full arrangement
MIX = dict(hall=lambda s: make_ir((2.4, 2.2, 1.1), pre=.022, seed='menu', early=12), glue=(-20, 1.7, .03, .25))
