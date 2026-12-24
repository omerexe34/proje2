"""The six helmets in numbers, and their paint. Millimetres, game axes, right half. gear_head_shape.py turns the numbers into fields, gear_head_make.py the fields into finished items.

  H = load('yaris')     → H.shell(x, y, z), H.peak … (numba, scalar), H.HOLES, H.paint(X, N, part, k)

HOLES: (view, outline, kind, frame width, frame depth, frame lean[, part]); view: side round rear front top (see `look` in gear_head_shape.py), kind: 1 = channel with a mesh in the depth, 2 = right through; part 1 = in the loose bar.
PANELS: (view, outline, depth (below zero: raised), lean, outer radius, inner radius[, 1 = bars of KEEL stay]).
Curves over the arc a around the head: 0 = middle of the back, 212 = side, 424 = front.
"""
from types import SimpleNamespace
import gear_head_field as field
from gear_head_field import *

VIEW = dict(side=0, round=1, rear=2, front=3, top=4)
FIELDS = ('shell', 'bar', 'peak', 'foam', 'duct', 'tray', 'trim')
NONE = [(9000, 9000), (9001, 9000), (9001, 9001)]

YARIS = dict(KIND=0, CHIN=1, RX=142.0, RY=127.0, RZ=124.0, SLANT=142.5, NAPE=123.5, DEEP=2.6, TAIL=8.0, TAILX=106.0, NOTCH=11.0, FIN=3.4, DIP=0.0, PARTS=('shell', 'peak', 'foam', 'duct', 'tray', 'trim'), TRIS=dict(shell=5700, peak=1900, foam=850, duct=140, tray=300, trim=560),
    PORT=[(47, 21, 13), (122, 53, 26), (340, 88), (340, 10), (152, -45, 3), (116, -55, 14), (47, -30, 15)], BOTTOM=[(-160, -84), (-125, -84), (-95, -82.5), (-62, -84), (-25, -89), (12, -97), (50, -108.5), (88, -121), (125, -134.5), (150, -143), (175, -147), (200, -148)],
    BELT=[(0, 2), (40, 1.2), (80, -2.5), (130, -9), (180, -17), (212, -23.5), (250, -34), (293, -49.5), (334, -67.5), (376, -86), (402, -94.5), (424, -96)], OVER=[(0, 48), (45, 47), (90, 43), (140, 35.5), (190, 27.5), (230, 23), (424, 20)],
    LOW=[(180, -76), (212, -80), (250, -90), (293, -104), (334, -117), (376, -128), (424, -134)], TOPJAW=[(-40, 30), (0, 16), (40, 0), (75, -20), (110, -36), (150, -44), (186, -62)], BAND=[(-125, 34), (-108, 37), (-60, 46), (0, 52), (40, 53)], KEEL=[(0, 9.5, 0)],
    HOLES=[('round', [(45, 59, 4), (114, 95, 4), (129, 92.6, 3), (66, 56, 4)], 1, 7.5, 4.6, .8), ('rear', [(28, 73, 4), (39, 109, 4), (-39, 109, 4), (-28, 73, 4)], 1, 6.0, 3.6, .7), ('round', [(18, -18, 4), (38, -18, 5), (55, -20.5, 3), (55, -47.5, 3), (52, -47, 5), (18, -46, 4)], 1, 0, 0, 0),
           ('side', [(56, 80, 4), (88, 82, 4), (103, 68, 5), (70, 62, 5)], 1, 3.5, 2.6, .9), ('side', [(0, -39, 3.5), (13, -39, 5), (78, -69, 4), (74, -75.5, 4), (46, -83.5, 6), (17, -73, 7)], 1, 0, 0, 0), ('side', [(83, -92.5, 3), (106, -80.5, 4), (122, -85.5, 4), (129, -103, 5), (120, -109, 4)], 2, 0, 0, 0),
           ('front', [(7, -68, 3.5), (30, -68, 5), (50, -77.5, 5), (43, -91, 5), (7, -98, 3.5)], 2, 0, 0, 0), ('round', [(76, 54.7, 4), (138, 91, 3), (151, 89, 4), (95, 52, 5)], 1, 7.5, 4.6, .8), ('round', [(63, -21.7, 3), (90, -26, 6), (111, -40, 5), (96, -50.5, 7), (63, -48, 3)], 1, 0, 0, 0)],          # the last two: outer halves of the vents behind the bars (at the end, since VANE names a vent by its number)
    PANELS=[('round', [(-30, -11), (30, -11, 4), (94, -19, 8), (130, -39, 8), (108, -59, 10), (52, -55.5, 12), (-30, -55.5)], 8.5, .32, 1.8, 2.4, 1), ('side', [(-14, -34, 3), (6, -80, 4), (30, -88, 10), (138, -125, 5), (128, -89, 4), (60, -62, 30)], 6.0, .4, 1.8, 2.4), ('front', [(-30, -61), (36, -61, 7), (60, -74, 8), (50, -98, 8), (0, -108, 6), (-30, -106)], 3.4, .8, 1.8, 2.4)],
    VANE=[(1, 9.5, .10, 5.0, 1.3, 74), (1, 27, .28, 5.0, 1.3, 74)], PADQ=[(24, -20, 8), (52, -48, 10), (50, -84, 12), (8, -92, 14), (-34, -82, 16), (-42, -46, 16), (-14, -16, 12)],
    MID=[(20, 27), (40, 26), (120, 22.5), (215, 14)], ROOF=[(0, 137.5), (30, 138), (60, 136.5), (110, 133.8), (160, 133), (215, 136)], FLANK=[(0, 77), (20, 76.5), (100, 74), (160, 67), (215, 52)], SLOPE=[(60, .66), (180, .34)], SINK=3.4, SPAN=214.0, SPINE=1.0, RIB=0.0,
    PLAN=[(-60, 124), (20, 120, 30), (60, 108, 40), (100, 95, 60), (154, 79, 60), (194, 63, 30), (211, 43, 16), (216, 0, 60), (211, -43, 16), (-60, -43)], SIDE=[(33, 170), (33, 126, 5), (-9, 74, 9), (1, 57, 10), (20, 49.5, 12), (37, 53.5, 14), (66, 73, 24), (99, 85, 34), (153, 97, 26), (190, 106, 16), (222, 116), (226, 170)],
    SLOT=[(112, 34, 4), (121, 49, 4), (165, 44.5, 4), (161, 32, 4)], WIN=[(29, 80, 2.5), (37, 94, 2.5), (74, 94, 2.5), (78, 90, 2.5), (49, 73.5, 3.5)], NICHE=[(8, 74, 3), (21, 98, 3), (83, 98, 3), (87, 91, 3), (44, 67, 3)], PIVOT=(19.5, 65.5),
    FOLD=[(0, 0), (1, 0)], SPLIT=[(0, 0), (1, 0)], CHEEK=NONE, OUT=NONE, BADGE=(-33, 8.5), SNAP=(13, -15), STRAP=(6, 0.0), LINE=[(0, 25), (45, 24.2), (90, 20.4), (140, 13.6), (190, 5.4), (230, .5), (268, -2.5), (296, -1)], WEAVE=False, GLOSS=.24)

YARIS.update(RIBH=0.0, RIBZ=[(-100, 0), (100, 0)], RIB2=[(-100, 0), (100, 0)], RIBW=8.0, SHELF=0.0)

# the expensive one: long tail over a tall exhaust, sunken carbon strip along the crown, twin raked ducts, diffuser of two slats below, three louvres in the cheek
KARBON = {**YARIS, **dict(RX=143.0, SLANT=142.0, TAIL=9.5, TAILX=113.0, NOTCH=14.0, FIN=4.6, DIP=5.0, BAND=[(-125, 35), (-108, 38), (-60, 46), (0, 50), (40, 50)],
    HOLES=[('round', [(47, 57, 3.5), (118, 95, 3.5), (137, 92, 3), (72, 54, 4)], 1, 5.5, 4.0, .7), ('round', [(85, 52.5, 3.5), (147, 84, 3.5), (162, 77, 3), (111, 47.5, 4)], 1, 5.5, 4.0, .7), ('rear', [(27, 70, 4), (38, 112, 4), (-38, 112, 4), (-27, 70, 4)], 1, 6.0, 3.8, .7),
           ('round', [(14, -14, 3.5), (74, -20.5, 4), (103, -30.5, 3), (98, -34.5, 3), (14, -27.5, 3.5)], 1, 0, 0, 0), ('round', [(14, -34.5, 3.5), (94, -41, 3), (76, -52, 6), (14, -48, 4)], 1, 0, 0, 0), ('side', [(56, 81, 4), (90, 82, 4), (105, 67, 4), (69, 61, 4)], 1, 3.5, 2.6, .9),
           *(('side', [(a, s0, 3), (a + 18, s0 - 8, 3), (a + 31, s0 - 41, 3), (a + 13, s0 - 35, 3)], 1, 0, 0, 0) for a, s0 in ((1, -39), (28, -51), (55, -63))), ('side', [(84, -78, 3), (111, -88, 4), (124, -108, 4), (104, -108, 3)], 2, 0, 0, 0), ('front', [(6.5, -68, 3), (32, -68, 4), (51, -78, 4), (41, -96, 5), (6.5, -103, 3)], 2, 0, 0, 0)],
    PANELS=[('round', [(-30, -8), (30, -8, 4), (96, -17, 8), (134, -36, 8), (108, -60, 10), (52, -57, 12), (-30, -57)], 8.5, .32, 1.8, 2.4, 1), ('side', [(-20, -31, 3), (0, -80, 4), (22, -90, 10), (140, -127, 5), (130, -88, 4), (60, -61, 30)], 6.4, .35, 1.8, 2.4), ('front', [(-30, -61), (36, -61, 7), (60, -74, 8), (48, -103, 8), (0, -112, 6), (-30, -110)], 3.4, .8, 1.8, 2.4)],
    VANE=[(2, 0, 0, 5.0, 1.4, 74), (2, 18, .20, 5.0, 1.3, 74)], PLAN=[(-60, 124), (20, 120, 30), (60, 108, 40), (100, 96, 60), (156, 80, 60), (196, 66, 30), (217, 49, 10), (212, 26, 12), (204, 0, 60), (212, -26, 12), (-60, -26)], ROOF=[(0, 139), (30, 140), (60, 139), (110, 138), (160, 139), (216, 143)], MID=[(20, 21), (40, 20), (120, 18), (208, 14)], SINK=3.4,
    SIDE=[(33, 170), (33, 126, 5), (-10, 78, 7), (1, 57, 10), (20, 49.5, 12), (37, 53, 14), (66, 74, 24), (100, 88, 34), (156, 101, 26), (226, 122), (228, 170)], SLOT=[(116, 36, 4), (126, 54, 4), (152, 50, 4), (144, 33, 4)], SLOPE=[(70, .70), (170, .38)], WEAVE=True, BADGE=(-33, 8.0), GLOSS=.20)}

# light full face: rows of raked vents between sharp ribs, slender chin bar with long windows, short peak
HAFIF = {**YARIS, **dict(RX=139.0, RY=124.5, RZ=121.5, SLANT=139.0, TAIL=0.0, RIBH=3.4, RIBZ=[(-112, 31), (-40, 35), (40, 33), (100, 27)], TRIS=dict(shell=6200, peak=1500, foam=1000, duct=0, tray=240, trim=560), PARTS=('shell', 'peak', 'foam', 'tray', 'trim'), VANE=None, KEEL=[(0, 8.5, 0)],
    HOLES=[('top', [(84, 9, 5), (12, 9.5, 5), (0, 26, 6), (72, 23.5, 5)], 1, 4.0, 2.6, .8), ('top', [(-9, 9.5, 5), (-86, 9, 5), (-93, 23, 5), (-23, 26.5, 6)], 1, 4.0, 2.6, .8), ('side', [(72, 88, 4), (8, 109, 5), (-13, 88, 5), (52, 70.5, 4)], 1, 4.0, 2.8, .8), ('side', [(-14, 109, 5), (-70, 98, 5), (-91, 71, 5), (-38, 87, 5)], 1, 4.0, 2.8, .8), ('side', [(-2, 74, 5), (-60, 71, 5), (-74, 49, 5), (-24, 52, 5)], 1, 4.0, 2.8, .8),
           ('round', [(10, 90, 4), (40, 93, 4), (62, 60.5, 5), (10, 57, 4)], 1, 4.5, 3.0, .8), ('round', [(14, -14, 4), (47, -15.3, 4), (47, -50, 5), (14, -48, 4)], 1, 0, 0, 0), ('round', [(55.5, -16.6, 3), (98, -29, 5), (92, -45, 6), (56, -51, 5)], 1, 0, 0, 0),
           ('side', [(-1, -40, 4), (14, -39, 5), (62, -61, 3), (44, -80, 4), (18, -71, 6)], 1, 0, 0, 0), ('side', [(74, -67, 3), (114, -85, 4), (123, -101, 4), (108, -106, 4), (58, -86, 3)], 2, 0, 0, 0), ('front', [(6.5, -68, 3), (32, -68, 4), (51, -78, 4), (42, -89, 4), (6.5, -96, 3)], 2, 0, 0, 0)],
    PANELS=[('round', [(-30, -8), (28, -8, 4), (92, -17, 8), (124, -36, 8), (104, -57, 10), (52, -57, 12), (-30, -57)], 7.5, .34, 1.8, 2.4, 1), ('side', [(-19, -31, 3), (4, -77, 4), (24, -86, 8), (138, -122, 5), (126, -86, 4), (60, -59, 30)], 5.0, .4, 1.8, 2.4), ('front', [(-30, -61), (36, -61, 7), (60, -74, 8), (50, -96, 8), (0, -106, 6), (-30, -104)], 3.2, .8, 1.8, 2.4)],
    PLAN=[(-60, 120), (20, 116, 30), (60, 102, 40), (100, 89, 60), (138, 76, 30), (163, 54, 18), (170, 0, 60), (163, -54, 18), (-60, -54)], SIDE=[(58, 170), (52, 110, 8), (18, 78, 9), (8, 60, 10), (24, 48.5, 12), (38, 54, 14), (66, 70, 24), (99, 79, 34), (140, 88), (184, 97), (184, 170)], SLOPE=[(60, .66), (150, .40)], SLOT=NONE, WIN=NONE, NICHE=NONE, FLANK=[(20, 74), (100, 70), (170, 60)], ROOF=[(30, 134), (60, 131), (110, 125), (170, 120)], MID=[(40, 24), (165, 12)], SINK=2.6, SPAN=168.0,
    PIVOT=(22, 61.5), SNAP=None, BADGE=(-31, 8.0))}

# trail helmet with a bolt-on chin bar
ENDURO = {**YARIS, **dict(RX=140.0, RY=124.0, RZ=121.5, SLANT=140.0, CHIN=0, TAIL=6.5, TAILX=106.0, NOTCH=8.0, FIN=3.0, DIP=3.6, TRIS=dict(shell=4300, bar=2100, peak=1500, foam=850, duct=120, tray=260, trim=480), PARTS=('shell', 'bar', 'peak', 'foam', 'duct', 'tray', 'trim'), BAND=[(-125, 32), (-108, 35), (-60, 44), (0, 48), (40, 48)],
    BOTTOM=[(-160, -80), (-110, -80), (-70, -74), (-44, -60), (-20, -53), (30, -54), (70, -58), (200, -58)], CHEEK=[(-14, -40, 3), (6, -78, 4), (28, -87, 10), (138, -123, 5), (126, -87, 4), (60, -62, 30)], OUT=[(-64, -34, 10), (-40, -28, 12), (0, -31, 20), (46, -39, 10), (116, -57, 14), (154, -47, 3), (230, -70), (230, -160), (81, -119, 20), (7, -96, 30), (-52, -70, 20)],
    HOLES=[('round', [(44, 57, 4), (72, 91, 5), (112, 93, 5), (98, 55, 5)], 1, 5.5, 3.8, .8), ('rear', [(27, 73, 4), (36, 106, 4), (-36, 106, 4), (-27, 73, 4)], 1, 5.0, 3.4, .7), ('side', [(58, 82, 4), (12, 100, 5), (-8, 80, 5), (42, 68, 4)], 1, 4.5, 3.0, .8), ('side', [(-14, 99, 5), (-52, 96, 5), (-70, 68, 5), (-30, 77, 5)], 1, 4.5, 3.0, .8), ('round', [(15, -16, 4), (60, -18, 6), (102, -31, 5), (92, -45, 6), (15, -43, 5)], 1, 0, 0, 0),
           ('side', [(12, -51, 5), (38, -58, 5), (76, -74, 4), (60, -92, 5), (30, -84, 6)], 2, 0, 0, 0, 1), ('side', [(88, -79, 4), (113, -88, 4), (123, -104, 4), (109, -111, 4), (74, -98, 4)], 2, 0, 0, 0, 1), ('front', [(7, -68, 3), (32, -68, 4), (51, -78, 4), (42, -91, 4), (7, -98, 3)], 2, 0, 0, 0, 1)],
    PANELS=[('round', [(-30, -9), (34, -9, 4), (96, -19, 8), (126, -38, 8), (104, -54, 9), (-30, -52)], 7.0, .34, 1.8, 2.4, 1)], VANE=[(1, 9, .10, 5.0, 1.3, 74), (1, 25, .26, 5.0, 1.3, 74)],
    PLAN=[(-60, 122), (20, 118, 30), (60, 104, 40), (100, 92, 60), (146, 79, 40), (177, 58, 18), (185, 0, 60), (177, -58, 18), (-60, -58)], SIDE=[(62, 170), (56, 112, 8), (22, 78, 9), (10, 60, 10), (26, 46.5, 12), (40, 52, 14), (68, 70, 24), (102, 81, 34), (150, 92), (200, 102), (200, 170)], SLOPE=[(60, .66), (160, .40)], SLOT=[(106, 40, 4), (111, 56, 4), (135, 51, 4), (131, 37, 4)], WIN=NONE, NICHE=NONE, FLANK=[(20, 76), (100, 72), (180, 60)], ROOF=[(30, 135), (60, 133), (110, 129), (190, 126)], MID=[(40, 30), (185, 20)], SINK=3.0, SPAN=183.0,
    PIVOT=(24, 60), SNAP=None, BADGE=(-65, 8.0), HINGE=(-44, -43), LATCH=(-22, -64))}

# round nineties full face: egg-shaped shell with beading, louvres, big flat snap-on peak
RETRO = {**YARIS, **dict(KIND=1, DEEP=0.0, TAIL=0.0, PARTS=('shell', 'peak', 'foam', 'tray', 'trim'), TRIS=dict(shell=6600, peak=1500, foam=800, duct=0, tray=280, trim=560), VANE=None, KEEL=[(0, 0, 0)], PORT=[(47, 40, 16), (112, 47, 30), (330, 47), (330, -50), (112, -50, 30), (47, -40, 18)], BOTTOM=[(-150, -82), (-60, -88), (20, -102), (100, -126), (200, -130)],
    SPLIT=[(-150, -28), (-100, -35.5), (-60, -40), (0, -46), (60, -52), (120, -58), (200, -66)], HOLES=[*(('rear', [(-20, y, 3), (w, y - 3, 3), (w + 1.5, y - 11, 3), (-20, y - 8, 3)], 1, 0, 0, 0) for y, w in ((91, 40), (75.5, 50), (60, 57))), ('rear', [(16, -56, 3), (54, -54, 3), (49, -65, 3), (16, -67, 3)], 1, 3.0, 2.2, .7),
           *(('front', [(7, y, 2.4), (w, y, 2.4), (w - 2, y - 8, 2.4), (7, y - 8, 2.4)], 2, 0, 0, 0) for y, w in ((-72, 44), (-85, 42), (-98, 36))), *(('side', [(a, -70 - .12 * (a - 80), 2.2), (a + 8.5, -71 - .12 * (a - 80), 2.2), (a - 1.5, -100, 2.2), (a - 10, -99, 2.2)], 1, 0, 0, 0) for a in (84, 100, 116))],
    PANELS=[('rear', [(-30, 97), (47, 96, 5), (66, 45, 6), (-30, 45)], 3.6, .5, 1.8, 2.4), ('front', [(-30, -64), (50, -64, 6), (40, -111, 8), (-30, -111)], 4.0, .5, 1.3, 2.4), ('side', [(80, -63, 5), (129, -68, 5), (111, -107, 5), (64, -105, 5)], 3.0, .5, 1.3, 2.4)],
    PLAN=[(-60, 112), (30, 106, 20), (64, 90, 14), (100, 82, 20), (150, 84, 40), (198, 77, 18), (217, 40, 30), (221, 0, 60), (217, -40, 30), (-60, -40)], SIDE=[(42, 170), (34, 114, 8), (36, 86, 10), (52, 74, 11), (70, 80, 11), (88, 99, 14), (150, 101.5, 40), (224, 106), (230, 170)], ROOF=[(30, 131), (70, 122), (110, 117), (220, 121)], MID=[(40, 34), (220, 34)], FLANK=[(0, 300), (1, 300)], SLOPE=[(0, .10), (1, .10)], SINK=0.0, SPAN=219.0, SPINE=0.0, RIB=2.6, SLOT=NONE, WIN=NONE, NICHE=NONE,
    PIVOT=(54, 89), SNAP=None, BADGE=None, LINE=[(0, 13.5), (50, 12), (112, 6), (190, 1), (268, -2.5), (296, -1)], GLOSS=.20)}

# half shell for the park: open ears, long lower back. Five slots that fan out over the crown, four ridges between them that run down to the rim, a step where the upper shell laps over the lower one, three outlets below it
PIST = {**YARIS, **dict(KIND=2, CHIN=0, DEEP=0.0, TAIL=0.0, PARTS=('shell', 'foam', 'trim'), TRIS=dict(shell=5100, peak=0, foam=1000, duct=0, tray=0, trim=460), VANE=None, KEEL=[(16.5, 5.2, 0)], BOTTOM=[(0, -81), (40, -82), (78, -80), (112, -62), (146, -33), (180, -10), (216, 0), (252, 18), (299, 37), (351, 45), (424, 47)], FOLD=[(0, 12), (22, 13), (60, 20), (100, 33), (140, 47), (190, 59), (260, 64), (424, 66)], SHELF=4.4,
    RIBH=3.8, RIBW=7.0, RIBZ=[(-60, 17.5), (-35, 17), (-14, 16.5), (16, 16.5), (50, 21), (90, 23), (120, 21)], RIB2=[(-60, 48), (-35, 46), (-14, 42), (16, 41), (50, 50), (90, 55), (120, 50), (150, 38)],
    HOLES=[('rear', [(-8, 38, 3.5), (8, 38, 3.5), (12, 113, 5), (-12, 113, 5)], 1, 3.4, 2.6, .7), ('rear', [(25, 37, 3.5), (33, 39, 4), (41, 107, 5), (30, 111, 5)], 1, 3.4, 2.6, .7), ('rear', [(49.5, 44, 4), (58, 49, 5), (73, 92, 6), (59, 103, 5)], 1, 3.4, 2.6, .7),
           ('round', [(-11, -18, 3), (11, -18, 3), (11, -45, 4), (-11, -45, 4)], 1, 0, 0, 0), ('round', [(24, -17.5, 3), (36, -17, 3), (39, -43, 4), (24, -45, 4)], 1, 0, 0, 0),
           ('side', [(64, 76, 4), (14, 95, 6), (-2, 82, 5), (48, 66, 4)], 1, 4.0, 2.8, .8), ('side', [(-16, 98, 5), (-58, 93, 6), (-74, 74, 5), (-30, 80, 5)], 1, 4.0, 2.8, .8), ('top', [(84, 9, 5), (20, 11, 5), (10, 28, 6), (74, 23, 5)], 1, 4.0, 2.6, .8), ('top', [(-6, -10, 5), (-6, 10, 5), (-56, 10.5, 5), (-56, -10.5, 5)], 1, 4.0, 2.6, .8)],
    PANELS=[('round', [(-30, -11.5), (40.5, -10.5, 4), (44, -48, 6), (-30, -51.5)], 6.0, .4, 1.8, 2.4, 1), ('side', [(-30, 43, 3), (-66, 29, 14), (-108, -4, 10), (-127, -38, 5), (-107, -41, 10), (-74, -8, 20), (-44, 20, 20)], 3.6, .3, 1.6, 3.0)],
    PIVOT=None, SNAP=None, BADGE=(-2.6, 8.4), LINE=[(0, 5), (91, 12), (164, 18), (216, 14), (242, 8), (268, 2), (296, -1)], GLOSS=.30, QUALITY=(80, 82))}      # many edges in its pictures: packed a little harder, or the file would grow

for _h in (YARIS, HAFIF): _h.update(QUALITY=(86, 88), TRIS=dict(_h['TRIS'], foam=_h['TRIS']['foam'] - 70, trim=510))          # two bars more in the vents (without goggles they looked like the eyes and the mouth of a mask): soft parts nobody sees pay for them
DESIGN = dict(yaris=YARIS, karbon=KARBON, hafif=HAFIF, enduro=ENDURO, retro=RETRO, pist=PIST)


def table(rows, cut):
    """Outlines one behind the other in one array, and a table of numbers that says where each one lies."""
    P, T, o = [], [], 0
    for r in rows: q = outline(r[1]); P.append(q); T.append([o, o + len(q), VIEW[r[0]], *cut(r)]); o += len(q)
    return np.ascontiguousarray(np.vstack(P)), np.array(T, float)


_loaded = {}


def load(name):
    if name in _loaded: return _loaded[name]
    D = dict(DESIGN[name]); ns = {k: v for k, v in vars(field).items() if not k.startswith('__')}; ns.update(D)
    for k in ('BOTTOM', 'BELT', 'OVER', 'LOW', 'BAND', 'MID', 'ROOF', 'FLANK', 'SLOPE', 'TOPJAW', 'FOLD', 'SPLIT', 'LINE', 'RIBZ', 'RIB2'): ns[k] = curve(*D[k], soft=4 if k in ('BELT', 'OVER', 'LOW', 'BOTTOM', 'LINE', 'FOLD') else 3)
    for k in ('PORT', 'PLAN', 'SIDE', 'SLOT', 'WIN', 'NICHE', 'CHEEK', 'OUT', 'PADQ'): ns[k] = outline(D[k])
    ns['HP'], ns['HT'] = table(D['HOLES'], lambda r: (r[2], r[3], r[4], r[5], r[6] if len(r) > 6 else 0)); ns['PP'], ns['PT'] = table(D['PANELS'], lambda r: (r[2], r[3], r[4], r[5], r[6] if len(r) > 6 else 0))
    ns['KEEL'] = np.array(D['KEEL'], float); ns['VANE'] = np.array(D['VANE'] or [(0, 9000, 0, 0, 0, 0)], float); ns['PIV'] = np.zeros(6); f = os.path.join(field.HERE, 'gear_head_shape.py'); code = compile(open(f).read(), f, 'exec'); exec(code, ns)
    if 'peak' in D['PARTS']:                                   # seat of the screw on the arm of the peak: found on the finished form, then the form is read again with it
        d = many(ns['dome']); P = np.array([[*D['PIVOT'], 200.0 - i * .25] for i in range(700)]); P = P[np.argmax(d(P) < 6.2)][None]; n = unit(d.slope(P))[0]; ns['PIV'] = np.r_[P[0], n]; exec(code, ns)
    H = SimpleNamespace(**ns, name=name); H.raw = D; _loaded[name] = H; return H


# ------------------------------------------------------------------------------------------------------------------ paint
@nb.njit(parallel=True, fastmath=True)
def _polys(P, Q):
    out = np.empty(len(P))
    for i in nb.prange(len(P)): out[i] = poly(P[i, 0], P[i, 1], Q)
    return out


def inside(q, pts, r=2.0): return _polys(np.ascontiguousarray(q, float), outline(pts, r))


class Coat:
    """Layers of paint over each other: every new one covers what lies below. colour 0 … 3 as in the garage (main, second, accent, detail)."""
    def __init__(s, n, gloss): s.M, s.rough, s.weave = np.zeros((n, 3)), np.full(n, gloss), np.zeros(n)

    def lay(s, colour, c, rough=None, weave=None):
        s.M *= (1 - c)[:, None]
        if colour: s.M[:, colour - 1] += c
        if rough is not None: s.rough = s.rough * (1 - c) + rough * c
        s.weave = s.weave * (1 - c) + (weave or 0) * c


class Place:
    """Where the points of a part lie, for drawing on them: distances in mm, negative inside."""
    def __init__(s, H, X, N, k): s.H, s.k = H, k; s.x, s.y, s.z = X[:, 0], X[:, 1], np.abs(X[:, 2]); s.N = N; s.a = np.arctan2(s.z, -(s.x + 12)) * 135

    def on(s, view, pts, r=2.0): q, ok = dict(side=((s.x, s.y), s.z > 18), round=((s.a, s.y), s.x < 60), rear=((s.z, s.y), s.x < -20), front=((s.z, s.y), s.x > 60), top=((s.x, s.z), s.N[:, 1] > .05))[view]; return np.where(ok, inside(np.stack(q, 1), pts, r), 60.0)
    def c(s, sd): return np.clip(.5 - sd * s.k, 0, 1)
    def bar(s, v, lo, hi): return np.maximum(lo - v, v - hi)
    def cv(s, table, v): return np.interp(v, table[0] + np.arange(len(table) - 2), table[2:])


def p_yaris(C, q, pk):
    """White dome with a stripe over the crown that ends on the tail, darts that run into the vents, dark lower back."""
    tail = q.bar(q.z, 9.5, 11.2); mid = q.z - 7.0
    if pk: C.lay(2, q.c(np.maximum(mid, 44 - q.x))); C.lay(1, q.c(np.maximum(tail, 44 - q.x))); C.lay(1, q.c(np.maximum(q.on('top', [(96, 30), (140, 27), (190, 22), (206, 30), (190, 52), (150, 66), (104, 82), (92, 70)], 5), -1)) * (q.N[:, 1] > .2) * 0); return
    up = q.y > 62; C.lay(2, q.c(np.where(up, mid, 60))); C.lay(1, q.c(np.where(up, tail, 60)))
    d = q.on('round', [(36, 55, 6), (110, 101, 4), (163, 93, 4), (246, 61, .5), (165, 63, 9), (98, 46.5, 7)]); C.lay(1, q.c(d), .34)
    d = q.on('round', [(168, 58.5, 1), (262, 55.5, .3), (196, 47, 3), (128, 50.5, 1)]); C.lay(2, q.c(d))
    d = q.on('round', [(-9, -9.6), (31, -9.6, 5), (95, -17.4, 9), (132.5, -39, 8.5), (109, -60.6, 11), (52, -57, 13), (-9, -57)], 0); C.lay(1, q.c(d), .42)
    d = q.on('side', [(-20, -31, 1), (6, -84, 1), (28, -92, 9), (142, -129, 3), (132, -86, 3), (60, -58, 30)]); C.lay(1, q.c(d) * (q.z > 40), .42)
    d = q.on('side', [(-108, -25, .5), (-34, -33, .5), (-14, -80, 1), (-24, -80, 1), (-46, -41, 4)]); C.lay(2, q.c(d) * (q.z > 40))


def lower(C, q, grow=1.4, rough=.42):
    """The sunk panels of the lower back and the cheeks in the second colour."""
    for v, pts, *_ in q.H.raw['PANELS']:
        if v in ('round', 'side') and pts[0][1] < 0: d = q.on(v, pts) - grow; C.lay(1, q.c(d) * (1 if v == 'round' else q.z > 40), rough)


def p_karbon(C, q, pk):
    """Clear-coated weave in the crown strip, the shoulders and everything below the strap; paint only as a wide blade on each side of the crown, with one thin line."""
    H = q.H; m = H.raw['MID']; edge = np.interp(q.x, [a for a, _ in m], [b for _, b in m])
    if pk: C.lay(1, q.c(np.maximum(q.z - edge + .2, 36 - q.x)) * (q.N[:, 1] > .2), .3, 1); C.lay(2, q.c(np.maximum(q.bar(q.z, edge + 1.6, edge + 3.2), 44 - q.x)) * (q.N[:, 1] > .2)); return
    band = q.cv(H.BAND, q.x); C.lay(1, q.c(np.maximum(q.z - band + 14.6, 62 - q.y)), .3, 1); d = q.on('round', [(-30, 46.5), (44, 45.6, 1), (62, 57, 3), (126, 99, 3), (170, 92, 4), (216, 58, 20), (300, 34, 2), (300, -200), (-30, -200)], 2); C.lay(1, q.c(d), .3, 1)
    d = q.on('round', [(36, 46, .3), (41, 46, .3), (60, 59.6, 3), (125, 102, 3), (172, 95, 4), (219, 60, 20), (300, 36, .3), (300, 33.4, .3), (217, 57, 20), (170, 91, 4), (127, 97.5, 3)], 0); C.lay(2, q.c(d) * (q.x < 24))
    C.lay(2, q.c(np.maximum(q.bar(q.z, band - 14.2, band - 12.6), 62 - q.y)))


def p_hafif(C, q, pk):
    """Lower half and centre rib in the second colour, thin lines along the ribs, a dart on the temple."""
    if pk: C.lay(1, q.c(np.maximum(q.z - 11 + .02 * (q.x - 60), 40 - q.x)) * (q.N[:, 1] > .2)); C.lay(2, q.c(np.maximum(q.bar(q.z - 11 + .02 * (q.x - 60), 1.2, 2.8), 40 - q.x)) * (q.N[:, 1] > .2)); return
    rib = q.cv(q.H.RIBZ, q.x); C.lay(1, q.c(np.maximum(q.z - 5.2, 56 - q.y))); C.lay(2, q.c(np.maximum(np.abs(q.z - rib) - 1.5, 62 - q.y)) * (q.x < 80)); d = q.on('round', [(-30, 1), (40, 0, 4), (84, -4, 6), (140, -13, 10), (188, -24, 6), (230, -26, 8), (250, -200), (-30, -200)], 4); C.lay(1, q.c(d) * (q.x < 4), .4)
    d = q.on('side', [(-70, -13.5, .5), (-16, -23, 1), (12, -84, 1), (4, -86, 1), (-24, -28, 5)]); C.lay(2, q.c(d) * (q.z > 40)); lower(C, q)


def p_enduro(C, q, pk):
    """Two tone: skirt and chin bar in the second colour, sunk crown strip, blades from the vents to the temple."""
    if pk: C.lay(1, q.c(np.maximum(q.z - 27, 44 - q.x)) * (q.N[:, 1] > .2)); C.lay(2, q.c(np.maximum(q.bar(q.z, 28.6, 30.4), 44 - q.x)) * (q.N[:, 1] > .2)); return
    band = q.cv(q.H.BAND, q.x); C.lay(1, q.c(np.maximum(q.z - band + 14.4, 62 - q.y))); d = q.on('round', [(96, 47, 6), (126, 88, 4), (150, 84, 4), (262, 52, .5), (190, 52, 9), (128, 40, 6)]); C.lay(1, q.c(d), .4); d = q.on('round', [(150, 41, 1), (268, 45, .3), (206, 34, 4), (140, 34, 1)]); C.lay(2, q.c(d))
    d = q.on('round', [(-30, -5), (34, -5, 4), (98, -15, 8), (150, -26, 8), (232, -30, 8), (232, -200), (-30, -200)], 4); C.lay(1, q.c(d) * (q.x < 40), .42); d = q.on('round', [(-30, -56.4), (100, -58, 8), (122, -52, .5), (130, -52, .5), (106, -61, 8), (-30, -59.4)], 0); C.lay(2, q.c(d) * (q.x < 0))


def p_retro(C, q, pk):
    """Two tone along the beading, twin stripes over the crown, sunk louvre block in the second colour."""
    if pk: C.lay(1, q.c(np.maximum(q.bar(q.z, 9, 20), 50 - q.x)) * (q.N[:, 1] > .2)); C.lay(2, q.c(np.maximum(q.bar(q.z, 21.6, 23.6), 50 - q.x)) * (q.N[:, 1] > .2)); return
    s = q.cv(q.H.SPLIT, q.x); up = 96.5 - q.y; C.lay(1, q.c(np.maximum(q.bar(q.z, 9, 20), up)) * (q.x < 80)); C.lay(2, q.c(np.maximum(q.bar(q.z, 21.6, 23.6), up)) * (q.x < 80)); C.lay(1, q.c(q.on('rear', [(-30, 97), (47, 96, 5), (66, 45, 6), (-30, 45)]) + .4), .42); C.lay(1, q.c(q.y - s), .4); gate = q.on('side', q.H.raw['PORT']) * (q.x > 18) + 60 * (q.x <= 18)
    d = q.on('side', [(-108, 22, 1), (-20, 20, 1), (36, 40, .5), (30, 56, 6), (-14, 44, 10)]); C.lay(1, q.c(d)); C.lay(3, q.c(np.abs(q.y - s) - 2.7) * (gate > 14)); C.lay(3, q.c(np.abs(gate - 5.5) - 5.2) * (q.x > 18) * 0)


def p_pist(C, q, pk):
    """Main colour with a dark tail piece below the step: it takes in the outlets, widens towards the rim and runs into the rolled rim. (All dark below the step looked like a face with a visor.)"""
    from gear_head_build import mark
    f = q.cv(q.H.FOLD, q.a); b = -many(q.H.bottom)(np.stack([q.x, q.y, q.z], 1)); m = np.degrees(np.arctan2(q.y - 10, -(q.x + 12))); side = q.z - q.cv(q.H.RIB2, m) - .42 * np.clip(12 - q.y, 0, 90); low = q.y - f + .8
    C.lay(1, q.c(np.maximum(low, side * .92)) * (q.x < -20), .42); C.lay(2, q.c(np.maximum(np.abs(side - 2.4) - 1.3, low)) * (q.x < -20)); C.lay(2, q.c(np.maximum(q.bar(q.y - f, -6.0, -3.2), 128 - q.a)) * (q.a < 330)); C.lay(1, q.c(q.bar(q.y - f, -2.5, 1.2)) * (q.a < 300), .5); C.lay(1, q.c(b - 12.5), .42); C.lay(3, q.c(mark(np.stack([q.x, q.y], 1), (-5, 36), 11.5)) * (q.N[:, 2] > .3))


PAINTS = dict(yaris=p_yaris, karbon=p_karbon, hafif=p_hafif, enduro=p_enduro, retro=p_retro, pist=p_pist)
MARKS = dict(yaris=('side', -46, -58, 11.0), enduro=('side', -84, 2, 10.0), retro=('side', -52, 66, 11.0), hafif=('side', -50, -58, 10.0), karbon=('side', -48, -60, 10.0))                          # own small mark


def paint(H, X, N, part, k, body):
    """-> mask (n, 3 or 4), roughness, share of bare weave"""
    from gear_head_build import mark
    n = len(X); C = Coat(n, H.GLOSS); pk = part == 'peak'; b = part == 'bar'; O = np.empty(n)
    for name in np.unique(part): i = part == name; O[i] = many(dict(peak=H.skin, bar=H.over).get(name, H.body))(X[i])
    for who, sel in (('peak', pk), ('bar', b), ('shell', ~pk & ~b)):
        i = np.nonzero(sel)[0]
        if not len(i): continue
        q = Place(H, X[i], N[i], k); c = Coat(len(i), H.GLOSS)
        if who == 'bar': c.lay(1, np.ones(len(i)))
        PAINTS[H.name](c, q, who == 'peak') if who != 'bar' else None
        if who != 'peak' and MARKS.get(H.name): m = MARKS[H.name]; c.lay(3, q.c(mark(np.stack([q.x, q.y], 1), m[1:3], m[3])) * (q.N[:, 2] > .3) * (O[i] > -2))
        c.lay(1, q.c(O[i] + (1.6 if who == 'peak' else 4.6)) if who != 'peak' else q.c(O[i] + 1.7) * (q.N[:, 1] < .3), .5)          # walls inside the openings and the underside of the peak
        C.M[i], C.rough[i], C.weave[i] = c.M, c.rough, c.weave
    return C.M, C.rough, C.weave
