# The form of a helmet as scalar fields. Not imported: gear_head_forms.py runs this text once per helmet with the numbers of that helmet as globals, numba makes them constants.
# Parts with paint: shell, peak, bar. Black parts: foam (liner), duct (vanes), tray (second half of the peak with its ribs), trim (rubber), pads. a = arc around the head, 0 = middle of the back, 212 = side, 424 = front.
FAR = 60.0


@jit
def arc(x, z): return math.atan2(z, -(x + 12.0)) * 135.0


@jit
def carve(O, sd, depth, m, r, rf):
    """Lowers the surface O inside sd < 0 by depth: walls lean by m, outer edge with radius r, inner corner with rf."""
    if sd > 25: return O
    w = (sd - m * O) / math.sqrt(1 + m * m); return rmax(O, -rmax(w, -O - depth, rf), r)


@jit
def lift(O, sd, h, m, r, rf):
    """Plateau of height h inside sd < 0."""
    if sd > 25: return O
    w = (sd + m * O) / math.sqrt(1 + m * m); return rmin(O, rmax(O - h, w, r), rf)


@jit
def crest(t, w, e=1.0):
    """Ridge that is 1 at t = 0 with a crisp but round top and runs out without a kink at |t| = w."""
    q = max(0.0, 1 - (math.sqrt(t * t + e * e) - e) / w); return q * q


@jit
def room(x, y, z):
    """Space for the rider's head and neck."""
    t = min(1.0, max(0.0, ((x + 12) * -18 + (y + 50) * -210) / 44424.0)); dx, dy = x + 12 + 18 * t, y + 50 + 210 * t; return smn(ell(x + 8, y + 2, z, 110, 118, 91, 2.15), math.sqrt(dx * dx + dy * dy + z * z) - 84, 30)


@jit
def look(v, x, y, z, a, Q):
    """Distance to an outline drawn in a view: 0 side (x, y), 1 around the back (arc, y), 2 from behind (z, y), 3 from the front (z, y), 4 from above (x, z)."""
    if v == 0: return poly(x, y, Q) if z > 22 else FAR
    if v == 1: return poly(a, y, Q) if x < -8 else FAR
    if v == 2: return poly(z, y, Q) if x < -30 else FAR
    if v == 3: return poly(z, y, Q) if x > 80 else FAR
    return poly(x, z, Q) if y > 45 else FAR


@jit
def dome(x, y, z):
    if KIND == 1: return smn(ell(x + 10, y - 8, z, 146, 126, 126, 2.12), ell(x + 44, y + 44, z, 106, 80, 108, 2.5), 40)
    if KIND == 2: return smn(ell(x + 12, y - 10, z, 140, 121, 119, 2.18), ell(x + 50, y + 20, z, 100, 80, 105, 2.4), 50)
    return smx(ell(x + 12, y - 12, z, RX, RY, RZ, 2.24), .842 * (-x + z * z / 300) + .54 * y - SLANT, 16)


@jit
def chin(x, y, z):
    """Chin bar: a face that looks up, a crisp crease, the cheek below it and a bevel along the lower edge; flat nose."""
    if KIND == 1: w = ell2(x - 16, z, 156, 113, 2.25); return smx(smx(w + .0035 * (y + 88) ** 2, y + 30, 30), -x - 40, 60)
    a = arc(x, z); f = step(104, 150, x); t = y - tab(BELT, a); on = step(-70, 25, x); w = rmax(rmax(ell2(x - 20, z, 147, 112, 1.78), x - 162.5 + .0012 * z * z, 2.0), x * .62 + z * .785 - 126.5, 2.0) - .5 * f * min(max(t, 0.0), 27.0); lo = w - .16 * on * t * step(160, 132, x)
    c = rmax(w + .60 * (1 - f) * max(t, -9.0) * on, lo, 1.0)
    c = rmax(c, w + (.42 + .52 * on) * (tab(LOW, a) - y), 1.6); return smx(smx(c, -(x + 38) * .8, 60), y - tab(TOPJAW, x), 5)


@jit
def port(x, y): return poly(x, y, PORT) if x > 18 and KIND != 2 else FAR


@jit
def bottom(x, y, z): return (tab(BOTTOM, arc(x, z)) - y) * .8 if KIND == 2 else tab(BOTTOM, x) - y


@jit
def base(x, y, z, full):
    d = dome(x, y, z)
    if KIND == 2: return d
    if KIND == 1:
        O = smn(d, chin(x, y, z), 44); q = port(x, y); return O - 3.2 * step(13.5, 10.5, q) if x > 20 else O          # raised gasket around the eye opening
    lip = rmax(rmax(ell2(x + 8, z, RX, RZ - 4.0, 2.16), (y - 49.5 - .213 * (x - 33)) * .85, 2.2), 20 - x, 20.0); O = smn(d, lip, 7)
    if full: O = smn(O, chin(x, y, z), 26)
    q = port(x, y)                                             # bevel around the eye opening, the same all along the brow
    return carve(O, q - 10.5, 4.6 * step(-4, 30, y) + 3.2 * step(20, -14, y) * step(150, 100, x) * full + .01, 1.15, 1.8, 2.6) if q < 40 else O


@jit
def belt(x, y, z, O):
    """Channel for the goggle strap."""
    if DEEP <= 0 or x > 45: return O
    a = arc(x, z); return carve(O, max(y - tab(OVER, a), tab(BELT, a) + 1.5 - y), DEEP * step(262, 178, a) + .001, .7, 1.2, 1.8)


@jit
def smooth(x, y, z): return belt(x, y, z, base(x, y, z, CHIN))


@jit
def wrap(x, y, z):
    """What the goggle strap lies on: it spans the ridges and the step at the back of a half shell."""
    return smooth(x, y, z) - (RIBH + .4 * SHELF) * step(150, 96, arc(x, z)) if KIND == 2 else smooth(x, y, z)


@jit
def body(x, y, z):
    """Outer surface with all creases and recesses, before openings."""
    O = smooth(x, y, z); a = arc(x, z)
    if KIND == 0 and x < -8: O = rmax(O, .775 * math.hypot(x + 12, z * 1.13) - .63 * y - NAPE - 110 * step(70, 260, a), 1.4)          # bevel towards the neck
    if KIND == 2:                                              # rolled rim; the upper shell laps over the lower one with a step; two ridges on each side that run from the crown down the back (z over the angle m in the middle plane: 0 = straight back, 90 = crown)
        t = y - tab(FOLD, a); m = math.atan2(y - 10.0, -(x + 12.0)) * 57.2958; O = O - 2.4 * step(16.5, 11.5, -bottom(x, y, z)) - SHELF * max(0.0, 1 - max(t, 0.0) / 40) ** 2 * step(-1.2, .8, t) * step(300, 200, a)
        O = O - RIBH * crest(z - tab(RIBZ, m), RIBW, 1.2) * step(112, 78, m) * step(-46, -30, m) - RIBH * crest(z - tab(RIB2, m), RIBW, 1.2) * step(148, 112, m) * step(-46, -30, m)
    if KIND == 1: O = O - 2.2 * math.sqrt(max(0.0, 1 - ((y - tab(SPLIT, x)) / 2.7) ** 2)) * (1.0 if port(x, y) > 14 else 0.0)          # beading
    if RIBH > 0 and y > 50 and KIND != 2: O = O - RIBH * max(crest(z, 8, 1.0), crest(z - tab(RIBZ, x), 8, 1.0)) * step(56, 84, y) * step(-128, -96, x)
    for i in range(len(PT)):
        q = look(int(PT[i, 2]), x, y, z, a, PP[int(PT[i, 0]):int(PT[i, 1])])
        if q > 25: continue
        if PT[i, 7] > 0:                                        # bars that stay at full height inside a panel
            for j in range(len(KEEL)): q = max(q, KEEL[j, 1] - abs(a - KEEL[j, 0] - KEEL[j, 2] * (y + 35)))
        O = carve(O, q, PT[i, 3], PT[i, 4], PT[i, 5], PT[i, 6]) if PT[i, 3] > 0 else lift(O, q, -PT[i, 3], PT[i, 4], PT[i, 5], PT[i, 6])
    if TAIL > 0 and y > 40:                                    # crown: a raised band that ends in a tail with a swallow cut and two fins; the outlet lies below it
        d = dome(x, y, z); wall = z - tab(BAND, x); up = TAIL * step(66, -52, x) + 1.8 * step(-60, -118, x) + FIN * step(-10, -112, x) * crest(wall + 6.5, 6.5, .8) - DIP * step(40, -40, x) * step(-9, -15, wall)
        s = rmax(rmax(d - up, (wall + .45 * (d - up)) * .91, 1.4), .39 * (y - 116) - .92 * (x + TAILX - NOTCH * max(0.0, 1 - z / 24)), 1.2); O = rmin(O, rmax(s, 114.5 - .30 * (x + 101) - y, 1.2), 1.6)
    for i in range(len(HT)):
        if HT[i, 5] > 0: O = carve(O, look(int(HT[i, 2]), x, y, z, a, HP[int(HT[i, 0]):int(HT[i, 1])]) - HT[i, 4], HT[i, 5], HT[i, 6], 1.7, 2.0)
    return O


@jit
def holes(x, y, z, own):
    """Signed distance to the nearest opening and its kind: 1 mesh in the depth, 2 right through."""
    a = arc(x, z); b, k = FAR, 0
    for i in range(len(HT)):
        if HT[i, 7] != own: continue
        d = look(int(HT[i, 2]), x, y, z, a, HP[int(HT[i, 0]):int(HT[i, 1])])
        if d < b: b, k = d, int(HT[i, 3])
    return b, k


@jit
def thick(x, y): return 4.2 + (8.5 * step(16, 4, port(x, y)) + 5.0 * step(10, 50, x) * step(-20, -50, y)) * (0.0 if KIND == 2 else 1.0)


@jit
def shell(x, y, z):
    O = body(x, y, z)
    if abs(O + 8) > 24: return abs(O + 8) - 12
    S = rmax(O, -(O + thick(x, y)), 1.0); S = rmax(S, -port(x, y), 2.0); S = rmax(S, bottom(x, y, z), 1.8); h, k = holes(x, y, z, 0); return rmax(S, -(h - .16 * O), 1.6) if h < 40 else S


@jit
def cushion(x, y, z):
    """How far the pads stand out from the lining: cheeks, brow, crown; a seam runs around each."""
    a = arc(x, z); c = poly(x, y, PADQ) if z > 20 and y < 5 and KIND != 2 else FAR; b = max(abs(y - 66) - 13, 175 - a) if y > 40 else FAR; return 8.0 * step(1.5, -9, c) - 1.6 * crest(c + 13, 1.6, .5) + 4.0 * step(1.0, -6, b)


@jit
def foam(x, y, z):
    """Liner. Behind a mesh it is hollow: channels 26 mm deep."""
    O = body(x, y, z)
    if O > 6: return O + 4
    t = thick(x, y); cav = room(x, y, z) + cushion(x, y, z); cav = smn(cav, smx(smx(O + t + 7.5, y + 24, 16), -(x + 66), 16), 14) if KIND == 0 else cav; L = smx(O + t + .3, -cav, 3); L = smx(L, -(port(x, y) + 2.0), 3); L = smx(L, bottom(x, y, z) + 2.5, 5)
    for own in range(2):
        h, k = holes(x, y, z, own)
        if h < 40: L = rmax(L, -(rmax(rmax(h + 1.4, -(O + 25.0), 3.0), min(4.5 - cav, -(O + 18.0)), 3.0) if k == 1 else h + 1.4), 1.4)          # behind a mesh a floor of foam stays
    return L


@jit
def duct(x, y, z):
    """Vanes that stand in the outlets of the back."""
    O = body(x, y, z)
    if O > 6 or x > -20: return 30.0
    b = FAR
    for i in range(len(VANE)):
        j = int(VANE[i, 0]); h = look(int(HT[j, 2]), x, y, z, arc(x, z), HP[int(HT[j, 0]):int(HT[j, 1])])
        if h < 20: u = arc(x, z) if HT[j, 2] == 1 else z; b = min(b, rmax(rmax(O + VANE[i, 3], -(O + 14), .6), rmax(h - 1.8, abs(u - VANE[i, 1] - VANE[i, 2] * (y - VANE[i, 5])) - VANE[i, 4], .6), .9))
    return b


@jit
def trim(x, y, z):
    """Rubber lips along the lower edge and around the eye opening."""
    O = body(x, y, z)
    if abs(O + 6) > 30: return 24.0
    b = bottom(x, y, z); p = port(x, y); u = max(abs(O + 2.4) - 3.4, 0.0); T = rmax(math.sqrt(u * u + (b + .3) ** 2) - 2.2, O - 1.2, .8); u2 = max(abs(O + 6.0) - 5.0, 0.0); return min(T, rmax(math.sqrt(u2 * u2 + (p + .2) ** 2) - 1.9, b + 1.0, 1.0))


# ---- peak: PLAN from above, SIDE from the side
@jit
def skin(x, y, z):
    """Upper side of the peak: roof with a sunk middle and folded flanks that runs into two arms along the shell."""
    m, r, sl, fl = tab(MID, x), tab(ROOF, x), tab(SLOPE, x), tab(FLANK, x); w = max(0.0, z - m - 3); roof = (y - r + SINK * step(-2.0, 2.0, z - m) * step(SPAN, SPAN - 36, x) + sl * w + .0016 * w * w + .42 * max(0.0, z - fl) * step(-2, 6, z - fl) - SPINE * crest(z, 12, 1.2) - RIB * crest(z - m - 12, 5, .8) * step(66, 92, x) * step(SPAN, SPAN - 30, x)) / math.sqrt(1 + sl * sl); K = smn(rmax(roof, poly(x, z, PLAN), 2.4), dome(x, y, z) - 6.2, 10); return carve(K, poly(x, y, NICHE) if z > 34 else FAR, 3.0, .9, .9, 1.4)


@jit
def peak(x, y, z):
    if y < 30 or x < -40: return 25.0
    K = skin(x, y, z); e = max(poly(x, z, PLAN), poly(x, y, SIDE)); S = rmax(rmax(K, -(K + 2.4 + 2.2 * step(-7, -2.5, e)), .9), poly(x, y, SIDE), 1.5)
    if y > 80: S = rmax(S, -poly(x, z, SLOT), 1.2)
    if z > 34: S = rmax(S, -(poly(x, y, WIN) + .1 * K), 1.4)
    vx, vy, vz = x - PIV[0], y - PIV[1], z - PIV[2]; h = vx * PIV[3] + vy * PIV[4] + vz * PIV[5]; r = math.sqrt(max(0.0, vx * vx + vy * vy + vz * vz - h * h)); return rmin(S, rmax(r - 12.5, abs(h) - 1.6, 1.2), 2.5)


@jit
def tray(x, y, z):
    """Second half of the peak, black: a plate under the roof with ribs that run out towards the front."""
    if y < 60 or x < 30: return 25.0
    K = skin(x, y, z); e = max(poly(x, z, PLAN), poly(x, y, SIDE)); m = tab(MID, x); q = 1.0 - .75 * step(70, SPAN, x); rib = min(min(abs(z - .92 * m), abs(z - m - 27 * q)), z) - 1.1; P = rmax(K + 3.4, -(K + 5.0), .5); R = rmax(rmax(K + 3.4, -(K + 4 + 8 * step(SPAN, 60, x)), .8), rib, .6); return rmax(rmax(rmin(P, R, 1.5), e + 6.5, 1.0), 44 - x, 1.0)


# ---- loose chin bar (enduro): overlaps the shell with a step
@jit
def over(x, y, z): O = smn(dome(x, y, z), chin(x, y, z), 26); return carve(O, look(0, x, y, z, 0.0, CHEEK), 4.6, .4, 1.1, 2.4) - 3.0


@jit
def bar(x, y, z):
    if y > 20 or x < -90: return 25.0
    O = over(x, y, z); S = rmax(rmax(O, -(O + 4.4 + 6.5 * step(20, 60, x)), 1.0), poly(x, y, OUT), 1.4); S = rmax(S, -port(x, y), 2.4); h, k = holes(x, y, z, 1); return rmax(S, -(h - .14 * O), 1.3) if h < 40 else S
