// Second lines beside the stairs, the same way on every map: a wall that stays level while the steps go down (left), a flat roof below the open edge of the street (right).
const LINE = (n) => [[0, 0], [n, 0]];
// Call right after `stairs`: the wall starts `back` metres before this point, level with the street there
export const wall = (b, back, { len = 9, gears = 4, ...o } = {}) => b.side(`side_wall_${len}`, { dx: -back, z: -2.62, half: 0.72, top: LINE(len), title: 'Duvara Transfer', points: 500, gears, ...o });
// Call when the street beside it is built: the roof ends here (minus `back`), `up` metres above the street
export const roof = (b, model, { len = 12, x0 = 0, back = 0, up = 1.2, gears = 4, z = 3.95, half = 1.45, base = 0, ...o } = {}) => { const x = b.x - back - len; return b.side(model, { dx: x - x0 - b.x, y: b.groundAt(x + len) + up - base, z, half, top: o.top || [[x0, base], [x0 + len, base]], title: 'Dama Transfer', points: 800, gears, step: 2, ...o }); };
