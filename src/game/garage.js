// Everything the garage offers: riders, modular equipment, clothing designs, bike paint. Data only.
// Colours are [main, second, accent, detail] for the PAINT_* masks (see src/render/paint.js).
const S = (id, name, ...c) => ({ id, name, c });

export const RIDERS = [
  { id: 'kaan', name: 'Kaan', line: 'Yarışçı. Çizgisi temiz, freni az.', stats: { topSpeed: 1.04 }, bars: { hiz: 4, takla: 3, saglam: 3 } },
  { id: 'defne', name: 'Defne', line: 'Havada en hızlı dönen o.', stats: { spin: 1.10 }, bars: { hiz: 3, takla: 5, saglam: 2 } },
  { id: 'baran', name: 'Baran', line: 'Büyük beden, büyük iniş.', stats: { tough: 1.3, power: 1.12 }, bars: { hiz: 3, takla: 2, saglam: 5 } },
  { id: 'deniz', name: 'Deniz', line: 'Park çocuğu. Zıplamayı sever.', stats: { pop: 1.14, spin: 1.04 }, bars: { hiz: 2, takla: 4, saglam: 3 } },
];

// Colourways shared by hard gear and clothing
export const COLORS = [
  S('fabrika', 'Fabrika', '#14171a', '#ff4b1f', '#f4f4f0', '#ff4b1f'), S('kirazli', 'Kiraz', '#b3152a', '#14171a', '#f4f4f0', '#f4c430'), S('bogaz', 'Boğaz', '#12508f', '#0b2440', '#5cc3e8', '#f4f4f0'), S('yayla', 'Yayla', '#1f7a4d', '#0f3b32', '#f4c430', '#f4f4f0'),
  S('limon', 'Limon', '#f2d21b', '#14171a', '#f4f4f0', '#14171a'), S('kar', 'Kar', '#eef0ef', '#b9c2c7', '#ff4b1f', '#14171a'), S('nane', 'Nane', '#49c5a6', '#0f3b40', '#f4f4f0', '#ff6f61'), S('mor', 'Mor Dağ', '#5b2a86', '#1f1433', '#f29ad0', '#f4f4f0'),
  S('turuncu', 'Portakal', '#f26a1b', '#5a2108', '#ffd9a0', '#14171a'), S('gece', 'Gece', '#23272c', '#3a4148', '#8b949c', '#f4f4f0'), S('pembe', 'Şeker', '#ee5fa0', '#7a1f57', '#ffe3f0', '#14171a'), S('kum', 'Kum', '#c9a878', '#5d4730', '#f4ead8', '#b3402a'),
];

// slot: { id, name, file: where the model lives, optional: may be taken off, items: [{ id, name, line, price }] }
export const SLOTS = [
  { id: 'helmet', name: 'Kask', paint: 'Helmet', items: [
    { id: 'yaris', name: 'Yarış', line: 'Kapalı, uzun siperlik', price: 0 }, { id: 'enduro', name: 'Enduro', line: 'Çenesi sökülür', price: 150 }, { id: 'hafif', name: 'Hafif', line: 'Bol havalandırma', price: 180 }, { id: 'retro', name: 'Retro', line: 'Doksanlardan', price: 260 }, { id: 'pist', name: 'Park', line: 'Yarım kask', price: 120 }, { id: 'keci', name: 'Keçi', line: 'Boynuzlu, tek üretim', price: 900 } ] },
  { id: 'goggles', name: 'Gözlük', paint: 'Goggles', optional: true, items: [ { id: 'yaris', name: 'Yarış', line: 'Geniş çerçeve', price: 0 }, { id: 'hafif', name: 'Hafif', line: 'İnce çerçeve', price: 90 }, { id: 'retro', name: 'Retro', line: 'Klasik form', price: 140 }, { id: 'kalkan', name: 'Kalkan', line: 'Tek parça cam', price: 220 } ] },
  { id: 'jersey', name: 'Forma', paint: 'Jersey', items: [ { id: 'a', name: 'Çizgi', price: 0 }, { id: 'b', name: 'Şimşek', price: 80 }, { id: 'c', name: 'Dağ', price: 120 }, { id: 'd', name: 'Kilim', price: 200 } ] },
  { id: 'pants', name: 'Pantolon', paint: 'Pants', items: [ { id: 'a', name: 'Düz', price: 0 }, { id: 'b', name: 'Yan bant', price: 80 }, { id: 'c', name: 'Dağ', price: 120 } ] },
  { id: 'gloves', name: 'Eldiven', paint: 'Gloves', items: [ { id: 'a', name: 'İnce', line: 'Kumaş', price: 0 }, { id: 'b', name: 'Yarış', line: 'Parmak korumalı', price: 70 }, { id: 'c', name: 'Zırhlı', line: 'Boğum plakalı', price: 160 } ] },
  { id: 'chest', name: 'Göğüslük', paint: 'Chest', optional: true, items: [ { id: 'hafif', name: 'Hafif', line: 'İnce levha', price: 100 }, { id: 'yaris', name: 'Yarış', line: 'Tam göğüs ve sırt', price: 220 }, { id: 'zirh', name: 'Zırh', line: 'Omuzlu', price: 340 }, { id: 'retro', name: 'Retro', line: 'Beyaz plastik, klasik', price: 280 } ] },
  { id: 'neck', name: 'Boyunluk', paint: 'Neck', optional: true, items: [ { id: 'karbon', name: 'Karbon', line: 'Boyun koruyucu', price: 180 } ] },
  { id: 'knee', name: 'Dizlik', paint: 'Pads', optional: true, items: [ { id: 'hafif', name: 'Hafif', line: 'Esnek', price: 60 }, { id: 'sert', name: 'Sert', line: 'Plastik kabuk', price: 130 }, { id: 'uzun', name: 'Uzun', line: 'Kaval kemiği dahil', price: 200 } ] },
  { id: 'elbow', name: 'Dirseklik', paint: 'Pads', optional: true, items: [ { id: 'hafif', name: 'Hafif', line: 'Esnek', price: 50 }, { id: 'sert', name: 'Sert', line: 'Plastik kabuk', price: 110 } ] },
  { id: 'pack', name: 'Bel çantası', paint: 'Pack', optional: true, items: [ { id: 'kucuk', name: 'Küçük', line: 'Alet ve su', price: 90 } ] },
];
export const BIKE_PAINT = COLORS;
export const slotById = (id) => SLOTS.find((s) => s.id === id);
export const colorById = (id) => COLORS.find((c) => c.id === id) || COLORS[0];

// What each rider wears before the player changes anything
export const DEFAULT_LOOK = {
  kaan: { helmet: ['yaris', 'fabrika'], goggles: ['yaris', 'turuncu'], jersey: ['a', 'fabrika'], pants: ['a', 'gece'], gloves: ['b', 'fabrika'], knee: ['hafif', 'gece'], neck: null, chest: null, elbow: null, pack: null },
  defne: { helmet: ['hafif', 'nane'], goggles: ['hafif', 'kar'], jersey: ['c', 'nane'], pants: ['a', 'gece'], gloves: ['a', 'nane'], knee: ['sert', 'gece'], neck: null, chest: null, elbow: ['hafif', 'gece'], pack: null },
  baran: { helmet: ['enduro', 'kum'], goggles: ['retro', 'kum'], jersey: ['a', 'kirazli'], pants: ['a', 'kum'], gloves: ['b', 'kum'], knee: ['hafif', 'gece'], neck: null, chest: null, elbow: null, pack: ['kucuk', 'gece'] },
  deniz: { helmet: ['pist', 'limon'], goggles: null, jersey: ['b', 'bogaz'], pants: ['a', 'bogaz'], gloves: ['a', 'gece'], knee: null, neck: null, chest: null, elbow: null, pack: null },
};
// → { slot: [item, colour] | null } for a rider, with the player's choices applied
export function lookOf(save, rider = save.d.look.rider) { return { ...(DEFAULT_LOOK[rider] || DEFAULT_LOOK.kaan), ...(save.d.look.riders[rider] || {}) }; }
export const isFree = (rider, slot, item) => DEFAULT_LOOK[rider]?.[slot]?.[0] === item;
