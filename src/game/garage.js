// Everything the garage offers: riders, modular equipment, clothing designs, bike paint. Data only.
// Colours are [main, second, accent, detail] for the PAINT_* masks (see src/render/paint.js).
const S = (id, name, ...c) => ({ id, name, c });

// What is finished: riders with a model file, and the file with chest protectors, pads and packs
export const READY = { riders: ['kaan', 'defne', 'baran', 'deniz'], body: true, bikes: ['v', 'dh'] };

export const RIDERS = [
  { id: 'kaan', name: 'Kaan', number: '07', line: 'Yarışçı. Çizgisi temiz, freni az.', stats: { topSpeed: 1.04 }, bars: { hiz: 4, takla: 3, saglam: 3 } },
  { id: 'defne', name: 'Defne', number: '34', line: 'Havada en hızlısı.', stats: { spin: 1.10 }, bars: { hiz: 3, takla: 5, saglam: 2 } },
  { id: 'baran', name: 'Baran', number: '53', line: 'Büyük beden, büyük iniş.', stats: { tough: 1.3, power: 1.12 }, bars: { hiz: 3, takla: 2, saglam: 5 } },
  { id: 'deniz', name: 'Deniz', number: '16', line: 'Park çocuğu. Zıplamayı sever.', stats: { pop: 1.14, spin: 1.04 }, bars: { hiz: 2, takla: 4, saglam: 3 } },
];

// Colourways shared by hard gear and clothing
export const COLORS = [
  S('fabrika', 'Fabrika', '#e8402a', '#16181c', '#f4f4f0', '#ffc21a'), S('kirazli', 'Kiraz', '#b3152a', '#14171a', '#f4f4f0', '#f4c430'), S('bogaz', 'Boğaz', '#12508f', '#0b2440', '#5cc3e8', '#f4f4f0'), S('yayla', 'Yayla', '#1f7a4d', '#0f3b32', '#f4c430', '#f4f4f0'),
  S('limon', 'Limon', '#f2d21b', '#14171a', '#f4f4f0', '#14171a'), S('kar', 'Kar', '#eef0ef', '#b9c2c7', '#ff4b1f', '#14171a'), S('nane', 'Nane', '#49c5a6', '#0f3b40', '#f4f4f0', '#ff6f61'), S('mor', 'Mor Dağ', '#5b2a86', '#1f1433', '#f29ad0', '#f4f4f0'),
  S('kutup', 'Kutup', '#eef0ef', '#23282d', '#e0381c', '#14171a'), S('kor', 'Kor', '#474748', '#5f5f60', '#e0381c', '#f4f4f0'),
  S('turuncu', 'Portakal', '#f26a1b', '#5a2108', '#ffd9a0', '#14171a'), S('gece', 'Gece', '#23272c', '#3a4148', '#8b949c', '#f4f4f0'), S('pembe', 'Şeker', '#ee5fa0', '#7a1f57', '#ffe3f0', '#14171a'), S('kum', 'Kum', '#c9a878', '#5d4730', '#f4ead8', '#b3402a'),
];

// slot: { id, name, file: where the model lives, optional: may be taken off, items: [{ id, name, line, price }] }
export const SLOTS = [
  { id: 'helmet', name: 'Kask', paint: 'Helmet', items: [
    { id: 'yaris', name: 'Yarış', line: 'Kapalı, uzun siperlik', price: 0 }, { id: 'enduro', name: 'Enduro', line: 'Çenesi sökülür', price: 150 }, { id: 'hafif', name: 'Hafif', line: 'Bol havalandırma', price: 180 }, { id: 'retro', name: 'Retro', line: 'Doksanlardan', price: 260 }, { id: 'pist', name: 'Park', line: 'Yarım kask', price: 120 }, { id: 'karbon', name: 'Karbon', line: 'Karbon gövde, dev hava girişi', price: 900 } ] },
  { id: 'goggles', name: 'Gözlük', paint: 'Goggles', optional: true, items: [ { id: 'yaris', name: 'Yarış', line: 'Geniş çerçeve', price: 0 }, { id: 'hafif', name: 'Hafif', line: 'İnce çerçeve', price: 90 }, { id: 'retro', name: 'Retro', line: 'Klasik form', price: 140 }, { id: 'kalkan', name: 'Kalkan', line: 'Tek parça cam', price: 220 } ] },
  { id: 'jersey', name: 'Forma', paint: 'Jersey', items: [ { id: 'a', name: 'Forma', price: 0 } ] }, { id: 'pants', name: 'Pantolon', paint: 'Pants', items: [ { id: 'a', name: 'Pantolon', price: 0 } ] },
  { id: 'gloves', name: 'Eldiven', paint: 'Gloves', items: [ { id: 'a', name: 'Eldiven', price: 0 } ] }, { id: 'shoes', name: 'Ayakkabı', paint: 'Shoes', items: [ { id: 'a', name: 'Ayakkabı', price: 0 } ] },
  { id: 'chest', name: 'Göğüslük', paint: 'Chest', optional: true, body: true, items: [ { id: 'hafif', name: 'Hafif', line: 'İnce ve kısa yelek', price: 100 }, { id: 'yaris', name: 'Yarış', line: 'Tam göğüs ve sırt', price: 220 }, { id: 'zirh', name: 'Zırh', line: 'Omuzlu', price: 340 }, { id: 'retro', name: 'Retro', line: 'Beyaz plastik, klasik', price: 280 } ] },
  { id: 'neck', name: 'Boyunluk', paint: 'Neck', optional: true, body: true, items: [ { id: 'karbon', name: 'Karbon', line: 'Boyun koruyucu', price: 180 } ] },
  { id: 'knee', name: 'Dizlik', paint: 'Pads', optional: true, body: true, items: [ { id: 'hafif', name: 'Hafif', line: 'Esnek', price: 60 }, { id: 'sert', name: 'Sert', line: 'Plastik kabuk', price: 130 }, { id: 'uzun', name: 'Uzun', line: 'Kaval kemiği dahil', price: 200 } ] },
  { id: 'elbow', name: 'Dirseklik', paint: 'Pads', optional: true, body: true, items: [ { id: 'hafif', name: 'Hafif', line: 'Esnek', price: 50 }, { id: 'sert', name: 'Sert', line: 'Plastik kabuk', price: 110 } ] },
  { id: 'pack', name: 'Bel çantası', paint: 'Pack', optional: true, body: true, items: [ { id: 'kucuk', name: 'Küçük', line: 'Alet ve su', price: 90 } ] },
];
// The bikes (assets/models/bike_<id>.glb); the first one with a finished file is what everybody starts with
export const BIKES = [ { id: 'v', name: 'Yarış', line: 'Karbon gövde, alçak amortisör', price: 0 }, { id: 'dh', name: 'Park', line: 'Yüksek pivot, dört kollu', price: 0 } ].filter((b) => READY.bikes.includes(b.id));
// The bike that is ridden: one that is only being looked at in the shop, the one of a test ride, or the player's own (neither of the first two is ever stored)
export const bikeOf = (save) => { const id = save.tryBike || save.trial || save.d.look.bike?.model; return (BIKES.find((b) => b.id === id) || BIKES[0]).id; };
// The sound of the free hub, a matter of taste among riders. The place in the list is the kind of hub in audio/rideSynth.js
export const HUB_SOUNDS = [{ id: 'tok', name: 'Cırcır', line: 'Kalın, tok tıkırtı', price: 0 }, { id: 'ari', name: 'Arı', line: 'İnce, arı gibi vızıltı', price: 0 }, { id: 'sessiz', name: 'Sessiz', line: 'Kulağını dayarsan duyulur', price: 0 }];
export const hubOf = (save) => Math.max(0, HUB_SOUNDS.findIndex((h) => h.id === save.d.look.bike?.hub));
// Bike paint: [frame, second, accent, lettering]; the first one is the factory team's
export const BIKE_PAINT = [
  S('fabrika', 'Takım', '#12a5a8', '#10202b', '#ff5a1f', '#f6f3ea'), S('kirmizi', 'Kırmızı', '#c81e2b', '#15161a', '#d9a441', '#f4f1ea'), S('gece', 'Gece', '#22252b', '#0d0e11', '#c9f227', '#eef0f2'), S('kar', 'Kar', '#eef1f3', '#7fb4dc', '#e8442e', '#12161d'),
  S('mor', 'Mor', '#5b2ea6', '#1a1030', '#ffb52e', '#fff6e2'), S('kum', 'Kum', '#c9a26b', '#2b2a24', '#d1452b', '#f7efdf'), S('limon', 'Limon', '#f2d21b', '#14171a', '#e8402a', '#f4f4f0'), S('yayla', 'Yayla', '#1f7a4d', '#0f2a22', '#f4c430', '#f4f4f0'),
  S('seker', 'Şeker', '#ee5fa0', '#3a1230', '#5cc3e8', '#ffffff'), S('bogaz', 'Boğaz', '#1d62b0', '#0b2440', '#ff8a2a', '#f4f4f0'),
];
// Bare metal of the fork tubes and, for some paints, a coloured rim
export const BIKE_TRIM = { fabrika: ['#dca044'], kirmizi: ['#dca044'], gece: ['#4a4e55'], kar: ['#c4cad0'], mor: ['#8a5ad6', '#5b2ea6'], kum: ['#8f6238'], limon: ['#4a4e55', '#f2d21b'], yayla: ['#4a4e55'], seker: ['#9a6fd8', '#ee5fa0'], bogaz: ['#c4cad0', '#1d62b0'] };
// The tabs of the garage; `body`: is the model file with protectors there?
export const tabs = (body) => [{ id: 'rider', name: 'Sürücü' }, { id: 'bike', name: 'Bisiklet', colors: BIKE_PAINT, items: BIKES }, { id: 'hub', name: 'Göbek sesi', colors: [], items: HUB_SOUNDS }, ...SLOTS.filter((s) => body || !s.body)];
export const slotById = (id) => SLOTS.find((s) => s.id === id);
export const colorById = (id) => COLORS.find((c) => c.id === id) || COLORS[0];

// What each rider wears before the player changes anything
export const DEFAULT_LOOK = {
  kaan: { helmet: ['yaris', 'kutup'], goggles: ['yaris', 'kutup'], jersey: ['a', 'bogaz'], pants: ['a', 'gece'], gloves: ['a', 'bogaz'], shoes: ['a', 'gece'], knee: ['hafif', 'gece'], neck: null, chest: ['yaris', 'kor'], elbow: null, pack: null },
  defne: { helmet: ['hafif', 'nane'], goggles: ['hafif', 'kar'], jersey: ['a', 'nane'], pants: ['a', 'gece'], gloves: ['a', 'nane'], shoes: ['a', 'kar'], knee: ['sert', 'gece'], neck: null, chest: ['hafif', 'nane'], elbow: ['hafif', 'gece'], pack: null },
  baran: { helmet: ['enduro', 'kum'], goggles: ['retro', 'kum'], jersey: ['a', 'kirazli'], pants: ['a', 'kum'], gloves: ['a', 'kum'], shoes: ['a', 'kum'], knee: ['hafif', 'gece'], neck: null, chest: ['hafif', 'gece'], elbow: null, pack: ['kucuk', 'gece'] },
  deniz: { helmet: ['pist', 'limon'], goggles: null, jersey: ['a', 'bogaz'], pants: ['a', 'gece'], gloves: ['a', 'bogaz'], shoes: ['a', 'limon'], knee: ['hafif', 'gece'], neck: null, chest: null, elbow: ['hafif', 'gece'], pack: null },
};
// → { slot: [item, colour] | null } for a rider, with the player's choices applied, and with what is just being tried on in the garage (save.tryOn, never stored)
export function lookOf(save, rider = save.d.look.rider) { return { ...(DEFAULT_LOOK[rider] || DEFAULT_LOOK.kaan), ...(save.d.look.riders[rider] || {}), ...(rider === save.d.look.rider ? save.tryOn : null) }; }
export const isFree = (rider, slot, item) => DEFAULT_LOOK[rider]?.[slot]?.[0] === item;
