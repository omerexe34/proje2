// Everything the garage offers: riders, modular equipment, clothing designs, bike paint. Data only.
// Colours are [main, second, accent, detail] for the PAINT_* masks (see src/render/paint.js).
const S = (id, name, ...c) => ({ id, name, c });

// What is finished: riders with a model file, and the file with chest protectors, pads and packs
export const READY = { riders: ['kaan', 'defne', 'baran', 'deniz'], body: true, bikes: ['dh', 'v', 'c', 't'] };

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
export const BIKES = [
  { id: 'dh', name: 'Boran', line: 'Alüminyum, yüksek pivotlu', price: 0, paint: 'f-dh' }, { id: 'v', name: 'Yaman', line: 'Tam karbon yarış gövdesi', price: 0, paint: 'f-v' },
  { id: 't', name: 'Zıpkın', line: 'Uzun, düz çizgili karbon', price: 0, paint: 'f-t' }, { id: 'c', name: 'Fişek', line: 'Karbon ön, ham metal arka', price: 0, paint: 'f-c' },
].filter((b) => READY.bikes.includes(b.id));
// The bike that is ridden: one that is only being looked at in the shop, the one of a test ride, or the player's own (neither of the first two is ever stored)
export const bikeOf = (save) => { const id = save.tryBike || save.trial || save.d.look.bike?.model; return (BIKES.find((b) => b.id === id) || BIKES[0]).id; };
// The sound of the free hub, a matter of taste among riders. The place in the list is the kind of hub in audio/rideSynth.js
export const HUB_SOUNDS = [{ id: 'tok', name: 'Cırcır', line: 'Kalın, tok tıkırtı', price: 0 }, { id: 'ari', name: 'Arı', line: 'İnce, arı gibi vızıltı', price: 0 }, { id: 'sessiz', name: 'Sessiz', line: 'Kulağını dayarsan duyulur', price: 0 }];
export const hubOf = (save) => Math.max(0, HUB_SOUNDS.findIndex((h) => h.id === save.d.look.bike?.hub));
// Bike paint: [frame, second, accent, lettering] and the finish of each (FINISH in src/render/shine.js); fork, rim (black, block on either side of the valve,
// maker's mark at the valve, thin ring), tyre (lettering, side wall), springs, bare metal and fork tubes as they go with it
const P = (id, name, c, f, more) => ({ id, name, c, f, ...more });
const GOLD = '#d9a24a', SMOKE = '#3a3d42', STEEL = '#c9ced4';
export const BIKE_PAINT = [
  P('fabrika', 'Karbon Kor', ['#1d1e21', '#ff3a12', '#f3f1ea', '#f7f4ec'], ['karbon', 'parlak', 'parlak', 'parlak'], { fork: ['#0b0c0e', '#ff3a12', '#f3f1ea', '#f7f4ec'], accent: '#ff3a12', spring: '#ff3a12', tube: GOLD }),
  P('kirmizi', 'Vişne', ['#b3061a', '#0c0c0f', '#e0b25c', '#fff4e0'], ['seker', 'parlak', 'saten_metal', 'parlak'], { fork: ['#0c0c0f', '#b3061a', '#e0b25c', '#fff4e0'], accent: '#dba44a', spring: '#b3061a', tube: GOLD }),
  P('gece', 'Gece', ['#1a1d23', '#08090b', '#d2ff1f', '#d2ff1f'], ['saten_metal', 'parlak', 'parlak', 'parlak'], { fork: ['#0a0b0d', '#1a1d23', '#d2ff1f', '#d2ff1f'], forkFin: ['saten'], accent: '#d2ff1f', spring: '#0d0e11', tube: SMOKE }),
  P('kar', 'Kar', ['#f1f3f4', '#343b43', '#ff2f55', '#ff2f55'], ['sedef', 'metalik', 'parlak', 'parlak'], { fork: ['#f1f3f4', '#343b43', '#ff2f55', '#ff2f55'], forkFin: ['sedef', 'metalik', 'parlak', 'parlak'], rim: ['#121316', '#121316', '#ff2f55', '#f1f3f4'], accent: '#ff2f55', spring: '#ff2f55', tube: STEEL }),
  P('mor', 'Mor Dağ', ['#4c1691', '#120722', '#ff9428', '#f5e6ff'], ['metalik', 'parlak', 'parlak', 'parlak'], { fork: ['#120722', '#4c1691', '#ff9428', '#f5e6ff'], accent: '#ff9428', spring: '#ff9428', tube: '#8f5fd8' }),
  P('kum', 'Kum', ['#a2957c', '#16161a', '#f3ead8', '#7d1d0a'], ['mat', 'saten', 'mat', 'parlak'], { fork: ['#16161a', '#a2957c', '#f3ead8', '#d8401a'], forkFin: ['saten', 'mat', 'mat', 'parlak'], accent: '#8a5a2e', spring: '#16161a', tube: '#8f6238' }),
  P('limon', 'Limon', ['#e9f500', '#17181b', '#f6f6f2', '#17181b'], ['parlak', 'karbon', 'parlak', 'parlak'], { fork: ['#0d0e10', '#e9f500', '#f6f6f2', '#f6f6f2'], rim: ['#101113', '#101113', '#101113', '#e9f500'], accent: '#2a2c30', spring: '#e9f500', tube: SMOKE }),
  P('yayla', 'Yayla', ['#0c4a34', '#f0e4c8', '#c08d45', '#f8efd8'], ['metalik', 'parlak', 'saten_metal', 'parlak'], { fork: ['#0b0c0e', '#f0e4c8', '#0c4a34', '#f8efd8'], accent: '#c08d45', spring: '#f0e4c8', tube: GOLD }),
  P('seker', 'Lokum', ['#ff4d9d', '#1b1246', '#2fe0d6', '#ffffff'], ['sedef', 'metalik', 'parlak', 'parlak'], { fork: ['#1b1246', '#ff4d9d', '#2fe0d6', '#ffffff'], accent: '#2fe0d6', spring: '#ff4d9d', tube: '#9a6fd8' }),
  P('bogaz', 'Boğaz', ['#1c5fe0', '#050d1f', '#ff7d1c', '#ffffff'], ['krom', 'parlak', 'parlak', 'parlak'], { fork: ['#050d1f', '#1c5fe0', '#ff7d1c', '#ffffff'], accent: '#ff7d1c', spring: '#ff7d1c', tube: STEEL }),
];
// What a bike wears when it leaves the factory. Every bike has a colour of its own, so that nobody takes one for another; no other bike can get it
export const FACTORY = [
  P('f-v', 'Zeytin', ['#363c16', '#0b0c0d', '#e8f21c', '#e8f21c'], ['parlak', 'saten', 'parlak', 'parlak'], { fork: ['#0c0d0f', '#0c0d0f', '#c9963c', '#8d9299'], forkFin: ['siyah', 'siyah', 'parlak', 'saten'], rim: ['#0c0d0e', '#0c0d0e', '#d8141c', '#0c0d0e'], tyre: ['#efe01a'], accent: '#17191c', spring: '#101113', tube: GOLD }),
  P('f-t', 'Turkuaz', ['#06a5b4', '#0b0d0f', '#0d1416', '#0b0d0f'], ['parlak', 'mat', 'saten', 'mat'], { fork: ['#0b0c0e', '#0b0c0e', '#c98f3c', '#d9dde1'], forkFin: ['siyah', 'siyah', 'parlak', 'saten'], rim: ['#0d0e10', '#70767d', '#0d0e10', '#0d0e10'], tyre: ['#f2f3f4'], accent: '#1a1c1f', spring: '#0d0e10', tube: GOLD }),
  P('f-dh', 'Ham alüminyum', ['#a9aeb4', '#a2a7ad', '#d0161f', '#15171a'], ['fircali', 'fircali', 'saten', 'saten'], { fork: ['#c3c7cc', '#121417', '#121417', '#121417'], forkFin: ['saten_metal', 'saten', 'saten', 'saten'], rim: ['#c3c7cc', '#c3c7cc', '#c3c7cc', '#c3c7cc'], rimFin: ['saten_metal'], tyre: ['#1d1a17', '#a17d55'], accent: '#d3202a', spring: '#d3202a', tube: '#191a1d' }),
  P('f-c', 'Kor', ['#f7690f', '#141518', '#ffffff', '#ffffff'], ['metalik', 'karbon', 'parlak', 'parlak'], { fork: ['#f3f4f5', '#f26a12', '#f26a12', '#141518'], rim: ['#101113', '#101113', '#101113', '#f26a12'], tyre: ['#f3f4f5'], accent: '#f26a12', spring: '#ffffff', tube: STEEL }),
];
// The paint of a trail, for whoever has done its three tasks (tasks.js): colours that belong to the place
export const TRAIL_PAINT = [
  P('balat', 'Cumba', ['#1f8f86', '#14211f', '#f0b24a', '#fff2d6'], ['parlak', 'saten', 'parlak', 'parlak'], { fork: ['#14211f', '#1f8f86', '#f0b24a', '#fff2d6'], accent: '#f0b24a', spring: '#f0b24a', tube: GOLD }),
  P('mardin', 'Taş Ev', ['#d8b06a', '#3a2718', '#8f3f1f', '#3a2718'], ['mat', 'saten', 'mat', 'parlak'], { fork: ['#3a2718', '#d8b06a', '#8f3f1f', '#fff3d9'], forkFin: ['saten', 'mat', 'mat', 'parlak'], accent: '#8f3f1f', spring: '#d8b06a', tube: GOLD }),
  P('fener', 'Tramvay', ['#efe2c2', '#8f1d1a', '#c9a24a', '#2a1512'], ['parlak', 'parlak', 'saten_metal', 'parlak'], { fork: ['#8f1d1a', '#efe2c2', '#c9a24a', '#efe2c2'], accent: '#c9a24a', spring: '#8f1d1a', tube: GOLD }),
  P('liman', 'Konteyner', ['#c8531c', '#1d3440', '#f2c23a', '#fff4e2'], ['mat', 'mat', 'parlak', 'parlak'], { fork: ['#1d3440', '#c8531c', '#f2c23a', '#fff4e2'], forkFin: ['mat'], accent: '#f2c23a', spring: '#f2c23a', tube: STEEL }),
  P('kapadokya', 'Balon', ['#f39a2d', '#7a1f4d', '#f6e3b8', '#ffffff'], ['sedef', 'metalik', 'parlak', 'parlak'], { fork: ['#7a1f4d', '#f39a2d', '#f6e3b8', '#ffffff'], accent: '#f6e3b8', spring: '#f39a2d', tube: GOLD }),
  P('uludag', 'Buz', ['#bfe3ee', '#15313d', '#ff6a2b', '#15313d'], ['sedef', 'metalik', 'parlak', 'parlak'], { fork: ['#15313d', '#bfe3ee', '#ff6a2b', '#bfe3ee'], accent: '#ff6a2b', spring: '#ff6a2b', tube: STEEL }),
  P('midyat', 'Telkari', ['#d3d7db', '#2b2e33', '#b08a45', '#2b2e33'], ['krom', 'saten_metal', 'saten_metal', 'parlak'], { fork: ['#2b2e33', '#d3d7db', '#b08a45', '#d3d7db'], accent: '#b08a45', spring: '#d3d7db', tube: STEEL }),
  P('karadeniz', 'Çay', ['#2f6b34', '#8e2a12', '#f0e3bf', '#f0e3bf'], ['metalik', 'seker', 'parlak', 'parlak'], { fork: ['#8e2a12', '#2f6b34', '#f0e3bf', '#f0e3bf'], accent: '#f0e3bf', spring: '#8e2a12', tube: GOLD }),
  P('galata', 'Neon', ['#140a24', '#ff2fa0', '#21e0ff', '#21e0ff'], ['parlak', 'parlak', 'parlak', 'parlak'], { fork: ['#140a24', '#ff2fa0', '#21e0ff', '#21e0ff'], accent: '#21e0ff', spring: '#ff2fa0', tube: '#8f5fd8' }),
  P('tersane', 'Pas', ['#7a3f22', '#23272b', '#ffb21a', '#f6ead6'], ['mat', 'saten', 'parlak', 'parlak'], { fork: ['#23272b', '#7a3f22', '#ffb21a', '#f6ead6'], forkFin: ['saten', 'mat', 'parlak', 'parlak'], accent: '#ffb21a', spring: '#ffb21a', tube: '#8f6238' }),
  P('sarialan', 'Sarıçam', ['#f0b90b', '#2a2016', '#f7f1dc', '#2a2016'], ['metalik', 'karbon', 'parlak', 'parlak'], { fork: ['#2a2016', '#f0b90b', '#f7f1dc', '#f7f1dc'], accent: '#f7f1dc', spring: '#f0b90b', tube: SMOKE }),
  P('karakoy', 'Vapur', ['#f5f1e4', '#12161c', '#f2b51d', '#12161c'], ['parlak', 'parlak', 'parlak', 'parlak'], { fork: ['#12161c', '#f5f1e4', '#f2b51d', '#f5f1e4'], accent: '#f2b51d', spring: '#f2b51d', tube: STEEL }),
].map((p) => ({ ...p, id: 'p-' + p.id, trail: p.id }));
export const paintById = (id) => FACTORY.find((p) => p.id === id) || BIKE_PAINT.find((p) => p.id === id) || TRAIL_PAINT.find((p) => p.id === id) || FACTORY[0];
// The paint of a bike: its factory's until the player paints it, and every bike keeps its own (`paint` = one for whatever is ridden: tools and the rival)
export const paintOf = (save, id = bikeOf(save)) => { const b = save.d.look.bike; return b?.paint || b?.paints?.[id] || BIKES.find((o) => o.id === id)?.paint || FACTORY[0].id; };
// The paint as the bike wants it (setPaint in src/render/bikeRig.js)
export const bikeScheme = (p) => ({ Frame: p.c, Fork: p.fork, Rim: p.rim || ['#101113', '#101113', p.c[2], '#101113'], Tyre: p.tyre || [p.fork[3]], Accent: [p.accent], Spring: [p.spring], Stanchion: [p.tube], fin: { Frame: p.f, Fork: p.forkFin || ['parlak'], Rim: p.rimFin || ['saten', 'parlak', 'parlak', 'parlak'], Spring: ['parlak'] } });
// The tabs of the garage; `body`: is the model file with protectors there?
export const tabs = (body) => [{ id: 'rider', name: 'Sürücü' }, { id: 'bike', name: 'Bisiklet', colors: BIKE_PAINT, items: BIKES }, { id: 'hub', name: 'Teker sesi', colors: [], items: HUB_SOUNDS }, ...SLOTS.filter((s) => body || !s.body)];
export const slotById = (id) => SLOTS.find((s) => s.id === id);
export const colorById = (id) => COLORS.find((c) => c.id === id) || COLORS[0];

// What each rider wears before the player changes anything: one team in asphalt, white and orange red, like the pictures of the menu
export const DEFAULT_LOOK = {
  kaan: { helmet: ['yaris', 'kutup'], goggles: ['yaris', 'kutup'], jersey: ['a', 'fabrika'], pants: ['a', 'kor'], gloves: ['a', 'kor'], shoes: ['a', 'fabrika'], knee: ['hafif', 'gece'], neck: null, chest: ['yaris', 'kor'], elbow: null, pack: null },
  defne: { helmet: ['hafif', 'kor'], goggles: ['hafif', 'kutup'], jersey: ['a', 'kutup'], pants: ['a', 'gece'], gloves: ['a', 'kutup'], shoes: ['a', 'kutup'], knee: ['sert', 'gece'], neck: null, chest: ['hafif', 'gece'], elbow: ['hafif', 'gece'], pack: null },
  baran: { helmet: ['enduro', 'gece'], goggles: ['retro', 'kutup'], jersey: ['a', 'kutup'], pants: ['a', 'kum'], gloves: ['a', 'kor'], shoes: ['a', 'gece'], knee: ['hafif', 'gece'], neck: null, chest: ['hafif', 'gece'], elbow: null, pack: ['kucuk', 'gece'] },
  deniz: { helmet: ['pist', 'kutup'], goggles: null, jersey: ['a', 'kor'], pants: ['a', 'gece'], gloves: ['a', 'kutup'], shoes: ['a', 'gece'], knee: ['hafif', 'gece'], neck: null, chest: null, elbow: ['hafif', 'gece'], pack: null },
};
// → { slot: [item, colour] | null } for a rider, with the player's choices applied, and with what is just being tried on in the garage (save.tryOn, never stored); save.bare (never stored either): where the rider is chosen he shows his head without helmet and goggles
export function lookOf(save, rider = save.d.look.rider) { return { ...(DEFAULT_LOOK[rider] || DEFAULT_LOOK.kaan), ...(save.d.look.riders[rider] || {}), ...(rider === save.d.look.rider ? save.tryOn : null), ...(save.bare && rider === save.d.look.rider ? { helmet: null, goggles: null } : null) }; }
export const isFree = (rider, slot, item) => DEFAULT_LOOK[rider]?.[slot]?.[0] === item;
