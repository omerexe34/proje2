// Checks the store texts: node store/kontrol.mjs [--yayin]
// Lengths, forbidden words, emojis, open placeholders, and whether the game already has what the texts promise.
// --yayin: also fails while placeholders are open or promised parts are missing (run it before sending to a store).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url)), ROOT = path.resolve(HERE, '..'), strict = process.argv.includes('--yayin');
// file → [min, max, unit]. Sources of the limits: docs/mobil/KURALLAR.md
const PLAY = { 'title.txt': [1, 30], 'short_description.txt': [1, 80], 'full_description.txt': [1, 4000], 'release_notes.txt': [1, 500] };
const APPLE = { 'name.txt': [2, 30], 'subtitle.txt': [1, 30], 'keywords.txt': [1, 100, 'bayt'], 'promotional_text.txt': [1, 170], 'description.txt': [1, 4000], 'whats_new.txt': [1, 4000], 'review_notes.txt': [1, 4000, 'bayt'] };
const SETS = [['google-play/tr-TR', PLAY], ['google-play/en-US', PLAY], ['app-store/tr', APPLE], ['app-store/en-US', APPLE]];
const EMOJI = /\p{Extended_Pictographic}/u;
const TITLE_BAN = /\b(best|top|free|new|sale|no\.? ?1|#1|million|en iyi|ücretsiz|bedava|yeni|indirim|bir numara|1 numara)\b/iu;       // names and short lines
const APPLE_BAN = /\b(android|google|play store|samsung|huawei|galaxy|beta)\b/iu;                                                     // 2.3.10: no other platforms
const TEXT_BAN = /(#1|en iyisi|bir numaralı|best (game|ever)|download now|hemen indir|5 yıldız ver|five stars)/iu;

let bad = 0, open = 0; const fail = (m) => { bad++; console.log('  HATA   ' + m); }, note = (m) => { open++; console.log('  AÇIK   ' + m); };
for (const [dir, rules] of SETS) {
  console.log(`\nstore/${dir}`);
  for (const [file, [min, max, unit]] of Object.entries(rules)) {
    const p = path.join(HERE, dir, file); if (!fs.existsSync(p)) { fail(`${file} yok`); continue; }
    const text = fs.readFileSync(p, 'utf8').replace(/\n$/, ''), n = unit ? Buffer.byteLength(text) : Math.max([...text].length, text.length);
    console.log(`  ${file.padEnd(24)}${String(n).padStart(5)} / ${max} ${unit || 'karakter'}`);
    if (n < min || n > max) fail(`${file}: ${n}, sınır ${min}-${max}`);
    const line = max <= 170 && file !== 'keywords.txt'; if (line && text.includes('\n')) fail(`${file}: tek satır olmalı`);
    if (EMOJI.test(text)) fail(`${file}: emoji var`);
    if (line && (TITLE_BAN.test(text) || /!{2,}|\p{Lu}{5,}/u.test(text))) fail(`${file}: yasak söz ya da büyük harf`);
    if (TEXT_BAN.test(text)) fail(`${file}: yasak söz`);
    if (dir.startsWith('app-store') && APPLE_BAN.test(text)) fail(`${file}: başka platform adı`);
    if (file === 'keywords.txt') { const w = text.split(','), own = ['name.txt', 'subtitle.txt'].map((f) => fs.readFileSync(path.join(HERE, dir, f), 'utf8')).join(' ').toLocaleLowerCase('tr').split(/[^\p{L}\d]+/u); if (new Set(w).size !== w.length || w.some((x) => x !== x.trim())) fail('keywords.txt: tekrar ya da boşluk'); for (const x of w) if (own.includes(x)) fail(`keywords.txt: "${x}" zaten adda var`); }
    for (const m of text.match(/\[[^\]\n]*[A-ZÇĞİÖŞÜ]{3}[^\]\n]*\]/gu) || []) note(`${file}: ${m.slice(0, 70)}`);
  }
}
const page = path.join(HERE, 'privacy/index.html'); if (fs.existsSync(page)) { console.log('\nstore/privacy/index.html'); for (const m of new Set(fs.readFileSync(page, 'utf8').match(/\[[A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜ -]{3,}\]/gu) || [])) note(m); }

// What the texts promise and the game has to have
console.log('\nMetinler oyunla uyuşuyor mu?');
try {
  const { LEVELS } = await import(path.join(ROOT, 'src/game/levels/index.js'));
  for (const id of ['balat', 'mardin', 'fener', 'liman', 'kapadokya', 'uludag', 'midyat', 'karadeniz', 'galata', 'tersane', 'sarialan', 'karakoy']) { const l = LEVELS.find((x) => x.id === id); if (!l) note(`parkur yok: ${id}`); else if (l.soon) note(`${l.name} oyunda hâlâ "Yakında" yazıyor`); }
  const { MODES } = await import(path.join(ROOT, 'src/game/modes.js')); if (MODES.length !== 7) note(`metinde yedi oynama biçimi yazıyor, oyunda ${MODES.length}`);
  const { RIDERS, BIKES, BIKE_PAINT, HUB_SOUNDS } = await import(path.join(ROOT, 'src/game/garage.js')); for (const [n, l, w] of [[4, RIDERS, 'dört sürücü'], [4, BIKES, 'dört bisiklet'], [10, BIKE_PAINT, 'on boya'], [3, HUB_SOUNDS, 'üç göbek sesi']]) if (l.length !== n) note(`metinde ${w} yazıyor, oyunda ${l.length}`);
  const js = (d) => fs.readdirSync(path.join(ROOT, d), { withFileTypes: true }).flatMap((e) => e.isDirectory() ? js(`${d}/${e.name}`) : e.name.endsWith('.js') ? [fs.readFileSync(path.join(ROOT, d, e.name), 'utf8')] : []), src = js('src').join('\n');
  if (!/\bgarage\s*\([^)]*\)\s*\{/.test(src)) note('garaj ekranı oyunda bulunamadı');
  if (!/gizlilik/i.test(src)) note('oyunun içinde gizlilik politikası bağlantısı bulunamadı (Apple 5.1.1)');
} catch (e) { note('oyun okunamadı: ' + e.message); }

console.log(`\n${bad} hata, ${open} açık nokta.` + (open && !strict ? ' Açık noktalar yüklemeden önce kapanmalı.' : '')); process.exit(bad || (strict && open) ? 1 : 0);
