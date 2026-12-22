// Makes the store pictures in every required size from finished game pictures.
//   node tools/mobile/screens.mjs [--raw store/raw] [--out store/gorseller] [--mode crop|extend] [--format jpg|png] [--duo]
//
// store/raw/01.png, 02.png …   game pictures, in the order of the store page (16:9, best 3840×2160; 9:16 works too)
// store/raw/01@iphone.png      optional: the same scene taken at about 2868×1320, used for the iPhone sizes instead of 01.png
// store/raw/01@ipad.png        optional: taken at 2752×2064, used for the iPad size; @duo-in and @duo-out likewise
// store/raw/feature.png        picture for the 1024×500 feature graphic (Google Play)
// store/raw/icon.png           optional: 1024×1024, becomes the 512×512 store icon
// store/raw/ayar.json          optional: { "02": { "mode": "extend", "focus": [0.4, 0.5] } } for single pictures
//
// crop: fills the size and cuts what stands out; `focus` (0..1, 0..1) is the point that stays in the middle.
// extend: keeps the whole picture and fills the rest with its own blurred edge. A picture is never stretched.
// Needs ImageMagick (magick or convert). Everything written is read back and checked.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), opt = {}, a = process.argv.slice(2);
for (let i = 0; i < a.length; i++) if (a[i].startsWith('--')) { const k = a[i].slice(2); opt[k] = a[i + 1] !== undefined && !a[i + 1].startsWith('--') ? a[++i] : true; }
const RAW = path.resolve(ROOT, opt.raw || 'store/raw'), OUT = path.resolve(ROOT, opt.out || 'store/gorseller'), EXT = opt.format === 'png' ? 'png' : 'jpg', MODE = opt.mode || 'crop';
const stop = (m) => { console.error('screens: ' + m); process.exit(2); };
if (!['crop', 'extend'].includes(MODE)) stop('--mode is crop or extend');

// Landscape sizes; a portrait picture gets the same sizes turned. Source: docs/mobil/KURALLAR.md
const SIZES = [
  { dir: 'google-play/telefon', w: 1920, h: 1080, max: 8, min: 3, mb: 8 },
  { dir: 'google-play/tablet-7', w: 1920, h: 1080, max: 8, min: 4, mb: 8 },
  { dir: 'google-play/tablet-10', w: 2560, h: 1440, max: 8, min: 4, mb: 8 },
  { dir: 'app-store/iphone-6.9', w: 2868, h: 1320, max: 10, min: 1, own: 'iphone' },
  { dir: 'app-store/iphone-6.3', w: 2622, h: 1206, max: 10, min: 1, own: 'iphone' },
  { dir: 'app-store/ipad-13', w: 2752, h: 2064, max: 10, min: 1, own: 'ipad' },
  ...(opt.duo ? [{ dir: 'app-store/iphone-duo-dis', w: 2034, h: 1398, max: 10, min: 1, own: 'duo-out' }, { dir: 'app-store/iphone-duo-ic', w: 2853, h: 2007, max: 10, min: 1, own: 'duo-in' }] : []),
];

const IM = ['magick', 'convert'].find((c) => { try { execFileSync(c, ['-version'], { stdio: 'pipe' }); return true; } catch { return false; } }); if (!IM) stop('ImageMagick is missing');
const im = (args) => execFileSync(IM, ['-limit', 'thread', '2', ...args], { stdio: ['ignore', 'pipe', 'pipe'], maxBuffer: 1 << 26 }).toString();
const info = (f) => { const [w, h, ch, op] = im([`${f}[0]`, '-format', '%w|%h|%[channels]|%[opaque]', 'info:']).split('|'); return { w: +w, h: +h, alpha: /a\b/.test(ch.trim().split(/\s/)[0]), opaque: /true/i.test(op) }; };
const px = (n) => Math.round(n), clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function make(src, W, H, dst, { mode = MODE, focus = [0.5, 0.5] } = {}) {
  const s = info(src), clean = [src, '-auto-orient', '-background', '#0f3b32', '-alpha', 'remove', '-alpha', 'off', '-colorspace', 'sRGB'], end = ['-strip', '-depth', '8', ...(dst.endsWith('.jpg') ? ['-sampling-factor', '4:4:4', '-quality', '93', dst] : ['PNG24:' + dst])];
  const same = Math.abs(s.w / s.h / (W / H) - 1) < 0.004;                                                                  // rounding of a pixel or two, not a different shape
  fs.mkdirSync(path.dirname(dst), { recursive: true }); let lost = 0, k;
  if (mode === 'extend' && !same) {
    k = Math.min(W / s.w, H / s.h); const w = px(s.w * k), h = px(s.h * k);
    im(['(', ...clean, '-resize', `${px(W / 8)}x${px(H / 8)}^`, '-gravity', 'center', '-extent', `${px(W / 8)}x${px(H / 8)}`, '-blur', '0x14', '-modulate', '72,90', '-resize', `${W}x${H}!`, ')', '(', ...clean, '-filter', 'Lanczos', '-resize', `${w}x${h}!`, ')', '-gravity', 'center', '-composite', ...end]);
  } else {
    k = Math.max(W / s.w, H / s.h); const w = Math.max(W, px(s.w * k)), h = Math.max(H, px(s.h * k)), x = px(clamp(focus[0] * w - W / 2, 0, w - W)), y = px(clamp(focus[1] * h - H / 2, 0, h - H));
    lost = 1 - (W * H) / (w * h); im([...clean, '-filter', 'Lanczos', '-resize', `${w}x${h}!`, '-crop', `${W}x${H}+${x}+${y}`, '+repage', ...end]);
  }
  return { up: k, lost };
}
function check(f, W, H, mb, icon) { const i = info(f), size = fs.statSync(f).size / 1048576, bad = []; if (i.w !== W || i.h !== H) bad.push(`size ${i.w}×${i.h}`); if (!icon && (i.alpha || !i.opaque)) bad.push('has alpha'); if (mb && size > mb) bad.push(`${size.toFixed(1)} MB, limit ${mb}`); return bad; }

if (!fs.existsSync(RAW)) stop(`no folder ${RAW}`);
const files = fs.readdirSync(RAW).filter((f) => /\.(png|jpe?g|webp)$/i.test(f)).sort((x, y) => x.localeCompare(y, 'en', { numeric: true })), name = (f) => f.replace(/\.[^.]+$/, '');
const special = new Set(['feature', 'icon']), shots = files.filter((f) => !special.has(name(f)) && !name(f).includes('@')), own = (n, tag) => files.find((f) => name(f) === `${n}@${tag}`);
const conf = fs.existsSync(path.join(RAW, 'ayar.json')) ? JSON.parse(fs.readFileSync(path.join(RAW, 'ayar.json'), 'utf8')) : {};
for (const f of files) { const [n, tag] = name(f).split('@'); if (tag && (!['iphone', 'ipad', 'duo-in', 'duo-out'].includes(tag) || !shots.some((s) => name(s) === n))) stop(`${f}: unknown tag or no picture ${n}`); }
if (!shots.length && !files.length) stop(`no pictures in ${RAW}`);

let errors = 0; const warn = new Set();
const report = (rel, bad, r) => { if (bad.length) errors++; console.log(`${bad.length ? 'BAD ' : 'ok  '} ${rel}${r?.lost > 0.005 ? `  cut ${Math.round(r.lost * 100)}%` : ''}${bad.length ? '  ' + bad.join(', ') : ''}`); };
for (const S of SIZES) {
  const dir = path.join(OUT, S.dir); fs.rmSync(dir, { recursive: true, force: true }); let n = 0;
  if (shots.length < S.min) warn.add(`${S.dir}: ${shots.length} pictures, the store wants ${S.min} or more`); if (shots.length > S.max) warn.add(`${S.dir}: only the first ${S.max} pictures are used`);
  for (const f of shots.slice(0, S.max)) {
    const N = name(f), use = path.join(RAW, (S.own && own(N, S.own)) || f), i = info(use), port = i.h > i.w, W = port ? S.h : S.w, H = port ? S.w : S.h, dst = path.join(dir, `${String(++n).padStart(2, '0')}.${EXT}`);
    const r = make(use, W, H, dst, conf[path.basename(name(use))] || conf[N]); report(path.relative(OUT, dst), check(dst, W, H, S.mb), r);
    if (r.up > 1.05) warn.add(`${path.basename(use)} is small (${i.w}×${i.h}) and gets enlarged ${r.up.toFixed(2)}× for ${S.dir}`);
  }
}
const feature = files.find((f) => name(f) === 'feature'), icon = files.find((f) => name(f) === 'icon');
if (feature) { const dst = path.join(OUT, 'google-play/tanitim-1024x500.png'), r = make(path.join(RAW, feature), 1024, 500, dst, conf.feature); report(path.relative(OUT, dst), check(dst, 1024, 500, 15), r); } else warn.add('feature.png is missing: Google Play needs the 1024×500 graphic');
if (icon) { const src = path.join(RAW, icon), i = info(src), dst = path.join(OUT, 'google-play/simge-512.png'); if (i.w !== i.h) stop('icon.png has to be square'); fs.mkdirSync(path.dirname(dst), { recursive: true }); im([src, '-filter', 'Lanczos', '-resize', '512x512!', '-strip', '-depth', '8', 'PNG32:' + dst]); report(path.relative(OUT, dst), check(dst, 512, 512, 1, true)); } else warn.add('icon.png is missing: Google Play needs the 512×512 icon');
for (const w of warn) console.log('note ' + w); console.log(`${errors ? errors + ' wrong' : 'all right'}: ${path.relative(ROOT, OUT) || OUT}`); process.exit(errors ? 1 : 0);
