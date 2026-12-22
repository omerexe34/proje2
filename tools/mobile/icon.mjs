// Makes every icon and start picture of the app from the game's own models.
//   node tools/mobile/icon.mjs [--keep]      --keep: use the rider picture of the last run (tmp/icon/rider.png)
// Writes: mobile/android/…/res (all sizes, adaptive + one-colour layer), the iOS icon and start picture, store/raw/icon.png.
// Needs ImageMagick. The rider is drawn by dev/viewer.html, so a new helmet or bike shows up here after one run.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), TMP = path.join(ROOT, 'tmp/icon'), RES = path.join(ROOT, 'mobile/android/app/src/main/res'), IOS = path.join(ROOT, 'mobile/ios/App/App/Assets.xcassets');
const YELLOW = '#ffd23e', RED = '#ff4b1f', PINE = '#0f3b32', RIDER = path.join(TMP, 'rider.png');
const im = (...a) => execFileSync('convert', a.map(String), { cwd: ROOT, stdio: ['ignore', 'pipe', 'inherit'] }).toString();
const put = (f, ...a) => { fs.mkdirSync(path.dirname(f), { recursive: true }); im(...a, f); console.log(path.relative(ROOT, f)); };
fs.mkdirSync(TMP, { recursive: true });

if (!process.argv.includes('--keep') || !fs.existsSync(RIDER)) {
  const clear = "document.body.style.background='transparent',document.documentElement.style.background='transparent',document.getElementById('info').remove()";
  execFileSync('node', ['tools/shot.mjs', 'dev/viewer.html?hook=dev/cast.js&cams=side&clear=1&flat=1&items=kaan:attack:-60&el=-9&percol=1&gap=1.9&zoom=1', RIDER, '--size', '1000x1000', '--dpr', '3', '--wait', '--clear', '--timeout', '90', '--eval', clear], { cwd: ROOT, stdio: 'inherit' });
}
// Nose up as in a jump, cut to the drawn part
const CUT = path.join(TMP, 'cut.png'); im(RIDER, '-background', 'none', '-rotate', '-14', '-trim', '+repage', CUT);
const [cw, ch] = im(CUT, '-format', '%w %h', 'info:').split(' ').map(Number);

// Square picture of n pixels: the rider `h` squares high, the point (px, py) of the rider (0..1) in the middle
const layer = (n, h, px, py) => { const s = n * h / ch, w = Math.round(cw * s), k = Math.round(ch * s), x = Math.round(n / 2 - px * w), y = Math.round(n / 2 - py * k), g = (v) => (v < 0 ? v : '+' + v); return ['(', '-size', `${n}x${n}`, 'xc:none', '(', CUT, '-filter', 'Lanczos', '-resize', `${w}x${k}!`, '-modulate', '108,112', ')', '-geometry', `${g(x)}${g(y)}`, '-composite', ')']; };
// The slope behind the rider
const ground = (n) => ['(', '-size', `${n}x${n}`, `xc:${YELLOW}`, '-fill', RED, '-draw', `polygon 0,${n * 0.60} ${n},${n * 0.97} ${n},${n} 0,${n}`, ')'];

const full = path.join(TMP, 'full.png'); put(full, ...ground(1024), ...layer(1024, 1.20, 0.56, 0.40), '-composite', '-alpha', 'off');
put(path.join(IOS, 'AppIcon.appiconset/AppIcon-512@2x.png'), full, '-strip', '-define', 'png:color-type=2');
put(path.join(ROOT, 'store/raw/icon.png'), full, '-strip', '-define', 'png:color-type=2');

for (const [dir, k] of [['mdpi', 1], ['hdpi', 1.5], ['xhdpi', 2], ['xxhdpi', 3], ['xxxhdpi', 4]]) {
  const o = path.join(RES, `mipmap-${dir}`), n = 48 * k, a = 108 * k, big = 432;
  put(path.join(o, 'ic_launcher.png'), full, '-resize', `${n}x${n}`, '(', '+clone', '-alpha', 'extract', '-fill', 'black', '-colorize', '100', '-fill', 'white', '-draw', `roundrectangle 0,0 ${n - 1},${n - 1} ${n * 0.2},${n * 0.2}`, ')', '-alpha', 'off', '-compose', 'CopyOpacity', '-composite', '-strip');
  put(path.join(o, 'ic_launcher_round.png'), full, '-resize', `${n}x${n}`, '(', '+clone', '-fill', 'black', '-colorize', '100', '-fill', 'white', '-draw', `circle ${n / 2 - 0.5},${n / 2 - 0.5} ${n / 2 - 0.5},0`, ')', '-alpha', 'off', '-compose', 'CopyOpacity', '-composite', '-strip');
  // Android cuts a circle or a rounded square of 72 of the 108 units out of these
  put(path.join(o, 'ic_launcher_foreground.png'), ...layer(big, 0.76, 0.52, 0.43), '-resize', `${a}x${a}`, '-strip');
  put(path.join(o, 'ic_launcher_back.png'), ...ground(big), '-resize', `${a}x${a}`, '-strip');
  put(path.join(o, 'ic_launcher_mono.png'), ...layer(big, 0.58, 0.50, 0.50), '-fill', 'white', '-colorize', '100', '-resize', `${a}x${a}`, '-strip');
}
for (const f of ['splash-2732x2732.png', 'splash-2732x2732-1.png', 'splash-2732x2732-2.png']) put(path.join(IOS, 'Splash.imageset', f), '-size', '1366x1366', `xc:${PINE}`, '-strip', '-define', 'png:color-type=2');
