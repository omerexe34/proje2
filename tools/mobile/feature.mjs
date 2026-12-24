// The picture for the wide graphic of the Google Play page (1024 × 500, taken at twice the size): a rider in the air, the name beside him.
//   node tools/mobile/feature.mjs [out=store/raw/feature.png] [try=karadeniz at=440 yaw=155 trick=nohand dist=4.6 …]      (everything that tools/heroes.mjs understands)
import { spawnSync } from 'node:child_process'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), mine = process.argv.slice(2), has = (k) => mine.some((v) => v.startsWith(k + '='));
const usual = { try: 'karadeniz', shape: 'wide', w: 1024, h: 500, dpr: 2, q: 'ultra', title: 1, out: 'store/raw/feature.png', ...(has('try') ? {} : { at: 440, yaw: 158, dist: 4.7, cx: 0.69 }) };
process.exit(spawnSync('node', ['tools/heroes.mjs', ...Object.entries(usual).filter(([k]) => !has(k)).map((e) => e.join('=')), ...mine], { cwd: ROOT, stdio: 'inherit' }).status ?? 1);
