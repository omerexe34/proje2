// Packs the game for the app: one small module, one style sheet and the assets, all in mobile/www. The web version stays as it is.
//   node build.mjs            what goes into the stores
//   node build.mjs --debug    readable code with source maps, to look for a mistake on a real phone
// `npm run sync` runs this and then copies www into the Android and the iOS project.
//
// Name, id, version and orientation come from app.json. Gradle reads that file itself; for Xcode they are written into
// ios/App/Version.xcconfig and Info.plist here. DIK_BUILD (set by GitHub Actions) is added to the build number.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const HERE = path.dirname(fileURLToPath(import.meta.url)), ROOT = path.resolve(HERE, '..'), OUT = path.join(HERE, 'www'), DEBUG = process.argv.includes('--debug');
const TARGET = ['chrome108', 'safari16.4'];                            // the oldest phones the app runs on: minWebViewVersion in capacitor.config.js, deployment target in Xcode
const rel = (f, from = ROOT) => path.relative(from, f).split(path.sep).join('/'), read = (f) => fs.readFileSync(path.join(ROOT, f), 'utf8');
const write = (f, data) => { const p = path.join(OUT, f); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, data); };
const stop = (text) => { console.error('\nSTOP: ' + text); process.exit(1); };

// ---- facts about the app ---------------------------------------------------------------------------------------------------
const app = JSON.parse(fs.readFileSync(path.join(HERE, 'app.json'), 'utf8')), build = app.build + (+process.env.DIK_BUILD || 0);
if (!/^[a-z][a-z0-9]*(\.[a-z][a-z0-9]*){1,}$/.test(app.id)) stop(`app.json: "${app.id}" is no id that both stores accept (small letters and digits, parts joined by dots)`);
if (!/^\d+\.\d+\.\d+$/.test(app.version)) stop('app.json: version must look like 1.0.0'); if (!Number.isInteger(app.build) || build < 1 || build > 2100000000) stop('app.json: build must be a whole number from 1');
if (!['portrait', 'landscape', 'any'].includes(app.orientation)) stop('app.json: orientation must be "portrait", "landscape" or "any"');

// ---- the page --------------------------------------------------------------------------------------------------------------
let html = read('index.html'), map = null; const css = [];
html = html.replace(/<script type="importmap">([\s\S]*?)<\/script>\n?/, (m, json) => { map = JSON.parse(json).imports; return ''; }).replace(/<link rel="stylesheet" href="([^"]+)">\n?/g, (m, f) => { css.push(f); return css.length === 1 ? '<link rel="stylesheet" href="./app.css">\n' : ''; });
html = html.replace(/<script type="module" src="\.\/src\/main\.js"><\/script>/, '<script type="module" src="./js/app.js"></script>').replace(/<meta name="claude:search"[^>]*>\n?/, '').replace(/<noscript>[\s\S]*?<\/noscript>\n?/, '');
if (!map || !css.length || !html.includes('./js/app.js') || /["'](\.\/)?(src|vendor|dev|tools)\//.test(html)) stop('index.html has changed: import map, style sheets or main.js are not where build.mjs looks for them');

// ---- code ------------------------------------------------------------------------------------------------------------------
const extra = new Map(), data = new Map(), left = new Set();           // worker and worklet files, other files beside the code, imports without a file
const URLS = /new URL\(\s*(['"])([^'"]+)\1\s*,\s*import\.meta\.url\s*\)/g;
const aim = (file, to) => {                                            // new URL('…', import.meta.url) → the same file seen from www/js/
  const f = path.resolve(path.dirname(file), to); if (!fs.existsSync(f)) stop(`${rel(file)} asks for ${to}, which does not exist`);
  if (f.endsWith('.js')) { const n = path.basename(f, '.js'); if (extra.has(n) && extra.get(n) !== f) stop(`two worker files are called ${n}.js`); extra.set(n, f); return `./${n}.js`; }
  const r = rel(f); if (r.startsWith('assets/')) return '../' + r; data.set(`data/${path.basename(f)}`, f); return `../data/${path.basename(f)}`;
};
const walk = (d, skip) => fs.readdirSync(path.join(ROOT, d), { withFileTypes: true }).flatMap((e) => (skip.test(`${d}/${e.name}`) ? [] : e.isDirectory() ? walk(`${d}/${e.name}`, skip) : [`${d}/${e.name}`]));
for (const f of walk('src', /\/\./)) if (f.endsWith('.js')) for (const m of read(f).matchAll(URLS)) aim(path.join(ROOT, f), m[2]);

const game = { name: 'game', setup(b) {
  b.onResolve({ filter: /^[^./]/ }, (a) => {                           // `three` and `three/addons/…`: the import map of index.html, as in the browser
    if (a.kind === 'entry-point' || a.path.startsWith('node:')) return; const k = map[a.path] ? a.path : Object.keys(map).filter((q) => q.endsWith('/') && a.path.startsWith(q)).sort((p, q) => q.length - p.length)[0];
    return k ? { path: path.resolve(ROOT, map[k] + a.path.slice(k.length)) } : { errors: [{ text: `"${a.path}" is not in the import map of index.html` }] };
  });
  b.onResolve({ filter: /^\.\.?\// }, (a) => {                         // stand-ins from dev/ and parts that are not there yet: the import fails while the game runs, exactly as in the browser
    if (a.kind !== 'dynamic-import' || /\*/.test(a.path)) return; const f = path.resolve(a.resolveDir, a.path); if (fs.existsSync(f) && !rel(f).startsWith('dev/')) return; left.add(rel(f)); return { path: a.path, namespace: 'missing' };
  });
  b.onLoad({ filter: /.*/, namespace: 'missing' }, (a) => ({ contents: `throw new TypeError(${JSON.stringify('Failed to fetch dynamically imported module: ' + a.path)});` }));
  b.onLoad({ filter: /[\\/]src[\\/].*\.js$/ }, (a) => { const s = fs.readFileSync(a.path, 'utf8'), t = s.replace(URLS, (m, q, to) => `new URL(${JSON.stringify(aim(a.path, to))}, import.meta.url)`); return t === s ? undefined : { contents: t, loader: 'js' }; });
  b.onResolve({ filter: /.*/ }, (a) => {                               // files named in the style sheets stay where they are
    if (a.kind !== 'url-token') return; if (/^(data|https?):|^#/.test(a.path)) return { path: a.path, external: true }; const f = path.resolve(a.resolveDir, a.path); return fs.existsSync(f) ? { path: './' + rel(f), external: true } : { errors: [{ text: `${a.path} does not exist` }] };
  });
} };
const common = { bundle: true, minify: !DEBUG, sourcemap: DEBUG ? 'linked' : false, target: TARGET, legalComments: 'none', charset: 'utf8', plugins: [game], logLevel: 'warning', absWorkingDir: ROOT };

fs.rmSync(OUT, { recursive: true, force: true }); fs.mkdirSync(OUT, { recursive: true });
await esbuild.build({ ...common, entryPoints: { app: path.join(ROOT, 'src/main.js'), ...Object.fromEntries(extra) }, outdir: path.join(OUT, 'js'), format: 'esm', external: ['node:*'],
  define: { DIK_APP: JSON.stringify({ id: app.id, version: app.version, build, appleId: app.appleId || '' }) } });
await esbuild.build({ ...common, stdin: { contents: [...css.map((f) => `@import ${JSON.stringify(f)};`), '@import "./mobile/app.css";'].join('\n'), loader: 'css', resolveDir: ROOT }, outfile: path.join(OUT, 'app.css') });
write('index.html', html); write('eski.html', fs.readFileSync(path.join(HERE, 'eski.html')));
for (const [to, f] of data) write(to, fs.readFileSync(f));
const code = fs.readFileSync(path.join(OUT, 'js/app.js'), 'utf8'), loose = code.match(/import\(["'`]\.[^)]*\)/g); if (loose) stop('imports that would not work inside the app: ' + loose.join(', '));

// ---- assets ----------------------------------------------------------------------------------------------------------------
// (assets/textures is only the raw material of the tiles; the tune "kackar" belongs to no map yet.)
// The same files as tools/release.mjs lists, without trial models. Capacitor hands out music on iOS without an HTTP status, which
// the sound engine takes for a failure (WebViewAssetHandler.swift, isMediaExtension); under another ending it is an ordinary file.
const SKIP = /(^|\/)(\.|__pycache__)|\.(md|map|py|blend|txt)$|\/try_[^/]*$|^assets\/textures(\/|$)|\/kackar_[ab]\.mp3$/, MEDIA = /\.(m4v|mov|mp4|aac|ac3|aiff|au|flac|m4a|mp3|wav)$/i, tracks = new Set();
for (const f of walk('assets', SKIP)) {
  if (f === 'assets/audio/music.json') { const j = JSON.parse(read(f)); delete j.tracks.kackar; const t = JSON.stringify(j).replace(/"([^"/]+\.mp3)"/g, (m, n) => { if (!fs.existsSync(path.join(ROOT, 'assets/audio', n))) stop(`music.json names ${n}, which does not exist`); tracks.add(`assets/audio/${n}`); return `"${n}.bin"`; }); write(f, DEBUG ? t : JSON.stringify(JSON.parse(t))); }
  else if (f.startsWith('assets/audio/') && f.endsWith('.mp3')) write(f + '.bin', fs.readFileSync(path.join(ROOT, f)));
  else if (MEDIA.test(f)) stop(`${f}: iOS would not deliver this file, see the comment in build.mjs`);
  else if (f.endsWith('.json')) { const t = read(f); try { write(f, JSON.stringify(JSON.parse(t))); } catch { write(f, t); console.warn(`! ${f} is not valid JSON`); } }
  else write(f, fs.readFileSync(path.join(ROOT, f)));
}
for (const f of walk('assets/audio', SKIP)) if (f.endsWith('.mp3') && !tracks.has(f)) console.warn(`! ${f} is not used by music.json`);

// ---- licences that ask to be passed on -------------------------------------------------------------------------------------
const licence = (name, f) => { if (!fs.existsSync(f)) stop(`the licence of ${name} is missing (${f})`); return `${name}\n${'='.repeat(name.length)}\n\n${fs.readFileSync(f, 'utf8').trim()}\n`; };
write('licences.txt', [licence('three.js', path.join(ROOT, 'vendor/three/LICENSE')), licence('Capacitor', path.join(HERE, 'node_modules/@capacitor/core/LICENSE')), licence('Barlow, Barlow Condensed', path.join(HERE, 'resources/OFL.txt'))].join('\n\n'));

// ---- Xcode project ---------------------------------------------------------------------------------------------------------
const save = (f, text) => { if (!fs.existsSync(f) || fs.readFileSync(f, 'utf8') !== text) fs.writeFileSync(f, text); };
const plist = path.join(HERE, 'ios/App/App/Info.plist'), xml = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;'), once = (s, re, f, what) => { if (s.match(re)?.length !== 1) stop(`Info.plist: ${what} not found`); return s.replace(re, f); };
if (fs.existsSync(plist)) {
  save(path.join(HERE, 'ios/App/Version.xcconfig'), `// Written by mobile/build.mjs from mobile/app.json, changes made here are lost\nPRODUCT_BUNDLE_IDENTIFIER = ${app.id}\nMARKETING_VERSION = ${app.version}\nCURRENT_PROJECT_VERSION = ${build}\n`);
  const LAND = ['LandscapeLeft', 'LandscapeRight'], UP = ['Portrait', 'PortraitUpsideDown'], sides = app.orientation === 'portrait' ? UP : app.orientation === 'landscape' ? LAND : [...UP, ...LAND], pad = app.orientation === 'landscape' ? LAND : [...UP, ...LAND], list = (a) => `<array>\n${a.map((s) => `\t\t<string>UIInterfaceOrientation${s}</string>\n`).join('')}\t</array>`; let p = fs.readFileSync(plist, 'utf8');
  p = once(p, /(<key>CFBundleDisplayName<\/key>\s*<string>)[^<]*/g, (m, a) => a + xml(app.name), 'the name'); p = once(p, /(<key>UISupportedInterfaceOrientations<\/key>\s*)<array>[\s\S]*?<\/array>/g, (m, a) => a + list(sides.filter((s) => s !== 'PortraitUpsideDown')), 'the orientations'); p = once(p, /(<key>UISupportedInterfaceOrientations~ipad<\/key>\s*)<array>[\s\S]*?<\/array>/g, (m, a) => a + list(pad), 'the iPad orientations'); save(plist, p);
}

// ---- result ----------------------------------------------------------------------------------------------------------------
const KIND = [[/\.html$|\.css$|\.js$/, 'code'], [/\.map$/, 'source maps'], [/models\//, 'models'], [/audio\//, 'music'], [/fonts\//, 'fonts'], [/\.(webp|png|jpe?g|ktx2|avif)$/, 'pictures'], [/.*/, 'other']], sum = {}; let all = 0, packed = 0, n = 0;
const each = (d) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const f = path.join(d, e.name); if (e.isDirectory()) { each(f); continue; } const b = fs.readFileSync(f), z = Math.min(b.length, zlib.deflateRawSync(b, { level: 6 }).length), k = KIND.find(([re]) => re.test(rel(f, OUT)))[1], s = (sum[k] ||= { files: 0, size: 0, packed: 0 }); s.files++; s.size += b.length; s.packed += z; all += b.length; packed += z; n++; } }; each(OUT);
const mb = (b) => (b / 1048576).toFixed(2).padStart(7) + ' MB'; console.log(`${app.name} ${app.version} (${build}), ${app.id}${DEBUG ? ', debug' : ''}`);
for (const [k, s] of Object.entries(sum).sort((a, b) => b[1].size - a[1].size)) console.log(`  ${k.padEnd(12)}${String(s.files).padStart(4)} files ${mb(s.size)}  packed ${mb(s.packed)}`); console.log(`  ${'all'.padEnd(12)}${String(n).padStart(4)} files ${mb(all)}  packed ${mb(packed)}`);
for (const f of fs.readdirSync(path.join(OUT, 'js'))) console.log(`  js/${f}: ${Math.round(fs.statSync(path.join(OUT, 'js', f)).size / 1024)} KB`);
if (left.size) console.log(`  not in the app, the game goes on without: ${[...left].join(', ')}`); if (packed > 190 * 1048576) console.warn('! more than 190 MB: Google Play warns players who use mobile data from 200 MB on');
