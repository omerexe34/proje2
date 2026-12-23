// Tries the app on an Android phone: a virtual one (GitHub Actions) or a real one on the USB cable (developer options → USB debugging).
//   node tools/mobile/phone.mjs <app.apk or -> [out=tmp/phone] [maps=balat,fener] [sec=25] [blind=1: only start it and take pictures (version for the shop)]
//   → pictures, log.txt. Exit code 1: something went wrong
// Needs `adb`. The test version (.apk) lets us look into its page; the version from the shop does not.
import { execFileSync, spawnSync } from 'node:child_process'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const [apk, ...rest] = process.argv.slice(2), a = Object.fromEntries(rest.map((v) => v.split('='))), out = a.out || 'tmp/phone', app = JSON.parse(fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), '../../mobile/app.json'), 'utf8')).id;
const MAIN = `${app}/com.dikinis.oyun.MainActivity`; fs.mkdirSync(out, { recursive: true }); const lines = [], bad = [], say = (...t) => { const s = t.join(' '); console.log(s); lines.push(s); }, wrong = (t) => { bad.push(t); say('WRONG:', t); }, sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const adb = (...t) => execFileSync('adb', t, { encoding: 'utf8', maxBuffer: 1 << 26, stdio: ['ignore', 'pipe', 'pipe'] }), sh = (...t) => adb('shell', ...t), pic = (n) => { const r = spawnSync('adb', ['exec-out', 'screencap', '-p'], { maxBuffer: 1 << 26 }); fs.writeFileSync(path.join(out, n + '.png'), r.stdout); };
const end = () => { try { fs.writeFileSync(path.join(out, 'system.txt'), adb('logcat', '-d', '-v', 'time').split('\n').filter((l) => /chromium|Capacitor|AndroidRuntime|lowmemorykiller|ActivityManager.*(ANR|died|crash)|DEBUG/i.test(l)).slice(-400).join('\n')); } catch { /* no phone */ } say(bad.length ? `${bad.length} things went wrong` : 'all well'); fs.writeFileSync(path.join(out, 'log.txt'), lines.join('\n') + '\n'); process.exit(bad.length ? 1 : 0); };
process.on('uncaughtException', (e) => { wrong(e.stack || e.message); end(); });

// ---- the page inside the app ------------------------------------------------------------------------------------------------
let ws = null, n = 0; const wait = new Map();
const call = (method, params = {}) => new Promise((ok, no) => { const id = ++n; wait.set(id, [ok, no]); ws.send(JSON.stringify({ id, method, params })); setTimeout(() => { if (wait.delete(id)) no(new Error(method + ': no answer')); }, 900000); });
const ev = async (expression) => { const r = await call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text); return r.result.value; };
async function look() {
  for (let i = 0; i < 90; i++) { const s = sh('cat', '/proc/net/unix').match(/webview_devtools_remote_(\d+)/); if (s) { try { adb('forward', 'tcp:9333', `localabstract:webview_devtools_remote_${s[1]}`); const l = await (await fetch('http://127.0.0.1:9333/json')).json(), p = l.find((q) => q.type === 'page' && q.webSocketDebuggerUrl); if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; }); break; } } catch { /* not yet */ } } await sleep(1000); }
  if (!ws) throw new Error('the page of the app cannot be reached'); ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id) { const w = wait.get(d.id); wait.delete(d.id); if (w) d.error ? w[1](new Error(d.error.message)) : w[0](d.result); } else if (d.method === 'Runtime.exceptionThrown') wrong('page: ' + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text).slice(0, 500)); else if (d.method === 'Runtime.consoleAPICalled' && (d.params.type === 'error' || d.params.type === 'warning')) say(`page ${d.params.type}:`, d.params.args.map((q) => q.value ?? q.description).join(' ').slice(0, 400)); else if (d.method === 'Log.entryAdded' && d.params.entry.level === 'error' && !/favicon/.test(d.params.entry.url)) wrong('page: ' + d.params.entry.text.slice(0, 300) + ' ' + (d.params.entry.url || '')); };
  await call('Runtime.enable'); await call('Log.enable');
}
const until = async (what, test, sec) => { const t = Date.now(); for (;;) { const v = await ev(test); if (v) { say(`${what}: ${((Date.now() - t) / 1000).toFixed(1)} s`); return v; } if (Date.now() - t > sec * 1000) { wrong(`${what}: not within ${sec} s (${await ev('window.__game?.state + " " + (document.getElementById("boot")?.textContent || "")')})`); return null; } await sleep(700); } };
const memory = () => { const t = sh('dumpsys', 'meminfo', app), m = t.match(/TOTAL PSS:\s+(\d+)/) || t.match(/TOTAL\s+(\d+)/), g = t.match(/Graphics:\s+(\d+)/); return `${m ? Math.round(m[1] / 1024) : '?'} MB in the app${g ? `, graphics ${Math.round(g[1] / 1024)} MB` : ''}`; };

// ---- what is tried ----------------------------------------------------------------------------------------------------------
say(sh('getprop', 'ro.product.model').trim(), 'Android', sh('getprop', 'ro.build.version.release').trim(), sh('wm', 'size').trim(), (sh('dumpsys', 'webviewupdate').match(/Current WebView package.*/) || [''])[0]);
if (apk && apk !== '-') say('install', adb('install', '-r', '-g', apk).trim().split('\n').pop()); adb('logcat', '-c'); say(sh('am', 'start', '-W', '-n', MAIN).match(/TotalTime: \d+/)?.[0] || 'started'); await sleep(2500); pic('0_start');
if (a.blind) { for (const i of [1, 2, 3]) { await sleep(40000); pic('blind_' + i); say(memory()); } if (!sh('pidof', app).trim()) wrong('the app is not running any more'); end(); }
await look();
await until('first screen', 'window.__game?.state === "menu"', 600); await sleep(4000); pic('1_menu'); say(memory()); say('picture:', await ev('(() => { const s = __game.stage; return `${s.quality} ${s.W}x${s.H} of ${innerWidth}x${innerHeight}@${devicePixelRatio}, ${s.gl?.getParameter?.(s.gl.VERSION) || ""}`; })()'));
for (const id of (a.maps || 'balat').split(',')) {
  await ev(`(() => { __game.save.d.modes && (__game.ways.choose('free')); __game.play(${JSON.stringify(id)}); })()`); if (!(await until(`${id} opens`, '["count", "ride", "trouble"].includes(__game.state) && __game.state', 600))) continue;
  // the pictures of the ride as they come: how many, and the longest wait
  await ev('window.__f = []; (() => { let t = performance.now(); const f = (n) => { __f.push(n - t); t = n; window.__q = requestAnimationFrame(f); }; window.__q = requestAnimationFrame(f); })()');
  for (let i = 0, sec = +(a.sec || 25); i < 3; i++) { await sleep(sec * 1000 / 3); pic(`${id}_${i}`); say(`${id}:`, await ev('`${__game.state}, x ${__game.run.sim.x.toFixed(0)} m, ${(__game.run.sim.speed * 3.6).toFixed(0)} km/h`')); }
  say(`${id}:`, await ev('(() => { cancelAnimationFrame(window.__q); const f = __f.slice(5).sort((p, q) => p - q), at = (k) => f[Math.floor((f.length - 1) * k)]?.toFixed(0); return `${f.length} pictures, middle ${at(0.5)} ms, 99 % ${at(0.99)} ms, longest ${at(1)} ms`; })()'), memory());
}
// away and back again, the back button
sh('input', 'keyevent', 'KEYCODE_HOME'); await sleep(3000); sh('am', 'start', '-n', MAIN); await sleep(4000); const s = await ev('__game.state'); say('back in the app:', s); if (s !== 'pause') wrong('the ride does not wait after a visit to the home screen: ' + s); pic('8_back'); sh('input', 'keyevent', 'KEYCODE_BACK'); await sleep(1500); say('back button:', await ev('__game.state')); pic('9_button');
end();
