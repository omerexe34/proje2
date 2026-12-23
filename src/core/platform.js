// The phone under the game. Inside the app (the Capacitor shell in mobile/) this module talks to Android or iOS; in a browser
// vibration and storage work as they always did, and everything else does nothing.
//
//   platform.native, platform.platform     true inside the app; 'android', 'ios' or 'web'
//   platform.app                           { id, version, build } of the app, {} in a browser
//   haptic(kind, power)                    'land' (power 0.25 … 1.8), 'crash', 'crazy'
//   keepAwake(on)                          the screen stays on; may be called every frame
//   rate(hz)                               the screen shall show so many pictures per second (Android), 0: as the phone likes
//   onBack(f)                              back button or back gesture (Android)
//   onPause(f), onResume(f)                the game must be silent and stand still / may sound again. f(why): 'away', 'call', 'headphones'
//   music(on)                              the game plays its own music: other apps fall silent. Off: they go on, and only effects are added
//   exitApp(), openStore(), share(text)    exitApp puts the app away like the home button does (Android only)
//   shown()                                the first picture stands, the splash screen may go
//   store.get, store.set, store.restore    localStorage with a second copy in the phone's own store
const cap = globalThis.Capacitor, native = !!cap?.isNativePlatform?.(), name = native ? cap.getPlatform() : 'web';
const APP = typeof DIK_APP === 'undefined' ? {} : DIK_APP;             // { id, version, build, appleId } of mobile/app.json, filled in by mobile/build.mjs

// A plugin that is missing would never answer, so its name is looked up first
const has = (plugin) => native && !!cap.PluginHeaders?.some((h) => h.name === plugin);
async function call(plugin, method, options = {}) { if (!has(plugin)) return null; try { return (await cap.nativePromise(plugin, method, options)) ?? {}; } catch (e) { console.warn(`${plugin}.${method}: ${e?.message || e}`); return null; } }
const listen = (plugin, event, f) => { if (has(plugin)) cap.addListener(plugin, event, f); };

const on = { back: [], pause: [], resume: [] };
const tell = (what, x) => { for (const f of on[what]) try { f(x); } catch (e) { console.error(e); } };

const PATTERN = { land: (p) => Math.round(10 + 14 * p), crash: () => [40, 30, 60], crazy: () => [20, 20, 20, 20, 60] };
const FEEL = { land: (p) => ['impact', { style: p < 0.6 ? 'LIGHT' : p < 1.15 ? 'MEDIUM' : 'HEAVY' }], crash: () => ['notification', { type: 'ERROR' }], crazy: () => ['notification', { type: 'SUCCESS' }] };

let front = true, awake = false, own = null, hertz = 0;
const move = (to) => { if (to !== front) { front = to; tell(to ? 'resume' : 'pause', 'away'); } };

export const platform = {
  native, platform: name, app: APP,
  haptic(kind, power = 1) { if (native) { const f = FEEL[kind]?.(power); if (f) call('Haptics', ...f); } else try { navigator.vibrate?.(PATTERN[kind]?.(power) ?? 0); } catch { /* unsupported */ } },
  keepAwake(v) { if (native && v !== awake) { awake = v; call('DikHost', 'keepAwake', { on: v }); } },
  rate(hz) { if (name === 'android' && hz !== hertz) { hertz = hz; call('DikHost', 'rate', { hz }); } },
  onBack(f) { on.back.push(f); }, onPause(f) { on.pause.push(f); }, onResume(f) { on.resume.push(f); },
  // Both kinds of session obey the silent switch of an iPhone, as games should; Android calls the same thing audio focus
  music(v) { if (!native || v === own) return; own = v; if (name === 'ios') try { navigator.audioSession.type = v ? 'transient-solo' : 'ambient'; } catch { /* before iOS 16.4 */ } else call('DikHost', 'music', { on: v }); },
  exitApp() { if (name === 'android') call('App', 'minimizeApp'); },
  // The page of the game in the store, on iOS with the form for a rating. → false when there is none (browser, no Apple number yet)
  openStore() { const url = name === 'android' ? `market://details?id=${APP.id}` : name === 'ios' && APP.appleId ? `itms-apps://apps.apple.com/app/id${APP.appleId}?action=write-review` : ''; if (url) location.href = url; return !!url; },
  async share(text) { if (native) return !!(await call('Share', 'share', { text })); try { await navigator.share({ text }); return true; } catch { return false; } },
  shown() { if (native) requestAnimationFrame(() => requestAnimationFrame(() => call('SplashScreen', 'hide', { fadeOutDuration: 250 }))); },
};

// iOS may empty localStorage when the phone runs out of space, and only the phone's own store moves to a new phone with the system's
// backup. So everything is written twice, and restore() brings the newer copy back before the game reads it (`at` = time of writing).
const age = (s) => { try { return s ? JSON.parse(s).at || 1 : 0; } catch { return 0; } };
// kept: what localStorage did not take (full or blocked). The game goes on with it, and a copy brought back from the phone's store is not lost
const kept = {};
export const store = {
  get(key) { if (key in kept) return kept[key]; try { return localStorage.getItem(key); } catch { return null; /* private mode */ } },
  set(key, text) { try { localStorage.setItem(key, text); delete kept[key]; } catch { kept[key] = text; } call('Preferences', 'set', { key, value: text }); },
  async restore(key) { const copy = (await Promise.race([call('Preferences', 'get', { key }), new Promise((r) => setTimeout(r, 2500))]))?.value; if (age(copy) > age(this.get(key))) try { localStorage.setItem(key, copy); } catch { kept[key] = copy; } },
};

if (native) {
  listen('App', 'backButton', () => tell('back')); listen('App', 'pause', () => move(false)); listen('App', 'appStateChange', (s) => move(s.isActive));
  listen('DikHost', 'quiet', (e) => tell('pause', e.why)); listen('DikHost', 'loud', () => { if (front) tell('resume', 'call'); });
}
