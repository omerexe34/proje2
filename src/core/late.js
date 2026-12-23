// Parts of the program that are loaded late: the trails, the things on the street, the rival, the workshop. Many browsers (Chromium 153 does, 159 does not) remember for ever that such a file did not
// come: every later import() of it fails at once, without asking the network, and "Tekrar dene" would be of no use until the page is opened anew. So the files are fetched first, each with the ones it needs
// itself, and import() is only called when all of them came. In the app everything is on the phone.
const SRC = import.meta.url.replace(/core\/late\.js.*$/, ''), came = new Set();
const here = (url) => came.has(url) || performance.getEntriesByName(url).some((e) => e.decodedBodySize > 0);
// (a server that is busy counts as "did not come"; a file it does not know is left to import(), which has its own words for that)
const get = (url) => fetch(url).then((r) => { if (r.status >= 500 || r.status === 429) throw new Error(`${url} ${r.status}`); return r.ok ? r.text() : ''; });
async function all(url, seen) {
  if (seen.has(url) || here(url)) return; seen.add(url); const text = await get(url).catch(() => new Promise((r) => setTimeout(r, 700)).then(() => get(url)));      // one more try
  await Promise.all([...text.matchAll(/^\s*(?:import|export)\s[^'"]*?from\s*['"](\.[^'"]+)['"]/gm)].map((m) => all(new URL(m[1], url).href, seen)));
}
// name: the file, seen from src/
export async function bring(name) { if (globalThis.Capacitor?.isNativePlatform?.() || !/^https?:.*\/$/.test(SRC)) return; const seen = new Set(); await all(SRC + name, seen); for (const url of seen) came.add(url); }
