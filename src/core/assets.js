// Asset loading with progress. GLBs may be meshopt-compressed and may contain WebP textures.
import { Texture } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { bytes } from './bytes.js';

// Pictures stay packed in the texture (texture.source.file) until somebody needs them: a file with six helmets does not unpack six helmets
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).register((parser) => {
  parser.loadImageSource = function (i) {
    if (this.sourceCache[i]) return this.sourceCache[i].then((t) => t.clone()); const d = this.json.images[i];
    return (this.sourceCache[i] = this.getDependency('bufferView', d.bufferView).then((b) => { const t = new Texture(); t.source.file = { blob: new Blob([b], { type: d.mimeType }), alpha: hasAlpha(new Uint8Array(b, 0, Math.min(32, b.byteLength))) }; t.userData.mimeType = d.mimeType; return t; }));
  }; return { name: 'PACKED_PICTURES' };
});
const cache = new Map();

// WebP says in its head whether there is an alpha channel; for other formats the answer is yes
function hasAlpha(b) { const s = String.fromCharCode(...b.subarray(8, 16)); return s === 'WEBPVP8 ' ? false : s === 'WEBPVP8X' ? !!(b[20] & 16) : s === 'WEBPVP8L' ? !!(b[24] & 16) : true; }
// Picture of a texture, unpacked away from the main thread. Old Safari and Firefox versions know no options for that and take the slow way.
const UA = navigator.userAgent, OLD = typeof createImageBitmap === 'undefined' || (/^((?!chrome|android).)*safari/i.test(UA) && +(UA.match(/Version\/(\d+)/)?.[1] || 99) < 17) || +(UA.match(/Firefox\/(\d+)/)?.[1] || 99) < 98;
// max: longest side that is needed. A larger picture with userData.shrink gets smaller while it is unpacked: a weak phone never holds the large one next to it. `full`: true size
export async function decode(t, max = 0) {
  let src = t.source.file?.blob || t.image; const w = src.naturalWidth, h = src.naturalHeight; let d = 0; if (max && w && t.userData.shrink) while (Math.max(w, h) >> d > max) d++; if (!OLD && src.src) src = await fetch(src.src).then((r) => (r.ok ? r.blob() : src)).catch(() => src);      // from the file itself: an <img> would be unpacked on the main thread
  const o = { premultiplyAlpha: 'none', colorSpaceConversion: 'none', imageOrientation: t.flipY ? 'flipY' : 'from-image' }; if (!OLD) return createImageBitmap(src, d ? { ...o, resizeWidth: w >> d, resizeHeight: h >> d, resizeQuality: 'high' } : o).then((b) => { if (d) b.full = [w, h]; return b; });
  const i = new Image(), url = src instanceof Blob ? URL.createObjectURL(src) : src.src; i.src = url; try { await i.decode(); } finally { if (src instanceof Blob) URL.revokeObjectURL(url); } if (!t.flipY) return i;
  const c = document.createElement('canvas'), g = c.getContext('2d'); c.width = i.naturalWidth; c.height = i.naturalHeight; g.scale(1, -1); g.drawImage(i, 0, -c.height); return c;
}
// Ordinary textures for everything below an object (pages that draw without render/pictures.js)
export async function unpack(root) {
  const L = new Set(); root.traverse((o) => { for (const m of [].concat(o.material || [])) for (const k in m) if (m[k]?.isTexture && m[k].source.file && !m[k].image) L.add(m[k]); });
  await Promise.all([...L].map(async (t) => { const f = t.source.file; t.image = await (f.bitmap ||= decode(t)); t.needsUpdate = true; })); return root;
}
// packed: the pictures come later, by way of render/pictures.js
export function loadGLB(url, packed = false) {
  const read = () => bytes(url).then((b) => loader.parseAsync(b, url.slice(0, url.lastIndexOf('/') + 1))).then((g) => { g.parser = null; return g; });      // (the parser holds the whole file, and every picture of it once more)
  if (!cache.has(url)) cache.set(url, read().catch(() => new Promise((r) => setTimeout(r, 700)).then(read)).catch((e) => { cache.delete(url); throw e; }));   // one more try, and a failure is never remembered
  return packed ? cache.get(url) : cache.get(url).then(async (g) => { await unpack(g.scene); return g; });
}
// Forgets a file, so that its memory can be freed; the next loadGLB() reads it again
export const dropGLB = (url) => cache.delete(url);
