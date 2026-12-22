// Asset loading with progress. GLBs may be meshopt-compressed and may contain WebP textures.
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const cache = new Map();

export function loadGLB(url) {
  if (!cache.has(url)) cache.set(url, loader.loadAsync(url).catch(() => new Promise((r) => setTimeout(r, 700)).then(() => loader.loadAsync(url))).catch((e) => { cache.delete(url); throw e; }));   // one more try, and a failure is never remembered
  return cache.get(url);
}
// Forgets a file, so that its memory can be freed; the next loadGLB() reads it again
export const dropGLB = (url) => cache.delete(url);
