// Renders sounds on request: runs as a module worker ({ id, kind, name, v, rate }) and is also called directly when there is no worker.
import { rng } from './dsp.js';
import { SFX, render, loudness } from './sfx.js';
import { AMBIENCE, impulse } from './ambience.js';

export const RATE = 48000;

// kind 'sfx': variant v of a one-shot; 'bed': loop of a biome; 'event': "biome:index"; 'space': impulse response of a biome
// (which a ConvolverNode only accepts at the rate of its context)
export function bake(kind, name, v = 0, rate = RATE) {
  if (kind === 'sfx') return SFX[name] ? render(name, RATE, v, rng) : null;
  const [id, i] = name.split(':'), A = AMBIENCE[id]; if (!A) return null; const r = rng(kind + name + v);
  if (kind === 'space') return impulse(rate, r, A.echo);
  const d = kind === 'bed' ? A : A.events[i], x = kind === 'bed' ? A.bed(RATE, r) : d.fn(RATE, r), chs = Array.isArray(x) ? x : [x], g = Math.pow(10, (d.lv - loudness(chs, RATE)) / 20);
  for (const c of chs) for (let k = 0; k < c.length; k++) c[k] *= g; return chs;
}

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope && typeof AudioWorkletGlobalScope === 'undefined') {
  self.onmessage = ({ data: { id, kind, name, v, rate } }) => { let chs = null; try { chs = bake(kind, name, v, rate); } catch { /* the engine stays silent for this one */ } self.postMessage({ id, chs }, chs ? chs.map((c) => c.buffer) : []); };
}
